// tests/ling_mla_pf_bench.cu - maya-ling's prefill MLA attention (Model::mla_prefill, unabsorbed tiled path): the
// cuBLAS path (default) against the fused kernels (LING_MLA_PF=2, ling::k::mla_pf_flash; LING_MLA_PF=3,
// ling::k::mla_pf3), standalone on synthetic data
// of Ling 3.2 Air's shape (32 heads, latent 512, nope 128, rope 64, value 128; FP16 latent cache).  The tile loop, the
// K/V expansion GEMMs and the cuBLAS calls are mla_prefill's own; only the attention per tile differs.
//
//   ling_mla_pf_bench [--ctx 0,64k,150k,250k] [--block 8k,32k,64k] [--T 2048] [--sample N] [--iters N]
//                     [--expand 1|0] [--layers 7] [--q-amp A] [--paths cublas,2,3] [--no-check] [--check-only]
//                     [--csv FILE]
//
// Check (default first): small chunks (several pos0 / T, partial tiles, a chunk across tile boundaries) through all
// paths; each fused kernel's context O / l against the cuBLAS path over all rows and heads (criterion: max rel. error
// <= 1e-3), and all against a double reference (tests/ling_mla_ref.hpp mla_pf_row, on the FP16 operands the kernels
// use: q, k_pe, the expanded K/V as the GPU wrote them) for heads 0 / 13 / 31 and every 5th row (criterion: <= max(2e-3,
// 2 x the cuBLAS path's)).  Exit code 1 if a check fails.
// Timing: a prefill block of B new tokens at ctx previous ones is B / T chunks (T = the prefill chunk, pf_cap 2048);
// chunk c runs at pos0 = ctx + c * T over all its tiles.  --sample N times N evenly spaced chunks (first and last
// included; the cost is affine in pos0, so N x their mean is the block's time), 0 = every chunk.  Reported per MLA
// layer and x --layers (7 MLA layers) for the whole model.  --expand 0 skips the K/V expansion (as with kept
// kv_reuse tiles): the attention alone; then "TF/s" is the attention's tensor rate (2 x (192 + 128) FLOP per head and
// causal query-key pair; 3090 Ti peak with FP32 accumulation: 80).  --paths: which paths are timed.
#include "ling_kernels.cuh"
#include "ling_mla_pf.hpp"
#include "ling_mla_ref.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        cudaError_t e_ = (x);                                                                                    \
        if (e_ != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_));    \
            std::exit(2);                                                                                        \
        }                                                                                                        \
    } while (0)
#define CB(x)                                                                                                    \
    do {                                                                                                         \
        cublasStatus_t s_ = (x);                                                                                 \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                       \
            std::fprintf(stderr, "cuBLAS %s at %s:%d: %d\n", #x, __FILE__, __LINE__, (int) s_);                 \
            std::exit(2);                                                                                        \
        }                                                                                                        \
    } while (0)

namespace {

constexpr int H = 32, KL = 512, QN = 128, R = 64, VH = 128, QK = QN + R;

std::vector<int> parse_ints(const char* s) {
    std::vector<int> v;
    std::string t(s);
    size_t p = 0;
    while (p <= t.size()) {
        size_t q = t.find(',', p);
        if (q == std::string::npos) q = t.size();
        if (q > p) {
            std::string x = t.substr(p, q - p);
            int mul = 1;
            if (!x.empty() && (x.back() == 'k' || x.back() == 'K')) {
                mul = 1024;
                x.pop_back();
            }
            v.push_back(std::atoi(x.c_str()) * mul);
        }
        p = q + 1;
    }
    return v;
}

uint32_t lcg(uint64_t& s) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (s >> 33);
}
float urand(uint64_t& s, float a) { return a * (2.0f * (float) (lcg(s) & 0xffffff) / 16777216.0f - 1.0f); }

void fill_half(std::vector<__half>& v, size_t n, uint64_t seed, float amp) {
    v.resize(n);
    uint64_t s = seed;
    for (auto& x : v) x = __float2half_rn(urand(s, amp));
}

// Device state of one MLA layer: the cache (latent, k_pe) of S_max rows, the weights, the chunk's queries, scratch
struct Layer {
    int S_max = 0, T_max = 0;
    __half *lat = nullptr, *kpe = nullptr, *wkb = nullptr, *wvb = nullptr, *qn = nullptr, *qp = nullptr;
    __half *Kn = nullptr, *V = nullptr, *P16 = nullptr;
    float *S = nullptr, *O = nullptr, *m = nullptr, *l = nullptr;
};

void layer_alloc(Layer& L, int S_max, int T_max, float q_amp) {
    L.S_max = S_max;
    L.T_max = T_max;
    std::vector<__half> h;
    // magnitudes: expanded K / V entries ~ unit variance, scores scale * q.k ~ q_amp / 3 standard deviation
    fill_half(h, (size_t) S_max * KL, 11, 1.0f);
    CK(cudaMalloc(&L.lat, h.size() * 2));
    CK(cudaMemcpy(L.lat, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    fill_half(h, (size_t) S_max * R, 12, 1.7f);
    CK(cudaMalloc(&L.kpe, h.size() * 2));
    CK(cudaMemcpy(L.kpe, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    const float wa = std::sqrt(9.0f / (float) KL);
    fill_half(h, (size_t) H * KL * QN, 13, wa);
    CK(cudaMalloc(&L.wkb, h.size() * 2));
    CK(cudaMemcpy(L.wkb, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    fill_half(h, (size_t) H * VH * KL, 14, wa);
    CK(cudaMalloc(&L.wvb, h.size() * 2));
    CK(cudaMemcpy(L.wvb, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    fill_half(h, (size_t) H * T_max * QN, 15, q_amp);
    CK(cudaMalloc(&L.qn, h.size() * 2));
    CK(cudaMemcpy(L.qn, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    fill_half(h, (size_t) H * T_max * R, 16, q_amp);
    CK(cudaMalloc(&L.qp, h.size() * 2));
    CK(cudaMemcpy(L.qp, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&L.Kn, (size_t) H * 1024 * QN * 2));
    CK(cudaMalloc(&L.V, (size_t) H * 1024 * VH * 2));
    CK(cudaMemset(L.Kn, 0, (size_t) H * 1024 * QN * 2));
    CK(cudaMemset(L.V, 0, (size_t) H * 1024 * VH * 2));
    CK(cudaMalloc(&L.S, (size_t) H * 256 * 1024 * 4));
    CK(cudaMalloc(&L.P16, (size_t) H * 256 * 1024 * 2));
    CK(cudaMalloc(&L.O, (size_t) H * T_max * VH * 4));
    CK(cudaMalloc(&L.m, (size_t) H * T_max * 4));
    CK(cudaMalloc(&L.l, (size_t) H * T_max * 4));
}

void layer_free(Layer& L) {
    for (void* p : {(void*) L.lat, (void*) L.kpe, (void*) L.wkb, (void*) L.wvb, (void*) L.qn, (void*) L.qp, (void*) L.Kn,
                    (void*) L.V, (void*) L.P16, (void*) L.S, (void*) L.O, (void*) L.m, (void*) L.l})
        if (p != nullptr) cudaFree(p);
    L = Layer{};
}

// One chunk of T query rows at pos0 (mla_prefill's tiled path from mla_init_state to before mla_o_finalize_gate).
// tile_hook(k0, BK): called after each tile's expansion (the check copies the expanded K/V for its reference)
// mode: 1 cuBLAS path, 2 fused kernel (LING_MLA_PF=2), 3 second fused kernel (LING_MLA_PF=3)
template <class Hook>
void attend(cublasHandle_t blas, cudaStream_t s, Layer& L, int T, int pos0, int mode, bool expand, Hook&& tile_hook) {
    const int S_total = pos0 + T;
    const int BQ_tile = std::min(T, 256);
    const int BK_tile = std::min(S_total, 1024);
    const float one = 1.0f, zero = 0.0f;
    const float scale = 1.0f / sqrtf((float) QK);
    ling::k::mla_init_state(L.m, L.l, L.O, H, T, VH, s);
    const uint16_t* qn = (const uint16_t*) L.qn;
    const uint16_t* qp = (const uint16_t*) L.qp;
    for (int k0 = 0; k0 < S_total; k0 += BK_tile) {
        const int BK = std::min(BK_tile, S_total - k0);
        const __half* lat_cur = L.lat + (size_t) k0 * KL;
        if (expand) {
            CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, QN, BK, KL, &one, L.wkb, CUDA_R_16F, QN,
                                          (long long) KL * QN, lat_cur, CUDA_R_16F, KL, 0LL, &zero, L.Kn, CUDA_R_16F,
                                          QN, (long long) BK * QN, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, VH, BK, KL, &one, L.wvb, CUDA_R_16F, KL,
                                          (long long) VH * KL, lat_cur, CUDA_R_16F, KL, 0LL, &zero, L.V, CUDA_R_16F,
                                          VH, (long long) BK * VH, H, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        tile_hook(k0, BK);
        const uint16_t* kpe_cur = (const uint16_t*) L.kpe + (size_t) k0 * R;
        if (mode == 3) {
            ling::k::mla_pf3(qn, qp, (const uint16_t*) L.Kn, (const uint16_t*) L.V, kpe_cur, H, T, k0, BK, pos0, scale,
                             L.m, L.l, L.O, s);
            continue;
        }
        if (mode == 2) {
            ling::k::mla_pf_flash(qn, qp, (const uint16_t*) L.Kn, (const uint16_t*) L.V, kpe_cur, H, T, k0, BK, pos0,
                                  scale, L.m, L.l, L.O, s);
            continue;
        }
        for (int q0 = 0; q0 < T; q0 += BQ_tile) {
            const int BQ = std::min(BQ_tile, T - q0);
            if (pos0 + q0 + BQ - 1 < k0) continue;
            CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, BK, BQ, QN, &scale, L.Kn, CUDA_R_16F, QN,
                                          (long long) BK * QN, qn + (size_t) q0 * QN, CUDA_R_16F, QN,
                                          (long long) T * QN, &zero, L.S, CUDA_R_32F, BK, (long long) BQ * BK, H,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, BK, BQ, R, &scale, kpe_cur, CUDA_R_16F, R,
                                          0LL, qp + (size_t) q0 * R, CUDA_R_16F, R, (long long) T * R, &one, L.S,
                                          CUDA_R_32F, BK, (long long) BQ * BK, H, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT));
            ling::k::mla_online_softmax(L.S, H, T, q0, BQ, k0, BK, pos0, L.m, L.l, L.O, VH, (uint16_t*) L.P16, s);
            CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, VH, BQ, BK, &one, L.V, CUDA_R_16F, VH,
                                          (long long) BK * VH, L.P16, CUDA_R_16F, BK, (long long) BQ * BK, &one,
                                          L.O + (size_t) q0 * VH, CUDA_R_32F, VH, (long long) T * VH, H,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }
}

// The context O / l [H][T][VH] on the host
void context(Layer& L, int T, std::vector<float>& out) {
    std::vector<float> o((size_t) H * T * VH), l((size_t) H * T);
    CK(cudaMemcpy(o.data(), L.O, o.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(l.data(), L.l, l.size() * 4, cudaMemcpyDeviceToHost));
    out.resize(o.size());
    for (size_t r = 0; r < l.size(); ++r)
        for (int d = 0; d < VH; ++d) out[r * VH + d] = o[r * VH + d] / l[r];
}

bool run_check(cublasHandle_t blas, cudaStream_t s, float q_amp, bool v3, FILE* fcsv) {
    struct C { int pos0, T; };
    const C cases[] = {{0, 64}, {0, 300}, {0, 2048}, {900, 100}, {1500, 2048}, {2043, 777}, {5000, 1000}, {7168, 2048},
                       {1024, 129}, {3000, 1}};
    int S_max = 0, T_max = 0;
    for (const C& c : cases) {
        S_max = std::max(S_max, c.pos0 + c.T);
        T_max = std::max(T_max, c.T);
    }
    Layer L;
    layer_alloc(L, S_max, T_max, q_amp);
    std::vector<__half> hq((size_t) H * T_max * QN), hqp((size_t) H * T_max * R), hkpe((size_t) S_max * R);
    CK(cudaMemcpy(hq.data(), L.qn, hq.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hqp.data(), L.qp, hqp.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hkpe.data(), L.kpe, hkpe.size() * 2, cudaMemcpyDeviceToHost));
    const int heads[] = {0, 13, 31};
    bool ok = true;
    std::printf("check: context O/l, fused kernels (LING_MLA_PF=2, =3%s) vs cuBLAS path over all rows/heads; all vs "
                "double (heads 0/13/31, every 5th row)\n", v3 ? "" : ": not available, skipped");
    std::printf("  %6s %5s | %10s %10s | %10s %10s %10s\n", "pos0", "T", "v2/cuBLAS", "v3/cuBLAS", "v2/fp64", "v3/fp64",
                "cuBLAS/fp64");
    double worst2 = 0.0, worst3 = 0.0, worstc = 0.0;
    for (const C& c : cases) {
        const int S = c.pos0 + c.T;
        // the expanded K/V of the reference heads, as the GPU wrote them (same GEMMs on all paths)
        std::vector<__half> kref((size_t) 3 * S * QN), vref((size_t) 3 * S * VH), tile;
        auto grab = [&](int k0, int BK) {
            CK(cudaStreamSynchronize(s));
            tile.resize((size_t) H * BK * QN);
            CK(cudaMemcpy(tile.data(), L.Kn, tile.size() * 2, cudaMemcpyDeviceToHost));
            for (int hi = 0; hi < 3; ++hi)
                std::memcpy(&kref[((size_t) hi * S + k0) * QN], &tile[(size_t) heads[hi] * BK * QN], (size_t) BK * QN * 2);
            tile.resize((size_t) H * BK * VH);
            CK(cudaMemcpy(tile.data(), L.V, tile.size() * 2, cudaMemcpyDeviceToHost));
            for (int hi = 0; hi < 3; ++hi)
                std::memcpy(&vref[((size_t) hi * S + k0) * VH], &tile[(size_t) heads[hi] * BK * VH], (size_t) BK * VH * 2);
        };
        std::vector<float> oc, of, o3;
        attend(blas, s, L, c.T, c.pos0, 1, true, grab);
        CK(cudaStreamSynchronize(s));
        context(L, c.T, oc);
        attend(blas, s, L, c.T, c.pos0, 2, true, [](int, int) {});
        CK(cudaStreamSynchronize(s));
        CK(cudaGetLastError());
        context(L, c.T, of);
        if (v3) {
            attend(blas, s, L, c.T, c.pos0, 3, true, [](int, int) {});
            CK(cudaStreamSynchronize(s));
            CK(cudaGetLastError());
            context(L, c.T, o3);
        }
        auto vs_cublas = [&](const std::vector<float>& a, bool& finite) {
            double d = 0.0, mx = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                finite = finite && std::isfinite(a[i]);
                d = std::max(d, std::fabs((double) a[i] - (double) oc[i]));
                mx = std::max(mx, std::fabs((double) oc[i]));
            }
            return d / std::max(mx, 1e-30);
        };
        bool finite = true;
        const double d_fc = vs_cublas(of, finite);
        const double d_3c = v3 ? vs_cublas(o3, finite) : 0.0;
        // double reference
        const double scale = 1.0 / std::sqrt((double) QK);
        double e_f = 0.0, e_c = 0.0, e_3 = 0.0, mx_r = 0.0;
        std::vector<double> sc(S), o(VH);
        for (int hi = 0; hi < 3; ++hi) {
            const int h = heads[hi];
            for (int t = 0; t < c.T; t += (t + 5 < c.T ? 5 : 1)) {
                ling_mla_ref::mla_pf_row(&hq[((size_t) h * c.T + t) * QN], &hqp[((size_t) h * c.T + t) * R],
                                         &kref[(size_t) hi * S * QN], hkpe.data(), &vref[(size_t) hi * S * VH],
                                         c.pos0 + t, scale, o.data(), sc);
                for (int d = 0; d < VH; ++d) {
                    const size_t i = ((size_t) h * c.T + t) * VH + d;
                    mx_r = std::max(mx_r, std::fabs(o[d]));
                    e_f = std::max(e_f, std::fabs((double) of[i] - o[d]));
                    e_c = std::max(e_c, std::fabs((double) oc[i] - o[d]));
                    if (v3) e_3 = std::max(e_3, std::fabs((double) o3[i] - o[d]));
                }
            }
        }
        e_f /= std::max(mx_r, 1e-30);
        e_c /= std::max(mx_r, 1e-30);
        e_3 /= std::max(mx_r, 1e-30);
        const double lim = std::max(2e-3, 2.0 * e_c);
        const bool pass = finite && d_fc <= 1e-3 && e_f <= lim && (!v3 || (d_3c <= 1e-3 && e_3 <= lim));
        ok = ok && pass;
        worst2 = std::max(worst2, e_f);
        worst3 = std::max(worst3, e_3);
        worstc = std::max(worstc, e_c);
        std::printf("  %6d %5d | %10.3e %10.3e | %10.3e %10.3e %10.3e  %s\n", c.pos0, c.T, d_fc, d_3c, e_f, e_3, e_c,
                    pass ? "ok" : "FAIL");
        if (fcsv != nullptr)
            std::fprintf(fcsv, "check,%d,%d,,,,,,%.6e,%.6e,%.6e,%.6e,%.6e,%d\n", c.pos0, c.T, d_fc, d_3c, e_f, e_3, e_c,
                         pass ? 1 : 0);
    }
    layer_free(L);
    std::printf("check: %s (worst vs double: v2 %.3e, v3 %.3e, cuBLAS %.3e)\n", ok ? "PASS" : "FAIL", worst2, worst3,
                worstc);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int> ctxs = {0, 64 * 1024, 150 * 1024, 250 * 1024};
    std::vector<int> blocks = {8 * 1024, 32 * 1024, 64 * 1024};
    int T = 2048, sample = 3, iters = 1, layers = 7;
    bool expand = true, check = true, check_only = false;
    bool p_cublas = true, p_v2 = true, p_v3 = true;
    float q_amp = 3.0f;
    std::string csv;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s: value missing\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--ctx") ctxs = parse_ints(next());
        else if (a == "--block") blocks = parse_ints(next());
        else if (a == "--T") T = std::atoi(next());
        else if (a == "--sample") sample = std::atoi(next());
        else if (a == "--iters") iters = std::max(1, std::atoi(next()));
        else if (a == "--expand") expand = std::atoi(next()) != 0;
        else if (a == "--layers") layers = std::max(1, std::atoi(next()));
        else if (a == "--q-amp") q_amp = (float) std::atof(next());
        else if (a == "--paths") {
            const std::string v = std::string(",") + next() + ",";
            p_cublas = v.find(",cublas,") != std::string::npos || v.find(",1,") != std::string::npos;
            p_v2 = v.find(",2,") != std::string::npos;
            p_v3 = v.find(",3,") != std::string::npos;
        }
        else if (a == "--no-check") check = false;
        else if (a == "--check-only") check_only = true;
        else if (a == "--csv") csv = next();
        else {
            std::fprintf(stderr,
                         "usage: %s [--ctx LIST] [--block LIST] [--T N] [--sample N] [--iters N] [--expand 1|0] "
                         "[--layers N] [--q-amp A] [--paths cublas,2,3] [--no-check] [--check-only] [--csv FILE]\n", argv[0]);
            return 2;
        }
    }
    if (!ling::k::mla_pf_flash_ok()) {
        std::fprintf(stderr, "fused kernel not available on this device (sm_70+ CUDA)\n");
        return 2;
    }
    const bool v3 = ling::k::mla_pf3_ok();
    if (!v3) std::fprintf(stderr, "second fused kernel (LING_MLA_PF=3) not available on this device (sm_80+ CUDA)\n");
    p_v3 = p_v3 && v3;
    int dev = 0, n_sm = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cublasHandle_t blas;
    CB(cublasCreate(&blas));
    CB(cublasSetStream(blas, s));
    FILE* fcsv = csv.empty() ? nullptr : std::fopen(csv.c_str(), "w");
    if (fcsv != nullptr)
        std::fprintf(fcsv, "kind,ctx_or_pos0,block_or_T,expand,cublas_ms,v2_ms,v3_ms,v3_tflops,v2_dev_or_v2_vs_cublas,"
                           "v3_vs_cublas,v2_fp64,v3_fp64,cublas_fp64,pass\n");

    bool ok = true;
    if (check || check_only) ok = run_check(blas, s, q_amp, v3, fcsv);
    if (check_only) {
        if (fcsv != nullptr) std::fclose(fcsv);
        return ok ? 0 : 1;
    }

    int S_max = 0;
    for (int c : ctxs)
        for (int b : blocks) S_max = std::max(S_max, c + ((b + T - 1) / T) * T);   // whole chunks
    Layer L;
    layer_alloc(L, S_max, T, q_amp);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto time_chunk = [&](int pos0, int mode) {
        attend(blas, s, L, T, pos0, mode, expand, [](int, int) {});   // warm-up
        CK(cudaEventRecord(e0, s));
        for (int it = 0; it < iters; ++it) attend(blas, s, L, T, pos0, mode, expand, [](int, int) {});
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return (double) ms / iters;
    };
    {
        const ling::mla_pf::v3::Grid gr = ling::mla_pf::v3::grid(T, H, n_sm);
        std::printf("\nv3 launch per tile: %d blocks of 128 rows x %d heads on %d SMs = %d waves (fill %.0f %%)\n",
                    gr.nqb, H, n_sm, gr.waves, 100.0 * gr.fill);
    }
    std::printf("prefill MLA attention per block (chunks of T=%d; expansion %s; %s); time per MLA layer, x%d layers; "
                "TF/s = attention FLOPs / time%s\n", T, expand ? "on" : "off (kept tiles)",
                sample > 0 ? "sampled chunks" : "every chunk", layers, expand ? " (incl. the expansion's time)" : "");
    std::printf("  %7s %7s | %10s %10s %10s | %7s %7s | %6s %6s | %10s %10s %10s\n", "ctx", "block", "cuBLAS ms",
                "v2 ms", "v3 ms", "v3/cuB", "v3/v2", "TF v2", "TF v3", "model cuB", "model v2", "model v3");
    for (int ctx : ctxs)
        for (int B : blocks) {
            const int nch = (B + T - 1) / T;
            std::vector<int> idx;
            if (sample <= 0 || sample >= nch) {
                for (int c = 0; c < nch; ++c) idx.push_back(c);
            } else if (sample == 1) {
                idx.push_back(nch / 2);
            } else {
                for (int i = 0; i < sample; ++i) idx.push_back((int) std::lround((double) i * (nch - 1) / (sample - 1)));
            }
            double tc = 0.0, tf = 0.0, t3 = 0.0, fl = 0.0;
            for (int c : idx) {
                if (p_cublas) tc += time_chunk(ctx + c * T, 1);
                if (p_v2) tf += time_chunk(ctx + c * T, 2);
                if (p_v3) t3 += time_chunk(ctx + c * T, 3);
                fl += ling::mla_pf::v3::chunk_flops(T, ctx + c * T, H);
            }
            const double f = (double) nch / (double) idx.size();
            tc *= f;
            tf *= f;
            t3 *= f;
            fl *= f;
            auto ratio = [](double a, double b) { return a > 0.0 && b > 0.0 ? a / b : 0.0; };
            auto tfl = [&](double ms) { return ms > 0.0 ? fl / (ms * 1e-3) / 1e12 : 0.0; };
            std::printf("  %7d %7d | %10.1f %10.1f %10.1f | %6.2fx %6.2fx | %6.1f %6.1f | %8.2f s %8.2f s %8.2f s\n", ctx,
                        B, tc, tf, t3, ratio(tc, t3), ratio(tf, t3), tfl(tf), tfl(t3), tc * layers / 1000.0,
                        tf * layers / 1000.0, t3 * layers / 1000.0);
            if (fcsv != nullptr)
                std::fprintf(fcsv, "time,%d,%d,%d,%.3f,%.3f,%.3f,%.2f,,,,,,\n", ctx, B, expand ? 1 : 0, tc, tf, t3,
                             tfl(t3));
        }
    layer_free(L);
    if (fcsv != nullptr) std::fclose(fcsv);
    return ok ? 0 : 1;
}
