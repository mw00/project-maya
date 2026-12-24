// tests/ds4_imma4_test.cu - CUDA sm_80+ parity test and optional microbenchmark for IQ4_XS IMMA dense kernels.
// Compares repacked kFmtImma4 (sm_80+ mma.sync.m16n8k32) against stock kFmtGG (ds4_iq dp4a) for both
// gg::mv (T=1..16, single/batched jobs, bias, alpha, PreQ8) and gg::rows / gg::view (FP16 reconstruction).
#include "ds4/ds4_gguf.cuh"
#include "ds4/ds4_imma4.cuh"
#include "ds4/ds4_iq.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <vector>

namespace gg = maya::ds4::gguf;
namespace x3 = maya::kernels::exl3;

#define CK(x)                                                                                         \
    do {                                                                                              \
        cudaError_t _e = (x);                                                                         \
        if (_e != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
            std::exit(2);                                                                             \
        }                                                                                             \
    } while (0)

namespace {

uint32_t g_rng = 0x12345678u;

uint32_t next_u32() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

float frnd() {
    return ((float) (int) (next_u32() >> 8) / 8388608.0f - 1.0f) * 0.5f;
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(uint16_t));
    return u;
}

float f16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, sizeof(uint16_t));
    return __half2float(h);
}

void make_iq4xs_matrix(int n, int k, std::vector<uint8_t>& out) {
    const int nkb = k / gg::imma4::kTileK;
    const size_t row_bytes = (size_t) nkb * gg::imma4::kIq4XsBlockBytes;
    out.resize((size_t) n * row_bytes);
    for (int r = 0; r < n; ++r) {
        for (int sb = 0; sb < nkb; ++sb) {
            uint8_t* p = out.data() + (size_t) r * row_bytes + (size_t) sb * gg::imma4::kIq4XsBlockBytes;
            const uint16_t dh = f32_to_f16_bits(frnd() * 0.05f);
            std::memcpy(p, &dh, 2u);
            for (size_t j = 2u; j < gg::imma4::kIq4XsBlockBytes; ++j) p[j] = (uint8_t) (next_u32() >> 24);
        }
    }
}

void make_q8_matrix(int n, int k, std::vector<uint8_t>& out) {
    const int nb = k / 32;
    out.resize((size_t) n * (size_t) nb * 34u);
    for (int r = 0; r < n; ++r) {
        for (int b = 0; b < nb; ++b) {
            float vals[32], am = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = frnd();
                am = std::fmax(am, std::fabs(vals[j]));
            }
            const float d = am / 127.0f;
            uint8_t* p = out.data() + ((size_t) r * (size_t) nb + (size_t) b) * 34u;
            const uint16_t dh = f32_to_f16_bits(d);
            std::memcpy(p, &dh, 2u);
            for (int j = 0; j < 32; ++j)
                p[2 + j] = (uint8_t) (int8_t) (d > 0.0f ? std::lrintf(vals[j] / d) : 0);
        }
    }
}

bool test_parity(cudaStream_t s) {
    constexpr int kType = gg::iq::kIQ4_XS;
    const int shapes[][2] = {{256, 256}, {512, 1280}, {1024, 4096}};
    const int ncols[] = {1, 2, 4, 5, 6, 8, 12, 16};
    double max_rel_all = 0.0, max_f16_err = 0.0;

    for (const auto& sh : shapes) {
        const int n = sh[0], k = sh[1];
        std::vector<uint8_t> raw, repacked;
        make_iq4xs_matrix(n, k, raw);
        repacked.resize(raw.size());
        if (!gg::imma4::repack_host(kType, raw.data(), n, k, repacked.data())) {
            std::fprintf(stderr, "FAIL repack_host(IQ4_XS %dx%d)\n", n, k);
            return false;
        }
        uint8_t *d_raw = nullptr, *d_pack = nullptr;
        CK(cudaMalloc(&d_raw, raw.size()));
        CK(cudaMalloc(&d_pack, repacked.size()));
        CK(cudaMemcpy(d_raw, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pack, repacked.data(), repacked.size(), cudaMemcpyHostToDevice));

        x3::Mat m_ref{}, m_imma{};
        m_ref.fmt = gg::kFmtGG;
        m_ref.gg_type = kType;
        m_ref.raw = d_raw;
        m_ref.n = n;
        m_ref.k = k;
        m_ref.ld = (int) (raw.size() / (size_t) n);
        m_imma = m_ref;
        m_imma.fmt = gg::kFmtImma4;
        m_imma.raw = d_pack;

        // 1. FP16 row reconstruction parity (full matrix + aligned gg::view slice)
        uint16_t *d_f0 = nullptr, *d_f1 = nullptr;
        const size_t nvals = (size_t) n * (size_t) k;
        CK(cudaMalloc(&d_f0, nvals * 2u));
        CK(cudaMalloc(&d_f1, nvals * 2u));
        gg::rows(m_ref, d_f0, false, s);
        gg::rows(m_imma, d_f1, false, s);
        std::vector<uint16_t> hf0(nvals), hf1(nvals);
        CK(cudaMemcpyAsync(hf0.data(), d_f0, nvals * 2u, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(hf1.data(), d_f1, nvals * 2u, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        for (size_t i = 0; i < nvals; ++i) {
            const double e = std::fabs((double) f16_bits_to_f32(hf0[i]) - (double) f16_bits_to_f32(hf1[i]));
            if (e > max_f16_err) max_f16_err = e;
        }
        // Aligned view slice [128, 256)
        const int vc0 = 128, vnc = 128;
        const size_t vvals = (size_t) vnc * (size_t) k;
        gg::rows(gg::view(m_ref, vc0, vnc), d_f0, false, s);
        gg::rows(gg::view(m_imma, vc0, vnc), d_f1, false, s);
        CK(cudaMemcpyAsync(hf0.data(), d_f0, vvals * 2u, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(hf1.data(), d_f1, vvals * 2u, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        for (size_t i = 0; i < vvals; ++i) {
            const double e = std::fabs((double) f16_bits_to_f32(hf0[i]) - (double) f16_bits_to_f32(hf1[i]));
            if (e > max_f16_err) max_f16_err = e;
        }
        CK(cudaFree(d_f0));
        CK(cudaFree(d_f1));
        if (max_f16_err > 1e-3) {
            std::fprintf(stderr, "FAIL IQ4_XS f16_rows (%dx%d): max_err=%.6g\n", n, k, max_f16_err);
            return false;
        }

        // 2. mv parity for ncol = 1..16 (with bias and alpha != 1)
        std::vector<float> hx((size_t) 16 * (size_t) k), hbias((size_t) n);
        for (float& v : hx) v = frnd();
        for (float& v : hbias) v = frnd() * 0.1f;
        float *d_x = nullptr, *d_bias = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
        CK(cudaMalloc(&d_x, hx.size() * 4u));
        CK(cudaMalloc(&d_bias, hbias.size() * 4u));
        CK(cudaMalloc(&d_y0, (size_t) 16 * (size_t) n * 4u));
        CK(cudaMalloc(&d_y1, (size_t) 16 * (size_t) n * 4u));
        CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bias, hbias.data(), hbias.size() * 4u, cudaMemcpyHostToDevice));
        std::vector<float> hy0((size_t) 16 * (size_t) n), hy1((size_t) 16 * (size_t) n);

        for (int nc : ncols) {
            x3::MvJob j0{}, j1{};
            j0.m = &m_ref;
            j0.xf = d_x;
            j0.xf_cs = (size_t) k;
            j0.y = d_y0;
            j0.y_cs = (size_t) n;
            j0.bias = d_bias;
            j0.alpha = 1.25f;
            j0.ncol = nc;
            j1 = j0;
            j1.m = &m_imma;
            j1.y = d_y1;
            if (!gg::mv(&j0, 1, s) || !gg::mv(&j1, 1, s)) {
                std::fprintf(stderr, "FAIL IQ4_XS mv launch (%dx%d nc=%d)\n", n, k, nc);
                return false;
            }
            CK(cudaMemcpyAsync(hy0.data(), d_y0, (size_t) nc * (size_t) n * 4u, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(hy1.data(), d_y1, (size_t) nc * (size_t) n * 4u, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < (size_t) nc * (size_t) n; ++i) {
                const double d = (double) hy0[i] - (double) hy1[i];
                num += d * d;
                den += (double) hy0[i] * (double) hy0[i];
            }
            const double rel = std::sqrt(num / std::fmax(den, 1e-12));
            if (rel > max_rel_all) max_rel_all = rel;
            if (rel > 1e-4) {
                std::fprintf(stderr, "FAIL IQ4_XS mv parity (%dx%d nc=%d): rel_l2=%.6g (y0[0]=%.6f y1[0]=%.6f)\n",
                             n, k, nc, rel, hy0[0], hy1[0]);
                return false;
            }
        }

        // 3. PreQ8 bit-exact reuse parity for kFmtImma4 (ncol = 1)
        int8_t* d_pq = nullptr;
        float* d_pd = nullptr;
        CK(cudaMalloc(&d_pq, (size_t) k));
        CK(cudaMalloc(&d_pd, (size_t) (k / 32) * 4u));
        gg::q8_round(d_x, k, d_pq, d_pd, s);
        x3::MvJob jp0{}, jp1{};
        jp0.m = &m_imma;
        jp0.xf = d_x;
        jp0.xf_cs = (size_t) k;
        jp0.y = d_y0;
        jp0.y_cs = (size_t) n;
        jp0.bias = d_bias;
        jp0.alpha = 1.0f;
        jp0.ncol = 1;
        jp1 = jp0;
        jp1.y = d_y1;
        gg::PreQ8 pq;
        pq.x = d_x;
        pq.q = d_pq;
        pq.d = d_pd;
        pq.k = k;
        pq.rows = 1;
        if (!gg::mv(&jp0, 1, s) || !gg::mv(&jp1, 1, s, &pq)) {
            std::fprintf(stderr, "FAIL IQ4_XS PreQ8 launch (%dx%d)\n", n, k);
            return false;
        }
        CK(cudaMemcpyAsync(hy0.data(), d_y0, (size_t) n * 4u, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(hy1.data(), d_y1, (size_t) n * 4u, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        if (std::memcmp(hy0.data(), hy1.data(), (size_t) n * 4u) != 0) {
            std::fprintf(stderr, "FAIL IQ4_XS PreQ8 bit-exact parity (%dx%d)\n", n, k);
            return false;
        }
        CK(cudaFree(d_pq));
        CK(cudaFree(d_pd));

        CK(cudaFree(d_x));
        CK(cudaFree(d_bias));
        CK(cudaFree(d_y0));
        CK(cudaFree(d_y1));
        CK(cudaFree(d_raw));
        CK(cudaFree(d_pack));
    }

    std::printf("PARITY PASS IQ4_XS: max_mv_rel_l2=%.3e max_f16_err=%.3e\n", max_rel_all, max_f16_err);
    return true;
}

double bench_mv_us(const x3::Mat& m, int n_jobs, const float* d_x, float* d_y, int nc, cudaStream_t s) {
    std::vector<x3::MvJob> jobs((size_t) n_jobs);
    for (int i = 0; i < n_jobs; ++i) {
        jobs[(size_t) i].m = &m;
        jobs[(size_t) i].xf = d_x;
        jobs[(size_t) i].xf_cs = (size_t) m.k;
        jobs[(size_t) i].y = d_y;
        jobs[(size_t) i].y_cs = (size_t) m.n;
        jobs[(size_t) i].alpha = 1.0f;
        jobs[(size_t) i].ncol = nc;
    }
    for (int w = 0; w < 8; ++w) gg::mv(jobs.data(), n_jobs, s);
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const int iters = 60;
    CK(cudaEventRecord(e0, s));
    for (int it = 0; it < iters; ++it) gg::mv(jobs.data(), n_jobs, s);
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return (double) ms * 1000.0 / iters;
}

void bench_shape(const char* label, int n, int k, int n_jobs, cudaStream_t s) {
    std::vector<uint8_t> q8, iq4, iq4_p;
    make_q8_matrix(n, k, q8);
    make_iq4xs_matrix(n, k, iq4);
    iq4_p.resize(iq4.size());
    gg::imma4::repack_host(gg::iq::kIQ4_XS, iq4.data(), n, k, iq4_p.data());

    uint8_t *d_q8 = nullptr, *d_iq4 = nullptr, *d_iq4p = nullptr;
    CK(cudaMalloc(&d_q8, q8.size()));
    CK(cudaMemcpy(d_q8, q8.data(), q8.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_iq4, iq4.size()));
    CK(cudaMemcpy(d_iq4, iq4.data(), iq4.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_iq4p, iq4_p.size()));
    CK(cudaMemcpy(d_iq4p, iq4_p.data(), iq4_p.size(), cudaMemcpyHostToDevice));

    float *d_x = nullptr, *d_y = nullptr;
    CK(cudaMalloc(&d_x, (size_t) 16 * (size_t) k * 4u));
    CK(cudaMemset(d_x, 0, (size_t) 16 * (size_t) k * 4u));
    CK(cudaMalloc(&d_y, (size_t) 16 * (size_t) n * 4u));

    x3::Mat mq8{}, miq4{}, miq4m{};
    mq8.fmt = gg::kFmtQ8_0;
    mq8.raw = d_q8;
    mq8.n = n;
    mq8.k = k;
    mq8.ld = (int) (q8.size() / (size_t) n);
    miq4.fmt = gg::kFmtGG;
    miq4.gg_type = gg::iq::kIQ4_XS;
    miq4.raw = d_iq4;
    miq4.n = n;
    miq4.k = k;
    miq4.ld = (int) (iq4.size() / (size_t) n);
    miq4m = miq4;
    miq4m.fmt = gg::kFmtImma4;
    miq4m.raw = d_iq4p;

    std::printf("\n=== SHAPE %s (%dx%d x %d jobs | Q8=%.1fMB IQ4XS=%.1fMB) ===\n",
                label, n, k, n_jobs, (double) q8.size() / 1e6, (double) iq4.size() / 1e6);
    std::printf("  T |  Q8_0(us) | IQ4_dp4a | IQ4_IMMA | IMMA vs dp4a | IMMA vs Q8\n");
    for (int nc : {1, 2, 4, 5, 6, 8, 12, 16}) {
        const double t_q8 = bench_mv_us(mq8, n_jobs, d_x, d_y, nc, s);
        const double t_iq4 = bench_mv_us(miq4, n_jobs, d_x, d_y, nc, s);
        const double t_imma = bench_mv_us(miq4m, n_jobs, d_x, d_y, nc, s);
        std::printf(" %2d | %9.2f | %8.2f | %8.2f |      %6.2fx |    %6.2fx\n",
                    nc, t_q8, t_iq4, t_imma, t_iq4 / t_imma, t_q8 / t_imma);
    }

    CK(cudaFree(d_q8));
    CK(cudaFree(d_iq4));
    CK(cudaFree(d_iq4p));
    CK(cudaFree(d_x));
    CK(cudaFree(d_y));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0 || !gg::imma4::device_ok()) {
        std::vector<uint8_t> src(16u * 2u * gg::imma4::kIq4XsBlockBytes), dst(src.size());
        for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) (i * 37u + 13u);
        if (!gg::imma4::repack_host(gg::iq::kIQ4_XS, src.data(), 16, 512, dst.data())) return 1;
        gg::imma4::set_mode_override(2);
        const bool eligible = gg::imma4::shape_enabled(gg::iq::kIQ4_XS, 1024, 4096);
        gg::imma4::set_mode_override(-1);
        if (eligible) return 1;   // must stay disabled when no sm_80+ GPU is available
        std::printf("ds4_imma4_test: SKIP GPU kernels (requires CUDA sm_80+); host repack & fallback PASS\n");
        return 77;
    }

    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    if (!gg::prepare(s)) {
        std::fprintf(stderr, "gg::prepare failed\n");
        return 1;
    }
    if (!test_parity(s)) return 1;

    if (do_bench) {
        bench_shape("wq_b (PP4 full)", 32768, 1280, 1, s);
        bench_shape("wq_b (TP2 shard)", 16384, 1280, 1, s);
        bench_shape("wo_b (PP4 full)", 5120, 8192, 1, s);
        bench_shape("wo_b (TP2 shard)", 5120, 4096, 1, s);
        bench_shape("shexp w1+w3 (TP2)", 1280, 5120, 2, s);
        bench_shape("shexp w2 (TP2)", 5120, 1280, 1, s);
        bench_shape("wo_a (TP2 4x1024x4096)", 1024, 4096, 4, s);
    }

    CK(cudaStreamDestroy(s));
    std::printf("ds4_imma4_test: ALL PASS\n");
    return 0;
}
