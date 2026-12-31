// tests/ds4_fitq_gpu_test.cu - Exhaustive CUDA verification & real-silicon benchmark for FITQ 1.0 DS4 kernels.
//
// Verifies EVERY kernel in ds4_fitq.cu against ds4_fitq_cpu on both Ampere (sm_86) and Blackwell (sm_120):
//   1. fq::mv (T=1, 4, 16) across ALL 8 codes (plain8, t2..t6), rot_in up to 4096, rot_out in {1, 128}
//   2. fq::gemm_f32 & fq::gemm_f16 (rows=64, 256, beta=0 & beta=1)
//   3. fq::rows (FP16 & BF16 exact weight reconstruction vs cpu_mat_canon_f32) + fq::view slicing
//   4. fq::moe_gate_up + fq::moe_down (k=6, D=5120, TP4 uneven FF=512 & 640, shared gate_up in_signs, sh_out, cpu_part)
//   5. fq::win_experts (T=4 verify window, k=6, shared experts across tokens, mixed VRAM/CPU picks, sh_out)
//   6. fq::set_gate_up + fq::set_down (prefill grouped MoE, empty + busy experts, unfused & fused weighted scatter-add)
//   7. fq::engram_dequant_int8row/_f16 & fq::engram_dequant_packedrow_t4/_f16 vs ds4_fitq_format reference
//   8. Real DeepSeek-V4.1-Flash TP4 latency & effective GB/s benchmark

#include "ds4_fitq.cuh"
#include "ds4_fitq_cpu.hpp"
#include "ds4_fitq_format.hpp"
#include "ds4_fitq_pack.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

namespace fq = maya::ds4::fitq;
namespace x3 = maya::kernels::exl3;

namespace maya::ds4::graphs {
bool note(void (*)(), dim3, dim3, size_t, int, const unsigned short*, void* const*) { return false; }
}

static int g_fails = 0;

#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t _e = (x);                                                                 \
        if (_e != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA ERROR [%s:%d]: %s\n", __FILE__, __LINE__,              \
                         cudaGetErrorString(_e));                                             \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

#define CHECK(cond, msg, ...)                                                                 \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                        \
        }                                                                                     \
    } while (0)

static uint16_t f32_to_fp16(float f) {
    __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void fill_random_streams(int8_t code, int32_t N, int32_t K, std::vector<uint8_t>& buf, std::mt19937& rng) {
    buf.assign(fq::streams_bytes(code, N, K), 0);
    for (size_t i = 0; i < buf.size(); i += 4) {
        uint32_t v = rng();
        size_t n = std::min<size_t>(4, buf.size() - i);
        std::memcpy(buf.data() + i, &v, n);
    }
}

static double rel_rmse(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / std::max(den, 1e-12));
}

struct DevMat {
    uint8_t*  d_st = nullptr;
    uint16_t* d_sr = nullptr;
    uint32_t* d_is = nullptr;
    uint32_t* d_os = nullptr;
    fq::FitqMatDesc hm{}, dm{};
    x3::Mat mat{};
    std::vector<uint8_t>  st;
    std::vector<uint16_t> sr;
    std::vector<uint32_t> is, os;

    bool init(int8_t code, int N, int K, int rin, int rout, float unit, std::mt19937& rng) {
        fill_random_streams(code, N, K, st, rng);
        sr.resize((size_t) N);
        for (int i = 0; i < N; ++i) sr[(size_t) i] = f32_to_fp16(0.01f + 0.015f * (float) (rng() & 7u));
        is.resize((size_t) (K / 32));
        os.resize((size_t) (N / 32));
        for (auto& w : is) w = rng();
        for (auto& w : os) w = rng();

        if (cudaMalloc(&d_st, st.size()) != cudaSuccess) return false;
        if (cudaMalloc(&d_sr, sr.size() * 2) != cudaSuccess) return false;
        if (cudaMalloc(&d_is, is.size() * 4) != cudaSuccess) return false;
        if (cudaMalloc(&d_os, os.size() * 4) != cudaSuccess) return false;
        cudaMemcpy(d_st, st.data(), st.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sr, sr.data(), sr.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_is, is.data(), is.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_os, os.data(), os.size() * 4, cudaMemcpyHostToDevice);

        const fq::CodeInfo* ci = fq::code_spec(code);
        hm.streams   = st.data();
        hm.s_row     = sr.data();
        hm.in_signs  = rin > 1 ? is.data() : nullptr;
        hm.out_signs = rout > 1 ? os.data() : nullptr;
        hm.n         = N;
        hm.k         = K;
        hm.rot_in    = rin;
        hm.rot_out   = rout;
        hm.code      = code;
        hm.unit      = unit;
        hm.centre256 = ci ? ci->centre256 : 32768;

        dm = hm;
        dm.streams   = d_st;
        dm.s_row     = d_sr;
        dm.in_signs  = rin > 1 ? d_is : nullptr;
        dm.out_signs = rout > 1 ? d_os : nullptr;

        mat.fmt = fq::kFmtFITQ;
        mat.k   = K;
        mat.n   = N;
        mat.raw = &dm;
        return true;
    }

    ~DevMat() {
        if (d_st) cudaFree(d_st);
        if (d_sr) cudaFree(d_sr);
        if (d_is) cudaFree(d_is);
        if (d_os) cudaFree(d_os);
    }
};

int main() {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("ds4_fitq_gpu_test on %s (sm_%d%d, %.1f GiB)\n",
                prop.name, prop.major, prop.minor, (double) prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    if (!fq::prepare(s)) {
        std::fprintf(stderr, "fq::prepare failed\n");
        return 1;
    }
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // -----------------------------------------------------------------------
    // Test 1 & 2: All 8 codes across mv (T=1, 4, 16), gemm_f32 (beta=0/1), gemm_f16, rot_in up to 4096
    // -----------------------------------------------------------------------
    std::printf("[Test 1 & 2] All 8 codes: fq::mv (T=1,4,16), fq::gemm_f32 (beta=0/1), fq::gemm_f16...\n");
    struct DenseCase { int8_t code; int N; int K; int rin; int rout; float unit; };
    const DenseCase cases[] = {
        {fq::kPlain8, 256, 1024, 1024,   1, 1.0f},
        {fq::kT2,     256,  512,  256, 128, 0.030f},
        {fq::kT2p5,   256,  512,  512, 128, 0.025f},
        {fq::kT3,     256, 1024, 1024, 128, 0.0209f},
        {fq::kT3p5,   256,  512,  128, 128, 0.150f},
        {fq::kT4,     256, 4096, 4096, 128, 0.1202f},  // tests max rot_in=4096!
        {fq::kT5,     256,  512,  256, 128, 0.020f},
        {fq::kT6,     256,  512,    1,   1, 0.015f},   // tests rot_in=1, rot_out=1!
    };
    for (const auto& tc : cases) {
        DevMat m;
        CHECK(m.init(tc.code, tc.N, tc.K, tc.rin, tc.rout, tc.unit, rng), "DevMat init failed");
        for (int nt : {1, 4, 16, 64}) {
            std::vector<float> hx((size_t) nt * tc.K), href((size_t) nt * tc.N), hgpu((size_t) nt * tc.N);
            for (float& v : hx) v = nd(rng);
            fq::cpu_mat_a8(m.hm, hx.data(), tc.K, nt, href.data(), tc.N);

            float *dx = nullptr, *dy = nullptr;
            CK(cudaMalloc(&dx, hx.size() * 4));
            CK(cudaMalloc(&dy, hgpu.size() * 4));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            if (nt <= 16) {
                x3::MvJob j{};
                j.m = &m.mat; j.xf = dx; j.y = dy; j.ncol = nt; j.xf_cs = (size_t) tc.K; j.y_cs = (size_t) tc.N;
                CHECK(fq::mv(&j, 1, s), "fq::mv failed");
            } else {
                CHECK(fq::gemm_f32(m.mat, dx, tc.K, nt, dy, tc.N, 0.0f, s), "fq::gemm_f32 failed");
            }
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(hgpu.data(), dy, hgpu.size() * 4, cudaMemcpyDeviceToHost));
            double err = rel_rmse(hgpu, href);
            CHECK(err < 1e-4, "code=%s nt=%d err=%.6f", fq::code_name(tc.code), nt, err);

            // Also test gemm_f16 & beta=1.0 on nt=64
            if (nt == 64) {
                std::vector<uint16_t> hx16((size_t) nt * tc.K);
                std::vector<float> hx_f16_ref((size_t) nt * tc.K), href16((size_t) nt * tc.N);
                for (size_t i = 0; i < hx.size(); ++i) {
                    hx16[i] = f32_to_fp16(hx[i]);
                    hx_f16_ref[i] = fq::fp16_to_f32(hx16[i]);
                }
                fq::cpu_mat_a8(m.hm, hx_f16_ref.data(), tc.K, nt, href16.data(), tc.N);
                uint16_t* dx16 = nullptr;
                CK(cudaMalloc(&dx16, hx16.size() * 2));
                CK(cudaMemcpy(dx16, hx16.data(), hx16.size() * 2, cudaMemcpyHostToDevice));
                // Seed dy with 1.5f and test beta=1.0f accumulation!
                std::vector<float> seed(hgpu.size(), 1.5f);
                CK(cudaMemcpy(dy, seed.data(), seed.size() * 4, cudaMemcpyHostToDevice));
                CHECK(fq::gemm_f16(m.mat, dx16, tc.K, nt, dy, tc.N, 1.0f, s), "fq::gemm_f16 beta=1 failed");
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(hgpu.data(), dy, hgpu.size() * 4, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < href16.size(); ++i) href16[i] += 1.5f;
                double err16 = rel_rmse(hgpu, href16);
                CHECK(err16 < 1e-4, "gemm_f16 beta=1 code=%s err=%.6f", fq::code_name(tc.code), err16);
                cudaFree(dx16);
            }
            cudaFree(dx);
            cudaFree(dy);
        }
    }
    std::printf("  All 8 codes mv/gemm_f32/gemm_f16 (beta=0 & 1, rot_in=1..4096) OK!\n");

    // -----------------------------------------------------------------------
    // Test 3: fq::rows (FP16 & BF16 reconstruction) + fq::view slicing
    // -----------------------------------------------------------------------
    std::printf("[Test 3] fq::rows (FP16 & BF16 exact weight reconstruction) + fq::view...\n");
    const auto rows_rng = rng;
    for (int rot_out : {1, 128}) {
        rng = rows_rng;   // same weights and input for both paths of the column cast
        DevMat m;
        CHECK(m.init(fq::kT4, 256, 512, 256, rot_out, 0.1202f, rng), "DevMat rows init");
        std::vector<float> x(512);
        for (float& v : x) v = nd(rng);
        std::vector<float> yref(256);
        fq::cpu_mat_canon_f32(m.hm, x.data(), 512, 1, yref.data(), 256);

        uint16_t* dw = nullptr;
        CK(cudaMalloc(&dw, (size_t) 256 * 512 * 2));
        // FP16 reconstruction
        fq::rows(m.mat, dw, false, s);
        CK(cudaStreamSynchronize(s));
        std::vector<uint16_t> hw((size_t) 256 * 512);
        CK(cudaMemcpy(hw.data(), dw, hw.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> y16(256, 0.0f);
        for (int r = 0; r < 256; ++r)
            for (int c = 0; c < 512; ++c) y16[(size_t) r] += fq::fp16_to_f32(hw[(size_t) r * 512 + c]) * x[(size_t) c];
        double err16 = rel_rmse(y16, yref);
        // BF16 reconstruction
        fq::rows(m.mat, dw, true, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(hw.data(), dw, hw.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> ybf(256, 0.0f);
        for (int r = 0; r < 256; ++r)
            for (int c = 0; c < 512; ++c) ybf[(size_t) r] += bf16_to_f32(hw[(size_t) r * 512 + c]) * x[(size_t) c];
        double errbf = rel_rmse(ybf, yref);
        std::printf("  fq::rows rot_out=%d FP16 rel_rmse=%.6f, BF16 rel_rmse=%.6f\n", rot_out, err16, errbf);
        CHECK(err16 < 2e-3 && errbf < 8e-3, "fq::rows accuracy mismatch: f16=%.6f bf16=%.6f", err16, errbf);

        // fq::view slice [128, 256)
        fq::FitqMatDesc vd{};
        x3::Mat vmat = fq::view(m.mat, 128, 128, vd);
        float *dx = nullptr, *dy = nullptr;
        CK(cudaMalloc(&dx, 512 * 4));
        CK(cudaMalloc(&dy, 128 * 4));
        CK(cudaMemcpy(dx, x.data(), 512 * 4, cudaMemcpyHostToDevice));
        x3::MvJob j{};
        j.m = &vmat; j.xf = dx; j.y = dy; j.ncol = 1; j.xf_cs = 512; j.y_cs = 128;
        CHECK(fq::mv(&j, 1, s), "fq::mv on view failed");
        CK(cudaStreamSynchronize(s));
        std::vector<float> yv(128), yfull(256);
        CK(cudaMemcpy(yv.data(), dy, 128 * 4, cudaMemcpyDeviceToHost));
        fq::cpu_mat_a8(m.hm, x.data(), 512, 1, yfull.data(), 256);
        std::vector<float> yslice(yfull.begin() + 128, yfull.end());
        double errv = rel_rmse(yv, yslice);
        std::printf("  fq::view [128..256) vs full rel_rmse=%.6f\n", errv);
        CHECK(errv < 1e-5, "fq::view mismatch: %.6f", errv);
        cudaFree(dw); cudaFree(dx); cudaFree(dy);
    }

    // -----------------------------------------------------------------------
    // Test 4, 5, 6: Full DeepSeek-shaped MoE (moe_gate_up/down, win_experts, set_gate_up/down unfused & fused)
    // -----------------------------------------------------------------------
    std::printf("[Test 4, 5, 6] MoE (moe_gate_up/down, win_experts, set_gate_up/down unfused & fused)...\n");
    {
        const int D = 5120, FF = 640;   // exact TP4 rank-2/3 FFN shard width!
        const int n_exp = 8, k_exp = 6;
        const int8_t ecode[3] = {fq::kT3, fq::kT3, fq::kT3};
        const int32_t erin[3] = {1024, 1024, 128};
        const int32_t erout[3] = {128, 128, 128};
        const float eunit[3] = {0.0209f, 0.0209f, 0.0209f};
        const int32_t ec256[3] = {fq::code_spec(fq::kT3)->centre256, fq::code_spec(fq::kT3)->centre256, fq::code_spec(fq::kT3)->centre256};
        // Shared gate_up in_signs (exact AdrienBrault configuration!)
        const bool per_exp_in[3] = {false, false, true};
        fq::FitqExpertLayout hlay = fq::make_expert_layout(D, FF, ecode, erin, erout, eunit, ec256, per_exp_in);

        std::vector<uint32_t> h_gu_in((size_t) (D / 32));
        for (auto& w : h_gu_in) w = rng();
        uint32_t* d_gu_in = nullptr;
        CK(cudaMalloc(&d_gu_in, h_gu_in.size() * 4));
        CK(cudaMemcpy(d_gu_in, h_gu_in.data(), h_gu_in.size() * 4, cudaMemcpyHostToDevice));
        hlay.shared_in_signs[0] = h_gu_in.data();
        hlay.shared_in_signs[1] = h_gu_in.data();
        fq::FitqExpertLayout dlay = hlay;
        dlay.shared_in_signs[0] = d_gu_in;
        dlay.shared_in_signs[1] = d_gu_in;

        const size_t stride = (hlay.blob_bytes + 255u) & ~size_t{255};
        std::vector<uint8_t> hblobs((size_t) n_exp * stride, 0);
        for (int e = 0; e < n_exp; ++e) {
            uint8_t* b = hblobs.data() + (size_t) e * stride;
            for (int r = 0; r < 3; ++r) {
                const int nr = r < 2 ? FF : D, kr = r < 2 ? D : FF;
                std::vector<uint8_t> st;
                fill_random_streams(fq::kT3, nr, kr, st, rng);
                std::memcpy(b + hlay.off_streams[r], st.data(), st.size());
                uint16_t* sr = reinterpret_cast<uint16_t*>(b + hlay.off_s_row[r]);
                for (int i = 0; i < nr; ++i) sr[i] = f32_to_fp16(0.015f);
                uint32_t* os = reinterpret_cast<uint32_t*>(b + hlay.off_out_signs[r]);
                for (int i = 0; i < nr / 32; ++i) os[i] = rng();
                if (hlay.off_in_signs[r] != ~size_t{0}) {
                    uint32_t* is = reinterpret_cast<uint32_t*>(b + hlay.off_in_signs[r]);
                    for (int i = 0; i < kr / 32; ++i) is[i] = rng();
                }
            }
        }
        uint8_t* dblobs = nullptr;
        CK(cudaMalloc(&dblobs, hblobs.size()));
        CK(cudaMemcpy(dblobs, hblobs.data(), hblobs.size(), cudaMemcpyHostToDevice));

        // Compare the activation before down projection and its second A8 rounding.
        // Reuse the signed blob. A width of one ignores the corresponding sign words.
        {
            constexpr int rows = 33;
            std::vector<float> x(rows * D, 0.0f), y(D), got(FF);
            // An impulse has no ambiguous half-integer A8 rounding after the input FWHT.
            for (int r = 0; r < rows; ++r) x[r * D + 7] = 32.0f;
            const unsigned long long ptr = (unsigned long long) dblobs;
            unsigned long long* dptr = nullptr;
            int* dbounds = nullptr;
            float *dx = nullptr, *dh = nullptr;
            uint16_t* dh16 = nullptr;
            CK(cudaMalloc(&dptr, sizeof(ptr)));
            CK(cudaMalloc(&dbounds, 2 * sizeof(int)));
            CK(cudaMalloc(&dx, x.size() * sizeof(float)));
            CK(cudaMalloc(&dh, FF * sizeof(float)));
            CK(cudaMalloc(&dh16, rows * FF * sizeof(uint16_t)));
            CK(cudaMemcpy(dptr, &ptr, sizeof(ptr), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));

            const int widths[][2] = {{64, 128}, {32, 128}, {128, 64}, {1, 128}, {64, 1}};
            for (const auto& pair : widths) {
                const int gate = pair[0], up = pair[1];
                auto host = hlay, dev = dlay;
                host.rot_out[0] = dev.rot_out[0] = gate;
                host.rot_out[1] = dev.rot_out[1] = up;
                const float* xp = x.data();
                float* yp = y.data();
                fq::CpuExpertScratch scr;
                fq::cpu_expert_blob(host, hblobs.data(), D, FF, 10.0f, &xp, 1, &yp, scr);
                fq::MoeArgs ma{};
                ma.plan_ptr = dptr; ma.lay = dev; ma.k = 1; ma.n_embd = D; ma.n_ff = FF;
                fq::moe_gate_up(ma, dx, dh, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(got.data(), dh, FF * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK(rel_rmse(got, scr.act) < 1e-5, "moe_gate_up rot_out=%d/%d", gate, up);

                // Exercise the 16-, 32- and 64-row kernels, including partial tiles.
                for (int n : {7, 17, rows}) {
                    const int bounds[] = {0, n};
                    CK(cudaMemcpy(dbounds, bounds, sizeof(bounds), cudaMemcpyHostToDevice));
                    fq::SetArgs sa{};
                    sa.wbase = dblobs; sa.stride = stride; sa.lay = dev;
                    sa.n_exp = 1; sa.bounds = dbounds; sa.nrows = sa.max_rows = n;
                    sa.n_embd = D; sa.n_ff = FF;
                    CK(cudaMemsetAsync(dh16, 0, n * FF * sizeof(uint16_t), s));
                    fq::set_gate_up(sa, dx, D, nullptr, dh16, FF, s);
                    CK(cudaStreamSynchronize(s));
                    std::vector<uint16_t> result(n * FF);
                    CK(cudaMemcpy(result.data(), dh16, result.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
                    for (int r = 0; r < n; ++r) {
                        for (int j = 0; j < FF; ++j) got[j] = fq::fp16_to_f32(result[r * FF + j]);
                        CHECK(rel_rmse(got, scr.act) < 1e-3, "set_gate_up rot_out=%d/%d row %d/%d", gate, up, r, n);
                    }
                }
            }
            cudaFree(dptr); cudaFree(dbounds); cudaFree(dx); cudaFree(dh); cudaFree(dh16);
        }

        // --- Test 4: moe_gate_up + moe_down (k=6 with 1 CPU pick, sh_out, cpu_part) ---
        {
            std::vector<float> hx(D), hsh(D), hcpu(D), href(D, 0.0f), hgpu(D, 0.0f);
            for (float& v : hx) v = nd(rng);
            for (float& v : hsh) v = nd(rng) * 0.1f;
            for (float& v : hcpu) v = nd(rng) * 0.2f;
            const int picks[6] = {0, 2, 3, -1, 5, 7};
            const float wts[6] = {0.25f, 0.20f, 0.15f, 0.10f, 0.18f, 0.12f};
            unsigned long long hptr[6];
            fq::CpuExpertScratch scr;
            for (int d = 0; d < D; ++d) href[d] = hsh[d] + hcpu[d];
            for (int i = 0; i < 6; ++i) {
                if (picks[i] < 0) {
                    hptr[i] = 0ull;
                    continue;
                }
                hptr[i] = (unsigned long long) (dblobs + (size_t) picks[i] * stride);
                std::vector<float> ye(D);
                const float* xp = hx.data();
                float* yp = ye.data();
                fq::cpu_expert_blob(hlay, hblobs.data() + (size_t) picks[i] * stride, D, FF, 10.0f, &xp, 1, &yp, scr);
                for (int d = 0; d < D; ++d) href[d] += wts[i] * ye[d];
            }
            unsigned long long* dptr = nullptr;
            int* dflag = nullptr;
            float *dw = nullptr, *dx = nullptr, *dh = nullptr, *dsh = nullptr, *dcpu = nullptr, *dout = nullptr;
            CK(cudaMalloc(&dptr, 6 * 8)); CK(cudaMalloc(&dw, 6 * 4)); CK(cudaMalloc(&dflag, 4));
            CK(cudaMalloc(&dx, D * 4)); CK(cudaMalloc(&dh, 6 * FF * 4));
            CK(cudaMalloc(&dsh, D * 4)); CK(cudaMalloc(&dcpu, D * 4)); CK(cudaMalloc(&dout, D * 4));
            int one_i = 1;
            CK(cudaMemcpy(dptr, hptr, 6 * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, wts, 6 * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dflag, &one_i, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), D * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsh, hsh.data(), D * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dcpu, hcpu.data(), D * 4, cudaMemcpyHostToDevice));

            fq::MoeArgs ma{};
            ma.plan_ptr = dptr; ma.plan_w = dw; ma.cpu_part = dcpu; ma.cpu_flag = dflag;
            ma.lay = dlay; ma.k = 6; ma.n_embd = D; ma.n_ff = FF; ma.limit = 10.0f;
            fq::moe_gate_up(ma, dx, dh, s);
            fq::moe_down(ma, dh, dsh, dout, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(hgpu.data(), dout, D * 4, cudaMemcpyDeviceToHost));
            double err = rel_rmse(hgpu, href);
            std::printf("  [Test 4] moe_gate_up+moe_down (D=5120, FF=640, k=6, shared_in, sh+cpu) rel_rmse=%.6f\n", err);
            CHECK(err < 1e-4, "moe_gate_up/down mismatch: %.6f", err);
            cudaFree(dptr); cudaFree(dw); cudaFree(dflag); cudaFree(dx);
            cudaFree(dh); cudaFree(dsh); cudaFree(dcpu); cudaFree(dout);
        }

        // --- Test 5: win_experts (T=4 verify window, grouped experts shared across tokens) ---
        {
            const int T = 4;
            std::vector<float> hx((size_t) T * D), hsh((size_t) T * D), href((size_t) T * D, 0.0f), hgpu((size_t) T * D, 0.0f);
            for (float& v : hx) v = nd(rng);
            for (float& v : hsh) v = nd(rng) * 0.1f;
            // Construct plan[T][8] where several tokens share experts 0, 1, 2
            std::vector<unsigned long long> hplan((size_t) T * 8, 0ull);
            std::vector<float> hw((size_t) T * 8, 0.0f);
            std::vector<std::vector<int>> grp_ents(n_exp);
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < k_exp; ++i) {
                    int e = (t + i) % n_exp;
                    hplan[(size_t) t * 8 + i] = (unsigned long long) (dblobs + (size_t) e * stride);
                    hw[(size_t) t * 8 + i] = 0.1f + 0.03f * (float) i;
                    grp_ents[e].push_back(t * 8 + i);
                }
            }
            std::vector<unsigned long long> hgrp_ptr;
            std::vector<int> hgrp_start{0}, hgrp_ent;
            for (int e = 0; e < n_exp; ++e) {
                if (grp_ents[e].empty()) continue;
                hgrp_ptr.push_back((unsigned long long) (dblobs + (size_t) e * stride));
                for (int ent : grp_ents[e]) hgrp_ent.push_back(ent);
                hgrp_start.push_back((int) hgrp_ent.size());
            }
            const int n_grp = (int) hgrp_ptr.size();

            // CPU reference
            fq::CpuExpertScratch scr;
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < D; ++d) href[(size_t) t * D + d] = hsh[(size_t) t * D + d];
                for (int i = 0; i < k_exp; ++i) {
                    int e = (t + i) % n_exp;
                    std::vector<float> ye(D);
                    const float* xp = hx.data() + (size_t) t * D;
                    float* yp = ye.data();
                    fq::cpu_expert_blob(hlay, hblobs.data() + (size_t) e * stride, D, FF, 10.0f, &xp, 1, &yp, scr);
                    for (int d = 0; d < D; ++d) href[(size_t) t * D + d] += hw[(size_t) t * 8 + i] * ye[d];
                }
            }

            unsigned long long *dgrp_ptr = nullptr, *dplan = nullptr;
            int *dgrp_start = nullptr, *dgrp_ent = nullptr, *dn_grp = nullptr;
            float *dw = nullptr, *dx = nullptr, *dh = nullptr, *dpart = nullptr, *dsh = nullptr, *dout = nullptr;
            CK(cudaMalloc(&dgrp_ptr, (size_t) n_grp * 8));
            CK(cudaMalloc(&dgrp_start, (size_t) (n_grp + 1) * 4));
            CK(cudaMalloc(&dgrp_ent, hgrp_ent.size() * 4));
            CK(cudaMalloc(&dn_grp, 4));
            CK(cudaMalloc(&dplan, hplan.size() * 8));
            CK(cudaMalloc(&dw, hw.size() * 4));
            CK(cudaMalloc(&dx, hx.size() * 4));
            CK(cudaMalloc(&dh, (size_t) T * 8 * FF * 4));
            CK(cudaMalloc(&dpart, (size_t) T * 8 * D * 4));
            CK(cudaMalloc(&dsh, hsh.size() * 4));
            CK(cudaMalloc(&dout, hgpu.size() * 4));

            CK(cudaMemcpy(dgrp_ptr, hgrp_ptr.data(), (size_t) n_grp * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgrp_start, hgrp_start.data(), (size_t) (n_grp + 1) * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgrp_ent, hgrp_ent.data(), hgrp_ent.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dn_grp, &n_grp, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dplan, hplan.data(), hplan.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsh, hsh.data(), hsh.size() * 4, cudaMemcpyHostToDevice));

            fq::WinArgs wa{};
            wa.grp_ptr = dgrp_ptr; wa.grp_start = dgrp_start; wa.grp_ent = dgrp_ent; wa.n_groups = dn_grp;
            wa.plan_ptr = dplan; wa.plan_w = dw; wa.x = dx; wa.x_stride = (size_t) D;
            wa.h = dh; wa.part = dpart; wa.sh_out = dsh; wa.out = dout; wa.out_stride = (size_t) D;
            wa.lay = dlay; wa.T = T; wa.k = k_exp; wa.n_embd = D; wa.n_ff = FF; wa.limit = 10.0f;
            wa.max_groups = n_grp;
            CHECK(fq::win_experts(wa, s), "fq::win_experts failed");
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(hgpu.data(), dout, hgpu.size() * 4, cudaMemcpyDeviceToHost));
            double err = rel_rmse(hgpu, href);
            std::printf("  [Test 5] win_experts (T=4, D=5120, FF=640, k=6) rel_rmse=%.6f\n", err);
            CHECK(err < 1e-4, "win_experts mismatch: %.6f", err);
            cudaFree(dgrp_ptr); cudaFree(dgrp_start); cudaFree(dgrp_ent); cudaFree(dn_grp);
            cudaFree(dplan); cudaFree(dw); cudaFree(dx); cudaFree(dh); cudaFree(dpart); cudaFree(dsh); cudaFree(dout);
        }

        // --- Test 5b: win_experts T=12 where expert 0 is hit by ALL 12 tokens (tests multi-pass c0=0,8 + split-K!) ---
        {
            const int T = 12;
            std::vector<float> hx((size_t) T * D), hsh((size_t) T * D), href((size_t) T * D, 0.0f), hgpu((size_t) T * D, 0.0f);
            for (float& v : hx) v = nd(rng);
            for (float& v : hsh) v = nd(rng) * 0.1f;
            std::vector<unsigned long long> hplan((size_t) T * 8, 0ull);
            std::vector<float> hw((size_t) T * 8, 0.0f);
            std::vector<std::vector<int>> grp_ents(n_exp);
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < k_exp; ++i) {
                    int e = (i == 0) ? 0 : (1 + ((t + i) % (n_exp - 1)));
                    hplan[(size_t) t * 8 + i] = (unsigned long long) (dblobs + (size_t) e * stride);
                    hw[(size_t) t * 8 + i] = 0.1f + 0.02f * (float) i;
                    grp_ents[e].push_back(t * 8 + i);
                }
            }
            std::vector<unsigned long long> hgrp_ptr;
            std::vector<int> hgrp_start{0}, hgrp_ent;
            for (int e = 0; e < n_exp; ++e) {
                if (grp_ents[e].empty()) continue;
                hgrp_ptr.push_back((unsigned long long) (dblobs + (size_t) e * stride));
                for (int ent : grp_ents[e]) hgrp_ent.push_back(ent);
                hgrp_start.push_back((int) hgrp_ent.size());
            }
            const int n_grp = (int) hgrp_ptr.size();
            fq::CpuExpertScratch scr;
            for (int t = 0; t < T; ++t) {
                for (int d = 0; d < D; ++d) href[(size_t) t * D + d] = hsh[(size_t) t * D + d];
                for (int i = 0; i < k_exp; ++i) {
                    int e = (i == 0) ? 0 : (1 + ((t + i) % (n_exp - 1)));
                    std::vector<float> ye(D);
                    const float* xp = hx.data() + (size_t) t * D;
                    float* yp = ye.data();
                    fq::cpu_expert_blob(hlay, hblobs.data() + (size_t) e * stride, D, FF, 10.0f, &xp, 1, &yp, scr);
                    for (int d = 0; d < D; ++d) href[(size_t) t * D + d] += hw[(size_t) t * 8 + i] * ye[d];
                }
            }
            unsigned long long *dgrp_ptr = nullptr, *dplan = nullptr;
            int *dgrp_start = nullptr, *dgrp_ent = nullptr, *dn_grp = nullptr;
            float *dw = nullptr, *dx = nullptr, *dh = nullptr, *dpart = nullptr, *dsh = nullptr, *dout = nullptr;
            CK(cudaMalloc(&dgrp_ptr, (size_t) n_grp * 8));
            CK(cudaMalloc(&dgrp_start, (size_t) (n_grp + 1) * 4));
            CK(cudaMalloc(&dgrp_ent, hgrp_ent.size() * 4));
            CK(cudaMalloc(&dn_grp, 4));
            CK(cudaMalloc(&dplan, hplan.size() * 8));
            CK(cudaMalloc(&dw, hw.size() * 4));
            CK(cudaMalloc(&dx, hx.size() * 4));
            CK(cudaMalloc(&dh, (size_t) T * 8 * FF * 4));
            CK(cudaMalloc(&dpart, (size_t) T * 8 * D * 4));
            CK(cudaMalloc(&dsh, hsh.size() * 4));
            CK(cudaMalloc(&dout, hgpu.size() * 4));
            CK(cudaMemcpy(dgrp_ptr, hgrp_ptr.data(), (size_t) n_grp * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgrp_start, hgrp_start.data(), (size_t) (n_grp + 1) * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dgrp_ent, hgrp_ent.data(), hgrp_ent.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dn_grp, &n_grp, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dplan, hplan.data(), hplan.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dsh, hsh.data(), hsh.size() * 4, cudaMemcpyHostToDevice));
            fq::WinArgs wa{};
            wa.grp_ptr = dgrp_ptr; wa.grp_start = dgrp_start; wa.grp_ent = dgrp_ent; wa.n_groups = dn_grp;
            wa.plan_ptr = dplan; wa.plan_w = dw; wa.x = dx; wa.x_stride = (size_t) D;
            wa.h = dh; wa.part = dpart; wa.sh_out = dsh; wa.out = dout; wa.out_stride = (size_t) D;
            wa.lay = dlay; wa.T = T; wa.k = k_exp; wa.n_embd = D; wa.n_ff = FF; wa.limit = 10.0f;
            wa.max_groups = n_grp;
            CHECK(fq::win_experts(wa, s), "fq::win_experts T=12 failed");
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(hgpu.data(), dout, hgpu.size() * 4, cudaMemcpyDeviceToHost));
            double err = rel_rmse(hgpu, href);
            std::printf("  [Test 5b] win_experts (T=12, cnt=12 > 8, ks>1) rel_rmse=%.6f\n", err);
            CHECK(err < 1e-4, "win_experts T=12 mismatch: %.6f", err);
            cudaFree(dgrp_ptr); cudaFree(dgrp_start); cudaFree(dgrp_ent); cudaFree(dn_grp);
            cudaFree(dplan); cudaFree(dw); cudaFree(dx); cudaFree(dh); cudaFree(dpart); cudaFree(dsh); cudaFree(dout);
        }

        // --- Test 6: set_gate_up + set_down (prefill grouped MoE: unfused & fused weighted scatter-add) ---
        {
            const int T = 48;
            // Expert row counts including an empty expert (0) and busy experts (up to 40 rows)
            const int counts[8] = {0, 17, 40, 1, 33, 0, 29, 8};
            std::vector<int> bounds{0};
            std::vector<int> row_tok;
            std::vector<float> row_w;
            int max_rows = 0;
            for (int e = 0; e < n_exp; ++e) {
                max_rows = std::max(max_rows, counts[e]);
                for (int r = 0; r < counts[e]; ++r) {
                    row_tok.push_back((e * 13 + r * 7) % T);
                    row_w.push_back(0.05f + 0.02f * (float) (r & 7));
                }
                bounds.push_back((int) row_tok.size());
            }
            const int nrows = bounds.back();
            std::vector<float> hx((size_t) T * D);
            for (float& v : hx) v = nd(rng);

            // CPU reference for unfused rows[nrows, D] and fused acc[T, D]
            std::vector<float> href_rows((size_t) nrows * D, 0.0f), href_acc((size_t) T * D, 0.0f);
            fq::CpuExpertScratch scr;
            for (int e = 0; e < n_exp; ++e) {
                for (int r = bounds[e]; r < bounds[e + 1]; ++r) {
                    const float* xp = hx.data() + (size_t) row_tok[r] * D;
                    float* yp = href_rows.data() + (size_t) r * D;
                    fq::cpu_expert_blob(hlay, hblobs.data() + (size_t) e * stride, D, FF, 10.0f, &xp, 1, &yp, scr);
                    for (int d = 0; d < D; ++d) href_acc[(size_t) row_tok[r] * D + d] += row_w[r] * yp[d];
                }
            }

            int *dbounds = nullptr, *drtok = nullptr;
            uint16_t* dh16 = nullptr;
            float *dx = nullptr, *drw = nullptr, *dy = nullptr, *dacc = nullptr;
            CK(cudaMalloc(&dbounds, bounds.size() * 4));
            CK(cudaMalloc(&drtok, row_tok.size() * 4));
            CK(cudaMalloc(&drw, row_w.size() * 4));
            CK(cudaMalloc(&dx, hx.size() * 4));
            CK(cudaMalloc(&dh16, (size_t) nrows * FF * 2));
            CK(cudaMalloc(&dy, (size_t) nrows * D * 4));
            CK(cudaMalloc(&dacc, (size_t) T * D * 4));

            CK(cudaMemcpy(dbounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(drtok, row_tok.data(), row_tok.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(drw, row_w.data(), row_w.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(dacc, 0, (size_t) T * D * 4));

            fq::SetArgs sa{};
            sa.wbase = dblobs; sa.stride = stride; sa.lay = dlay;
            sa.n_exp = n_exp; sa.bounds = dbounds; sa.row0 = 0; sa.nrows = nrows; sa.max_rows = max_rows;
            sa.n_embd = D; sa.n_ff = FF; sa.limit = 10.0f;
            fq::set_gate_up(sa, dx, D, drtok, dh16, FF, s);
            fq::set_down(sa, dh16, FF, dy, D, s);
            sa.acc_tok = drtok;
            sa.acc_w   = drw;
            fq::set_down(sa, dh16, FF, dacc, D, s);
            CK(cudaStreamSynchronize(s));

            std::vector<float> hgpu_rows((size_t) nrows * D), hgpu_acc((size_t) T * D);
            CK(cudaMemcpy(hgpu_rows.data(), dy, hgpu_rows.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hgpu_acc.data(), dacc, hgpu_acc.size() * 4, cudaMemcpyDeviceToHost));
            double err_u = rel_rmse(hgpu_rows, href_rows);
            double err_f = rel_rmse(hgpu_acc, href_acc);
            std::printf("  [Test 6] set_gate_up+set_down (nrows=%d, empty+busy): unfused=%.6f, fused=%.6f\n",
                        nrows, err_u, err_f);
            // h16 intermediate introduces ~1e-3 FP16 rounding between gate_up and down
            CHECK(err_u < 3e-3 && err_f < 3e-3, "set_gate_up/down mismatch: unfused=%.6f fused=%.6f", err_u, err_f);

            cudaFree(dbounds); cudaFree(drtok); cudaFree(drw);
            cudaFree(dx); cudaFree(dh16); cudaFree(dy); cudaFree(dacc);
        }

        // --- Test 6b: FITQ C-row chunked multi-expert prompt batches with scratch guard canaries ---
        {
            const int T = 64;
            const int C = 64;   // per-launch scratch cap (C * FF halves for h16, C * D floats for y)
            const int k_exp = 3; // 3 experts per token => 192 total rows across 6 experts (> C)
            std::vector<std::vector<int>> exp_toks((size_t) n_exp);
            std::vector<std::vector<float>> exp_ws((size_t) n_exp);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < k_exp; ++k) {
                    const int e = (t + k * 2) % n_exp;
                    exp_toks[(size_t) e].push_back(t);
                    exp_ws[(size_t) e].push_back(0.2f + 0.15f * (float) k);
                }
            }
            std::vector<int> bounds{0}, row_tok;
            std::vector<float> row_w;
            for (int e = 0; e < n_exp; ++e) {
                for (size_t r = 0; r < exp_toks[(size_t) e].size(); ++r) {
                    row_tok.push_back(exp_toks[(size_t) e][r]);
                    row_w.push_back(exp_ws[(size_t) e][r]);
                }
                bounds.push_back((int) row_tok.size());
            }
            std::vector<float> hx((size_t) T * D);
            for (float& v : hx) v = nd(rng);

            std::vector<float> href_acc((size_t) T * D, 0.0f);
            fq::CpuExpertScratch scr;
            for (int e = 0; e < n_exp; ++e) {
                for (int r = bounds[e]; r < bounds[e + 1]; ++r) {
                    const float* xp = hx.data() + (size_t) row_tok[r] * D;
                    std::vector<float> ye((size_t) D);
                    float* yp = ye.data();
                    fq::cpu_expert_blob(hlay, hblobs.data() + (size_t) e * stride, D, FF, 10.0f, &xp, 1, &yp, scr);
                    for (int d = 0; d < D; ++d) href_acc[(size_t) row_tok[r] * D + d] += row_w[r] * ye[d];
                }
            }

            const size_t guard_elems = 1024;
            const uint16_t h16_canary = 0xBEEFu;
            const float y_canary = -99999.25f;
            int *dbounds = nullptr, *drtok = nullptr;
            uint16_t* dh16 = nullptr;
            float *dx = nullptr, *dy = nullptr;
            CK(cudaMalloc(&dbounds, bounds.size() * 4));
            CK(cudaMalloc(&drtok, row_tok.size() * 4));
            CK(cudaMalloc(&dx, hx.size() * 4));
            CK(cudaMalloc(&dh16, ((size_t) C * FF + guard_elems) * 2));
            CK(cudaMalloc(&dy, ((size_t) C * D + guard_elems) * 4));
            CK(cudaMemcpy(dbounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(drtok, row_tok.data(), row_tok.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            std::vector<uint16_t> h16_guard(guard_elems, h16_canary);
            std::vector<float> y_guard(guard_elems, y_canary);
            CK(cudaMemcpy(dh16 + (size_t) C * FF, h16_guard.data(), guard_elems * 2, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dy + (size_t) C * D, y_guard.data(), guard_elems * 4, cudaMemcpyHostToDevice));

            fq::set_prepare_x(dlay, dx, D, T, D, s);
            std::vector<float> hgpu_acc((size_t) T * D, 0.0f);
            std::vector<float> hbatch_y((size_t) C * D);
            int i0 = 0;
            while (i0 < n_exp) {
                int j = i0 + 1;
                while (j < n_exp && bounds[j + 1] - bounds[i0] <= C) ++j;
                const int a = bounds[i0], nr = bounds[j] - a;
                int mr = 0;
                for (int e = i0; e < j; ++e) mr = std::max(mr, bounds[e + 1] - bounds[e]);
                CHECK(nr <= C, "FITQ C-row batch exceeded C: %d > %d", nr, C);
                if (nr > 0) {
                    fq::SetArgs sa{};
                    sa.wbase = dblobs + (size_t) i0 * stride;
                    sa.stride = stride;
                    sa.lay = dlay;
                    sa.n_exp = j - i0;
                    sa.bounds = dbounds + i0;
                    sa.row0 = a;
                    sa.nrows = nr;
                    sa.max_rows = mr;
                    sa.n_embd = D;
                    sa.n_ff = FF;
                    sa.limit = 10.0f;
                    sa.x_prepared = true;
                    fq::set_gate_up(sa, dx, D, drtok + a, dh16, FF, s);
                    fq::set_down(sa, dh16, FF, dy, D, s);
                    CK(cudaStreamSynchronize(s));
                    CK(cudaMemcpy(hbatch_y.data(), dy, (size_t) nr * D * 4, cudaMemcpyDeviceToHost));
                    for (int r = 0; r < nr; ++r) {
                        const int tok = row_tok[(size_t) (a + r)];
                        const float rw = row_w[(size_t) (a + r)];
                        for (int d = 0; d < D; ++d)
                            hgpu_acc[(size_t) tok * D + d] += rw * hbatch_y[(size_t) r * D + d];
                    }
                }
                i0 = j;
            }
            std::vector<uint16_t> got_h16_g(guard_elems);
            std::vector<float> got_y_g(guard_elems);
            CK(cudaMemcpy(got_h16_g.data(), dh16 + (size_t) C * FF, guard_elems * 2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(got_y_g.data(), dy + (size_t) C * D, guard_elems * 4, cudaMemcpyDeviceToHost));
            int h16_corrupt = 0, y_corrupt = 0;
            for (size_t g = 0; g < guard_elems; ++g) {
                if (got_h16_g[g] != h16_canary) ++h16_corrupt;
                if (got_y_g[g] != y_canary) ++y_corrupt;
            }
            double err_c = rel_rmse(hgpu_acc, href_acc);
            std::printf("  [Test 6b] FITQ C-row multi-expert (T=%d, k=%d, C=%d): rel_rmse=%.6f, guard_corrupt=(%d,%d)\n",
                        T, k_exp, C, err_c, h16_corrupt, y_corrupt);
            CHECK(h16_corrupt == 0 && y_corrupt == 0, "FITQ C-row scratch guard corrupted: h16=%d y=%d",
                  h16_corrupt, y_corrupt);
            CHECK(err_c < 3e-3, "FITQ C-row multi-expert combine mismatch: %.6f", err_c);

            cudaFree(dbounds); cudaFree(drtok); cudaFree(dx); cudaFree(dh16); cudaFree(dy);
        }

        // -------------------------------------------------------------------
        // Test 8: Real DeepSeek-V4.1-Flash TP4 GPU Microbenchmark
        // -------------------------------------------------------------------
        std::printf("[Bench] DeepSeek-V4.1-Flash TP4 GPU latency & effective BW (%s):\n", prop.name);
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));
        {
            // Benchmark 1: Decode MoE (T=1, k=6, D=5120, FF=640, t3)
            const size_t expert_bytes = (size_t) 6 * hlay.blob_bytes;
            unsigned long long hptr[6];
            float hw[6] = {0.2f, 0.2f, 0.2f, 0.15f, 0.15f, 0.1f};
            for (int i = 0; i < 6; ++i) hptr[i] = (unsigned long long) (dblobs + (size_t) i * stride);
            unsigned long long* dptr = nullptr;
            float *dw = nullptr, *dx = nullptr, *dh = nullptr, *dout = nullptr;
            CK(cudaMalloc(&dptr, 6 * 8)); CK(cudaMalloc(&dw, 6 * 4));
            CK(cudaMalloc(&dx, D * 4)); CK(cudaMalloc(&dh, 6 * FF * 4)); CK(cudaMalloc(&dout, D * 4));
            CK(cudaMemcpy(dptr, hptr, 6 * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, hw, 6 * 4, cudaMemcpyHostToDevice));
            fq::MoeArgs ma{};
            ma.plan_ptr = dptr; ma.plan_w = dw; ma.lay = dlay; ma.k = 6; ma.n_embd = D; ma.n_ff = FF; ma.limit = 10.0f;
            for (int it = 0; it < 5; ++it) { fq::moe_gate_up(ma, dx, dh, s); fq::moe_down(ma, dh, nullptr, dout, s); }
            CK(cudaStreamSynchronize(s));
            const int iters = 50;
            CK(cudaEventRecord(ev0, s));
            for (int it = 0; it < iters; ++it) {
                fq::moe_gate_up(ma, dx, dh, s);
                fq::moe_down(ma, dh, nullptr, dout, s);
            }
            CK(cudaEventRecord(ev1, s));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= iters;
            double bw = ((double) expert_bytes / 1e9) / (ms / 1e3);
            std::printf("  MoE decode T=1 (6 experts TP4 FF=640, %.2f MB): %.3f ms/layer -> %.1f GB/s\n",
                        (double) expert_bytes / 1e6, ms, bw);
            cudaFree(dptr); cudaFree(dw); cudaFree(dx); cudaFree(dh); cudaFree(dout);
        }
        {
            // Benchmark 2: Dense mv (T=1 & T=4) on wq_b TP4 shard [8192, 1280] t4 and head TP4 shard [32320, 5120] plain8
            DevMat wqb, head;
            CHECK(wqb.init(fq::kT4, 8192, 1280, 256, 128, 0.1202f, rng), "wqb bench init");
            CHECK(head.init(fq::kPlain8, 32320, 5120, 1024, 1, 1.0f, rng), "head bench init");
            auto bench_mv = [&](const char* label, DevMat& m, int nt) {
                float *dx = nullptr, *dy = nullptr;
                cudaMalloc(&dx, (size_t) nt * m.hm.k * 4);
                cudaMalloc(&dy, (size_t) nt * m.hm.n * 4);
                x3::MvJob j{};
                j.m = &m.mat; j.xf = dx; j.y = dy; j.ncol = nt; j.xf_cs = (size_t) m.hm.k; j.y_cs = (size_t) m.hm.n;
                for (int it = 0; it < 5; ++it) fq::mv(&j, 1, s);
                cudaStreamSynchronize(s);
                const int iters = 50;
                cudaEventRecord(ev0, s);
                for (int it = 0; it < iters; ++it) fq::mv(&j, 1, s);
                cudaEventRecord(ev1, s);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                ms /= iters;
                double bw = ((double) m.st.size() / 1e9) / (ms / 1e3);
                std::printf("  mv %-22s T=%2d (%.2f MB): %.3f ms -> %.1f GB/s\n",
                            label, nt, (double) m.st.size() / 1e6, ms, bw);
                cudaFree(dx); cudaFree(dy);
            };
            bench_mv("wq_b [8192x1280 t4]", wqb, 1);
            bench_mv("wq_b [8192x1280 t4]", wqb, 4);
            bench_mv("wq_b [8192x1280 t4]", wqb, 6);
            bench_mv("head [32320x5120 p8]", head, 1);
            bench_mv("head [32320x5120 p8]", head, 4);
            bench_mv("head [32320x5120 p8]", head, 10);

            // Benchmark 2b: wo_b [5120x2048 t4] and wo_a batched 2x[1024x4096 t4] at T=6
            DevMat wob, woa0, woa1;
            CHECK(wob.init(fq::kT4, 5120, 2048, 128, 128, 0.1202f, rng), "wob bench init");
            CHECK(woa0.init(fq::kT4, 1024, 4096, 1024, 128, 0.1202f, rng), "woa0 bench init");
            CHECK(woa1.init(fq::kT4, 1024, 4096, 1024, 128, 0.1202f, rng), "woa1 bench init");
            bench_mv("wo_b [5120x2048 t4]", wob, 1);
            bench_mv("wo_b [5120x2048 t4]", wob, 6);
            {
                const int nt = 6;
                float *dx = nullptr, *dy = nullptr;
                cudaMalloc(&dx, (size_t) nt * 8192 * 4);
                cudaMalloc(&dy, (size_t) nt * 2048 * 4);
                x3::MvJob js[2] = {};
                js[0].m = &woa0.mat; js[0].xf = dx;        js[0].y = dy;        js[0].ncol = nt; js[0].xf_cs = 8192; js[0].y_cs = 2048;
                js[1].m = &woa1.mat; js[1].xf = dx + 4096; js[1].y = dy + 1024; js[1].ncol = nt; js[1].xf_cs = 8192; js[1].y_cs = 2048;
                for (int it = 0; it < 5; ++it) fq::mv(js, 2, s);
                cudaStreamSynchronize(s);
                cudaEventRecord(ev0, s);
                for (int it = 0; it < 50; ++it) fq::mv(js, 2, s);
                cudaEventRecord(ev1, s);
                cudaEventSynchronize(ev1);
                float ms_b = 0.0f;
                cudaEventElapsedTime(&ms_b, ev0, ev1);
                ms_b /= 50.0f;
                double bw = ((double) (woa0.st.size() + woa1.st.size()) / 1e9) / (ms_b / 1e3);
                std::printf("  mv %-22s T=%2d (%.2f MB): %.3f ms -> %.1f GB/s\n",
                            "wo_a 2x[1024x4096 t4]", nt, (double) (woa0.st.size() + woa1.st.size()) / 1e6, ms_b, bw);
                cudaFree(dx); cudaFree(dy);
            }

            // Benchmark 2c: win_experts T=6 (24 uniq) & T=10 (34 uniq, TP4 FF=640, t3)
            for (const auto& cfg : std::vector<std::pair<int, int>>{{6, 24}, {10, 34}}) {
                const int T = cfg.first, k6 = 8, n_uniq = cfg.second;
                const int n_exp_b = n_uniq;
                std::vector<uint8_t> hb((size_t) n_exp_b * stride, 0);
                for (int e = 0; e < n_exp_b; ++e) std::memcpy(hb.data() + (size_t) e * stride, hblobs.data() + (size_t) (e % n_exp) * stride, stride);
                uint8_t* db = nullptr;
                CK(cudaMalloc(&db, hb.size()));
                CK(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice));
                std::vector<unsigned long long> hplan((size_t) T * 8, 0ull), hgp((size_t) n_uniq);
                std::vector<float> hw((size_t) T * 8, 0.125f);
                std::vector<int> hgs{0}, hge;
                std::vector<std::vector<int>> ge(n_uniq);
                for (int t = 0; t < T; ++t) {
                    for (int i = 0; i < k6; ++i) {
                        int e = (t * 4 + i) % n_uniq;
                        hplan[(size_t) t * 8 + i] = (unsigned long long) (db + (size_t) e * stride);
                        ge[e].push_back(t * 8 + i);
                    }
                }
                for (int e = 0; e < n_uniq; ++e) {
                    hgp[e] = (unsigned long long) (db + (size_t) e * stride);
                    for (int ent : ge[e]) hge.push_back(ent);
                    hgs.push_back((int) hge.size());
                }
                unsigned long long *dp = nullptr, *dgp = nullptr;
                int *dgs = nullptr, *dge = nullptr, *dng = nullptr;
                float *dw = nullptr, *dx = nullptr, *dh = nullptr, *dpart = nullptr, *dsh = nullptr, *dout = nullptr;
                CK(cudaMalloc(&dp, hplan.size() * 8)); CK(cudaMalloc(&dgp, hgp.size() * 8));
                CK(cudaMalloc(&dgs, hgs.size() * 4)); CK(cudaMalloc(&dge, hge.size() * 4)); CK(cudaMalloc(&dng, 4));
                CK(cudaMalloc(&dw, hw.size() * 4)); CK(cudaMalloc(&dx, (size_t) T * D * 4));
                CK(cudaMalloc(&dh, (size_t) T * 8 * FF * 4)); CK(cudaMalloc(&dpart, (size_t) T * 8 * D * 4));
                CK(cudaMalloc(&dsh, (size_t) T * D * 4)); CK(cudaMalloc(&dout, (size_t) T * D * 4));
                CK(cudaMemcpy(dp, hplan.data(), hplan.size() * 8, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dgp, hgp.data(), hgp.size() * 8, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dgs, hgs.data(), hgs.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dge, hge.data(), hge.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dng, &n_uniq, 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
                fq::WinArgs wa{};
                wa.plan_ptr = dp; wa.plan_w = dw; wa.grp_ptr = dgp; wa.grp_start = dgs; wa.grp_ent = dge; wa.n_groups = dng;
                wa.lay = dlay; wa.x = dx; wa.h = dh; wa.part = dpart; wa.sh_out = dsh; wa.out = dout;
                wa.T = T; wa.k = k6; wa.max_groups = T * k6; wa.n_embd = D; wa.n_ff = FF; wa.limit = 10.0f;
                wa.do_experts = true; wa.do_combine = true;
                for (int it = 0; it < 5; ++it) fq::win_experts(wa, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaEventRecord(ev0, s));
                for (int it = 0; it < 30; ++it) fq::win_experts(wa, s);
                CK(cudaEventRecord(ev1, s));
                CK(cudaEventSynchronize(ev1));
                float ms_w = 0.0f;
                CK(cudaEventElapsedTime(&ms_w, ev0, ev1));
                ms_w /= 30.0f;
                double mb = (double) n_uniq * (double) hlay.blob_bytes / 1e6;
                std::printf("  win_experts T=%2d (%2d uniq, FF=640, %5.1f MB): %.3f ms -> %.1f GB/s\n",
                            T, n_uniq, mb, ms_w, (mb / 1e3) / (ms_w / 1e3));
                cudaFree(db); cudaFree(dp); cudaFree(dgp); cudaFree(dgs); cudaFree(dge); cudaFree(dng);
                cudaFree(dw); cudaFree(dx); cudaFree(dh); cudaFree(dpart); cudaFree(dsh); cudaFree(dout);
            }

            // Benchmark 2d: Prefill set_gate_up + set_down (64 experts x {64, 128} rows/exp, TP4 FF=640, D=5120, t3)
            for (int rpe : {64, 128}) {
                const int n_exp_p = 64;
                const int nrows_p = n_exp_p * rpe;
                const int T_p = 4096;
                std::vector<uint8_t> hb((size_t) n_exp_p * stride, 0);
                for (int e = 0; e < n_exp_p; ++e)
                    std::memcpy(hb.data() + (size_t) e * stride, hblobs.data() + (size_t) (e % n_exp) * stride, stride);
                std::vector<int> hbnd(n_exp_p + 1), hrtok(nrows_p);
                std::vector<float> hrw(nrows_p, 0.16f);
                for (int e = 0; e <= n_exp_p; ++e) hbnd[e] = e * rpe;
                for (int r = 0; r < nrows_p; ++r) hrtok[r] = (r * 37) % T_p;
                uint8_t* db = nullptr;
                int *dbnd = nullptr, *drtok = nullptr;
                uint16_t* dh16 = nullptr;
                float *dx = nullptr, *drw = nullptr, *dacc = nullptr;
                CK(cudaMalloc(&db, hb.size()));
                CK(cudaMalloc(&dbnd, hbnd.size() * 4));
                CK(cudaMalloc(&drtok, hrtok.size() * 4));
                CK(cudaMalloc(&drw, hrw.size() * 4));
                CK(cudaMalloc(&dx, (size_t) T_p * D * 4));
                CK(cudaMalloc(&dh16, (size_t) nrows_p * FF * 2));
                CK(cudaMalloc(&dacc, (size_t) T_p * D * 4));
                CK(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dbnd, hbnd.data(), hbnd.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(drtok, hrtok.data(), hrtok.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(drw, hrw.data(), hrw.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(dx, 0, (size_t) T_p * D * 4));
                CK(cudaMemset(dacc, 0, (size_t) T_p * D * 4));
                fq::set_prepare_x(dlay, dx, D, T_p, D, s);
                fq::SetArgs sa{};
                sa.wbase = db; sa.stride = stride; sa.lay = dlay;
                sa.n_exp = n_exp_p; sa.bounds = dbnd; sa.row0 = 0; sa.nrows = nrows_p; sa.max_rows = rpe;
                sa.n_embd = D; sa.n_ff = FF; sa.limit = 10.0f; sa.x_prepared = true;
                sa.acc_tok = drtok; sa.acc_w = drw;
                for (int it = 0; it < 3; ++it) {
                    fq::set_gate_up(sa, dx, D, drtok, dh16, FF, s);
                    fq::set_down(sa, dh16, FF, dacc, D, s);
                }
                CK(cudaStreamSynchronize(s));
                CK(cudaEventRecord(ev0, s));
                for (int it = 0; it < 10; ++it) fq::set_gate_up(sa, dx, D, drtok, dh16, FF, s);
                CK(cudaEventRecord(ev1, s));
                CK(cudaEventSynchronize(ev1));
                float ms_gu = 0.0f;
                CK(cudaEventElapsedTime(&ms_gu, ev0, ev1));
                ms_gu /= 10.0f;
                CK(cudaEventRecord(ev0, s));
                for (int it = 0; it < 10; ++it) fq::set_down(sa, dh16, FF, dacc, D, s);
                CK(cudaEventRecord(ev1, s));
                CK(cudaEventSynchronize(ev1));
                float ms_dn = 0.0f;
                CK(cudaEventElapsedTime(&ms_dn, ev0, ev1));
                ms_dn /= 10.0f;
                const float scale_8k = (49152.0f / (float) nrows_p);
                std::printf("  set_moe (64 exp x %3d rows=%4d, FF=640, t3): gu=%.3f ms, down=%.3f ms, tot=%.3f ms (est 8K/layer=%.1f ms)\n",
                            rpe, nrows_p, ms_gu, ms_dn, ms_gu + ms_dn, (ms_gu + ms_dn) * scale_8k);
                cudaFree(db); cudaFree(dbnd); cudaFree(drtok); cudaFree(drw);
                cudaFree(dx); cudaFree(dh16); cudaFree(dacc);
            }

            // Benchmark 3: Prefill IMMA gemm_f16 (rows=512 on wq_b [8192, 1280] t4)
            uint16_t* dx16 = nullptr;
            float* dy = nullptr;
            CK(cudaMalloc(&dx16, (size_t) 512 * 1280 * 2));
            CK(cudaMalloc(&dy, (size_t) 512 * 8192 * 4));
            for (int it = 0; it < 5; ++it) fq::gemm_f16(wqb.mat, dx16, 1280, 512, dy, 8192, 0.0f, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaEventRecord(ev0, s));
            for (int it = 0; it < 30; ++it) fq::gemm_f16(wqb.mat, dx16, 1280, 512, dy, 8192, 0.0f, s);
            CK(cudaEventRecord(ev1, s));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            ms /= 30.0f;
            double tops = (2.0 * 512.0 * 8192.0 * 1280.0 / 1e12) / (ms / 1e3);
            std::printf("  gemm_f16 wq_b rows=512 (t4): %.3f ms -> %.1f TOP/s\n", ms, tops);
            cudaFree(dx16); cudaFree(dy);
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cudaFree(dblobs);
        cudaFree(d_gu_in);
    }

    // -----------------------------------------------------------------------
    // Test 7: FITQ Engram dequant (int8row & packedrow_t4, f32 & f16)
    // -----------------------------------------------------------------------
    std::printf("[Test 7] FITQ Engram GPU dequant (int8row & packedrow_t4, F32 & F16)...\n");
    {
        const int nrows = 24, hd = 256;
        // int8row: [hd u8 | 2B fp16 scale] per row
        std::vector<uint8_t> hi8((size_t) nrows * (hd + 2));
        std::vector<float> ref_i8((size_t) nrows * hd);
        for (int r = 0; r < nrows; ++r) {
            uint8_t* row = hi8.data() + (size_t) r * (hd + 2);
            for (int c = 0; c < hd; ++c) row[c] = (uint8_t) (rng() & 255u);
            uint16_t sc = f32_to_fp16(0.05f + 0.01f * (float) (r & 7));
            std::memcpy(row + hd, &sc, 2);
            fq::decode_int8row_f32(row, sc, hd, ref_i8.data() + (size_t) r * hd);
        }
        uint8_t* di8 = nullptr;
        float* dout = nullptr;
        uint16_t* dout16 = nullptr;
        CK(cudaMalloc(&di8, hi8.size()));
        CK(cudaMalloc(&dout, ref_i8.size() * 4));
        CK(cudaMalloc(&dout16, ref_i8.size() * 2));
        CK(cudaMemcpy(di8, hi8.data(), hi8.size(), cudaMemcpyHostToDevice));
        fq::engram_dequant_int8row(di8, nrows, hd, dout, s);
        fq::engram_dequant_int8row_f16(di8, nrows, hd, dout16, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> got(ref_i8.size()), got16f(ref_i8.size());
        std::vector<uint16_t> got16(ref_i8.size());
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got16.data(), dout16, got16.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got16.size(); ++i) got16f[i] = fq::fp16_to_f32(got16[i]);
        double ei8 = rel_rmse(got, ref_i8), ei8_16 = rel_rmse(got16f, ref_i8);
        CHECK(ei8 < 1e-6 && ei8_16 < 1e-3, "engram int8row mismatch: f32=%.6f f16=%.6f", ei8, ei8_16);

        // packedrow_t4: [32 u32 words = 128B | 2B fp16 scale] per row
        const float unit = 0.12019884f;
        const size_t row_b = 128u + 2u;
        std::vector<uint8_t> hp4((size_t) nrows * row_b);
        std::vector<float> ref_p4((size_t) nrows * hd);
        for (int r = 0; r < nrows; ++r) {
            uint8_t* row = hp4.data() + (size_t) r * row_b;
            for (size_t i = 0; i < 128; i += 4) {
                uint32_t v = rng();
                std::memcpy(row + i, &v, 4);
            }
            uint16_t sc = f32_to_fp16(0.08f + 0.01f * (float) (r & 7));
            std::memcpy(row + 128, &sc, 2);
            fq::decode_packedrow_f32(fq::kT4, reinterpret_cast<const uint32_t*>(row), sc, unit, hd,
                                     ref_p4.data() + (size_t) r * hd);
        }
        uint8_t* dp4 = nullptr;
        CK(cudaMalloc(&dp4, hp4.size()));
        CK(cudaMemcpy(dp4, hp4.data(), hp4.size(), cudaMemcpyHostToDevice));
        fq::engram_dequant_packedrow_t4(dp4, nrows, hd, unit, dout, s);
        fq::engram_dequant_packedrow_t4_f16(dp4, nrows, hd, unit, dout16, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got16.data(), dout16, got16.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got16.size(); ++i) got16f[i] = fq::fp16_to_f32(got16[i]);
        double ep4 = rel_rmse(got, ref_p4), ep4_16 = rel_rmse(got16f, ref_p4);
        std::printf("  Engram int8row (f32=%.2e, f16=%.2e), packedrow_t4 (f32=%.2e, f16=%.2e)\n",
                    ei8, ei8_16, ep4, ep4_16);
        CHECK(ep4 < 1e-6 && ep4_16 < 1e-3, "engram packedrow_t4 mismatch: f32=%.6f f16=%.6f", ep4, ep4_16);

        cudaFree(di8); cudaFree(dp4); cudaFree(dout); cudaFree(dout16);
    }

    fq::shutdown_device();
    cudaStreamDestroy(s);
    if (g_fails == 0) {
        std::printf("ALL ds4_fitq_gpu_test CHECKS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "ds4_fitq_gpu_test FAILED (%d failures)\n", g_fails);
    return 1;
}
