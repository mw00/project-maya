// tests/ds4_ahead_pred_test.cu - CUDA unit test for WS2a (AheadPred loader/kernels) & WS2b (PreStage pull +
// stream_fetch skip_copy_mask + ExpertStore::try_pin_pinned non-mutation).
#include "ds4_ahead_pred.cuh"
#include "ds4_pcie.cuh"
#include "ds4_store.hpp"

#include <cmath>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace maya::ds4::graphs { bool note(void (*)(), dim3, dim3, size_t, int, const unsigned short*, void* const*) { return false; } }
using namespace maya::ds4;

static int g_fail = 0;
#define EXPECT(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

static uint16_t f2h(float v) {
    __half h = __float2half(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}
static float h2f(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

static void write_synthetic_pred(const std::string& path, int nl, int dim, int n_exp, int k_exp,
                                 int arch_id, int rank, int max_h,
                                 std::vector<std::vector<uint16_t>>& A_all,
                                 std::vector<std::vector<uint16_t>>& ab_all,
                                 std::vector<std::vector<std::vector<uint16_t>>>& B_all,
                                 std::vector<std::vector<std::vector<uint16_t>>>& bb_all) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    EXPECT(f != nullptr);
    AheadPredHeader h{};
    std::memcpy(h.magic, "MAYAAH01", 8);
    h.version = 1;
    h.nl = (uint32_t) nl;
    h.dim = (uint32_t) dim;
    h.n_exp = (uint32_t) n_exp;
    h.k_exp = (uint32_t) k_exp;
    h.arch_id = (uint32_t) arch_id;
    h.feat_id = 2;
    h.rank = (uint32_t) rank;
    h.max_horizon = (uint32_t) max_h;
    h.has_pre = 0;
    h.dtype = 1;
    h.flags = (arch_id == 4) ? 1u : 0u;
    h.pre_rank = 0;
    std::fwrite(&h, 1, sizeof(h), f);

    A_all.resize(nl); ab_all.resize(nl); B_all.resize(nl); bb_all.resize(nl);
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto rf = [&]() -> float {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return ((float) (rng & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    };
    for (int il = 0; il < nl; ++il) {
        const uint32_t Hl = (uint32_t) std::min(max_h, nl - 1 - il);
        const uint32_t rec[2] = {(uint32_t) il, Hl};
        std::fwrite(rec, 4, 2, f);
        if (Hl > 0) {
            A_all[il].resize((size_t) rank * dim);
            ab_all[il].resize((size_t) rank);
            for (auto& v : A_all[il]) v = f2h(rf());
            for (auto& v : ab_all[il]) v = f2h(rf());
            std::fwrite(A_all[il].data(), 2, A_all[il].size(), f);
            std::fwrite(ab_all[il].data(), 2, ab_all[il].size(), f);
            B_all[il].resize(Hl);
            bb_all[il].resize(Hl);
            for (uint32_t a = 0; a < Hl; ++a) {
                B_all[il][a].resize((size_t) n_exp * rank);
                bb_all[il][a].resize((size_t) n_exp);
                for (auto& v : B_all[il][a]) v = f2h(rf());
                for (auto& v : bb_all[il][a]) v = f2h(rf());
                std::fwrite(B_all[il][a].data(), 2, B_all[il][a].size(), f);
                std::fwrite(bb_all[il][a].data(), 2, bb_all[il][a].size(), f);
            }
        }
    }
    std::fclose(f);
}

static void test_ahead_pred_loader_and_kernels(const std::string& tmp_dir) {
    const int nl = 5, dim = 256, n_exp = 64, k_exp = 6, rank = 32, max_h = 3, ldy = 128;
    std::vector<int> ldev(nl, 0), cdevs = {0};
    std::string err;

    // 1. Missing & corrupt file resilience
    {
        AheadPred ap;
        EXPECT(!ap.load(tmp_dir + "/nonexistent.bin", nl, dim, n_exp, 8, ldev, cdevs, err));
        EXPECT(!ap.active());
        const std::string badp = tmp_dir + "/bad_magic.bin";
        std::FILE* f = std::fopen(badp.c_str(), "wb");
        const char z[64] = "NOTMAGIC";
        std::fwrite(z, 1, 64, f);
        std::fclose(f);
        EXPECT(!ap.load(badp, nl, dim, n_exp, 8, ldev, cdevs, err));
        EXPECT(!ap.active());
    }

    // 2. Test both M2 (non-residual) and M4 (residual) against CPU FP32 reference across T=1, 4 and H=1..3
    for (int arch_id : {2, 4}) {
        const std::string pp = tmp_dir + "/pred_m" + std::to_string(arch_id) + ".bin";
        std::vector<std::vector<uint16_t>> A_all, ab_all;
        std::vector<std::vector<std::vector<uint16_t>>> B_all, bb_all;
        write_synthetic_pred(pp, nl, dim, n_exp, k_exp, arch_id, rank, max_h, A_all, ab_all, B_all, bb_all);

        AheadPred ap;
        EXPECT(ap.load(pp, nl, dim, n_exp, 8, ldev, cdevs, err));
        EXPECT(ap.active());
        EXPECT(ap.is_residual() == (arch_id == 4));
        EXPECT(ap.max_horizon() == max_h);
        // Geometry mismatch refused cleanly
        AheadPred bad_geo;
        EXPECT(!bad_geo.load(pp, nl + 1, dim, n_exp, 8, ldev, cdevs, err));
        // Truncated file refused cleanly
        {
            const std::string tp = tmp_dir + "/trunc.bin";
            std::FILE* fi = std::fopen(pp.c_str(), "rb");
            std::FILE* fo = std::fopen(tp.c_str(), "wb");
            std::vector<uint8_t> buf(512);
            size_t nr = std::fread(buf.data(), 1, buf.size(), fi);
            std::fwrite(buf.data(), 1, nr, fo);
            std::fclose(fi); std::fclose(fo);
            AheadPred tr;
            EXPECT(!tr.load(tp, nl, dim, n_exp, 8, ldev, cdevs, err));
        }

        for (int T : {1, 4}) {
            std::vector<float> hx((size_t) T * dim);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.5f * std::sin(0.13f * (float) i);
            float *dx = nullptr, *dout = nullptr;
            cudaMalloc(&dx, hx.size() * 4);
            cudaMalloc(&dout, (size_t) T * ldy * 4);
            cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);

            const int il = 0;
            ap.run_trunk(il, dx, T, nullptr);
            for (int a = 1; a <= max_h; ++a) {
                std::vector<float> hbase((size_t) T * ldy, 0.0f);
                for (int t = 0; t < T; ++t)
                    for (int e = 0; e < n_exp; ++e) hbase[(size_t) t * ldy + e] = 0.3f * (float) (t + 1) - 0.01f * (float) e;
                cudaMemcpy(dout, hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice);
                std::vector<float> hgb((size_t) n_exp);
                for (int e = 0; e < n_exp; ++e) hgb[(size_t) e] = 0.1f * std::cos(0.3f * (float) e);
                float* dgb = nullptr;
                cudaMalloc(&dgb, (size_t) n_exp * 4);
                cudaMemcpy(dgb, hgb.data(), (size_t) n_exp * 4, cudaMemcpyHostToDevice);
                ap.run_head(il, a, dout, ldy, T, nullptr, dgb);
                cudaDeviceSynchronize();
                std::vector<float> hgot((size_t) T * ldy);
                cudaMemcpy(hgot.data(), dout, hgot.size() * 4, cudaMemcpyDeviceToHost);
                cudaFree(dgb);

                // CPU reference (exact sqrt(softplus(base)) + gate_bias + delta for arch_id == 4)
                double max_err = 0.0;
                for (int t = 0; t < T; ++t) {
                    std::vector<float> hid((size_t) rank, 0.0f);
                    for (int r = 0; r < rank; ++r) {
                        float s = h2f(ab_all[il][(size_t) r]);
                        for (int c = 0; c < dim; ++c) s += h2f(A_all[il][(size_t) r * dim + c]) * hx[(size_t) t * dim + c];
                        hid[(size_t) r] = s / (1.0f + std::exp(-s));
                    }
                    for (int e = 0; e < n_exp; ++e) {
                        float s = h2f(bb_all[il][(size_t) (a - 1)][(size_t) e]);
                        for (int r = 0; r < rank; ++r) s += h2f(B_all[il][(size_t) (a - 1)][(size_t) e * rank + r]) * hid[(size_t) r];
                        float base_sc = 0.0f;
                        if (arch_id == 4) {
                            const float lg = hbase[(size_t) t * ldy + e];
                            const float sp = lg > 20.0f ? lg : std::log1p(std::exp(lg));
                            base_sc = std::sqrt(sp) + hgb[(size_t) e];
                        }
                        const float ref = base_sc + s;
                        max_err = std::max(max_err, (double) std::fabs(ref - hgot[(size_t) t * ldy + e]));
                    }
                }
                EXPECT(max_err < 1e-3);
            }
            cudaFree(dx);
            cudaFree(dout);
        }
    }
    // NB2: invalid arch_id and feat_id rejection
    {
        const std::string bad_arch = tmp_dir + "/bad_arch.bin";
        AheadPredHeader bh{};
        std::memcpy(bh.magic, "MAYAAH01", 8);
        bh.version = 1; bh.nl = 2; bh.dim = 16; bh.n_exp = 8; bh.k_exp = 2;
        bh.arch_id = 9; bh.feat_id = 2; bh.rank = 4; bh.max_horizon = 1; bh.dtype = 1;
        FILE* bf = std::fopen(bad_arch.c_str(), "wb");
        std::fwrite(&bh, 1, sizeof(bh), bf); std::fclose(bf);
        AheadPred bp; std::string berr;
        EXPECT(!bp.load(bad_arch, 2, 16, 8, 4, {0, 0}, {0}, berr));
        bh.arch_id = 4; bh.feat_id = 1;
        bf = std::fopen(bad_arch.c_str(), "wb");
        std::fwrite(&bh, 1, sizeof(bh), bf); std::fclose(bf);
        EXPECT(!bp.load(bad_arch, 2, 16, 8, 4, {0, 0}, {0}, berr));
    }
    // NB1: dim % 4 != 0 scalar fallback parity (dim = 18)
    {
        const int dim_odd = 18, rk = 4, ne = 8, T_odd = 2;
        const std::string odd_p = tmp_dir + "/odd_dim.bin";
        AheadPredHeader oh{};
        std::memcpy(oh.magic, "MAYAAH01", 8);
        oh.version = 1; oh.nl = 2; oh.dim = dim_odd; oh.n_exp = ne; oh.k_exp = 2;
        oh.arch_id = 2; oh.feat_id = 2; oh.rank = rk; oh.max_horizon = 1; oh.dtype = 1; oh.flags = 0;
        std::vector<uint16_t> Aw(rk * dim_odd), Ab(rk), Bw(ne * rk), Bb(ne);
        for (size_t i = 0; i < Aw.size(); ++i) Aw[i] = f2h(0.1f * ((int)(i % 7) - 3));
        for (size_t i = 0; i < Ab.size(); ++i) Ab[i] = f2h(0.05f * (int)i);
        for (size_t i = 0; i < Bw.size(); ++i) Bw[i] = f2h(0.2f * ((int)(i % 5) - 2));
        for (size_t i = 0; i < Bb.size(); ++i) Bb[i] = f2h(-0.1f * (int)i);
        FILE* of = std::fopen(odd_p.c_str(), "wb");
        std::fwrite(&oh, 1, sizeof(oh), of);
        uint32_t rec0[2] = {0, 1}; std::fwrite(rec0, 4, 2, of);
        std::fwrite(Aw.data(), 2, Aw.size(), of); std::fwrite(Ab.data(), 2, Ab.size(), of);
        std::fwrite(Bw.data(), 2, Bw.size(), of); std::fwrite(Bb.data(), 2, Bb.size(), of);
        uint32_t rec1[2] = {1, 0}; std::fwrite(rec1, 4, 2, of);
        std::fclose(of);
        AheadPred op; std::string oerr;
        EXPECT(op.load(odd_p, 2, dim_odd, ne, 4, {0, 0}, {0}, oerr));
        std::vector<float> hx(T_odd * dim_odd);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.25f * ((int)(i % 9) - 4);
        float *dx = nullptr, *dy = nullptr;
        cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&dy, T_odd * 16 * 4);
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(dy, 0, T_odd * 16 * 4);
        op.run_trunk(0, dx, T_odd, 0);
        op.run_head(0, 1, dy, 16, T_odd, 0, nullptr);
        cudaDeviceSynchronize();
        EXPECT(cudaGetLastError() == cudaSuccess);
        std::vector<float> hy(T_odd * 16);
        cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < T_odd; ++t) {
            std::vector<float> hid(rk);
            for (int r = 0; r < rk; ++r) {
                float s = __half2float(*reinterpret_cast<const __half*>(&Ab[r]));
                for (int d = 0; d < dim_odd; ++d)
                    s += __half2float(*reinterpret_cast<const __half*>(&Aw[r * dim_odd + d])) * hx[t * dim_odd + d];
                hid[r] = s / (1.0f + std::exp(-s));
            }
            for (int e = 0; e < ne; ++e) {
                float s = __half2float(*reinterpret_cast<const __half*>(&Bb[e]));
                for (int r = 0; r < rk; ++r)
                    s += __half2float(*reinterpret_cast<const __half*>(&Bw[e * rk + r])) * hid[r];
                EXPECT(std::fabs(hy[t * 16 + e] - s) < 2e-3f);
            }
        }
        cudaFree(dx); cudaFree(dy);
    }
    std::printf("  test_ahead_pred_loader_and_kernels: OK\n");
}

static void test_prestage_and_skip_copy_mask() {
    // 1. Test prestage_pull_kernel byte-exact copy (contig=1 AND contig=0 3-matrix layout)
    pcie::Mats lm;
    lm.off[0] = 0;       lm.bytes[0] = 4096;
    lm.off[1] = 4096;    lm.bytes[1] = 4096;
    lm.off[2] = 8192;    lm.bytes[2] = 8192;
    const size_t blob = 16384;

    uint8_t *h_src0 = nullptr, *h_src1 = nullptr, *h_normal = nullptr;
    cudaHostAlloc(&h_src0, blob, cudaHostAllocMapped);
    cudaHostAlloc(&h_src1, blob + 4096, cudaHostAllocMapped);  // non-contiguous matrices for exp1
    cudaHostAlloc(&h_normal, blob, cudaHostAllocMapped);
    for (size_t i = 0; i < blob; ++i) {
        h_src0[i] = (uint8_t) ((i * 37 + 11) & 0xFF);
        h_normal[i] = (uint8_t) ((i * 73 + 5) & 0xFF);
    }
    for (size_t i = 0; i < blob + 4096; ++i) h_src1[i] = (uint8_t) ((i * 53 + 29) & 0xFF);

    void *dp_src0 = nullptr, *dp_src1 = nullptr, *dp_norm = nullptr;
    cudaHostGetDevicePointer(&dp_src0, h_src0, 0);
    cudaHostGetDevicePointer(&dp_src1, h_src1, 0);
    cudaHostGetDevicePointer(&dp_norm, h_normal, 0);

    uint8_t *d_pre0 = nullptr, *d_pre1 = nullptr, *d_stg = nullptr;
    cudaMalloc(&d_pre0, blob);
    cudaMalloc(&d_pre1, blob);
    cudaMalloc(&d_stg, blob * 4);
    cudaMemset(d_pre0, 0, blob);
    cudaMemset(d_pre1, 0, blob);
    cudaMemset(d_stg, 0, blob * 4);

    pcie::PrePull* pp = nullptr;
    cudaHostAlloc(&pp, sizeof(pcie::PrePull), cudaHostAllocMapped);
    std::memset(pp, 0, sizeof(pcie::PrePull));
    unsigned* d_pflag = nullptr;
    cudaMalloc(&d_pflag, 4 * sizeof(unsigned));
    cudaMemset(d_pflag, 0, 4 * sizeof(unsigned));

    const unsigned seq = 7u;
    pp->n = 2;
    // exp 0: contiguous
    pp->mat[0][0] = (unsigned long long) dp_src0 + lm.off[0];
    pp->mat[0][1] = (unsigned long long) dp_src0 + lm.off[1];
    pp->mat[0][2] = (unsigned long long) dp_src0 + lm.off[2];
    pp->dst[0] = (unsigned long long) d_pre0;
    pp->contig[0] = 1;
    // exp 1: non-contiguous (matrix 2 shifted by +2048 bytes!)
    pp->mat[1][0] = (unsigned long long) dp_src1 + 0;
    pp->mat[1][1] = (unsigned long long) dp_src1 + 4096;
    pp->mat[1][2] = (unsigned long long) dp_src1 + 8192 + 2048;
    pp->dst[1] = (unsigned long long) d_pre1;
    pp->contig[1] = 0;
    pp->ready = seq;

    pcie::prestage_pull(pp, seq, d_pflag, lm, 6, nullptr);
    cudaDeviceSynchronize();
    EXPECT(pp->done == seq);

    std::vector<uint8_t> got0(blob), got1(blob);
    cudaMemcpy(got0.data(), d_pre0, blob, cudaMemcpyDeviceToHost);
    cudaMemcpy(got1.data(), d_pre1, blob, cudaMemcpyDeviceToHost);
    EXPECT(std::memcmp(got0.data(), h_src0, blob) == 0);
    EXPECT(std::memcmp(got1.data(), h_src1, 8192) == 0);
    EXPECT(std::memcmp(got1.data() + 8192, h_src1 + 8192 + 2048, 8192) == 0);

    // 2. Test stream_fetch_kernel with skip_copy_mask (both T=1 and T=4, mixed and skip-only!)
    pcie::Pull* pull = nullptr;
    cudaHostAlloc(&pull, sizeof(pcie::Pull), cudaHostAllocMapped);
    unsigned* dflag = nullptr;
    cudaMalloc(&dflag, pcie::kPullFlags * sizeof(unsigned));
    cudaMemset(dflag, 0, pcie::kPullFlags * sizeof(unsigned));

    // Case A: T=4 window, slot 0 = normal copy (h_normal -> d_stg), slot 1 = PreStage skip_copy (d_pre0)
    unsigned long long* d_wplan = nullptr;
    cudaMalloc(&d_wplan, 32 * sizeof(unsigned long long));
    cudaMemset(d_wplan, 0, 32 * sizeof(unsigned long long));
    std::memset(pull, 0, sizeof(pcie::Pull));
    for (int e = 0; e < pcie::kPullEnt; ++e) pull->ent[e] = -1;
    pull->src[0] = (unsigned long long) dp_norm;
    for (int r = 0; r < 3; ++r) {
        pull->mat[0][r] = (unsigned long long) dp_norm + lm.off[r];
        pull->ready[0][r] = 11u;
    }
    pull->dst[0] = (unsigned long long) d_stg;
    // slot 1: skip_copy_mask set, src[1]=0, dst[1]=d_pre0
    pull->src[1] = 0ull;
    pull->dst[1] = (unsigned long long) d_pre0;
    pull->skip_copy_mask = (1u << 1);
    pull->ent[0] = 0;  // tok0 pick0 -> normal slot 0
    pull->ent[9] = 1;  // tok1 pick1 -> PreStage slot 1
    pull->seq = 11u;
    pcie::stream_fetch_win(pull, 11u, dflag, d_stg, blob, lm, true, d_wplan, 4, 8, nullptr);
    cudaDeviceSynchronize();
    EXPECT(pull->done == 11u);
    std::vector<unsigned long long> hwplan(32);
    cudaMemcpy(hwplan.data(), d_wplan, 32 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    EXPECT(hwplan[0] == (unsigned long long) d_stg);
    EXPECT(hwplan[9] == (unsigned long long) d_pre0);
    // Verify d_stg copied h_normal bit-exact AND d_pre0 stayed untouched bit-exact
    std::vector<uint8_t> stg_got(blob), pre_chk(blob);
    cudaMemcpy(stg_got.data(), d_stg, blob, cudaMemcpyDeviceToHost);
    cudaMemcpy(pre_chk.data(), d_pre0, blob, cudaMemcpyDeviceToHost);
    EXPECT(std::memcmp(stg_got.data(), h_normal, blob) == 0);
    EXPECT(std::memcmp(pre_chk.data(), h_src0, blob) == 0);

    // Case B: T=1 token path, skip_copy_mask ONLY (ns_zc == 0, pick 2 = PreStage d_pre1)
    unsigned long long *d_plan = nullptr, *d_plan2 = nullptr;
    cudaMalloc(&d_plan, 8 * sizeof(unsigned long long));
    cudaMalloc(&d_plan2, 8 * sizeof(unsigned long long));
    cudaMemset(d_plan, 0, 8 * sizeof(unsigned long long));
    cudaMemset(d_plan2, 0, 8 * sizeof(unsigned long long));
    std::memset(pull, 0, sizeof(pcie::Pull));
    pull->dst[2] = (unsigned long long) d_pre1;
    pull->skip_copy_mask = (1u << 2);
    pull->seq = 12u;
    pcie::stream_fetch(pull, 12u, dflag, d_stg, blob, lm, true, d_plan, d_plan2, 6, 8, nullptr);
    cudaDeviceSynchronize();
    EXPECT(pull->done == 12u);
    unsigned long long hp[8], hp2[8];
    cudaMemcpy(hp, d_plan, 8 * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(hp2, d_plan2, 8 * 8, cudaMemcpyDeviceToHost);
    EXPECT(hp[2] == (unsigned long long) d_pre1 && hp2[2] == (unsigned long long) d_pre1);
    EXPECT(hp[0] == 0ull && hp2[0] == 0ull);

    // NB8: verify stream_fetch_win skip_copy_mask on the non-fast (s_fast == 0, non-contiguous 3-mat) path
    {
        pcie::Mats m_nf{};
        m_nf.bytes[0] = 256; m_nf.bytes[1] = 256; m_nf.bytes[2] = 256;
        m_nf.off[0] = 0; m_nf.off[1] = 512; m_nf.off[2] = 1024; // non-contiguous offsets force s_fast == 0
        std::memset(pull, 0, sizeof(pcie::Pull));
        for (int e = 0; e < pcie::kPullEnt; ++e) pull->ent[e] = -1;
        pull->skip_copy_mask = (1u << 1);
        pull->src[0] = (unsigned long long) dp_norm;
        pull->mat[0][0] = (unsigned long long) dp_norm + 0;
        pull->mat[0][1] = (unsigned long long) dp_norm + 512;
        pull->mat[0][2] = (unsigned long long) dp_norm + 1024;
        pull->dst[0] = 0ull;
        pull->dst[1] = (unsigned long long) d_pre0;
        pull->ent[0] = 0;
        pull->ent[1] = 1;
        pull->ready[0][0] = pull->ready[0][1] = pull->ready[0][2] = 9u;
        pull->ready[1][0] = pull->ready[1][1] = pull->ready[1][2] = 9u;
        pull->seq = 9u;
        cudaMemset(d_wplan, 0, 16 * 8);
        pcie::stream_fetch_win(pull, 9u, dflag, d_stg, 2048, m_nf, true, d_wplan, 2, 4, 0);
        cudaDeviceSynchronize();
        EXPECT(cudaGetLastError() == cudaSuccess);
        unsigned long long hw_nf[16];
        cudaMemcpy(hw_nf, d_wplan, 16 * 8, cudaMemcpyDeviceToHost);
        EXPECT(hw_nf[0] == (unsigned long long) d_stg);
        EXPECT(hw_nf[1] == (unsigned long long) d_pre0);
    }
    cudaFree(d_plan); cudaFree(d_plan2); cudaFree(d_wplan); cudaFree(dflag);
    cudaFree(d_pflag); cudaFree(d_pre0); cudaFree(d_pre1); cudaFree(d_stg);
    cudaFreeHost(pull); cudaFreeHost(pp); cudaFreeHost(h_src0); cudaFreeHost(h_src1); cudaFreeHost(h_normal);
    std::printf("  test_prestage_and_skip_copy_mask: OK\n");
}

static void test_try_pin_pinned_non_mutating(const std::string& tmp_dir) {
    // Verify ExpertStore::try_pin_pinned pins a ready GPU-pinned slot without touching hits or guess_used.
    const std::string fp = tmp_dir + "/store_plain.bin";
    std::vector<uint8_t> blob(4096 * 8, 0x5A);
    std::FILE* f = std::fopen(fp.c_str(), "wb");
    std::fwrite(blob.data(), 1, blob.size(), f);
    std::fclose(f);
    std::vector<ExpertStore::Geo> geo(1);
    geo[0].n_exp = 4;
    for (int r = 0; r < 3; ++r) {
        geo[0].file[r] = 0;
        geo[0].off[r] = (uint64_t) r * 1024;
        geo[0].stride[r] = 4096;
        geo[0].bytes[r] = 1024;
    }
    ExpertStore::Cfg cfg;
    cfg.budget = 8 * ExpertStore::slot_layout(geo);
    cfg.chunk_slots = 4;
    cfg.readers = 1;
    cfg.map_chunk = [](void* p, size_t) -> uint8_t* { return (uint8_t*) p; };
    cfg.unmap_chunk = [](void*) {};
    os::fd_t fd = os::open_par(fp);
    EXPECT(fd != os::kBadFd);
    ExpertStore st;
    std::string err;
    ExpertStore::Files fl; fl.buf = {fd}; fl.paths = {fp}; EXPECT(st.init(cfg, geo, fl, err));
    // Load expert 0 as a guess
    st.guess(0, 0);
    // Wait briefly via begin/next for expert 1, and poll until expert 0 is ready
    int e1 = 1;
    ExpertStore::Hold h;
    st.begin(0, &e1, 1, h);
    std::vector<int> out;
    while (st.next(h, out, true)) {}
    st.release(h);
    const int64_t hits0 = st.counts().hits.load();
    const int64_t gu0 = st.counts().guess_used.load();
    // try_pin_pinned on expert 1 (kReady, GPU-pinned)
    const int sid = st.try_pin_pinned(0, 1);
    EXPECT(sid >= 0);
    EXPECT(st.counts().hits.load() == hits0);
    EXPECT(st.counts().guess_used.load() == gu0);
    // NB4/NB8: expert 0 was loaded via guess(0,0) and never touched by begin()/acquire();
    // once its reader finishes (left==0), try_pin_pinned must settle(s) and pin it WITHOUT mutating guess_used or hits!
    int sid0 = -1;
    for (int tries = 0; tries < 200 && sid0 < 0; ++tries) {
        sid0 = st.try_pin_pinned(0, 0);
        if (sid0 < 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT(sid0 >= 0);
    EXPECT(st.counts().hits.load() == hits0);
    EXPECT(st.counts().guess_used.load() == gu0);
    // Confirmed hit on a guess-loaded slot increments guess_used (not hits)
    st.touch_hit(0, 0);
    EXPECT(st.counts().guess_used.load() == gu0 + 1);
    EXPECT(st.counts().hits.load() == hits0);
    st.unpin(sid0);
    // Absent expert returns -1 cleanly
    EXPECT(st.try_pin_pinned(0, 3) == -1);
    // Confirmed PreStage hit updates store hits cleanly via touch_hit()
    st.touch_hit(0, 1);
    EXPECT(st.counts().hits.load() == hits0 + 1);
    st.unpin(sid);
    os::close_fd(fd);
    std::printf("  test_try_pin_pinned_non_mutating: OK\n");
}

static void test_ahead_pred_h2_layer(const std::string& tmp_dir) {
    for (int rank : {64, 192}) {
        const int nl = 2, dim = 64, n_exp = 32, k_exp = 6, max_h = 1, T = 3;
        std::vector<float> A((size_t) rank * dim), ab((size_t) rank);
        std::vector<float> H2((size_t) rank * rank), h2b((size_t) rank);
        std::vector<float> B((size_t) n_exp * rank), bb((size_t) n_exp);
        // Asymmetric, non-cancelling weights so H2 contributes strongly and H2 != H2^T.
        for (int r = 0; r < rank; ++r) {
            ab[(size_t) r] = 0.25f + 0.15f * std::sin((float) (r * 3 + 1));
            h2b[(size_t) r] = 0.20f * std::cos((float) (r * 5 + 2));
            for (int d = 0; d < dim; ++d)
                A[(size_t) r * dim + d] = 0.12f * std::sin((float) (r * 7 + d * 13 + rank));
            for (int j = 0; j < rank; ++j)
                H2[(size_t) r * rank + j] = (r < j ? 0.18f : -0.09f) * (0.4f + 0.6f * std::sin((float) (r * 11 + j * 3 + 1)));
        }
        for (int e = 0; e < n_exp; ++e) {
            bb[(size_t) e] = 0.05f * (float) (e % 7);
            for (int r = 0; r < rank; ++r)
                B[(size_t) e * rank + r] = 0.15f * std::cos((float) (e * 17 + r * 5 + 2));
        }

        auto to_h = [](const std::vector<float>& v) {
            std::vector<uint16_t> out(v.size());
            for (size_t i = 0; i < v.size(); ++i) {
                __half hv = __float2half(v[i]);
                std::memcpy(&out[i], &hv, 2);
            }
            return out;
        };
        auto f16_round = [](const std::vector<float>& v) {
            std::vector<float> out(v.size());
            for (size_t i = 0; i < v.size(); ++i) out[i] = __half2float(__float2half(v[i]));
            return out;
        };
        const std::string fp = tmp_dir + "/test_h2_" + std::to_string(rank) + ".bin";
        {
            std::FILE* f = std::fopen(fp.c_str(), "wb");
            EXPECT(f != nullptr);
            AheadPredHeader h{};
            std::memcpy(h.magic, "MAYAAH01", 8);
            h.version = 1; h.nl = (uint32_t) nl; h.dim = (uint32_t) dim;
            h.n_exp = (uint32_t) n_exp; h.k_exp = (uint32_t) k_exp;
            h.arch_id = 4; h.feat_id = 2; h.rank = (uint32_t) rank; h.max_horizon = (uint32_t) max_h;
            h.has_pre = 0; h.dtype = 1; h.flags = 5u; // bit0=residual + bit2=has_h2
            std::fwrite(&h, 1, sizeof(h), f);
            uint32_t r0[2] = {0u, 1u}; std::fwrite(r0, 4, 2, f);
            auto wA = to_h(A), wab = to_h(ab), wH2 = to_h(H2), wh2b = to_h(h2b), wB = to_h(B), wbb = to_h(bb);
            std::fwrite(wA.data(), 2, wA.size(), f); std::fwrite(wab.data(), 2, wab.size(), f);
            std::fwrite(wH2.data(), 2, wH2.size(), f); std::fwrite(wh2b.data(), 2, wh2b.size(), f);
            std::fwrite(wB.data(), 2, wB.size(), f); std::fwrite(wbb.data(), 2, wbb.size(), f);
            uint32_t r1[2] = {1u, 0u}; std::fwrite(r1, 4, 2, f);
            std::fclose(f);
        }
        // Check unsupported flag bit (bit1 = 2u) is rejected cleanly by validate_header
        if (rank == 64) {
            const std::string bad_fp = tmp_dir + "/test_bad_flags.bin";
            std::FILE* f = std::fopen(bad_fp.c_str(), "wb");
            EXPECT(f != nullptr);
            AheadPredHeader bh{};
            std::memcpy(bh.magic, "MAYAAH01", 8);
            bh.version = 1; bh.nl = (uint32_t) nl; bh.dim = (uint32_t) dim;
            bh.n_exp = (uint32_t) n_exp; bh.k_exp = (uint32_t) k_exp;
            bh.arch_id = 4; bh.feat_id = 2; bh.rank = 64; bh.max_horizon = 1;
            bh.has_pre = 0; bh.dtype = 1; bh.flags = 3u; // unsupported bit1
            std::fwrite(&bh, 1, sizeof(bh), f);
            std::fclose(f);
            AheadPred ap_bad;
            std::string berr;
            EXPECT(!ap_bad.load(bad_fp, nl, dim, n_exp, 16, {0, 0}, {0}, berr));
            EXPECT(berr.find("unsupported flags") != std::string::npos);
            // Verify min_par threshold semantics: 0=off, 1=always, N>=2=only when active_convs>=N
            EXPECT(!AheadPred::should_use(1, 0) && !AheadPred::should_use(2, 0) && !AheadPred::should_use(3, 0));
            EXPECT(AheadPred::should_use(1, 1) && AheadPred::should_use(2, 1) && AheadPred::should_use(3, 1));
            EXPECT(!AheadPred::should_use(1, 2) && AheadPred::should_use(2, 2) && AheadPred::should_use(3, 2));
            EXPECT(!AheadPred::should_use(1, 3) && !AheadPred::should_use(2, 3) && AheadPred::should_use(3, 3));
        }

        AheadPred ap;
        std::string err;
        EXPECT(ap.load(fp, nl, dim, n_exp, 16, {0, 0}, {0}, err));
        EXPECT(ap.active() && ap.is_residual() && ap.has_h2());

        std::vector<float> hx((size_t) T * dim), hbase((size_t) T * n_exp), hbias((size_t) n_exp, 0.15f);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = 0.6f * std::sin((float) (i * 3 + 1)) + 0.2f;
        for (size_t i = 0; i < hbase.size(); ++i) hbase[i] = 0.2f * std::cos((float) (i * 5));

        float *dx = nullptr, *dout = nullptr, *dbias = nullptr;
        cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&dout, hbase.size() * 4); cudaMalloc(&dbias, hbias.size() * 4);
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dout, hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dbias, hbias.data(), hbias.size() * 4, cudaMemcpyHostToDevice);
        ap.run_trunk(0, dx, T, nullptr);
        ap.run_head(0, 1, dout, n_exp, T, nullptr, dbias);
        cudaDeviceSynchronize();
        std::vector<float> got(hbase.size());
        cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);

        auto Aq = f16_round(A), abq = f16_round(ab), H2q = f16_round(H2), h2bq = f16_round(h2b), Bq = f16_round(B), bbq = f16_round(bb);
        auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
        float max_diff = 0.0f, diff_skip = 0.0f, diff_trans = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> h1((size_t) rank, 0.0f), h2v((size_t) rank, 0.0f), h2t((size_t) rank, 0.0f);
            for (int r = 0; r < rank; ++r) {
                float s1 = abq[(size_t) r];
                for (int d = 0; d < dim; ++d) s1 += Aq[(size_t) r * dim + d] * hx[(size_t) t * dim + d];
                h1[(size_t) r] = silu(s1);
            }
            for (int r = 0; r < rank; ++r) {
                float s2 = h2bq[(size_t) r], st = h2bq[(size_t) r];
                for (int j = 0; j < rank; ++j) {
                    s2 += H2q[(size_t) r * rank + j] * h1[(size_t) j];
                    st += H2q[(size_t) j * rank + r] * h1[(size_t) j];
                }
                h2v[(size_t) r] = h1[(size_t) r] + silu(s2);
                h2t[(size_t) r] = h1[(size_t) r] + silu(st);
            }
            for (int e = 0; e < n_exp; ++e) {
                float z = hbase[(size_t) t * n_exp + e];
                float sp = z > 20.0f ? z : std::log1p(std::exp(z));
                float base_v = std::sqrt(std::max(sp, 1e-12f)) + hbias[(size_t) e] + bbq[(size_t) e];
                float ref = base_v, ref_skip = base_v, ref_trans = base_v;
                for (int r = 0; r < rank; ++r) {
                    const float bv = Bq[(size_t) e * rank + r];
                    ref += bv * h2v[(size_t) r];
                    ref_skip += bv * h1[(size_t) r];
                    ref_trans += bv * h2t[(size_t) r];
                }
                const float gv = got[(size_t) t * n_exp + e];
                max_diff = std::max(max_diff, std::fabs(gv - ref));
                diff_skip = std::max(diff_skip, std::fabs(gv - ref_skip));
                diff_trans = std::max(diff_trans, std::fabs(gv - ref_trans));
            }
        }
        std::printf("    r=%d: max_diff=%.6f diff_skip=%.4f diff_trans=%.4f\n", rank, max_diff, diff_skip, diff_trans);
        EXPECT(max_diff < 2e-3f);
        EXPECT(diff_skip > 0.10f);
        EXPECT(diff_trans > 0.10f);
        cudaFree(dx); cudaFree(dout); cudaFree(dbias);
    }
    std::printf("  test_ahead_pred_h2_layer (r=64, r=192 + bad flags): OK\n");
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("ds4_ahead_pred_test: no CUDA device, skipping\n");
        return 0;
    }
    cudaSetDevice(0);
    const std::string tmp = (std::filesystem::temp_directory_path() / "ds4_ahead_pred_test_tmp").string();
    std::filesystem::create_directories(tmp);
    test_ahead_pred_loader_and_kernels(tmp);
    test_ahead_pred_h2_layer(tmp);
    test_prestage_and_skip_copy_mask();
    test_try_pin_pinned_non_mutating(tmp);
    std::filesystem::remove_all(tmp);
    if (g_fail == 0) std::printf("ds4_ahead_pred_test: ALL OK\n");
    else std::printf("ds4_ahead_pred_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
