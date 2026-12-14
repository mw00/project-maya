// tests/ds4_experts_bench.cu - a prompt chunk's routed experts (run_set's three families, ds4_model.cu:7322) on one GPU
// at Maya-XS's shapes (D 5120, n_ff 2304, IQ1_S gate / up / down, random blocks as ds4_gguf_test's q_rand), the rows
// per expert taken from a real chunk's routes (DS4_DUMP_PARTS route_ids_i32: 8 ints a row, 6 picks, its first T rows):
// the light experts (<= 16 rows) and the tiles (17-63) through gg::set_gate_up / set_down, each family alone; the busy
// ones (>= 64) as fat_gate_up / fat_down do it (f16_rows, gather_f16, cublasGemmEx, swiglu_f16).  ms a chunk's layer
// for each, and the read's sum it implies (x 40 layers x the chunks of an 8051-token read).
//   ds4_experts_bench <route_ids file> [T]
// DS4_XMX_GEMM=0: the busy experts' products on the compat layer's kernels.  DS4_XMX_TILES=0: the tiles in set_kernel;
// DS4_BENCH_DUMP=<file>: the tiles' h16 and y written there (two runs, cmp).  DS4_XMX_LIGHT=0: the light kernels as
// before (ds4_xmx_light.h).  DS4_BENCH_LIGHT_ONLY=1: the light family alone.  Intel build; needs a GPU, no model.
#include "../src/ds4/ds4_gguf.cuh"
#include "../src/ds4/ds4_iq.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gg = maya::ds4::gguf;
namespace x3 = maya::kernels::exl3;

#define CU(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                    \
            std::exit(2);                                                                                       \
        }                                                                                                       \
    } while (0)

namespace {
std::mt19937 rng(20261212);
float frand() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); }
template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, n * sizeof(T)));
    CU(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
// random IQ1_S blocks, d (the block's first F16) a small normal value (ds4_gguf_test's q_rand)
std::vector<uint8_t> q_rand(int type, int n, int k) {
    const size_t rb = gg::type_row_bytes(type, k), bb = (size_t) gg::iq::block_bytes(type);
    std::vector<uint8_t> w(rb * n);
    for (auto& v : w) v = (uint8_t) (rng() & 0xff);
    for (size_t o = 0; o < w.size(); o += bb) {
        const __half h = __float2half(0.001f + 0.002f * std::fabs(frand()));
        std::memcpy(&w[o], &h, 2);
    }
    return w;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: ds4_experts_bench <route_ids_i32 file> [T]\n");
        return 1;
    }
    const int T = argc > 2 ? std::atoi(argv[2]) : 512;
    const int D = 5120, FF = 2304, TYPE = gg::iq::kIQ1_S, kFat = 64, kLight = 16;
    const float lim = 10.0f;
    std::vector<int> ids;
    {
        std::FILE* f = std::fopen(argv[1], "rb");
        if (!f) return 1;
        int v[8];
        while ((int) ids.size() < T * 6 && std::fread(v, 4, 8, f) == 8) ids.insert(ids.end(), v, v + 6);
        std::fclose(f);
    }
    const int TT = (int) ids.size() / 6;
    std::vector<int> cnt(384, 0);
    for (int e : ids) cnt[e]++;
    // the families: experts by row count
    std::vector<int> fam[3];   // light, tiles, fat
    for (int e = 0; e < 384; ++e)
        if (cnt[e] > 0) fam[cnt[e] <= kLight ? 0 : cnt[e] < kFat ? 1 : 2].push_back(cnt[e]);
    const char* xm = std::getenv("DS4_XMX_GEMM");
    std::printf("%s: %d rows; experts light %zu, tiles %zu, fat %zu (DS4_XMX_GEMM %s)\n", argv[1], TT, fam[0].size(),
                fam[1].size(), fam[2].size(), xm ? xm : "default");
    int nmax = 0;
    for (auto& f : fam) nmax = std::max(nmax, (int) f.size());
    // the experts' blobs (gate, up, down), as make_q lays them
    x3::ExpertLayout lay;
    size_t off = 0;
    for (int r = 0; r < 3; ++r) {
        lay.trellis[r] = off;
        lay.gg_type[r] = TYPE;
        off += ((r < 2 ? FF : D) * gg::type_row_bytes(TYPE, r < 2 ? D : FF) + 255) / 256 * 256;
    }
    lay.fmt = gg::kFmtMXFP4;
    const size_t blob = off;
    uint8_t* W = dev<uint8_t>(blob * nmax);
    {
        std::vector<uint8_t> h(blob);
        for (int e = 0; e < nmax; ++e) {
            for (int r = 0; r < 3; ++r) {
                const auto m = q_rand(TYPE, r < 2 ? FF : D, r < 2 ? D : FF);
                std::memcpy(h.data() + lay.trellis[r], m.data(), m.size());
            }
            CU(cudaMemcpy(W + (size_t) e * blob, h.data(), blob, cudaMemcpyHostToDevice));
        }
    }
    const int R = TT * 6;
    std::vector<float> xs((size_t) TT * D);
    for (auto& v : xs) v = frand();
    std::vector<__half> x16h(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) x16h[i] = __float2half_rn(xs[i]);
    float* dx = dev<float>(xs.size());
    uint16_t* dx16 = dev<uint16_t>(xs.size());
    CU(cudaMemcpy(dx, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dx16, x16h.data(), xs.size() * 2, cudaMemcpyHostToDevice));
    int* didx = dev<int>(R);
    {
        std::vector<int> idx(R);
        for (int r = 0; r < R; ++r) idx[r] = (int) (rng() % (unsigned) TT);
        CU(cudaMemcpy(didx, idx.data(), R * 4, cudaMemcpyHostToDevice));
    }
    uint16_t* h16 = dev<uint16_t>((size_t) R * FF);
    float* y = dev<float>((size_t) R * D);
    int* dbd = dev<int>(400);
    uint16_t *fat_w = dev<uint16_t>((size_t) 2 * FF * D), *fat_x = dev<uint16_t>((size_t) 1024 * D);
    float* fat_gu = dev<float>((size_t) 1024 * 2 * FF);
    cudaStream_t s;
    CU(cudaStreamCreate(&s));
    cublasHandle_t blas;
    cublasCreate(&blas);
    cublasSetStream(blas, s);
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    // each family's bounds, on the device once (a copy queued from a host vector that is gone by the time it runs
    // read freed memory: the first form of this bench faulted the card, xe "Engine memory CAT error")
    std::vector<int> bh[3];
    int* dbf[3];
    for (int f = 0; f < 3; ++f) {
        bh[f].assign(1, 0);
        for (int r : fam[f]) bh[f].push_back(bh[f].back() + r);
        dbf[f] = dev<int>(bh[f].size());
        CU(cudaMemcpy(dbf[f], bh[f].data(), bh[f].size() * 4, cudaMemcpyHostToDevice));
    }
    (void) dbd;
    auto run = [&](int f, bool as_fat) {
        const std::vector<int>& rows = fam[f];
        const std::vector<int>& b = bh[f];
        if (!as_fat) {
            x3::SetArgs sa;
            sa.wbase = W;
            sa.stride = blob;
            sa.lay = lay;
            sa.n_exp = (int) rows.size();
            sa.bounds = dbf[f];
            sa.row0 = 0;
            sa.max_rows = *std::max_element(rows.begin(), rows.end());
            sa.n_embd = D;
            sa.n_ff = FF;
            sa.limit = lim;
            gg::set_gate_up(sa, dx, D, didx, h16, FF, s, dx16);
            gg::set_down(sa, h16, FF, y, D, s);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        for (size_t i = 0; i < rows.size(); ++i) {   // (fat_gate_up, fat_down: one expert at a time)
            const uint8_t* bl = W + i * blob;
            const int n = rows[i];
            gg::iq::f16_rows(TYPE, bl + lay.trellis[0], D, FF, fat_w, D, s);
            gg::iq::f16_rows(TYPE, bl + lay.trellis[1], D, FF, fat_w + (size_t) FF * D, D, s);
            gg::iq::gather_f16(dx16, D, didx + b[i], n, D, fat_x, s);
            cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, n, D, &one, fat_w, CUDA_R_16F, D, fat_x, CUDA_R_16F, D,
                         &zero, fat_gu, CUDA_R_32F, 2 * FF, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            gg::iq::swiglu_f16(fat_gu, 2 * FF, n, FF, lim, h16 + (size_t) b[i] * FF, FF, s);
            gg::iq::f16_rows(TYPE, bl + lay.trellis[2], FF, D, fat_w, FF, s);
            cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, D, n, FF, &one, fat_w, CUDA_R_16F, FF, h16 + (size_t) b[i] * FF,
                         CUDA_R_16F, FF, &zero, y + (size_t) b[i] * D, CUDA_R_32F, D, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        }
    };
    const char* names[3] = {"light (<= 16 rows)", "tiles (17-63)", "fat (>= 64)"};
    const double chunks = 8051.0 / TT;
    double tot = 0, tot_fat = 0;
    for (int f = 0; f < 3; ++f) {
        if (fam[f].empty()) continue;
        int picks = 0;
        for (int r : fam[f]) picks += r;
        for (int way = 0; way < (f < 2 ? 2 : 1); ++way) {   // (light and tiles: also through the fat path, DS4_FAT_ROWS)
            const bool as_fat = f == 2 || way == 1;
            run(f, as_fat);   // (the JIT)
            CU(cudaStreamSynchronize(s));
            const int iters = 5;
            CU(cudaEventRecord(e0, s));
            for (int i = 0; i < iters; ++i) run(f, as_fat);
            CU(cudaEventRecord(e1, s));
            CU(cudaEventSynchronize(e1));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, e0, e1));
            ms /= iters;
            const double read = ms * 40 * chunks;
            if (way == 0) tot += read;
            if (as_fat) tot_fat += read;
            std::printf("%-20s %-15s %3zu experts %5d picks: %8.3f ms a chunk's layer, %6.1f us a pick; an 8051-token "
                        "read (40 layers, %.1f chunks): %6.0f ms\n", names[f], as_fat ? "as fat" : "its own kernels",
                        fam[f].size(), picks, ms, 1000.0 * ms / picks, chunks, read);
            // DS4_BENCH_DUMP=<file>: the tiles' h16 and y rows from their own kernels (DS4_XMX_TILES on / off: cmp)
            const char* dp = std::getenv("DS4_BENCH_DUMP");
            if (dp != nullptr && f == 1 && !as_fat) {
                std::vector<uint16_t> hv((size_t) picks * FF);
                std::vector<float> yv((size_t) picks * D);
                CU(cudaMemcpy(hv.data(), h16, hv.size() * 2, cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(yv.data(), y, yv.size() * 4, cudaMemcpyDeviceToHost));
                std::FILE* o = std::fopen(dp, "wb");
                if (o) {
                    std::fwrite(hv.data(), 2, hv.size(), o);
                    std::fwrite(yv.data(), 4, yv.size(), o);
                    std::fclose(o);
                }
            }
            // DS4_BENCH_LIGHT_DUMP=<file>: the light family's h16 [picks][FF] and y [picks][D] from its own kernels
            // (DS4_XMX_LIGHT=0 against on: the same bits or not)
            if (f == 0 && !as_fat)
                if (const char* df = std::getenv("DS4_BENCH_LIGHT_DUMP")) {
                    std::vector<uint16_t> hh((size_t) picks * FF);
                    std::vector<float> yy((size_t) picks * D);
                    CU(cudaMemcpy(hh.data(), h16, hh.size() * 2, cudaMemcpyDeviceToHost));
                    CU(cudaMemcpy(yy.data(), y, yy.size() * 4, cudaMemcpyDeviceToHost));
                    if (std::FILE* o = std::fopen(df, "wb")) {
                        std::fwrite(hh.data(), 2, hh.size(), o);
                        std::fwrite(yy.data(), 4, yy.size(), o);
                        std::fclose(o);
                    }
                }
            if (f == 0 && !as_fat && std::getenv("DS4_BENCH_LIGHT_ONLY")) return 0;
        }
    }
    std::printf("every family through the fat path: %.0f ms an 8051-token read\n", tot_fat);
    std::printf("all three: %.0f ms of GPU time an 8051-token read at this chunk's routing\n", tot);
    return 0;
}
