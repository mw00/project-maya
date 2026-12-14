// tests/ds4_sparse_attn_bench.cu - the prompt chunk's sparse attention (sparse_attn, kKvFp4, kAttnWmma: the kernel
// layer_chunk launches, ds4_model.cu) at Maya-XS's shapes on one GPU, synthetic rows: 64 heads of 512, a window of
// 128, at most 512 selected compressed rows a query (ratio 1, 2; ratio 0: the window alone).
//   (no argument)   each shape: ms a launch and the token rate it implies; the output against a float64 computation
//                   from the same BF16 rows for a sample of (query, head) pairs
//   --read <n> <c>  an n-token read in chunks of c (slabs of at most --slab rows, default 2048): every chunk's launch
//                   at its position for each ratio, summed over the model's 40 layers (2 of ratio 0, 18 of 2, 20 of 1)
// DS4_ATTN_XMX=0: the kernel the Intel build ran before (sparse_attn_packed_kernel).  Needs a GPU, no model.
#include "../src/ds4/ds4_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace dk = maya::ds4;

#define CU(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                    \
            std::exit(2);                                                                                       \
        }                                                                                                       \
    } while (0)

namespace {

constexpr int H = 64, HD = 512, WIN = 128, KCAP = 512, MAXP = 8192 + 4096;
std::mt19937 rng(20261212);
float frand(float a) { return std::uniform_real_distribution<float>(-a, a)(rng); }

template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
float bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// rows of O(1) values, a power-of-two scale a group of 16 (as normed keys)
std::vector<float> rows(int n) {
    std::vector<float> x((size_t) n * HD);
    for (int r = 0; r < n; ++r)
        for (int g = 0; g < HD; g += 16) {
            const float sc = std::ldexp(1.0f, (int) (rng() % 7u) - 3);
            for (int e = g; e < g + 16; ++e) x[(size_t) r * HD + e] = frand(sc);
        }
    return x;
}

struct Bench {
    cudaStream_t s;
    float *q, *sink, *out;
    uint16_t *ext, *c16;   // the window buffer (WIN + max T rows) and the compressed rows as BF16
    uint8_t* c4;           // ... packed (kKvFp4)
    int* sel;
    int maxT, NC;
    std::vector<int> hsel;
    cudaEvent_t e0, e1;
};

void make(Bench& b, int maxT) {
    b.maxT = maxT;
    b.NC = MAXP;
    CU(cudaStreamCreate(&b.s));
    std::vector<float> q((size_t) maxT * H * HD), sink(H);
    for (float& v : q) v = frand(0.5f);   // (q after its norm: O(1) values)
    for (float& v : sink) v = frand(1.0f);
    b.q = dev<float>(q.size());
    b.sink = dev<float>(H);
    b.out = dev<float>(q.size());
    CU(cudaMemcpy(b.q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(b.sink, sink.data(), H * 4, cudaMemcpyHostToDevice));
    const int nw = WIN + maxT;
    b.ext = dev<uint16_t>((size_t) nw * HD);
    b.c16 = dev<uint16_t>((size_t) b.NC * HD);
    b.c4 = dev<uint8_t>((size_t) b.NC * dk::kv_row_bytes(dk::kKvFp4, HD));
    uint8_t* pk8 = dev<uint8_t>((size_t) nw * dk::kv_row_bytes(dk::kKvFp8, HD));
    {
        std::vector<float> xw = rows(nw), xc = rows(b.NC);
        float* d = dev<float>(std::max(xw.size(), xc.size()));
        auto fin = [&](const std::vector<float>& x, int n, int quant, uint16_t* bfr, uint8_t* pk) {
            CU(cudaMemcpy(d, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            dk::Finish f;
            f.quant = quant;
            f.dst = bfr;
            f.dst_stride = HD;
            dk::finish(d, n, HD, HD, f, b.s);
            dk::Finish p;
            p.quant = quant;
            p.pdst = pk;
            p.pdst_stride = (long long) dk::kv_row_bytes(quant, HD);
            dk::finish(d, n, HD, HD, p, b.s);
            CU(cudaStreamSynchronize(b.s));
        };
        fin(xw, nw, dk::kKvFp8, b.ext, pk8);
        fin(xc, b.NC, dk::kKvFp4, b.c16, b.c4);
        CU(cudaFree(d));
    }
    CU(cudaFree(pk8));
    // each query's selection: distinct random rows below its own count (re-drawn per position by fill_sel)
    b.sel = dev<int>((size_t) maxT * KCAP);
    b.hsel.assign((size_t) maxT * KCAP, 0);
    CU(cudaEventCreate(&b.e0));
    CU(cudaEventCreate(&b.e1));
}

dk::AttnRows rows_at(long long p0, int t0, int R) {
    dk::AttnRows ar;
    ar.gen = 1;
    ar.p0 = p0;
    ar.t0 = t0;
    ar.win = WIN;
    ar.R = R;
    ar.kcap = KCAP;
    return ar;
}
int n_sel_of(long long pa, int R) { return R > 0 ? (int) std::min<long long>(KCAP, (pa + 1) / R) : 0; }

// the selection of T queries at p0 (row t0 + t), compressed rows below (pa + 1) / R
void fill_sel(Bench& b, long long p0, int T, int R) {
    for (int t = 0; t < T; ++t) {
        const int ns = n_sel_of(p0 + t, R), avail = R > 0 ? (int) ((p0 + t + 1) / R) : 0;
        for (int i = 0; i < ns; ++i) b.hsel[(size_t) t * KCAP + i] = avail <= KCAP ? i : (int) (rng() % (unsigned) avail);
    }
    CU(cudaMemcpy(b.sel, b.hsel.data(), (size_t) T * KCAP * 4, cudaMemcpyHostToDevice));
}

void launch(Bench& b, long long p0, int T, int R, int slab) {
    for (int a0 = 0; a0 < T; a0 += slab) {
        const int na = std::min(slab, T - a0);
        dk::sparse_attn(b.q + (size_t) a0 * H * HD, b.ext, b.c4, b.sel + (size_t) a0 * KCAP, KCAP, rows_at(p0, a0, R),
                        b.sink, H, HD, na, 1.0f / std::sqrt((float) HD), b.out + (size_t) a0 * H * HD, b.s,
                        dk::kKvFp4, na > dk::kAttnScratchT ? dk::kAttnWmma : 0, nullptr);
    }
}

float time_ms(Bench& b, long long p0, int T, int R, int slab, int iters) {
    launch(b, p0, T, R, slab);   // (the first: the JIT)
    CU(cudaStreamSynchronize(b.s));
    CU(cudaEventRecord(b.e0, b.s));
    for (int i = 0; i < iters; ++i) launch(b, p0, T, R, slab);
    CU(cudaEventRecord(b.e1, b.s));
    CU(cudaEventSynchronize(b.e1));
    float ms = 0;
    CU(cudaEventElapsedTime(&ms, b.e0, b.e1));
    return ms / iters;
}

// the output against float64 from the same BF16 rows (the rule: softmax over window + selected rows and the sink,
// scores scaled by 1/sqrt(512)), for `n` sampled (query, head) pairs: max |got - want| / rms(want), and rel L2
void check(Bench& b, long long p0, int T, int R, int slab, int n, double& worst_rel, double& l2_rel) {
    launch(b, p0, T, R, slab);
    CU(cudaStreamSynchronize(b.s));
    const std::vector<float> got = host(b.out, (size_t) T * H * HD), q = host(b.q, (size_t) T * H * HD),
                             sink = host(b.sink, H);
    const std::vector<uint16_t> ext = host(b.ext, (size_t) (WIN + T) * HD);
    static std::vector<uint16_t> c16;
    if (c16.empty()) c16 = host(b.c16, (size_t) b.NC * HD);
    double e2 = 0, r2 = 0, worst = 0, ww = 0;
    std::vector<double> sc, o(HD);
    for (int k = 0; k < n; ++k) {
        const int t = (int) (rng() % (unsigned) T), h = (int) (rng() % (unsigned) H);
        const long long pa = p0 + t;
        const long long first = std::max<long long>((long long) WIN - p0, t + 1);
        const int nwin = (int) (WIN + t - first + 1), ns = n_sel_of(pa, R);
        const float* qv = &q[((size_t) t * H + h) * HD];
        sc.assign(nwin + ns, 0);
        auto row = [&](int j) -> const uint16_t* {
            return j < nwin ? &ext[(size_t) (first + j) * HD] : &c16[(size_t) b.hsel[(size_t) t * KCAP + j - nwin] * HD];
        };
        double m = sink[h];
        for (int j = 0; j < nwin + ns; ++j) {
            const uint16_t* r = row(j);
            double s = 0;
            for (int e = 0; e < HD; ++e) s += (double) qv[e] * bf(r[e]);
            sc[j] = s / std::sqrt(512.0);
            m = std::max(m, sc[j]);
        }
        double den = std::exp((double) sink[h] - m);
        std::fill(o.begin(), o.end(), 0.0);
        for (int j = 0; j < nwin + ns; ++j) {
            const double p = std::exp(sc[j] - m);
            den += p;
            const uint16_t* r = row(j);
            for (int e = 0; e < HD; ++e) o[e] += p * bf(r[e]);
        }
        double rr = 0, ee = 0, wk = 0;
        for (int e = 0; e < HD; ++e) {
            const double want = o[e] / den, dv = (double) got[((size_t) t * H + h) * HD + e] - want;
            rr += want * want;
            ee += dv * dv;
            wk = std::max(wk, std::fabs(dv));
        }
        e2 += ee, r2 += rr;
        worst = std::max(worst, wk / std::sqrt(rr / HD + 1e-300));
        ww = std::max(ww, wk);
    }
    worst_rel = worst;
    l2_rel = std::sqrt(e2 / std::max(r2, 1e-300));
}

}  // namespace

int main(int argc, char** argv) {
    int read_n = 0, read_c = 0, slab = 2048;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--read") && i + 2 < argc) read_n = std::atoi(argv[++i]), read_c = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--slab") && i + 1 < argc) slab = std::atoi(argv[++i]);
    }
    const char* x = std::getenv("DS4_ATTN_XMX");
    std::printf("sparse attention bench, %s, 64 heads of 512, window 128, at most 512 selected\n",
                x != nullptr && std::atoi(x) == 0 ? "DS4_ATTN_XMX=0" : "default");
    Bench b;
    make(b, std::max(2048, read_c > 0 ? std::min(read_c, slab) : 0));
    if (read_n > 0) {
        // the model's layers by ratio: 2 window-only, 18 of ratio 2, 20 of ratio 1 (compress_ratios, Maya-XS)
        const struct { int R, layers; } kinds[] = {{0, 2}, {2, 18}, {1, 20}};
        double total = 0;
        for (const auto& k : kinds) {
            double ms_k = 0;
            for (long long p0 = 0; p0 < read_n; p0 += read_c) {
                const int T = (int) std::min<long long>(read_c, read_n - p0);
                for (int a0 = 0; a0 < T; a0 += slab) {
                    const int na = std::min(slab, T - a0);
                    fill_sel(b, p0 + a0, na, k.R);
                    ms_k += time_ms(b, p0 + a0, na, k.R, na, 3);
                }
            }
            std::printf("read %d in chunks of %d, ratio %d: %.1f ms a layer, x %d layers = %.0f ms\n", read_n, read_c, k.R,
                        ms_k, k.layers, ms_k * k.layers);
            total += ms_k * k.layers;
        }
        std::printf("read %d in chunks of %d: sparse attention %.0f ms of GPU time over 40 layers (one GPU's speed)\n",
                    read_n, read_c, total);
        return 0;
    }
    const struct { int T, R; } shapes[] = {{512, 1}, {512, 2}, {512, 0}, {2048, 1}, {2048, 2}, {16, 1}, {64, 2}};
    for (const auto& sh : shapes) {
        const long long p0 = 4096;   // (mid-read: every query its 128 window rows and 512 selected)
        fill_sel(b, p0, sh.T, sh.R);
        const float ms = time_ms(b, p0, sh.T, sh.R, sh.T, sh.T >= 512 ? 10 : 50);
        double worst, l2;
        check(b, p0, sh.T, sh.R, sh.T, 48, worst, l2);
        const int rows_q = WIN + n_sel_of(p0, sh.R);
        const double flop = 4.0 * sh.T * H * rows_q * HD;
        std::printf("T %4d ratio %d (%d rows a query): %8.3f ms a launch, %6.2f TFLOP/s, %8.0f tok/s for one layer; "
                    "vs float64: rel L2 %.2e, worst/rms %.2e\n",
                    sh.T, sh.R, rows_q, ms, flop / ms * 1e-9, sh.T / ms * 1e3, l2, worst);
    }
    return 0;
}
