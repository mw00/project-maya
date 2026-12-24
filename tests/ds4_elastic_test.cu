// tests/ds4_elastic_test.cu - MAYA_DS4_VRAM_ELASTIC's arena and plan (src/ds4/ds4_elastic.hpp), no model.
//
// The arena: opened, filled with a pattern a kernel writes, its end given back and taken again several times - the kept
// bytes unchanged, a kernel reads and writes the mapped range, and the driver's free VRAM moves by what was given back.
// The plan (--plan: this part alone, no GPU): the coldest leave first, the hottest come back first, a layer's floor and its
// full size hold, every GPU of a tensor-parallel pair gets what was asked, and giving back what was taken restores it.
//   cmake --build build --target ds4_elastic_test && build/ds4_elastic_test [--dev N] [--mib N] [--plan]
#include "../src/ds4/ds4_elastic.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace el = maya::ds4::elastic;

static int fails = 0;
#define EXPECT(c, ...)                                             \
    do {                                                           \
        if (!(c)) {                                                \
            ++fails;                                               \
            std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); \
            std::printf(__VA_ARGS__);                              \
            std::printf("\n");                                     \
        }                                                          \
    } while (0)

__global__ void fill_k(unsigned long long* p, size_t n, unsigned long long seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = (i + seed) * 0x9E3779B97F4A7C15ull;
}
__global__ void check_k(const unsigned long long* p, size_t n, unsigned long long seed, unsigned long long* bad) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        if (p[i] != (i + seed) * 0x9E3779B97F4A7C15ull) atomicAdd(bad, 1ull);
}

static size_t free_b() {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    return f;
}

static void arena_test(int dev, size_t mib) {
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::printf("no CUDA device %d: SKIP\n", dev);
        return;
    }
    unsigned long long* bad = nullptr;
    cudaMalloc((void**) &bad, 8);
    const size_t bytes = (mib << 20) + 12345 * 256, piece = 8u << 20;
    const size_t f0 = free_b();
    el::Arena a;
    std::string why;
    if (!el::open(a, dev, bytes, piece, why)) {
        ++fails;
        std::printf("FAIL open: %s\n", why.c_str());
        return;
    }
    EXPECT(a.held() == a.va && a.va >= bytes, "held %zu of %zu", a.held(), a.va);
    const size_t f1 = free_b();
    EXPECT(f0 - f1 >= a.va, "free moved %zu for %zu", f0 - f1, a.va);
    const size_t words = bytes / 8;
    const auto clean = [&](size_t n, unsigned long long seed) {
        unsigned long long z = 0;
        cudaMemcpy(bad, &z, 8, cudaMemcpyHostToDevice);
        check_k<<<256, 256>>>((const unsigned long long*) a.base, n, seed, bad);
        const cudaError_t e = cudaDeviceSynchronize();
        cudaMemcpy(&z, bad, 8, cudaMemcpyDeviceToHost);
        return e == cudaSuccess && z == 0;
    };
    fill_k<<<256, 256>>>((unsigned long long*) a.base, words, 7);
    cudaDeviceSynchronize();
    EXPECT(clean(words, 7), "the pattern after open");
    uint8_t* const base = a.base;
    const double keep[] = {0.75, 0.31, 0.5, 0.02, 1.0, 0.6, 1.0};
    size_t least = words;   // (the words never given back since the fill)
    for (double k : keep) {
        const size_t need = std::min(bytes, (size_t) (k * (double) bytes));
        const size_t fb = free_b(), h0 = a.held();
        EXPECT(el::resize(a, need, why), "resize to %zu: %s", need, why.c_str());
        EXPECT(a.base == base, "the arena moved");
        EXPECT(a.held() == a.bytes_for(need) && a.held() >= need && a.held() < need + a.piece, "held %zu for %zu", a.held(), need);
        const long long moved = (long long) free_b() - (long long) fb, want = (long long) h0 - (long long) a.held();
        EXPECT(moved == want, "free VRAM moved by %lld, given back %lld", moved, want);
        least = std::min(least, need / 8);
        EXPECT(clean(least, 7), "the kept %zu words after a resize to %zu", least, need);
    }
    // the whole range again: a copy in and out of the part taken again, and a kernel over all of it
    std::vector<unsigned long long> h(1 << 17), g(h.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] = i * 31 + 5;
    uint8_t* at = a.base + bytes - h.size() * 8 - 256;
    EXPECT(cudaMemcpy(at, h.data(), h.size() * 8, cudaMemcpyHostToDevice) == cudaSuccess, "copy in");
    EXPECT(cudaMemcpy(a.base + 4096, at, h.size() * 8, cudaMemcpyDeviceToDevice) == cudaSuccess, "copy across pieces");
    EXPECT(cudaMemcpy(g.data(), a.base + 4096, h.size() * 8, cudaMemcpyDeviceToHost) == cudaSuccess, "copy out");
    EXPECT(std::memcmp(g.data(), h.data(), h.size() * 8) == 0, "the bytes copied");
    fill_k<<<256, 256>>>((unsigned long long*) a.base, words, 99);
    cudaDeviceSynchronize();
    EXPECT(clean(words, 99), "the pattern over the whole range again");
    cudaDeviceSynchronize();
    el::close(a);
    EXPECT(free_b() == f0, "free %zu after close, %zu before", free_b(), f0);
    cudaFree(bad);
    std::printf("arena: CUDA%d, %zu MiB in %zu MiB pieces: %s\n", dev, mib, piece >> 20, fails ? "FAIL" : "ok");
}

static void plan_test() {
    std::mt19937 rng(5);
    const size_t piece = 8u << 20;
    std::vector<el::PlanLayer> L(40);
    for (size_t i = 0; i < L.size(); ++i) {   // a pair, its split 5 + 4 going round the members, ~123 of 384 slots
        el::PlanLayer& p = L[i];
        p.slots = p.full = 120 + (int) (i % 7);
        p.floor = 18;
        p.dev = i % 2 ? std::vector<int>{1, 0} : std::vector<int>{0, 1};
        p.unit = {9109504, 7288320};
        for (size_t m = 0; m < 2; ++m) {
            p.piece.push_back(piece);
            p.va.push_back(((size_t) p.full * p.unit[m] + (2u << 20) - 1) / (2u << 20) * (2u << 20));
        }
        std::uniform_real_distribution<float> u(0.0f, 100.0f);
        for (int s = 0; s < p.slots - 17; ++s) p.out.push_back(s % 5 ? u(rng) : 0.0f);
        for (int s = 0; s < 384 - p.slots; ++s) p.in.push_back(u(rng) * 0.2f);
        std::sort(p.out.begin(), p.out.end());
        std::sort(p.in.begin(), p.in.end(), std::greater<float>());
    }
    const auto freed = [&](const std::vector<int>& to, int dev) {
        int64_t b = 0;
        for (size_t i = 0; i < L.size(); ++i)
            for (size_t m = 0; m < 2; ++m)
                if (L[i].dev[m] == dev) b += (int64_t) L[i].bytes(m, L[i].slots) - (int64_t) L[i].bytes(m, to[i]);
        return b;
    };
    for (int64_t gib : {1, 8, 16, 24}) {
        const int64_t ask = gib << 30;
        std::vector<int64_t> d{-ask, -ask + (300 << 20)};
        const std::vector<int> to = el::plan(L, d);
        EXPECT(freed(to, 0) >= ask && freed(to, 1) >= ask - (300 << 20), "%lld GiB: freed %lld, %lld", (long long) gib,
               (long long) freed(to, 0), (long long) freed(to, 1));
        EXPECT(freed(to, 0) < ask + (64 << 20) || freed(to, 1) < ask + (64 << 20), "%lld GiB: far more than asked", (long long) gib);
        float hot = 0;   // no layer gave an expert hotter than another's that stayed (its floor apart)
        for (size_t i = 0; i < L.size(); ++i)
            if (to[i] < L[i].slots) hot = std::max(hot, L[i].out[(size_t) (L[i].slots - to[i] - 1)]);
        for (size_t i = 0; i < L.size(); ++i) {
            EXPECT(to[i] >= L[i].floor && to[i] <= L[i].slots, "layer %zu: %d slots", i, to[i]);
            if (to[i] > L[i].floor && L[i].slots - to[i] < (int) L[i].out.size())
                EXPECT(L[i].out[(size_t) (L[i].slots - to[i])] >= hot, "layer %zu keeps a colder expert than one that left", i);
        }
        // grown again with exactly the room that was given back: every slot returns
        std::vector<el::PlanLayer> S = L;
        for (size_t i = 0; i < S.size(); ++i) {
            S[i].slots = to[i];
            for (int k = 0; k < L[i].slots - to[i]; ++k) S[i].in.push_back(L[i].out[(size_t) k]);
            std::sort(S[i].in.begin(), S[i].in.end(), std::greater<float>());
        }
        std::vector<int64_t> r{freed(to, 0), freed(to, 1)};
        const std::vector<int> back = el::plan(S, r);
        for (size_t i = 0; i < S.size(); ++i) EXPECT(back[i] == L[i].slots, "layer %zu back to %d of %d", i, back[i], L[i].slots);
        EXPECT(r[0] == 0 && r[1] == 0, "left over: %lld, %lld", (long long) r[0], (long long) r[1]);
        // half of it: never more than there is
        std::vector<int64_t> h{freed(to, 0) / 2, freed(to, 1) / 2};
        (void) el::plan(S, h);
        EXPECT(h[0] >= 0 && h[1] >= 0, "took more than there is: %lld, %lld", (long long) h[0], (long long) h[1]);
    }
    std::vector<int64_t> all{-(1ll << 50), -(1ll << 50)};   // (more than it has: the floors)
    for (int s : el::plan(L, all)) EXPECT(s == 18, "the floor: %d", s);
    std::vector<int64_t> none{0, 0};
    const std::vector<int> same = el::plan(L, none);
    for (size_t i = 0; i < L.size(); ++i) EXPECT(same[i] == L[i].slots, "nothing asked, layer %zu moved", i);
    std::printf("plan: %s\n", fails ? "FAIL" : "ok");
}

int main(int argc, char** argv) {
    int dev = 0;
    size_t mib = 96;
    bool only_plan = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dev") && i + 1 < argc) dev = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--mib") && i + 1 < argc) mib = (size_t) std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--plan")) only_plan = true;
    }
    plan_test();
    if (!only_plan) arena_test(dev, mib);
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
