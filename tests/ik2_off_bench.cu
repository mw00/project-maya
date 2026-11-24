// tests/ik2_off_bench.cu - the lane's GPU kernels (ik2_off.cu: off_gate_up_x, off_down_x) alone at Mini's sizes: K slots of NVFP4 experts, the
// time of each launch and the bytes it reads a second.  nvcc-free: cmake --build build-test --target ik2_off_bench
#include <cstdio>
#include <random>
#include <vector>

#include "ik2_exact.h"
#include "ik2_off.cuh"

using namespace ik2;
#define CK(x) do { cudaError_t r_ = (x); if (r_ != cudaSuccess) { std::printf("cuda %s: %s\n", #x, cudaGetErrorString(r_)); return 1; } } while (0)



// the lane kernels' NVFP4 sub-block decode (ik2_off.cu's sub_w: 16 weights, ik2_exact.h's values), copied
__device__ __forceinline__ float kv4(uint32_t mags, uint32_t code) {
    const float m = (float) ((mags >> (4 * (code & 7u))) & 0xFu);
    return (code & 8u) ? -m : m;
}
__device__ __forceinline__ void decode16(uint32_t q0, uint32_t q1, float d, float* w) {
    const uint32_t mags = 0xC8643210u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t by = ((j < 4 ? q0 : q1) >> (8 * (j & 3))) & 0xFFu;
        w[j] = x::mul(kv4(mags, by & 0xF), d);
        w[j + 8] = x::mul(kv4(mags, by >> 4), d);
    }
}
__device__ __forceinline__ void sub_w_old(const uint8_t* row, int s, float* w) {
    const uint8_t* b = row + (size_t) (s >> 2) * 36;
    const int c = s & 3;
    const uint32_t sc = *(const uint32_t*) b;
    decode16(*(const uint32_t*) (b + 4 + 8 * c), *(const uint32_t*) (b + 8 + 8 * c), x::ue4m3((uint8_t) (sc >> (8 * c))), w);
}
// ---- variants of off_gate_up_x_kernel (a copy) to see what its time is made of
enum { kFull = 0, kNoLoad = 1, kNoCompute = 2, kPrefetch = 3, kRef = 4, kUnroll2 = 5, kUnroll4 = 6 };
template <int V>
__global__ void __launch_bounds__(256) gu_variant(const uint8_t* const* blob, const int* cls, size_t eb0, const float* __restrict__ xin, int C, int F, float* __restrict__ h) {
    const int slot = blockIdx.y;
    const uint8_t* base = blob[slot];
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < C; i += blockDim.x) xs[i] = xin[i];
    __syncthreads();
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3), t = threadIdx.x & 7;
    const uint8_t* row = base + (t >= 4 ? eb0 : 0) + (size_t) r * x::row_bytes(x::kNVFP4, C);
    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
    const int c = t & 3;
    if (V == kNoCompute) {   // loads only: fold the three words into the accumulators
        uint32_t m = 0;
        for (int s = c; s < C / 16; s += 4) {
            const uint8_t* b = row + (size_t) (s >> 2) * 36;
            m ^= *(const uint32_t*) b ^ *(const uint32_t*) (b + 4 + 8 * c) ^ *(const uint32_t*) (b + 8 + 8 * c);
        }
        acc[0] = __uint_as_float(m & 0x3fffffffu);
    } else if (V == kNoLoad) {   // decode + FMA on a block's words that never leave the registers
        const uint8_t* b = row;
        const uint32_t w0 = *(const uint32_t*) b, w1 = *(const uint32_t*) (b + 4), w2 = *(const uint32_t*) (b + 8);
        uint8_t blk[36];
        for (int i = 0; i < 9; ++i) ((uint32_t*) blk)[i] = w0 + i * w1 + w2;
        for (int s = c; s < C / 16; s += 4) {
            float w[16];
            blk[0] = (uint8_t) (0x20 + (s & 7)); blk[1] = blk[0]; blk[2] = blk[0]; blk[3] = blk[0];
            sub_w_old(blk, c + 4 * (s & 0), w);
            const float* xp = xs + 16 * s;
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] = x::fma(xp[j], w[j], acc[j]);
        }
    } else if (V == kPrefetch) {   // the next sub-block's words loaded before this one's decode
        int s = c;
        const uint8_t* b = row + (size_t) (s >> 2) * 36;
        uint32_t sc = *(const uint32_t*) b, q0 = *(const uint32_t*) (b + 4 + 8 * c), q1 = *(const uint32_t*) (b + 8 + 8 * c);
        for (; s < C / 16; s += 4) {
            const int sn = s + 4;
            uint32_t sc2 = 0, p0 = 0, p1 = 0;
            if (sn < C / 16) { const uint8_t* bn = row + (size_t) (sn >> 2) * 36; sc2 = *(const uint32_t*) bn; p0 = *(const uint32_t*) (bn + 4 + 8 * c); p1 = *(const uint32_t*) (bn + 8 + 8 * c); }
            uint8_t blk[16]; ((uint32_t*) blk)[0] = sc; ((uint32_t*) blk)[1] = q0; ((uint32_t*) blk)[2] = q1;
            const float d = x::ue4m3((uint8_t) (sc >> (8 * c)));
            float w[16];
            decode16(q0, q1, d, w);
            const float* xp = xs + 16 * s;
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] = x::fma(xp[j], w[j], acc[j]);
            sc = sc2; q0 = p0; q1 = p1;
        }
    } else if (V == kUnroll2 || V == kUnroll4) {   // the loop unrolled: the iterations' loads issued together
#pragma unroll (V == kUnroll2 ? 2 : 4)
        for (int s = c; s < C / 16; s += 4) {
            float w[16];
            sub_w_old(row, s, w);
            const float* xp = xs + 16 * s;
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] = x::fma(xp[j], w[j], acc[j]);
        }
    } else {   // as off_gate_up_x_kernel (kRef: with the first decode form)
        for (int s = c; s < C / 16; s += 4) {
            float w[16];
            sub_w_old(row, s, w);
            const float* xp = xs + 16 * s;
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] = x::fma(xp[j], w[j], acc[j]);
        }
    }
    for (int j = 0; j < 16; ++j) acc[j] = x::add(acc[j], __shfl_xor_sync(0xffffffffu, acc[j], 1));
    for (int j = 0; j < 16; ++j) acc[j] = x::add(acc[j], __shfl_xor_sync(0xffffffffu, acc[j], 2));
    const float d = x::tree16(acc);
    if (t == 0 && r < F) h[(size_t) slot * F + r] = d;
}

int main(int argc, char** argv) {
    const int C = 2304, F = 1152, K = argc > 1 ? std::atoi(argv[1]) : 8, ty = x::kNVFP4;
    const size_t gb = x::row_bytes(ty, C) * F, db = x::row_bytes(ty, F) * C, eb = 2 * gb + db;
    std::mt19937 g(5);
    std::vector<uint8_t> e(eb * K);
    for (auto& b : e) b = (uint8_t) g();
    for (int s = 0; s < K; ++s) {   // (scales: small E4M3 values)
        uint8_t* p = e.data() + eb * s;
        for (size_t r = 0; r < (size_t) 2 * F; ++r) for (int i = 0; i < C / 64; ++i) for (int c = 0; c < 4; ++c) p[r * x::row_bytes(ty, C) + i * 36 + c] = 0x20 + g() % 40;
        p += 2 * gb;
        for (size_t r = 0; r < (size_t) C; ++r) for (int i = 0; i < F / 64; ++i) for (int c = 0; c < 4; ++c) p[r * x::row_bytes(ty, F) + i * 36 + c] = 0x20 + g() % 40;
    }
    uint8_t* dex; CK(cudaMalloc(&dex, eb * K)); CK(cudaMemcpy(dex, e.data(), eb * K, cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> blob(K); for (int s = 0; s < K; ++s) blob[s] = dex + eb * s;
    const uint8_t** dblob; int* dcls; float *dx, *dsg, *dsu, *dh, *dy;
    CK(cudaMalloc(&dblob, K * sizeof(void*))); CK(cudaMemcpy(dblob, blob.data(), K * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dcls, K * 4)); CK(cudaMemset(dcls, 0, K * 4));
    std::vector<float> xv(C), sg(K, 0.5f), su(K, 1.0f); std::normal_distribution<float> nd(0, 1); for (auto& v : xv) v = nd(g);
    CK(cudaMalloc(&dx, C * 4)); CK(cudaMemcpy(dx, xv.data(), C * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dsg, K * 4)); CK(cudaMemcpy(dsg, sg.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dsu, K * 4)); CK(cudaMemcpy(dsu, su.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dh, (size_t) K * F * 4)); CK(cudaMemset(dh, 0, (size_t) K * F * 4)); CK(cudaMalloc(&dy, (size_t) K * C * 4));
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    auto time = [&](auto&& f) {
        for (int i = 0; i < 20; ++i) f();
        cudaEventRecord(a); for (int i = 0; i < 200; ++i) f(); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); return ms * 1000.0f / 200;
    };
    const float t1 = time([&] { k::off_gate_up_x(dblob, dcls, K, ty, gb, dx, C, F, dsg, dsu, 4.0f, 25.0f, dh, nullptr); });
    const float t2 = time([&] { k::off_down_x(dblob, dcls, K, ty, 2 * gb, dh, C, F, dy, nullptr); });
    const char* vn[] = {"copy of the kernel", "decode + FMA only, no global loads", "global loads only, no compute", "loads one iteration ahead", "", "loop unrolled by 2", "loop unrolled by 4"};
    for (int v = 0; v < 7; ++v) {
        if (v == 4) continue;
        auto launch = [&]() {
            const dim3 g((F + 31) / 32, K);
            if (v == 0) gu_variant<kFull><<<g, 256, C * 4>>>(dblob, dcls, gb, dx, C, F, dh);
            else if (v == 1) gu_variant<kNoLoad><<<g, 256, C * 4>>>(dblob, dcls, gb, dx, C, F, dh);
            else if (v == 2) gu_variant<kNoCompute><<<g, 256, C * 4>>>(dblob, dcls, gb, dx, C, F, dh);
            else if (v == 3) gu_variant<kPrefetch><<<g, 256, C * 4>>>(dblob, dcls, gb, dx, C, F, dh);
            else if (v == 5) gu_variant<kUnroll2><<<g, 256, C * 4>>>(dblob, dcls, gb, dx, C, F, dh);
            else gu_variant<kUnroll4><<<g, 256, C * 4>>>(dblob, dcls, gb, dx, C, F, dh);
        };
        std::printf("  variant %-40s %.1f us\n", vn[v], time(launch));
    }
    const double b1 = (double) K * 2 * gb, b2 = (double) K * db;
    std::printf("K=%d NVFP4 C=%d F=%d: gate/up %.1f us (%.0f GB/s), down %.1f us (%.0f GB/s), together %.1f us a visit (%.0f MB; floor at 585 GB/s %.0f us)\n", K, C, F, t1,
                b1 / t1 / 1e3, t2, b2 / t2 / 1e3, t1 + t2, (b1 + b2) / 1e6, (b1 + b2) / 585e3);
    return 0;
}
