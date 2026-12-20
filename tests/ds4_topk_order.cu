// tests/ds4_topk_order.cu - ds4 topk (both single-pass topk_kernel and segmented topk_seg_kernel +
// topk_merge_kernel) against an exact host reference: values above the k-th in ascending position order,
// then ties at the k-th in ascending position order. Exercises 32K (32768), 52K (53248), and 128K (131072)
// row lengths (plus edge and 200K lengths) at k = 512 and k = 2048 across random, heavy-tie, and constant
// distributions, repeatability, multi-row batches, candidate mapping, and SYCL dynamic shared memory cap checks.
//   nvcc -O3 -std=c++17 -arch=native -I include -I src/ds4 tests/ds4_topk_order.cu src/ds4/ds4_kernels.cu \
//        src/ds4/ds4_host_ar.cpp -Xcompiler -mavx2,-mfma,-mf16c -o build/ds4_topk_order
#include "ds4_kernels.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace maya::ds4;

namespace {

uint32_t ord_key_host(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

bool verify_scores_and_order(const std::vector<float>& v, const std::vector<int>& want, const int* got, int k,
                             float kth) {
    bool in_eq = false;
    const uint32_t kth_key = ord_key_host(kth);
    for (int j = 0; j < k; ++j) {
        if (got[j] != want[(size_t) j]) return false;
        const float s = v[(size_t) got[j]];
        const float sw = v[(size_t) want[(size_t) j]];
        if (std::memcmp(&s, &sw, sizeof(float)) != 0) return false;
        const uint32_t key = ord_key_host(s);
        if (key < kth_key) return false;
        if (key == kth_key) in_eq = true;
        else if (in_eq) return false;
        if (j > 0) {
            const bool prev_eq = ord_key_host(v[(size_t) got[j - 1]]) == kth_key;
            const bool cur_eq = key == kth_key;
            if (prev_eq == cur_eq && got[j - 1] >= got[j]) return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    int fails = 0;

#if defined(MAYA_USE_SYCL) && !defined(MAYA_USE_HIP)
    {
        int dev = 0, optin = 0;
        cudaDeviceProp prop{};
        const bool ok_dev = cudaGetDevice(&dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                            cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        const size_t hw_slm = prop.sharedMemPerBlock;
        const int cap = topk_merge_cap_for(hw_slm, optin > 0 ? (size_t) optin : (size_t) MAYA_SYCL_DYN_SHARED_BYTES);
        const size_t req_smem = topk_merge_smem_bytes(cap);
        const bool ok_cap = ok_dev && optin > 0 && optin <= MAYA_SYCL_DYN_SHARED_BYTES &&
                            prop.sharedMemPerBlockOptin == (size_t) optin && hw_slm >= (size_t) optin &&
                            req_smem <= (size_t) MAYA_SYCL_DYN_SHARED_BYTES &&
                            req_smem + (size_t) kTopkMergeStaticReserveBytes <= hw_slm;
        const cudaError_t ok_attr = cudaFuncSetAttribute((void*) 0, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) req_smem);
        const cudaError_t bad_attr =
            cudaFuncSetAttribute((void*) 0, cudaFuncAttributeMaxDynamicSharedMemorySize, MAYA_SYCL_DYN_SHARED_BYTES + 16);
        const bool ok_attrs = (ok_attr == cudaSuccess) && (bad_attr != cudaSuccess);
        std::printf("sycl slm check: device=%s hw_slm=%zu optin=%d compiled_cap=%d merge_cap=%d req_smem=%zu -> %s\n",
                    prop.name, hw_slm, optin, (int) MAYA_SYCL_DYN_SHARED_BYTES, cap, req_smem,
                    (ok_cap && ok_attrs) ? "OK" : "FAIL");
        fails += !(ok_cap && ok_attrs);
    }
#endif

    std::mt19937 rng(7);
    struct Case {
        int n;
        int k;
    };
    const Case cases[] = {
        {513, 512},
        {600, 512},
        {4096, 512},
        {32768, 512},
        {53248, 512},
        {70000, 512},
        {131072, 512},
        {200000, 512},
        {32768, 2048},
        {53248, 2048},
        {131072, 2048},
    };

    for (const Case& tc : cases) {
        const int n = tc.n;
        const int k = tc.k;
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<float> v((size_t) n);
            std::uniform_int_distribution<int> few(0, 20);
            std::normal_distribution<float> nd;
            for (float& x : v) x = kind == 0 ? nd(rng) : kind == 1 ? (float) (few(rng) / 4) : 1.5f;   // (ties: 1, all: 2)
            // the reference: positions by value descending, ties by position; the top k; then the run above the k-th
            // value in position order, then the k-th's ties in position order
            std::vector<int> ord((size_t) n);
            for (int i = 0; i < n; ++i) ord[(size_t) i] = i;
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return v[(size_t) a] > v[(size_t) b]; });
            const float kth = v[(size_t) ord[(size_t) k - 1]];
            std::vector<int> want;
            want.reserve((size_t) k);
            for (int i = 0; i < n; ++i)
                if (v[(size_t) i] > kth) want.push_back(i);
            for (int i = 0; i < n && (int) want.size() < k; ++i)
                if (v[(size_t) i] == kth) want.push_back(i);
            float* dv = nullptr;
            int* dout = nullptr;
            cudaMalloc(&dv, (size_t) 3 * n * 4);
            cudaMalloc(&dout, (size_t) 3 * 2 * k * 4);
            for (int t = 0; t < 3; ++t) cudaMemcpy(dv + (size_t) t * n, v.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
            Rows r;
            r.n[0] = n;
            r.k[0] = k;
            topk(dv, n, 1, r, nullptr, 0, 1, dout, k, nullptr);
            topk(dv, n, 1, r, nullptr, 0, 1, dout + k, k, nullptr);
            std::vector<int> got((size_t) 2 * k);
            cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
            bool ok = verify_scores_and_order(v, want, got.data(), k, kth) &&
                      std::equal(got.begin(), got.begin() + k, got.begin() + k);
            // the scratch path: three rows (the same scores), twice; and with candidates (block b of the row at
            // position 7 * b + 3 of blk 4: the picks' positions mapped)
            TopkScratch sc;
            sc.T = 16, sc.P = kTopkSegMax, sc.K = k;
            cudaMalloc(&sc.val, (size_t) sc.T * sc.P * sc.K * 4);
            cudaMalloc(&sc.idx, (size_t) sc.T * sc.P * sc.K * 4);
            cudaMalloc(&sc.cnt, (size_t) sc.T * sc.P * 4);
            cudaMalloc(&sc.kth, (size_t) sc.T * sc.P * 4);
            Rows r3;
            for (int t = 0; t < 3; ++t) r3.n[t] = n, r3.k[t] = k;
            bool seg_ok = true;
            for (int rep = 0; rep < 2; ++rep) {
                topk(dv, n, 3, r3, nullptr, 0, 1, dout, 2 * k, nullptr, &sc);
                std::vector<int> g3((size_t) 3 * 2 * k);
                cudaMemcpy(g3.data(), dout, g3.size() * 4, cudaMemcpyDeviceToHost);
                for (int t = 0; t < 3; ++t)
                    seg_ok = seg_ok && verify_scores_and_order(v, want, g3.data() + (size_t) t * 2 * k, k, kth) &&
                             std::equal(got.begin(), got.begin() + k, g3.begin() + (long) t * 2 * k);
            }
            const int blk = 4, nb = (n + blk - 1) / blk;
            std::vector<int> cand((size_t) nb);
            for (int b2 = 0; b2 < nb; ++b2) cand[(size_t) b2] = 7 * b2 + 3;
            int* dc = nullptr;
            cudaMalloc(&dc, (size_t) nb * 4);
            cudaMemcpy(dc, cand.data(), (size_t) nb * 4, cudaMemcpyHostToDevice);
            topk(dv, n, 1, r, dc, 0, blk, dout, k, nullptr, &sc);
            std::vector<int> gc((size_t) k);
            cudaMemcpy(gc.data(), dout, (size_t) k * 4, cudaMemcpyDeviceToHost);
            for (int j = 0; j < k; ++j)
                seg_ok = seg_ok && gc[(size_t) j] == cand[(size_t) want[(size_t) j] / blk] * blk + want[(size_t) j] % blk;
            cudaFree(dc);
            cudaFree(sc.val);
            cudaFree(sc.idx);
            cudaFree(sc.cnt);
            cudaFree(sc.kth);
            std::printf("n %6d k %4d, %s: single=%s; segmented=%s\n", n, k,
                        kind == 0 ? "random    " : kind == 1 ? "heavy ties" : "one value ",
                        ok ? "OK" : "WRONG", seg_ok ? "OK" : "WRONG");
            ok = ok && seg_ok;
            fails += !ok;
            cudaFree(dv);
            cudaFree(dout);
        }
    }
    std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}
