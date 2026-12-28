// src/ds4/ds4_ahead_pred.cuh - Lightweight FP16 cross-layer & pre-attention MoE routing predictor
// (WS2: loads self-describing `MAYAAH01` binary trained by tools/ds4/train_ahead_pred.py, pre-allocated before
// place_experts() and executed in ~0.25-0.4 ms/step on CUDA or HIP).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "ds4_pdl.cuh"

namespace maya::ds4 {

static constexpr uint32_t kAheadPredMaxH = 3;
static constexpr uint32_t kAheadPredMaxRank = 256;

struct AheadPredHeader {
    char magic[8];
    uint32_t version;
    uint32_t nl;
    uint32_t dim;
    uint32_t n_exp;
    uint32_t k_exp;
    uint32_t arch_id;      // 1=M1 linear, 2=M2 MLP(SiLU), 3=M3 shared MLP, 4=M4 residual W_gate + MLP(SiLU)
    uint32_t feat_id;      // 1=x_pre_attn, 2=x_ffn
    uint32_t rank;
    uint32_t max_horizon;  // 1..3
    uint32_t has_pre;      // 0/1: optional a=0 pre-attention heads
    uint32_t dtype;        // 1=fp16
    uint32_t flags;        // bit0: residual onto W_gate @ x (M4), bit2: 2nd residual hidden layer (H2)
    uint32_t pre_rank;
    uint32_t reserved[1];
};

static_assert(sizeof(AheadPredHeader) == 64, "AheadPredHeader must be 64 bytes");

// Kernel 1: h[t, r] = act(dot(A[r, 0..dim-1], x[t, 0..dim-1]) + a_b[r])
// Grid: (rank, T), Block: 256 threads. Uses shared-memory reduction (portable CUDA & HIP).
__global__ void ahead_pred_trunk_kernel(const __half* __restrict__ A, const __half* __restrict__ a_b,
                                        const float* __restrict__ x, float* __restrict__ hid,
                                        int dim, int rank, int use_silu) {
    const int r = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const __half* row = A + (size_t) r * (size_t) dim;
    const float* xt = x + (size_t) t * (size_t) dim;

    float sum = 0.0f;
    // Vectorized 4-element stride only when dim is divisible by 4 (avoids misaligned loads on odd dims).
    if ((dim & 3) == 0) {
        const int dim4 = dim >> 2;
        const uint2* row4 = reinterpret_cast<const uint2*>(row);
        const float4* xt4 = reinterpret_cast<const float4*>(xt);
        for (int i = tid; i < dim4; i += (int) blockDim.x) {
            const uint2 hv = row4[i];
            const float4 xv = xt4[i];
            const __half2 h01 = *reinterpret_cast<const __half2*>(&hv.x);
            const __half2 h23 = *reinterpret_cast<const __half2*>(&hv.y);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            sum += f01.x * xv.x + f01.y * xv.y + f23.x * xv.z + f23.y * xv.w;
        }
    } else {
        for (int i = tid; i < dim; i += (int) blockDim.x) {
            sum += __half2float(row[i]) * xt[i];
        }
    }

    __shared__ float sm[256];
    sm[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        float v = sm[0] + (a_b != nullptr ? __half2float(a_b[r]) : 0.0f);
        if (use_silu) v = v / (1.0f + expf(-v));
        hid[(size_t) t * (size_t) rank + (size_t) r] = v;
    }
}

// Kernel 1b (optional 2nd residual hidden layer, flags bit2):
// hid[t, r] += silu(dot(H2[r, 0..rank-1], hid[t, 0..rank-1]) + h2b[r])
// Grid: (1, T), Block: 256 threads (rank <= kAheadPredMaxRank=256 fits in 1 KB shared memory).
__global__ void ahead_pred_h2_kernel(const __half* __restrict__ H2, const __half* __restrict__ h2b,
                                     float* __restrict__ hid, int rank) {
    const int r = (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    float* ht = hid + (size_t) t * (size_t) rank;
    __shared__ float sh[kAheadPredMaxRank];
    if (r < rank) sh[r] = ht[r];
    __syncthreads();
    if (r < rank) {
        const __half* row = H2 + (size_t) r * (size_t) rank;
        float sum = (h2b != nullptr ? __half2float(h2b[r]) : 0.0f);
        for (int j = 0; j < rank; ++j) sum += __half2float(row[j]) * sh[j];
        const float act = sum / (1.0f + expf(-sum));
        ht[r] = sh[r] + act;
    }
}

// Kernel 2: out[t * ldy + e] = (residual ? out[t * ldy + e] : 0) + dot(B[e, 0..rank-1], hid[t, 0..rank-1]) + b_b[e]
// Grid: ((n_exp + 31) / 32, T), Block: 32 threads (1 thread per expert, rank <= 256 fits in L1/registers).
__global__ void ahead_pred_head_kernel(const __half* __restrict__ B, const __half* __restrict__ b_b,
                                       const float* __restrict__ hid, float* __restrict__ out,
                                       const float* __restrict__ gate_bias,
                                       int n_exp, int rank, int ldy, int residual) {
    const int e = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (e >= n_exp) return;
    const __half* brow = B + (size_t) e * (size_t) rank;
    const float* ht = hid + (size_t) t * (size_t) rank;
    float sum = (b_b != nullptr ? __half2float(b_b[e]) : 0.0f);
    for (int r = 0; r < rank; ++r) {
        sum += __half2float(brow[r]) * ht[r];
    }
    const size_t oi = (size_t) t * (size_t) ldy + (size_t) e;
    if (residual) {
        // Exact DeepSeek-V4.1-Flash routing score space: sqrt(softplus(W_gate @ x)) + gate_bias + delta
        const float lg = out[oi];
        const float sp = lg > 20.0f ? lg : log1pf(expf(lg));
        out[oi] = sqrtf(sp) + (gate_bias != nullptr ? gate_bias[e] : 0.0f) + sum;
    } else {
        out[oi] = sum;
    }
}

struct AheadPredLayer {
    int dev = -1;
    uint32_t H = 0;
    __half* d_A = nullptr;
    __half* d_ab = nullptr;
    __half* d_H2 = nullptr;
    __half* d_h2b = nullptr;
    __half* d_B[kAheadPredMaxH] = {};
    __half* d_bb[kAheadPredMaxH] = {};
    // Optional a=0 pre-attention head
    bool has_pre = false;
    __half* d_pA = nullptr;
    __half* d_pab = nullptr;
    __half* d_pB = nullptr;
    __half* d_pbb = nullptr;
};

struct AheadPred {
    bool loaded = false;
    int max_T = 0;
    AheadPredHeader hdr{};
    std::vector<AheadPredLayer> layers;
    std::vector<int> dev_ids;
    std::vector<float*> dev_hid;        // [ndev] scratch [kWin * max(rank, pre_rank)]
    std::vector<size_t> dev_bytes;      // [ndev] exact VRAM bytes allocated on each device

    ~AheadPred() { free_all(); }

    void free_all() {
        for (size_t il = 0; il < layers.size(); ++il) {
            const AheadPredLayer& ly = layers[il];
            if (ly.dev < 0 || (size_t) ly.dev >= dev_ids.size()) continue;
            cudaSetDevice(dev_ids[(size_t) ly.dev]);
            if (ly.d_A) cudaFree(ly.d_A);
            if (ly.d_ab) cudaFree(ly.d_ab);
            if (ly.d_H2) cudaFree(ly.d_H2);
            if (ly.d_h2b) cudaFree(ly.d_h2b);
            for (uint32_t h = 0; h < kAheadPredMaxH; ++h) {
                if (ly.d_B[h]) cudaFree(ly.d_B[h]);
                if (ly.d_bb[h]) cudaFree(ly.d_bb[h]);
            }
            if (ly.d_pA) cudaFree(ly.d_pA);
            if (ly.d_pab) cudaFree(ly.d_pab);
            if (ly.d_pB) cudaFree(ly.d_pB);
            if (ly.d_pbb) cudaFree(ly.d_pbb);
        }
        for (size_t di = 0; di < dev_hid.size(); ++di) {
            if (dev_hid[di] != nullptr && di < dev_ids.size()) {
                cudaSetDevice(dev_ids[di]);
                cudaFree(dev_hid[di]);
            }
        }
        layers.clear();
        dev_hid.clear();
        dev_bytes.clear();
        dev_ids.clear();
        max_T = 0;
        loaded = false;
    }

    static bool validate_header(const AheadPredHeader& h, int exp_nl, int exp_dim, int exp_n_exp,
                                std::string& err) {
        if (std::memcmp(h.magic, "MAYAAH01", 8) != 0) {
            err = "ahead-pred: bad magic (expected MAYAAH01)";
            return false;
        }
        if (h.version != 1 || h.dtype != 1) {
            err = "ahead-pred: unsupported version or dtype";
            return false;
        }
        if (h.arch_id < 1 || h.arch_id > 4) {
            err = "ahead-pred: unsupported arch_id (expected 1..4)";
            return false;
        }
        if (h.feat_id != 2) {
            err = "ahead-pred: unsupported feat_id (expected 2 = x_ffn)";
            return false;
        }
        if ((int) h.nl != exp_nl || (int) h.dim != exp_dim || (int) h.n_exp != exp_n_exp) {
            err = "ahead-pred: geometry mismatch (nl/dim/n_exp)";
            return false;
        }
        if (h.rank == 0 || h.rank > kAheadPredMaxRank || h.max_horizon == 0 || h.max_horizon > kAheadPredMaxH) {
            err = "ahead-pred: invalid rank or max_horizon";
            return false;
        }
        if (h.has_pre != 0 && (h.pre_rank == 0 || h.pre_rank > kAheadPredMaxRank)) {
            err = "ahead-pred: invalid pre_rank";
            return false;
        }
        if ((h.flags & ~5u) != 0u) {
            err = "ahead-pred: unsupported flags";
            return false;
        }
        return true;
    }

    // Load weights onto per-layer CUDA devices (call BEFORE place_experts() so dev_bytes can be added to d.weights).
    bool load(const std::string& path, int exp_nl, int exp_dim, int exp_n_exp, int kwin,
              const std::vector<int>& layer_dev_idx, const std::vector<int>& cuda_dev_ids, std::string& err,
              bool load_pre_attn = false) {
        free_all();
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            err = "ahead-pred: cannot open " + path;
            return false;
        }
        AheadPredHeader h{};
        if (std::fread(&h, 1, sizeof(h), f) != sizeof(h)) {
            std::fclose(f);
            err = "ahead-pred: truncated header in " + path;
            return false;
        }
        if (!validate_header(h, exp_nl, exp_dim, exp_n_exp, err)) {
            std::fclose(f);
            return false;
        }
        hdr = h;
        dev_ids = cuda_dev_ids;
        dev_bytes.assign(cuda_dev_ids.size(), 0);
        dev_hid.assign(cuda_dev_ids.size(), nullptr);
        layers.assign((size_t) h.nl, AheadPredLayer{});

        auto upload_u16 = [&](int di, size_t n_elems, __half** dst) -> bool {
            std::vector<uint16_t> buf(n_elems);
            if (std::fread(buf.data(), 2, n_elems, f) != n_elems) {
                err = "ahead-pred: truncated weight tensor in " + path;
                return false;
            }
            cudaSetDevice(dev_ids[(size_t) di]);
            const size_t bytes = n_elems * 2;
            if (cudaMalloc((void**) dst, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "ahead-pred: cudaMalloc failed";
                return false;
            }
            if (cudaMemcpy(*dst, buf.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "ahead-pred: cudaMemcpy failed";
                return false;
            }
            dev_bytes[(size_t) di] += bytes;
            return true;
        };

        // Main cross-layer heads
        for (uint32_t il = 0; il < h.nl; ++il) {
            uint32_t rec[2] = {};
            if (std::fread(rec, 4, 2, f) != 2 || rec[0] != il || rec[1] > h.max_horizon) {
                std::fclose(f);
                free_all();
                err = "ahead-pred: corrupt layer record header";
                return false;
            }
            const int di = (il < layer_dev_idx.size()) ? layer_dev_idx[il] : 0;
            if (di < 0 || (size_t) di >= dev_ids.size()) {
                std::fclose(f);
                free_all();
                err = "ahead-pred: layer device index out of range";
                return false;
            }
            layers[il].dev = di;
            layers[il].H = rec[1];
            if (rec[1] > 0) {
                if (!upload_u16(di, (size_t) h.rank * (size_t) h.dim, &layers[il].d_A) ||
                    !upload_u16(di, (size_t) h.rank, &layers[il].d_ab)) {
                    std::fclose(f);
                    free_all();
                    return false;
                }
                if ((h.flags & 4u) != 0u) {
                    if (!upload_u16(di, (size_t) h.rank * (size_t) h.rank, &layers[il].d_H2) ||
                        !upload_u16(di, (size_t) h.rank, &layers[il].d_h2b)) {
                        std::fclose(f);
                        free_all();
                        return false;
                    }
                }
                for (uint32_t a = 0; a < rec[1]; ++a) {
                    if (!upload_u16(di, (size_t) h.n_exp * (size_t) h.rank, &layers[il].d_B[a]) ||
                        !upload_u16(di, (size_t) h.n_exp, &layers[il].d_bb[a])) {
                        std::fclose(f);
                        free_all();
                        return false;
                    }
                }
            }
        }

        // Optional a=0 pre-attention heads (skipped if load_pre_attn == false to save VRAM)
        if (h.has_pre != 0 && load_pre_attn) {
            for (uint32_t il = 0; il < h.nl; ++il) {
                uint32_t rec[2] = {};
                if (std::fread(rec, 4, 2, f) != 2 || rec[0] != il || rec[1] > 1) {
                    std::fclose(f);
                    free_all();
                    err = "ahead-pred: corrupt pre-attn record header";
                    return false;
                }
                const int di = layers[il].dev;
                if (rec[1] == 1) {
                    layers[il].has_pre = true;
                    if (!upload_u16(di, (size_t) h.pre_rank * (size_t) h.dim, &layers[il].d_pA) ||
                        !upload_u16(di, (size_t) h.pre_rank, &layers[il].d_pab) ||
                        !upload_u16(di, (size_t) h.n_exp * (size_t) h.pre_rank, &layers[il].d_pB) ||
                        !upload_u16(di, (size_t) h.n_exp, &layers[il].d_pbb)) {
                        std::fclose(f);
                        free_all();
                        return false;
                    }
                }
            }
        }
        std::fclose(f);

        // Allocate tiny hidden scratch per device
        max_T = std::max(1, kwin);
        const uint32_t max_r = std::max(h.rank, (h.has_pre && load_pre_attn) ? h.pre_rank : 0u);
        const size_t hid_bytes = (size_t) max_T * (size_t) max_r * sizeof(float);
        for (size_t di = 0; di < dev_ids.size(); ++di) {
            cudaSetDevice(dev_ids[di]);
            if (cudaMalloc((void**) &dev_hid[di], hid_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                free_all();
                err = "ahead-pred: cudaMalloc(hid) failed";
                return false;
            }
            dev_bytes[di] += hid_bytes;
        }
        loaded = true;
        return true;
    }

    bool active() const { return loaded; }
    static bool should_use(int active_convs, int min_par) { return min_par > 0 && active_convs >= min_par; }
    bool is_residual() const { return loaded && ((hdr.flags & 1u) != 0); }
    bool has_h2() const { return loaded && ((hdr.flags & 4u) != 0); }
    int max_horizon() const { return loaded ? (int) hdr.max_horizon : 0; }
    size_t total_bytes() const {
        size_t s = 0;
        for (size_t b : dev_bytes) s += b;
        return s;
    }

    // Compute shared hidden trunk for layer `il` into dev_hid[di], then produce/add horizon `a` (1..H) into `glog_out`.
    void run_trunk(int il, const float* x, int T, cudaStream_t s) const {
        if (!loaded || il < 0 || (size_t) il >= layers.size()) return;
        const AheadPredLayer& ly = layers[(size_t) il];
        if (ly.H == 0 || ly.d_A == nullptr || T <= 0 || T > max_T) return;
        const int use_silu = (hdr.arch_id >= 2) ? 1 : 0;
        dim3 grid(hdr.rank, (unsigned) T, 1);
        raw_launch(ahead_pred_trunk_kernel, grid, 256, 0, s,
                   ly.d_A, ly.d_ab, x, dev_hid[(size_t) ly.dev], (int) hdr.dim, (int) hdr.rank, use_silu);
        if (ly.d_H2 != nullptr) {
            dim3 g2(1u, (unsigned) T, 1u);
            raw_launch(ahead_pred_h2_kernel, g2, kAheadPredMaxRank, 0, s,
                       ly.d_H2, ly.d_h2b, dev_hid[(size_t) ly.dev], (int) hdr.rank);
        }
    }

    void run_head(int il, int a, float* glog_out, int ldy, int T, cudaStream_t s,
                  const float* gate_bias = nullptr) const {
        if (!loaded || il < 0 || (size_t) il >= layers.size()) return;
        const AheadPredLayer& ly = layers[(size_t) il];
        if (a < 1 || (uint32_t) a > ly.H || ly.d_B[a - 1] == nullptr || T <= 0 || T > max_T) return;
        const int res = is_residual() ? 1 : 0;
        dim3 grid(((unsigned) hdr.n_exp + 31u) / 32u, (unsigned) T, 1);
        raw_launch(ahead_pred_head_kernel, grid, 32, 0, s,
                   ly.d_B[a - 1], ly.d_bb[a - 1], dev_hid[(size_t) ly.dev], glog_out, gate_bias,
                   (int) hdr.n_exp, (int) hdr.rank, ldy, res);
    }

    void run_pre_attn(int il, const float* x_pre, float* glog_out, int ldy, int T, cudaStream_t s,
                      const float* gate_bias = nullptr) const {
        if (!loaded || il < 0 || (size_t) il >= layers.size()) return;
        const AheadPredLayer& ly = layers[(size_t) il];
        if (!ly.has_pre || ly.d_pA == nullptr || T <= 0 || T > max_T) return;
        const int use_silu = (hdr.arch_id >= 2) ? 1 : 0;
        const int res = is_residual() ? 1 : 0;
        dim3 g1(hdr.pre_rank, (unsigned) T, 1);
        raw_launch(ahead_pred_trunk_kernel, g1, 256, 0, s,
                   ly.d_pA, ly.d_pab, x_pre, dev_hid[(size_t) ly.dev], (int) hdr.dim, (int) hdr.pre_rank, use_silu);
        dim3 g2(((unsigned) hdr.n_exp + 31u) / 32u, (unsigned) T, 1);
        raw_launch(ahead_pred_head_kernel, g2, 32, 0, s,
                   ly.d_pB, ly.d_pbb, dev_hid[(size_t) ly.dev], glog_out, gate_bias,
                   (int) hdr.n_exp, (int) hdr.pre_rank, ldy, res);
    }
};

}  // namespace maya::ds4
