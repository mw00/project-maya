// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4g_p4.cu - Dedicated Pascal (sm_61..69) CUDA compilation unit.
// Compiled ONLY for sm_6x architectures via cmake/qwen4moe.cmake so sm_70..120 cubins emit zero Pascal code.

#include "q4g_p4.h"

#include "q4_gpu.h"
#include "q4k_attn_p4.h"
#include "q4k_f32_p4.h"
#include "q4k_fitq_p4_gemm.h"
#include "q4k_i8g128_p4.h"
#include "q4k_qsa_p4.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_p4_gemm_nt, 2) q4g_p4_fitq_gemm_entry(const q4a_fitq_p4_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_p4_gemm<q4k_fitq_p4_gemm_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_i8_p4_nt, 2) q4g_p4_i8g128_gemm_entry(const q4a_i8g128_imma_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_p4_gemm<q4k_i8_p4_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_i8_p4_nt, 2) q4g_p4_i8g128_hc_mix4_entry(const q4a_i8g128_imma_hc_mix4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_p4_hc_mix4<q4k_i8_p4_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_attn_p4_nt, 2) q4g_p4_attn_pf_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_p4_pf<q4k_attn_p4_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_qsa_p4_nt, 2) q4g_p4_qsa_score_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_score_p4<q4k_qsa_p4_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_f32_p4_nt, 2) q4g_p4_i8g128_f32x_gemm_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_f32x_p4_gemm<q4k_f32_p4_nt>(q4_item(), lds, a);
}

struct q4_p4_am_slot {
    float    v;
    int32_t  i;
    uint32_t bad;
    uint32_t pad;
};

constexpr int q4g_p4_am_nb = 64;
constexpr int q4g_p4_am_nt = 256;

__global__ void Q4_LAUNCH_BOUNDS(q4g_p4_am_nt)
q4g_p4_argmax_p1(const float * __restrict__ logits, int32_t n_vocab, q4_p4_am_slot * __restrict__ scratch) {
    const int32_t row    = (int32_t) blockIdx.y;
    const int32_t blk    = (int32_t) blockIdx.x;
    const int32_t tid    = (int32_t) threadIdx.x;
    const float * r      = logits + (int64_t) row * (int64_t) n_vocab;
    float         bv     = 0.0f;
    int32_t       bi     = -1;
    uint32_t      bad    = 0u;
    const int32_t stride = q4g_p4_am_nb * q4g_p4_am_nt;
    for (int32_t j = blk * q4g_p4_am_nt + tid; j < n_vocab; j += stride) {
        const float    v    = r[j];
        const uint32_t bits = __float_as_uint(v);
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            bad = 1u;
        } else if (bi < 0 || v > bv || (v == bv && j < bi)) {
            bv = v;
            bi = j;
        }
    }
    __shared__ float    sv[q4g_p4_am_nt];
    __shared__ int32_t  si[q4g_p4_am_nt];
    __shared__ uint32_t sb[q4g_p4_am_nt];
    sv[tid] = bv;
    si[tid] = bi;
    sb[tid] = bad;
    __syncthreads();
    for (int off = q4g_p4_am_nt >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const float    ov = sv[tid + off];
            const int32_t  oi = si[tid + off];
            const uint32_t ob = sb[tid + off];
            sb[tid] |= ob;
            if (oi >= 0 && (si[tid] < 0 || ov > sv[tid] || (ov == sv[tid] && oi < si[tid]))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        scratch[(size_t) row * (size_t) q4g_p4_am_nb + (size_t) blk] = q4_p4_am_slot{sv[0], si[0], sb[0], 0u};
    }
}

__global__ void Q4_LAUNCH_BOUNDS(q4g_p4_am_nb)
q4g_p4_argmax_p2(const q4_p4_am_slot * __restrict__ scratch, int32_t * __restrict__ out_dev) {
    const int32_t       row = (int32_t) blockIdx.x;
    const int32_t       tid = (int32_t) threadIdx.x;
    const q4_p4_am_slot sl  = scratch[(size_t) row * (size_t) q4g_p4_am_nb + (size_t) tid];
    __shared__ float    sv[q4g_p4_am_nb];
    __shared__ int32_t  si[q4g_p4_am_nb];
    __shared__ uint32_t sb[q4g_p4_am_nb];
    sv[tid] = sl.v;
    si[tid] = sl.i;
    sb[tid] = sl.bad;
    __syncthreads();
    for (int off = q4g_p4_am_nb >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const float    ov = sv[tid + off];
            const int32_t  oi = si[tid + off];
            const uint32_t ob = sb[tid + off];
            sb[tid] |= ob;
            if (oi >= 0 && (si[tid] < 0 || ov > sv[tid] || (ov == sv[tid] && oi < si[tid]))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_dev[row] = (sb[0] != 0u) ? -1 : si[0];
    }
}

// Compute exact byte span of a FITQ expert slice from its metadata (streams/u8 + s_row + optional out_signs).
uint64_t fitq_p4_exact_span(const q4_fitq_slice_desc & d, int32_t K) {
    const uint64_t r_out     = (uint64_t) d.raw_n_out;
    uint64_t       str_bytes = 0u;
    if (d.code < 0) {
        str_bytes = r_out * (uint64_t) K;
    } else {
        static constexpr uint64_t k_nw[7] = {16u, 20u, 24u, 28u, 32u, 40u, 48u};
        const uint64_t            nw      = (d.code >= 0 && d.code < 7) ? k_nw[d.code] : 48u;
        str_bytes                         = (r_out / 16u) * ((uint64_t) K / 16u) * nw * 4u;
    }
    uint64_t       end    = d.off_streams + str_bytes;
    const uint64_t sr_end = d.off_s_row + r_out * 2u;
    if (sr_end > end) {
        end = sr_end;
    }
    if (d.off_out_signs != UINT64_MAX) {
        const uint64_t os_end = d.off_out_signs + ((r_out + 31u) / 32u) * 4u;
        if (os_end > end) {
            end = os_end;
        }
    }
    return end;
}

// Per-device reusable ping-pong DMA staging state for Pascal RAM-held MoE experts during prefill.
struct p4_dma_state {
    bool             ready          = false;
    cudaStream_t     copy_stream    = nullptr;
    cudaEvent_t      start_ev       = nullptr;
    cudaEvent_t      vram_map_ev    = nullptr;
    cudaEvent_t      dma_done[2]    = {nullptr, nullptr};
    cudaEvent_t      comp_done[2]   = {nullptr, nullptr};
    int32_t *        h_tiles        = nullptr;
    size_t           cap_tiles      = 0;
    const uint8_t ** h_exp          = nullptr;
    q4_fitq_slice_desc * h_desc     = nullptr;
    size_t           cap_exp        = 0;
    const uint8_t ** h_stage_ptrs[2] = {nullptr, nullptr};
    const uint8_t ** d_stage_ptrs[2] = {nullptr, nullptr};
    size_t           cap_ptrs       = 0;
    int32_t *        h_tile_map[3]  = {nullptr, nullptr, nullptr};
    int32_t *        d_tile_map[3]  = {nullptr, nullptr, nullptr};
    size_t           cap_map        = 0;
    uint8_t *        own_stage      = nullptr;
    size_t           own_stage_bytes = 0;

    bool init(int dev) {
        if (ready) {
            return true;
        }
        (void) dev;
        if (cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&start_ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&vram_map_ev, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&dma_done[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&dma_done[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&comp_done[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&comp_done[1], cudaEventDisableTiming) != cudaSuccess) {
            return false;
        }
        ready = true;
        return true;
    }

    bool ensure_tiles(size_t n) {
        if (n <= cap_tiles) {
            return true;
        }
        const size_t want = std::max<size_t>(n, 1024u);
        if (h_tiles != nullptr) {
            cudaFreeHost(h_tiles);
            h_tiles = nullptr;
        }
        if (cudaHostAlloc(&h_tiles, want * 3u * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            cap_tiles = 0;
            return false;
        }
        cap_tiles = want;
        return true;
    }

    bool ensure_exp(size_t n) {
        if (n <= cap_exp) {
            return true;
        }
        const size_t want = std::max<size_t>(n, 256u);
        if (h_exp != nullptr) {
            cudaFreeHost(h_exp);
            h_exp = nullptr;
        }
        if (h_desc != nullptr) {
            cudaFreeHost(h_desc);
            h_desc = nullptr;
        }
        if (cudaHostAlloc(&h_exp, want * sizeof(const uint8_t *), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_desc, want * sizeof(q4_fitq_slice_desc), cudaHostAllocDefault) != cudaSuccess) {
            cap_exp = 0;
            return false;
        }
        cap_exp = want;
        return true;
    }

    bool ensure_ptrs(size_t n) {
        if (n <= cap_ptrs) {
            return true;
        }
        const size_t want = std::max<size_t>(n, 256u);
        for (int k = 0; k < 2; ++k) {
            if (h_stage_ptrs[k] != nullptr) {
                cudaFreeHost(h_stage_ptrs[k]);
                h_stage_ptrs[k] = nullptr;
            }
            if (d_stage_ptrs[k] != nullptr) {
                cudaFree(d_stage_ptrs[k]);
                d_stage_ptrs[k] = nullptr;
            }
            if (cudaHostAlloc(&h_stage_ptrs[k], want * sizeof(const uint8_t *), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_stage_ptrs[k], want * sizeof(const uint8_t *)) != cudaSuccess) {
                cap_ptrs = 0;
                return false;
            }
        }
        cap_ptrs = want;
        return true;
    }

    bool ensure_map(size_t n) {
        if (n <= cap_map) {
            return true;
        }
        const size_t want = std::max<size_t>(n, 1024u);
        for (int k = 0; k < 3; ++k) {
            if (h_tile_map[k] != nullptr) {
                cudaFreeHost(h_tile_map[k]);
                h_tile_map[k] = nullptr;
            }
            if (d_tile_map[k] != nullptr) {
                cudaFree(d_tile_map[k]);
                d_tile_map[k] = nullptr;
            }
            if (cudaHostAlloc(&h_tile_map[k], want * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
                cudaMalloc(&d_tile_map[k], want * sizeof(int32_t)) != cudaSuccess) {
                cap_map = 0;
                return false;
            }
        }
        cap_map = want;
        return true;
    }
};

std::mutex   g_p4_mu;
p4_dma_state g_p4_dma[64];

bool p4_dma_enabled() {
    static const bool on = []() {
        const char * e = std::getenv("MAYA_Q4_P4_DMA_STAGE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

}  // namespace

bool q4g_p4_compiled() {
    return true;
}

bool q4g_p4_cur_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return false;
    }
    static int8_t cache[64] = {};
    if (cache[dev] != 0) {
        return cache[dev] == 2;
    }
    cudaDeviceProp p{};
    const bool     ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major == 6 && p.minor >= 1;
    cache[dev]        = ok ? 2 : 1;
    return ok;
}

bool q4g_p4_fitq_dense_mm(void * stream_vp, const q4a_fitq_p4_gemm & pa, int32_t n_slabs, int32_t n_nt) {
    const q4g_stream_t s = static_cast<q4g_stream_t>(stream_vp);
    if (!q4g_p4_cur_dev() || n_slabs <= 0 || n_nt <= 0) {
        return false;
    }
    Q4_LAUNCH(q4g_p4_fitq_gemm_entry, dim3((unsigned) n_slabs, (unsigned) n_nt, 1u),
              dim3((unsigned) q4k_fitq_p4_gemm_nt), q4k_fitq_p4_gemm_lds(), s, pa);
    Q4G_CHECK(cudaGetLastError());
    return true;
}

bool q4g_p4_fitq_grouped_mm(void * stream_vp, const q4a_mm & a, const int32_t * xq, const float * x_scale,
                            const int32_t * x_sum, int32_t t0, int32_t bt, float * stage_buf, uint64_t stage_floats) {
    const q4g_stream_t s = static_cast<q4g_stream_t>(stream_vp);
    if (!q4g_p4_cur_dev() || bt <= 0 || a.w.n_out <= 0 || a.w.n_in <= 0 || a.w.experts == nullptr ||
        a.w.fitq == nullptr || a.tiles == nullptr) {
        return false;
    }
    const int32_t n_slabs = a.w.n_out >> 7;
    const size_t  stage_bytes = (size_t) stage_floats * sizeof(float);

    // Direct zero-copy launch fallback if DMA staging is disabled or scratch room < 8 MiB (2 x 4 MiB ping-pong).
    auto launch_direct = [&]() {
        q4a_fitq_p4_gemm pa{};
        pa.mm      = a;
        pa.xq      = xq;
        pa.x_scale = x_scale;
        pa.x_sum   = x_sum;
        pa.t_off   = t0;
        pa.t_count = bt;
        pa.grouped = 1;
        Q4_LAUNCH(q4g_p4_fitq_gemm_entry, dim3((unsigned) n_slabs, (unsigned) bt, 1u),
                  dim3((unsigned) q4k_fitq_p4_gemm_nt), q4k_fitq_p4_gemm_lds(), s, pa);
        Q4G_CHECK(cudaGetLastError());
        return true;
    };

    if (!p4_dma_enabled() || stage_buf == nullptr || stage_bytes < (8ull << 20)) {
        return launch_direct();
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return launch_direct();
    }

    std::lock_guard<std::mutex> lk(g_p4_mu);
    p4_dma_state &              ds = g_p4_dma[dev];
    if (!ds.init(dev) || !ds.ensure_tiles((size_t) bt) || !ds.ensure_map((size_t) bt)) {
        return launch_direct();
    }

    // 1. Copy the bt tile descriptors (bt * 12 bytes, ~4 KiB) to pinned host memory.
    if (cudaMemcpyAsync(ds.h_tiles, a.tiles + 3 * t0, (size_t) bt * 3u * sizeof(int32_t), cudaMemcpyDeviceToHost, s) !=
            cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        return launch_direct();
    }

    int32_t max_e = -1;
    for (int32_t i = 0; i < bt; ++i) {
        const int32_t e  = ds.h_tiles[3 * i + 0];
        const int32_t nc = ds.h_tiles[3 * i + 2];
        if (e >= 0 && nc > 0 && e > max_e) {
            max_e = e;
        }
    }
    if (max_e < 0) {
        return true;  // no live tiles
    }
    const size_t n_exp = (size_t) max_e + 1u;
    if (!ds.ensure_exp(n_exp) || !ds.ensure_ptrs(n_exp)) {
        return launch_direct();
    }

    // 2. Copy active expert pointer table & slice descriptors (~18 KiB) to host.
    if (cudaMemcpyAsync(ds.h_exp, a.w.experts, n_exp * sizeof(const uint8_t *), cudaMemcpyDeviceToHost, s) !=
            cudaSuccess ||
        cudaMemcpyAsync(ds.h_desc, a.w.fitq, n_exp * sizeof(q4_fitq_slice_desc), cudaMemcpyDeviceToHost, s) !=
            cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        return launch_direct();
    }

    // 3. Classify tiles into VRAM-resident vs RAM-held (grouped by expert so each RAM expert transfers ONCE!).
    std::vector<int32_t>              vram_tiles;
    std::vector<std::vector<int32_t>> ram_by_exp(n_exp);
    std::vector<const void *>         ram_host_ptr(n_exp, nullptr);
    std::vector<uint64_t>             ram_span(n_exp, 0u);
    std::vector<int8_t>               exp_kind(n_exp, 0);  // 0=unknown, 1=vram, 2=ram
    bool                              any_ram = false;

    vram_tiles.reserve((size_t) bt);
    for (int32_t lti = 0; lti < bt; ++lti) {
        const int32_t e  = ds.h_tiles[3 * lti + 0];
        const int32_t nc = ds.h_tiles[3 * lti + 2];
        if (e < 0 || nc <= 0 || ds.h_exp[e] == nullptr) {
            continue;
        }
        if (exp_kind[(size_t) e] == 0) {
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, ds.h_exp[e]) == cudaSuccess && attr.type == cudaMemoryTypeHost &&
                attr.hostPointer != nullptr) {
                exp_kind[(size_t) e]     = 2;
                ram_host_ptr[(size_t) e] = attr.hostPointer;
                ram_span[(size_t) e]     = fitq_p4_exact_span(ds.h_desc[e], a.w.n_in);
                any_ram                  = true;
            } else {
                exp_kind[(size_t) e] = 1;
            }
        }
        if (exp_kind[(size_t) e] == 2) {
            ram_by_exp[(size_t) e].push_back(lti);
        } else {
            vram_tiles.push_back(lti);
        }
    }

    if (!any_ram) {
        return launch_direct();
    }

    // 4. Launch all VRAM-resident tiles immediately on stream s (overlaps with first DMA batch!).
    const size_t slot_bytes = (std::min<size_t>(stage_bytes / 2u, 32ull << 20)) & ~255ull;
    uint8_t *    slot_ptr[2] = {reinterpret_cast<uint8_t *>(stage_buf),
                                reinterpret_cast<uint8_t *>(stage_buf) + slot_bytes};

    // Pack RAM experts into ping-pong batches that fit in slot_bytes (aligned to 256 B).
    struct batch_t {
        std::vector<int32_t> exps;
        std::vector<size_t>  offs;
        std::vector<int32_t> tiles;
    };
    std::vector<batch_t> batches;
    {
        batch_t cur;
        size_t  used = 0;
        for (size_t e = 0; e < n_exp; ++e) {
            if (ram_by_exp[e].empty()) {
                continue;
            }
            const uint64_t sb = ram_span[e];
            const size_t   al = (size_t) ((sb + 255u) & ~255ull);
            if (al > slot_bytes) {
                // Single expert exceeds slot_bytes: fallback to direct launch for safety
                return launch_direct();
            }
            if (used + al > slot_bytes && !cur.exps.empty()) {
                batches.push_back(std::move(cur));
                cur  = batch_t{};
                used = 0;
            }
            cur.exps.push_back((int32_t) e);
            cur.offs.push_back(used);
            for (int32_t lti : ram_by_exp[e]) {
                cur.tiles.push_back(lti);
            }
            used += al;
        }
        if (!cur.exps.empty()) {
            batches.push_back(std::move(cur));
        }
    }

    // Record start_ev on s so copy_stream starts DMA only after prior uses of stage_buf on s complete.
    Q4G_CHECK(cudaEventRecord(ds.start_ev, s));
    Q4G_CHECK(cudaStreamWaitEvent(ds.copy_stream, ds.start_ev, 0));

    if (!vram_tiles.empty()) {
        std::memcpy(ds.h_tile_map[2], vram_tiles.data(), vram_tiles.size() * sizeof(int32_t));
        Q4G_CHECK(cudaMemcpyAsync(ds.d_tile_map[2], ds.h_tile_map[2], vram_tiles.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, s));
        Q4G_CHECK(cudaEventRecord(ds.vram_map_ev, s));
        q4a_fitq_p4_gemm pa{};
        pa.mm       = a;
        pa.xq       = xq;
        pa.x_scale  = x_scale;
        pa.x_sum    = x_sum;
        pa.t_off    = t0;
        pa.t_count  = (int32_t) vram_tiles.size();
        pa.grouped  = 1;
        pa.tile_map = ds.d_tile_map[2];
        Q4_LAUNCH(q4g_p4_fitq_gemm_entry, dim3((unsigned) n_slabs, (unsigned) vram_tiles.size(), 1u),
                  dim3((unsigned) q4k_fitq_p4_gemm_nt), q4k_fitq_p4_gemm_lds(), s, pa);
        Q4G_CHECK(cudaGetLastError());
    }

    // 5. Ping-pong DMA on copy_stream overlapped with VRAM compute on stream s!
    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const int       sl = (int) (bi & 1u);
        const batch_t & b  = batches[bi];
        if (bi >= 2u) {
            // Ensure host staging arrays for slot `sl` are free and GPU finished reading slot_ptr[sl].
            Q4G_CHECK(cudaEventSynchronize(ds.dma_done[sl]));
            Q4G_CHECK(cudaStreamWaitEvent(ds.copy_stream, ds.comp_done[sl], 0));
        }
        std::memset(ds.h_stage_ptrs[sl], 0, n_exp * sizeof(const uint8_t *));
        for (size_t k = 0; k < b.exps.size(); ++k) {
            const int32_t e  = b.exps[k];
            uint8_t *     dp = slot_ptr[sl] + b.offs[k];
            ds.h_stage_ptrs[sl][e] = dp;
            Q4G_CHECK(cudaMemcpyAsync(dp, ram_host_ptr[(size_t) e], (size_t) ram_span[(size_t) e],
                                      cudaMemcpyHostToDevice, ds.copy_stream));
        }
        std::memcpy(ds.h_tile_map[sl], b.tiles.data(), b.tiles.size() * sizeof(int32_t));
        Q4G_CHECK(cudaMemcpyAsync(ds.d_stage_ptrs[sl], ds.h_stage_ptrs[sl], n_exp * sizeof(const uint8_t *),
                                  cudaMemcpyHostToDevice, ds.copy_stream));
        Q4G_CHECK(cudaMemcpyAsync(ds.d_tile_map[sl], ds.h_tile_map[sl], b.tiles.size() * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, ds.copy_stream));
        Q4G_CHECK(cudaEventRecord(ds.dma_done[sl], ds.copy_stream));

        Q4G_CHECK(cudaStreamWaitEvent(s, ds.dma_done[sl], 0));
        q4a_fitq_p4_gemm pa{};
        pa.mm           = a;
        pa.mm.w.experts = ds.d_stage_ptrs[sl];
        pa.xq           = xq;
        pa.x_scale      = x_scale;
        pa.x_sum        = x_sum;
        pa.t_off        = t0;
        pa.t_count      = (int32_t) b.tiles.size();
        pa.grouped      = 1;
        pa.tile_map     = ds.d_tile_map[sl];
        Q4_LAUNCH(q4g_p4_fitq_gemm_entry, dim3((unsigned) n_slabs, (unsigned) b.tiles.size(), 1u),
                  dim3((unsigned) q4k_fitq_p4_gemm_nt), q4k_fitq_p4_gemm_lds(), s, pa);
        Q4G_CHECK(cudaGetLastError());
        Q4G_CHECK(cudaEventRecord(ds.comp_done[sl], s));
    }

    // Ensure host copies of the last two slots (and vram map) have finished before returning so no host buffer races.
    if (!vram_tiles.empty()) {
        Q4G_CHECK(cudaEventSynchronize(ds.vram_map_ev));
    }
    if (!batches.empty()) {
        Q4G_CHECK(cudaEventSynchronize(ds.dma_done[(batches.size() - 1u) & 1u]));
    }
    if (batches.size() >= 2u) {
        Q4G_CHECK(cudaEventSynchronize(ds.dma_done[(batches.size() - 2u) & 1u]));
    }
    return true;
}

bool q4g_p4_i8g128_mm(void * stream_vp, const q4a_i8g128_imma_gemm & ga) {
    const q4g_stream_t s = static_cast<q4g_stream_t>(stream_vp);
    if (!q4g_p4_cur_dev()) {
        return false;
    }
    const unsigned gx = (unsigned) ((ga.mm.w.n_out + 127) >> 7);
    const unsigned gy = (unsigned) ((ga.mm.T + 63) >> 6);
    Q4_LAUNCH(q4g_p4_i8g128_gemm_entry, dim3(gx, gy, 1u), dim3((unsigned) q4k_i8_p4_nt), q4k_i8g128_p4_gemm_lds(), s,
              ga);
    Q4G_CHECK(cudaGetLastError());
    return true;
}

bool q4g_p4_i8g128_hc_mix4(void * stream_vp, const q4a_i8g128_imma_hc_mix4 & ma) {
    const q4g_stream_t s = static_cast<q4g_stream_t>(stream_vp);
    if (!q4g_p4_cur_dev()) {
        return false;
    }
    const unsigned gx = (unsigned) ((ma.mix.n_embd + 31) >> 5);
    const unsigned gy = (unsigned) ((ma.mix.T + 63) >> 6);
    Q4_LAUNCH(q4g_p4_i8g128_hc_mix4_entry, dim3(gx, gy, 1u), dim3((unsigned) q4k_i8_p4_nt),
              q4k_i8g128_p4_hc_mix4_lds(), s, ma);
    Q4G_CHECK(cudaGetLastError());
    return true;
}

bool q4g_p4_i8g128_f32x_mm(void * stream_vp, const q4a_mm & a) {
    const q4g_stream_t s = static_cast<q4g_stream_t>(stream_vp);
    if (!q4g_p4_cur_dev() || a.w.type != q4::T_I8G128 || a.cols != nullptr || a.tiles != nullptr || a.T < 16 ||
        a.w.n_out <= 0 || a.w.n_in <= 0 || (a.w.n_in & 127) != 0) {
        return false;
    }
    const unsigned gx = (unsigned) ((a.w.n_out + 63) >> 6);
    const unsigned gy = (unsigned) ((a.T + 63) >> 6);
    Q4_LAUNCH(q4g_p4_i8g128_f32x_gemm_entry, dim3(gx, gy, 1u), dim3((unsigned) q4k_f32_p4_nt),
              q4k_i8g128_f32x_p4_lds(), s, a);
    Q4G_CHECK(cudaGetLastError());
    return true;
}

bool q4g_p4_attn_pf(void * stream_vp, const q4a_attn & a) {
    const q4g_stream_t s = static_cast<q4g_stream_t>(stream_vp);
    if (!q4g_p4_cur_dev()) {
        return false;
    }
    const unsigned n_qblk = (unsigned) ((a.seq.T_cap + q4k_attn_p4_bq - 1) / q4k_attn_p4_bq);
    Q4_LAUNCH(q4g_p4_attn_pf_entry, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) q4k_attn_p4_nt),
              q4k_attn_p4_lds(), s, a);
    Q4G_CHECK(cudaGetLastError());
    return true;
}

bool q4g_p4_qsa_score(void * stream_vp, const q4a_qsa_sel & a, unsigned gx, unsigned gy) {
    const q4g_stream_t s = static_cast<q4g_stream_t>(stream_vp);
    if (!q4g_p4_cur_dev()) {
        return false;
    }
    Q4_LAUNCH(q4g_p4_qsa_score_entry, dim3(gx, gy, 1u), dim3((unsigned) q4k_qsa_p4_nt), q4k_qsa_p4_lds(), s, a);
    Q4G_CHECK(cudaGetLastError());
    return true;
}

bool q4g_p4_argmax_rows(void * stream_vp, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                        int32_t * out_dev) {
    const q4g_stream_t s = static_cast<q4g_stream_t>(stream_vp);
    if (!q4g_p4_cur_dev() || n_rows <= 0 || n_vocab <= 0 || logits == nullptr || scratch == nullptr ||
        out_dev == nullptr) {
        return false;
    }
    auto * sc = static_cast<q4_p4_am_slot *>(scratch);
    Q4_LAUNCH(q4g_p4_argmax_p1, dim3((unsigned) q4g_p4_am_nb, (unsigned) n_rows, 1u), dim3((unsigned) q4g_p4_am_nt),
              0u, s, logits, n_vocab, sc);
    Q4G_CHECK(cudaGetLastError());
    Q4_LAUNCH(q4g_p4_argmax_p2, dim3((unsigned) n_rows, 1u, 1u), dim3((unsigned) q4g_p4_am_nb), 0u, s, sc, out_dev);
    Q4G_CHECK(cudaGetLastError());
    return true;
}
