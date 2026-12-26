// src/ds4/ds4_attn_split.cuh - split-KV ("flash-decoding") attention for a few queries (decode T = 1, DSpark
// verify T = 2..6, the seed plus up to 5 drafts; up to 7 queries) - an opt-in alternative to the few-queries path
// (unpack_sel_kernel into the BF16 scratch, then
// sparse_attn_kernel / mh2).  Included by ds4_kernels.cu after its helpers (bf16f, warp_sum, unpack8, finish_vec):
// the row decode is those same helpers, so a decoded row is bit-for-bit the incumbent path's.
//
// Why: the incumbent launches one block per (head, query) - 64 blocks for this model's 64 heads (a tensor-parallel
// member: 32), a fraction of an L40S's 142 SMs.  This version chunks the rows: phase 1 runs (heads / G) * nsplit_cap *
// T blocks - a block stages its chunk's rows to shared memory once (the packed E2M1 + E4M3 rows decoded there,
// shared by its G heads) and keeps a per-chunk online-softmax state {m, l, o[512]}; phase 2 (one block a (head,
// query), as before) merges the chunks with the learned sink.  The chunk count in the grid is the boot-time cap, not
// the live count: CUDA-graph replays keep the captured grid while the row counts change, so both phases read the
// live counts from AttnRows (an argument the graph journal refreshes) and the blocks past the live rows return.
//
// Numerics: the split's merge sums the chunks in a different order than the incumbent's one-pass running rescale -
// an L1-level difference in the last bits, inherent to any split reduction; the greedy output can differ where the
// logits are that close (the same class of difference as any placement change).  Not bit-exact with the incumbent
// and not claimed to be; --repeatable workloads should leave MAYA_DS4_ATTN_SPLIT off.
//
// Scope (Step 1): the gen-0 few-queries call - d 512, kKvFp4 rows, heads a multiple of G, the T queries' row counts
// within the part scratch (kAttnSplitMaxRows).  Everything else keeps the incumbent path.  Opt-in: MAYA_DS4_ATTN_SPLIT
// (default 0) - see docs/SETTINGS.md.
#pragma once

namespace attnsplit {

constexpr int kThreads = 256;          // the engine's block width (a thread owns 2 of a row's 512 values)
constexpr int kRows = kAttnSplitRows;  // rows a phase-1 block covers (ds4_kernels.cuh: the scratch sizing shares it)

// phase 1: block (head group, chunk, query).  A chunk's R rows staged to shared memory (the packed rows decoded
// there once, shared by the group's G heads), a warp a row's scores for all G heads, a warp a head's local softmax,
// the partial output (a thread 2 values of every head) into the part scratch.
template <int G, int R>
__global__ void __launch_bounds__(kThreads) attn_split_part(const float* __restrict__ q, const uint16_t* __restrict__ win,
                                                            const uint8_t* __restrict__ ckv, const int* __restrict__ sel,
                                                            int sel_stride, AttnRows ar, int heads, float scale,
                                                            float* __restrict__ part, float* __restrict__ ml, int nsplit) {
    pdl_wait();
    pdl_trigger();
    constexpr int D = 512;
    __shared__ __align__(16) uint16_t rows[R][D];
    __shared__ float sc[G][R];
    __shared__ float pp[R][G];
    __shared__ float mloc[G], lloc[G];
    const int hg = blockIdx.x, chunk = blockIdx.y, t = blockIdx.z;
    const int n_win = ar.nwin[t], n_sel = ar.nsel[t], total = n_win + n_sel;
    const int j0 = chunk * R;
    if (j0 >= total) return;   // (a chunk past the live rows - the merge reads only the live chunks)
    const int nr = min(R, total - j0);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    // this block's heads' queries: a lane's 16 values of every head, loaded before the row loads (the loads' latency
    // overlaps) - the incumbent's query cache, a head group wide
    float qv[G][16];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* qp = reinterpret_cast<const float4*>(q + ((size_t) t * heads + hg * G + g) * D + lane * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(MAYA_USE_HIP)
            const float4 v = qp[i];
#else
            const float4 v = __ldg(qp + i);
#endif
            qv[g][4 * i] = v.x;
            qv[g][4 * i + 1] = v.y;
            qv[g][4 * i + 2] = v.z;
            qv[g][4 * i + 3] = v.w;
        }
    }
    // ---- stage the chunk's rows: a warp a row (a lane 16 values), all a warp's loads issued before their decode
    const int* srow = sel + (size_t) t * sel_stride;
    uint4 staged[R / 8][2];
    uint2 codes[R / 8];
    uint32_t sby[R / 8];
    int8_t kind[R / 8];   // -1: past the chunk, 0: a window row (staged), 1: a packed row (codes + scale)
#pragma unroll
    for (int i = 0; i < R / 8; ++i) {
        const int jj = wp + 8 * i, j = j0 + jj;
        kind[i] = -1;
        if (jj < nr) {
            if (j < n_win) {
                int widx = ar.win0[t] + j;   // (j, not the chunk-local jj: the window's rows are the whole query's)
                if (ar.tree && widx >= ar.win) widx = ar.win + (int) ar.anc[t][widx - ar.win];
                kind[i] = 0;
#if defined(MAYA_USE_HIP)
                staged[i][0] = *(const uint4*) (win + (size_t) widx * D + lane * 16);
                staged[i][1] = *(const uint4*) (win + (size_t) widx * D + lane * 16 + 8);
#else
                staged[i][0] = __ldg(reinterpret_cast<const uint4*>(win + (size_t) widx * D + lane * 16));
                staged[i][1] = __ldg(reinterpret_cast<const uint4*>(win + (size_t) widx * D + lane * 16 + 8));
#endif
            } else {
                kind[i] = 1;
                const uint8_t* rr = ckv + (size_t) srow[j - n_win] * kv_row_bytes(kKvFp4, D);
                // a lane's 16 values: 8 code bytes (uint2) and their one scale byte (16 values a scale group)
#if defined(MAYA_USE_HIP)
                codes[i] = *(const uint2*) (rr + lane * 8);
#else
                codes[i] = __ldg(reinterpret_cast<const uint2*>(rr + lane * 8));
#endif
                sby[i] = rr[D / 2 + lane];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R / 8; ++i) {
        const int jj = wp + 8 * i;
        if (kind[i] < 0) break;
        uint4* dst = reinterpret_cast<uint4*>(&rows[jj][lane * 16]);
        if (kind[i] == 0) {
            dst[0] = staged[i][0];
            dst[1] = staged[i][1];
        } else {
            // unpack8: 8 values of 4 code bytes and their scale byte - the same bits as unpack_sel_kernel's rows
            dst[0] = unpack8(codes[i].x, sby[i]);
            dst[1] = unpack8(codes[i].y, sby[i]);
        }
    }
    __syncthreads();
    // ---- scores: a warp a row, all G heads (a lane's 16 of the row against its 16 cached query values a head)
    for (int jj = wp; jj < nr; jj += kThreads / 32) {
        const uint4 a = *(const uint4*) &rows[jj][lane * 16], b = *(const uint4*) &rows[jj][lane * 16 + 8];
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float kv[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[2 * i] = bf16f((uint16_t) (w[i] & 0xffffu));
            kv[2 * i + 1] = bf16f((uint16_t) (w[i] >> 16));
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) s += qv[g][i] * kv[i];
            s = warp_sum(s);
            if (lane == 0) sc[g][jj] = s * scale;
        }
    }
    __syncthreads();
    // ---- local softmax: warp g head g (a chunk's own running state - the chunks are independent)
    if (wp < G) {
        float m = -INFINITY;
        for (int j = lane; j < nr; j += 32) m = fmaxf(m, sc[wp][j]);
        m = warp_max(m);
        float l = 0.0f;
        for (int j = lane; j < nr; j += 32) {
            const float p = expf(sc[wp][j] - m);
            pp[j][wp] = p;
            l += p;
        }
        l = warp_sum(l);
        if (lane == 0) {
            mloc[wp] = m;
            lloc[wp] = l;
        }
    }
    __syncthreads();
    // ---- partial output: a thread the values 2 * tid and 2 * tid + 1 of every head of the group
    float o0[G], o1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) o0[g] = o1[g] = 0.0f;
    const int c = threadIdx.x * 2;
    for (int j = 0; j < nr; ++j) {
        const uint32_t kw = *(const uint32_t*) &rows[j][c];
        const float k0 = bf16f((uint16_t) (kw & 0xffffu)), k1 = bf16f((uint16_t) (kw >> 16));
#pragma unroll
        for (int g = 0; g < G; ++g) {
            o0[g] += pp[j][g] * k0;
            o1[g] += pp[j][g] * k1;
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t bi = ((size_t) t * heads + hg * G + g) * nsplit + chunk;
        *(float2*) (part + bi * D + c) = make_float2(o0[g], o1[g]);
        if (threadIdx.x == 0) {
            ml[bi * 2] = mloc[g];
            ml[bi * 2 + 1] = lloc[g];
        }
    }
}

// phase 2: block (head, query) - merge the live chunks' {m, l, o} with the learned sink and (kFin) the output
// vector's finish, the incumbent few-queries kernels' fused finish.
template <bool kFin>
__global__ void __launch_bounds__(kThreads) attn_split_merge(const float* __restrict__ part, const float* __restrict__ ml,
                                                             const float* __restrict__ sink, int heads, int nsplit, int rows_a_chunk,
                                                             AttnRows ar, float* __restrict__ out, Finish fin) {
    pdl_wait();
    pdl_trigger();
    constexpr int D = 512;
    const int h = blockIdx.x, t = blockIdx.y;
    const int ns = (ar.nwin[t] + ar.nsel[t] + rows_a_chunk - 1) / rows_a_chunk;   // the live chunks only
    const size_t base = ((size_t) t * heads + h) * nsplit;
    float M = sink[h];
    for (int s = 0; s < ns; ++s) M = fmaxf(M, ml[(base + s) * 2]);
    float den = expf(sink[h] - M);
    for (int s = 0; s < ns; ++s) den += ml[(base + s) * 2 + 1] * expf(ml[(base + s) * 2] - M);
    const int c = threadIdx.x * 2;
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float w = expf(ml[(base + s) * 2] - M);
        const float2 v = *(const float2*) (part + (base + s) * D + c);
        a0 += w * v.x;
        a1 += w * v.y;
    }
    float* ov = out + ((size_t) t * heads + h) * D;
    ov[c] = a0 / den;
    ov[c + 1] = a1 / den;
    if (kFin) {
        __syncthreads();
        const long long v = (long long) t * heads + h;
        finish_vec<false>(ov, D, fin, fin.rd > 0 ? fin.pos + (int) (v / fin.vpp) * fin.pos_step : 0,
                          fin.dst != nullptr ? fin.dst + v * fin.dst_stride : nullptr, v);
    }
}

// the switch, read once (MAYA_DS4_ATTN_SPLIT wins over DS4_ATTN_SPLIT; whole-number parse; default off - the
// incumbent path; ds4_attn_split_rule.hpp)
inline bool split_on() {
    static const bool on =
        attn_split_env_on(std::getenv("MAYA_DS4_ATTN_SPLIT"), std::getenv("DS4_ATTN_SPLIT"));
    return on;
}

// total_max: the largest nwin + nsel of the T queries (the caller computes it from the live AttnRows).  G: 8 (the
// decode shared by 8 heads), or 4 where the heads need it.  Returns false (nothing launched) when the shapes are out
// of scope - the caller then keeps the incumbent path.  The part scratch rides AttnScratch (its split_ fields,
// allocated at load when the switch is on: a null split_part also lands here, as the off switch).
template <int G>
inline bool attn_split_go(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                          const AttnRows& a, const float* sink, int heads, int T, float scale, float* out,
                          const AttnScratch* scr, const Finish* fin, bool* fin_done, int total_max,
                          cudaStream_t s) {
    // (fp4_rows is passed true: the kKvFp4 / d == 512 gate is the dispatch's in sparse_attn, the one production caller)
    if (scr == nullptr ||
        !attn_split_eligible(split_on(), true, a.gen, heads, G, T, scr->max_t, scr->split_part != nullptr, total_max,
                             kAttnSplitMaxRows, scr->split_nsplit, (int) kRows))
        return false;
    const bool can_fin = fin != nullptr && fin->pdst == nullptr && fin->q8 == nullptr && fin->vpp >= 1 &&
                         512 <= kFinMax * kThreads;
    // the grid's chunk dim is the cap, not the live count (a CUDA-graph replay keeps the captured grid; the blocks
    // past the live rows return, and the merge reads the live count from AttnRows - an argument the journal refreshes)
    pdl_launch(attn_split_part<G, kRows>, dim3(heads / G, scr->split_nsplit, T), kThreads, 0, s, q, win,
               (const uint8_t*) ckv, sel, sel_stride, a, heads, scale, scr->split_part, scr->split_ml, scr->split_nsplit);
    if (can_fin) {
        pdl_launch(attn_split_merge<true>, dim3(heads, T), kThreads, 0, s, scr->split_part, scr->split_ml, sink, heads,
                   scr->split_nsplit, (int) kRows, a, out, *fin);
        if (fin_done != nullptr) *fin_done = true;
    } else {
        pdl_launch(attn_split_merge<false>, dim3(heads, T), kThreads, 0, s, scr->split_part, scr->split_ml, sink, heads,
                   scr->split_nsplit, (int) kRows, a, out, Finish());
    }
    return true;
}

}  // namespace attnsplit
