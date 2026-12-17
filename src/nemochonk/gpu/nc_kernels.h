// Project Maya - nemochonk
//
// gpu/nc_kernels.h - NemoChonk's own GPU kernels (docs/nemochonk/SPEC.md): the operations maya-qwen4moe's device ops
// do not have. The matrix products are that engine's (q4_dev_ops::mm). Every launcher takes the native stream as an
// opaque pointer (q4g_ops_base::stream) and queues one kernel; all buffers are device memory, FP32.

#pragma once

#include <cstdint>

namespace nc {
namespace gpu {

// x[t] = RMSNorm(sum_s w[s] * S[t][s]) * norm, S: [T][hc][E]
void hc_read(void * st, const float * S, int T, int hc, int E, const float * w, const float * norm, float eps,
             float * x);
// S[t][i] = sum_k mix[k + hc*i] * S[t][k] + w[i] * u[t]
void hc_write(void * st, float * S, int T, int hc, int E, const float * mix, const float * w, const float * u);
// streams from embedding rows: S[t][s] = e[t]
void hc_fill(void * st, float * S, int T, int hc, int E, const float * e);

// the causal conv: out[t][c] = silu(sum_k ext[t + k][c] * w[c][k]) over the window [state rows (K - 1) | x rows];
// the state becomes the window's last K - 1 rows
void conv_silu(void * st, const float * x, int T, int C, int K, float * state, const float * w, float * out);

// the gated delta-product recurrence of one layer (SPEC.md 3), per head over T inputs: mixed [T][C] (q | k | v),
// beta_raw [T][h*r], alpha_raw [T][h]; S [h][d][d] (S[i][j]: i key, j padded value); out [T][h][v]
void gdp_scan(void * st, const float * mixed, int T, int C, int h, int d, int v, int r, const float * beta_raw,
              const float * alpha_raw, const float * dt_b, const float * ssm_a, float decay_min, float * S, float * out);
// o[t][h][:] = RMSNorm(o * silu(gate)) * norm[h*v ...] per head of v values
void gate_norm(void * st, float * o, const float * gate, int T, int h, int v, const float * norm, float eps);

// y[t] = LayerNorm(x[t]) * w + b (n values a row)
void layer_norm(void * st, const float * x, int ldx, float * y, int T, int n, const float * w, const float * b,
                float eps);

// u = relu(c * tanh(u / c))^2 in place
void relu2(void * st, float * u, int64_t n, float c);
// y += a
void add(void * st, float * y, const float * a, int64_t n);

// attention, MQA. Scores: sc[t][g][j] = q[t][g] . K[j] for the keys j < n0 + t + 1 (G heads of Dm values a query
// row, G * Dm <= 4096), sc rows ldsc apart
void attn_qk(void * st, const float * q, int T, int G, int Dm, const float * K, int n0, float * sc, int ldsc);
// then, in place, softmax(sc * scale) over the causal keys kept by keep [T][ldk] (nullptr: every key)
void attn_softmax(void * st, float * sc, int T, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk);
// out[t][h][:] = sum_j p[t][h][j] * V[j][:] over the causal keys (H <= 16)
void attn_pv(void * st, const float * p, int T, int H, int ldsc, int n0, const float * V, int D, float * out);
// the indexer's score: sc[t][j] = scale * sum_h relu(q[t][h] . ik[j]) * w[t][h] for j < n0 + t + 1
void idx_score(void * st, const float * q, const float * w, int T, int IH, int ID, const float * ik, int n0,
               float scale, float * sc, int ldsc);

// the routed experts: g[i] = x[rows[i]] (n values a row)
void gather_rows(void * st, const float * x, const int32_t * rows, int n_rows, int n, float * g);
// y[t] = sum_k w[t*k_ + k] * o[pos[t*k_ + k]] (n values a row), in k order
void combine_rows(void * st, const float * o, const int32_t * pos, const float * w, int T, int k_, int n, float * y);

}  // namespace gpu
}  // namespace nc
