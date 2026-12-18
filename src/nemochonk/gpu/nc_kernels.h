// Project Maya - nemochonk
//
// gpu/nc_kernels.h - NemoChonk's own GPU kernels (docs/nemochonk/SPEC.md): the operations maya-qwen4moe's device ops
// do not have. The matrix products are that engine's (q4_dev_ops::mm). Every launcher takes the native stream as an
// opaque pointer (q4g_ops_base::stream) and queues one kernel; all buffers are device memory, FP32.

#pragma once

#include <cstdint>
#include <string>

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
              const float * alpha_raw, const float * dt_b, const float * ssm_a, float decay_min, float * S, float * out,
              float * hist = nullptr);
// hist (or nullptr): the state's live columns after each input but the last, [t][h][d][v] (a verify window's)
void gdp_hist_restore(void * st, const float * hist, float * S, int h, int d, int v);
void conv_rebuild(void * st, const float * old, const float * x, int keep, int C, int K, float * state);
// out = [the top index (as a float), the top logit, the softmax's sum]
void top1(void * st, const float * l, int n, float * out);
// o[t][h][:] = RMSNorm(o * silu(gate)) * norm[h*v ...] per head of v values
void gate_norm(void * st, float * o, const float * gate, int T, int h, int v, const float * norm, float eps);

// y[t] = LayerNorm(x[t]) * w + b (n values a row)
void layer_norm(void * st, const float * x, int ldx, float * y, int T, int n, const float * w, const float * b,
                float eps);

// u = relu(c * tanh(u / c))^2 in place
void relu2(void * st, float * u, int64_t n, float c);
// y += a
void add(void * st, float * y, const float * a, int64_t n);

// attention, MQA. The cache is int8 with an FP32 scale a row (K, V and the indexer key alike). Scores: sc[t][g][j] = q[t][g] . K[j] for the keys j < n0 + t + 1 (G heads of Dm values a query
// row, G * Dm <= 4096), sc rows ldsc apart
// dpos (device, may be nullptr): the position n0 read on the device (a replayed graph); n_cap > 0: the grids sized for
// that many keys (the kernels stop at the real count)
// a prompt step's attention in one pass on the matrix units (16 heads of 256); false: not for these sizes
bool attn_flash(void * st, const float * q, int T, int H, int D, const int8_t * K, const float * ks, const int8_t * V,
                const float * vs, int n0, float scale, const uint8_t * keep, int ldk, float * out);
void attn_qk(void * st, const float * q, int T, int G, int Dm, const int8_t * K, const float * ks, int n0, float * sc,
             int ldsc, const int32_t * dpos = nullptr, int n_cap = 0);
// then, in place, softmax(sc * scale) over the causal keys kept by keep [T][ldk] (nullptr: every key)
void attn_softmax(void * st, float * sc, int T, int H, int ldsc, int n0, float scale, const uint8_t * keep, int ldk,
                  const int32_t * dpos = nullptr);
// out[t][h][:] = sum_j p[t][h][j] * V[j][:] over the causal keys (H <= 16)
// (part: room for the key splits' partial sums, part_floats floats)
void attn_pv(void * st, const float * p, int T, int H, int ldsc, int n0, const int8_t * V, const float * vs, int D,
             float * out, float * part, int64_t part_floats, const int32_t * dpos = nullptr, int n_cap = 0);
// the indexer's score: sc[t][j] = scale * sum_h relu(q[t][h] . ik[j]) * w[t][h] for j < n0 + t + 1
void idx_score(void * st, const float * q, const float * w, int T, int IH, int ID, const int8_t * ik,
               const float * iks, int n0, float scale, float * sc, int ldsc, const int32_t * dpos = nullptr,
               int n_cap = 0);
// the attention cache's rows (K, V, the indexer key): q[t][:] = round(x[t][:] / s[t]), s[t] = max |x[t]| / 127
// (q, s: the cache's row 0; the call's rows go to rows n0 .. n0 + T - 1, n0 from dpos when it is set)
void quant_rows(void * st, const float * x, int T, int n, int8_t * q, float * s, int n0 = 0,
                const int32_t * dpos = nullptr);
// the indexer's top-K keys of each input as a 0/1 mask [T][ldk] (every key when there are at most K)
void topk_mask(void * st, const float * sc, int T, int ldsc, int n0, int K, uint8_t * keep, int ldk,
               const int32_t * dpos = nullptr);

// the routed experts: g[i] = x[rows[i]] (n values a row)
void gather_rows(void * st, const float * x, const int32_t * rows, int n_rows, int n, float * g);
// y[t] = sum_k w[t*k_ + k] * o[pos[t*k_ + k]] (n values a row), in k order
void combine_rows(void * st, const float * o, const int32_t * pos, const float * w, int T, int k_, int n, float * y);

// ---- the routed experts at decode (gpu/nc_kernels.cu, device routing; no host step)

// per input t: p = sigmoid(logit), the NU best of (bias_on_logits ? logit : p) + bias (ties: the lower id), their
// weights p / max(sum p, 2^-14) (norm) times scale; sel[t][k], wts[t][k] in ascending expert order
void route_topk(void * st, const float * logits, int T, int NE, int NU, const float * bias, bool bias_on_logits,
                bool norm, float scale, int32_t * sel, float * wts);
// u[t*NU + k][r] = relu(c*tanh((W_e . x[t]) / c))^2 with W_e = the rows at tab[sel[t][k]] (row_bytes rb)
void moe_up(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
            const float * x, int ldx, const int32_t * sel, int T, int NU, float c, float * u);
// y[t][r] = sum_k wts[t][k] * (W_e . u[t*NU + k]) with W_e = the rows at tab[sel[t][k]]
void moe_down(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
              const float * u, const int32_t * sel, const float * wts, int T, int NU, float * y);
bool moe_type_ok(uint32_t type);
// the down products through maya-qwen4moe's fast MoE GEMV (int8 codes of u at precision P, 1 or 2; codes: room for
// T * NU rows of moe_codes_floats(n_in, P)), when it takes the type
bool    moe_down_fast_ok(uint32_t type, uint64_t rb);
int64_t moe_codes_floats(int n_in, int P);
void    moe_down_fast(void * st, uint32_t type, const uint8_t * const * tab, uint64_t rb, int n_in, int n_out,
                      const float * u, const int32_t * sel, const float * wts, int T, int NU, float * y, float * codes,
                      int P);
// the device's PCI bus id ("0000:03:00.0"; "-" when the runtime does not say)
std::string pci_id(int device);
// y = W x at one input for Q3_K / Q4_K rows (false: not taken - another type or an unaligned x - nothing queued)
// scratch (device, x8_scratch_bytes(); nullptr: the float path): x quantized to int8 there first, the products in
// 4-weight integer dots; x_ready: the scratch holds this x already (an earlier call's quantization of it)
constexpr int k_x8_max = 16384;
// gemvn: 2 .. 8 inputs (rows of x at ldx) in one pass over the weights; scratch x8n_scratch_bytes(). False: not
// for this type or size
bool gemvn(void * st, uint32_t type, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, int ldx,
           int T, float * y, int ldy, void * scratch);
// a decode step's missed experts (up rows in [hlo, hhi)) copied into the VRAM stage, slot j for pair j (< max_stage):
// lt is the layer's table (2 NE entries) with the copies' addresses (the expert kernels then read lt)
void stage_misses(void * st, const uint8_t * const * tab, const uint8_t ** lt, const int32_t * sel, int P, int NE,
                  const uint8_t * hlo, const uint8_t * hhi, uint8_t * stage, uint64_t sb, uint64_t up_off, uint64_t ub,
                  uint64_t db, int max_stage);
constexpr uint64_t x8n_scratch_bytes() { return 8ull * ((uint64_t) k_x8_max + 4 * (k_x8_max / 32) + 4 * (k_x8_max / 16)); }
constexpr uint64_t x8_scratch_bytes() { return (uint64_t) k_x8_max + 4 * (k_x8_max / 32) + 4 * (k_x8_max / 16); }
bool gemv1(void * st, uint32_t type, const uint8_t * w, uint64_t rb, int n_in, int n_out, const float * x, float * y,
           void * scratch = nullptr, bool x_ready = false);
// tab[idx[i]] = val[i]
void table_set(void * st, const uint8_t ** tab, const int32_t * idx, const uint8_t * const * val, int n);

// GPU timestamps for the phase profile: a pool of events, recorded on the stream, read after a wait
void *  event_new();
void *  event_new_sync();               // an event for ordering only (no timestamp)
void *  stream_new();                   // another stream (the prompt's expert copies)
void    stream_wait(void * st, void * ev);
void    stream_sync(void * st);
// out[t] = [a[t] ; b[t]] (rows of E and E floats)
void    concat_rows(void * st, const float * a, const float * b, int T, int E, float * out);
bool    event_done(void * ev);          // the event's last record has completed  // the stream waits for the event's last record
void    event_record(void * st, void * ev);
float   event_ms(void * a, void * b);  // the time between two recorded, completed events

// host memory the device may read directly (DMA): pages of the mapped model file, registered read-only. Returns
// false (and leaves nothing registered) when the runtime refuses.
bool host_register(const void * p, uint64_t n);
// the device's address of registered host memory
const uint8_t * host_device_ptr(const void * p);
void host_unregister(const void * p);
// a copy from registered host memory to the device, queued on the stream
void copy_h2d(void * st, void * dst, const void * src, uint64_t n);

}  // namespace gpu
}  // namespace nc
