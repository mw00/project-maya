# NemoChonk (Mistral 5 Nano / Flash): the architecture as Maya runs it

Specification: llama.cpp PR #35028 ("model : add Mistral NemoChonk Nano and Flash support", ngxson), head
`14e7c7ad`, MIT - `src/models/nemochonk.cpp`, the shared graph changes it makes (`build_relu_clamp`, the router bias
space, `build_attn`'s mask), `src/models/delta-net-base.cpp` and ggml's CPU ops (`gated_delta_net`,
`lightning_indexer`, `ssm_conv`, `top_k`). Used as the specification, not as code.

GGUF architecture `nemochonk`. Figures below are the Nano 95B-A7B's (from its GGUF); the engine reads every one from
the file and checks the ones the PR fixes.

## 1. Geometry (Nano)

| Key | Value |
| --- | --- |
| `block_count` | 40 trunk layers (an MTP block comes in a separate draft GGUF) |
| `embedding_length` | 3072 |
| `vocab_size` | 262,144 (Tekken, `tokenizer.ggml.pre = tekken-num3`) |
| `hyper_connection.count` | 3 residual streams (the PR requires 3) |
| layer kinds | `attention.head_count_kv[i] == 0`: a recurrent layer (32); else an attention layer (8: 3, 7, 12, 17, 22, 27, 32, 36) |
| FFN kinds | `expert_feed_forward_length[i] > 0`: MoE (28 layers); else `feed_forward_length[i] > 0`: dense (0, 1, 38, 39); else none (2, 6, 11, 16, 21, 26, 31, 35) |
| `context_length` | 1,048,576 |

## 2. The residual: three streams (static hyper-connections)

The token's embedding row `e` is copied into 3 streams `S[3][n_embd]`. Every layer has fixed small weights (no
dynamic, input-dependent mixing):

- `read(w[3], norm)`: `x = RMSNorm(sum_s w[s] * S[s]) * norm` (eps `layer_norm_rms_epsilon`, 1e-5).
- `write(mix[3][3], w[3], u)`: `S'[s] = sum_t mix[s][t] * S[t] + w[s] * u` (`mix` is F16 in the file;
  ggml's `mul_mat(mix, streams)` - row `s` of the result is `sum_t mix[t + 3s] * S[t]`; the reference fixes the
  index order).

A layer:

```
cur      = read(hc_attn_read, attn_norm)
shortcut = MoE layer ? read(hc_moe_read, ffn_pre_exp_norm) : -     # read BEFORE the mixer writes
cur      = recurrent ? GDP(cur) : MQA(cur)
write(hc_attn_mix, hc_attn_write, cur)
if the layer has an FFN:
    cur = read(hc_ffn_read, ffn_norm)
    cur = MoE ? MoE(cur, shortcut) : dense(cur)
    write(hc_ffn_mix, hc_ffn_write, cur)
```

The head: `h = read(hc_head_read, output_norm)`, logits `= output @ h` (`output` is not tied to `token_embd`).

## 3. Recurrent layers: gated delta-product (GDP)

Heads `h = ssm.group_count` (24), key dim `d = ssm.state_size` (128), value dim `v = ssm.inner_size / h` (64),
Householder steps `r = 3` (fixed by the PR), conv kernel 4. Checks: `d == 128`, `dt_rank == group_count`,
`inner_size == 64 * h`, `conv_kernel == 4`.

```
qkv   = [wq x (h*d) | wk x (h*d*r) | wv x (h*v*r)]          # channels C = h*(d + r*(d + v)) = 16,896
mixed = silu(causal_conv1d(qkv, ssm_conv1d[4][C]))          # the last 3 rows of qkv per sequence are state
q  = l2norm(mixed[0 : h*d]            as [h][d])            # one query per token
k  = l2norm(mixed[h*d : h*d*(1+r)]    as [r][h][d])         # eps 1e-6; layout: step-major ([step][head][d])
vv =        mixed[h*d*(1+r) : C]      as [r][h][v]
beta = sigmoid(ssm_beta x)            as [r][h]  (ssm_beta: [n_embd, h*r]; the same step-major order)
g    = softplus(ssm_alpha x + ssm_dt.bias) * ssm_a          # [h]; clamped to [decay_min, 0] when the key is < 0
```

Each token is `r` delta steps on the per-head state `S[d][d]` (value padded with zeros from 64 to 128, the
state is square), the decay on the first step only, the query read on the last step only:

```
for step j in 0..r-1:
    S *= exp(j == 0 ? g : 0)
    delta = (v_j - S^T k_j) * beta_j          # S^T k: delta[c] = sum_i S[i][c] k_j[i]
    S += k_j delta^T
o = (S^T q) / sqrt(128)                       # the padded dim: the scale is 1/sqrt(d), d = 128
out = o[:v]  (the first 64 of each head)
```

Then `out = RMSNorm_per_head(out * silu(wg x)) * ssm_norm` (eps 1e-5, over each head's 64), `y = wo out`.

State per sequence and layer: conv `3 * 16,896` floats, delta `24 * 128 * 128` floats (1.5 MiB; 48 MiB for 32
layers).

## 4. Attention layers: MQA, no RoPE, sparse top-k (DSA)

`n_head` 16, one KV head, head dim 256 (`key_length == value_length`). No positional encoding is applied anywhere
(the GGUF carries `rope.freq_base`, the graph never reads it).

```
q = wq x as [16][256];  k = wk x [256];  v = wv x [256]       # cached: k and v rows
scores = (q k^T) / 16 + mask;  out = softmax(scores) v;  y = wo out([16*256])
```

The lightning indexer, per layer: `ik = LayerNorm(indexer.attn_k x; k_norm, k_norm.bias)` (128, eps
`layer_norm_epsilon`, 1e-6) is cached for every token. When the context holds more than `indexer.top_k` (2048)
tokens:

```
iq = indexer.attn_q_b(LayerNorm(x; q_norm, q_norm.bias)) as [4][128]
w  = indexer.proj x [4] / sqrt(128 * 4)
score[j] = sum_h relu(iq_h . ik_j) * w_h + causal mask
keys     = the top 2048 by score; attention reads only those (others -inf)
```

Up to 2048 tokens the attention is dense (no indexer query).

## 5. FFNs: ReLU^2 with a soft clamp

`act(u) = relu(16 * tanh(u / 16))^2` (`relu_clamp = 16`, fixed by the PR), for the dense FFN, the shared expert and
the routed experts. No gate matrix anywhere (`up` then `down`).

Dense: `y = ffn_down act(ffn_up x)` (12,288 wide).

MoE (512 experts, 10 used, latent 768, expert width 4096, one shared expert of width 4096):

```
logits = ffn_gate_inp shortcut                 # the router reads the pre-mixer `shortcut`, F32 weights
p      = sigmoid(logits)
sel    = top10(p + exp_probs_b)                # router_bias_space "score": the bias on p ("logit": on logits)
w      = p[sel] / sum(p[sel]) * expert_weights_scale (3.16)      # expert_weights_norm = true
lat    = ffn_latent_down shortcut              # [768]: the experts run in the latent space
r      = sum_e w_e * down_e act(up_e lat)      # up_e [768 -> 4096], down_e [4096 -> 768]
r      = RMSNorm(r) * ffn_routed_norm          # eps 1e-5, over 768
y      = shared(cur) + ffn_latent_up r         # shared: down_shexp act(up_shexp cur), cur = read(ffn)
```

Note the two inputs: the routed path (router and latent) reads `shortcut`, the stream mix before the attention or
recurrent layer; the shared expert reads `cur`, the usual post-mixer FFN read.

## 6. Sizes that matter for Maya

- Expert (Q3_K up + Q4_K down): ~2.9 MB; 14,336 experts, ~40 GB at Q3_K_M. A token reads 10 x 28 = 280 experts,
  ~0.8 GB - about two thirds of Hy4-Flash's per token.
- KV cache: 8 layers x (256 K + 256 V) + 128 indexer key a token: ~9 KiB a token at F16, ~2.1 GiB at 240K.
- Recurrent state: ~50 MiB a sequence.
- Dense weights (attention, recurrent projections, shared experts, embedding and head): ~5 GB at Q3_K_M - they fit
  in VRAM beside the hot experts.

## 7. Not in the first version

- MTP drafting (the PR loads the MTP block as a separate draft GGUF; none is published yet for Nano).
- Vision (Pixtral tower in the PR).
