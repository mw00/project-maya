/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_Q4X_DFLASH_LLAMA_H
#define GLIMMER_Q4X_DFLASH_LLAMA_H

#include "err.h"
#include <stdbool.h>

#include "gl_gguf.h"
#include "dflash_types.h"

/* a DFlash2 drafter as llama.cpp's converter writes it (architecture dflash, its candidate selector
   selector_hidden / selector_predecessor / selector_successor: unsloth's and gufo-org's Qwen4-35B-A3B files) read into
   the house's Q4xDflash - the same drafter tools/convert/dflash2_gguf.py's GGUF (architecture dflash2) holds, under
   llama.cpp's names and keys */
#define Q4X_DF_FEATURE_FILE (-1) /* feature: the file's own target_feature, absent the streams' mean */

bool q4x_dflash_llama_is(const Gguf *g);
Q4xDflash *q4x_dflash_llama_create_for(const Gguf *g, const Q4xDflashTarget *target, int feature,
                                       char err[GL_ERR_CAP]);

#endif

/*
q4x_dflash_llama_is
  whether g is llama.cpp's DFlash2: architecture dflash with a tensor selector_hidden.weight (DSpark's file, MiniCPM5's,
  is architecture dflash too: its markov head markov_w1 / markov_w2, no selector_hidden - q4x_dflash_create_for's).

q4x_dflash_llama_create
  the drafter in g for the target w (its width, vocabulary and layer count; not a final-norm tap: q4x's), its taps'
  feature: Q4X_DF_FEATURE_FILE the file's, or a Q4X_DF_FEATURE_* a pack states for a file that records none (the
  published Qwen4 Q8_0 has no target_feature; its checkpoint was trained on hc_mixed) - applied only where the file
  has no target_feature key, one that states another refused by name. NULL with why, the key or the tensor named.

q4x_dflash_llama_create_for
  the same against a target's shape. its keys (dflash.*, llama.cpp's DFlashModel's): block_count, embedding_length (the
  target's), feed_forward_length, attention.head_count / head_count_kv (the heads a multiple of the KV heads),
  attention.key_length and value_length (the kernel's 128), rope.dimension_count if present (the head dim: no partial
  rotary), block_size, conv_kernel_size (the kernel's 2), conv_group_size (dividing the width), selector_rank (a
  multiple of 32), selector_top_k, attention.sliding_window (at least the block, Q4X_DFLASH_WINDOW_MAX at most) and its
  pattern if present (every layer sliding), attention.layer_norm_rms_epsilon, rope.freq_base, mask token
  tokenizer.ggml.mask_token_id; the vocabulary the target's (no key: the selector's codebooks' rows checked against
  it); target_layers each a layer's input (llama.cpp's +1 on the checkpoint's ids: taps[i] one less, the checkpoint's
  own, as DSpark's and dflash.h's convention); attention.causal a bool, absent false; target_feature (gufo-org's key)
  stream_mean or hc_mixed, absent stream_mean (llama.cpp's Qwen4 target feeds the streams' mean, gufo's reads an
  absent key so) or the feature given (not Q4X_DF_FEATURE_FILE), a key that states another than the one given refused
  - hc_mixed with a tap at the target's last layer refused (no layer after it to mix);
  final_logit_softcapping and selector_softcap_after_correction as DFlash2's softcap and softcap_after; logit_scale 1
  if present, attn_value_scale and input_embedding_scale absent (the kernels scale neither). then its tensors, each a
  role of Q4xDflash (dflash2_gguf.py's name in brackets): fc.weight, enc.output_norm.weight (hidden_norm),
  output_norm.weight, selector_hidden.weight (sel_proj), selector_predecessor.weight (sel_pred),
  selector_successor.weight (sel_succ), blk.N.attn_conv_base and ffn_conv_base (attn_conv.weight, ffn_conv.weight: the
  same [side][tap][hidden] base kernel), blk.N.attn_conv_proj.weight and ffn_conv_proj.weight, and the layers' attention
  and FFN under the house's names; the matrices a type the matvec and the matmul read, the norms and the conv bases F32,
  the codebooks Q8_0 (q4x_df_select's rows: the selector reads no other - unsloth's Q4_K_M has them Q4_K, refused by
  name; its Q8_0 file runs); a tensor no role takes refused.
*/
