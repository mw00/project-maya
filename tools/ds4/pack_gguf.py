"""tools/ds4/pack_gguf.py - the engine's pack for a DeepSeek-V4.1 GGUF (unsloth's DeepSeek-V4.1-Flash-1017 UD-Q8_K_XL
and the like: dense BF16, routed experts MXFP4, Engram tables MXFP8, Q6_K, Q5_K or IQ4_NL), beside the model's files
(no weights copied).

    python tools/ds4/pack_gguf.py --model ~/models/DeepSeek-V4.1-Flash-1017-GGUF/UD-Q8_K_XL

writes <model>/maya-ds4/ in pack.py's format, so the engine reads both:
  ds4.txt       the geometry under config.json's names (the GGUF's deepseek41.* keys translated), model_dir, format gguf
  tensors.txt   every tensor under the checkpoint's names: `file <i> <name>` lines, then
                `t <name> <dtype> <file> <offset> <bytes> <dims...>` - dims outermost first (torch order: a matrix is
                [out][in]), dtype BF16 / F32 / MXFP4 / MXFP8 (ggml's block layouts, 32 values a block); the routed
                experts as one tensor a layer and role ([n_exp][out][in])
  engram.bin    the Engram hash tables, from the GGUF's metadata (pack.py's layout; no tokenizers package needed)
  tokenizer/    the server's tokenizer from the GGUF's vocabulary and merges (pre "deepseek3"), and its chat template

A model GGUF has no DSpark drafter: drafter_pack.py makes it from DeepSeek's checkpoint into ../dspark/, or
drafter_from_gguf.py references an existing separate DSpark GGUF there without copying its weight file. The pack takes
either when it is present. Nor a vision tower: vision_pack.py makes it from DeepSeek's checkpoint into ../vision/
(--vision: another folder), and the pack takes it and its geometry (vision.<key>, image_token_id) from there when it is
present; without it the engine reads text only.

A quant that leaves the two Engram tables out (v1.1.16's Maya-S; Maya's quants hold them since) takes them from a set
of GGUF files that holds them, beside it: --engram (a .gguf or .safetensors file, or a folder holding GGUF or official
DeepSeek FP8 Engram safetensors shards), else ../Engram/ (unsloth's MXFP8 shard of them, where setups before v1.1.17
put it) when it is whole.  An explicit --engram against a quant that already holds Engram embedding tables replaces
those tables (and drops shards left empty), e.g. pairing a GGUF trunk with DeepSeek's official FP8 safetensors Engram
shards or a smaller IQ4_NL Engram GGUF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import struct
import sys

TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17),
         67: ("MXFP8", 32, 33),          # ggml type -> (name, values a block, bytes a block); 67: unsloth's fork
         43: ("MXFP8", 32, 33),          # unsloth's GGUFs from 2026-10-19 on (upstream's 43 is F8_E4M3: Gguf._type43)
         # the low-bit expert types (the Maya quants' experts; the engine's ds4_iq kernels)
         10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
         19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
         23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56)}
# the Engram table types the engine's reader takes (ds4_model.cu, ds4_packinfo.cpp): a table in another type (unsloth's
# 1214 UD-Q3_K_XL / UD-Q4_K_XL / Q8_0 tables in Q8_0, its BF16 ones) is refused here, with the way round it
ENGRAM_READS = ("Q6_K", "Q5_K", "IQ4_NL", "MXFP8")
# --sizes: the real sizes of files given as header prefixes ({file name: bytes}) - the pack planned from the first
# megabytes of each file (--dry-run), nothing else of them read
SIZES: dict = {}


def file_size(path: pathlib.Path) -> int:
    """A file's size: --sizes's for a header prefix, else the file's own."""
    return int(SIZES.get(path.name, 0)) or path.stat().st_size


# the Engram set a quant without the tables takes them from by default, beside it (or inside its folder): unsloth's
# MXFP8 shard of them, where setups before v1.1.17 put it for Maya-S (--engram: any other)
ENGRAM_SETS = ("Engram",)


class GgufHeaderCut(SystemExit):
    """A GGUF whose bytes stop before its header ends (a download still running, a cut header prefix)."""


class Gguf:
    """One GGUF shard's metadata and tensor infos (offsets absolute in the file)."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        with path.open("rb") as f:
            self.f = f
            magic = f.read(4)
            if magic != b"GGUF":
                raise SystemExit("%s: not a GGUF file" % path)
            self.version, nt, nkv = struct.unpack("<IQQ", self._take(20, "the header"))
            self.kv = {}
            for _ in range(nkv):
                k = self._str()
                self.kv[k] = self._val(struct.unpack("<I", self._take(4, "a metadata type"))[0])
            self.tensors = []
            for _ in range(nt):
                name = self._str()
                nd = struct.unpack("<I", self._take(4, "%s's dimension count" % name))[0]
                if nd > 8:
                    raise SystemExit("%s: %s claims %d dimensions - not a GGUF file" % (self.path.name, name, nd))
                dims = list(struct.unpack("<%dQ" % nd, self._take(8 * nd, "%s's shape" % name)))
                typ, off = struct.unpack("<IQ", self._take(12, "%s's tensor info" % name))
                self.tensors.append((name, typ, dims, off))
            align = int(self.kv.get("general.alignment", 32))
            pos = f.tell()
            self.data_start = (pos + align - 1) // align * align
        del self.f
        self._type43(align)

    def _type43(self, align: int):
        """ggml type 43 means two things: unsloth's MXFP8 (33 bytes a 32 values: its GGUFs' Engram tables, every
        revision so far) and, in upstream llama.cpp since, F8_E4M3 (one byte a value, no block scales).  The bytes a
        tensor spans tell them apart: up to the next tensor, or (the last one) the file's end - a file still downloading
        is never taken for the second (its span is not within an alignment of one byte a value)."""
        offs = sorted(t[3] for t in self.tensors)
        for name, typ, dims, off in self.tensors:
            if typ != 43:
                continue
            nel = 1
            for d in dims:
                nel *= d
            later = [o for o in offs if o > off]
            span = (later[0] if later else file_size(self.path) - self.data_start) - off
            if nel <= span < nel + align and span < nel // 32 * 33:
                raise SystemExit("%s: %s is in upstream llama.cpp's F8_E4M3 (ggml type 43, one byte a value without "
                                 "block scales) - the pack reads type 43 as unsloth's MXFP8 only" % (self.path.name, name))

    def _take(self, n: int, what: str) -> bytes:
        b = self.f.read(n)
        if len(b) < n:
            raise GgufHeaderCut("%s: the header ends inside %s" % (self.path.name, what))
        return b

    def _str(self):
        cnt = self.f.read(8)
        if len(cnt) < 8:
            raise GgufHeaderCut("%s: the header ends inside a length" % self.path.name)
        n = struct.unpack("<Q", cnt)[0]
        if n > (1 << 31):
            raise SystemExit("%s: a string claims %d bytes - not a GGUF file" % (self.path.name, n))
        b = self.f.read(n)
        if len(b) < n:
            raise GgufHeaderCut("%s: the header ends inside a %d-byte string" % (self.path.name, n))
        return b.decode("utf-8", "replace")

    def _val(self, t):
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fmt:
            n = struct.calcsize(fmt[t])
            return struct.unpack("<" + fmt[t], self._take(n, "a metadata value"))[0]
        if t == 8:
            return self._str()
        if t == 9:
            cnt = self.f.read(12)
            if len(cnt) < 12:
                raise GgufHeaderCut("%s: the header ends inside an array's count" % self.path.name)
            at, n = struct.unpack("<IQ", cnt)
            if n > (1 << 31):
                raise SystemExit("%s: an array claims %d elements - not a GGUF file" % (self.path.name, n))
            if at in fmt:
                n_b = struct.calcsize(fmt[at])
                raw = self.f.read(n * n_b)
                if len(raw) < n * n_b:
                    raise GgufHeaderCut("%s: the header ends inside an array of %d elements" % (self.path.name, n))
                return list(struct.unpack("<%d%s" % (n, fmt[at]), raw))
            return [self._val(at) for _ in range(n)]
        raise SystemExit("%s: metadata type %d" % (self.path, t))


def verify_existing_gguf(source: pathlib.Path, info: dict) -> None:
    """Check an existing-GGUF drafter's recorded size and header, never its weight payload."""
    if info.get("format") != "existing-gguf-byte-ranges":
        return  # drafter_pack.py's ordinary .bin format has no GGUF header.
    size, digest = info.get("source_size"), info.get("source_header_sha256")
    if type(size) is not int or size <= 0 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise SystemExit(f"{source}: missing or invalid recorded GGUF source size/header hash; regenerate the drafter manifest")
    try:
        if source.stat().st_size != size:
            raise SystemExit(f"{source}: GGUF source size changed; regenerate the drafter manifest")
        header_bytes = Gguf(source).data_start
        if header_bytes > size:
            raise SystemExit(f"{source}: GGUF header extends beyond the file")
        with source.open("rb") as handle:
            actual = hashlib.sha256(handle.read(header_bytes)).hexdigest()
    except (OSError, ValueError, struct.error) as exc:
        raise SystemExit(f"{source}: cannot verify the GGUF source header: {exc}") from exc
    if actual != digest:
        raise SystemExit(f"{source}: GGUF source header hash changed; regenerate the drafter manifest")


# GGUF name (blk.N. stripped) -> the checkpoint's name under layers.N. (pack.py / the engine)
LAYER = {
    "attn_norm.weight": "attn_norm.weight",
    "attn_sinks.weight": "attn.attn_sink",
    "attn_q_a.weight": "attn.wq_a.weight",
    "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_q_b.weight": "attn.wq_b.weight",
    "attn_kv.weight": "attn.wkv.weight",
    "attn_kv_a_norm.weight": "attn.kv_norm.weight",
    "attn_output_a.weight": "attn.wo_a.slice",        # one entry a group (the engine's slices)
    "attn_output_b.weight": "attn.wo_b.weight",
    "attn_compressor_kv.weight": "attn.compressor.wkv.weight",
    "attn_compressor_gate.weight": "attn.compressor.wgate.weight",
    "attn_compressor_norm.weight": "attn.compressor.norm.weight",
    "indexer.attn_q_b.weight": "attn.indexer.wq_b.weight",
    "indexer.attn_k.weight": "attn.indexer.wk.weight",
    "indexer.k_norm.weight": "attn.indexer.k_norm.weight",
    "indexer.proj.weight": "attn.indexer.weights_proj.weight",
    "hc_attn_fn.weight": "hc_attn_fn",
    "hc_attn_base.weight": "hc_attn_base",
    "hc_attn_scale.weight": "hc_attn_scale",
    "hc_ffn_fn.weight": "hc_ffn_fn",
    "hc_ffn_base.weight": "hc_ffn_base",
    "hc_ffn_scale.weight": "hc_ffn_scale",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn_gate_inp.weight": "ffn.gate.weight",
    "exp_probs_b.bias": "ffn.gate.bias",
    "exp_probs_b_vl.bias": "ffn.gate.bias_vl",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1.weight",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3.weight",
    "ffn_down_shexp.weight": "ffn.shared_experts.w2.weight",
    "ffn_gate_exps.weight": "ffn.experts.w1",             # [n_exp][ff][dim]: one entry an expert
    "ffn_up_exps.weight": "ffn.experts.w3",
    "ffn_down_exps.weight": "ffn.experts.w2",             # [n_exp][dim][ff]
    "engram_embd.weight": "engram.embed.weight",
    "engram_kv.weight": "engram.wkv.weight",
    "engram_gate.weight": "engram.gate.weight",          # q_weight * k_weight, folded by the converter
    "engram_wkv.weight": "engram.wkv.weight",            # (newer converters: the checkpoint's names,
    "engram_q.weight": "engram.q_weight",                #  q and k apart - the engine folds them as from the
    "engram_k.weight": "engram.k_weight",                #  checkpoint)
}
GLOBAL = {"token_embd.weight": "embed.weight", "output_norm.weight": "norm.weight", "output.weight": "head.weight"}


def geometry(kv: dict, vocab: int) -> dict:
    """config.json's text_config names (what the engine reads) from the GGUF's deepseek41.* keys."""
    a = kv["general.architecture"]
    g = lambda k, d=None: kv.get("%s.%s" % (a, k), d)  # noqa: E731
    nl = g("block_count")
    ratios = list(g("attention.compress_ratios", []))
    out = {
        "vocab_size": vocab,
        "hidden_size": g("embedding_length"),
        "num_hidden_layers": nl,
        "num_attention_heads": g("attention.head_count"),
        "head_dim": g("attention.key_length"),
        "qk_rope_head_dim": g("rope.dimension_count"),
        "q_lora_rank": g("attention.q_lora_rank"),
        "o_lora_rank": g("attention.output_lora_rank"),
        "o_groups": g("attention.output_group_count"),
        "n_routed_experts": g("expert_count"),
        "num_experts_per_tok": g("expert_used_count"),
        "moe_intermediate_size": g("expert_feed_forward_length"),
        "sliding_window": g("attention.sliding_window"),
        "hc_mult": g("hyper_connection.count"),
        "hc_sinkhorn_iters": g("hyper_connection.sinkhorn_iterations"),
        "hc_eps": g("hyper_connection.epsilon"),
        "index_n_heads": g("attention.indexer.head_count"),
        "index_head_dim": g("attention.indexer.key_length"),
        "index_topk": g("attention.indexer.top_k"),
        "candidate_source_layer_id": g("attention.indexer.candidate_source_layer"),
        "candidate_topk_blocks": g("attention.indexer.candidate_top_k_blocks"),
        "candidate_block_size": g("attention.indexer.candidate_block_size"),
        "rope_scaling.original_max_position_embeddings": g("rope.scaling.original_context_length"),
        "rope_scaling.factor": g("rope.scaling.factor"),
        "rope_scaling.beta_fast": g("rope.scaling.yarn_beta_fast"),
        "rope_scaling.beta_slow": g("rope.scaling.yarn_beta_slow"),
        "eos_token_id": kv.get("tokenizer.ggml.eos_token_id", 1),
        "rms_norm_eps": g("attention.layer_norm_rms_epsilon"),
        "routed_scaling_factor": g("expert_weights_scale"),
        "swiglu_limit": (g("swiglu_clamp_exp") or [0.0])[0],
        "rope_theta": g("rope.freq_base"),
        "compress_rope_theta": g("attention.compress_rope_freq_base"),
        "compress_ratios": ratios,
        "kv_source_layer_ids": list(g("attention.kv_source_layers", [])),
        "index_source_layer_ids": list(g("attention.indexer.source_layers", [])),
        "engram_layer_ids": list(g("engram.layers", [])),
        "max_position_embeddings": g("context_length"),
        "dspark_block_size": g("dspark.block_size", 0),
        "dspark_noise_token_id": g("dspark.noise_token_id", 0),
        "dspark_markov_rank": g("dspark.markov_rank", 0),
        "dspark_n_routed_experts": g("dspark.expert_count", 0),
        "dspark_num_experts_per_tok": g("dspark.expert_used_count", 0),
        "dspark_target_layer_ids": list(g("dspark.target_layers", [])),
    }
    clamp = g("swiglu_clamp_exp") or []
    if clamp and any(abs(c - clamp[0]) > 1e-6 for c in clamp):
        raise SystemExit("swiglu_clamp_exp differs between layers %s: the engine takes one swiglu_limit" % clamp[:8])
    return out


# DeepSeek-V4.1-Flash's own DSpark geometry (its checkpoint's config.json - the drafter drafter_pack.py builds is that
# checkpoint's), for a GGUF of it that leaves the keys out: ISTA's GSQ-RCO carries only the target layers (#500), and a
# drafter packed with block size 0 loads, VRAM and all, and never drafts.  V41_FLASH_TRUNK["n_routed_experts"] is the
# full trunk's upper bound: expert-pruned trunks carry 0 < n_routed_experts <= 384 while keeping hidden_size == 5120,
# num_hidden_layers == 40, and the same DSpark drafter.
DSPARK_KEYS = ("dspark_block_size", "dspark_noise_token_id", "dspark_markov_rank", "dspark_n_routed_experts",
               "dspark_num_experts_per_tok", "dspark_target_layer_ids")
DSPARK_V41_FLASH = {"dspark_block_size": 5, "dspark_noise_token_id": 128799, "dspark_markov_rank": 256,
                    "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3,
                    "dspark_target_layer_ids": [37, 38, 39]}
V41_FLASH_TRUNK = {"hidden_size": 5120, "num_hidden_layers": 40, "n_routed_experts": 384}


def drafter_experts(info: dict):
    """The routed experts of the drafter's first block (its .json's tensor names), or None when it names none."""
    ids = [int(m.group(1)) for m in (re.match(r"mtp\.0\.ffn\.experts\.(\d+)\.", t[0]) for t in info.get("tensors", []))
           if m]
    return max(ids) + 1 if ids else None


def dspark_fill(geo: dict, info: dict, vocab: int):
    """The DSpark keys geo (the GGUF's) lacks or has as 0, for the drafter `info` (its .json): from that .json's own
    "config" (drafter_pack.py writes the checkpoint's when its config.json is beside the shards), else
    DeepSeek-V4.1-Flash's when the trunk and the drafter are that model's.  (values, where from), or (None, the keys
    missing) when nothing gives them - the drafter would never draft."""
    missing = [k for k in DSPARK_KEYS if not geo.get(k)]
    if not missing:
        return {}, None
    own = info.get("config") or {}
    fill = {k: own[k] for k in missing if own.get(k)}
    src = "the drafter's .json" if fill else ""
    rest = [k for k in missing if k not in fill]
    n_exp = geo.get("n_routed_experts")
    # Expert-pruned V4.1-Flash trunks keep the same hidden size, layer count, and DSpark drafter.
    flash = (geo.get("hidden_size") == V41_FLASH_TRUNK["hidden_size"]
             and geo.get("num_hidden_layers") == V41_FLASH_TRUNK["num_hidden_layers"]
             and type(n_exp) is int and 0 < n_exp <= V41_FLASH_TRUNK["n_routed_experts"]
             and vocab > DSPARK_V41_FLASH["dspark_noise_token_id"])
    if rest and flash and drafter_experts(info) in (None, DSPARK_V41_FLASH["dspark_n_routed_experts"]):
        fill.update({k: DSPARK_V41_FLASH[k] for k in rest})
        src += (" and " if src else "") + "DeepSeek-V4.1-Flash's own values"
        rest = []
    if rest:
        return None, rest
    return fill, src


def ple_to_engram(kv: dict):
    """llama.cpp's own names for the Engram metadata (unsloth's GGUFs from 2026-10-19 on: ple.*, the hash heads' offsets
    counted across the layers' tables) -> the engram.* keys this pack reads (each layer's offsets from its own table)."""
    a = kv.get("general.architecture")
    g = lambda k, d=None: kv.get("%s.%s" % (a, k), d)  # noqa: E731
    if g("engram.layers") or not g("ple.layers"):
        return
    layers, ngram, heads = list(g("ple.layers")), g("ple.ngram_size"), g("ple.heads_per_ngram")
    offs, sizes = list(g("ple.head_offsets")), list(g("ple.head_vocab_sizes"))
    cols = (ngram - 1) * heads
    if len(offs) != len(layers) * cols or len(sizes) != len(offs):
        raise SystemExit("ple: %d head offsets, %d sizes for %d layers x %d columns" %
                         (len(offs), len(sizes), len(layers), cols))
    per, rows = [], []
    for i in range(len(layers)):
        o, s = offs[i * cols:(i + 1) * cols], sizes[i * cols:(i + 1) * cols]
        per += [x - o[0] for x in o]
        rows.append(o[-1] + s[-1] - o[0])
    for k, v in (("layers", layers), ("max_ngram_size", ngram), ("head_count", heads),
                 ("head_dim", g("embedding_length_per_layer_input")), ("multipliers", list(g("ple.layer_multipliers"))),
                 ("primes", sizes), ("offsets", per), ("num_embeddings", rows)):
        kv["%s.engram.%s" % (a, k)] = v


# newer converters' spellings of the metadata -> the ones this pack reads: (theirs, ours)
NEWER_KEYS = (("kv_source_layer_ids", "attention.kv_source_layers"),
              ("index_source_layer_ids", "attention.indexer.source_layers"),
              ("attention.candidate_source_layer_id", "attention.indexer.candidate_source_layer"),
              ("attention.candidate_topk_blocks", "attention.indexer.candidate_top_k_blocks"),
              ("attention.candidate_block_size", "attention.indexer.candidate_block_size"),
              ("dspark_target_layer_ids", "dspark.target_layers"),
              ("engram.layer_ids", "engram.layers"), ("engram_max_ngram_size", "engram.max_ngram_size"),
              ("engram_n_heads", "engram.head_count"), ("engram_head_dim", "engram.head_dim"),
              ("engram_pad_token_id", "engram.pad_token_id"))
# its Engram hash parameters as tensors (I64 / I32) -> the engram.* lists write_engram takes (each layer's in turn)
HASH_TENSORS = {"engram_multipliers.weight": "engram.multipliers", "engram_primes.weight": "engram.primes",
                "engram_offsets.weight": "engram.offsets", "engram_token_map.weight": "engram.token_map"}
INT_TYPES = {26: ("<i", 4), 27: ("<q", 8)}   # ggml I32 / I64


def newer_keys(gs: list, kv: dict):
    """A GGUF that spells the metadata as NEWER_KEYS's first names, with the Engram hash parameters as tensors: their
    values under the names the rest of this pack reads (an existing key wins), the tensors read and left out."""
    a = kv["general.architecture"]
    for theirs, ours in NEWER_KEYS:
        if "%s.%s" % (a, theirs) in kv:
            kv.setdefault("%s.%s" % (a, ours), kv["%s.%s" % (a, theirs)])
    for g in gs:
        keep = []
        for name, typ, dims, off in g.tensors:
            if name not in HASH_TENSORS:
                keep.append((name, typ, dims, off))
                continue
            if typ not in INT_TYPES:
                raise SystemExit("%s: %s has ggml type %d (I32 / I64 expected)" % (g.path.name, name, typ))
            fmt, size = INT_TYPES[typ]
            n = 1
            for d in dims:
                n *= d
            with g.path.open("rb") as f:
                f.seek(g.data_start + off)
                vals = list(struct.unpack(fmt[0] + "%d" % n + fmt[1], f.read(n * size)))
            kv.setdefault("%s.%s" % (a, HASH_TENSORS[name]), vals)   # (ggml ne0 innermost: each layer's row in turn)
        g.tensors = keep


def split_ple(g: Gguf, kv: dict):
    """llama.cpp's one Engram tensor (per_layer_token_embd: every layer's table, one after the other) -> each layer's
    own blk.N.engram_embd as the earlier GGUFs had it: the same bytes, read in place."""
    a = kv["general.architecture"]
    ple = [t for t in g.tensors if t[0] == "per_layer_token_embd.weight"]
    if not ple:
        return
    name, typ, dims, off = ple[0]
    layers, rows = kv.get("%s.engram.layers" % a, []), kv.get("%s.engram.num_embeddings" % a, [])
    if len(dims) != 2 or typ not in TYPES or len(rows) != len(layers) or sum(rows) != dims[1]:
        raise SystemExit("%s: %s %s does not split in the Engram layers %s of %s rows" % (g.path.name, name, dims, layers,
                                                                                         rows))
    _, per, bpb = TYPES[typ]
    row = dims[0] // per * bpb
    parts, start = [], 0
    for il, n in zip(layers, rows):
        parts.append(("blk.%d.engram_embd.weight" % il, typ, [dims[0], n], off + start * row))
        start += n
    g.tensors = [t for t in g.tensors if t[0] != name] + parts


def short(g: Gguf):
    """Why a GGUF file is shorter than its own tensor directory says (a download still running), or None."""
    need = g.data_start
    for _, typ, dims, off in g.tensors:
        if typ in TYPES:
            _, per, bpb = TYPES[typ]
            nel = 1
            for d in dims:
                nel *= d
            need = max(need, g.data_start + off + nel // per * bpb)
    have = file_size(g.path)
    return None if have >= need else "%s: %d of %d bytes" % (g.path.name, have, need)


def engram_set(model: pathlib.Path, explicit: str | None):
    """The Engram tables' GGUF set: (its file or folder, its files read), or (None, []).
    explicit (--engram): a single .gguf file or a folder, whole; else the first whole one of ENGRAM_SETS beside the
    quant or in its folder - one not whole yet (its download still running) is passed over."""
    dirs = ([pathlib.Path(explicit).expanduser().resolve()] if explicit else
            [d for n in ENGRAM_SETS for d in (model / n, model.parent / n)])
    for d in dirs:
        paths = [d] if explicit and d.is_file() else (sorted(d.glob("*.gguf")) if d.is_dir() else [])
        if not paths:
            if explicit:
                raise SystemExit("%s: no .gguf files (--engram: a .gguf file or folder of the Engram tables' GGUF set)"
                                 % d)
            continue
        try:
            egs = [Gguf(p) for p in paths]
            why = next((w for w in map(short, egs) if w), None)
        except (Exception, SystemExit) as e:   # noqa: BLE001 - a header cut short raises anything
            why = str(e) or type(e).__name__
        if why is None:
            return d, egs
        if explicit:
            raise SystemExit("%s: not whole (%s)" % (d, why))
        print("%s: not whole (%s) - not used" % (d, why))
    return None, []


def _read_st_header(path: pathlib.Path) -> tuple[int, dict]:
    """Read only a safetensors file's JSON header (no memmap, no weight bytes read)."""
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("%s: short safetensors header" % path.name)
        n = struct.unpack("<Q", raw)[0]
        if n == 0 or n > 256 * 1024 * 1024:
            raise ValueError("%s: invalid safetensors header length %d" % (path.name, n))
        body = f.read(n)
        if len(body) != n:
            raise ValueError("%s: truncated safetensors header" % path.name)
    return 8 + n, json.loads(body)


def _check_st_engram_config(d: pathlib.Path, kv: dict, arch: str) -> None:
    cfg_path = d / "config.json"
    if not cfg_path.is_file():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    g = lambda k, default=None: kv.get("%s.%s" % (arch, k), default)  # noqa: E731
    checks = (
        ("engram_layer_ids", list(g("engram.layers", []))),
        ("engram_num_embeddings", list(g("engram.num_embeddings", []))),
        ("engram_head_dim", g("engram.head_dim")),
        ("engram_max_ngram_size", g("engram.max_ngram_size")),
        ("engram_n_heads", g("engram.head_count")),
        ("engram_vocab_size", g("engram.vocab_size")),
        ("engram_compressed_vocab_size", g("engram.compressed_vocab_size")),
        ("engram_pad_token_id", g("engram.pad_token_id")),
    )
    for key, want in checks:
        if key in tc and want is not None and tc[key] != want:
            raise SystemExit(
                "%s: %s=%r does not match the GGUF's %r (refusing mismatched checkpoint Engram tables)"
                % (cfg_path, key, tc[key], want)
            )


def engram_safetensors_set(explicit: str, layers: list[int], kv: dict, arch: str, have_dims: dict):
    """Load official DeepSeek FP8 Engram embed weight+scale entries from safetensors headers in place.
    Returns (path, [(path, [(ck_name, dtype, abs_off, nbytes, shape), ...]), ...])."""
    d = pathlib.Path(explicit).expanduser().resolve()
    paths = [d] if d.is_file() else (sorted(d.glob("*.safetensors")) if d.is_dir() else [])
    if not paths:
        raise SystemExit("%s: no .gguf or .safetensors files (--engram)" % d)
    _check_st_engram_config(d.parent if d.is_file() else d, kv, arch)
    g = lambda k, default=None: kv.get("%s.%s" % (arch, k), default)  # noqa: E731
    kv_hd = g("engram.head_dim")
    kv_rows = list(g("engram.num_embeddings", []))
    if not layers:
        raise SystemExit("%s: the GGUF has no engram.layers metadata for safetensors Engram tables" % d)
    if kv_hd is None or kv_hd <= 0 or kv_hd % 32 != 0:
        raise SystemExit("%s: invalid engram.head_dim %r for FP8 Engram tables (need a multiple of 32)" % (d, kv_hd))
    want_names = {}
    for li, il in enumerate(layers):
        rows = kv_rows[li] if li < len(kv_rows) else None
        want_names["layers.%d.engram.embed.weight" % il] = (il, "F8_E4M3", kv_hd, rows)
        want_names["layers.%d.engram.embed.scale" % il] = (il, "F8_E8M0", kv_hd // 32, rows)
    found: dict[str, tuple[pathlib.Path, str, int, int, list[int]]] = {}
    for path in paths:
        try:
            data_start, header = _read_st_header(path)
        except Exception as e:
            raise SystemExit("%s: unreadable safetensors (%s)" % (path, e)) from e
        fsize = file_size(path)
        for name, spec in header.items():
            if name == "__metadata__" or name not in want_names:
                continue
            if name in found:
                raise SystemExit("%s: duplicate %s in --engram" % (path.name, name))
            il, want_dt, want_w, want_r = want_names[name]
            dt = spec.get("dtype")
            shape = list(spec.get("shape", []))
            lo, hi = spec.get("data_offsets", [0, 0])
            nb = hi - lo
            abs_off = data_start + lo
            if dt != want_dt:
                raise SystemExit("%s: %s is %s, expected %s" % (path.name, name, dt, want_dt))
            if len(shape) != 2 or shape[1] != want_w or (want_r is not None and shape[0] != want_r):
                raise SystemExit("%s: %s shape %s does not match expected [%s, %d]" % (path.name, name, shape, want_r, want_w))
            if nb != shape[0] * shape[1]:
                raise SystemExit("%s: %s byte count %d does not match shape %s" % (path.name, name, nb, shape))
            if abs_off < data_start or abs_off + nb > fsize:
                raise SystemExit("%s: not whole (%s ends at %d, file has %d bytes)" % (path.name, name, abs_off + nb, fsize))
            gg_key = "blk.%d.engram_embd.weight" % il
            if name.endswith(".weight") and gg_key in have_dims and [shape[1], shape[0]] != have_dims[gg_key]:
                raise SystemExit("%s: %s shape %s does not match the quant's %s" % (path.name, name, shape, have_dims[gg_key]))
            found[name] = (path, dt, abs_off, nb, shape)
    missing = [n for n in want_names if n not in found]
    if missing:
        raise SystemExit("%s: missing Engram safetensors tensor(s): %s" % (d, ", ".join(missing)))
    by_file: dict[pathlib.Path, list[tuple[str, str, int, int, list[int]]]] = {}
    for il in layers:
        for suffix in ("weight", "scale"):
            nm = "layers.%d.engram.embed.%s" % (il, suffix)
            fp, dt, abs_off, nb, shape = found[nm]
            by_file.setdefault(fp, []).append((nm, dt, abs_off, nb, shape))
    return d, list(by_file.items())


def write_engram(out: pathlib.Path, kv: dict, vocab: int):
    a = kv["general.architecture"]
    g = lambda k, d=None: kv.get("%s.%s" % (a, k), d)  # noqa: E731
    layers = list(g("engram.layers", []))
    if not layers:
        return 0, 0
    ngram, heads, hd = g("engram.max_ngram_size"), g("engram.head_count"), g("engram.head_dim")
    tm = list(g("engram.token_map"))
    mult, primes, offs = list(g("engram.multipliers")), list(g("engram.primes")), list(g("engram.offsets"))
    cols = (ngram - 1) * heads
    nl = len(layers)
    if len(mult) != nl * ngram or len(primes) != nl * cols or len(offs) != nl * cols:
        raise SystemExit("engram: %d multipliers, %d primes, %d offsets for %d layers x %d columns (ngram %d)" %
                         (len(mult), len(primes), len(offs), nl, cols, ngram))
    pad = int(tm[g("engram.pad_token_id")])
    full = tm + [0] * max(0, vocab - len(tm))
    with out.open("wb") as f:
        f.write(struct.pack("<4s6i", b"DSE1", vocab, nl, ngram, heads, hd, pad))
        f.write(struct.pack("<%di" % vocab, *full[:vocab]))
        f.write(struct.pack("<%dq" % len(mult), *mult))
        f.write(struct.pack("<%dq" % len(primes), *primes))
        f.write(struct.pack("<%dq" % len(offs), *offs))
    return nl, cols


def write_tokenizer(out: pathlib.Path, kv: dict, template: str | None):
    tokens = kv["tokenizer.ggml.tokens"]
    types = kv.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    merges = kv.get("tokenizer.ggml.merges") or []
    if len(set(tokens)) != len(tokens):
        raise SystemExit("the GGUF's vocabulary has duplicate token strings")
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False),
                                    encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps([int(t) for t in types]))
    special = {"bos": int(kv.get("tokenizer.ggml.bos_token_id", 0)), "eos": int(kv.get("tokenizer.ggml.eos_token_id", 1)),
               "pad": int(kv.get("tokenizer.ggml.padding_token_id", 2))}
    (out / "tokenizer.json").write_text(json.dumps({"pre": "deepseek3", "special_ids": special}, indent=1))
    if template:
        (out / "chat_template.jinja").write_text(template, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="the directory of the GGUF's shards")
    ap.add_argument("--out", help="default: <model>/maya-ds4")
    ap.add_argument("--vision", help="vision_pack.py's folder (default: <model>/../vision; taken when it is there)")
    ap.add_argument("--drafter", help="the DSpark drafter's .json (from drafter_pack.py or drafter_from_gguf.py; "
                                  "default <model>/../dspark/dspark.json)")
    ap.add_argument("--engram", help="a .gguf or .safetensors file, or a folder of Engram GGUFs or official "
                                     "DeepSeek FP8 Engram safetensors shards: fills missing Engram tables, or "
                                     "replaces existing engram_embd tables when given explicitly (default: "
                                     "<model>/../Engram, when lacking and whole)")
    ap.add_argument("--shards", nargs="+", help="the GGUF's files in --model (default: every .gguf there - one "
                                                "model's; the setup names them: a folder may hold an earlier layout)")
    ap.add_argument("--without", nargs="+", default=[],
                    help="shards of the split left out on purpose: they hold only its Engram tables, which --engram's "
                         "set gives instead (orcarouter's shard 2: the setup takes Maya's Q6_K tables for it)")
    ap.add_argument("--sizes", help="a JSON file {file name: bytes}: the GGUFs named there are header prefixes (their first "
                                    "megabytes), planned as files of those sizes - with --dry-run, a plan without the "
                                    "files")
    ap.add_argument("--dry-run", action="store_true", help="read and check everything, write nothing: what the pack "
                                                           "would hold, by type and file")
    a = ap.parse_args()
    if a.sizes:
        SIZES.update({str(k): int(v) for k, v in json.loads(pathlib.Path(a.sizes).read_text()).items()})
        if not a.dry_run:
            raise SystemExit("--sizes plans from header prefixes: with --dry-run only (a pack of them reads nothing)")
    if a.without and not a.engram:
        raise SystemExit("--without: the Engram tables then come from --engram's set - name it")
    model = pathlib.Path(a.model).expanduser().resolve()
    out = pathlib.Path(a.out).expanduser() if a.out else model / "maya-ds4"
    shards = [model / n for n in a.shards] if a.shards else sorted(model.glob("*.gguf"))
    if not shards or not all(p.is_file() for p in shards):
        raise SystemExit("%s: no .gguf files" % model if not shards else
                         "%s: not there" % next(p for p in shards if not p.is_file()))
    try:
        gs = [Gguf(p) for p in shards]
    except (struct.error, GgufHeaderCut) as e:   # (a header prefix shorter than the header itself)
        raise SystemExit("a GGUF's header ends past the bytes there (%s): a header prefix must hold the whole header"
                         % e)
    # (a folder of shards beside a separate Engram GGUF: its tables, read below, not a shard)
    side = [g for g in gs if g.kv.get("general.architecture") == "deepseek41-engram"]
    gs = [g for g in gs if g not in side]
    kv = next((g.kv for g in gs if "general.architecture" in g.kv), None)
    if kv is None or kv["general.architecture"] not in ("deepseek41",):
        raise SystemExit("%s: not a DeepSeek-V4.1 GGUF (architecture %r)" % (model, kv and kv.get("general.architecture")))
    split = int(kv.get("split.count", 1))
    if a.without and (any(n in [p.name for p in shards] for n in a.without) or
                      any(not re.search(r"-of-%05d\.gguf$" % split, n) for n in a.without)):
        raise SystemExit("--without %s: not shards of this %d-shard split left out" % (" ".join(a.without), split))
    if split != len(gs) + len(a.without):
        counts = sorted({m.group(1) for m in (re.search(r"-of-(\d{5})\.gguf$", p.name) for p in shards) if m})
        raise SystemExit("%s: %d of the %d shards are here" % (model, len(shards), split) if len(counts) < 2 else
                         "%s: the shards of more than one GGUF split (-of-%s): name the model's own with --shards" %
                         (model, ", -of-".join(counts)))
    newer_keys(gs, kv)
    ple_to_engram(kv)
    for g in gs:
        split_ple(g, kv)
    # the Engram tables may come from a shared set of GGUF files beside the quant (the same tensor names: engram_set) -
    # its engram tensors fill in the ones the quant's shards leave out, its engram metadata too.  v1.1.16's Maya-S:
    # unsloth's UD-Q8_K_XL shard that holds only the tables, as it is (00008 of 9; before 2026-10-19 shards 00008 and
    # 00009 of 10, a table each), so no shard count is checked - every Engram layer's tables must be found, below.
    # Looked for only when the quant's shards leave some out.
    have = {t[0] for g in gs for t in g.tensors}
    arch = kv["general.architecture"]
    layers = kv.get("%s.engram.layers" % arch, [])
    # (each Engram layer: its tables, its kv projection and its gate - folded, or its q and k apart)
    parts = (("engram_embd",), ("engram_kv", "engram_wkv"), ("engram_gate", "engram_q"))
    lacking = not layers or any(all("blk.%d.%s.weight" % (il, p) not in have for p in alts)
                                for il in layers for alts in parts)
    # the tables in a GGUF of their own beside the shards (the model's engram.file names it)
    own = kv.get("%s.engram.file" % arch)
    st_eg = []
    have_dims = {t[0]: t[2] for g in gs for t in g.tensors}
    if a.engram:
        ep = pathlib.Path(a.engram).expanduser().resolve()
        use_st = (ep.is_file() and ep.suffix == ".safetensors") or (
            ep.is_dir() and not list(ep.glob("*.gguf")) and bool(list(ep.glob("*.safetensors")))
        )
    else:
        use_st = False
    if use_st:
        eg_dir, egs = None, []
        st_dir, st_eg = engram_safetensors_set(a.engram, list(layers), kv, arch, have_dims)
    elif lacking and not a.engram and (side or (own and (model / own).is_file())):
        try:
            eg_dir, egs = model, side or [Gguf(model / own)]
        except (struct.error, GgufHeaderCut) as e:   # (the quant's own engram GGUF: as a shard's cut header above)
            raise SystemExit("the engram GGUF %s names (%s) ends past its bytes (%s): a header prefix "
                             "must hold the whole header" % (model, own, e))
    else:
        eg_dir, egs = engram_set(model, a.engram) if lacking or a.engram else (None, [])
    eg_from = {}
    replaced = set()
    if st_eg:
        for il in layers:
            nm = "blk.%d.engram_embd.weight" % il
            if nm in have:
                replaced.add(nm)
        if replaced:
            for g in gs:
                g.tensors = [t for t in g.tensors if t[0] not in replaced]
            gs = [g for g in gs if g.tensors]
            have -= replaced
    elif eg_dir is not None:
        eshards = [g.path for g in egs]
        eg_has_hash = any(
            any(x in k for x in (".engram.offsets", ".engram.primes", ".ple.head_offsets", ".ple.head_vocab_sizes"))
            for g in egs for k in g.kv
        )
        for g in egs:
            for k, v in g.kv.items():
                if ".engram." in k or ".ple." in k or k.endswith(".embedding_length_per_layer_input"):
                    # (the tables' own hash parameters: a quant's that differ would read other rows - the set's win,
                    #  e.g. Maya's Q6_K tables under another quant)
                    if k in kv and kv[k] != v and ".engram." in k:
                        print("Engram %s: the tables' own (%s) over the quant's" % (k.split(".engram.", 1)[1],
                                                                                str(v)[:60]))
                    kv[k] = v if ".engram." in k else kv.get(k, v)
        ple_to_engram(kv)
        for g in egs:
            split_ple(g, kv)
        have_dims = {t[0]: t[2] for g in gs for t in g.tensors}
        for p, g in zip(eshards, egs):
            # (what the quant's shards hold under another name stays the quant's: a set's folded kv / gate beside
            #  a quant's own wkv / q / k would be the same tensors twice)
            alias = {"engram_kv": "engram_wkv", "engram_gate": "engram_q"}
            picked = []
            for t in g.tensors:
                name = t[0]
                if not re.match(r"blk\.\d+\.engram_", name):
                    continue
                if name not in have:
                    if any(name.endswith(".%s.weight" % x) and name.replace(x, y) in have for x, y in alias.items()):
                        continue
                    picked.append(t)
                elif a.engram and name.endswith(".engram_embd.weight"):
                    # explicit --engram replaces the quant's own Engram embedding tables after checking shape match
                    want = have_dims[name]
                    if len(t[2]) != 2 or t[2][0] != want[0] or (not eg_has_hash and t[2] != want):
                        raise SystemExit("%s: %s shape %s does not match the quant's %s" % (p.name, name, t[2], want))
                    if name in replaced:
                        raise SystemExit("%s: duplicate %s in --engram" % (p.name, name))
                    picked.append(t)
                    replaced.add(name)
            if picked:
                g.tensors = picked
                eg_from[p] = g
        if replaced:
            for g in gs:
                g.tensors = [t for t in g.tensors if t[0] not in replaced]
            gs = [g for g in gs if g.tensors]
            have -= replaced
        if a.engram and not eg_from:
            raise SystemExit("%s: no Engram tensors used (--engram)" % eg_dir)
    for il in kv.get("%s.engram.layers" % arch, []):
        for alts in parts:
            nms = ["blk.%d.%s.weight" % (il, p) for p in alts]
            if not any(nm in have or any(t[0] == nm for g in eg_from.values() for t in g.tensors) for nm in nms) and not (
                st_eg and alts == ("engram_embd",)
            ):
                raise SystemExit("%s: missing - not in the quant's shards nor in an Engram set (--engram, or "
                                 "<model>/../Engram/: unsloth's UD-Q8_K_XL shard of the Engram tables)" % nms[0])

    def rel_path(p: pathlib.Path, what: str = "file") -> str:
        try:
            r = os.path.relpath(p, model).replace(os.sep, "/")
        except ValueError:     # (Windows: another drive)
            raise SystemExit("%s: the %s must be on the model's drive" % (p, what))
        if " " in r:
            raise SystemExit("%s: the %s's path relative to the model has a space" % (p, what))
        return r

    gs_all = gs + list(eg_from.values())
    names = ([g.path.name for g in gs] +
             [rel_path(p, "Engram file") for p in eg_from] +
             [rel_path(p, "Engram file") for p, _ in st_eg])

    tensors, unknown = [], []
    for fi, g in enumerate(gs_all):
        for name, typ, dims, off in g.tensors:
            if typ not in TYPES:
                raise SystemExit("%s: %s has ggml type %d, which the engine does not read" % (g.path.name, name, typ))
            tname, per, bpb = TYPES[typ]
            nel = 1
            for d in dims:
                nel *= d
            if dims[0] % per:
                raise SystemExit("%s: %s rows of %d are not whole %s blocks" % (g.path.name, name, dims[0], tname))
            nbytes = nel // per * bpb
            m = re.match(r"blk\.(\d+)\.(.+)$", name)
            if m and m.group(2) in LAYER:
                ck = "layers.%s.%s" % (m.group(1), LAYER[m.group(2)])
            elif name in GLOBAL:
                ck = GLOBAL[name]
            else:
                unknown.append(name)
                continue
            shape = list(reversed(dims))     # ggml ne0 innermost -> torch order, outermost first
            base = g.data_start + off
            if ck.endswith(".attn.wo_a.slice"):
                # [o_groups * o_lora][in] -> o_groups entries of [o_lora][in] (group g: rows g * o_lora ..)
                n = int(kv["%s.attention.output_group_count" % kv["general.architecture"]])
                if len(shape) == 3 and shape[0] == n:   # (newer GGUFs: [o_groups][o_lora][in], the same bytes)
                    shape = [n * shape[1], shape[2]]
                if len(shape) != 2 or shape[0] % n:
                    raise SystemExit("%s: %s %s does not split in %d groups" % (g.path.name, name, shape, n))
                part = nbytes // n
                for i in range(n):
                    tensors.append(("%s.%d.weight" % (ck, i), tname, fi, base + i * part, part,
                                    [shape[0] // n, shape[1]]))
                continue
            if ".ffn.experts." in ck:
                # [n_exp][out][in] -> an entry an expert: layers.N.ffn.experts.E.w1.weight
                n, part = shape[0], nbytes // shape[0]
                pre, role = ck.rsplit(".", 1)
                for i in range(n):
                    tensors.append(("%s.%d.%s.weight" % (pre, i, role), tname, fi, base + i * part, part, shape[1:]))
                continue
            tensors.append((ck, tname, fi, base, nbytes, shape))
    st_fi0 = len(gs_all)
    for idx, (_p, items) in enumerate(st_eg):
        for ck, dt, abs_off, nb, shape in items:
            tensors.append((ck, dt, st_fi0 + idx, abs_off, nb, shape))
    if unknown:
        raise SystemExit("tensors the pack does not map (%d): %s" % (len(unknown), ", ".join(unknown[:12])))
    st_scales = {t[0] for t in tensors if t[0].endswith(".engram.embed.scale") and t[1] == "F8_E8M0"}
    for name, tname, fi, _o, _n, _s in tensors:
        if name.endswith(".engram.embed.weight") and tname not in ENGRAM_READS and not (
            tname == "F8_E4M3" and name[:-len("weight")] + "scale" in st_scales
        ):
            src = names[fi]
            raise SystemExit("%s: the n-gram (Engram) table %s is in %s - the engine reads tables in %s.  Take them from "
                             "a set in one of those: --engram <Maya's Q6_K tables (the setup's Engram-Q6_K folder) or "
                             "a table GGUF of the same model in Q6_K, Q5_K, IQ4_NL or MXFP8>%s" %
                             (src, name, tname, ", ".join(ENGRAM_READS),
                              (" --without %s (the shard that holds only the tables)" % src)
                              if all(t[0].endswith(".engram.embed.weight") for t in tensors if t[2] == fi) else ""))
    # the DSpark drafter (drafter_pack.py's dspark.bin beside the quants' folders, from DeepSeek's checkpoint): its
    # three blocks as mtp.0-2, so the engine drafts with them
    files = names
    if st_eg:
        print("Engram tables from %s (%d safetensors shards)" % (st_dir, len(st_eg)))
    elif eg_from:
        print("Engram tables from %s (%d shards)" % (eg_dir, len(eg_from)))
    drafter = pathlib.Path(a.drafter).expanduser().resolve() if a.drafter else model.parent / "dspark" / "dspark.json"
    if a.drafter and not drafter.is_file():
        raise SystemExit("%s: no drafter there" % drafter)
    drafter_in = drafter.is_file() and drafter.with_suffix(".bin").is_file()
    vocab = next((t[5][0] for t in tensors if t[0] == "embed.weight"), None)
    if vocab is None:
        raise SystemExit("%s: no embed.weight tensor among the shards - the vocabulary is not there "
                         "(name the model's own shards with --shards)" % model)
    geo = geometry(kv, vocab)
    dinfo = json.loads(drafter.read_text()) if drafter_in else {}
    if drafter_in:   # (its geometry: the GGUF's, else filled in - a drafter without it never drafts: left out, said so)
        verify_existing_gguf(drafter.with_suffix(".bin"), dinfo)
        fill, src = dspark_fill(geo, dinfo, vocab)
        if fill is None:
            print("WARNING: the DSpark drafter %s is left out of the pack: the GGUF has no %s for it (and this is not "
                  "DeepSeek-V4.1-Flash's trunk, whose own values the pack would take) - with them 0 the engine would "
                  "load the drafter and never draft.  Drafting stays off; a GGUF with the dspark.* metadata drafts"
                  % (drafter, ", ".join(src)), file=sys.stderr)
            drafter_in = False
        elif fill:
            geo.update(fill)
            print("DSpark geometry not in the GGUF, taken from %s: %s" %
                  (src, ", ".join("%s %s" % (k, fill[k]) for k in DSPARK_KEYS if k in fill)))
    if drafter_in:
        try:
            drafter_file = os.path.relpath(drafter.with_suffix(".bin"), model).replace(os.sep, "/")
        except ValueError as exc:  # Windows: another drive
            raise SystemExit(f"{drafter}: the drafter must be on the model's drive") from exc
        if any(char.isspace() for char in drafter_file):
            raise SystemExit(f"{drafter}: the drafter path relative to the model cannot contain whitespace")
        files.append(drafter_file)
        groups = int(kv["%s.attention.output_group_count" % kv["general.architecture"]])
        for name, dt, off, nb, shape in dinfo["tensors"]:
            if name.endswith(".attn.wo_a.weight"):   # (one entry a group, as the trunk's)
                for i in range(groups):
                    tensors.append(("%s.slice.%d.weight" % (name[:-len(".weight")], i), dt, len(files) - 1,
                                    off + i * (nb // groups), nb // groups, [shape[0] // groups, shape[1]]))
                continue
            tensors.append((name, dt, len(files) - 1, off, nb, shape))
    # the vision tower (vision_pack.py's vision.bin, from DeepSeek's checkpoint): its tensors under the checkpoint's
    # names, the picture span's marker rows, and the geometry config.json gives them
    vdir = pathlib.Path(a.vision).expanduser().resolve() if a.vision else model.parent / "vision"
    vision = {}
    if (vdir / "vision.json").is_file() and (vdir / "vision.bin").is_file():
        try:
            rel = os.path.relpath(vdir / "vision.bin", model).replace(os.sep, "/")
        except ValueError:     # (Windows: another drive)
            raise SystemExit("%s: the vision folder must be on the model's drive" % vdir)
        if " " in rel:
            raise SystemExit("%s: the vision folder's path relative to the model has a space" % vdir)
        files.append(rel)
        info = json.loads((vdir / "vision.json").read_text())
        for name, dt, off, nb, shape in info["tensors"]:
            tensors.append((name, dt, len(files) - 1, off, nb, shape))
        vision = info["config"]

    by = {}
    for t in tensors:
        by[t[1]] = by.get(t[1], 0) + t[4]
    if a.dry_run:   # (everything read and checked: the plan, nothing written)
        eg = kv.get("%s.engram.layers" % arch, [])
        print("DRY RUN %s: %d tensors in %d files (%s); Engram layers %s from %s; drafter %s; vision %s; model_name %s"
              % (model.name, len(tensors), len(files), ", ".join("%s %.2f GB" % (k, v / 1e9) for k, v in sorted(by.items())),
                 list(eg), ", ".join(sorted({names[t[2]] for t in tensors if t[0].endswith(".engram.embed.weight")})),
                 drafter.name if drafter_in else "none", "yes" if vision else "none",
                 str(kv.get("general.name") or "").strip()))
        for i, name in enumerate(files):
            n = [t for t in tensors if t[2] == i]
            print("  file %d %s: %d tensors, %.2f GB (%s)" % (i, name, len(n), sum(t[4] for t in n) / 1e9,
                                                           ", ".join(sorted({t[1] for t in n}))))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    with (out / "ds4.txt").open("w") as f:
        for k, v in geo.items():
            if v is None:
                continue
            if isinstance(v, bool):
                v = int(v)
            f.write("%s %s\n" % (k, ",".join(str(x) for x in v) if isinstance(v, list) else v))
        for k, v in vision.items():
            f.write("%s %s\n" % (k, v))
        f.write("format gguf\n")
        gname = str(kv.get("general.name") or "").strip().replace("\r", " ").replace("\n", " ")
        if gname:
            f.write("model_name %s\n" % gname)
        f.write("model_dir %s\n" % model)
    with (out / "tensors.txt").open("w") as f:
        for i, name in enumerate(files):
            f.write("file %d %s\n" % (i, name))
        for name, dt, fi, off, nb, shape in tensors:
            f.write("t %s %s %d %d %d %s\n" % (name, dt, fi, off, nb, " ".join(map(str, shape))))
    nl, cols = write_engram(out / "engram.bin", kv, vocab)
    # the server's chat template (pack.py's, so both formats chat alike); the GGUF's own when it is not there
    template = pathlib.Path(__file__).resolve().parent / "chat_template.jinja"
    write_tokenizer(out / "tokenizer", kv,
                    template.read_text(encoding="utf-8") if template.exists() else kv.get("tokenizer.chat_template"))
    extras = [w for w, there in (("the DSpark drafter", drafter_in), ("the vision tower", bool(vision))) if there]
    print("%s: %d tensors in %d files (%s), Engram %d layers x %d hash columns%s -> %s" %
          (model.name, len(tensors), len(files), ", ".join("%s %.1f GB" % (k, v / 1e9) for k, v in sorted(by.items())),
           nl, cols, "".join(", " + w for w in extras), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
