"""tools/ds4/pack.py - the engine's pack for a DeepSeek-V4.1 EXL3 model, beside the model's files (no weights copied).

    python tools/ds4/pack.py --model ~/models/DSV4

writes <model>/maya-ds4/:
  ds4.txt       the geometry, `key value` lines (lists comma-separated), from config.json's text_config (and its
                vision_config as vision.<key>, image_token_id)
  tensors.txt   every tensor of the directory's safetensors (the index's 43 shards and the base repo's Engram shards
                47 / 48 beside them): `file <i> <name>` lines, then `t <name> <dtype> <file> <offset> <bytes> <dims...>`
  engram.bin    the Engram hash tables (tools/ds4/engram_hash.py): int32 magic 'DSE1', vocab, layers, max_ngram,
                heads, head_dim, pad (compressed); int32 token_map[vocab]; int64 mult[layers][max_ngram];
                int64 primes[layers][cols]; int64 offsets[layers][cols]   (cols = (max_ngram - 1) * heads)
  tokenizer/    the server's tokenizer (tools/strata_tokenizer.py's layout, pre "deepseek3") and the model repo's own
                chat_template.jinja (a port of DeepSeek's encoding/encoding.py, byte for byte its prompts) - this
                directory's chat_template.jinja only for a repo without one

A repo's exl3_k_map.json (each tensor group's EXL3 bits and the codebook) is checked against the tensors: the engine
reads every matrix's K from its trellis shape, so the map is a cross-check, not an input.

The compressed token map needs the `tokenizers` package (it normalizes every token as DeepSeek's training did).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import struct
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engram_hash as EH  # noqa: E402
from st import DTYPE_BYTES, SafeTensors  # noqa: E402

TEMPLATE = HERE / "chat_template.jinja"   # (a model repo without its own chat_template.jinja)
MUL1 = 0x83DCD12D                          # the engine's mul1 codebook multiplier
TOWER = ("vision.", "aligner.")            # the vision tower's and its aligner's tensors
MARKS = ("image_start", "image_newline", "image_end")   # the picture span's marker rows (BF16 too)
SHARD1 = "model-00001-of-00048.safetensors"   # DeepSeek's checkpoint: shard 1 holds only the tower, in BF16


def flat_patch(name: str, shape: tuple) -> tuple:
    """The patch embedding as the engine reads it, [hidden][3 * patch * patch] - a [hidden][3][p][p] copy is the same
    bytes in the same order."""
    if name == "vision.patch_embed.proj.weight" and len(shape) > 2:
        return (shape[0], int(np.prod(shape[1:])))
    return tuple(shape)


def vision_bf16(st, model: pathlib.Path, vdir: pathlib.Path | None) -> str | None:
    """The engine reads the vision tower in BF16 only, under DeepSeek's names: a quant that ships its own copy in
    another type (turboderp's EXL3 quants: F16 - #886 - or, at 2.25 bits, EXL3 matrices under other names, its
    attention's q / k / v and the MLP's gate / up apart) had its tensors count as missing and pictures off.  The tower
    is taken from a BF16 copy instead: DeepSeek's shard 1 in the model's folder (SafeTensors keeps a name's later copies
    in .dup; the shard is the whole tower), else vision_pack.py's folder (vdir: its vision.bin / vision.json, as a GGUF
    install makes - every one of its tensors).  The quant's own tower tensors the copy does not replace are left out of
    the pack (the engine does not read them).  The line to print: what was taken from where, or why pictures stay
    off.  None: the tower is BF16 already, or there is none."""
    bad = [k for k in st.t if (k.startswith(TOWER) or k in MARKS) and st.t[k][1] != "BF16"]
    if not bad:
        return None
    kinds = ", ".join(sorted({st.t[k][1] for k in bad}))
    src = set()
    for k in bad:
        e = next((e for e in st.dup.get(k, ()) if e[1] == "BF16"), None)
        if e is not None:
            fn, dt, shape, off, nb = e
            st.t[k] = (fn, dt, flat_patch(k, shape), off, nb)
            src.add(fn)
    # (a whole BF16 tower: shard 1, else the vision folder's.  Shard 1 is the whole tower in 1017's checkpoint only:
    #  1214's keeps the aligner, the patch embedding and the norm there and one block a shard in shards 3-34, so a
    #  tower taken from its shard 1 alone would lack every block the quant's own copy has - #1729)
    whole = SHARD1 if SHARD1 in st.files and tower_blocks(bad) <= tower_blocks(
        k for k, e in st.t.items() if e[0] == SHARD1) else None
    part1 = SHARD1 in st.files and whole is None
    left = [k for k in bad if st.t[k][1] != "BF16"]
    if left and whole is None and vdir is not None and (vdir / "vision.json").is_file() and \
            (vdir / "vision.bin").is_file():
        have = {e[0]: e for e in json.loads((vdir / "vision.json").read_text())["tensors"]}
        try:
            rel = os.path.relpath(vdir / "vision.bin", model).replace(os.sep, "/")
        except ValueError:     # (Windows: another drive)
            rel = None
        if rel is not None and " " not in rel and have and all(e[1] == "BF16" for e in have.values()):
            if rel not in st.files:
                st.files.append(rel)
            for k, (_, dt, off, nb, shape) in have.items():
                if (st.t.get(k) or (None, None))[1] != "BF16":
                    st.t[k] = (rel, dt, flat_patch(k, tuple(shape)), off, nb)
            whole = rel
    if whole is None and part1:
        return "  WARNING - %s here holds only part of the vision tower (DeepSeek-V4.1-Flash-1214's: its blocks " \
               "are in shards 3-34) and the quant's own is %s, which the engine does not read: pictures stay off.  " \
               "Put the 1214 tower's vision.bin + vision.json (vision/ in " \
               "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) in %s, or name their folder with --vision, and run " \
               "this again" % (SHARD1, kinds, vdir)
    if whole is None:
        return "  WARNING - the vision tower is %s here and the engine reads it in BF16 only: pictures stay off.  " \
               "Put shard 1 of DeepSeek's checkpoint (deepseek-ai/DeepSeek-V4.1-Flash-1017, %s, 0.97 GB: the tower " \
               "in BF16) in %s and run this again - for a quant of DeepSeek-V4.1-Flash-1214 the 1214 tower's " \
               "vision.bin + vision.json instead (vision/ in peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) in %s: " \
               "1214's tower differs from 1017's" % (kinds, SHARD1, model, vdir)
    src.add(whole)
    for k in bad:                                    # (the quant's own layout of it: not the engine's)
        if st.t[k][1] != "BF16":
            del st.t[k]
    n = sum(1 for k, v in st.t.items() if (k.startswith(TOWER) or k in MARKS) and v[0] in src)
    return "  the vision tower: %d tensors in BF16 from %s (the quant's own copy is %s, which the engine does not " \
           "read)" % (n, ", ".join(sorted(src)), kinds)


def tower_blocks(names) -> set:
    """The vision tower's block numbers among these tensor names (vision.blocks.<i>.*)."""
    return {k.split(".")[2] for k in names if k.startswith("vision.blocks.")}


def need(st: SafeTensors, t: dict) -> list[str]:
    """The tensors the engine reads; a missing one stops the pack here instead of the engine's start."""
    miss = []
    for li in range(t["num_hidden_layers"]):
        L = "layers.%d." % li
        for n in ("attn.wq_a.trellis", "attn.wq_b.trellis", "attn.wkv.trellis", "attn.wo_b.trellis",
                  "attn.attn_sink", "attn.q_norm.weight", "attn.kv_norm.weight", "attn_norm.weight", "ffn_norm.weight",
                  "ffn.gate.weight", "ffn.gate.bias", "hc_attn_fn", "hc_ffn_fn", "ffn.shared_experts.w1.trellis"):
            # (a dense matrix as EXL3, or as BF16 / Q8_0 - fp8_dense.py's for a quant that kept DeepSeek's FP8)
            if not st.has(L + n) and not (n.endswith(".trellis") and st.has(L + n[:-len(".trellis")] + ".weight")):
                miss.append(L + n)
        if li in t["engram_layer_ids"] and not st.has(L + "engram.embed.weight"):
            miss.append(L + "engram.embed.weight (shards 47 / 48 of the checkpoint the quant was made from: "
                        "deepseek-ai/DeepSeek-V4.1-Flash-1017 or "
                        "deepseek-ai/DeepSeek-V4.1-Flash-1214, whose tables differ)")
        elif li in t["engram_layer_ids"] and st.t[L + "engram.embed.weight"][1] == "U8":
            # (a quant's own INT4 Engram tables, U8 + embed.scale: the tables are DeepSeek's, unchanged by the quant)
            miss.append(L + "engram.embed.weight: an INT4 (U8) layout the engine does not read - put DeepSeek's FP8 "
                        "shards 47 / 48 of the checkpoint the quant was made from "
                        "(deepseek-ai/DeepSeek-V4.1-Flash-1017 or deepseek-ai/DeepSeek-V4.1-Flash-1214, whose tables "
                        "differ) in their place")
    for n in ("embed.weight", "norm.weight", "head.trellis"):
        # (the head as EXL3, or kept as a BF16 head.weight - the engine reads either)
        if not st.has(n) and not (n == "head.trellis" and st.has("head.weight")):
            miss.append(n)
    return miss


def type_ordered(st: SafeTensors) -> str | None:
    """A layer whose experts share one layout (each part's K and pieces' bytes) is read by the engine as one region an
    expert, its trellis / suh / svh close together in one file.  Shards that write their tensors grouped by type (all
    trellis, then all suh, ...) put every expert's pieces far apart - the engine would stop at its start.
    -> the first such layer's message, None when every layer is fine."""
    layers: dict[str, list[int]] = {}
    for n in st.t:
        p, _, rest = n.partition(".ffn.experts.")
        if rest.endswith(".w1.trellis") and rest[:-len(".w1.trellis")].isdigit():
            layers.setdefault(p + ".ffn.experts.", []).append(int(rest[:-len(".w1.trellis")]))
    for P, es in layers.items():
        sigs, apart = set(), None
        for e in sorted(es):
            ts = [st.t.get("%s%d.%s.%s" % (P, e, r, q)) for r in ("w1", "w3", "w2") for q in ("trellis", "suh", "svh")]
            if any(x is None for x in ts):
                sigs = None   # (a missing piece: the engine names it)
                break
            sigs.add(tuple(x[4] for x in ts) + tuple(ts[i][2][-1] for i in (0, 3, 6)))
            nb = sum(x[4] for x in ts)
            lo, hi = min(x[3] for x in ts), max(x[3] + x[4] for x in ts)
            if apart is None and len({x[0] for x in ts}) == 1 and hi - lo > 2 * nb + (1 << 20):
                apart = e
        if sigs is not None and len(sigs) == 1 and apart is not None:
            return ("%s%d: its pieces are not together in their file (the shards' tensors ordered by type, not expert "
                    "by expert?) - rewrite those shards with each expert's tensors back to back (the same tensors, "
                    "only their order changes): python tools/ds4/reorder.py --model <model folder>" % (P, apart))
    return None


def write_engram(out: pathlib.Path, model: pathlib.Path, t: dict):
    lay = EH.Layout.from_config(t)
    tm, n = EH.compressed_token_map(model / "tokenizer.json")
    if n != t["engram_compressed_vocab_size"]:
        raise SystemExit("engram: the compressed vocab has %d ids, the config says %d" %
                         (n, t["engram_compressed_vocab_size"]))
    vocab = t["vocab_size"]
    full = np.zeros(vocab, dtype=np.int32)                      # ids past the tokenizer's (none in use) map to 0
    full[:len(tm)] = tm
    mult = EH.multipliers(lay, n)
    cols = (lay.max_ngram - 1) * lay.n_heads
    with out.open("wb") as f:
        f.write(struct.pack("<4s6i", b"DSE1", vocab, len(lay.layer_ids), lay.max_ngram, lay.n_heads, lay.head_dim,
                            int(tm[t["engram_pad_token_id"]])))
        f.write(full.astype("<i4").tobytes())
        f.write(mult.astype("<i8").tobytes())
        f.write(lay.flat_primes().astype("<i8").tobytes())
        f.write(lay.offsets().astype("<i8").tobytes())
    return len(lay.layer_ids), cols


def write_tokenizer(out: pathlib.Path, model: pathlib.Path):
    """vocab.json (id order), merges.txt, token_type.json, tokenizer.json {pre, special_ids} and the chat template."""
    tj = json.loads((model / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]
    added = {a["id"]: a for a in tj["added_tokens"]}
    n = max(max(vocab.values()), max(added)) + 1
    tokens = ["<｜unused▁%d｜>" % i for i in range(n)]       # (ids no token names: none in this vocabulary)
    types = [1] * n                                            # llama.cpp: 1 normal, 3 control, 4 user-defined
    for s, i in vocab.items():
        tokens[i] = s
    for i, a in added.items():
        tokens[i] = a["content"]
        types[i] = 3 if a["special"] else 4
    merges = tj["model"]["merges"]
    merges = [m if isinstance(m, str) else " ".join(m) for m in merges]
    out.mkdir(parents=True, exist_ok=True)
    if len(set(tokens)) != n:
        raise SystemExit("tokenizer.json: duplicate token strings")
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False),
                                    encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types))
    (out / "tokenizer.json").write_text(json.dumps({"pre": "deepseek3", "special_ids": {
        "bos": 0, "eos": 1, "pad": 2}}, indent=1))
    tpl = model / "chat_template.jinja"
    tpl = tpl if tpl.exists() else TEMPLATE
    if tpl.exists():
        (out / "chat_template.jinja").write_text(tpl.read_text(encoding="utf-8"), encoding="utf-8")
    return tpl


def check_k_map(model: pathlib.Path, st: SafeTensors) -> int | None:
    """exl3_k_map.json (if the repo has one) against every EXL3 matrix: its K (the trellis's last dim / 16) and the
    codebook; a mismatch stops the pack.  The map has no key of its own for the drafter's dense matrices (attention,
    shared expert, main_proj): LibertAIDAI's 1017 quant has them at head_bits, its 1214 quant at mtp_bits (K 4, its
    README says 6), so either passes; the engine reads K from the trellis.  -> the matrices checked, None without a
    map."""
    path = model / "exl3_k_map.json"
    if not path.exists():
        return None
    km = json.loads(path.read_text())
    if km.get("codebook", "mul1") != "mul1" or int(km.get("mul1_multiplier", MUL1)) != MUL1:
        raise SystemExit("%s: codebook %r, multiplier %r - the engine decodes mul1 (0x%X) alone" %
                         (path, km.get("codebook"), km.get("mul1_multiplier"), MUL1))

    def want(name: str):
        if name.startswith("mtp."):
            if ".ffn.experts." in name:
                return km.get("mtp_bits")
            return tuple(k for k in (km.get("head_bits"), km.get("mtp_bits")) if k is not None) or None
        if name.startswith("head."):
            return km.get("head_bits")
        parts = name.split(".")
        if parts[0] != "layers" or len(parts) < 4:
            return None
        L, rest = parts[1], ".".join(parts[2:-1])
        if rest.startswith("ffn.experts."):
            return km["routed"].get(L)
        if rest.startswith("ffn.shared_experts."):
            override = (km.get("shared_overrides") or {}).get(L)
            if isinstance(override, dict) and "note" in override:
                return None
            return override if override is not None else km["shared"].get(L)
        if rest.startswith("engram."):
            return (km.get("engram") or {}).get(L)
        if rest == "attn.indexer.wk":
            return km.get("indexer_wk_bits", km.get("attn_default"))
        if L == "0" and rest in ("attn.wq_a", "attn.wkv"):
            return km.get("head_bits", km.get("attn_default"))
        return km.get("attn_default")

    bad, n = [], 0
    for name, (_, _, shape, _, _) in st.t.items():
        if not name.endswith(".trellis"):
            continue
        w = want(name)
        if w is None:
            continue
        n += 1
        ks = [int(k) for k in (w if isinstance(w, tuple) else (w,))]
        if shape[-1] // 16 not in ks:
            bad.append("%s: K %d, the map %s" % (name, shape[-1] // 16, " or ".join(map(str, dict.fromkeys(ks)))))
    if bad:
        raise SystemExit("%s disagrees with the tensors:\n  %s" % (path, "\n  ".join(bad[:20])))
    return n


def use_drafter_experts(st: SafeTensors, model: pathlib.Path, donor: pathlib.Path, t: dict) -> int:
    """Reference one expert-major Safetensors file of 3-bit DSpark routed experts in place."""
    blocks = len(t["compress_ratios"]) - t["num_hidden_layers"]
    experts = t.get("dspark_n_routed_experts", 0)
    if not t.get("dspark_block_size") or blocks <= 0 or experts <= 0:
        raise ValueError("the base model has no DSpark routed experts")
    ref = os.path.relpath(donor, model)
    if any(c.isspace() for c in ref):
        raise ValueError("the donor's path relative to the base model must contain no whitespace")
    if ref in st.files:
        raise ValueError("put the donor outside the base model's top-level shards")

    parts = [f"{w}.{p}" for w in ("w1", "w2", "w3") for p in ("trellis", "suh", "svh", "mul1")]
    names = {f"mtp.{layer}.ffn.experts.{e}.{part}"
             for layer in range(blocks) for e in range(experts) for part in parts}
    missing = names - st.t.keys()
    if missing:
        raise ValueError(f"the base model lacks DSpark EXL3 tensor {min(missing)}")

    replacements = {}
    with donor.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        header_size, = struct.unpack("<Q", f.read(8))
        base = 8 + header_size
        if header_size > 100_000_000 or base > size:
            raise ValueError("invalid Safetensors header size")
        header = json.loads(f.read(header_size))
        header.pop("__metadata__", None)
        if missing := names - header.keys():
            raise ValueError(f"missing donor tensor {min(missing)}")
        if extra := header.keys() - names:
            raise ValueError(f"unexpected donor tensor {min(extra)}")
        for name, entry in header.items():
            _, dtype, shape, _, _ = st.t[name]
            part = name.rsplit(".", 1)[1]
            if part == "trellis":
                if len(shape) != 3 or dtype != "I16":
                    raise ValueError(f"{name}: invalid base EXL3 trellis")
                shape = shape[:-1] + (48,)  # (16 int16s per bit)
            a, b = entry["data_offsets"]
            if (entry["dtype"] != dtype or tuple(entry["shape"]) != shape or
                    type(a) is not int or type(b) is not int or
                    not 0 <= a < b <= size - base or b - a != math.prod(shape) * DTYPE_BYTES[dtype]):
                raise ValueError(f"{name}: incompatible dtype, shape or byte range")
            if part == "mul1":
                f.seek(base + a)
                if b - a != 4 or f.read(4) != struct.pack("<I", MUL1):
                    raise ValueError(f"{name}: expected the EXL3 mul1 codebook")
            replacements[name] = (ref, dtype, shape, base + a, b - a)

    ordered = sorted(replacements, key=lambda name: replacements[name][3])
    cursor = base
    for name in ordered:
        _, _, _, offset, length = replacements[name]
        if offset != cursor:
            raise ValueError(f"{name}: Safetensors data ranges have a gap or overlap")
        cursor += length
    if cursor != size:
        raise ValueError("Safetensors data ranges do not cover the donor file")
    layouts = {}
    for start in range(0, len(ordered), len(parts)):
        group = ordered[start:start + len(parts)]
        expert = group[0].rsplit(".", 2)[0]
        layer = expert.rsplit(".", 1)[0]
        layout = tuple((name[len(expert) + 1:], replacements[name][4]) for name in group)
        if (any(name.rsplit(".", 2)[0] != expert for name in group) or
                layout != layouts.setdefault(layer, layout)):
            raise ValueError(f"{expert}: repack the donor with each expert's tensors together in the same order")

    st.files.append(ref)
    st.t.update(replacements)
    return len(replacements)


# (the dtype strings the engine reads for a GGUF-style drafter's tensors: dense F32 / F16 / BF16 / Q8_0, MXFP4 and
#  the ggml low-bit types ds4_iq takes (ds4_model.cu's gg_type_of))
DRAFTER_TYPES = frozenset(("F32", "F16", "BF16", "Q8_0", "MXFP4", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
                           "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS"))


def use_drafter(st: SafeTensors, model: pathlib.Path, dj: pathlib.Path, t: dict) -> tuple[int, str, str]:
    """Reference a GGUF-style DSpark drafter (.json beside its .bin) into an EXL3 pack that has no mtp.* layers:
    every mtp.0-2 tensor in the .json is listed in tensors.txt at the .bin's path relative to the model, its offsets
    and bytes unchanged; .attn.wo_a.weight is split into the o_groups slices the engine reads.  -> (tensors added,
    the drafter's experts kind, the .bin's relative path)."""
    if any(k.startswith("mtp.") for k in st.t):
        raise ValueError("the model already has mtp.* tensors: --drafter is for a quant with none "
                         "(a quant with EXL3 mtp.* layers uses --drafter-experts)")
    if not dj.is_file():
        raise ValueError(f"no such file: {dj}")
    dbin = dj.with_suffix(".bin")
    if not dbin.is_file():
        raise ValueError(f"its .bin is missing: {dbin}")
    dinfo = json.loads(dj.read_text())
    try:
        rel = os.path.relpath(dbin, model).replace(os.sep, "/")
    except ValueError as exc:                      # (Windows: another drive)
        raise ValueError(f"must be on the model's drive: {dbin}") from exc
    if any(ch.isspace() for ch in rel):
        raise ValueError(f"the path relative to the model has whitespace: {rel}")
    size = dbin.stat().st_size
    rows = dinfo.get("tensors")
    if not isinstance(rows, list) or not rows:
        raise ValueError("the drafter's .json lists no tensors")
    og = int(t.get("o_groups", 8))
    seen: set[str] = set()
    added: dict[str, tuple] = {}
    for item in rows:
        if not isinstance(item, (list, tuple)) or len(item) != 5:
            raise ValueError(f"malformed tensor entry: {item!r}")
        name, dt, off, nb, shape = item
        if not isinstance(name, str) or not name.startswith("mtp."):
            raise ValueError(f"tensor {name!r} is not a mtp.* tensor")
        if name in seen:
            raise ValueError(f"duplicate tensor {name}")
        seen.add(name)
        if not isinstance(dt, str) or not isinstance(off, int) or not isinstance(nb, int) or \
                not isinstance(shape, (list, tuple)) or not shape or \
                not all(isinstance(x, int) and x > 0 for x in shape):
            raise ValueError(f"{name}: malformed dtype, offset, bytes or shape")
        if dt not in DRAFTER_TYPES:
            raise ValueError(f"{name}: dtype {dt!r} is not a dtype the engine reads (F32, F16, BF16, Q8_0, MXFP4 "
                             "or a ggml low-bit type: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, "
                             "IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS)")
        if off < 0 or nb <= 0 or off + nb > size:
            raise ValueError(f"{name}: bytes [{off}, {off + nb}) outside {dbin.name} ({size} bytes)")
        if name in st.t:
            raise ValueError(f"the model already has tensor {name}")
        if name.endswith(".attn.wo_a.weight") and og > 1 and len(shape) == 2 and shape[0] % og == 0 and nb % og == 0:
            for i in range(og):
                nm = "%s.slice.%d.weight" % (name[:-len(".weight")], i)
                added[nm] = (rel, dt, (shape[0] // og, shape[1]), off + i * (nb // og), nb // og)
        else:
            added[name] = (rel, dt, tuple(shape), off, nb)
    if rel not in st.files:
        st.files.append(rel)
    st.t.update(added)
    return len(added), dinfo.get("experts", ""), rel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", help="default: <model>/maya-ds4")
    ap.add_argument("--vision", help="vision_pack.py's folder, the BF16 vision tower for a quant whose own is not BF16 "
                                     "and without DeepSeek's shard 1 beside it (default: <model>/../vision)")
    ap.add_argument("--drafter-experts", type=pathlib.Path,
                    help="expert-major Safetensors file of 3-bit EXL3 DSpark routed experts (requires a separate --out)")
    ap.add_argument("--drafter", type=pathlib.Path,
                    help="a GGUF-style DSpark drafter .json beside its .bin (e.g. dspark-xs2.json) for a quant that has no "
                         "mtp.* layers: its mtp.0-2 tensors are referenced in tensors.txt (F32/BF16/Q8_0/ggml low-bit)")
    a = ap.parse_args()
    model = pathlib.Path(a.model).expanduser().resolve()
    out = pathlib.Path(a.out).expanduser() if a.out else model / "maya-ds4"
    if a.drafter and a.drafter_experts:
        ap.error("--drafter and --drafter-experts are mutually exclusive")
    if a.drafter_experts and (not a.out or out.resolve() == (model / "maya-ds4").resolve()):
        ap.error("--drafter-experts requires --out separate from <model>/maya-ds4")
    cfg = json.loads((model / "config.json").read_text())
    t = cfg["text_config"]
    q = cfg.get("quantization_config", {})
    if q.get("quant_method") != "exl3":
        raise SystemExit("%s: not an EXL3 model (quant_method %r)" % (model, q.get("quant_method")))
    st = SafeTensors(model)
    dense = model / "maya-dense-bf16.safetensors"   # (fp8_dense.py: the FP8 dense weights as BF16, in their place)
    if dense.is_file():
        with dense.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                lo, hi = v["data_offsets"]
                st.t[k] = (dense.name, v["dtype"], tuple(v["shape"]), 8 + n + lo, hi - lo)
        if dense.name not in st.files:
            st.files.append(dense.name)
    # (an FP8 tensor the EXL3 set also has quantized is not the pack's: the Engram tables' shards from DeepSeek's repo
    #  carry layers.1/14.engram.wkv.weight in FP8 beside the EXL3 set's own wkv - #376)
    elif any(v[1] == "F8_E4M3" and not k.startswith("vision.") and ".engram.embed." not in k and
             not (k.endswith(".weight") and k[:-len("weight")] + "trellis" in st.t) for k, v in st.t.items()):
        raise SystemExit("%s keeps dense weights in FP8: python tools/ds4/fp8_dense.py --model %s first" % (model, model))
    # (the same Engram shards' FP8 wkv.scale beside the quant's own stored wkv (F16/BF16 or an EXL3 trellis) is an
    #  orphan: the engine has no dense F8_E8M0 kernel outside the Engram tables)
    for name in list(st.t):
        if ".engram.wkv." not in name or st.t[name][1] not in ("F8_E4M3", "F8_E8M0"):
            continue
        stem = name.rsplit(".", 1)[0]
        if stem + ".trellis" in st.t or (stem + ".weight" in st.t and st.t[stem + ".weight"][1] != "F8_E4M3"):
            del st.t[name]
    vis = vision_bf16(st, model, pathlib.Path(a.vision).expanduser().resolve() if a.vision else model.parent / "vision")
    miss = need(st, t)
    if miss:
        raise SystemExit("missing tensors:\n  " + "\n  ".join(miss[:20]))
    apart = type_ordered(st)
    if apart:
        raise SystemExit(apart)
    nk = check_k_map(model, st)
    drafter_note = None
    if a.drafter:
        dj = a.drafter.expanduser().resolve()
        try:
            n_added, experts, rel = use_drafter(st, model, dj, t)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"--drafter {dj}: {exc}") from exc
        drafter_note = "  DSpark: %d tensors (%s) from %s" % (n_added, experts, rel)
    if a.drafter_experts:
        donor = a.drafter_experts.expanduser().resolve()
        try:
            count = use_drafter_experts(st, model, donor, t)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, struct.error) as exc:
            raise SystemExit(f"--drafter-experts {donor}: {exc}") from exc
    out.mkdir(parents=True, exist_ok=True)

    with (out / "ds4.txt").open("w") as f:
        for k, v in t.items():
            if isinstance(v, bool):
                v = int(v)
            if isinstance(v, (int, float)):
                f.write("%s %s\n" % (k, v))
            elif isinstance(v, list) and all(isinstance(x, (int, float)) for x in v):
                f.write("%s %s\n" % (k, ",".join(str(x) for x in v)))
            elif isinstance(v, dict):
                for k2, v2 in v.items():
                    if isinstance(v2, (int, float)) and not isinstance(v2, bool):
                        f.write("%s.%s %s\n" % (k, k2, v2))
        # the vision tower's geometry (vision.<key>) and the token an image's span carries
        for k, v in (cfg.get("vision_config") or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                f.write("vision.%s %s\n" % (k, v))
        if isinstance(cfg.get("image_token_id"), int):
            f.write("image_token_id %d\n" % cfg["image_token_id"])
        f.write("model_dir %s\n" % model)
    with (out / "tensors.txt").open("w") as f:
        for i, fn in enumerate(st.files):
            f.write("file %d %s\n" % (i, fn))
        for name, (fn, dt, shape, off, nb) in st.t.items():
            f.write("t %s %s %d %d %d %s\n" % (name, dt, st.files.index(fn), off, nb, " ".join(map(str, shape))))
    nl, cols = write_engram(out / "engram.bin", model, t)
    tpl = write_tokenizer(out / "tokenizer", model)
    print("%s: %d tensors in %d files, Engram %d layers x %d hash columns -> %s" %
          (model.name, len(st.t), len(st.files), nl, cols, out))
    print("  chat template: %s%s" % (tpl, "" if tpl.parent == model else " (the repo has none)"))
    if vis:
        print(vis)
    if nk is not None:
        print("  exl3_k_map.json: every one of %d EXL3 matrices' K agrees" % nk)
    if a.drafter_experts:
        print(f"  DSpark: using {count} routed expert tensors from {donor}")
    if drafter_note:
        print(drafter_note)
    return 0


if __name__ == "__main__":
    sys.exit(main())
