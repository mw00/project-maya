#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT. Block sizes: third_party/ggml/ggml-common.h.
"""The bytes of every role in every GGUF of unsloth/Qwen4-35B-A3B-GGUF: tools/qwen4/quant_table.json.

    make_quant_table.py --heads DIR --listing FILE [--out FILE]   from the 55 header dumps and the Hugging Face listing
    make_quant_table.py --from-table FILE [--out FILE]             again, from the "source" block of a table
    make_quant_table.py --check FILE                               exit 1 unless FILE is what --from-table FILE writes
    make_quant_table.py --check-gguf DIR [--table FILE]            compare the GGUF files in DIR (headers only) with it

--heads DIR      one JSON file per GGUF header (*.json): "file" (its path in the repository, such as
                 "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), "header_bytes" (bytes up to the end of
                 the tensor infos), "kv" (the metadata; an array may be given as {"n": N, "head": [first items]}) and
                 "tensors" ([{"name", "dims", "type", "offset"}] in file order, offsets from the data section)
--listing FILE   https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF?blobs=true saved as JSON: the file
                 sizes ("siblings") and the revision ("sha")

Each file must end exactly where its last tensor does (data offset + tensor bytes = the listed size) and each tensor
must start where the one before it ends, padded to general.alignment; the tool stops otherwise. Files that are not
part of the model (the imatrix) are left out.

The table is compact, deterministic JSON:
  quants.<quant>  main ([path, size] of the files with the model), engram (the shard with the PLE n-gram table),
                  main_bytes (tensor bytes without the n-gram table), token_embd ([bytes, type]), output (the head:
                  output.weight and output_hc_*), tied (no output.weight), layers ([routed experts, everything else]
                  per trunk layer: attention or Gated DeltaNet, QSA indexer, HC, shared expert, router, norms, the PLE
                  module), mtp ([experts, other] of the MTP block), engram_bytes, types (tensor count per type)
  mtp_file, mmproj, engram_files    the separate files (decisions D8 and D9 in docs/QWEN4MOE_PLAN.md)
  geometry        what the cache formulas of tools/qwen4moe_fit.py need
  source          the headers in compact form; everything above is derived from it (--from-table)

As a module this is the fit planner's library: GGML type sizes, a standard-library GGUF header reader, the tensor
roles and the geometry. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
COMMAND = ("python3 tools/qwen4/make_quant_table.py --heads <header dumps of the 55 GGUF files> "
           "--listing <api/models/unsloth/Qwen4-35B-A3B-GGUF?blobs=true> --out tools/qwen4/quant_table.json")
HEADER = ("Project Maya - qwen4moe: bytes per role of every GGUF in unsloth/Qwen4-35B-A3B-GGUF, for "
          "tools/qwen4moe_fit.py; written by tools/qwen4/make_quant_table.py, do not edit")
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant_table.json")

# ggml type id, name, values per block, bytes per block: the block structs of ggml-common.h (QK_K 256; QK4_0, QK4_1,
# QK5_0, QK5_1, QK8_0, QK4_NL, QK_MXFP4 32), checked against ggml_blck_size / ggml_type_size of the c1ba741d build
_TYPE_ROWS = """
 0 F32 1 4         1 F16 1 2         2 Q4_0 32 18      3 Q4_1 32 20      6 Q5_0 32 22      7 Q5_1 32 24
 8 Q8_0 32 34      9 Q8_1 32 36     10 Q2_K 256 84    11 Q3_K 256 110   12 Q4_K 256 144   13 Q5_K 256 176
14 Q6_K 256 210   15 Q8_K 256 292   16 IQ2_XXS 256 66 17 IQ2_XS 256 74  18 IQ3_XXS 256 98 19 IQ1_S 256 50
20 IQ4_NL 32 18   21 IQ3_S 256 110  22 IQ2_S 256 82   23 IQ4_XS 256 136 24 I8 1 1         25 I16 1 2
26 I32 1 4        27 I64 1 8        28 F64 1 8        29 IQ1_M 256 56   30 BF16 1 2       34 TQ1_0 256 54
35 TQ2_0 256 66   39 MXFP4 32 17    40 NVFP4 64 36    41 Q1_0 128 18    42 Q2_0 64 18     43 F8_E4M3 1 1
"""
_cells = _TYPE_ROWS.split()
TYPE_BY_ID = {int(_cells[i]): _cells[i + 1] for i in range(0, len(_cells), 4)}
TYPE_SIZE = {_cells[i + 1]: (int(_cells[i + 2]), int(_cells[i + 3])) for i in range(0, len(_cells), 4)}
TYPE_ID = {name: tid for tid, name in TYPE_BY_ID.items()}
del _cells


def type_name(t) -> str:
    """The canonical name of a GGML type given by id or by name in any case ("q8_0", "Q8_0", 8)."""
    if isinstance(t, int):
        if t not in TYPE_BY_ID:
            raise ValueError(f"unknown GGML type id {t}")
        return TYPE_BY_ID[t]
    for name in TYPE_SIZE:
        if name.lower() == str(t).lower():
            return name
    raise ValueError(f"unknown GGML type {t!r}")


def row_bytes(type_, n: int) -> int:
    """Bytes of n values of a type (ggml_row_size); n must be whole blocks."""
    blck, size = TYPE_SIZE[type_name(type_)]
    if n % blck:
        raise ValueError(f"{n} values are not whole {type_name(type_)} blocks of {blck}")
    return n // blck * size


def tensor_bytes(dims, type_) -> int:
    n = 1
    for d in dims:
        n *= int(d)
    return row_bytes(type_, n)


def pad(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def data_end(tensors, align: int) -> int:
    """Where the last of these tensors ends, from the start of the data section: each starts where the one before
    it ends, padded to the alignment (as gguf writers lay them out)."""
    off = end = 0
    for _, dims, typ, *_ in tensors:
        end = off + tensor_bytes(dims, typ)
        off = pad(end, align)
    return end


# ---------------------------------------------------------------------------------------------------------------
# GGUF header reader (metadata and tensor infos only; no tensor data is read)

_SCALAR_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
ARRAY_KEEP = 4096   # arrays up to this length are returned whole; longer ones as {"n": length}


class _Stream:
    """Little-endian reads from the start of a binary file, a few MiB at a time."""

    def __init__(self, f):
        self.f, self.buf, self.pos, self.base = f, b"", 0, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            self.base += self.pos
            self.buf = self.buf[self.pos:] + self.f.read(max(n, 1 << 22))
            self.pos = 0
            if n > len(self.buf):
                raise ValueError("the GGUF header is cut short")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def tell(self) -> int:
        return self.base + self.pos

    def num(self, code: str):
        return struct.unpack("<" + code, self.take(struct.calcsize(code)))[0]

    def text(self) -> str:
        return self.take(self.num("Q")).decode("utf-8", "replace")

    def value(self, vtype: int):
        if vtype in _SCALAR_FMT:
            return self.num(_SCALAR_FMT[vtype])
        if vtype == _STRING:
            return self.text()
        if vtype != _ARRAY:
            raise ValueError(f"unknown GGUF value type {vtype}")
        itype, n = self.num("I"), self.num("Q")
        if itype in _SCALAR_FMT:
            code = _SCALAR_FMT[itype]
            raw = self.take(struct.calcsize(code) * n)
            return list(struct.unpack(f"<{n}{code}", raw)) if n <= ARRAY_KEEP else {"n": n}
        if itype == _STRING:
            if n <= ARRAY_KEEP:
                return [self.text() for _ in range(n)]
            for _ in range(n):
                self.take(self.num("Q"))
            return {"n": n}
        raise ValueError(f"GGUF arrays of type {itype} are not supported")


def read_gguf_header(path: str) -> dict:
    """{"path", "size", "version", "kv", "tensors": [(name, dims, type, offset)], "header_bytes", "alignment",
    "data_offset"} of one GGUF file."""
    with open(path, "rb") as f:
        s = _Stream(f)
        if s.take(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version = s.num("I")
        if version < 2:
            raise ValueError(f"{path}: GGUF version {version} is not supported")
        n_tensors, n_kv = s.num("Q"), s.num("Q")
        kv = {}
        for _ in range(n_kv):
            key = s.text()
            kv[key] = s.value(s.num("I"))
        tensors = []
        for _ in range(n_tensors):
            name = s.text()
            dims = [s.num("Q") for _ in range(s.num("I"))]
            tensors.append((name, dims, type_name(s.num("I")), s.num("Q")))
        header_bytes = s.tell()
    align = int(kv.get("general.alignment", 32))
    return {"path": path, "size": os.path.getsize(path), "version": version, "kv": kv, "tensors": tensors,
            "header_bytes": header_bytes, "alignment": align, "data_offset": pad(header_bytes, align)}


_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def shard_paths(path: str) -> list:
    """Every shard of a split GGUF given any one of them (or the file itself when it is not split)."""
    m = _SHARD.match(path)
    if not m:
        return [path]
    n = int(m.group(3))
    paths = [f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"missing shard(s): {', '.join(missing)}")
    return paths


# ---------------------------------------------------------------------------------------------------------------
# tensor roles and geometry

_BLOCK = re.compile(r"^blk\.(\d+)\.(.+)$")


def role_of(name: str, n_layer: int):
    """(role, layer): "engram" (the PLE n-gram table), "token_embd", "output" (the head, and any other tensor outside
    the blocks), "experts" or "other" of a trunk layer, "mtp_experts" or "mtp_other" of an MTP layer."""
    if name.startswith("per_layer_token_embd."):
        return "engram", None
    if name.startswith("token_embd."):
        return "token_embd", None
    m = _BLOCK.match(name)
    if not m:
        return "output", None
    il, routed = int(m.group(1)), "_exps" in m.group(2)
    if il >= n_layer:
        return ("mtp_experts" if routed else "mtp_other"), il
    return ("experts" if routed else "other"), il


# the metadata the geometry is derived from (keys under "<arch>.", plus the general ones)
GEOMETRY_KEYS = (
    "block_count", "nextn_predict_layers", "context_length", "embedding_length", "attention.head_count",
    "attention.head_count_kv", "attention.key_length", "attention.value_length", "expert_count", "expert_used_count",
    "expert_feed_forward_length", "expert_shared_feed_forward_length", "ssm.conv_kernel", "ssm.state_size",
    "ssm.group_count", "ssm.time_step_rank", "ssm.inner_size", "attention.recurrent_layers",
    "full_attention_interval", "hyper_connection.count", "hyper_connection.low_rank", "attention.indexer.head_count",
    "attention.indexer.key_length", "attention.indexer.top_k", "attention.compress_ratios", "ple.layers",
    "ple.ngram_size", "ple.heads_per_ngram", "ple.conv_kernel", "embedding_length_per_layer_input",
)


def _plain(v):
    """A dumped array ({"n", "head"}) as a list when the dump holds all of it; anything else unchanged."""
    if isinstance(v, dict) and "head" in v and len(v["head"]) == v.get("n"):
        return list(v["head"])
    return v


def geometry_kv(kv: dict) -> dict:
    arch = kv.get("general.architecture")
    out = {"general.architecture": arch}
    if "general.alignment" in kv:
        out["general.alignment"] = kv["general.alignment"]
    for k in GEOMETRY_KEYS:
        if f"{arch}.{k}" in kv:
            out[f"{arch}.{k}"] = _plain(kv[f"{arch}.{k}"])
    return out


def _per_layer(v, n: int, what: str) -> list:
    if isinstance(v, list):
        if len(v) < n:
            raise ValueError(f"{what} lists {len(v)} layers, {n} expected")
        return [int(x) for x in v[:n]]
    if isinstance(v, dict):
        raise ValueError(f"{what}: the array is not complete in this header dump")
    return [int(v)] * n


def geometry(kv: dict, n_vocab: int = 0) -> dict:
    """What the cache formulas need, from a qwen4exp header (qwen4exp.cpp:26-168 reads the same keys)."""
    arch = kv.get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"not a Qwen4 MoE GGUF: general.architecture is {arch!r}, qwen4exp expected")
    p = arch + "."

    def get(key, default=None):
        v = _plain(kv.get(p + key, default))
        if v is None:
            raise ValueError(f"{p}{key} is missing")
        return v

    n_all = int(get("block_count"))
    n_mtp = int(get("nextn_predict_layers", 0))
    n_layer = n_all - n_mtp
    n_embd, n_head = int(get("embedding_length")), int(get("attention.head_count"))
    # linear (Gated DeltaNet) layers from attention.recurrent_layers, else every full_attention_interval-th layer of
    # the trunk is full attention; the MTP layers are full attention (qwen4exp.cpp:151-159)
    recurrent = _plain(kv.get(p + "attention.recurrent_layers"))
    if isinstance(recurrent, list) and len(recurrent) >= n_all:
        kinds = "".join("L" if recurrent[i] else "F" for i in range(n_all))
    else:
        every = int(get("full_attention_interval", 4))
        kinds = "".join("L" if i < n_layer and (i + 1) % every else "F" for i in range(n_all))
    ratios = [r for r in _per_layer(get("attention.compress_ratios", 0), n_all, p + "attention.compress_ratios") if r]
    if len(set(ratios)) > 1:
        raise ValueError(f"QSA layers must share one compress ratio, got {sorted(set(ratios))}")
    kpool = ratios[0] if ratios else 0
    head_kv = _per_layer(get("attention.head_count_kv"), n_all, p + "attention.head_count_kv")
    ple = None
    ple_layers = _plain(kv.get(p + "ple.layers"))
    if isinstance(ple_layers, list) and ple_layers:
        ple = {"layer": int(ple_layers[0]), "ngram": int(get("ple.ngram_size")),
               "heads_per_ngram": int(get("ple.heads_per_ngram")), "conv": int(get("ple.conv_kernel")),
               "dim": int(get("embedding_length_per_layer_input"))}
    return {
        "arch": arch, "n_layer": n_layer, "n_mtp": n_mtp, "n_ctx_train": int(get("context_length")),
        "n_embd": n_embd, "n_vocab": int(n_vocab), "n_head": n_head,
        # one number when every layer has the same count, else the count per layer (MTP layers included)
        "n_head_kv": head_kv[0] if len(set(head_kv)) == 1 else head_kv,
        "head_k": int(get("attention.key_length", n_embd // n_head)),
        "head_v": int(get("attention.value_length", n_embd // n_head)),
        "n_expert": int(get("expert_count")), "n_expert_used": int(get("expert_used_count")),
        "kinds": kinds,
        "ssm": {"conv": int(get("ssm.conv_kernel")), "state": int(get("ssm.state_size")),
                "groups": int(get("ssm.group_count")), "dt_rank": int(get("ssm.time_step_rank")),
                "inner": int(get("ssm.inner_size"))},
        "hc": int(get("hyper_connection.count")),
        # kpool_row 2: a cached indexer row is the raw key and the pooled key (qwen4exp.cpp:81, hybrid-idx.cpp:56)
        "indexer": {"heads": int(get("attention.indexer.head_count")), "dim": int(get("attention.indexer.key_length")),
                    "top_k": int(get("attention.indexer.top_k")), "kpool": kpool, "row": 2 if kpool else 1},
        "ple": ple,
    }


def quant_facts(files: list, geom: dict) -> dict:
    """The planner's view of one model from its files: each {"path", "size", "tensors": [(name, dims, type, ...)]}."""
    n_layer, n_expert = geom["n_layer"], geom["n_expert"]
    layers = [[0, 0] for _ in range(n_layer)]
    mtp, token, output, tied = [0, 0], [0, None], 0, True
    main, engram, engram_bytes, main_bytes, types = [], None, 0, 0, {}
    for f in files:
        holds_model = False
        for name, dims, typ, *_ in f["tensors"]:
            b = tensor_bytes(dims, typ)
            types[typ] = types.get(typ, 0) + 1
            role, il = role_of(name, n_layer)
            if role == "engram":
                engram_bytes += b
                engram = [f["path"], f["size"], typ]
                continue
            holds_model = True
            main_bytes += b
            if role == "token_embd":
                token = [b, typ]
            elif role == "output":
                output += b
                tied = tied and name != "output.weight"
            elif role in ("experts", "other"):
                layers[il][role == "other"] += b
            else:
                mtp[role == "mtp_other"] += b
        if holds_model:
            main.append([f["path"], f["size"]])
    for il, (e, _) in enumerate(layers):
        if n_expert and e % n_expert:
            raise ValueError(f"layer {il}: {e} expert bytes are not {n_expert} equal experts")
    return {"main": main, "engram": engram, "main_bytes": main_bytes, "token_embd": token, "output": output,
            "tied": tied, "layers": layers, "mtp": mtp, "engram_bytes": engram_bytes,
            "types": {t: types[t] for t in sorted(types, key=lambda t: TYPE_ID[t])}}


# ---------------------------------------------------------------------------------------------------------------
# the source block: the headers in compact form

def _ranges(idx: list) -> list:
    out = []
    for i in idx:
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def _unranges(rs: list) -> list:
    return [i for a, b in rs for i in range(a, b)]


def source_from_dumps(dumps: list, listing: dict) -> dict:
    """The compact source block from header dumps (see --heads) and the Hugging Face listing; checks every size."""
    sizes = {s["rfilename"]: s.get("size") for s in listing.get("siblings", [])}
    names, name_ix, layouts, layout_ix, used, files = [], {}, [], {}, set(), []
    geom_kv, aligns = None, set()
    for d in sorted(dumps, key=lambda d: d["file"]):
        path = d["file"]
        if sizes.get(path) is None:
            raise ValueError(f"{path}: not in the listing")
        align = int(d["kv"].get("general.alignment", 32))
        aligns.add(align)
        off, order, codes = 0, [], []
        for t in d["tensors"]:
            if int(t["offset"]) != off:
                raise ValueError(f"{path}: {t['name']} starts at {t['offset']}, {off} expected")
            typ = type_name(t["type"])
            off = pad(off + tensor_bytes(t["dims"], typ), align)
            key = (t["name"], tuple(int(x) for x in t["dims"]))
            if key not in name_ix:
                name_ix[key] = len(names)
                names.append([key[0], list(key[1])])
            order.append(name_ix[key])
            codes.append(typ)
            used.add(typ)
        tensors = [(t["name"], t["dims"], t["type"]) for t in d["tensors"]]
        end = pad(int(d["header_bytes"]), align) + data_end(tensors, align)
        if end != sizes[path]:
            raise ValueError(f"{path}: data offset + tensor bytes = {end}, the listing says {sizes[path]}")
        key = tuple(order)
        if key not in layout_ix:
            layout_ix[key] = len(layouts)
            layouts.append(_ranges(order))
        folder = path.split("/")[0] if "/" in path else ""
        if folder not in ("", "MTP", "engram") and d["kv"].get("split.no", 0) == 0:
            g = geometry_kv(d["kv"])
            if geom_kv is None:
                geom_kv = g
            elif g != geom_kv:
                raise ValueError(f"{path}: the model metadata differs from the other quants")
        files.append([path, sizes[path], int(d["header_bytes"]), layout_ix[key], codes])
    if len(aligns) != 1:
        raise ValueError(f"the files use different alignments: {sorted(aligns)}")
    missing = sorted(p for p in sizes if p.endswith((".gguf", ".gguf_file")) and "imatrix" not in p
                     and p not in {f[0] for f in files})
    if missing:
        raise ValueError(f"no header dump for: {', '.join(missing)}")
    alphabet = sorted(used, key=lambda t: TYPE_ID[t])
    letter = {t: chr(ord("A") + i) for i, t in enumerate(alphabet)}
    for f in files:
        f[4] = "".join(letter[t] for t in f[4])
    return {"repo": REPO, "revision": listing.get("sha"), "command": COMMAND, "kv": geom_kv,
            "alignment": aligns.pop(), "types": alphabet, "names": names, "layouts": layouts, "files": files}


def _source_files(src: dict) -> list:
    """The files of a source block as {"path", "size", "header_bytes", "tensors": [(name, dims, type)]}."""
    out = []
    for path, size, header_bytes, layout, codes in src["files"]:
        order = _unranges(src["layouts"][layout])
        tensors = [(src["names"][i][0], src["names"][i][1], src["types"][ord(c) - ord("A")])
                   for i, c in zip(order, codes)]
        out.append({"path": path, "size": size, "header_bytes": header_bytes, "tensors": tensors})
    return out


def derive(src: dict) -> dict:
    """The table from its source block."""
    files = _source_files(src)
    for f in files:   # the size check again, for a table edited by hand
        end = pad(f["header_bytes"], src["alignment"]) + data_end(f["tensors"], src["alignment"])
        if end != f["size"]:
            raise ValueError(f"{f['path']}: data offset + tensor bytes = {end}, the table says {f['size']}")
    vocab = next((d[1] for n, d in src["names"] if n == "token_embd.weight"), 0)
    geom = geometry(src["kv"], vocab)
    groups = {}
    for f in files:
        folder = f["path"].split("/")[0] if "/" in f["path"] else ""
        groups.setdefault(folder, []).append(f)
    quants, mtp_file, mmproj, engram_files = {}, None, {}, {}
    engram_q8 = next((f for f in groups.get("engram", ()) if os.path.basename(f["path"]).endswith("-Q8_0.gguf_file")),
                     None)
    for folder in sorted(groups):
        fs = groups[folder]
        if folder == "":
            for f in fs:
                base = os.path.basename(f["path"])
                if base.startswith("mmproj"):
                    mmproj[f["path"]] = [f["size"], sum(tensor_bytes(d, t) for _, d, t in f["tensors"])]
                else:
                    m = re.match(r"^Qwen4-35B-A3B-(GSQ-RCO-[A-Za-z0-9_]+)-\d{5}-of-\d{5}\.gguf$", base)
                    if m:
                        if engram_q8 is None:
                            raise ValueError(f"{f['path']}: Q8_0 engram file missing from source")
                        quants[m.group(1)] = quant_facts([f, engram_q8], geom)
        elif folder == "engram":
            for f in fs:
                (_, dims, typ), = f["tensors"]
                engram_files[f["path"]] = [f["size"], tensor_bytes(dims, typ), typ]
        elif folder == "MTP":
            f, = fs
            q = quant_facts([f], geom)
            mtp_file = {"file": [f["path"], f["size"]], "token_embd": q["token_embd"], "output": q["output"],
                        "mtp": q["mtp"], "types": q["types"]}
        else:
            quants[folder] = quant_facts(fs, geom)
    used = sorted({t for f in files for _, _, t in f["tensors"]}, key=lambda t: TYPE_ID[t])
    return {"_header": HEADER, "generated_by": src["command"], "repo": src["repo"], "revision": src["revision"],
            "type_sizes": {t: list(TYPE_SIZE[t]) for t in used}, "geometry": geom, "quants": quants,
            "mtp_file": mtp_file, "mmproj": mmproj, "engram_files": engram_files, "source": src}


def dumps_table(table: dict) -> str:
    """Compact JSON with one line per top-level key, per quant and per source file (stable for diffs)."""
    def js(v):
        return json.dumps(v, separators=(",", ":"), ensure_ascii=False)

    lines = ["{"]
    keys = list(table)
    for n, k in enumerate(keys):
        comma = "," if n < len(keys) - 1 else ""
        v = table[k]
        if k == "quants":
            lines.append(f"{js(k)}:{{")
            qs = list(v)
            lines += [f"{js(q)}:{js(v[q])}" + ("," if i < len(qs) - 1 else "") for i, q in enumerate(qs)]
            lines.append("}" + comma)
        elif k == "source":
            lines.append(f"{js(k)}:{{")
            sk = list(v)
            for i, s in enumerate(sk):
                c2 = "," if i < len(sk) - 1 else ""
                if s in ("names", "files", "layouts"):
                    lines.append(f"{js(s)}:[")
                    lines += [js(x) + ("," if j < len(v[s]) - 1 else "") for j, x in enumerate(v[s])]
                    lines.append("]" + c2)
                else:
                    lines.append(f"{js(s)}:{js(v[s])}{c2}")
            lines.append("}" + comma)
        else:
            lines.append(f"{js(k)}:{js(v)}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def load_table(path: str = TABLE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_dumps(folder: str) -> list:
    out = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def check_gguf(folder: str, table: dict) -> list:
    """Problems found comparing the GGUF files under folder (found by their names in the table) with the table."""
    known = {f["path"]: f for f in _source_files(table["source"])}
    by_name = {os.path.basename(p): f for p, f in known.items()}
    problems, seen = [], 0
    for root, _, names in os.walk(folder):
        for name in sorted(names):
            if name not in by_name:
                continue
            seen += 1
            want, h = by_name[name], read_gguf_header(os.path.join(root, name))
            got = [(n, list(d), t) for n, d, t, _ in h["tensors"]]
            if got != [(n, list(d), t) for n, d, t in want["tensors"]]:
                problems.append(f"{name}: the tensors differ from the table")
            if h["header_bytes"] != want["header_bytes"]:
                problems.append(f"{name}: header of {h['header_bytes']} bytes, the table says {want['header_bytes']}")
            if h["size"] != want["size"]:
                problems.append(f"{name}: {h['size']} bytes, the table says {want['size']} (a partial download?)")
    if not seen:
        problems.append(f"no GGUF file of the table under {folder}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--heads", help="folder of header dumps (one JSON per GGUF)")
    ap.add_argument("--listing", help="the Hugging Face model listing (JSON, with blobs)")
    ap.add_argument("--from-table", help="rebuild from the source block of this table")
    ap.add_argument("--check", help="exit 1 unless this table regenerates byte-identically")
    ap.add_argument("--check-gguf", help="compare the GGUF files in this folder with the table (headers only)")
    ap.add_argument("--table", default=TABLE, help="the table for --check-gguf (default: %(default)s)")
    ap.add_argument("--out", default=TABLE, help="where to write the table (default: %(default)s)")
    a = ap.parse_args(argv)
    try:
        if a.check_gguf:
            problems = check_gguf(a.check_gguf, load_table(a.table))
            for p in problems:
                print(p)
            print("ok" if not problems else f"{len(problems)} problem(s)")
            return 1 if problems else 0
        if a.check:
            with open(a.check, encoding="utf-8") as f:
                text = f.read()
            again = dumps_table(derive(json.loads(text)["source"]))
            if again != text:
                print(f"{a.check} does not regenerate byte-identically: run --from-table {a.check}")
                return 1
            print(f"{a.check}: regenerates byte-identically ({len(text)} bytes)")
            return 0
        if a.from_table:
            src = load_table(a.from_table)["source"]
        elif a.heads and a.listing:
            with open(a.listing, encoding="utf-8") as f:
                src = source_from_dumps(load_dumps(a.heads), json.load(f))
        else:
            ap.error("give --heads and --listing, --from-table, --check or --check-gguf")
        text = dumps_table(derive(src))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"{a.out}: {len(text)} bytes, {len(json.loads(text)['quants'])} quants")
    return 0


if __name__ == "__main__":
    sys.exit(main())
