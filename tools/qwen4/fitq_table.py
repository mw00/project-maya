#!/usr/bin/env python3
# Project Maya - qwen4moe
"""A FITQ 1.0 model file's header, read without its weights, and the fit planner's view of it.

A .fitq file starts with "FITQ", a uint32 version (1) and a uint64 header length H; the H bytes after those 16 are a
UTF-8 JSON header ({"format": "FITQ", "version": 1, "meta": {...}, "tensors": {name: {"kind", "role", "layer",
"shape", "parts": {part: [offset, nbytes]}, ...}}}) and the weights follow.  Only the header is read here (a few MB
for Qwen4-35B-A3B), so this runs anywhere, on any PC, in a second.

    fitq_table.py --fitq <model.fitq> [--path <path in the repo>] --out tools/qwen4/fitq_table.json [--quant NAME]

writes the planner's row for a model file (tools/qwen4moe_fit.py reads tools/qwen4/fitq_table.json beside the GGUF
table).  The row has the same fields as a GGUF quant's row of tools/qwen4/quant_table.json:

  * layers: per trunk layer [routed experts' bytes, the rest of the layer's bytes] - the expert matrices with their
    sign vectors; the rest: attention or Gated DeltaNet, the shared expert, the router, norms, the hyper-connection
    mixers, the PLE projections;
  * token_embd: the token embedding as the engine holds it (int8 rows become Q8_0 at load: 34 bytes a 32 values);
  * output: the head (lm_head, its signs) and the model's last mixer;
  * mtp: [the MTP layer's routed experts, the rest of the MTP layer];
  * engram_bytes: the n-gram table (role "table", its I64 constants with it) - read lazily from the mapped file on the
    host, never copied to a GPU;
  * vision_bytes: a vision tower inside the file; Maya reads pictures with the mmproj file as for every GGUF, so these
    bytes are counted in the file but never placed;
  * main_bytes: everything the engine places (the table and the in-file vision tower left out).
Standard library only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

MAGIC = b"FITQ"
VERSION = 1
HEAD = struct.Struct("<4sIQ")
MAX_HEADER = 256 << 20                  # this reader's own bound (Qwen4-35B-A3B's header is about 16 MB)
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fitq_table.json")
Q8_BLOCK = (32, 34)                     # ggml Q8_0: 32 values in 34 bytes


class FitqError(ValueError):
    """Not a FITQ 1.0 file this reader takes, and why."""


def is_fitq(path) -> bool:
    """Whether a file starts with the FITQ magic (or, when it cannot be read, is named *.fitq)."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == MAGIC
    except OSError:
        return str(path).lower().endswith(".fitq")


def read_header(path) -> dict:
    """The JSON header of a .fitq file, with "_header_bytes" (16 + H) and "_file_bytes" added.  Raises FitqError for
    a file that is not FITQ 1.0, is cut short, or whose header is not JSON."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(HEAD.size)
            if len(head) < HEAD.size:
                raise FitqError(f"{os.path.basename(path)}: {len(head)} bytes, too short for a FITQ file")
            magic, version, n = HEAD.unpack(head)
            if magic != MAGIC:
                raise FitqError(f"{os.path.basename(path)}: no FITQ magic")
            if version != VERSION:
                raise FitqError(f"{os.path.basename(path)}: FITQ container version {version}, this reader takes 1")
            if n <= 0 or n > MAX_HEADER or HEAD.size + n > size:
                raise FitqError(f"{os.path.basename(path)}: header length {n} does not fit the file ({size} bytes)")
            raw = f.read(n)
    except OSError as e:
        raise FitqError(f"{path}: {e.strerror or e}") from e
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise FitqError(f"{os.path.basename(path)}: the header is not JSON ({e})") from e
    if not isinstance(hdr, dict) or hdr.get("format") != "FITQ" or not isinstance(hdr.get("tensors"), dict):
        raise FitqError(f"{os.path.basename(path)}: the header has no FITQ format record or tensor list")
    hdr["_header_bytes"] = HEAD.size + n
    hdr["_file_bytes"] = size
    return hdr


def text_config(hdr: dict) -> dict:
    """The model's text config from the header's meta.model.config (text_config merged over the top level)."""
    cfg = ((hdr.get("meta") or {}).get("model") or {}).get("config") or {}
    if not isinstance(cfg, dict):
        return {}
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    return {**{k: v for k, v in cfg.items() if k != "text_config"}, **tc}


def describe(hdr: dict) -> dict:
    """The facts the detector and the setup say about a FITQ model: {"model_type", "n_layer", "n_expert", "n_mtp",
    "n_ctx_train", "hidden", "vocab", "partial", "has_mtp", "has_table", "codes"}."""
    tc = text_config(hdr)
    tensors = hdr.get("tensors") or {}
    roles = {}
    codes = {}
    for v in tensors.values():
        if isinstance(v, dict):
            roles[v.get("role")] = roles.get(v.get("role"), 0) + 1
            if v.get("role") == "experts" and v.get("code"):
                codes[v["code"]] = codes.get(v["code"], 0) + 1
    meta = hdr.get("meta") or {}
    return {"model_type": tc.get("model_type"), "n_layer": tc.get("num_hidden_layers"),
            "n_expert": tc.get("num_experts"), "n_ff_exp": tc.get("moe_intermediate_size"),
            "n_mtp": tc.get("mtp_num_hidden_layers") or 0,
            "n_ctx_train": tc.get("max_position_embeddings"), "hidden": tc.get("hidden_size"),
            "vocab": tc.get("vocab_size"), "partial": meta.get("partial"), "has_mtp": roles.get("mtp", 0) > 0,
            "has_table": roles.get("table", 0) > 0, "codes": dict(sorted(codes.items()))}


def _nbytes(rec: dict) -> int:
    parts = rec.get("parts") or {}
    return sum(int(p[1]) for p in parts.values() if isinstance(p, (list, tuple)) and len(p) >= 2)


def facts(hdr: dict, path: str | None = None, size: int | None = None) -> dict:
    """The fit planner's row for a FITQ model (the fields of a GGUF quant's row, module docstring)."""
    d = describe(hdr)
    n_layer = int(d["n_layer"] or 0)
    if n_layer <= 0:
        raise FitqError("the header's config has no num_hidden_layers")
    layers = [[0, 0] for _ in range(n_layer)]
    mtp, output, token, engram, vision, other_top = [0, 0], 0, 0, 0, 0, 0
    kinds: dict = {}
    for name, rec in (hdr.get("tensors") or {}).items():
        if not isinstance(rec, dict):
            continue
        b = _nbytes(rec)
        role, layer, kind = rec.get("role"), rec.get("layer", -1), rec.get("kind")
        kinds[kind] = kinds.get(kind, 0) + 1
        experts = ".experts." in name or name.endswith(".experts") or role == "experts"
        if role in ("table", "table_const"):
            engram += b
        elif role == "vision":
            vision += b
        elif role == "embedding":
            shape = rec.get("shape") or [0, 0]
            n = int(shape[0]) * int(shape[1]) if len(shape) == 2 else 0
            token += (n // Q8_BLOCK[0]) * Q8_BLOCK[1] if kind == "int8row" and n % Q8_BLOCK[0] == 0 else b
        elif role == "mtp" or name.startswith(("MTP.", "mtp.")):
            mtp[0 if experts else 1] += b
        elif isinstance(layer, int) and 0 <= layer < n_layer:
            layers[layer][0 if experts else 1] += b
        elif role in ("head", "mixer_final") or name.startswith("HEAD."):
            output += b
        else:
            other_top += b
    output += other_top
    main = sum(e + o for e, o in layers) + sum(mtp) + output + token
    # bits a weight in the routed experts: their bytes (row scales and sign vectors counted) over their weights - every
    # dimension from the header (gate, up and down of each expert), None when the header does not give them
    dims = (d["n_layer"], d["n_expert"], d["hidden"], d["n_ff_exp"])
    weights = n_layer * int(d["n_expert"]) * 3 * int(d["hidden"]) * int(d["n_ff_exp"]) if all(dims) else 0
    file_bytes = size if size is not None else hdr.get("_file_bytes", 0)
    return {"format": "fitq", "main": [[path, file_bytes]] if path else [], "main_bytes": main,
            "engram": [path, file_bytes, "FITQ"] if path else None, "engram_bytes": engram,
            "token_embd": [token, "Q8_0"], "output": output, "tied": False, "layers": layers, "mtp": mtp,
            "vision_bytes": vision, "header_bytes": hdr.get("_header_bytes", 0), "kinds": dict(sorted(kinds.items())),
            "codes": d["codes"], "n_ctx_train": d["n_ctx_train"],
            "expert_bits": sum(e for e, _ in layers) * 8 / weights if weights else None}


def load_table(path: str = TABLE) -> dict:
    """tools/qwen4/fitq_table.json ({"quants": {}} when it is not there)."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {"quants": {}}
    return data if isinstance(data, dict) and isinstance(data.get("quants"), dict) else {"quants": {}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the fit planner's row of a FITQ model file (its header only)")
    ap.add_argument("--fitq", required=True, help="the model.fitq file")
    ap.add_argument("--path", help="its path in the repo (default: the file's name)")
    ap.add_argument("--quant", default="FITQ-4.0bpw", help="the quant's name in the table")
    ap.add_argument("--repo", default="peasantsmith/Qwen4-35B-A3B-FITQ")
    ap.add_argument("--revision", default="")
    ap.add_argument("--out", help="the table to add the row to (written whole)")
    a = ap.parse_args(argv)
    hdr = read_header(a.fitq)
    row = facts(hdr, a.path or os.path.basename(a.fitq))
    sig = hashlib.sha256()
    with open(a.fitq, "rb") as f:
        sig.update(f.read(hdr["_header_bytes"]))
    row["header_sha256"] = sig.hexdigest()
    if not a.out:
        json.dump(row, sys.stdout, indent=1)
        print()
        return 0
    table = load_table(a.out) if os.path.isfile(a.out) else {"quants": {}}
    table["_header"] = ("Project Maya - qwen4moe: the fit planner's rows of FITQ model files (header bytes only), "
                        "written by tools/qwen4/fitq_table.py, do not edit")
    table["generated_by"] = "python3 tools/qwen4/fitq_table.py --fitq <model.fitq> --path <path in the repo> --out " \
                            "tools/qwen4/fitq_table.json"
    table.setdefault("quants", {})[a.quant] = {"repo": a.repo, "revision": a.revision, **row}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
        f.write("\n")
    print(f"{a.out}: {a.quant} main {row['main_bytes'] / 1e9:.2f} GB, table {row['engram_bytes'] / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
