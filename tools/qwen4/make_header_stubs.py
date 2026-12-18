#!/usr/bin/env python3
# Project Maya - qwen4moe
#
# Header stubs of the real Qwen4 GGUF files (plan step 8.0), for `maya-qwen4moe --check-file` and its test.
#
# The files of unsloth/Qwen4-35B-A3B-GGUF at the pinned revision weigh about 1.1 TB; their GGUF headers are what
# step 8.0 checks. This tool keeps those headers, never any tensor data, in one compact JSON file
# (tests/qwen4moe/real_stubs/real_headers.json, well under 2 MB) and writes header-only .gguf stubs back from it:
#
#   build   read the header bytes of every file (fetched with HTTP range requests of [0, header length), or given as
#           <dir>__<name>.head files by --raw-dir) and write the compact JSON
#   write   write the header-only stubs of the JSON's files into a directory, mirroring the repo's paths
#   verify  rebuild every stub and compare its tensor-info bytes with the real header's (sha256 in the JSON)
#
# What a stub keeps exactly: the GGUF version, every key with its type and value, every tensor's name, dims, type
# and offset (the tensor-info bytes are byte-identical to the real file's), the alignment. What it synthesises, so
# that the JSON stays small: the long arrays of the tokenizer. tokenizer.ggml.tokens keeps the real text of every
# token whose type is not 1 (normal), the others become unique placeholders "<stub-N>"; tokenizer.ggml.token_type
# keeps its real values (run-length coded); tokenizer.ggml.merges keeps its length, with empty strings. The real
# arrays' sha256 are kept with them. A stub ends after its header, padded to the alignment: it holds no tensor data,
# so `--check-file` reads it with --headers-only.
#
# tests/qwen4moe/test_check_file.cpp writes the same stubs (the same rules, in C++) at test time.
#
# usage:
#   python3 -I tools/qwen4/make_header_stubs.py build --model-json MODEL.json [--raw-dir DIR] [--fetch]
#           [--out tests/qwen4moe/real_stubs/real_headers.json]
#   python3 -I tools/qwen4/make_header_stubs.py write --out-dir DIR [--json ...]
#   python3 -I tools/qwen4/make_header_stubs.py verify [--json ...]
#
# MODEL.json is the Hugging Face model API answer at the pinned revision
# (https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/revision/<rev>?blobs=true): it gives each file's
# size and sha256.

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
DEFAULT_JSON = os.path.join(ROOT, "tests", "qwen4moe", "real_stubs", "real_headers.json")

# GGUF value types (ggml/src/gguf.cpp, gguf_type)
GT = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32", 7: "bool", 8: "str", 9: "arr",
      10: "u64", 11: "i64", 12: "f64"}
GT_ID = {v: k for k, v in GT.items()}
SC = {"u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i", "f32": "<f", "bool": "<B",
      "u64": "<Q", "i64": "<q", "f64": "<d"}

# ggml types (ggml/src/ggml.c type_traits at c1ba741d): "id name block_elements block_bytes", parsed into
# TYPES = {id: (name, block elements, block bytes)}
_TYPE_TABLE = ("0 F32 1 4; 1 F16 1 2; 2 Q4_0 32 18; 3 Q4_1 32 20; 6 Q5_0 32 22; 7 Q5_1 32 24; 8 Q8_0 32 34; "
               "9 Q8_1 32 36; 10 Q2_K 256 84; 11 Q3_K 256 110; 12 Q4_K 256 144; 13 Q5_K 256 176; 14 Q6_K 256 210; "
               "15 Q8_K 256 292; 16 IQ2_XXS 256 66; 17 IQ2_XS 256 74; 18 IQ3_XXS 256 98; 19 IQ1_S 256 50; "
               "20 IQ4_NL 32 18; 21 IQ3_S 256 110; 22 IQ2_S 256 82; 23 IQ4_XS 256 136; 24 I8 1 1; 25 I16 1 2; "
               "26 I32 1 4; 27 I64 1 8; 28 F64 1 8; 29 IQ1_M 256 56; 30 BF16 1 2; 34 TQ1_0 256 54; 35 TQ2_0 256 66; "
               "39 MXFP4 32 17; 40 NVFP4 64 36; 41 Q1_0 128 18; 42 Q2_0 64 18; 43 F8_E4M3 1 1")
TYPES = {int(i): (n, int(b), int(s)) for i, n, b, s in (e.split() for e in _TYPE_TABLE.split(";"))}

LONG_STRING = 1024   # strings longer than this go to the shared "strings" table
SMALL_ARRAY = 64     # arrays up to this many elements are kept verbatim


def sha256(b):
    return hashlib.sha256(b).hexdigest()


# --- reading a GGUF header ---------------------------------------------------------------------------------------

class Reader:
    def __init__(self, b):
        self.b, self.o = b, 0

    def take(self, n):
        v = self.b[self.o:self.o + n]
        if len(v) != n:
            raise EOFError("header ends early")
        self.o += n
        return v

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64())


def read_header(b):
    """GGUF header bytes -> dict(version, kvs=[(key, type, value, raw_payload)], tensors=[...], tinfo bytes)."""
    r = Reader(b)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version, n_tensors, n_kv = r.u32(), r.u64(), r.u64()
    kvs = []
    for _ in range(n_kv):
        key = r.string().decode("utf-8")
        t = GT[r.u32()]
        start = r.o
        if t == "str":
            v = r.string().decode("utf-8", "surrogateescape")
        elif t == "arr":
            et = GT[r.u32()]
            n = r.u64()
            if et == "str":
                v = (et, [r.string().decode("utf-8", "surrogateescape") for _ in range(n)])
            elif et in SC:
                sz = struct.calcsize(SC[et])
                raw = r.take(sz * n)
                v = (et, list(struct.unpack("<" + SC[et][1] * n, raw)))
            else:
                raise ValueError(f"{key}: nested array")
        else:
            v = struct.unpack(SC[t], r.take(struct.calcsize(SC[t])))[0]
            if t == "bool":
                v = bool(v)
        kvs.append((key, t, v, b[start:r.o]))
    t0 = r.o
    tensors = []
    for _ in range(n_tensors):
        name = r.string().decode("utf-8")
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        tt = r.u32()
        off = r.u64()
        tensors.append((name, dims, tt, off))
    return {"version": version, "kvs": kvs, "tensors": tensors, "tinfo": b[t0:r.o], "header_bytes": r.o}


def tensor_bytes(dims, tt):
    name, blk, bs = TYPES[tt]
    n = 1
    for d in dims:
        n *= d
    if dims[0] % blk:
        raise ValueError(f"row of {dims[0]} is not a multiple of the {name} block {blk}")
    return n // blk * bs


def align(x, a):
    return (x + a - 1) // a * a


# --- the compact form --------------------------------------------------------------------------------------------

def rle(values):
    runs = []
    for v in values:
        if runs and runs[-1][0] == v:
            runs[-1][1] += 1
        else:
            runs.append([v, 1])
    return runs


def unrle(runs):
    out = []
    for v, n in runs:
        out.extend([v] * n)
    return out


def compact_kv(key, t, v, raw, strings, token_types):
    if t == "str":
        if len(v.encode("utf-8", "surrogateescape")) > LONG_STRING:
            h = sha256(v.encode("utf-8", "surrogateescape"))
            strings[h] = v
            return [key, t, {"ref": h}]
        return [key, t, v]
    if t != "arr":
        return [key, t, v]
    et, vals = v
    if len(vals) <= SMALL_ARRAY:
        return [key, "arr", {"type": et, "values": vals}]
    entry = {"type": et, "n": len(vals), "sha256": sha256(raw)}
    if key == "tokenizer.ggml.tokens" and et == "str" and token_types is not None:
        entry["synth"] = "tokens"
        entry["keep"] = [[i, s] for i, s in enumerate(vals) if token_types[i] != 1]
    elif et == "str":
        entry["synth"] = "empty"
    else:
        entry["synth"] = "rle"
        entry["runs"] = rle(vals)
        if len(entry["runs"]) > 4096:
            raise ValueError(f"{key}: {len(entry['runs'])} runs, too many to keep")
    return [key, "arr", entry]


def build(args):
    model = json.load(open(args.model_json))
    if model.get("sha") != REVISION:
        sys.exit(f"{args.model_json} is revision {model.get('sha')}, not {REVISION}")
    siblings = {s["rfilename"]: s for s in model["siblings"]}
    # every model file: the split parts, the MTP file, the n-gram tables and the mmproj files (the imatrix data the
    # quants were made with is no model file and is left out)
    paths = sorted(p for p in siblings if (p.endswith(".gguf") or p.endswith(".gguf_file")) and
                   not os.path.basename(p).startswith("imatrix"))
    strings, layouts, layout_index, files = {}, [], {}, []
    for path in paths:
        sib = siblings[path]
        head = load_head(args, path)
        h = read_header(head)
        kv = {k: (t, v) for k, t, v, _ in h["kvs"]}
        tt = kv.get("tokenizer.ggml.token_type")
        token_types = tt[1][1] if tt and tt[0] == "arr" else None
        alignment = kv["general.alignment"][1] if "general.alignment" in kv else 32
        lay = tuple((n, tuple(d)) for n, d, _, _ in h["tensors"])
        if lay not in layout_index:
            layout_index[lay] = len(layouts)
            layouts.append([[n, list(d)] for n, d in lay])
        # the stub recomputes the offsets: check here that the real file follows the rule
        off = 0
        for name, dims, ttype, o in h["tensors"]:
            if o != off:
                sys.exit(f"{path}: {name} at offset {o}, the sequential rule gives {off}")
            off = align(off + tensor_bytes(dims, ttype), alignment)
        data_bytes = off
        size = sib.get("lfs", {}).get("size", sib.get("size"))
        if align(h["header_bytes"], alignment) + data_bytes != size:
            # the last tensor need not be padded: accept an unpadded end too
            last = h["tensors"][-1] if h["tensors"] else None
            unpadded = (align(h["header_bytes"], alignment) + last[3] + tensor_bytes(last[1], last[2])) if last else 0
            if unpadded != size:
                sys.exit(f"{path}: {size} bytes, the header gives {align(h['header_bytes'], alignment) + data_bytes}")
        files.append({
            "path": path,
            "size": size,
            "sha256": sib.get("lfs", {}).get("sha256"),
            "version": h["version"],
            "header_bytes": h["header_bytes"],
            "kv": [compact_kv(k, t, v, raw, strings, token_types) for k, t, v, raw in h["kvs"]],
            "layout": layout_index[lay],
            "types": rle([ttype for _, _, ttype, _ in h["tensors"]]),
            "tinfo_sha256": sha256(h["tinfo"]),
        })
        print(f"{path}: {len(h['kvs'])} keys, {len(h['tensors'])} tensors, header {h['header_bytes']} bytes",
              flush=True)
    out = {
        "format": "maya-qwen4moe header stubs",
        "version": 1,
        "repo": REPO,
        "revision": REVISION,
        "made_by": "tools/qwen4/make_header_stubs.py build",
        "rules": "tensor infos exact; keys exact except the long tokenizer arrays (see the tool's header)",
        "strings": strings,
        "layouts": layouts,
        "files": files,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    print(f"wrote {args.out}: {len(files)} files, {len(layouts)} layouts, {os.path.getsize(args.out)} bytes")


def load_head(args, path):
    if args.raw_dir:
        fn = os.path.join(args.raw_dir, path.replace("/", "__") + ".head")
        if os.path.exists(fn):
            return open(fn, "rb").read()
    if not args.fetch:
        sys.exit(f"no header bytes for {path}: give --raw-dir or --fetch")
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{path}"
    n = 1 << 20
    while True:
        # read a growing prefix until the header parses: tensor data is never fetched past it
        b = subprocess.run(["curl", "-sSfL", "-r", f"0-{n - 1}", url], capture_output=True, check=True).stdout
        try:
            h = read_header(b)
            return b[:h["header_bytes"]]
        except EOFError:
            if len(b) < n:
                raise
            n *= 4


# --- writing stubs -----------------------------------------------------------------------------------------------

def gstr(s):
    b = s.encode("utf-8", "surrogateescape") if isinstance(s, str) else s
    return struct.pack("<Q", len(b)) + b


def scalar(t, v):
    if t == "bool":
        return struct.pack("<B", 1 if v else 0)
    return struct.pack(SC[t], v)


def kv_payload(t, v, strings):
    if t == "str":
        return gstr(strings[v["ref"]] if isinstance(v, dict) else v)
    if t != "arr":
        return scalar(t, v)
    et = v["type"]
    if "values" in v:
        vals = v["values"]
    elif v["synth"] == "tokens":
        vals = [f"<stub-{i}>" for i in range(v["n"])]
        for i, s in v["keep"]:
            vals[i] = s
    elif v["synth"] == "empty":
        vals = [""] * v["n"]
    else:
        vals = unrle(v["runs"])
    out = struct.pack("<IQ", GT_ID[et], len(vals))
    if et == "str":
        return out + b"".join(gstr(s) for s in vals)
    return out + b"".join(scalar(et, x) for x in vals)


def stub_bytes(f, doc):
    lay = doc["layouts"][f["layout"]]
    types = unrle(f["types"])
    alignment = 32
    for k, t, v in f["kv"]:
        if k == "general.alignment":
            alignment = v
    out = [b"GGUF", struct.pack("<IQQ", f["version"], len(lay), len(f["kv"]))]
    for k, t, v in f["kv"]:
        out.append(gstr(k) + struct.pack("<I", GT_ID[t]) + kv_payload(t, v, doc["strings"]))
    tinfo, off = [], 0
    for (name, dims), tt in zip(lay, types):
        tinfo.append(gstr(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) +
                     struct.pack("<IQ", tt, off))
        off = align(off + tensor_bytes(dims, tt), alignment)
    tinfo = b"".join(tinfo)
    head = b"".join(out) + tinfo
    return head + b"\0" * (align(len(head), alignment) - len(head)), tinfo


def write(args):
    doc = json.load(open(args.json, encoding="utf-8"))
    for f in doc["files"]:
        b, _ = stub_bytes(f, doc)
        fn = os.path.join(args.out_dir, *f["path"].split("/"))
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        with open(fn, "wb") as o:
            o.write(b)
    print(f"wrote {len(doc['files'])} stubs under {args.out_dir}")


def verify(args):
    doc = json.load(open(args.json, encoding="utf-8"))
    bad = 0
    for f in doc["files"]:
        _, tinfo = stub_bytes(f, doc)
        if sha256(tinfo) != f["tinfo_sha256"]:
            print(f"{f['path']}: tensor infos differ from the real header")
            bad += 1
    print(f"{len(doc['files']) - bad} of {len(doc['files'])} stubs carry the real tensor infos byte for byte")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model-json", required=True)
    b.add_argument("--raw-dir")
    b.add_argument("--fetch", action="store_true")
    b.add_argument("--out", default=DEFAULT_JSON)
    w = sub.add_parser("write")
    w.add_argument("--json", default=DEFAULT_JSON)
    w.add_argument("--out-dir", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--json", default=DEFAULT_JSON)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a)
    elif a.cmd == "write":
        write(a)
    else:
        sys.exit(verify(a))


if __name__ == "__main__":
    main()
