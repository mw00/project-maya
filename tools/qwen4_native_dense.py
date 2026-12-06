"""tools/qwen4_native_dense.py - a Q8_0 "native dense" GGUF from a Strata pack, for the Qwen4-35B engine.

The engine's prompt path (src/prefill/prefill.cpp) needs `native_data` - GGUF blocks in a type its MMVQ
kernels can read - for the GDN/QSA/shared projections.  Unsloth's UD quants keep those matrices BF16,
which native MMVQ has no dequantizer for, and Qwen4's fused tensors (attn_qkv_gate) have no canonical name
in the model file at all.  This tool writes Q8_0 copies with the PACK's names (the split parts included),
so the engine can serve them with `--native-dense-gguf`.

The values are the pack's own BF16/F16/F32 tensors, quantized to Q8_0 per 32-element block - the same
row-block order native MMVQ uses (ne0 is contiguous and every ne0 here is a multiple of 32).

A pack built from a model whose dense projections are ALREADY quantized (a Q8_0 GGUF, e.g. unsloth's
UD-Q8_K_XL) keeps those rows "kind 0" in its index: the bytes are the model file's own, so the pack holds no
copy and this tool has nothing to convert.  The engine still needs the tensor in a file NativeDense reads,
because the fused names (`attn_qkv`, `attn_gate`, `ssm_beta`/`ssm_alpha`) have no canonical entry in the
model GGUF at all - without them the load stops at
"this pack holds the tensor only in its GGUF form (run with --native SHARD1)".
`--model-gguf` copies those rows byte-for-byte from the model file (no requantization: a Q8_0 block is
already what this file would hold), so one output serves both kinds of pack.

Run: python tools/qwen4_native_dense.py --pack /path/to/qwen4-model/pack-q8 \
                                          --out  /path/to/qwen4-model/native-dense-q8.gguf \
                                          [--model-gguf /path/to/model-Q8_0.gguf ...]
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402

add_gguf_py()
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q, GGUFWriter, quants  # noqa: E402

# The suffixes src/core/native_dense.cpp's eligible() accepts.  Everything else stays in the pack.
SUFFIXES = (".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
            ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
            ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight")
KINDS = {"4": "BF16", "5": "F16", "2": "F32"}   # tools/iq_pack.py's index kinds
# Types NativeDense reads, so a kind-0 row may be copied straight out of the model GGUF.  Q8_0 is the one a
# Q8 pack ships; the float types cover a full-precision model whose rows the packer left in place.
NATIVE_COPY = (Q.Q8_0, Q.F16, Q.BF16, Q.F32)


def to_f32(raw: bytes, kind: str) -> np.ndarray:
    if kind == "BF16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    if kind == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if kind == "F32":
        return np.frombuffer(raw, dtype=np.float32)
    raise ValueError("index kind %s is not a float form" % kind)



def fused_parent(name: str, meta: dict) -> tuple[str, int, int] | None:
    """The fused tensor a split row came from, and the row range that row occupies.

    tools/iq_pack.py splits three fused Qwen4 weights along ne1 (`create_merged`): attn_qkv_gate into
    attn_qkv + attn_gate, ssm_beta_alpha into ssm_beta + ssm_alpha, hc_*_down_inject into hc_*_down +
    hc_*_inject.  The model GGUF has no tensor under the split name, so a kind-0 row that is not in the
    file is served from its parent's rows - byte-aligned, because ne0 (the block axis) is untouched.
    @returns (parent name, first row, one past the last row), or None when the name is not a split part.
    """
    m = re.match(r"^(blk\.\d+\.)(.+)$", name)
    if m is None:
        return None
    prefix, suffix = m.group(1), m.group(2)

    def num(key: str, default: int) -> int:
        value = meta.get("qwen4exp." + key)
        if value is None:
            return default
        flat = np.asarray(value).reshape(-1)
        return int(flat[0]) if flat.size else default

    state = num("ssm.state_size", 128)
    value_dim = num("ssm.inner_size", state * num("ssm.time_step_rank", 48))
    if suffix in ("attn_qkv.weight", "attn_gate.weight"):
        qkv = 2 * state * num("ssm.group_count", 16) + value_dim
        return (prefix + "attn_qkv_gate.weight", 0, qkv) if suffix == "attn_qkv.weight" \
            else (prefix + "attn_qkv_gate.weight", qkv, qkv + value_dim)
    if suffix in ("ssm_beta.weight", "ssm_alpha.weight"):
        heads = value_dim // state
        return (prefix + "ssm_beta_alpha.weight", 0, heads) if suffix == "ssm_beta.weight" \
            else (prefix + "ssm_beta_alpha.weight", heads, 2 * heads)
    if suffix.startswith("hc_") and suffix.endswith(("_down.weight", "_inject.weight")):
        hc = num("hyper_connection.count", 4)
        low_rank = num("hyper_connection.low_rank", 320)
        stem = suffix[: -len("_down.weight")] if suffix.endswith("_down.weight") else suffix[: -len("_inject.weight")]
        return (prefix + stem + "_down_inject.weight", 0, low_rank) if suffix.endswith("_down.weight") \
            else (prefix + stem + "_down_inject.weight", low_rank, low_rank + hc)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-gguf", action="append", default=[], metavar="PATH",
                    help="the model GGUF the pack was built from: its already-quantized rows (index kind 0) are "
                         "copied byte for byte, so the fused and shared-expert projections NativeDense serves are "
                         "in this file too. Repeat for a sharded model.")
    args = ap.parse_args()
    pack = pathlib.Path(args.pack)
    dense = pack / "dense.bin"

    rows = []
    native_only: list[tuple[str, int, int]] = []
    for line in (pack / "index.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        f = line.split()
        name, kind = f[0], f[2]
        if not name.startswith("blk.") or not name.endswith(SUFFIXES):
            continue
        if kind not in KINDS:
            # kind 0: the model GGUF's own bytes serve this row.  It still has to be IN this file for
            # NativeDense to list it (the engine then skips the pack row), so --model-gguf copies it.
            native_only.append((name, int(f[7]), int(f[8])))
            continue
        src_off, src_bytes = int(f[3]), int(f[4])
        ne0, ne1 = int(f[7]), int(f[8])
        if ne1 <= 0 or ne0 % 32 != 0:
            print("%s: ne0 %d is not a multiple of 32; Q8_0 cannot hold this row" % (name, ne0))
            return 1
        rows.append((name, kind, src_off, src_bytes, ne0, ne1))

    if native_only and not args.model_gguf:
        # A pack from an already-quantized model keeps its dense rows kind 0; without --model-gguf this file
        # would be missing them, and the engine refuses the pack at load.  Writing a partial file would only
        # move the failure somewhere less obvious, so refuse here.
        print("%d rows are served from the model GGUF itself (index kind 0); pass --model-gguf to copy them "
              "into this file, or the engine refuses them at load" % len(native_only))
        return 1
    if not rows:
        print("no native-dense tensors found in %s" % pack)
        return 1

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(out), "qwen4exp", use_temp_file=False)
    w.add_uint32("qwen4exp.block_count", 40)
    w.add_uint32("qwen4exp.embedding_length", 2048)
    w.add_uint32("qwen4exp.expert_count", 256)
    w.add_uint32("qwen4exp.expert_used_count", 8)
    # the architecture guard checks these too (native_dense calls check_architecture on every shard)
    w.add_uint32("qwen4exp.attention.head_count", 16)
    w.add_uint32("qwen4exp.attention.head_count_kv", 2)

    n_bytes = 0
    if rows:
        fh = open(dense, "rb")
        try:
            for name, kind, src_off, src_bytes, ne0, ne1 in rows:
                fh.seek(src_off)
                raw = fh.read(src_bytes)
                if len(raw) != src_bytes:
                    print("%s: short read from dense.bin" % name)
                    return 1
                f = to_f32(raw, KINDS[kind])
                if f.size != ne0 * ne1:
                    print("%s: %d values, shape says %d" % (name, f.size, ne0 * ne1))
                    return 1
                q = quants.quantize(f, Q.Q8_0)
                # gguf-py's logical shape is row-major (ne0 last, contiguous); its byte shape is the Q8_0
                # block count per row.  The writer reverses the dims into the file, which is how the engine's
                # reader gets back [ne0, ne1].
                w.add_tensor(name, q, raw_shape=[ne1, ne0 // 32 * 34], raw_dtype=Q.Q8_0)
                n_bytes += q.nbytes
        finally:
            fh.close()

    copied = 0
    if native_only and args.model_gguf:
        by_name: dict[str, object] = {}
        for path in args.model_gguf:
            for tensor in gguf.GGUFReader(path).tensors:
                by_name.setdefault(tensor.name, tensor)
        meta = {}
        for path in args.model_gguf:
            reader = gguf.GGUFReader(path)
            meta = {key: field.parts[field.data[0]] if field.data else None
                    for key, field in reader.fields.items() if key.startswith("qwen4exp.")}
            break
        for name, ne0, ne1 in native_only:
            tensor = by_name.get(name)
            if tensor is None:
                # a split part of a fused weight: take its rows out of the parent, unchanged
                parent = fused_parent(name, meta)
                source = by_name.get(parent[0]) if parent is not None else None
                if parent is None or source is None:
                    print("%s: not in the model GGUF either; the engine will refuse this row" % name)
                    continue
                data = np.asarray(source.data)[parent[1]:parent[2]]
                w.add_tensor(name, data, raw_shape=list(data.shape), raw_dtype=source.tensor_type)
                n_bytes += data.nbytes
                copied += 1
                continue
            if tensor.tensor_type not in NATIVE_COPY:
                print("%s: %s is not a type NativeDense reads; leaving it out" % (name, tensor.tensor_type.name))
                continue
            data = np.asarray(tensor.data)
            # the row is already in the model's own quantized form: copy the blocks, never requantize
            if ne1 > 0 and tensor.tensor_type == Q.Q8_0 and list(data.shape) != [ne1, ne0 // 32 * 34]:
                print("%s: the model's blocks are %s, the index says [%d, %d]" % (name, list(data.shape), ne0, ne1))
                return 1
            w.add_tensor(name, data, raw_shape=list(data.shape), raw_dtype=tensor.tensor_type)
            n_bytes += data.nbytes
            copied += 1
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("%s: %d tensors, %.2f GiB (%d converted to Q8_0, %d copied from the model GGUF)"
          % (out, len(rows) + copied, n_bytes / 2**30, len(rows), copied))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
