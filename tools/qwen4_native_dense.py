"""tools/qwen4_native_dense.py - a Q8_0 "native dense" GGUF from a Strata pack, for the Qwen4-35B engine.

The engine's prompt path (src/prefill/prefill.cpp) needs `native_data` - GGUF blocks in a type its MMVQ
kernels can read - for the GDN/QSA/shared projections.  Unsloth's UD quants keep those matrices BF16,
which native MMVQ has no dequantizer for, and Qwen4's fused tensors (attn_qkv_gate) have no canonical name
in the model file at all.  This tool writes Q8_0 copies with the PACK's names (the split parts included),
so the engine can serve them with `--native-dense-gguf`.

The values are the pack's own BF16/F16/F32 tensors, quantized to Q8_0 per 32-element block - the same
row-block order native MMVQ uses (ne0 is contiguous and every ne0 here is a multiple of 32).

Run: python tools/qwen4_native_dense.py --pack /path/to/qwen4-model/pack-q8 \
                                          --out  /path/to/qwen4-model/native-dense-q8.gguf
"""
from __future__ import annotations

import argparse
import pathlib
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


def to_f32(raw: bytes, kind: str) -> np.ndarray:
    if kind == "BF16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    if kind == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if kind == "F32":
        return np.frombuffer(raw, dtype=np.float32)
    raise ValueError("index kind %s is not a float form" % kind)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pack = pathlib.Path(args.pack)
    dense = pack / "dense.bin"

    rows = []
    for line in (pack / "index.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        f = line.split()
        name, kind = f[0], f[2]
        if not name.startswith("blk.") or not name.endswith(SUFFIXES):
            continue
        if kind not in KINDS:
            # kind 0: the tensor is served natively from the model GGUF itself; nothing to write here.
            continue
        src_off, src_bytes = int(f[3]), int(f[4])
        ne0, ne1 = int(f[7]), int(f[8])
        if ne1 <= 0 or ne0 % 32 != 0:
            print("%s: ne0 %d is not a multiple of 32; Q8_0 cannot hold this row" % (name, ne0))
            return 1
        rows.append((name, kind, src_off, src_bytes, ne0, ne1))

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

    fh = open(dense, "rb")
    n_bytes = 0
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
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("%s: %d tensors, %.2f GiB (Q8_0)" % (out, len(rows), n_bytes / 2**30))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
