"""tools/qwen4_native_rows.py - mark a pack's native-served projections as QUANTIZED index rows.

The engine's decode resolves an S-form for every mixer projection BEFORE it consults `native_data`
(src/core/layer.cpp): the canonical native packs satisfy that because their index rows carry quantized
metadata even when the bytes are served from the GGUF.  A pack built from a BF16/UD model has float rows
instead, so `sform_of` refuses ("is not a quantized tensor") - even though NativeDense serves the weights.

This rewrites those rows to the metadata-only native form (kind 0, code_bits 8, group_elems 32) that
`src/kernels/cpu/iq_pack.py` writes for quantized tensors: the loader skips the bytes (NativeDense/head
serve them) and the S-form metadata is valid.  Run it on a pack that is started with --native and
--native-dense-gguf; without those the skipped tensors have no data.

**ORDER: run tools/qwen4_native_dense.py FIRST, this tool LAST.**  The rewrite zeroes these rows' dense.bin
offsets, so the float bytes they converted from are the only copy in the pack - running the dense tool after
this one leaves the pack with nothing to write (and a pack built from an already-quantized model must be
rebuilt from its GGUF instead).

Run: python tools/qwen4_native_rows.py --pack /path/to/qwen4-pack
"""
from __future__ import annotations

import argparse
import pathlib

# The suffixes src/core/native_dense.cpp's eligible() serves, plus the LM head (--native-head-gguf).
SUFFIXES = (".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
            ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
            ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight")


def is_native_served(name: str) -> bool:
    return name == "output.weight" or (name.startswith("blk.") and name.endswith(SUFFIXES))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    args = ap.parse_args()
    index = pathlib.Path(args.pack) / "index.txt"
    lines, changed = [], 0
    for line in index.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            lines.append(line)
            continue
        f = line.split()
        if is_native_served(f[0]) and f[2] != "0":
            # kind 0 = served natively (no bytes here); the S-form metadata is what the decode reads.
            f[2], f[3], f[4], f[5], f[6] = "0", "0", "0", "0", "0"
            f[9], f[10], f[11] = "8", "0", "32"
            f[14] = f[15] = f[16] = f[17] = f[18] = "0"
            changed += 1
        lines.append(" ".join(f))
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("%s: %d rows marked native/quantized" % (index, changed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
