#!/usr/bin/env python3
"""Generate .bin/.f32 fixtures for iq_parity: per-type quantized rows + gguf-py float32 reference.

    python3 tools/iq_parity_fixture.py --out logs/iq_fixture [--types Q4_K,Q5_K,...]

Each type gets <name>.bin (3-int header: type, rows, cols; then raw quantized bytes)
and <name>.f32 (rows*cols float32 reference from gguf-py dequantization).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from iq_fixture import gguf, T, GGML_QUANT_SIZES, tensor_bytes  # noqa: E402

# Columns per type for iq_parity (must be a multiple of the type's block size).
# Only types supported by iq_fixture.py's tensor_bytes (CONSTRUCTED or QUANTIZED).
TYPE_COLS = {
    "IQ2_XXS": 256, "IQ2_XS": 256, "IQ2_S": 256,
    "IQ3_XXS": 256, "IQ3_S": 256,
    "IQ4_NL": 256, "IQ4_XS": 256,
    "Q3_K": 256, "Q5_1": 256, "Q8_0": 256,
    "Q4_K": 256, "Q5_K": 256, "Q6_K": 256,
    "Q4_0": 256, "Q4_1": 256, "BF16": 256,
}

DEFAULT_TYPES = list(TYPE_COLS.keys())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--types", default=",".join(DEFAULT_TYPES))
    ap.add_argument("--rows", type=int, default=16, help="rows per type")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    types = [t.strip().upper() for t in a.types.split(",") if t.strip()]
    for t in types:
        if t not in TYPE_COLS:
            raise SystemExit(f"iq_parity_fixture: no geometry for {t}")

    for t in types:
        qtype = T[t]
        blk, _ = GGML_QUANT_SIZES[qtype]
        cols = TYPE_COLS[t]
        if cols % blk:
            raise SystemExit(f"iq_parity_fixture: {t} needs cols a multiple of {blk}, not {cols}")
        rows = a.rows
        if rows <= 0:
            raise SystemExit("iq_parity_fixture: --rows must be positive")
        rng = np.random.default_rng([a.seed, T[t]])
        raw = tensor_bytes(rng, t, rows, cols)
        # raw is (rows, row_bytes) uint8; flatten to contiguous bytes
        raw = np.ascontiguousarray(raw).tobytes()
        # gguf-py reference: dequantize to float32
        q = np.frombuffer(raw, dtype=np.uint8).reshape(rows, -1)
        ref = gguf.quants.dequantize(q, qtype).astype(np.float32)
        # .bin: 3-int header (type, rows, cols) + raw bytes
        hdr = np.array([int(qtype), rows, cols], dtype=np.int32)
        bin_path = a.out / f"{t}.bin"
        with open(bin_path, "wb") as f:
            f.write(hdr.tobytes())
            f.write(raw)
        # .f32: float32 reference
        f32_path = a.out / f"{t}.f32"
        ref.tofile(f32_path)
        print(f"  {t}: {rows} x {cols} ({len(raw)} bytes quantized)")

    print(f"iq_parity_fixture: wrote {len(types)} types to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
