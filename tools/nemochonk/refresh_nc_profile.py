#!/usr/bin/env python3
"""Refresh NemoChonk NCEPROF1 expert profiles from independent before/after snapshots.

Port of tools/refresh_ds4_profile.py (docs/DS4_PROFILE_REFRESH.md) for NemoChonk's
NCEPROF1 binary format (8-byte magic "NCEPROF1", u32 n_layer, u32 n_exp, u32 has_mtp,
followed by (n_layer + has_mtp) * n_exp little-endian uint64 hit counts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

MAGIC = b"NCEPROF1"
HEADER_FMT = "<8sIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAX_U64 = 2**64 - 1


def read_nceprof(path: Path) -> tuple[int, int, int, list[int]]:
    data = path.read_bytes()
    if len(data) < HEADER_SIZE:
        raise ValueError(f"{path}: truncated NCEPROF1 header ({len(data)} bytes)")
    magic, n_layer, n_exp, has_mtp = struct.unpack_from(HEADER_FMT, data, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}, expected {MAGIC!r}")
    total_rows = n_layer + (1 if has_mtp else 0)
    expected = HEADER_SIZE + total_rows * n_exp * 8
    if len(data) != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {len(data)}")
    counts = list(struct.unpack_from(f"<{total_rows * n_exp}Q", data, HEADER_SIZE))
    return n_layer, n_exp, has_mtp, counts


def refresh_counts(historical: list[int], pairs: list[tuple[list[int], list[int]]],
                   n_exp: int, recent_weight: float) -> tuple[list[int], list[int]]:
    if not math.isfinite(recent_weight) or not 0.0 < recent_weight <= 1.0:
        raise ValueError("recent_weight must be finite and in (0, 1]")
    if not pairs:
        raise ValueError("at least one independent before/after pair is required")
    recent = [0] * len(historical)
    for before, after in pairs:
        if len(before) != len(historical) or len(after) != len(historical):
            raise ValueError("snapshot geometry differs")
        for i, (b, a) in enumerate(zip(before, after)):
            if a < b:
                raise ValueError(f"counter decreased at index {i}; reset or overflow is unsupported")
            recent[i] += a - b
    result: list[int] = []
    for start in range(0, len(historical), n_exp):
        old = historical[start:start + n_exp]
        new = recent[start:start + n_exp]
        total, old_total = sum(new), sum(old)
        if not total:
            # Preserve unobserved layers (e.g. non-MoE / dense layers) unchanged.
            result.extend(old)
            continue
        scale = total * ((1.0 - recent_weight) / recent_weight)
        for h, n in zip(old, new):
            val = int(round(n + (h / old_total * scale if old_total else 0.0)))
            if not 0 <= val <= MAX_U64:
                raise ValueError("blended count exceeds uint64")
            result.append(val)
    return result, recent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--historical", type=Path, required=True)
    ap.add_argument("--pair", nargs=2, type=Path, action="append", required=True,
                    metavar=("BEFORE", "AFTER"))
    ap.add_argument("--recent-weight", type=float, default=0.8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    receipt = Path(str(args.out) + ".json")
    try:
        if args.out.exists() or receipt.exists():
            raise ValueError("output or receipt already exists; choose a fresh output path")
        n_layer, n_exp, has_mtp, hist = read_nceprof(args.historical)
        pairs: list[tuple[list[int], list[int]]] = []
        input_paths = [args.historical]
        for bp, ap_path in args.pair:
            nl1, ne1, hm1, bc = read_nceprof(bp)
            nl2, ne2, hm2, ac = read_nceprof(ap_path)
            if (nl1, ne1, hm1) != (n_layer, n_exp, has_mtp) or (nl2, ne2, hm2) != (n_layer, n_exp, has_mtp):
                raise ValueError("snapshot geometry does not match historical profile")
            pairs.append((bc, ac))
            input_paths.extend([bp, ap_path])
        blended, recent = refresh_counts(hist, pairs, n_exp, args.recent_weight)
        blob = struct.pack(HEADER_FMT, MAGIC, n_layer, n_exp, has_mtp) + struct.pack(f"<{len(blended)}Q", *blended)
        proof = {
            "format": "NCEPROF1",
            "n_layer": n_layer,
            "n_exp": n_exp,
            "has_mtp": bool(has_mtp),
            "recent_weight": args.recent_weight,
            "historical_total": sum(hist),
            "recent_total": sum(recent),
            "output_total": sum(blended),
            "inputs": [
                {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                for p in input_paths
            ],
            "output_sha256": hashlib.sha256(blob).hexdigest(),
        }
        with args.out.open("xb") as f:
            f.write(blob)
        with receipt.open("x") as f:
            json.dump(proof, f, indent=2)
            f.write("\n")
    except (ValueError, OSError) as e:
        ap.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
