#!/usr/bin/env python3
"""Repack EXL3 routed experts from exl3.txt into 4K-aligned flat or intra-expert striped store file(s).

Modes:
  --mode flat   (default): whole expert in canonical [gate|up|down] layout, 4K-aligned, striped across --out by e % N.
  --mode stripe          : splits every expert across 2 --out files ([0, split) on out[0], [split, blob) on out[1],
                           both 4K-aligned, controlled by --split-ratio, default 0.50) and emits `es` lines in exl3.txt
                           so even single-expert misses read both NVMe drives concurrently.

Preserves all original safetensors untouched (still referenced by `mat` lines in exl3.txt).
Verifies byte-for-byte parity via streaming BLAKE2b digests before atomically promoting store files and exl3.txt
with rollback protection on in-place `--force` updates.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple


def parse_k2(tok: str) -> int:
    if "." in tok:
        a, b = tok.split(".", 1)
        if b != "5":
            raise ValueError(f"Unsupported fractional K: {tok}")
        return int(a) * 2 + 1
    return int(tok) * 2


def piece_bytes(k: int, n: int, k2: int, j: int) -> int:
    if j == 0:
        return k * n * k2 // 16
    return 2 * (k if j == 1 else n)


def parse_exl3_txt(path: Path):
    header_comments: List[str] = []
    files: List[str] = []
    mat_lines: List[str] = []
    layers: Dict[int, dict] = {}
    experts: List[Tuple[int, int, str, object]] = []

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("#"):
                header_comments.append(line)
                continue
            parts = line.split()
            kind = parts[0]
            if kind == "file":
                if len(parts) < 3:
                    raise ValueError(f"Bad file line: {line}")
                idx = int(parts[1])
                if idx != len(files):
                    raise ValueError(f"Non-sequential file index in line: {line}")
                rest = line.split(None, 2)[2].rstrip(" \t\r")
                files.append(rest)
            elif kind == "mat":
                if len(parts) < 3:
                    raise ValueError(f"Bad mat line: {line}")
                mat_lines.append(line)
            elif kind == "layer":
                if len(parts) < 12:
                    raise ValueError(f"Bad layer line: {line}")
                il = int(parts[1])
                cb = int(parts[2])
                k2 = [parse_k2(parts[3]), parse_k2(parts[4]), parse_k2(parts[5])]
                k_g, n_g = int(parts[6]), int(parts[7])
                k_d, n_d = int(parts[8]), int(parts[9])
                gu_b, dn_b = int(parts[10]), int(parts[11])
                ks = [k_g, k_g, k_d]
                ns = [n_g, n_g, n_d]
                sizes = [[piece_bytes(ks[r], ns[r], k2[r], j) for j in range(3)] for r in range(3)]
                if sum(sizes[0]) != gu_b or sum(sizes[1]) != gu_b or sum(sizes[2]) != dn_b:
                    raise ValueError(f"Layer {il} piece sizes disagree with gu/dn bytes")
                layers[il] = {
                    "line": line,
                    "cb": cb,
                    "k2": k2,
                    "k": ks,
                    "n": ns,
                    "sizes": sizes,
                    "blob": gu_b * 2 + dn_b,
                }
            elif kind == "e":
                if len(parts) != 3 + 18:
                    raise ValueError(f"Bad expert line: {line}")
                il = int(parts[1])
                e = int(parts[2])
                pieces = [(int(parts[3 + 2 * j]), int(parts[4 + 2 * j])) for j in range(9)]
                experts.append((il, e, "e", pieces))
            elif kind == "es":
                if len(parts) != 8:
                    raise ValueError(f"Bad striped expert line: {line}")
                il = int(parts[1])
                e = int(parts[2])
                experts.append((il, e, "es", (int(parts[3]), int(parts[4]), int(parts[5]), int(parts[6]), int(parts[7]))))
            else:
                raise ValueError(f"Unknown exl3.txt record: {line}")
    return header_comments, files, mat_lines, layers, experts


def compact_mat_files(orig_files: List[str], mat_lines: List[str]) -> Tuple[List[str], List[str]]:
    """Keep only source files referenced by `mat` lines and remap `mat` file indices."""
    used = sorted({int(ml.split()[2]) for ml in mat_lines})
    if not used:
        return [], []
    for old_i in used:
        if old_i < 0 or old_i >= len(orig_files):
            raise ValueError(f"mat file index out of range: {old_i}")
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(used)}
    kept_files = [orig_files[old_i] for old_i in used]
    remapped_mats: List[str] = []
    for ml in mat_lines:
        parts = ml.split()
        parts[2] = str(old_to_new[int(parts[2])])
        remapped_mats.append(" ".join(parts))
    return kept_files, remapped_mats


def resolve_shard(model_dir: Path, fn: str) -> Path:
    p = Path(fn)
    return p if p.is_absolute() else (model_dir / p)


def main() -> int:
    ap = argparse.ArgumentParser(description="Repack EXL3 experts into 4K-aligned flat or intra-expert striped store")
    ap.add_argument("--pack-dir", required=True, help="Pack directory containing exl3.txt")
    ap.add_argument("--source", default=None, help="Source exl3.txt (defaults to exl3.txt.orig if present else exl3.txt)")
    ap.add_argument("--out", nargs="+", required=True, help="Output store file paths (e.g. store_0.bin store_1.bin)")
    ap.add_argument("--mode", choices=["flat", "stripe"], default="flat", help="Store layout: flat (per-expert) or stripe (intra-expert 2-disk split)")
    ap.add_argument("--split-ratio", type=float, default=0.50, help="Fraction of each expert placed on out[0] in stripe mode (default: 0.50)")
    ap.add_argument("--align", type=int, default=4096, help="Expert/stripe start alignment in bytes (default: 4096)")
    ap.add_argument("--skip-verify", action="store_true", help="Skip read-back hash verification (not recommended)")
    ap.add_argument("--force", action="store_true", help="Allow overwriting store files currently referenced by active exl3.txt")
    args = ap.parse_args()

    if args.align <= 0 or (args.align & (args.align - 1)) != 0:
        raise ValueError("--align must be a power of two")
    if args.mode == "stripe":
        if len(args.out) != 2:
            raise ValueError("--mode stripe requires exactly 2 --out files")
        if args.align < 4096:
            raise ValueError("--mode stripe requires --align >= 4096 (4K-aligned direct I/O required by exl3_table)")
        if not (0.1 <= args.split_ratio <= 0.9):
            raise ValueError("--split-ratio must be in [0.1, 0.9]")

    pack_dir = Path(args.pack_dir).resolve()
    model_dir = pack_dir.parent
    exl3_path = pack_dir / "exl3.txt"
    orig_backup = pack_dir / "exl3.txt.orig"
    src_path = Path(args.source).resolve() if args.source else (orig_backup if orig_backup.exists() else exl3_path)

    if not src_path.exists():
        print(f"ERROR: source exl3 table not found: {src_path}", file=sys.stderr)
        return 1

    out_paths = [Path(p).resolve() for p in args.out]
    if len({os.path.normcase(str(p)) for p in out_paths}) != len(out_paths):
        raise ValueError("--out paths must be distinct (case-insensitive)")

    if not args.force and exl3_path.exists():
        _, active_files, _, _, _ = parse_exl3_txt(exl3_path)
        active_norm = {os.path.normcase(str(resolve_shard(model_dir, fn).resolve())) for fn in active_files}
        conflicts = [p for p in out_paths if os.path.normcase(str(p)) in active_norm]
        if conflicts:
            print(
                "ERROR: --out path(s) currently referenced by active exl3.txt "
                f"(pass --force to overwrite in place): {', '.join(str(p) for p in conflicts)}",
                file=sys.stderr,
            )
            return 2

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)

    print(f"Reading source table: {src_path} (mode={args.mode})")
    header_comments, orig_files, mat_lines, layers, experts = parse_exl3_txt(src_path)
    kept_files, remapped_mat_lines = compact_mat_files(orig_files, mat_lines)
    print(f"Parsed {len(orig_files)} source files ({len(kept_files)} kept for mat), {len(mat_lines)} matrices, {len(layers)} layers, {len(experts)} experts")

    experts.sort(key=lambda x: (x[0], x[1]))

    src_fhs: Dict[int, object] = {}

    def get_src_fh(fi: int):
        if fi < 0 or fi >= len(orig_files):
            raise ValueError(f"Source file index out of range: {fi}")
        fh = src_fhs.get(fi)
        if fh is None:
            sp = resolve_shard(model_dir, orig_files[fi])
            fh = sp.open("rb", buffering=4 * 1024 * 1024)
            src_fhs[fi] = fh
        return fh

    def read_expert_blob(il: int, e: int, kind: str, payload) -> bytes:
        L = layers[il]
        blob_len = L["blob"]
        if kind == "e":
            sizes_flat = [L["sizes"][r][j] for r in range(3) for j in range(3)]
            chunks = []
            for p_i in range(9):
                src_fi, src_off = payload[p_i]
                if src_off < 0:
                    raise ValueError(f"Negative offset for layer {il} expert {e} piece {p_i}")
                plen = sizes_flat[p_i]
                fh_in = get_src_fh(src_fi)
                fh_in.seek(src_off)
                data = fh_in.read(plen)
                if len(data) != plen:
                    raise IOError(f"Short read for layer {il} expert {e} piece {p_i}: got {len(data)}/{plen}")
                chunks.append(data)
            return b"".join(chunks)
        f0, off0, f1, off1, sp = payload
        if sp <= 0 or sp >= blob_len or off0 < 0 or off1 < 0:
            raise ValueError(f"Invalid source es record for layer {il} expert {e}: {payload}")
        fh0 = get_src_fh(f0)
        fh0.seek(off0)
        d0 = fh0.read(sp)
        fh1 = get_src_fh(f1)
        fh1.seek(off1)
        d1 = fh1.read(blob_len - sp)
        if len(d0) != sp or len(d1) != blob_len - sp:
            raise IOError(f"Short striped read for layer {il} expert {e}")
        return d0 + d1

    tmp_paths = [p.with_suffix(p.suffix + ".tmp") for p in out_paths]
    bak_paths = [p.with_suffix(p.suffix + ".bak") for p in out_paths]
    tmp_exl3 = exl3_path.with_suffix(".txt.tmp")
    out_fhs: List[object] = []
    ver_fhs: List[object] = []
    staged_baks: List[Tuple[Path, Path]] = []
    promoted_finals: List[Path] = []
    out_pos = [0] * len(out_paths)
    base_file_idx = len(kept_files)

    expected_hashes: Dict[Tuple[int, int], bytes] = {}
    flat_records: List[Tuple[int, int, int, int, List[int]]] = []
    stripe_records: List[Tuple[int, int, int, int, int, int, int]] = []
    total_bytes = sum(layers[il]["blob"] for il, _, _, _ in experts)
    written_bytes = 0
    t0 = time.monotonic()
    last_log = t0

    def close_all() -> None:
        for d in (list(src_fhs.values()), list(out_fhs), list(ver_fhs)):
            for fh in d:
                try:
                    fh.close()
                except OSError:
                    pass
        src_fhs.clear()
        out_fhs.clear()
        ver_fhs.clear()

    try:
        for p in tmp_paths:
            out_fhs.append(p.open("wb", buffering=8 * 1024 * 1024))
        for idx_e, (il, e, kind, payload) in enumerate(experts):
            L = layers[il]
            blob_len = L["blob"]
            buf = read_expert_blob(il, e, kind, payload)
            assert len(buf) == blob_len
            expected_hashes[(il, e)] = hashlib.blake2b(buf, digest_size=16).digest()

            if args.mode == "stripe":
                max_sp = ((blob_len - args.align) // args.align) * args.align
                if max_sp < args.align:
                    raise ValueError(f"Blob too small to stripe with align={args.align}: {blob_len}")
                sp = int(round(blob_len * args.split_ratio / args.align)) * args.align
                sp = max(args.align, min(max_sp, sp))
                tl = blob_len - sp

                p0 = out_pos[0]
                pad0 = (-p0) & (args.align - 1)
                if pad0:
                    out_fhs[0].write(b"\x00" * pad0)
                    p0 += pad0
                out_fhs[0].write(buf[:sp])
                out_pos[0] = p0 + sp

                p1 = out_pos[1]
                pad1 = (-p1) & (args.align - 1)
                if pad1:
                    out_fhs[1].write(b"\x00" * pad1)
                    p1 += pad1
                out_fhs[1].write(buf[sp:])
                out_pos[1] = p1 + tl

                stripe_records.append((il, e, base_file_idx + 0, p0, base_file_idx + 1, p1, sp))
            else:
                sizes_flat = [L["sizes"][r][j] for r in range(3) for j in range(3)]
                stripe = e % len(out_paths)
                fh_out = out_fhs[stripe]
                pos = out_pos[stripe]
                pad = (-pos) & (args.align - 1)
                if pad:
                    fh_out.write(b"\x00" * pad)
                    pos += pad
                base_off = pos
                fh_out.write(buf)
                piece_offs: List[int] = []
                cur = base_off
                for plen in sizes_flat:
                    piece_offs.append(cur)
                    cur += plen
                out_pos[stripe] = cur
                flat_records.append((il, e, base_file_idx + stripe, base_off, piece_offs))

            written_bytes += blob_len
            now = time.monotonic()
            if now - last_log >= 5.0 or idx_e + 1 == len(experts):
                dt = max(1e-6, now - t0)
                pct = 100.0 * written_bytes / max(1, total_bytes)
                mb_s = written_bytes / (1024 * 1024) / dt
                print(f"  Repack: {idx_e + 1}/{len(experts)} experts ({pct:.1f}%), {written_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB, {mb_s:.0f} MB/s", flush=True)
                last_log = now

        for s_i, fh_out in enumerate(out_fhs):
            pad = (-out_pos[s_i]) & (args.align - 1)
            if pad:
                fh_out.write(b"\x00" * pad)
                out_pos[s_i] += pad
            fh_out.flush()
            os.fsync(fh_out.fileno())
        close_all()

        if not args.skip_verify:
            print("Verifying byte-for-byte parity against source digests...", flush=True)
            tv0 = time.monotonic()
            for p in tmp_paths:
                ver_fhs.append(p.open("rb", buffering=8 * 1024 * 1024))
            verified_bytes = 0
            last_log = tv0
            total_rec = len(stripe_records) if args.mode == "stripe" else len(flat_records)
            if args.mode == "stripe":
                for idx_e, (il, e, _f0, off0, _f1, off1, sp) in enumerate(stripe_records):
                    blob_len = layers[il]["blob"]
                    ver_fhs[0].seek(off0)
                    b0 = ver_fhs[0].read(sp)
                    ver_fhs[1].seek(off1)
                    b1 = ver_fhs[1].read(blob_len - sp)
                    if len(b0) != sp or len(b1) != blob_len - sp:
                        raise IOError(f"Verify short read for layer {il} expert {e}")
                    h = hashlib.blake2b(digest_size=16)
                    h.update(b0)
                    h.update(b1)
                    if h.digest() != expected_hashes[(il, e)]:
                        raise ValueError(f"HASH MISMATCH for striped layer {il} expert {e}")
                    verified_bytes += blob_len
                    now = time.monotonic()
                    if now - last_log >= 5.0 or idx_e + 1 == total_rec:
                        dt = max(1e-6, now - tv0)
                        mb_s = verified_bytes / (1024 * 1024) / dt
                        print(f"  Verify: {idx_e + 1}/{total_rec} experts OK ({mb_s:.0f} MB/s)", flush=True)
                        last_log = now
            else:
                for idx_e, (il, e, fi, base_off, _piece_offs) in enumerate(flat_records):
                    stripe = fi - base_file_idx
                    blob_len = layers[il]["blob"]
                    fh = ver_fhs[stripe]
                    fh.seek(base_off)
                    buf = fh.read(blob_len)
                    if len(buf) != blob_len:
                        raise IOError(f"Verify short read for layer {il} expert {e}: got {len(buf)}/{blob_len}")
                    if hashlib.blake2b(buf, digest_size=16).digest() != expected_hashes[(il, e)]:
                        raise ValueError(f"HASH MISMATCH for layer {il} expert {e}")
                    verified_bytes += blob_len
                    now = time.monotonic()
                    if now - last_log >= 5.0 or idx_e + 1 == total_rec:
                        dt = max(1e-6, now - tv0)
                        mb_s = verified_bytes / (1024 * 1024) / dt
                        print(f"  Verify: {idx_e + 1}/{total_rec} experts OK ({mb_s:.0f} MB/s)", flush=True)
                        last_log = now
            close_all()

        # Write backup and exl3.txt.tmp before touching existing store files to prevent torn promotion.
        if not orig_backup.exists() and exl3_path.exists():
            shutil.copy2(exl3_path, orig_backup)
            print(f"Backed up original table: {orig_backup}")

        with tmp_exl3.open("w", encoding="utf-8", newline="\n") as out:
            for c in header_comments:
                out.write(c + "\n")
            out.write(f"# repacked {args.mode} 4K-aligned experts by tools/exl3_repack_store.py\n")
            for i, fn in enumerate(kept_files):
                out.write(f"file {i} {fn}\n")
            for s_i, final_p in enumerate(out_paths):
                out.write(f"file {base_file_idx + s_i} {final_p.as_posix()}\n")
            for ml in remapped_mat_lines:
                out.write(ml + "\n")
            for il in sorted(layers.keys()):
                out.write(layers[il]["line"] + "\n")
            if args.mode == "stripe":
                for il, e, f0, off0, f1, off1, sp in stripe_records:
                    out.write(f"es {il} {e} {f0} {off0} {f1} {off1} {sp}\n")
            else:
                for il, e, fi, _base_off, piece_offs in flat_records:
                    parts_str = " ".join(f"{fi} {off}" for off in piece_offs)
                    out.write(f"e {il} {e} {parts_str}\n")
            out.flush()
            os.fsync(out.fileno())

        # Stage existing targets to .bak (same-volume rename) so any mid-promotion failure rolls back safely
        for final_p, bak_p in zip(out_paths, bak_paths):
            if final_p.exists():
                os.replace(final_p, bak_p)
                staged_baks.append((final_p, bak_p))

        for tmp_p, final_p in zip(tmp_paths, out_paths):
            os.replace(tmp_p, final_p)
            promoted_finals.append(final_p)
            print(f"Wrote {args.mode} store: {final_p} ({final_p.stat().st_size / 1e9:.2f} GB)")

        os.replace(tmp_exl3, exl3_path)

        # Commit complete: disarm rollback before cleaning up .bak files
        bak_cleanup = list(staged_baks)
        staged_baks.clear()
        promoted_finals.clear()
        for _final_p, bak_p in bak_cleanup:
            try:
                bak_p.unlink(missing_ok=True)
            except OSError:
                pass
    except BaseException:
        close_all()
        # Roll back any partially promoted targets from .bak before cleaning up .tmp
        for final_p in promoted_finals:
            try:
                final_p.unlink(missing_ok=True)
            except OSError:
                pass
        for final_p, bak_p in staged_baks:
            try:
                if bak_p.exists():
                    os.replace(bak_p, final_p)
            except OSError:
                pass
        for p in tmp_paths + [tmp_exl3]:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    print(f"Updated {exl3_path} successfully ({len(experts)} experts in {args.mode} mode across {len(out_paths)} store files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
