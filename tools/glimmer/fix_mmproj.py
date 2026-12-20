#!/usr/bin/env python3
"""tools/glimmer/fix_mmproj.py - a Muse Glimmer mmproj whose projector type is spelled the transformers way.

Muse Glimmer 1.5 mmproj packs converted with the transformers name write
    clip.vision.projector_type = "muse-glimmer-1.5"
while llama.cpp's mtmd (the pinned commit) knows the tower as "muse-glimmer" only and stops with
"load_hparams: unknown projector type: muse-glimmer-1.5".  This rewrites that one metadata string in a copy of the
file ("muse-glimmer-1.5" -> "muse-glimmer", the name llama.cpp's conversion writes): the header shrinks by 4 bytes, the
padding before the data section is recomputed by the alignment, and the tensor data is copied as it is (tensor offsets
are relative to the data start, so every tensor stays at its own bytes; nothing else changes).

    python tools/glimmer/fix_mmproj.py <mmproj.gguf> --check            what it would change (nothing is written)
    python tools/glimmer/fix_mmproj.py <mmproj.gguf> --out <fixed.gguf>  a fixed copy
    python tools/glimmer/fix_mmproj.py <mmproj.gguf> --in-place          the file rewritten (temp file then replace)
"""
from __future__ import annotations

import argparse
import os
import shutil
import struct
import sys
from pathlib import Path

OLD, NEW = "muse-glimmer-1.5", "muse-glimmer"
KEY = "clip.vision.projector_type"
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY = 8, 9


def _value_end(buf: bytes, at: int, t: int) -> int:
    if t in FIXED:
        return at + FIXED[t]
    if t == STRING:
        (n,) = struct.unpack_from("<Q", buf, at)
        return at + 8 + n
    if t == ARRAY:
        et, n = struct.unpack_from("<IQ", buf, at)
        at += 12
        if et in FIXED:
            return at + n * FIXED[et]
        for _ in range(n):
            at = _value_end(buf, at, et)
        return at
    raise ValueError(f"unknown GGUF value type {t}")


def scan(path: Path) -> dict:
    """Where `clip.vision.projector_type`'s string sits and where the header ends (data start alignment)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        buf = f.read(min(size, 16 << 20))          # (a header is well under this, even with the tokenizer)
    if buf[:4] != b"GGUF":
        raise ValueError(f"{path.name}: not a GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version != 3:
        raise ValueError(f"{path.name}: GGUF v{version}, this tool handles v3")
    at = 24
    out = {"version": version, "n_tensors": n_tensors, "n_kv": n_kv, "value": None, "len_pos": None, "val_end": None,
           "alignment": 32}
    for _ in range(n_kv):
        (kn,) = struct.unpack_from("<Q", buf, at)
        key = buf[at + 8:at + 8 + kn].decode("utf-8", "replace")
        at += 8 + kn
        (t,) = struct.unpack_from("<I", buf, at)
        at += 4
        vpos = at
        vend = _value_end(buf, at, t)
        if key == KEY and t == STRING:
            (vn,) = struct.unpack_from("<Q", buf, at)
            out.update(value=buf[at + 8:at + 8 + vn].decode("utf-8", "replace"), len_pos=at, val_end=vend)
        if key == "general.alignment" and t == 4:
            out["alignment"] = struct.unpack_from("<I", buf, at)[0]
        at = vend
    # the tensor infos: name, n_dims, dims, type, offset
    for _ in range(n_tensors):
        (nn,) = struct.unpack_from("<Q", buf, at)
        at += 8 + nn
        (nd,) = struct.unpack_from("<I", buf, at)
        at += 4 + 8 * nd + 4 + 8
    out["header_end"] = at
    return out


def _align(n: int, a: int) -> int:
    return -(-n // a) * a


def fix(src: Path, dst: Path) -> None:
    info = scan(src)
    if info["value"] is None:
        raise ValueError(f"{src.name}: no {KEY} in the header (is this a vision projector?)")
    if info["value"] != OLD:
        raise ValueError(f"{src.name}: {KEY} is {info['value']!r}, not {OLD!r}: nothing to fix")
    a = max(1, info["alignment"])
    with open(src, "rb") as f:
        head = f.read(info["header_end"])
        data_start_old = _align(info["header_end"], a)
        new_val = NEW.encode()
        new_head = head[:info["len_pos"]] + struct.pack("<Q", len(new_val)) + new_val + head[info["val_end"]:]
        data_start_new = _align(len(new_head), a)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "wb") as g:
            g.write(new_head)
            g.write(b"\0" * (data_start_new - len(new_head)))
            f.seek(data_start_old)
            shutil.copyfileobj(f, g, 16 << 20)
    # read it back: the new value and the tensor data on the right place
    back = scan(dst)
    if back["value"] != NEW:
        raise ValueError(f"{dst}: the rewritten header did not read back ({back['value']!r})")
    if _align(back["header_end"], a) != data_start_new or dst.stat().st_size != data_start_new + (src.stat().st_size - data_start_old):
        raise ValueError(f"{dst}: the rewritten file's layout does not match - do not use it")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--check", action="store_true", help="report what it would change; write nothing")
    ap.add_argument("--out", type=Path, help="write the fixed copy here")
    ap.add_argument("--in-place", action="store_true", help="replace the file (written beside it first, then moved over)")
    a = ap.parse_args()
    src = a.file
    if not src.is_file():
        print(f"{src}: no such file", file=sys.stderr)
        return 2
    info = scan(src)
    print(f"{src.name}: {KEY} = {info['value']!r}  (header {info['header_end']} bytes, data start "
          f"{_align(info['header_end'], max(1, info['alignment']))})")
    if info["value"] == NEW:
        print("already the name llama.cpp knows: nothing to do")
        return 0
    if info["value"] != OLD:
        print(f"not {OLD!r}: nothing this tool fixes", file=sys.stderr)
        return 2
    if a.check:
        print(f"would rename {OLD!r} -> {NEW!r} (the header shrinks by {len(OLD) - len(NEW)} bytes; data copied)"
              + (f" into {a.out}" if a.out else " --in-place" if a.in_place else ""))
        return 0
    if not a.out and not a.in_place:
        print("give --out <file> or --in-place (or --check)", file=sys.stderr)
        return 2
    if a.in_place:
        tmp = src.with_name(src.name + ".fix.tmp")
        try:
            fix(src, tmp)
            os.replace(tmp, src)
        finally:
            if tmp.exists():
                tmp.unlink()
        print(f"{src}: fixed in place")
        return 0
    fix(src, a.out)
    print(f"{a.out}: written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
