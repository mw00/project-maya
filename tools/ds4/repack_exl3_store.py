"""tools/ds4/repack_exl3_store.py - repack a maya-ds4 EXL3 pack's routed experts into a 4K-aligned flat or 2-part striped store.

    python tools/ds4/repack_exl3_store.py --pack <model>/maya-ds4 --out /nvme0/ds4_exl3_0.bin /nvme1/ds4_exl3_1.bin

Each trunk layer's routed experts are packed into the engine's canonical 256-byte-aligned layout
(w1/w3/w2 trellis, suh, svh), padded to a 4096-byte boundary, and written either to one flat file
or split 50/50 at a 4096-byte boundary across two files (intra-expert 2-part stripe).
Writes <pack>/exl3-store.txt on success.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import random
import sys
import time

ALIGN_BLOB = 256
ALIGN_IO = 4096
PARTS = ("w1", "w3", "w2")
PIECES = ("trellis", "suh", "svh")


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def load_pack(pack_dir: pathlib.Path):
    kv = {}
    for line in (pack_dir / "ds4.txt").read_text(encoding="utf-8").splitlines():
        sp = line.find(" ")
        if sp > 0:
            kv[line[:sp]] = line[sp + 1:]
    if kv.get("format") == "gguf":
        raise SystemExit(f"{pack_dir}: GGUF pack (repack_exl3_store.py is for EXL3 packs)")
    model_dir = pathlib.Path(kv["model_dir"])
    nl = int(kv["num_hidden_layers"])
    ne = int(kv["n_routed_experts"])

    files: list[str] = []
    tensors: dict[str, tuple[str, int, int, int, tuple[int, ...]]] = {}
    with (pack_dir / "tensors.txt").open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("file "):
                _, idx_s, name = line.strip().split(" ", 2)
                idx = int(idx_s)
                if len(files) <= idx:
                    files.extend([""] * (idx + 1 - len(files)))
                files[idx] = name
            elif line.startswith("t "):
                toks = line.strip().split()
                name, dt, fi, off, nb = toks[1], toks[2], int(toks[3]), int(toks[4]), int(toks[5])
                if ".ffn.experts." not in name or not name.startswith("layers."):
                    continue
                shape = tuple(int(x) for x in toks[6:])
                tensors[name] = (dt, fi, off, nb, shape)
    return model_dir, nl, ne, files, tensors


def plan_layers(nl: int, ne: int, tensors: dict, dual: bool):
    layers = []
    off0 = 0
    off1 = 0
    for il in range(nl):
        k2_ref = None
        pb_ref = None
        exp_src = []
        for e in range(ne):
            k2 = []
            pb = []
            srcs = []
            for r_name in PARTS:
                row_pb = []
                row_src = []
                for q_name in PIECES:
                    key = f"layers.{il}.ffn.experts.{e}.{r_name}.{q_name}"
                    entry = tensors.get(key)
                    if entry is None:
                        raise SystemExit(f"missing tensor {key}")
                    dt, fi, off, nb, shape = entry
                    if q_name == "trellis":
                        if len(shape) != 3 or shape[2] % 8 != 0:
                            raise SystemExit(f"{key}: invalid trellis shape {shape}")
                        k2.append(shape[2] // 8)
                    row_pb.append(nb)
                    row_src.append((fi, off, nb))
                pb.append(tuple(row_pb))
                srcs.append(tuple(row_src))
            k2_t = tuple(k2)
            pb_t = tuple(pb)
            if k2_ref is None:
                k2_ref, pb_ref = k2_t, pb_t
            elif k2_t != k2_ref or pb_t != pb_ref:
                raise SystemExit(f"layer {il} expert {e}: mixed per-expert EXL3 layout is not supported by flat store")
            exp_src.append(srcs)

        trellis, suh, svh = [], [], []
        cur = 0
        for r in range(3):
            trellis.append(cur)
            cur += align_up(pb_ref[r][0], ALIGN_BLOB)
            suh.append(cur)
            cur += align_up(pb_ref[r][1], ALIGN_BLOB)
            svh.append(cur)
            cur += align_up(pb_ref[r][2], ALIGN_BLOB)
        blob_bytes = cur
        padded_bytes = align_up(blob_bytes, ALIGN_IO)
        if dual:
            split_bytes = align_up(padded_bytes // 2, ALIGN_IO)
            if split_bytes <= 0 or split_bytes >= padded_bytes:
                raise SystemExit(f"layer {il}: padded_bytes {padded_bytes} too small to split at 4K")
            rem_bytes = padded_bytes - split_bytes
        else:
            split_bytes = padded_bytes
            rem_bytes = 0

        layers.append({
            "il": il,
            "n_exp": ne,
            "blob_bytes": blob_bytes,
            "padded_bytes": padded_bytes,
            "k2": list(k2_ref),
            "trellis": trellis,
            "suh": suh,
            "svh": svh,
            "split_bytes": split_bytes,
            "part0_off": off0,
            "part0_stride": split_bytes,
            "part1_off": off1 if dual else 0,
            "part1_stride": rem_bytes,
            "_exp_src": exp_src,
        })
        off0 += ne * split_bytes
        if dual:
            off1 += ne * rem_bytes
    return layers, off0, off1


def assemble_blob(layer: dict, e: int, in_fds: dict[int, object], buf: bytearray) -> None:
    buf[:] = b"\x00" * len(buf)
    dst_offs = (
        (layer["trellis"][0], layer["suh"][0], layer["svh"][0]),
        (layer["trellis"][1], layer["suh"][1], layer["svh"][1]),
        (layer["trellis"][2], layer["suh"][2], layer["svh"][2]),
    )
    srcs = layer["_exp_src"][e]
    for r in range(3):
        for q in range(3):
            fi, off, nb = srcs[r][q]
            fh = in_fds[fi]
            fh.seek(off)
            data = fh.read(nb)
            if len(data) != nb:
                raise RuntimeError(f"short read on file index {fi} at offset {off} ({len(data)} != {nb})")
            d0 = dst_offs[r][q]
            buf[d0:d0 + nb] = data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, type=pathlib.Path, help="maya-ds4 pack directory")
    ap.add_argument("--out", required=True, nargs="+", type=pathlib.Path,
                    help="1 output file (flat) or 2 output files (2-part intra-expert stripe)")
    ap.add_argument("--manifest", type=pathlib.Path, help="manifest path (default: <pack>/exl3-store.txt)")
    ap.add_argument("--verify", type=int, default=16, help="random experts to verify byte-for-byte after writing")
    a = ap.parse_args()

    if len(a.out) not in (1, 2):
        ap.error("--out takes 1 file (flat) or 2 files (2-part stripe)")
    pack_dir = a.pack.expanduser().resolve()
    out_paths = [p.expanduser().resolve() for p in a.out]
    if len(out_paths) == 2 and out_paths[0] == out_paths[1]:
        ap.error("--out paths must be distinct")
    dual = len(out_paths) == 2
    manifest_path = a.manifest.expanduser().resolve() if a.manifest else pack_dir / "exl3-store.txt"

    model_dir, nl, ne, files, tensors = load_pack(pack_dir)
    layers, total0, total1 = plan_layers(nl, ne, tensors, dual)
    total_bytes = total0 + total1
    print(f"repack_exl3_store: {nl} layers x {ne} experts, total {total_bytes / 1e9:.2f} GB "
          f"({'dual stripe: ' + f'{total0 / 1e9:.2f} + {total1 / 1e9:.2f} GB' if dual else 'single flat'})",
          flush=True)

    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)

    in_fds = {}
    needed_files = {fi for lay in layers for srcs in lay["_exp_src"] for row in srcs for fi, _, _ in row}
    try:
        for fi in sorted(needed_files):
            in_fds[fi] = (model_dir / files[fi]).open("rb")

        tmp_paths = [p.with_name(p.name + ".tmp") for p in out_paths]
        t0 = time.monotonic()
        written = 0
        with tmp_paths[0].open("wb", buffering=16 * 1024 * 1024) as f0:
            f1 = tmp_paths[1].open("wb", buffering=16 * 1024 * 1024) if dual else None
            try:
                for lay in layers:
                    padded = lay["padded_bytes"]
                    split = lay["split_bytes"]
                    buf = bytearray(padded)
                    for e in range(lay["n_exp"]):
                        assemble_blob(lay, e, in_fds, buf)
                        if dual:
                            f0.write(memoryview(buf)[:split])
                            f1.write(memoryview(buf)[split:padded])
                        else:
                            f0.write(buf)
                        written += padded
                    dt = max(1e-3, time.monotonic() - t0)
                    if (lay["il"] + 1) % 4 == 0 or lay["il"] + 1 == nl:
                        print(f"  layer {lay['il'] + 1:2d}/{nl}: {written / 1e9:6.2f} / {total_bytes / 1e9:.2f} GB "
                              f"({written / 1e9 / dt:.2f} GB/s)", flush=True)
                f0.flush()
                if f1 is not None:
                    f1.flush()
            finally:
                if f1 is not None:
                    f1.close()

        for tmp_p, dst_p in zip(tmp_paths, out_paths):
            tmp_p.replace(dst_p)

        if a.verify > 0:
            rng = random.Random(42)
            with out_paths[0].open("rb") as rf0:
                rf1 = out_paths[1].open("rb") if dual else None
                try:
                    for _ in range(a.verify):
                        lay = layers[rng.randrange(nl)]
                        e = rng.randrange(lay["n_exp"])
                        want = bytearray(lay["padded_bytes"])
                        assemble_blob(lay, e, in_fds, want)
                        rf0.seek(lay["part0_off"] + e * lay["part0_stride"])
                        got0 = rf0.read(lay["split_bytes"])
                        if dual:
                            rem = lay["padded_bytes"] - lay["split_bytes"]
                            rf1.seek(lay["part1_off"] + e * lay["part1_stride"])
                            got1 = rf1.read(rem)
                            got = got0 + got1
                        else:
                            got = got0
                        if got != bytes(want):
                            raise RuntimeError(f"verification mismatch at layer {lay['il']} expert {e}")
                finally:
                    if rf1 is not None:
                        rf1.close()
            print(f"  verified {a.verify} random experts byte-for-byte: OK", flush=True)
    finally:
        for fh in in_fds.values():
            fh.close()

    out_lines = [
        "version 1",
        f"align {ALIGN_IO}",
        f"parts {len(out_paths)}",
    ]
    for idx, p in enumerate(out_paths):
        out_lines.append(f"part {idx} {str(p).replace(chr(92), '/')}")
    for lay in layers:
        vals = [
            lay["il"], lay["n_exp"], lay["blob_bytes"], lay["padded_bytes"], lay["split_bytes"],
            lay["k2"][0], lay["k2"][1], lay["k2"][2],
            lay["trellis"][0], lay["suh"][0], lay["svh"][0],
            lay["trellis"][1], lay["suh"][1], lay["svh"][1],
            lay["trellis"][2], lay["suh"][2], lay["svh"][2],
            lay["part0_off"], lay["part0_stride"], lay["part1_off"], lay["part1_stride"],
        ]
        out_lines.append("layer " + " ".join(str(v) for v in vals))
    tmp_m = manifest_path.with_name(manifest_path.name + ".tmp")
    tmp_m.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)
    dt = max(1e-3, time.monotonic() - t0)
    print(f"done in {dt:.1f} s -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
