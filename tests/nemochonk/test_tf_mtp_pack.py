#!/usr/bin/env python3
"""The engine on an MTP drafter whose routed experts come from a TensorFold head-mtp.safetensors (tf_mtp_pack).

A tiny NemoChonk trunk and its MXFP4 drafter sidecar (make_tiny_gguf, experts 128 -> 256: whole 128-blocks); a
synthetic head-mtp.safetensors in TensorFold's layout for it (mtp_layers.0.experts.E.w1 / w2 as exllamav3 sets
.trellis / .suh / .svh / .mul1, w1 at K 2 and w2 at K 1.5 like the real pack, the router as the sidecar's);
tools/nemochonk/tf_mtp_pack.cpp packs the two into a drafter GGUF (token_embd / output left out). The reference is the
same file with each expert decoded to F32 by exl3_format.py (numpy, its own reading of the trellis - the half-integer
step rule included). nc_test_mtp runs on both: it loads the drafter, checks its draft row and drafts on every backend
it was built with, and that speculative decoding with it gives the tokens of plain decoding; the two draft rows must
agree to float rounding and pick the same token.

  test_tf_mtp_pack.py --tool build/nc_tf_mtp_pack --mtp-test build/nc_test_mtp
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
import exl3_format as F  # noqa: E402
import make_tiny_gguf  # noqa: E402
import pack_exl3 as P  # noqa: E402


def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        print(p.stdout)
        raise SystemExit("FAILED: " + " ".join(cmd))
    return p.stdout


def read_gguf(path: pathlib.Path):
    """(tensors {name: (ne, type, offset in the data section)} in file order, data start)."""
    b = path.read_bytes()
    _, _, nt, nkv = struct.unpack_from("<4sIQQ", b, 0)
    pos = 24
    align = 32

    def s(pos):
        n = struct.unpack_from("<Q", b, pos)[0]
        return b[pos + 8:pos + 8 + n].decode(), pos + 8 + n

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(nkv):
        key, pos = s(pos)
        t = struct.unpack_from("<I", b, pos)[0]
        pos += 4
        if t == 8:
            _, pos = s(pos)
        elif t == 9:
            et, cnt = struct.unpack_from("<IQ", b, pos)
            pos += 12
            if et == 8:
                for _ in range(cnt):
                    _, pos = s(pos)
            else:
                pos += cnt * sizes[et]
        else:
            if key == "general.alignment":
                align = struct.unpack_from("<I", b, pos)[0]
            pos += sizes[t]
    ts = {}
    for _ in range(nt):
        name, pos = s(pos)
        nd = struct.unpack_from("<I", b, pos)[0]
        ne = struct.unpack_from("<%dQ" % nd, b, pos + 4)
        typ, off = struct.unpack_from("<IQ", b, pos + 4 + 8 * nd)
        pos += 4 + 8 * nd + 12
        ts[name] = (tuple(ne), typ, off)
    return ts, (pos + align - 1) // align * align, b


def write_safetensors(path: pathlib.Path, ents: list[tuple[str, str, list[int], bytes]]) -> None:
    hdr, off = {"__metadata__": {"format": "pt"}}, 0
    for name, dt, shape, data in ents:
        hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for e in ents:
            f.write(e[3])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--mtp-test", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(20261220)
    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        trunk = d / "tiny-trunk.gguf"
        side = d / "mtp" / "mtp-tiny-MXFP4.gguf"
        make_tiny_gguf.write_tiny_gguf(trunk, seed=0, mtp=True, mtp_sidecar=side,
                                       dims={"moe_latent": 128, "moe_intermediate": 256})
        ts, d0, raw = read_gguf(side)
        up_name = next(n for n in ts if n.endswith("ffn_up_exps.weight"))
        pre = up_name[:-len("ffn_up_exps.weight")]
        L, Fx, NE = ts[up_name][0]
        E = ts[pre + "ffn_gate_inp.weight"][0][0]

        def f32(name):
            ne, typ, off = ts[name]
            assert typ == 0, (name, typ)
            n = int(np.prod(ne))
            return np.frombuffer(raw, dtype="<f4", count=n, offset=d0 + off).copy()

        bias = f32(pre + "exp_probs_b.bias")
        gate = f32(pre + "ffn_gate_inp.weight")
        g32 = gate.view(np.uint32).astype(np.uint64)
        gate_bf16 = ((g32 + 0x7FFF + ((g32 >> 16) & 1)) >> 16).astype("<u2")

        # the TensorFold source: random trellis (every bit pattern is a code), suh +-1, svh +-s
        ents = [("mtp_layers.0.router_biases", "F32", [int(NE)], bias.astype("<f4").tobytes()),
                ("mtp_layers.0.gate.weight", "BF16", [int(NE), int(E)], gate_bf16.tobytes())]
        decoded = {"w1": [], "w2": []}
        for e in range(NE):
            for w, n_in, n_out, k2 in (("w1", L, Fx, 4), ("w2", Fx, L, 3)):
                tr = rng.integers(-32768, 32768, size=(n_in // 16, n_out // 16, 8 * k2), dtype=np.int64).astype("<i2")
                suh = np.where(rng.random(n_in) < 0.5, -1.0, 1.0).astype("<f2")
                svh = (np.where(rng.random(n_out) < 0.5, -1.0, 1.0) * rng.uniform(0.02, 0.04, n_out)).astype("<f2")
                p = "mtp_layers.0.experts.%d.%s" % (e, w)
                ents += [(p + ".trellis", "I16", list(tr.shape), tr.tobytes()),
                         (p + ".suh", "F16", [int(n_in)], suh.tobytes()),
                         (p + ".svh", "F16", [int(n_out)], svh.tobytes()),
                         (p + ".mul1", "I32", [], struct.pack("<I", F.MUL1))]
                decoded[w].append(F.full(tr, suh, svh).astype("<f4"))   # [n_out][n_in]
        tf = d / "head-mtp.safetensors"
        write_safetensors(tf, ents)

        packed = d / "mtp" / "mtp-tiny-TF-EXL3.gguf"
        out = run([a.tool, "--tf", str(tf), "--base", str(side), "--out", str(packed), "--threads", "2"])
        print(out.strip())
        ok = "masked" in out and "max |diff| 0.000000" in out

        # the reference: the packed file with each expert decoded to F32 by exl3_format.py
        pts, pd0, praw = read_gguf(packed)
        kvs = P.read_gguf_kvs(packed, "")
        tensors = []
        for name, (ne, typ, off) in pts.items():
            if name.endswith("ffn_up_exps.weight") or name.endswith("ffn_down_exps.weight"):
                arr = np.stack(decoded["w1" if "ffn_up_exps" in name else "w2"]).astype("<f4")
                assert arr.shape == (ne[2], ne[1], ne[0]), (name, arr.shape, ne)
                data = arr.tobytes()
                tensors.append(P.Tensor(name, ne, P.T_F32, len(data), lambda wr, data=data: wr(data)))
            else:
                nxt = sorted(o for (_, _, o) in pts.values() if o > off)
                size = (nxt[0] if nxt else len(praw) - pd0) - off
                data = praw[pd0 + off:pd0 + off + size]
                tensors.append(P.Tensor(name, ne, typ, size, lambda wr, data=data: wr(data)))
        ref = d / "mtp-ref" / "mtp-tiny-F32.gguf"
        ref.parent.mkdir()
        P.write_part(ref, kvs, tensors)
        ref.with_name(ref.name + ".tmp").rename(ref)

        rows = {}
        for tag, f in (("tf", packed), ("f32", ref), ("mxfp4", side)):
            dump = d / f"row-{tag}.bin"
            o = run([a.mtp_test, str(trunk), str(f), "--dump-row", str(dump)])
            print(f"[{tag}] " + " | ".join(line for line in o.splitlines() if "PASS" in line or "maxdiff" in line))
            rows[tag] = np.frombuffer(dump.read_bytes(), dtype="<f4")
        r, q = rows["tf"], rows["f32"]
        span = float(q.max() - q.min())
        diff = float(np.max(np.abs(r - q)))
        same = int(r.argmax()) == int(q.argmax())
        good = bool(np.all(np.isfinite(r))) and diff <= 1e-3 * span and same
        print(f"draft row TF-EXL3 vs its F32 decode (exl3_format.py): max |diff| {diff:.4g} (logit span {span:.4g}), "
              f"argmax {int(r.argmax())} vs {int(q.argmax())}: {'ok' if good else 'FAIL'}")
        # (the experts move the row: the sidecar's own MXFP4 experts, other weights, give another one)
        other = float(np.max(np.abs(rows["mxfp4"] - q)))
        moved = other > 100 * max(diff, 1e-6 * span)
        print(f"draft row with the sidecar's MXFP4 experts instead: max |diff| {other:.4g}: {'ok' if moved else 'FAIL'}")
        ok = ok and good and moved
    print("test_tf_mtp_pack:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
