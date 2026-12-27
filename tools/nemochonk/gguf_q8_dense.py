#!/usr/bin/env python3
"""Write a copy of a NemoChonk GGUF with the output head and the DeltaProduct projections as Q8_0.

usage: gguf_q8_dense.py IN.gguf OUT.gguf [head|gdp|both]      (default both; needs numpy)

The BF16 tensors output.weight and, for every DeltaProduct layer, attn_q, attn_k, attn_v, attn_gate, attn_output,
ssm_alpha and ssm_beta become Q8_0 in the ggml layout: blocks of 32 values along a row, each an FP16 scale and
32 int8 (34 bytes). Rounding: scale = max|x| / 127 of the block in FP32, q = rint(x / scale), then the scale is
stored as FP16 (so the value read back is q * fp16(scale)). Everything else is copied byte for byte; tensor
offsets are recomputed. The input file is only read.

Read these with MAYA_NC_Q8_FLOAT=1: without it the CUDA backend's Q8_0 decode kernels round activations to int8.
"""
import re
import struct
import sys

import numpy as np

T_Q8_0, T_BF16 = 8, 30
SZ = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GDP_MATS = ("attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "ssm_alpha", "ssm_beta")


def main():
    src, dst = sys.argv[1:3]
    mode = sys.argv[3] if len(sys.argv) > 3 else "both"
    assert mode in ("head", "gdp", "both") and src != dst
    f = open(src, "rb")
    rd = lambda s: struct.unpack("<" + s, f.read(struct.calcsize("<" + s)))
    assert f.read(4) == b"GGUF"
    ver, nt, nk = rd("IQQ")

    def st():
        return f.read(rd("Q")[0])

    def val(t):
        if t == 8:
            return st()
        if t == 9:
            et, n = rd("IQ")
            if et in SZ:
                f.seek(struct.calcsize("<" + SZ[et]) * n, 1)
                return None
            for _ in range(n):
                val(et)
            return None
        return rd(SZ[t])[0]

    al = 32
    for _ in range(nk):
        k = st()
        v = val(rd("I")[0])
        if k == b"general.alignment":
            al = v
    kv_end = f.tell()
    tens = []
    for _ in range(nt):
        n = st()
        nd = rd("I")[0]
        sh = rd("Q" * nd)
        ty, off = rd("IQ")
        tens.append([n, sh, ty, off])
    base = (f.tell() + al - 1) // al * al
    f.seek(0, 2)
    fsize = f.tell()
    # byte size of every tensor: up to the next tensor's offset (less padding for the ones we know), or the file's end
    order = sorted(range(nt), key=lambda i: tens[i][3])
    size = [0] * nt
    for j, i in enumerate(order):
        end = tens[order[j + 1]][3] if j + 1 < nt else fsize - base
        size[i] = end - tens[i][3]
    names = {t[0].decode() for t in tens}
    gdp = {n.split(".")[1] for n in names if "ssm" in n or "attn_gate" in n}

    def want(name):
        if name == "output.weight":
            return mode in ("head", "both")
        m = re.match(r"blk\.(\d+)\.(.*)\.weight$", name)
        return bool(m and m[1] in gdp and m[2] in GDP_MATS and mode in ("gdp", "both"))

    conv = [False] * nt
    new_size = list(size)
    for i, (n, sh, ty, off) in enumerate(tens):
        if not want(n.decode()):
            continue
        if ty != T_BF16 or len(sh) != 2 or sh[0] % 32:
            print("SKIP", n.decode(), ty, sh)
            continue
        assert size[i] >= 2 * sh[0] * sh[1]
        conv[i] = True
        new_size[i] = sh[1] * (sh[0] // 32) * 34
    # new offsets, in the file's order
    new_off = [0] * nt
    cur = 0
    for i in order:
        new_off[i] = cur
        cur = (cur + new_size[i] + al - 1) // al * al
    f.seek(0)
    head = f.read(kv_end)
    out = open(dst, "wb")
    out.write(head)
    for i, (n, sh, ty, off) in enumerate(tens):
        out.write(struct.pack("<Q", len(n)) + n + struct.pack("<I", len(sh)) + struct.pack("<" + "Q" * len(sh), *sh))
        out.write(struct.pack("<IQ", T_Q8_0 if conv[i] else ty, new_off[i]))
    new_base = (out.tell() + al - 1) // al * al
    out.write(b"\0" * (new_base - out.tell()))
    blk = np.dtype([("d", "<f2"), ("q", "i1", (32,))])
    assert blk.itemsize == 34
    worst, tot, done = 0.0, 0, 0
    for i in order:
        n, sh, ty, off = tens[i]
        assert out.tell() == new_base + new_off[i]
        if not conv[i]:
            f.seek(base + off)
            left = size[i] if i != order[-1] else size[i]
            while left:
                b = f.read(min(left, 64 << 20))
                assert b
                out.write(b)
                left -= len(b)
        else:
            n_in, n_out = sh
            f.seek(base + off)
            num = den = 0.0
            for r0 in range(0, n_out, 8192):
                rows = min(8192, n_out - r0)
                raw = np.frombuffer(f.read(2 * n_in * rows), dtype="<u2")
                a = (raw.astype(np.uint32) << 16).view(np.float32).reshape(rows, n_in // 32, 32)
                d = np.abs(a).max(2, keepdims=True) / np.float32(127)
                q = np.rint(np.divide(a, d, out=np.zeros_like(a), where=d > 0))
                o = np.empty((rows, n_in // 32), dtype=blk)
                o["d"] = d[:, :, 0].astype(np.float16)
                o["q"] = np.clip(q, -127, 127).astype(np.int8)
                out.write(o.tobytes())
                z = o["q"].astype(np.float32) * o["d"].astype(np.float32)[:, :, None]
                num += float(((a - z).astype(np.float64) ** 2).sum())
                den += float((a.astype(np.float64) ** 2).sum())
            e = (num / den) ** 0.5 if den > 0 else 0.0
            worst = max(worst, e)
            tot += n_in * n_out
            done += 1
            pad = (-new_size[i]) % al
            out.write(b"\0" * pad)
            continue
        # copied tensors keep their own padding (size runs to the next offset); re-align if the last one did not
        pad = (new_base + new_off[i] + new_size[i] + al - 1) // al * al - out.tell()
        if pad > 0:
            out.write(b"\0" * pad)
    out.close()
    print("%s: %d tensors to Q8_0, %d values, worst relative error %.5f, %d DeltaProduct layers, %.2f -> %.2f GB"
          % (mode, done, tot, worst, len(gdp), fsize / 1e9, (new_base + cur) / 1e9))


if __name__ == "__main__":
    main()
