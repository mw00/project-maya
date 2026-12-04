"""tools/qwen4_q2_blobs.py - Qwen4-35B-A3B's BF16 experts -> the engine's Strata Q2_0 expert arena.

The engine's fast expert path (VRAM cache, GPU hit kernel, prompt blob dequant) is the S2 form: one expert
blob of `3 * H * FF * 18 / 64` bytes, laid out as

    gate_up.codes   2*FF rows x (H/4) B, rows interleaved g0,u0,g1,u1,...   (share the input x)
    down.codes      H rows x (FF/4) B
    gate_up.scales  2*FF x (H/64) fp16
    down.scales     H x (FF/64) fp16

(see tools/pack_layer.py and src/kernels/cpu/expert.hpp).  H = 2048, FF = 512, so a blob is 884,736 B and
the whole 40 x 256 arena is 8.65 GiB - small enough for the cards' VRAM.

Q2_0 itself is `docs/q2_0-contract.md`'s: 64 weights per block, fp16 d = max|x|, code = clip(rint(x/d)+1,
0, 3), dequant (code-1)*d.  This writes the blob form directly from the BF16 source; no intermediate GGUF.

Run: python tools/qwen4_q2_blobs.py --gguf /path/to/qwen4-pack \
                                    --out  /path/to/qwen4-pack/experts.bin
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gguf_reader as G  # noqa: E402

H, FF, NE, QK = 2048, 512, 256, 64
BLOB = 3 * H * FF * 18 // QK


def q2_row(mat: np.ndarray):
    """(R, L) float32 with L % 64 == 0 -> (packed codes (R, L/64, 16) uint8, scales (R, L/64) fp16)."""
    r, l = mat.shape
    assert l % QK == 0
    blocks = mat.reshape(r, l // QK, QK)
    d = np.max(np.abs(blocks), axis=2).astype(np.float32)
    safe = np.where(d == 0, np.float32(1.0), d)
    code = np.clip(np.rint(blocks / safe[..., None]).astype(np.int32) + 1, 0, 3).astype(np.uint8)
    packed = (code[..., 0::4] | (code[..., 1::4] << 2) | (code[..., 2::4] << 4) | (code[..., 3::4] << 6))
    return packed, d.astype(np.float16)


def bf16_to_f32(raw: bytes, n: int) -> np.ndarray:
    return ((np.frombuffer(raw, dtype=np.uint16, count=n).astype(np.uint32) << 16)).view(np.float32)


def layer_matrix(mm, g: G.GGUFFile, t: G.TensorInfo, e: int, rows: int, cols: int) -> np.ndarray:
    """Expert e of a [cols, rows, NE] tensor: a (rows, cols) float32 matrix (ne0 = cols is contiguous)."""
    off = g.data_start + t.offset + e * rows * cols * 2
    return bf16_to_f32(mm[off:off + rows * cols * 2].tobytes(), rows * cols).reshape(rows, cols)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=40)
    args = ap.parse_args()
    src = pathlib.Path(args.gguf)
    g = G.GGUFFile(src)
    by = {t.name: t for t in g.tensors}
    mm = np.memmap(src, dtype=np.uint8, mode="r")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    want = args.layers * NE * BLOB
    with out.open("wb") as fo:
        for l in range(args.layers):
            tg = by["blk.%d.ffn_gate_exps.weight" % l]
            tu = by["blk.%d.ffn_up_exps.weight" % l]
            td = by["blk.%d.ffn_down_exps.weight" % l]
            for e in range(NE):
                gate = layer_matrix(mm, g, tg, e, FF, H)     # (FF, H)
                up = layer_matrix(mm, g, tu, e, FF, H)       # (FF, H)
                down = layer_matrix(mm, g, td, e, H, FF)     # (H, FF)
                g_codes, g_scales = q2_row(gate)
                u_codes, u_scales = q2_row(up)
                d_codes, d_scales = q2_row(down)
                gu_codes = np.stack([g_codes, u_codes], axis=1).reshape(2 * FF, -1)
                gu_scales = np.stack([g_scales, u_scales], axis=1).reshape(2 * FF, -1)
                blob = (gu_codes.tobytes() + d_codes.tobytes() +
                        gu_scales.tobytes() + d_scales.tobytes())
                if len(blob) != BLOB:
                    print("layer %d expert %d: blob %d, expected %d" % (l, e, len(blob), BLOB))
                    return 1
                fo.write(blob)
            print("layer %2d: %d blobs, %.2f GiB written" % (l, NE, out.stat().st_size / 2**30), flush=True)
    if out.stat().st_size != want:
        print("%s: %d bytes, expected %d" % (out, out.stat().st_size, want))
        return 1
    print("%s: %d layers x %d experts x %d B = %.2f GiB" % (out, args.layers, NE, BLOB,
                                                            out.stat().st_size / 2**30))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
