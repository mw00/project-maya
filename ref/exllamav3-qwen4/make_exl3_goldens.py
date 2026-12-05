#!/usr/bin/env python3
# Project Maya - qwen4moe
"""Goldens for maya-qwen4moe's EXL3 decoders (tests/qwen4moe/test_exl3.cpp), made by exllamav3 itself.

Needs exllamav3 (its CUDA extension, a GPU) and the EXL3 quant of Qwen4-35B-A3B; the test reads only the JSON this
writes (tests/qwen4moe/exl3_goldens.json), so CI needs neither.

  - tiles of real matrices (q_proj of layer 3, K 4, mul1; lm_head, K 8, mul1) and of random trellises with the
    other codebooks and bitrates (MCG K 3 and K 5, 3INST K 2): exllamav3's reconstruct, every value's FP16 bits
  - one random 128 x 256 matrix through the whole transform (get_weight_tensor: Hadamard, suh, svh) as FP16
  - n-gram ring rows of the real table: exllamav3's ngram_codec.dequant_rows with the row's head bias, as FP32

Usage: make_exl3_goldens.py EXL3_DIR OUT.json   (CUDA_VISIBLE_DEVICES picks the GPU)
"""
import json
import os
import struct
import sys

import numpy as np
import torch

from exllamav3.modules.quant.exl3 import LinearEXL3
from exllamav3.modules.quant.exl3_lib import ngram_codec

MUL1 = 0x83DCD12D
MCG = 0xCBAC1FED


class SafeDir:
    def __init__(self, d):
        self.d = d
        self.where = {}
        for f in sorted(os.listdir(d)):
            if not f.endswith(".safetensors"):
                continue
            fh = open(os.path.join(d, f), "rb")
            n = struct.unpack("<Q", fh.read(8))[0]
            for k, v in json.loads(fh.read(n)).items():
                if k != "__metadata__":
                    self.where[k] = (f, 8 + n, v)

    def get(self, k):
        f, base, v = self.where[k]
        a, b = v["data_offsets"]
        with open(os.path.join(self.d, f), "rb") as fh:
            fh.seek(base + a)
            raw = fh.read(b - a)
        dt = {"F16": np.float16, "I16": np.int16, "I32": np.int32, "I64": np.int64}[v["dtype"]]
        return np.frombuffer(raw, dtype=dt).reshape(v["shape"]).copy()


def marker(cb):
    if cb == 2:
        return {"mul1": torch.tensor(MUL1, dtype=torch.uint32).view(torch.int).cuda()}
    if cb == 1:
        return {"mcg": torch.tensor(MCG, dtype=torch.uint32).view(torch.int).cuda()}
    return {}


def linear(trellis, suh, svh, cb):
    return LinearEXL3(None, trellis.shape[0] * 16, trellis.shape[1] * 16, suh=torch.tensor(suh).cuda(),
                      svh=torch.tensor(svh).cuda(), trellis=torch.tensor(trellis).cuda(), **marker(cb))


def tile_cases(trellis, cb, picks, name):
    """the tiles picks [(ki, ni)] of a matrix: their words and exllamav3's decoded values (row-major, row = input)"""
    n_in, n_out = trellis.shape[0] * 16, trellis.shape[1] * 16
    ones = np.full(n_in, 1.0, np.float16)
    inner = linear(trellis, ones, np.full(n_out, 1.0, np.float16), cb).get_inner_weight_tensor().cpu().numpy()
    out = []
    for ki, ni in picks:
        words = trellis[ki, ni].view(np.uint16)
        vals = inner[ki * 16:(ki + 1) * 16, ni * 16:(ni + 1) * 16].reshape(-1).view(np.uint16)
        out.append({"name": f"{name} tile ({ki}, {ni})", "K": int(trellis.shape[2] // 16), "cb": cb,
                    "words": [int(w) for w in words], "fp16": [int(v) for v in vals]})
    return out


def main():
    d, out_path = sys.argv[1], sys.argv[2]
    sd = SafeDir(d)
    rng = np.random.default_rng(0x3e3)
    g = {"generator": "ref/exllamav3-qwen4/make_exl3_goldens.py", "source": os.path.basename(os.path.normpath(d)),
         "tiles": [], "matrix": None, "rings": []}

    q = sd.get("model.language_model.layers.3.self_attn.q_proj.trellis")
    g["tiles"] += tile_cases(q, 2, [(0, 0), (5, 77), (127, 511)], "q_proj (layer 3)")
    head = sd.get("lm_head.trellis")
    g["tiles"] += tile_cases(head[:, :8, :].copy(), 2, [(0, 0), (64, 7)], "lm_head")
    for K, cb in ((3, 1), (5, 1), (2, 0)):
        tr = rng.integers(-32768, 32768, size=(8, 8, 16 * K), dtype=np.int64).astype(np.int16)
        g["tiles"] += tile_cases(tr, cb, [(0, 0), (3, 5), (7, 7)], f"random K{K} cb{cb}")

    # one whole matrix: 128 inputs, 256 outputs, K 4, mul1
    tr = rng.integers(-32768, 32768, size=(8, 16, 64), dtype=np.int64).astype(np.int16)
    suh = (rng.choice([-1.0, 1.0], 128) * rng.uniform(0.5, 1.5, 128)).astype(np.float16)
    svh = (rng.choice([-1.0, 1.0], 256) * rng.uniform(0.5, 1.5, 256)).astype(np.float16)
    w = linear(tr, suh, svh, 2).get_weight_tensor().float().cpu().numpy()  # [in][out]
    g["matrix"] = {"K": 4, "cb": 2, "n_in": 128, "n_out": 256,
                   "words": [int(x) for x in tr.reshape(-1).view(np.uint16)],
                   "suh": [int(x) for x in suh.view(np.uint16)], "svh": [int(x) for x in svh.view(np.uint16)],
                   "w_in_out": [float(x) for x in w.reshape(-1)]}

    # n-gram rings: rows of the real table, with their head's bias
    pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    offs = sd.get(pre + "head_offsets")
    bias = sd.get(pre + "head_bias")
    shard_rows = sd.where[pre + "shard_0.trellis"][2]["shape"][0]
    cb = ngram_codec.mul1_codebook("cpu")
    for row in (0, 12345, shard_rows - 1, shard_rows, 80000001, int(offs[-1]) + 7):
        packed = sd.get(pre + f"shard_{row // shard_rows}.trellis")[row % shard_rows:row % shard_rows + 1]
        head = int(np.searchsorted(offs, row, side="right") - 1)
        vals = ngram_codec.dequant_rows(torch.tensor(packed), 4, cb,
                                        bias=torch.tensor(bias[head]).unsqueeze(0)).numpy().reshape(-1)
        g["rings"].append({"row": row, "head": head, "words": [int(x) for x in packed.reshape(-1).view(np.uint16)],
                           "bias": [int(x) for x in bias[head].view(np.uint16)],
                           "f32": [float(x) for x in vals]})
    g["head_offsets"] = [int(x) for x in offs]
    json.dump(g, open(out_path, "w"))
    print(f"{out_path}: {len(g['tiles'])} tiles, a 128 x 256 matrix, {len(g['rings'])} ring rows")


if __name__ == "__main__":
    main()
