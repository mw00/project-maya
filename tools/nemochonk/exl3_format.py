# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""EXL3 for NemoChonk, in numpy: the reference decode, the engine's expert blob (src/nemochonk/nc_exl3.h), Q8_0.

The format is exllamav3's (include/maya/kernels/exl3.hpp): a linear layer y = W x is stored as
    y = svh * H(Wi^T H(suh * x))
with Wi [n_in][n_out] cut in 16x16 tiles, each a tail-biting trellis of 256 K-bit steps (16 K int16 words), the
"mul1" codebook, and H the orthonormal 128-point Hadamard transform of each 128-block. K is 1..8 or a half-integer
1.5 / 2.5 / 3.5 (exllamav3 1.6: step p's window ends at bit floor((p + 1) 2 K / 2), steps of KA and KA + 1 bits).

Stdlib + numpy, so it runs under `python3 -I` anywhere.
"""
from __future__ import annotations

import math

import numpy as np

EXL3_TYPE_BASE = 0x4000
MUL1 = 0x83DCD12D
C1 = 1774.0 / 262144.0          # fp16(0x1eee)
C0 = -3.453125                  # 1024 fp16(0x1eee) + fp16(0xc931)


def _sylvester(n: int) -> np.ndarray:
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


HAD = _sylvester(128)
HAD32 = HAD.astype(np.float32)
_P = np.arange(256)
_ROW = (_P >> 3 & 3) * 2 + (_P & 1) + 8 * (_P >> 1 & 1)      # tile row (input) of step p
_COL = (_P >> 5) + 8 * (_P >> 2 & 1)                         # tile column (output) of step p


def k2_ok(k2: int) -> bool:
    """The bitrates the engine reads (nc_exl3.h nc_exl3_k2_ok): K 1..8 and 1.5 / 2.5 / 3.5."""
    return (2 <= k2 <= 16 and k2 % 2 == 0) or k2 in (3, 5, 7)


def k2_of(words: int, what: str = "tensor") -> int:
    """int16 words a tile -> k2 = 2 K (16 K words: K 1..8 or 1.5 / 2.5 / 3.5)."""
    if words % 8 or not k2_ok(words // 8):
        raise SystemExit("%s: %d words a tile is not an EXL3 bitrate the engine reads (16 K words, K 1..8 or "
                         "1.5 / 2.5 / 3.5)" % (what, words))
    return words // 8


def hdr_for(n_in: int, n_out: int) -> int:
    return (2 * n_out + 2 * n_in + n_out - 1) // n_out


def type_id(k2: int, n_in: int, n_out: int) -> int:
    return EXL3_TYPE_BASE | (hdr_for(n_in, n_out) << 8) | k2


def row_bytes(k2: int, n_in: int, n_out: int) -> int:
    return n_in * k2 // 16 + hdr_for(n_in, n_out)


def stride(k2: int, n_in: int, n_out: int) -> int:
    return row_bytes(k2, n_in, n_out) * n_out


def states(words: np.ndarray, k2: int) -> np.ndarray:
    """(..., 4 k2) uint32 tile words -> (..., 256) 16-bit states in step order."""
    W = 4 * k2
    b1 = ((_P + 1) * k2) // 2 + 128 * k2            # S(p) one turn ahead: (p + 1) K, floor() for a half-integer K
    i1, i0 = (b1 - 1) >> 5, (b1 - 16) >> 5
    sh = ((i1 + 1) << 5) - b1
    m = (words[..., i0 % W].astype(np.uint64) << np.uint64(32)) | words[..., i1 % W].astype(np.uint64)
    return ((m >> sh.astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.uint32)


def values(st: np.ndarray, round_f16: bool = False) -> np.ndarray:
    """States -> float32 values. round_f16 gives exllamav3's FP16-rounded value; the engine keeps the exact one."""
    x = (st.astype(np.uint64) * MUL1) & 0xFFFFFFFF
    bs = (x & 0xFF) + (x >> 8 & 0xFF) + (x >> 16 & 0xFF) + (x >> 24 & 0xFF)
    v = bs.astype(np.float64) * C1 + C0
    if round_f16:
        return v.astype(np.float16).astype(np.float32)
    return v.astype(np.float32)


def inner(trellis: np.ndarray, c0: int = 0, nc: int | None = None, round_f16: bool = False) -> np.ndarray:
    """exllamav3 trellis [n_in/16][n_out/16][16 K] int16 -> Wi[:, c0 : c0 + nc] float32 (n_in x nc)."""
    kt, nt, words = trellis.shape
    k2 = k2_of(words)
    nc = nt * 16 if nc is None else nc
    assert c0 % 16 == 0 and nc % 16 == 0
    w = np.ascontiguousarray(trellis[:, c0 // 16:(c0 + nc) // 16, :]).view(np.uint32)
    vals = values(states(w, k2), round_f16)
    tile = np.empty(vals.shape, dtype=np.float32)
    tile[..., _ROW * 16 + _COL] = vals
    return tile.reshape(kt, nc // 16, 16, 16).transpose(0, 2, 1, 3).reshape(kt * 16, nc)


def full(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, c0: int = 0, nc: int | None = None,
         round_f16: bool = False) -> np.ndarray:
    """The full weight's rows for output columns [c0, c0 + nc): float32 [nc][n_in] (the GGUF layout)."""
    kt, nt, _ = trellis.shape
    nc = nt * 16 if nc is None else nc
    assert c0 % 128 == 0 and nc % 128 == 0 and (kt * 16) % 128 == 0
    k = kt * 16
    wi = inner(trellis, c0, nc, round_f16)
    wi = (wi.reshape(k, nc // 128, 128) @ HAD32).reshape(k, nc)
    wi = (HAD32 @ wi.reshape(k // 128, 128, nc)).reshape(k, nc)
    wi *= np.asarray(suh, dtype=np.float32)[:, None]
    wi *= np.asarray(svh, dtype=np.float32)[None, c0:c0 + nc]
    return np.ascontiguousarray(wi.T)


def blob(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """The engine's blob of one expert matrix: the trellis as exllamav3 stores it, svh, suh, zero padding. uint8 [stride]."""
    kt, nt, words = trellis.shape
    k2 = k2_of(words)
    n_in, n_out = kt * 16, nt * 16
    out = np.zeros(stride(k2, n_in, n_out), dtype=np.uint8)
    tb = n_in * n_out * k2 // 16
    out[:tb] = np.ascontiguousarray(np.asarray(trellis, dtype="<i2")).view(np.uint8).reshape(-1)
    out[tb:tb + 2 * n_out] = np.asarray(svh, dtype="<f2").view(np.uint8)
    out[tb + 2 * n_out:tb + 2 * n_out + 2 * n_in] = np.asarray(suh, dtype="<f2").view(np.uint8)
    return out


def unblob(b: np.ndarray, k2: int, n_in: int, n_out: int):
    """Inverse of blob(): (trellis [n_in/16][n_out/16][8 k2] int16, suh, svh)."""
    tb = n_in * n_out * k2 // 16
    t = np.frombuffer(bytes(b[:tb]), dtype="<i2").reshape(n_in // 16, n_out // 16, 8 * k2)
    svh = np.frombuffer(bytes(b[tb:tb + 2 * n_out]), dtype="<f2")
    suh = np.frombuffer(bytes(b[tb + 2 * n_out:tb + 2 * n_out + 2 * n_in]), dtype="<f2")
    return np.ascontiguousarray(t), suh, svh


def q8_0(w: np.ndarray) -> np.ndarray:
    """float32 rows [..., n_in] -> GGUF Q8_0 bytes, uint8 [rows * n_in / 32 * 34] (d fp16, 32 int8 a block)."""
    w = np.asarray(w, dtype=np.float32)
    n_in = w.shape[-1]
    assert n_in % 32 == 0
    blk = w.reshape(-1, 32)
    d = (np.abs(blk).max(axis=1) / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df > 0, 1.0 / np.where(df > 0, df, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(blk * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blk.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(-1)


def deq8_0(raw: np.ndarray, n_in: int) -> np.ndarray:
    b = np.asarray(raw, dtype=np.uint8).reshape(-1, 34)
    d = np.ascontiguousarray(b[:, 0:2]).view(np.float16).astype(np.float32)
    return (np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(np.float32) * d).reshape(-1, n_in)


def to_bf16(a: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


def random_set(rng: np.random.Generator, n_in: int, n_out: int, K: int, std: float):
    """A random EXL3 matrix for tests (any bit string is a valid trellis): (trellis, suh, svh), weights of ~std."""
    trellis = rng.integers(-32768, 32768, size=(n_in // 16, n_out // 16, 16 * K), dtype=np.int16)
    a = math.sqrt(std)
    suh = (rng.choice([-1.0, 1.0], n_in) * rng.uniform(0.7, 1.3, n_in) * a).astype(np.float16)
    svh = (rng.choice([-1.0, 1.0], n_out) * rng.uniform(0.7, 1.3, n_out) * a).astype(np.float16)
    return trellis, suh, svh
