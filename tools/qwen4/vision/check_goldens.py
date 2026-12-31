#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# check_goldens.py: checks the vision goldens of tests/maya-core/vision from Python (standard library and numpy only),
# for the server side of pictures, which resizes them before the engine sees them (PROTOCOL.md 3.3):
#   1. the source pictures made here (the formula of tests/maya-core/vision/q4v_pictures.h) have the FNV-1a-64 the
#      goldens hold, so the C++ and Python generators agree;
#   2. the preprocessed sizes the goldens hold are those of mtmd's Qwen3-VL sizing (calc_size_preserved_ratio in
#      float32, round half to even, 8 to 4096 tokens; video frames only snapped to the grid) and of a Python
#      smart_resize in double precision with round() (serve/mm3_vision.py's form);
#   3. the resized RGB files (<case>.rgb, <case>.f<frame>.rgb) have the size and the FNV-1a-64 of the goldens.
# With --ppm DIR it also writes every source picture as a binary PPM: llama-mtmd-cli reads them (stb_image), and
# tests/maya-core/vision/README.md shows how to compare Pillow's BICUBIC resize of them with the .rgb files.
#
# usage: check_goldens.py [--golden tests/maya-core/vision] [--ppm DIR]
# Exit status 0 when every check holds, 1 otherwise.

import argparse
import math
import os
import struct
import sys

import numpy as np

CASES = [  # name, key, width, height, frames (tests/maya-core/vision/q4v_pictures.h)
    ("square", 1, 62, 62, 1),
    ("nonsquare", 2, 100, 52, 1),
    ("small", 3, 10, 7, 1),
    ("large", 4, 600, 520, 1),
    ("clip", 10, 50, 30, 3),
]
PATCH, MERGE = 4, 2                 # the tiny tower (tests/maya-core/vision/manifest.json)
MIN_TOKENS, MAX_TOKENS = 8, 4096    # mtmd's Qwen3-VL defaults; the Qwen4 mmproj has no image_min/max_pixels keys

M32 = 0xFFFFFFFF


def fmix32(h):
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M32
    h ^= h >> 16
    return h


def make_picture(key, w, h):
    y, x, c = np.meshgrid(np.arange(h, dtype=np.uint64), np.arange(w, dtype=np.uint64), np.arange(3, dtype=np.uint64),
                          indexing="ij")
    m = np.uint64(M32)
    n = ((np.uint64(key) * np.uint64(0x9E3779B9)) & m) ^ ((y * np.uint64(0x85EBCA6B)) & m) \
        ^ ((x * np.uint64(0xC2B2AE35)) & m) ^ ((c * np.uint64(0x27D4EB2F)) & m)
    n ^= n >> np.uint64(16)
    n = (n * np.uint64(0x85EBCA6B)) & m
    n ^= n >> np.uint64(13)
    n = (n * np.uint64(0xC2B2AE35)) & m
    n ^= n >> np.uint64(16)
    dx, dy, dxy = max(w - 1, 1), max(h - 1, 1), max(w + h - 2, 1)
    smooth = np.where(c == 0, x * np.uint64(255) // np.uint64(dx),
                      np.where(c == 1, y * np.uint64(255) // np.uint64(dy), (x + y) * np.uint64(255) // np.uint64(dxy)))
    return ((np.uint64(3) * smooth + (n & np.uint64(0xFF))) // np.uint64(4)).astype(np.uint8)   # [h, w, 3]


def fnv1a64(b):
    h = 0xCBF29CE484222325
    for v in b:
        h = ((h ^ v) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def read_q4o(path):
    with open(path, "rb") as f:
        b = f.read()
    if b[:4] != b"Q4O1":
        raise ValueError(f"{path}: not a Q4O1 file")
    (n,) = struct.unpack_from("<I", b, 4)
    o, recs = 8, {}
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", b, o)
        o += 4
        name = b[o:o + ln].decode()
        o += ln
        dt, nd = struct.unpack_from("<II", b, o)
        o += 8
        dims = struct.unpack_from(f"<{nd}Q", b, o)
        o += 8 * nd
        typ = {0: "<f4", 1: "<i4", 2: "<i8"}[dt]
        cnt = int(np.prod(dims)) if nd else 1
        recs[name] = np.frombuffer(b, dtype=typ, count=cnt, offset=o).reshape(dims)
        o += cnt * np.dtype(typ).itemsize
    return recs


def mtmd_size(w, h):
    """img_tool::calc_size_preserved_ratio of c1ba741d (float32 arithmetic, round half to even)."""
    f = PATCH * MERGE
    f32 = np.float32
    min_px, max_px = MIN_TOKENS * f * f, MAX_TOKENS * f * f

    def rnd(v):
        return int(np.rint(f32(v) / f32(f))) * f

    def ceil_f(v):
        return int(math.ceil(f32(v) / f32(f))) * f

    def floor_f(v):
        return int(math.floor(f32(v) / f32(f))) * f

    wb, hb = max(f, rnd(w)), max(f, rnd(h))
    if hb * wb > max_px:
        beta = np.sqrt(f32(h) * f32(w) / f32(max_px), dtype=np.float32)
        hb, wb = max(f, floor_f(f32(h) / beta)), max(f, floor_f(f32(w) / beta))
    elif hb * wb < min_px:
        beta = np.sqrt(f32(min_px) / (f32(h) * f32(w)), dtype=np.float32)
        hb, wb = ceil_f(f32(h) * beta), ceil_f(f32(w) * beta)
    return wb, hb


def python_size(w, h):
    """smart_resize in double precision with Python's round(), as serve/mm3_vision.py writes it."""
    f = PATCH * MERGE
    min_px, max_px = MIN_TOKENS * f * f, MAX_TOKENS * f * f
    hb, wb = max(f, round(h / f) * f), max(f, round(w / f) * f)
    if hb * wb > max_px:
        beta = math.sqrt((h * w) / max_px)
        hb, wb = max(f, math.floor(h / beta / f) * f), max(f, math.floor(w / beta / f) * f)
    elif hb * wb < min_px:
        beta = math.sqrt(min_px / (h * w))
        hb, wb = math.ceil(h * beta / f) * f, math.ceil(w * beta / f) * f
    return wb, hb


def frame_size(w, h):
    """mtmd_image_preprocessor_qwen3vl::preprocess_video_frame: only snapped to the grid (nearbyint, in double)."""
    f = PATCH * MERGE
    return max(f, int(np.rint(w / f)) * f), max(f, int(np.rint(h / f)) * f)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden", default=os.path.join(here, "..", "..", "..", "tests", "maya-core", "vision"))
    ap.add_argument("--ppm", help="write the source pictures as PPM files into this directory")
    a = ap.parse_args()
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("ok    " if cond else "FAIL  ") + msg)
        ok = ok and bool(cond)

    print(f"numpy {np.__version__}")
    for name, key, w, h, n_frames in CASES:
        g = read_q4o(os.path.join(a.golden, name + ".q4o"))
        srcs = [make_picture(key + k, w, h) for k in range(n_frames)]
        want = [int(v) & 0xFFFFFFFFFFFFFFFF for v in g["src_fnv1a64"].ravel()]
        check([fnv1a64(s.tobytes()) for s in srcs] == want, f"{name}: source picture(s) {w} x {h} match the golden hash")
        if a.ppm:
            os.makedirs(a.ppm, exist_ok=True)
            for k, s in enumerate(srcs):
                p = os.path.join(a.ppm, f"{name}.ppm" if n_frames == 1 else f"{name}.f{k}.ppm")
                with open(p, "wb") as f:
                    f.write(b"P6\n%d %d\n255\n" % (w, h) + s.tobytes())
        size = tuple(int(v) for v in g["chunk0.size"].ravel())
        if n_frames == 1:
            m, py = mtmd_size(w, h), python_size(w, h)
            check(m == size, f"{name}: mtmd sizing gives {m[0]} x {m[1]}, golden {size[0]} x {size[1]}")
            check(py == size, f"{name}: Python smart_resize (double, round()) gives {py[0]} x {py[1]}")
        else:
            fs = frame_size(w, h)
            check(fs == size, f"{name}: frames snapped to {fs[0]} x {fs[1]}, golden {size[0]} x {size[1]}")
        want_rgb = [int(v) & 0xFFFFFFFFFFFFFFFF for v in g["chunk0.rgb_fnv1a64"].ravel()]
        if n_frames > 1:
            want_rgb += [int(v) & 0xFFFFFFFFFFFFFFFF for v in g["chunk1.rgb_fnv1a64"].ravel()]
        for k in range(n_frames):
            rgb_name = f"{name}.rgb" if n_frames == 1 else f"{name}.f{k}.rgb"
            with open(os.path.join(a.golden, rgb_name), "rb") as f:
                rgb = f.read()
            check(len(rgb) == size[0] * size[1] * 3 and fnv1a64(rgb) == want_rgb[k],
                  f"{rgb_name}: {len(rgb)} bytes ({size[0]} x {size[1]} x 3) with the golden hash")
    print("all checks hold" if ok else "some checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
