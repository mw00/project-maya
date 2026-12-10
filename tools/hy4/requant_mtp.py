"""tools/hy4/requant_mtp.py - Hy4-flash's MTP draft block, BF16 as shipped, requantized to a smaller file (#1295).

    python tools/hy4/requant_mtp.py --src Hy4-Flash-mtp-BF16.gguf --out Hy4-Flash-mtp-Q3_K.gguf \
        --ggml-base <llama.cpp build>/bin/libggml-base.so

The block tools/hy4/mtp_gguf.py writes (blk.42 and its nextn.* tensors, 36 tensors, 7 486 183 072 B as Tencent ships it)
takes about 4.2 GB of VRAM: maya-hy4 rounds its BF16 matrices to Q8_0 at load.  This writes the same block with the
three routed-expert tensors as Q3_K and the other matrices as Q8_0, 1 686 941 344 B; maya-hy4 loads it as it is (since
v1.1.86 the plan counts a quantized block at its own size).  The type map, by each BF16 tensor's row length n:

    ffn_gate_exps / ffn_up_exps / ffn_down_exps, n % 256 == 0     Q3_K
    indexer.proj.weight (3072 x 16, 192 KiB)                      F32 (--indexer-proj q8_0: Q8_0, 51 KiB)
    every other BF16 tensor, n % 32 == 0                          Q8_0 (else F32)
    tensors that are not BF16 (norms, sinks, exp_probs_b, ...)    copied as they are

The default reproduces the file of #1295 (sha256 62b1212b...26218d).  With --indexer-proj q8_0 the file is 144 384 B
smaller (1 686 796 960 B); that variant drafted the same on an R9700 and a 3090 Ti, but the indexer's scores pick the
attended positions, and F32 costs next to nothing.

`llama-quantize` refuses the file (unknown model architecture 'hy_v4_flash'), so the rows go through ggml's own
quantizers (`ggml_quantize_chunk` in libggml-base, no importance matrix) and gguf-py writes the file; the metadata is
copied key by key.  Needs numpy, gguf-py (`pip install gguf`, or --gguf-py <llama.cpp>/gguf-py) and a libggml-base
from any llama.cpp / ggml build (.so, .dylib or .dll; --ggml-base or $GGML_BASE).  Prints each tensor's type change,
then the file's size and sha256.  Recipe and measurements: issue #1295 (Astemiir).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import pathlib
import sys

EXPERTS = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
CHUNK_ROWS = 2048   # rows a ggml_quantize_chunk call


def _load_ggml(path: str):
    if not path:
        raise SystemExit("no libggml-base: give --ggml-base or set GGML_BASE")
    p = pathlib.Path(path).resolve()   # (os.add_dll_directory wants an absolute folder)
    if os.name == "nt":
        os.add_dll_directory(str(p.parent))   # its sibling ggml DLLs
    lib = ctypes.CDLL(str(p))
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    return lib


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, type=pathlib.Path, help="the BF16 MTP block (Hy4-Flash-mtp-BF16.gguf)")
    ap.add_argument("--out", required=True, type=pathlib.Path, help="the file to write")
    ap.add_argument("--ggml-base", default=os.environ.get("GGML_BASE", ""), help="libggml-base (.so/.dylib/.dll)")
    ap.add_argument("--indexer-proj", choices=("f32", "q8_0"), default="f32", help="blk.*.indexer.proj.weight (f32)")
    ap.add_argument("--gguf-py", default="", help="a llama.cpp checkout's gguf-py folder (else the installed gguf)")
    a = ap.parse_args(argv)
    if a.gguf_py:
        sys.path.insert(0, a.gguf_py)
    import gguf
    import numpy as np

    lib = _load_ggml(a.ggml_base)
    Q = gguf.GGMLQuantizationType

    def bf16_f32(t):   # gguf-py hands BF16 out as raw uint16; t.shape is GGUF order (row length first)
        u = np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape([int(x) for x in reversed(t.shape)])

    def quant_bf16(t, qt):   # BF16 rows -> qt, CHUNK_ROWS rows at a time: only one chunk is ever widened to f32
        n = int(t.shape[0])
        raw = np.asarray(t.data).view(np.uint16).reshape(-1, n)
        rows = raw.shape[0]
        bs, ts = gguf.constants.GGML_QUANT_SIZES[qt]
        out = np.empty(rows * (n // bs) * ts, np.uint8)
        off = 0
        for r0 in range(0, rows, CHUNK_ROWS):
            k = min(CHUNK_ROWS, rows - r0)
            f32 = np.ascontiguousarray((raw[r0:r0 + k].astype(np.uint32) << 16).view(np.float32))
            off += lib.ggml_quantize_chunk(int(qt), f32.ctypes.data, out[off:].ctypes.data, 0, k, n, None)
        if off != out.nbytes:
            raise SystemExit("ggml_quantize_chunk wrote %d bytes, expected %d" % (off, out.nbytes))
        return out.reshape([int(x) for x in reversed(t.shape[1:])] + [n // bs * ts])

    r = gguf.GGUFReader(a.src)
    w = gguf.GGUFWriter(a.out, arch=r.fields[gguf.Keys.General.ARCHITECTURE].contents(), endianess=r.endianess)
    for f in r.fields.values():
        if f.name.startswith("GGUF.") or f.name == gguf.Keys.General.ARCHITECTURE:
            continue
        w.add_key_value(f.name, f.contents(), f.types[0],
                        sub_type=f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None)

    def target(t):   # the type a tensor is written as
        if t.tensor_type != Q.BF16:
            return t.tensor_type
        n = int(t.shape[0])
        if t.name.endswith(EXPERTS) and n % 256 == 0:
            return Q.Q3_K
        if t.name.endswith("indexer.proj.weight") and a.indexer_proj == "f32":
            return Q.F32
        return Q.Q8_0 if n % 32 == 0 else Q.F32

    def nbytes(t, qt):   # its size in the file, known before any data is made
        if qt == t.tensor_type:
            return int(t.data.nbytes)
        n, rows = int(t.shape[0]), int(t.n_elements) // int(t.shape[0])
        if qt == Q.F32:
            return rows * n * 4
        bs, ts = gguf.constants.GGML_QUANT_SIZES[qt]
        return rows * (n // bs) * ts

    # pass 1: the tensor infos (the header needs every size); pass 2: each tensor made and written in turn, so only one
    # is held in RAM at a time
    types = [target(t) for t in r.tensors]
    for t, qt in zip(r.tensors, types):
        # the writer takes numpy order and reverses it for the header: t.shape as is would write every matrix
        # transposed (same size, refused at load: "Q8_0 [1024, 3072, 1], expected [3072, 1024, 1]")
        w.add_tensor_info(t.name, [int(x) for x in reversed(t.shape)], np.float32, nbytes(t, qt), qt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t, qt in zip(r.tensors, types):
        if qt == t.tensor_type:
            data = t.data
        else:
            data = bf16_f32(t) if qt == Q.F32 else quant_bf16(t, qt)
        if data.nbytes != nbytes(t, qt):
            raise SystemExit("%s: %d bytes made, %d in the header" % (t.name, data.nbytes, nbytes(t, qt)))
        print("%-40s %-16s %5s -> %-5s %13d B" % (t.name, list(map(int, t.shape)), t.tensor_type.name, qt.name,
                                                  data.nbytes), flush=True)
        w.write_tensor_data(data, tensor_endianess=r.endianess)
        del data
    w.close()

    h = hashlib.sha256()
    with a.out.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    print("%s: %d B, sha256 %s" % (a.out, a.out.stat().st_size, h.hexdigest()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
