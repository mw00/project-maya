#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Pack an EXL3 NemoChonk checkpoint into the GGUF set maya-nemochonk reads.

The source is an exllamav3 quantisation of a Mistral 5 (NemoChonk) release in the release's own tensor names, e.g.
Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw: params.json and safetensors shards in which every quantised
matrix is a set <name>.trellis / .suh / .svh / .mul1 and everything else a plain float tensor.

The output is a split GGUF in the layout of the official llama.cpp conversion (blk.N.* names, nemochonk.* keys):

  <out>-00001-of-000NN.gguf   the metadata, the tokenizer and every tensor that is not a routed expert. Quantised
                              matrices are decoded and stored as Q8_0, the engine's dense type (--dense f32 keeps
                              them exact, for tests). --dense exl3 instead keeps every quantised matrix the engine
                              can run in that form (whole 128-blocks, an integer bitrate) as it is: a 2-D EXL3 blob
                              (src/nemochonk/nc_exl3.h), a re-ordering of the source bytes like the experts, read back
                              and compared with the source; the engine runs it natively or decodes it to Q8_0 at load
                              (MAYA_NC_DENSE_EXL3). Float matrices, and quantised ones that do not fit, stay Q8_0.
  <out>-000II-of-000NN.gguf   one part a MoE block: blk.N.ffn_up_exps.weight and blk.N.ffn_down_exps.weight as EXL3
                              expert sets (src/nemochonk/nc_exl3.h). This is a re-ordering of the source bytes, not a
                              re-quantisation; every part is read back and compared with its source before it counts.

--consume deletes a source shard once every part that needs it is written and verified, so the model never needs
twice its size on disk. --keep-dense FILE first copies every tensor that is not a routed expert, untouched, into one
safetensors file, so the source can be rebuilt (and the dense part re-made at another type) without a new download.
A second run continues where the first stopped.

Stdlib + numpy. Run with python3 -I.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import exl3_format as F  # noqa: E402

GGUF_ALIGN = 32
T_F32, T_Q8_0, T_I32 = 0, 8, 26
(GV_U8, GV_I8, GV_U16, GV_I16, GV_U32, GV_I32, GV_F32, GV_BOOL, GV_STR, GV_ARR, GV_U64, GV_I64, GV_F64) = range(13)
_GV_FMT = {GV_U8: "<B", GV_I8: "<b", GV_U16: "<H", GV_I16: "<h", GV_U32: "<I", GV_I32: "<i", GV_F32: "<f",
           GV_BOOL: "<B", GV_U64: "<Q", GV_I64: "<q", GV_F64: "<d"}
ST_DTYPES = {"F32": "<f4", "F16": "<f2", "BF16": "<u2", "I16": "<i2", "I32": "<i4", "U8": "u1", "I64": "<i8"}


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


# ------------------------------------------------------------------ the source
class Source:
    """Every tensor of a directory of safetensors files; data through np.memmap. With headers_only the directory
    holds <shard>.json header dumps instead (planning only)."""

    def __init__(self, d: pathlib.Path, headers_only: bool = False):
        self.dir, self.headers_only = d, headers_only
        self.t: dict[str, tuple[str, tuple, pathlib.Path, int, int]] = {}
        self._mm: dict[pathlib.Path, np.memmap] = {}
        files = sorted(d.glob("*.safetensors.json" if headers_only else "*.safetensors"))
        if not files:
            raise SystemExit("%s: no safetensors files" % d)
        for p in files:
            if headers_only:
                raw = p.read_bytes()
                hlen = len(raw)
                hdr = json.loads(raw)
                p = p.with_suffix("")
            else:
                with p.open("rb") as f:
                    hlen = struct.unpack("<Q", f.read(8))[0]
                    hdr = json.loads(f.read(hlen))
            for name, e in hdr.items():
                if name == "__metadata__":
                    continue
                if name in self.t:
                    raise SystemExit("tensor %s is in both %s and %s" % (name, self.t[name][2].name, p.name))
                self.t[name] = (e["dtype"], tuple(e["shape"]), p, 8 + hlen + e["data_offsets"][0],
                                e["data_offsets"][1] - e["data_offsets"][0])

    def has(self, name: str) -> bool:
        return name in self.t

    def raw(self, name: str) -> np.ndarray:
        dt, shape, p, off, n = self.t[name]
        if p not in self._mm:
            self._mm[p] = np.memmap(p, dtype=np.uint8, mode="r")
        return self._mm[p][off:off + n]

    def arr(self, name: str) -> np.ndarray:
        dt, shape, _, _, _ = self.t[name]
        return self.raw(name).view(ST_DTYPES[dt]).reshape(shape)

    def f32(self, name: str) -> np.ndarray:
        dt = self.t[name][0]
        a = self.arr(name)
        if dt == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        if dt in ("F32", "F16"):
            return a.astype(np.float32)
        raise SystemExit("%s is %s, not a float tensor" % (name, dt))

    def release(self, p: pathlib.Path) -> None:
        mm = self._mm.pop(p, None)
        if mm is not None:
            del mm

    # a matrix is either <base>.weight (float) or the EXL3 set <base>.trellis / .suh / .svh / .mul1
    def is_exl3(self, base: str) -> bool:
        return (base + ".trellis") in self.t

    def has_mat(self, base: str) -> bool:
        return (base + ".weight") in self.t or self.is_exl3(base)

    def mat_shape(self, base: str) -> tuple[int, int]:
        """(n_out, n_in)."""
        if self.is_exl3(base):
            kt, nt, _ = self.t[base + ".trellis"][1]
            return nt * 16, kt * 16
        sh = self.t[base + ".weight"][1]
        return int(sh[0]), int(sh[1])

    def exl3_parts(self, base: str):
        if self.has(base + ".mul1"):
            m = int(self.arr(base + ".mul1").reshape(-1)[0]) & 0xFFFFFFFF
            if m != F.MUL1:
                raise SystemExit("%s.mul1 is 0x%08x, not the mul1 codebook 0x%08x" % (base, m, F.MUL1))
        else:
            raise SystemExit("%s has no .mul1: only the mul1 codebook is read" % base)
        return self.arr(base + ".trellis"), self.arr(base + ".suh"), self.arr(base + ".svh")

    def mat_rows(self, base: str, chunk: int = 2048):
        """Yields (row0, float32 rows [n][n_in]) of the matrix in order, decoding an EXL3 set a chunk at a time."""
        n_out, _ = self.mat_shape(base)
        if not self.is_exl3(base):
            w = self.f32(base + ".weight")
            for r0 in range(0, n_out, chunk):
                yield r0, np.ascontiguousarray(w[r0:r0 + chunk])
            return
        trellis, suh, svh = self.exl3_parts(base)
        step = max(128, chunk // 128 * 128)
        for r0 in range(0, n_out, step):
            yield r0, F.full(trellis, suh, svh, r0, min(step, n_out - r0))

    def mat(self, base: str) -> np.ndarray:
        n_out, n_in = self.mat_shape(base)
        out = np.empty((n_out, n_in), dtype=np.float32)
        for r0, rows in self.mat_rows(base):
            out[r0:r0 + rows.shape[0]] = rows
        return out


# ------------------------------------------------------------------ GGUF, streamed
def _s(b: str | bytes) -> bytes:
    b = b.encode("utf-8") if isinstance(b, str) else b
    return struct.pack("<Q", len(b)) + b


def kv(key: str, vtype: int, value) -> bytes:
    if vtype == GV_STR:
        return _s(key) + struct.pack("<I", GV_STR) + _s(value)
    if vtype == GV_ARR:
        etype, items = value
        body = b"".join(_s(x) for x in items) if etype == GV_STR else \
            b"".join(struct.pack(_GV_FMT[etype], x) for x in items)
        return _s(key) + struct.pack("<I", GV_ARR) + struct.pack("<IQ", etype, len(items)) + body
    return _s(key) + struct.pack("<I", vtype) + struct.pack(_GV_FMT[vtype], value)


def read_gguf_kvs(path: pathlib.Path, prefix: str) -> list[bytes]:
    """The raw key/value records of a GGUF whose key starts with prefix."""
    out = []
    with path.open("rb") as f:
        head = f.read(24)
        magic, ver, _nt, nkv = struct.unpack("<4sIQQ", head)
        if magic != b"GGUF":
            raise SystemExit("%s is not a GGUF file" % path)

        def rd(n):
            b = f.read(n)
            if len(b) != n:
                raise SystemExit("%s: truncated metadata" % path)
            return b

        def skip_value(t) -> bytes:
            if t == GV_STR:
                n = rd(8)
                return n + rd(struct.unpack("<Q", n)[0])
            if t == GV_ARR:
                h = rd(12)
                et, cnt = struct.unpack("<IQ", h)
                if et == GV_STR:
                    parts = [h]
                    for _ in range(cnt):
                        n = rd(8)
                        parts.append(n + rd(struct.unpack("<Q", n)[0]))
                    return b"".join(parts)
                return h + rd(cnt * struct.calcsize(_GV_FMT[et]))
            return rd(struct.calcsize(_GV_FMT[t]))

        for _ in range(nkv):
            n = rd(8)
            key = rd(struct.unpack("<Q", n)[0])
            tb = rd(4)
            val = skip_value(struct.unpack("<I", tb)[0])
            if key.decode("utf-8", "replace").startswith(prefix):
                out.append(n + key + tb + val)
    return out


class Tensor:
    def __init__(self, name: str, ne: tuple, ttype: int, nbytes: int, produce):
        self.name, self.ne, self.type, self.nbytes, self.produce = name, tuple(int(x) for x in ne), ttype, nbytes, produce
        self.verify = None          # (mm, offset): compares the written bytes with the source, or raises
        self.extra: list = []       # tensors that go with this one (a row permutation)


def write_part(path: pathlib.Path, kvs: list[bytes], tensors: list[Tensor]) -> int:
    """Writes one GGUF file; each tensor's produce(write) must write exactly nbytes. Returns the file size."""
    infos, off = [], 0
    for t in tensors:
        infos.append(_s(t.name) + struct.pack("<I", len(t.ne)) + b"".join(struct.pack("<Q", d) for d in t.ne) +
                     struct.pack("<IQ", t.type, off))
        off += (t.nbytes + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + b"".join(infos)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb", buffering=8 << 20) as f:
        f.write(head)
        f.write(b"\0" * (-len(head) % GGUF_ALIGN))
        for t in tensors:
            n0 = f.tell()
            t.produce(f.write)
            n = f.tell() - n0
            if n != t.nbytes:
                raise SystemExit("%s: wrote %d bytes, planned %d" % (t.name, n, t.nbytes))
            f.write(b"\0" * (-n % GGUF_ALIGN))
        f.flush()
        os.fsync(f.fileno())
        size = f.tell()
    return size


# ------------------------------------------------------------------ the model
def pattern_blocks(pattern: str):
    blocks = []
    for sub, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append({"mix": ch, "mix_sub": sub, "ffn": None, "ffn_sub": None})
        elif ch in "-E":
            if not blocks or blocks[-1]["ffn"] is not None:
                raise SystemExit("hybrid_layer_pattern: '%s' at %d has no mixer" % (ch, sub))
            blocks[-1]["ffn"], blocks[-1]["ffn_sub"] = ch, sub
        else:
            raise SystemExit("hybrid_layer_pattern: unknown layer kind '%s'" % ch)
    return blocks


def reorder_updates(w: np.ndarray, heads: int, hh: int) -> np.ndarray:
    rows, cols = w.shape
    return np.ascontiguousarray(w.reshape(heads, hh, rows // (heads * hh), cols).transpose(1, 0, 2, 3)
                                .reshape(rows, cols))


def reorder_src_rows(rows: int, heads: int, hh: int) -> np.ndarray:
    """reorder_updates as an index: row r of the result is row [r] of the source."""
    return reorder_updates(np.arange(rows, dtype=np.int64).reshape(rows, 1), heads, hh)[:, 0]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


class Packer:
    def __init__(self, src: Source, params: dict, dense: str):
        self.src, self.p, self.dense = src, params, dense
        self.blocks = pattern_blocks(params["hybrid_layer_pattern"])
        self.E = int(params["dim"])
        self.V = int(params["vocab_size"])
        self.moe = params["moe"]
        self.n_exp = int(self.moe["num_experts"])
        self.L = int(self.moe["expert_latent_dim"])
        self.Fx = int(self.moe["expert_hidden_dim"])
        self.stats: list[str] = []

    # where a block's tensors live: the mixer's sublayer, the FFN's own sublayer, or (MoE) the mixer's
    def key(self, b: dict, rest: str, mat: bool = False) -> str:
        for sub in (b["mix_sub"], b["ffn_sub"]):
            if sub is None:
                continue
            base = "layers.%d.%s" % (sub, rest)
            if (self.src.has_mat(base) if mat else self.src.has(base)):
                return base
        raise SystemExit("block with mixer layers.%d: no tensor %s" % (b["mix_sub"], rest))

    # ---- tensor builders
    def _f32(self, name: str, fn) -> Tensor:
        a = None

        def get():
            return np.ascontiguousarray(fn(), dtype="<f4")
        shape = self._shape_probe(fn)
        ne = tuple(reversed(shape))

        def produce(write):
            b = get()
            if tuple(b.shape) != shape:
                raise SystemExit("%s: shape %s, planned %s" % (name, b.shape, shape))
            write(b.tobytes())
        del a
        return Tensor(name, ne, T_F32, int(np.prod(shape)) * 4, produce)

    def _shape_probe(self, fn) -> tuple:
        return tuple(getattr(fn, "shape"))

    def vec(self, name: str, src_name: str, tf=None) -> Tensor:
        shape = self.src.t[src_name][1]

        def fn():
            a = self.src.f32(src_name)
            return tf(a) if tf else a
        fn.shape = shape if tf is None or not hasattr(tf, "shape") else tf.shape
        return self._f32(name, fn)

    def small(self, name: str, shape: tuple, fn) -> Tensor:
        fn.shape = tuple(shape)
        return self._f32(name, fn)

    def exl3_k2(self, base: str, quant: bool) -> int | None:
        """k2 when --dense exl3 keeps this matrix an EXL3 blob: an EXL3 set in the source of whole 128-blocks, an
        integer bitrate and a type id that holds its scale vectors (nc_exl3.h: 6 bits of header bytes a row)."""
        if self.dense != "exl3" or not quant or not self.src.is_exl3(base):
            return None
        kt, nt, words = self.src.t[base + ".trellis"][1]
        n_in, n_out = kt * 16, nt * 16
        if words % 16 or not 1 <= words // 16 <= 8 or n_in % 128 or n_out % 128 or F.hdr_for(n_in, n_out) > 63:
            return None
        return words // 8

    def exl3_matrix(self, name: str, base: str, k2: int, reorder=None) -> Tensor:
        """A quantised matrix as the engine's 2-D EXL3 blob, ne = {n_in, n_out}. reorder = (heads, hh) is
        reorder_updates on its rows (outputs): whole 128-blocks move as tile columns and svh entries, which loses
        nothing; smaller units cannot move inside a rotation block, so the blob stays in source order and an I32
        tensor <name less .weight>.row_perm gives each source row's place, applied after the product."""
        n_out, n_in = self.src.mat_shape(base)
        src_of = None                # [n_out]: the source row at each engine row
        by_block = True
        if reorder is not None:
            heads, hh = reorder
            if n_out % (heads * hh):
                raise SystemExit("%s: %d rows are no whole number of %d x %d groups" % (name, n_out, heads, hh))
            src_of = reorder_src_rows(n_out, heads, hh)
            by_block = (n_out // (heads * hh)) % 128 == 0
            if np.array_equal(src_of, np.arange(n_out)):
                src_of = None

        def parts():
            t, suh, svh = self.src.exl3_parts(base)
            if src_of is not None and by_block:
                t = np.ascontiguousarray(t[:, src_of[::16] // 16, :])
                svh = np.ascontiguousarray(svh[src_of])
            return t, suh, svh

        def produce(write):
            write(F.blob(*parts()).tobytes())
            self.stats.append("%s exl3 K=%d%s" % (name, k2 // 2, "" if src_of is None else
                                                  (", 128-blocks re-ordered" if by_block else ", row_perm")))

        st = F.stride(k2, n_in, n_out)
        out = Tensor(name, (n_in, n_out), F.type_id(k2, n_in, n_out), st, produce)

        def verify(mm, off):
            t, suh, svh = F.unblob(mm[off:off + st], k2, n_in, n_out)
            t0, suh0, svh0 = parts()
            if not (np.array_equal(t, t0) and np.array_equal(suh.view(np.uint16), np.asarray(suh0).view(np.uint16)) and
                    np.array_equal(svh.view(np.uint16), np.asarray(svh0).view(np.uint16))):
                raise SystemExit("%s differs from the source after writing" % name)
        out.verify = verify
        if src_of is not None and not by_block:
            dst_of = np.argsort(src_of).astype("<i4")      # [n_out]: the engine row of each source row
            pname = name[:-len(".weight")] + ".row_perm"
            perm = Tensor(pname, (n_out,), T_I32, 4 * n_out, lambda write: write(dst_of.tobytes()))

            def verify_perm(mm, off):
                if not np.array_equal(np.frombuffer(bytes(mm[off:off + 4 * n_out]), dtype="<i4"), dst_of):
                    raise SystemExit("%s differs after writing" % pname)
            perm.verify = verify_perm
            out.extra.append(perm)
        return out

    def matrix(self, name: str, base: str, quant: bool = True, tf=None, shape=None, reorder=None) -> Tensor:
        """A matrix [n_out][n_in] as GGUF ne = {n_in, n_out}: Q8_0 (or F32; or, --dense exl3, the source's EXL3 set
        as a blob). tf maps the whole float matrix; reorder = (heads, hh) is reorder_updates on its rows."""
        k2 = self.exl3_k2(base, quant) if tf is None and shape is None else None
        if k2 is not None:
            return self.exl3_matrix(name, base, k2, reorder)
        if reorder is not None:
            if tf is not None:
                raise SystemExit("%s: tf and reorder" % name)
            tf = lambda w, r=reorder: reorder_updates(w, r[0], r[1])  # noqa: E731
        n_out, n_in = shape if shape is not None else self.src.mat_shape(base)
        q8 = quant and self.dense in ("q8_0", "exl3")
        if q8 and n_in % 32:
            raise SystemExit("%s: a row of %d is no whole number of Q8_0 blocks" % (name, n_in))
        nbytes = n_out * (n_in // 32 * 34 if q8 else n_in * 4)

        def produce(write):
            err2 = ref2 = 0.0
            rows_iter = [(0, tf(self.src.mat(base)))] if tf is not None else self.src.mat_rows(base)
            done = 0
            for r0, rows in rows_iter:
                if rows.shape[1] != n_in or r0 != done:
                    raise SystemExit("%s: rows of %d at %d, planned %d at %d" % (name, rows.shape[1], r0, n_in, done))
                if q8:
                    for c0 in range(0, rows.shape[0], 4096):
                        part = rows[c0:c0 + 4096]
                        q = F.q8_0(part)
                        d = F.deq8_0(q, n_in) - part
                        err2 += float(np.sum(d.astype(np.float64) ** 2))
                        ref2 += float(np.sum(part.astype(np.float64) ** 2))
                        write(q.tobytes())
                else:
                    write(np.ascontiguousarray(rows, dtype="<f4").tobytes())
                done += rows.shape[0]
            if done != n_out:
                raise SystemExit("%s: %d rows, planned %d" % (name, done, n_out))
            if q8 and ref2 > 0:
                self.stats.append("%s q8_0 rel-rms-err %.3e" % (name, (err2 / ref2) ** 0.5))
        return Tensor(name, (n_in, n_out), T_Q8_0 if q8 else T_F32, nbytes, produce)

    # ---- the plan
    def metadata(self, tok_kvs: list[bytes], source_note: str) -> list[bytes]:
        p, moe, dsa, gdp = self.p, self.moe, self.p["dsa"], self.p["gdp"]
        B = self.blocks
        out = [
            kv("general.architecture", GV_STR, "nemochonk"),
            kv("general.type", GV_STR, "model"),
            kv("general.name", GV_STR, source_note),
            kv("general.quantization_version", GV_U32, 2),
            kv("nemochonk.block_count", GV_U32, len(B)),
            kv("nemochonk.context_length", GV_U32, int(p["max_position_embeddings"])),
            kv("nemochonk.embedding_length", GV_U32, self.E),
            kv("nemochonk.feed_forward_length", GV_ARR,
               (GV_I32, [int(p["hidden_dim"]) if b["ffn"] == "-" else 0 for b in B])),
            kv("nemochonk.attention.head_count", GV_U32, int(p["n_heads"])),
            kv("nemochonk.attention.head_count_kv", GV_ARR,
               (GV_I32, [0 if b["mix"] == "M" else int(p["n_kv_heads"]) for b in B])),
            kv("nemochonk.rope.freq_base", GV_F32, float(p["rope_theta"])),
            kv("nemochonk.attention.layer_norm_rms_epsilon", GV_F32, float(p["norm_eps"])),
            kv("nemochonk.attention.key_length", GV_U32, int(p["head_dim"])),
            kv("nemochonk.attention.value_length", GV_U32, int(p["head_dim"])),
            kv("nemochonk.expert_count", GV_U32, self.n_exp),
            kv("nemochonk.expert_used_count", GV_U32, int(moe["num_experts_per_tok"])),
            kv("nemochonk.expert_shared_count", GV_U32, int(moe["num_shared_experts"])),
            kv("nemochonk.expert_feed_forward_length", GV_ARR,
               (GV_I32, [self.Fx if b["ffn"] == "E" else 0 for b in B])),
            kv("nemochonk.expert_weights_scale", GV_F32, float(moe["routed_scale"])),
            kv("nemochonk.expert_weights_norm", GV_BOOL, 1),
            kv("nemochonk.expert_gating_func", GV_U32, 2),
            kv("nemochonk.moe_latent_size", GV_U32, self.L),
            kv("nemochonk.attention.indexer.head_count", GV_U32, int(dsa["n_heads"])),
            kv("nemochonk.attention.indexer.key_length", GV_U32, int(dsa["head_dim"])),
            kv("nemochonk.attention.indexer.top_k", GV_U32, int(dsa["topk"])),
            kv("nemochonk.attention.layer_norm_epsilon", GV_F32, float(dsa["norm_eps"])),
            kv("nemochonk.ssm.conv_kernel", GV_U32, int(gdp["conv_kernel_size"])),
            kv("nemochonk.ssm.group_count", GV_U32, int(gdp["n_qk_heads"])),
            kv("nemochonk.ssm.state_size", GV_U32, int(gdp["qk_head_dim"])),
            kv("nemochonk.ssm.time_step_rank", GV_U32, int(gdp["n_v_heads"])),
            kv("nemochonk.ssm.inner_size", GV_U32, int(gdp["n_v_heads"]) * int(gdp["v_head_dim"])),
            kv("nemochonk.router_bias_space", GV_STR, str(moe["router_bias_space"])),
        ]
        lb = (gdp.get("decay") or {}).get("lower_bound")
        if lb is not None:
            out.append(kv("nemochonk.ssm.decay_min", GV_F32, float(lb)))
        out += [
            kv("nemochonk.hyper_connection.count", GV_U32,
               int(p["residual"]["wide_residual"]["num_residuals"])),
            kv("nemochonk.vocab_size", GV_U32, self.V),
            kv("nemochonk.exl3.dense", GV_STR, self.dense),
        ]
        return out + tok_kvs

    def dense_tensors(self) -> list[Tensor]:
        s, p = self.src, self.p
        E, V = self.E, self.V
        gdp, dsa = p["gdp"], p["dsa"]
        hk, hv, hh = int(gdp["n_qk_heads"]), int(gdp["n_v_heads"]), int(gdp["num_householder"])
        S = int(p["residual"]["wide_residual"]["num_residuals"])
        max_forget = float(p["residual"]["wide_residual"]["retention"]["max_forget"])
        T: list[Tensor] = []

        def sig_vec(name, src_name, scale=1.0):
            T.append(self.small(name, (S,), lambda: scale * sigmoid(s.f32(src_name))))

        def mix(name, src_name):
            T.append(self.small(name, (S, S), lambda: np.diag(
                1.0 - max_forget / (1.0 + np.exp(s.f32(src_name).astype(np.float64))))))

        T.append(self.matrix("token_embd.weight", "tok_embeddings"))
        T.append(self.matrix("output.weight", "output"))
        T.append(self.vec("output_norm.weight", "norm.weight"))
        sig_vec("hc_head_read.weight", "wide_residual_readout.read_logit")
        for bi, b in enumerate(self.blocks):
            g = "blk.%d." % bi
            k = lambda rest, mat=False, b=b: self.key(b, rest, mat)  # noqa: E731
            T.append(self.vec(g + "attn_norm.weight", k("attention_norm.weight")))
            sig_vec(g + "hc_attn_read.weight", k("attention_connection.reader.read_logit"))
            sig_vec(g + "hc_attn_write.weight", k("attention_connection.writer.write_logit"), 2.0)
            mix(g + "hc_attn_mix.weight", k("attention_connection.writer.discount.retention_logit"))
            if b["mix"] == "M":
                T.append(self.matrix(g + "attn_q.weight", k("attention.wq", True)))
                T.append(self.matrix(g + "attn_k.weight", k("attention.wk", True), reorder=(hk, hh)))
                T.append(self.matrix(g + "attn_v.weight", k("attention.wv", True), reorder=(hv, hh)))
                T.append(self.matrix(g + "attn_gate.weight", k("attention.wo_gate", True)))
                T.append(self.matrix(g + "attn_output.weight", k("attention.wo", True)))
                qn, kn, vn = (k("attention.%s_conv1d.weight" % c) for c in "qkv")
                rows = s.t[qn][1][0] + s.t[kn][1][0] + s.t[vn][1][0]
                ck = s.t[qn][1][1]
                T.append(self.small(g + "ssm_conv1d.weight", (rows, ck), lambda qn=qn, kn=kn, vn=vn: np.concatenate(
                    [s.f32(qn), reorder_updates(s.f32(kn), hk, hh), reorder_updates(s.f32(vn), hv, hh)], axis=0)))
                T.append(self.matrix(g + "ssm_alpha.weight", k("attention.w_decay", True)))
                T.append(self.matrix(g + "ssm_beta.weight", k("attention.w_beta", True), reorder=(hv, hh)))
                an = k("attention.decay.A_log")
                T.append(self.small(g + "ssm_a.weight", s.t[an][1],
                                    lambda an=an: -np.exp(s.f32(an).astype(np.float64))))
                T.append(self.vec(g + "ssm_dt.bias", k("attention.decay.dt_bias")))
                T.append(self.vec(g + "ssm_norm.weight", k("attention.o_norm.weight")))
            else:
                T.append(self.matrix(g + "attn_q.weight", k("attention.wq", True)))
                T.append(self.matrix(g + "attn_k.weight", k("attention.wk", True)))
                T.append(self.matrix(g + "attn_v.weight", k("attention.wv", True)))
                T.append(self.matrix(g + "attn_output.weight", k("attention.wo", True)))
                T.append(self.vec(g + "indexer.q_norm.weight", k("attention.indexer.q_input_norm.weight")))
                T.append(self.vec(g + "indexer.q_norm.bias", k("attention.indexer.q_input_norm.bias")))
                T.append(self.vec(g + "indexer.k_norm.weight", k("attention.indexer.k_norm.weight")))
                T.append(self.vec(g + "indexer.k_norm.bias", k("attention.indexer.k_norm.bias")))
                T.append(self.matrix(g + "indexer.attn_q_b.weight", k("attention.indexer.wq_b", True)))
                T.append(self.matrix(g + "indexer.attn_k.weight", k("attention.indexer.wk", True)))
                T.append(self.matrix(g + "indexer.proj.weight", k("attention.indexer.weights_proj", True),
                                     quant=False))
            if b["ffn"] is None:
                continue
            T.append(self.vec(g + "ffn_norm.weight", k("ffn_norm.weight")))
            sig_vec(g + "hc_ffn_read.weight", k("ffn_connection.reader.read_logit"))
            sig_vec(g + "hc_ffn_write.weight", k("ffn_connection.writer.write_logit"), 2.0)
            mix(g + "hc_ffn_mix.weight", k("ffn_connection.writer.discount.retention_logit"))
            if b["ffn"] == "-":
                T.append(self.matrix(g + "ffn_up.weight", k("ffn.ffn.w1", True)))
                T.append(self.matrix(g + "ffn_down.weight", k("ffn.ffn.w2", True)))
                continue
            sig_vec(g + "hc_moe_read.weight", k("shortcut_moe_reader.read_logit"))
            T.append(self.vec(g + "ffn_pre_exp_norm.weight", k("shortcut_moe_pre_norm.weight")))
            T.append(self.matrix(g + "ffn_gate_inp.weight", k("gate", True), quant=False))
            T.append(self.vec(g + "exp_probs_b.bias", k("router_biases")))
            T.append(self.matrix(g + "ffn_latent_down.weight", k("routed_expert_down_proj", True)))
            T.append(self.matrix(g + "ffn_latent_up.weight", k("routed_expert_up_proj", True)))
            T.append(self.vec(g + "ffn_routed_norm.weight", k("routed_expert_norm.weight")))
            T.append(self.matrix(g + "ffn_up_shexp.weight", k("shared_experts.w1", True)))
            T.append(self.matrix(g + "ffn_down_shexp.weight", k("shared_experts.w2", True)))
        del E, V, dsa
        return [x for t in T for x in [t] + t.extra]

    def moe_blocks(self) -> list[int]:
        return [bi for bi, b in enumerate(self.blocks) if b["ffn"] == "E"]

    def expert_base(self, bi: int, e: int, w: str) -> str:
        b = self.blocks[bi]
        for sub in (b["mix_sub"], b["ffn_sub"]):
            base = "layers.%d.experts.%d.%s" % (sub, e, w)
            if self.src.is_exl3(base):
                return base
        raise SystemExit("blk.%d: expert %d %s is not an EXL3 set in the source" % (bi, e, w))

    def expert_k2(self, bi: int) -> tuple[int, int]:
        """(k2 of the up matrices, k2 of the down matrices) of a MoE block; every expert must agree."""
        out = []
        for w, n_in, n_out in (("w1", self.L, self.Fx), ("w2", self.Fx, self.L)):
            k2s = set()
            for e in range(self.n_exp):
                kt, nt, words = self.src.t[self.expert_base(bi, e, w) + ".trellis"][1]
                if (kt * 16, nt * 16) != (n_in, n_out):
                    raise SystemExit("blk.%d expert %d %s is %dx%d, expected %dx%d" %
                                     (bi, e, w, kt * 16, nt * 16, n_in, n_out))
                k2s.add(F.k2_of(words, "blk.%d expert %d %s" % (bi, e, w)))
            if len(k2s) != 1:
                raise SystemExit("blk.%d %s: the experts differ in bitrate (%s); the engine needs one a layer" %
                                 (bi, w, sorted(k2s)))
            out.append(k2s.pop())
        return out[0], out[1]

    def expert_shards(self, bi: int) -> set:
        return {self.src.t[self.expert_base(bi, e, w) + part][2]
                for e in range(self.n_exp) for w in ("w1", "w2") for part in (".trellis", ".suh", ".svh", ".mul1")}

    def expert_tensors(self, bi: int, k2: tuple[int, int]) -> list[Tensor]:
        out = []
        for (gname, w, n_in, n_out), kk in zip((("ffn_up_exps", "w1", self.L, self.Fx),
                                                 ("ffn_down_exps", "w2", self.Fx, self.L)), k2):
            st = F.stride(kk, n_in, n_out)

            def produce(write, w=w, n_in=n_in, n_out=n_out):
                for e in range(self.n_exp):
                    write(F.blob(*self.src.exl3_parts(self.expert_base(bi, e, w))).tobytes())
            out.append(Tensor("blk.%d.%s.weight" % (bi, gname), (n_in, n_out, self.n_exp),
                              F.type_id(kk, n_in, n_out), st * self.n_exp, produce))
        return out

    def verify_expert_part(self, path: pathlib.Path, bi: int, k2: tuple[int, int], data_off: list[int]) -> None:
        """Reads the written part back and compares every expert, byte for byte, with the source."""
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        try:
            for (w, n_in, n_out), kk, off in zip((("w1", self.L, self.Fx), ("w2", self.Fx, self.L)), k2, data_off):
                st = F.stride(kk, n_in, n_out)
                for e in range(self.n_exp):
                    t, suh, svh = F.unblob(mm[off + e * st:off + (e + 1) * st], kk, n_in, n_out)
                    t0, suh0, svh0 = self.src.exl3_parts(self.expert_base(bi, e, w))
                    if not (np.array_equal(t, t0) and np.array_equal(suh.view(np.uint16), suh0.view(np.uint16)) and
                            np.array_equal(svh.view(np.uint16), svh0.view(np.uint16))):
                        raise SystemExit("%s: blk.%d expert %d %s differs from the source after writing" %
                                         (path.name, bi, e, w))
        finally:
            del mm


def tensor_data_offsets(kvs: list[bytes], tensors: list[Tensor]) -> list[int]:
    n = 24 + sum(len(k) for k in kvs)
    off, rel = [], 0
    for t in tensors:
        n += 8 + len(t.name.encode()) + 4 + 8 * len(t.ne) + 12
        off.append(rel)
        rel += (t.nbytes + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
    base = (n + GGUF_ALIGN - 1) // GGUF_ALIGN * GGUF_ALIGN
    return [base + o for o in off]


def tiny_tokenizer_kvs(V: int) -> list[bytes]:
    toks = ["<unk>", "<s>", "</s>"] + ["<t%d>" % i for i in range(3, V)]
    return [
        kv("tokenizer.ggml.model", GV_STR, "gpt2"),
        kv("tokenizer.ggml.pre", GV_STR, "tekken-num3"),
        kv("tokenizer.ggml.tokens", GV_ARR, (GV_STR, toks)),
        kv("tokenizer.ggml.merges", GV_ARR, (GV_STR, [])),
        kv("tokenizer.ggml.token_type", GV_ARR, (GV_I32, [3, 3, 3] + [1] * (V - 3))),
        kv("tokenizer.ggml.bos_token_id", GV_U32, 1),
        kv("tokenizer.ggml.eos_token_id", GV_U32, 2),
        kv("tokenizer.ggml.unknown_token_id", GV_U32, 0),
        kv("tokenizer.ggml.padding_token_id", GV_U32, 11 if V > 11 else 0),
        kv("tokenizer.ggml.add_bos_token", GV_BOOL, 1),
        kv("tokenizer.ggml.add_eos_token", GV_BOOL, 0),
        kv("tokenizer.chat_template", GV_STR, "{{ messages }}"),
    ]


def keep_dense(src: Source, path: pathlib.Path) -> None:
    """Every tensor that is not a routed expert, untouched, in one safetensors file."""
    names = sorted(n for n in src.t if ".experts." not in n or ".shared_experts." in n)
    hdr, off = {"__metadata__": {"format": "pt", "note": "non-expert tensors kept by tools/nemochonk/pack_exl3.py"}}, 0
    for n in names:
        dt, shape, _, _, nb = src.t[n]
        hdr[n] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb", buffering=8 << 20) as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for n in names:
            f.write(src.raw(n).tobytes())
        f.flush()
        os.fsync(f.fileno())
    with tmp.open("rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        got = json.loads(f.read(hl))
    if set(got) - {"__metadata__"} != set(names) or tmp.stat().st_size != 8 + len(hb) + off:
        raise SystemExit("%s: the kept dense file did not read back" % path)
    mm = np.memmap(tmp, dtype=np.uint8, mode="r")
    for n in names:
        a, b = got[n]["data_offsets"]
        if not np.array_equal(mm[8 + len(hb) + a:8 + len(hb) + b], src.raw(n)):
            raise SystemExit("%s: tensor %s differs from the source after writing" % (path, n))
    del mm
    tmp.replace(path)
    log("kept %d non-expert tensors, %.2f GiB, in %s (verified)" % (len(names), off / 2 ** 30, path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=pathlib.Path, help="directory with params.json and the safetensors shards")
    ap.add_argument("out", type=pathlib.Path, help="output prefix: <out>-00001-of-000NN.gguf ...")
    ap.add_argument("--dense", choices=("q8_0", "f32", "exl3"), default="q8_0",
                    help="exl3: quantised matrices stay EXL3 blobs where the engine can run them, Q8_0 otherwise")
    ap.add_argument("--meta-from", type=pathlib.Path,
                    help="a GGUF of the same model to copy the tokenizer.* keys from (any official one)")
    ap.add_argument("--tiny-tokenizer", action="store_true", help="synthetic tokenizer keys (test models)")
    ap.add_argument("--name", default=None, help="general.name")
    ap.add_argument("--consume", action="store_true",
                    help="delete each source shard once every part that needs it is written and verified")
    ap.add_argument("--keep-dense", type=pathlib.Path,
                    help="first copy every non-expert tensor, untouched, into this safetensors file")
    ap.add_argument("--plan", action="store_true", help="print the plan and stop")
    ap.add_argument("--headers", action="store_true",
                    help="source holds <shard>.safetensors.json header dumps (with --plan)")
    a = ap.parse_args()

    params = json.loads((a.source / "params.json").read_text())
    state_path = a.out.with_name(a.out.name + ".pack-state.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    if a.headers and not a.plan:
        raise SystemExit("--headers is for --plan")
    src = Source(a.source, headers_only=a.headers)
    pk = Packer(src, params, a.dense)
    moe_blocks = pk.moe_blocks()
    n_parts = 1 + len(moe_blocks)

    def part_path(i: int) -> pathlib.Path:
        return a.out.with_name("%s-%05d-of-%05d.gguf" % (a.out.name, i, n_parts))

    # a block's bitrates: from the source, or from the state once --consume has removed its shards
    k2s = {int(k): tuple(v) for k, v in state.get("k2", {}).items()}
    done = set(state.get("done", []))
    for bi in moe_blocks:
        if bi not in k2s:
            if ("p%d" % (2 + moe_blocks.index(bi))) in done:
                raise SystemExit("state file %s lists part of blk.%d as done but not its bitrate" % (state_path, bi))
            k2s[bi] = pk.expert_k2(bi)
    dense = pk.dense_tensors() if "p1" not in done else []
    exp = {bi: pk.expert_tensors(bi, k2s[bi]) for bi in moe_blocks}
    n_dense = state.get("n_dense", len(dense))
    n_total = n_dense + 2 * len(moe_blocks)

    if a.plan:
        for t in dense:
            kind = {T_Q8_0: "q8_0", T_F32: "f32", T_I32: "i32"}.get(t.type, "exl3:0x%x" % t.type)
            print("%-44s %-22s %s %d" % (t.name, list(t.ne), kind, t.nbytes))
        for bi in moe_blocks:
            for t in exp[bi]:
                print("%-44s %-22s exl3:0x%x %d" % (t.name, list(t.ne), t.type, t.nbytes))
        tot_d, tot_e = sum(t.nbytes for t in dense), sum(t.nbytes for bi in moe_blocks for t in exp[bi])
        print("# %d tensors in %d parts: dense %.2f GiB, experts %.2f GiB" %
              (n_total, n_parts, tot_d / 2 ** 30, tot_e / 2 ** 30))
        return 0

    a.out.parent.mkdir(parents=True, exist_ok=True)

    def save_state():
        state.update({"k2": {str(k): list(v) for k, v in k2s.items()}, "done": sorted(done), "n_dense": n_dense})
        tmp = state_path.with_name(state_path.name + ".tmp")
        tmp.write_text(json.dumps(state, indent=1) + "\n")
        tmp.replace(state_path)

    save_state()
    split = lambda i: [kv("split.no", GV_U16, i - 1), kv("split.count", GV_U16, n_parts),  # noqa: E731
                       kv("split.tensors.count", GV_I32, n_total)]

    if a.keep_dense and "keep" not in done:
        keep_dense(src, a.keep_dense)
        done.add("keep")
        save_state()

    if "p1" not in done:
        if a.tiny_tokenizer:
            tok = tiny_tokenizer_kvs(pk.V)
        elif a.meta_from:
            tok = read_gguf_kvs(a.meta_from, "tokenizer.")
            if not tok:
                raise SystemExit("%s has no tokenizer.* keys" % a.meta_from)
        else:
            raise SystemExit("give --meta-from GGUF (the tokenizer keys) or --tiny-tokenizer")
        name = a.name or ("%s EXL3 (%s dense)" % (a.source.resolve().name, a.dense))
        kvs = pk.metadata(tok, name) + split(1)
        t0 = time.time()
        size = write_part(part_path(1), kvs, dense)
        tmp1 = part_path(1).with_name(part_path(1).name + ".tmp")
        n_ver = 0
        if any(t.verify for t in dense):
            mm = np.memmap(tmp1, dtype=np.uint8, mode="r")
            try:
                for t, off in zip(dense, tensor_data_offsets(kvs, dense)):
                    if t.verify:
                        t.verify(mm, off)
                        n_ver += 1
            finally:
                del mm
        tmp1.replace(part_path(1))
        log("part 1: %d tensors, %.2f GiB, %.0f s%s" % (len(dense), size / 2 ** 30, time.time() - t0,
                                                      ", %d EXL3 tensors verified against the source" % n_ver
                                                      if n_ver else ""))
        (a.out.with_name(a.out.name + ".dense-stats.txt")).write_text("\n".join(pk.stats) + "\n")
        done.add("p1")
        save_state()

    # the shards the remaining parts still need
    need = {bi: pk.expert_shards(bi) for bi in moe_blocks if ("p%d" % (2 + moe_blocks.index(bi))) not in done}
    for i, bi in enumerate(moe_blocks, start=2):
        tag = "p%d" % i
        if tag in done:
            continue
        t0 = time.time()
        kvs = split(i)
        tmp = part_path(i).with_name(part_path(i).name + ".tmp")
        size = write_part(part_path(i), kvs, exp[bi])
        pk.verify_expert_part(tmp, bi, k2s[bi], tensor_data_offsets(kvs, exp[bi]))
        tmp.replace(part_path(i))
        done.add(tag)
        save_state()
        mine = need.pop(bi)
        freed = 0
        if a.consume:
            for p in sorted(mine):
                if any(p in v for v in need.values()):
                    continue
                src.release(p)
                freed += p.stat().st_size
                p.unlink()
        log("part %d (blk.%d): %.2f GiB, verified against the source, %.0f s%s" %
            (i, bi, size / 2 ** 30, time.time() - t0, ", freed %.2f GiB of source" % (freed / 2 ** 30) if freed else ""))
    log("done: %s" % part_path(1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
