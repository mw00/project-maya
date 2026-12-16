#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# Self-contained GGUF v3 reader and writer (Python standard library + numpy only).
#
# File layout (ggml/src/gguf.cpp of the specification commit), all little endian:
#   header       : magic "GGUF", u32 version, u64 n_tensors, u64 n_kv
#   key/values   : string key, u32 value type, value
#                  (array: u32 element type, u64 count, elements; arrays of arrays are rejected)
#   tensor infos : string name, u32 n_dims, u64 ne[n_dims] (fastest dimension first),
#                  u32 ggml type, u64 offset (relative to the start of the data section)
#   padding to general.alignment (u32, power of two, default 32), then the tensor data.
#   Each tensor starts at the running total of the padded sizes of the tensors before it.
# Strings are a u64 byte length followed by the bytes (no terminator).
"""Minimal GGUF v3 reader and writer.

Writer::

    w = GGUFWriter()                      # alignment 32 (general.alignment written only if not 32)
    w.add_string("general.architecture", "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 4)
    w.add_array("qwen4exp.attention.recurrent_layers", [True, False], BOOL)
    w.add_tensor("token_embd.weight", np.zeros((640, 64), np.float32))   # ne = (64, 640)
    w.add_tensor("x.weight", raw_bytes, ggml_type="Q8_0", ne=(64, 2))
    w.write("model.gguf")

Reader::

    r = GGUFReader("model.gguf")          # mmap, read only
    r.get("general.architecture")         # python value (arrays become lists)
    t = r.tensor("token_embd.weight")     # GGUFTensor(name, ne, type, offset, nbytes, data_offset)
    r.tensor_array(t)                     # zero-copy numpy view (F32/F16/F64/I*; BF16 as uint16 bits;
                                          # block-quantized types as raw uint8 bytes)
    r.tensor_f32(t)                       # float32 copy for F32/F16/BF16/F64

Command line: ``q4gguf.py FILE`` prints the key/values and the tensor table.
"""

from __future__ import annotations

import mmap
import os
import struct
import sys
from typing import Any, Iterable, NamedTuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
KEY_ALIGNMENT = "general.alignment"
GGML_MAX_DIMS = 4
GGML_MAX_NAME = 64  # including the terminating NUL, so names have at most 63 bytes

# ---------------------------------------------------------------------------------------------
# GGUF value types
# ---------------------------------------------------------------------------------------------
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)

VALUE_TYPE_NAMES = ("UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "FLOAT32",
                    "BOOL", "STRING", "ARRAY", "UINT64", "INT64", "FLOAT64")

_NP_VALUE_DTYPE = {
    UINT8: "<u1", INT8: "<i1", UINT16: "<u2", INT16: "<i2", UINT32: "<u4", INT32: "<i4",
    FLOAT32: "<f4", BOOL: "<u1", UINT64: "<u8", INT64: "<i8", FLOAT64: "<f8",
}
_VALUE_SIZE = {t: np.dtype(d).itemsize for t, d in _NP_VALUE_DTYPE.items()}
_INT_RANGE = {
    UINT8: (0, 0xFF), INT8: (-0x80, 0x7F), UINT16: (0, 0xFFFF), INT16: (-0x8000, 0x7FFF),
    UINT32: (0, 0xFFFFFFFF), INT32: (-0x80000000, 0x7FFFFFFF),
    UINT64: (0, 0xFFFFFFFFFFFFFFFF), INT64: (-0x8000000000000000, 0x7FFFFFFFFFFFFFFF),
}
_FLOAT_TYPES = (FLOAT32, FLOAT64)

# ---------------------------------------------------------------------------------------------
# ggml tensor types: id -> (name, block size in elements, block size in bytes)
# Values from ggml_get_type_traits() of the specification commit; ids 4, 5 (removed Q4_2/Q4_3),
# 31-33 (removed Q4_0_4_4 ...), 36-38 (removed IQ4_NL_4_4 ...) are not valid in files.
# ---------------------------------------------------------------------------------------------
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}
GGML_TYPE_IDS = {name: tid for tid, (name, _, _) in GGML_TYPES.items()}

GGML_F32, GGML_F16, GGML_F64, GGML_BF16 = 0, 1, 28, 30
GGML_I8, GGML_I16, GGML_I32, GGML_I64 = 24, 25, 26, 27

# plain element types and their numpy dtype (BF16 is exposed as raw uint16 bits)
_PLAIN_DTYPE = {
    GGML_F32: "<f4", GGML_F16: "<f2", GGML_F64: "<f8", GGML_BF16: "<u2",
    GGML_I8: "<i1", GGML_I16: "<i2", GGML_I32: "<i4", GGML_I64: "<i8",
}
_FROM_NUMPY = {
    np.dtype(np.float32): GGML_F32, np.dtype(np.float16): GGML_F16, np.dtype(np.float64): GGML_F64,
    np.dtype(np.int8): GGML_I8, np.dtype(np.int16): GGML_I16, np.dtype(np.int32): GGML_I32,
    np.dtype(np.int64): GGML_I64,
}


def ggml_type_id(t: int | str) -> int:
    """Return the ggml type id for an id or a (case-insensitive) name such as "q4_k"."""
    if isinstance(t, str):
        try:
            return GGML_TYPE_IDS[t.upper()]
        except KeyError:
            raise ValueError(f"unknown ggml type name {t!r}") from None
    tid = int(t)
    if tid not in GGML_TYPES:
        raise ValueError(f"unknown ggml type id {tid}")
    return tid


def ggml_type_name(tid: int) -> str:
    return GGML_TYPES[tid][0] if tid in GGML_TYPES else f"type{tid}"


def tensor_nbytes(ne: Iterable[int], tid: int) -> int:
    """Byte size of a tensor with dimensions ne (fastest first) and ggml type tid."""
    ne = tuple(int(x) for x in ne)
    _, blck, tsize = GGML_TYPES[tid]
    if not ne or ne[0] % blck != 0:
        raise ValueError(f"ne[0] of {ne} is not a multiple of the {ggml_type_name(tid)} block size {blck}")
    n = ne[0] // blck * tsize
    for d in ne[1:]:
        n *= d
    return n


def align_up(n: int, alignment: int) -> int:
    return n + (-n % alignment)


def f32_to_bf16_bits(a: Any) -> np.ndarray:
    """float32 -> bfloat16 bit patterns, round to nearest even, NaN kept quiet (as ggml does)."""
    bits = np.ascontiguousarray(a, dtype="<f4").view("<u4").astype(np.uint64)
    is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    quiet = (bits >> 16) | 0x40
    return np.where(is_nan, quiet, rounded).astype("<u2")


def bf16_bits_to_f32(b: Any) -> np.ndarray:
    """bfloat16 bit patterns -> float32 (exact)."""
    return (np.asarray(b, dtype="<u2").astype("<u4") << 16).view("<f4")


def _encode_str(s: str | bytes) -> bytes:
    raw = s.encode("utf-8") if isinstance(s, str) else bytes(s)
    return struct.pack("<Q", len(raw)) + raw


# ---------------------------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------------------------
class GGUFWriter:
    """Collects key/values and tensors, then writes one GGUF v3 file."""

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT):
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"alignment {alignment} is not a power of two")
        self.alignment = int(alignment)
        self.kv: list[tuple[str, int, Any, int | None]] = []   # (key, type, value, array element type)
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []  # (name, ne, ggml type, data)
        self._keys: set[str] = set()
        self._names: set[str] = set()
        if self.alignment != GGUF_DEFAULT_ALIGNMENT:
            self.add_uint32(KEY_ALIGNMENT, self.alignment)

    # -- key/values ---------------------------------------------------------------------------
    @staticmethod
    def _check_scalar(value: Any, vtype: int) -> Any:
        if vtype in _INT_RANGE:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{VALUE_TYPE_NAMES[vtype]} value must be an integer, got {value!r}")
            v = int(value)
            lo, hi = _INT_RANGE[vtype]
            if not lo <= v <= hi:
                raise ValueError(f"{v} does not fit {VALUE_TYPE_NAMES[vtype]}")
            return v
        if vtype in _FLOAT_TYPES:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise TypeError(f"{VALUE_TYPE_NAMES[vtype]} value must be a number, got {value!r}")
            return float(value)
        if vtype == BOOL:
            if isinstance(value, (bool, np.bool_)) or (isinstance(value, (int, np.integer)) and int(value) in (0, 1)):
                return bool(value)
            raise TypeError(f"BOOL value must be a bool, got {value!r}")
        if vtype == STRING:
            if isinstance(value, str):
                value.encode("utf-8")  # raises on lone surrogates
                return value
            if isinstance(value, (bytes, bytearray)):
                return bytes(value)
            raise TypeError(f"STRING value must be str or bytes, got {type(value).__name__}")
        raise ValueError(f"invalid GGUF value type {vtype}")

    def add(self, key: str, value: Any, vtype: int, subtype: int | None = None) -> None:
        """Add one key/value. For ARRAY, subtype is the element type (not ARRAY)."""
        if not isinstance(key, str) or not key:
            raise ValueError("key must be a non-empty string")
        key.encode("utf-8")
        if key in self._keys:
            raise ValueError(f"duplicate key {key!r}")
        if vtype == ARRAY:
            if subtype is None or subtype == ARRAY or subtype not in range(13):
                raise ValueError(f"array {key!r} needs a scalar element type, got {subtype}")
            if isinstance(value, (str, bytes)):
                raise TypeError(f"array {key!r} needs a sequence of values")
            value = [self._check_scalar(v, subtype) for v in value]
        else:
            if subtype is not None:
                raise ValueError("subtype is only valid for ARRAY")
            value = self._check_scalar(value, vtype)
        if key == KEY_ALIGNMENT:
            if vtype != UINT32 or value <= 0 or value & (value - 1):
                raise ValueError("general.alignment must be a UINT32 power of two")
            self.alignment = value
        self._keys.add(key)
        self.kv.append((key, vtype, value, subtype))

    def add_uint8(self, key: str, v: int) -> None: self.add(key, v, UINT8)
    def add_int8(self, key: str, v: int) -> None: self.add(key, v, INT8)
    def add_uint16(self, key: str, v: int) -> None: self.add(key, v, UINT16)
    def add_int16(self, key: str, v: int) -> None: self.add(key, v, INT16)
    def add_uint32(self, key: str, v: int) -> None: self.add(key, v, UINT32)
    def add_int32(self, key: str, v: int) -> None: self.add(key, v, INT32)
    def add_uint64(self, key: str, v: int) -> None: self.add(key, v, UINT64)
    def add_int64(self, key: str, v: int) -> None: self.add(key, v, INT64)
    def add_float32(self, key: str, v: float) -> None: self.add(key, v, FLOAT32)
    def add_float64(self, key: str, v: float) -> None: self.add(key, v, FLOAT64)
    def add_bool(self, key: str, v: bool) -> None: self.add(key, v, BOOL)
    def add_string(self, key: str, v: str | bytes) -> None: self.add(key, v, STRING)

    def add_array(self, key: str, values: Iterable[Any], subtype: int) -> None:
        self.add(key, list(values), ARRAY, subtype)

    @staticmethod
    def _encode_kv(key: str, vtype: int, value: Any, subtype: int | None) -> bytes:
        out = [_encode_str(key), struct.pack("<I", vtype)]
        if vtype == ARRAY:
            out.append(struct.pack("<IQ", subtype, len(value)))
            if subtype == STRING:
                out.extend(_encode_str(s) for s in value)
            elif value:
                out.append(np.asarray(value, dtype=_NP_VALUE_DTYPE[subtype]).tobytes())
        elif vtype == STRING:
            out.append(_encode_str(value))
        else:
            out.append(np.asarray(value, dtype=_NP_VALUE_DTYPE[vtype]).tobytes())
        return b"".join(out)

    # -- tensors ------------------------------------------------------------------------------
    def add_tensor(self, name: str, data: Any, ggml_type: int | str | None = None,
                   ne: Iterable[int] | None = None) -> None:
        """Add a tensor.

        data is a numpy array (its shape is the reversed ggml ne unless ne is given) or raw
        bytes. Float arrays are converted to the requested plain type (F32, F16, BF16, F64);
        without ggml_type the type follows the dtype (float32 -> F32, float16 -> F16,
        float64 -> F64, int8..int64 -> I8..I64). A uint16 array with ggml_type BF16 is taken as
        raw bf16 bits. Raw bytes (or a uint8 array for a block-quantized or other non-plain
        type) need an explicit ggml_type and ne.
        """
        if not isinstance(name, str) or not name:
            raise ValueError("tensor name must be a non-empty string")
        if len(name.encode("utf-8")) >= GGML_MAX_NAME:
            raise ValueError(f"tensor name {name!r} is longer than {GGML_MAX_NAME - 1} bytes")
        if name in self._names:
            raise ValueError(f"duplicate tensor {name!r}")

        tid = None if ggml_type is None else ggml_type_id(ggml_type)
        if isinstance(data, (bytes, bytearray, memoryview)) or (
                isinstance(data, np.ndarray) and data.dtype == np.uint8 and tid is not None
                and tid not in _PLAIN_DTYPE):
            if tid is None or ne is None:
                raise ValueError(f"raw data for {name!r} needs ggml_type and ne")
            raw = bytes(data) if not isinstance(data, np.ndarray) else np.ascontiguousarray(data).tobytes()
            shape_ne = tuple(int(x) for x in ne)
        else:
            arr = np.asarray(data)
            if tid is None:
                if arr.dtype not in _FROM_NUMPY:
                    raise ValueError(f"cannot infer a ggml type for dtype {arr.dtype} of {name!r}")
                tid = _FROM_NUMPY[arr.dtype]
            if tid not in _PLAIN_DTYPE:
                raise ValueError(f"{name!r}: numpy data can only be stored as a plain type, "
                                 f"pass raw bytes for {ggml_type_name(tid)}")
            if tid == GGML_BF16:
                bits = arr.astype("<u2") if arr.dtype == np.uint16 else f32_to_bf16_bits(arr)
                raw = np.ascontiguousarray(bits).tobytes()
            else:
                raw = np.ascontiguousarray(arr, dtype=_PLAIN_DTYPE[tid]).tobytes()
            shape_ne = tuple(int(x) for x in reversed(arr.shape)) or (1,)
            if ne is not None:
                want = tuple(int(x) for x in ne)
                if int(np.prod(want, dtype=np.int64)) != int(np.prod(shape_ne, dtype=np.int64)):
                    raise ValueError(f"{name!r}: ne {want} does not match the array shape {arr.shape}")
                shape_ne = want

        if not 1 <= len(shape_ne) <= GGML_MAX_DIMS:
            raise ValueError(f"{name!r}: {len(shape_ne)} dimensions (1..{GGML_MAX_DIMS} allowed)")
        if any(d < 0 for d in shape_ne):
            raise ValueError(f"{name!r}: negative dimension in {shape_ne}")
        nbytes = tensor_nbytes(shape_ne, tid)
        if nbytes != len(raw):
            raise ValueError(f"{name!r}: {len(raw)} bytes of data, {ggml_type_name(tid)} {shape_ne} needs {nbytes}")
        self._names.add(name)
        self.tensors.append((name, shape_ne, tid, raw))

    # -- output -------------------------------------------------------------------------------
    def _metadata(self) -> tuple[bytes, list[int]]:
        parts = [GGUF_MAGIC, struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))]
        parts.extend(self._encode_kv(*kv) for kv in self.kv)
        offsets = []
        offset = 0
        for name, ne, tid, raw in self.tensors:
            offsets.append(offset)
            parts.append(_encode_str(name))
            parts.append(struct.pack(f"<I{len(ne)}Q", len(ne), *ne))
            parts.append(struct.pack("<IQ", tid, offset))
            offset += align_up(len(raw), self.alignment)
        return b"".join(parts), offsets

    def write(self, path: str | os.PathLike) -> int:
        """Write the file; returns its size in bytes."""
        meta, _ = self._metadata()
        with open(path, "wb") as f:
            f.write(meta)
            size = len(meta)
            if self.tensors:
                pad = align_up(size, self.alignment) - size
                f.write(b"\0" * pad)
                size += pad
            for _, _, _, raw in self.tensors:
                f.write(raw)
                pad = align_up(len(raw), self.alignment) - len(raw)
                f.write(b"\0" * pad)
                size += len(raw) + pad
        return size


# ---------------------------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------------------------
class GGUFTensor(NamedTuple):
    name: str
    ne: tuple[int, ...]       # ggml order, fastest dimension first
    type: int                 # ggml type id
    offset: int               # relative to the data section
    nbytes: int
    data_offset: int          # absolute file offset

    @property
    def type_name(self) -> str:
        return ggml_type_name(self.type)

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.ne:
            n *= d
        return n

    @property
    def shape(self) -> tuple[int, ...]:
        """numpy (row-major) shape: reversed ne."""
        return tuple(reversed(self.ne))


class GGUFReader:
    """Parses a GGUF file (v2 or v3) through a read-only mmap."""

    def __init__(self, path: str | os.PathLike):
        self.path = os.fspath(path)
        with open(self.path, "rb") as f:
            self.file_size = os.fstat(f.fileno()).st_size
            if self.file_size < 24:
                raise ValueError(f"{self.path}: too small for a GGUF header")
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._pos = 0
        try:
            self._parse()
        except (struct.error, IndexError) as e:
            self.close()
            raise ValueError(f"{self.path}: truncated or corrupt GGUF ({e})") from None
        except Exception:
            self.close()
            raise

    # -- low level ----------------------------------------------------------------------------
    def _need(self, n: int) -> None:
        if n < 0 or self._pos + n > self.file_size:
            raise ValueError(f"{self.path}: read of {n} bytes at {self._pos} runs past the end of the file")

    def _unpack(self, fmt: str) -> tuple:
        size = struct.calcsize(fmt)
        self._need(size)
        vals = struct.unpack_from(fmt, self._mm, self._pos)
        self._pos += size
        return vals

    def _read_str(self) -> str:
        (n,) = self._unpack("<Q")
        self._need(n)
        raw = self._mm[self._pos:self._pos + n]
        self._pos += n
        return raw.decode("utf-8", errors="surrogateescape")

    def _read_value(self, vtype: int) -> Any:
        if vtype == STRING:
            return self._read_str()
        if vtype not in _NP_VALUE_DTYPE:
            raise ValueError(f"{self.path}: invalid value type {vtype}")
        size = _VALUE_SIZE[vtype]
        self._need(size)
        v = np.frombuffer(self._mm, dtype=_NP_VALUE_DTYPE[vtype], count=1, offset=self._pos)[0]
        self._pos += size
        if vtype == BOOL:
            return bool(v)
        return float(v) if vtype in _FLOAT_TYPES else int(v)

    def _read_array(self, subtype: int, n: int) -> list:
        if subtype == STRING:
            return [self._read_str() for _ in range(n)]
        if subtype not in _NP_VALUE_DTYPE:
            raise ValueError(f"{self.path}: invalid array element type {subtype}")
        size = _VALUE_SIZE[subtype] * n
        self._need(size)
        arr = np.frombuffer(self._mm, dtype=_NP_VALUE_DTYPE[subtype], count=n, offset=self._pos)
        self._pos += size
        if subtype == BOOL:
            return [bool(x) for x in arr]
        return arr.tolist()

    # -- structure ----------------------------------------------------------------------------
    def _parse(self) -> None:
        magic = bytes(self._mm[0:4])
        if magic != GGUF_MAGIC:
            raise ValueError(f"{self.path}: bad magic {magic!r}")
        self._pos = 4
        (self.version,) = self._unpack("<I")
        if self.version not in (2, 3):
            raise ValueError(f"{self.path}: unsupported GGUF version {self.version}")
        self.n_tensors, self.n_kv = self._unpack("<QQ")

        self.kv: dict[str, tuple[int, Any, int | None]] = {}
        for _ in range(self.n_kv):
            key = self._read_str()
            if key in self.kv:
                raise ValueError(f"{self.path}: duplicate key {key!r}")
            (vtype,) = self._unpack("<I")
            if vtype == ARRAY:
                subtype, n = self._unpack("<IQ")
                if subtype == ARRAY:
                    raise ValueError(f"{self.path}: nested array in {key!r}")
                self.kv[key] = (ARRAY, self._read_array(subtype, n), subtype)
            else:
                self.kv[key] = (vtype, self._read_value(vtype), None)

        self.alignment = GGUF_DEFAULT_ALIGNMENT
        if KEY_ALIGNMENT in self.kv:
            vtype, value, _ = self.kv[KEY_ALIGNMENT]
            if vtype != UINT32:
                raise ValueError(f"{self.path}: general.alignment is {VALUE_TYPE_NAMES[vtype]}, not UINT32")
            if value <= 0 or value & (value - 1):
                raise ValueError(f"{self.path}: alignment {value} is not a power of two")
            self.alignment = value

        infos = []
        names: set[str] = set()
        for _ in range(self.n_tensors):
            name = self._read_str()
            if name in names:
                raise ValueError(f"{self.path}: duplicate tensor {name!r}")
            if len(name.encode("utf-8", errors="surrogateescape")) >= GGML_MAX_NAME:
                raise ValueError(f"{self.path}: tensor name {name!r} is too long")
            names.add(name)
            (n_dims,) = self._unpack("<I")
            if not 1 <= n_dims <= GGML_MAX_DIMS:
                raise ValueError(f"{self.path}: tensor {name!r} has {n_dims} dimensions")
            ne = self._unpack(f"<{n_dims}Q")
            tid, offset = self._unpack("<IQ")
            if tid not in GGML_TYPES:
                raise ValueError(f"{self.path}: tensor {name!r} has invalid ggml type {tid}")
            infos.append((name, tuple(int(x) for x in ne), tid, offset))

        self.data_start = align_up(self._pos, self.alignment) if self.n_tensors else self._pos
        self.tensors: list[GGUFTensor] = []
        self._by_name: dict[str, GGUFTensor] = {}
        expect = 0
        for name, ne, tid, offset in infos:
            nbytes = tensor_nbytes(ne, tid)
            if offset != expect:
                raise ValueError(f"{self.path}: tensor {name!r} has offset {offset}, expected {expect}")
            if self.data_start + offset + nbytes > self.file_size:
                raise ValueError(f"{self.path}: tensor {name!r} data runs past the end of the file")
            t = GGUFTensor(name, ne, tid, offset, nbytes, self.data_start + offset)
            self.tensors.append(t)
            self._by_name[name] = t
            expect = offset + align_up(nbytes, self.alignment)

    # -- key/value access ---------------------------------------------------------------------
    def __contains__(self, key: str) -> bool:
        return key in self.kv

    def keys(self) -> list[str]:
        return list(self.kv)

    def get(self, key: str, default: Any = None) -> Any:
        entry = self.kv.get(key)
        return default if entry is None else entry[1]

    def get_type(self, key: str) -> tuple[int, int | None]:
        """(value type, array element type or None)."""
        vtype, _, subtype = self.kv[key]
        return vtype, subtype

    @property
    def architecture(self) -> str | None:
        return self.get("general.architecture")

    # -- tensor access ------------------------------------------------------------------------
    def tensor(self, name: str) -> GGUFTensor:
        return self._by_name[name]

    def has_tensor(self, name: str) -> bool:
        return name in self._by_name

    def tensor_bytes(self, t: GGUFTensor | str) -> memoryview:
        if isinstance(t, str):
            t = self._by_name[t]
        return memoryview(self._mm)[t.data_offset:t.data_offset + t.nbytes]

    def tensor_array(self, t: GGUFTensor | str) -> np.ndarray:
        """Zero-copy read-only view: plain types in numpy shape, other types as raw uint8 bytes."""
        if isinstance(t, str):
            t = self._by_name[t]
        dtype = _PLAIN_DTYPE.get(t.type)
        if dtype is None:
            return np.frombuffer(self._mm, dtype=np.uint8, count=t.nbytes, offset=t.data_offset)
        return np.frombuffer(self._mm, dtype=dtype, count=t.n_elements, offset=t.data_offset).reshape(t.shape)

    def tensor_f32(self, t: GGUFTensor | str) -> np.ndarray:
        """float32 copy of an F32, F16, BF16 or F64 tensor in numpy shape."""
        if isinstance(t, str):
            t = self._by_name[t]
        a = self.tensor_array(t)
        if t.type == GGML_BF16:
            return bf16_bits_to_f32(a)
        if t.type in (GGML_F32, GGML_F16, GGML_F64):
            return a.astype(np.float32)
        raise ValueError(f"tensor {t.name!r} is {t.type_name}, not a float type")

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                pass  # numpy views are still alive; the mapping goes away with them
            self._mm = None

    def __enter__(self) -> "GGUFReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------------------------
# command line: dump a file
# ---------------------------------------------------------------------------------------------
def _short(value: Any, vtype: int, subtype: int | None, limit: int = 8) -> str:
    if vtype == ARRAY:
        head = ", ".join(repr(v) for v in value[:limit])
        more = f", ... ({len(value)} items)" if len(value) > limit else ""
        return f"[{head}{more}]"
    if vtype == STRING and len(value) > 72:
        return repr(value[:72]) + f"... ({len(value)} chars)"
    return repr(value)


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[1] in ("-h", "--help"):
        print("usage: q4gguf.py FILE", file=sys.stderr)
        return 2
    r = GGUFReader(argv[1])
    print(f"GGUF v{r.version}: {r.n_kv} key/values, {r.n_tensors} tensors, alignment {r.alignment}, "
          f"data at {r.data_start}, file {r.file_size} bytes")
    for key, (vtype, value, subtype) in r.kv.items():
        tname = VALUE_TYPE_NAMES[vtype] + (f"[{VALUE_TYPE_NAMES[subtype]}]" if vtype == ARRAY else "")
        print(f"  {key:56s} {tname:16s} {_short(value, vtype, subtype)}")
    for t in r.tensors:
        print(f"  {t.name:48s} {t.type_name:8s} {str(list(t.ne)):24s} offset {t.offset}")
    r.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
