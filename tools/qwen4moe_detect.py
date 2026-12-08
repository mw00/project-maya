#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# Which engine runs a qwen4exp GGUF (docs/QWEN4MOE_PLAN.md, item 2.3): a Qwen4 MoE model (the qwen4moe engine), a
# Qwen3.8 model (it stays on Maya's Qwen3.8 engine), a dense Qwen4 (refused), or a file that is no model at all.
#
# The facts it reads, each from the specification:
#   - GGUF layout (ggml/src/gguf.cpp), little endian: "GGUF", u32 version (2 or 3), i64 tensor count, i64 key/value
#     count; a key/value is a string key, a u32 value type and the value (an array: u32 element type, u64 count, the
#     elements); a tensor info is a string name, u32 n_dims, i64 ne[n_dims], u32 ggml type, u64 offset. A string is a
#     u64 byte count and the bytes. Then padding to general.alignment (default 32) and the tensor data, never read here.
#     gguf.cpp's limits hold: a key is not empty and has no NUL byte, a string is at most 1 GiB, an array has at most
#     2^30 elements and fits in what is left of the file (a string takes at least its 8-byte count), a tensor name is
#     at most 63 bytes (GGML_MAX_NAME 64) without a NUL byte.
#   - numbered parts (src/llama.cpp llama_split_path, tools/gguf-split): <prefix>-%05d-of-%05d.gguf; split.no (0 in the
#     first part), split.count, split.tensors.count; the key/values live in the first part, the tensors in any part.
#   - trunk layers (src/llama-hparams.cpp n_layer()): block_count - nextn_predict_layers (0 when absent).
#   - an MTP-only file (src/llama-model.cpp nextn_flags): no first trunk layer; qwen4exp probes blk.0.hc_attn_norm.
#   - a PLE table (src/llama-model-loader.cpp is_ple_only): exactly one tensor, per_layer_token_embd.weight.
#   - tokenizer.ggml.pre "qwen4" (src/llama-vocab.cpp); the converter writes it only when tokenizer.json has
#     ignore_merges, so it is a hint, not a rule.
#   - the template probe of common/parsers/qwen3-coder.cpp: with "<think>" in the template, a user turn "x" and
#     enable_thinking false, the generation prompt (the render with add_generation_prompt less its common prefix with
#     the render without) ends in "<think></think>"; a template that cannot render so gives no signal. It is a render:
#     without jinja2 this signal is not tried (the log line says so), as a template's text cannot tell what its
#     conditions render. The same file adds "<|im_start|>tool\n" as Qwen4's tool turn.
#   - dense: the converter writes expert_count only for a MoE model; src/models/qwen4exp.cpp loads blk.N.ffn_gate_inp
#     on every MoE layer and a dense FFN when expert_count is 0.
"""Qwen4 detection: which engine runs a qwen4exp GGUF, read from its header alone.

    import qwen4moe_detect as D
    d = D.detect("Qwen4-35B-A3B-Q4_K_M.gguf")      # one file, or the first part of a split model
    d.kind      # D.QWEN4MOE, D.QWEN38, D.DENSE (refused), or a file that is no model (D.MTP_ONLY, D.PLE_TABLE, ...)
    d.family    # "qwen4moe", "qwen" (Maya's Qwen3.8 engine) or None
    d.line()    # one line for Maya's log, naming the signal that decided
    D.scan(folder)                                   # every GGUF of a folder, a split model once (its first part)
    D.qwen4_models(folder)                           # its Qwen4 models, one level of subfolders included (a download
                                                     # with a folder per quant): what choose_family routes to qwen4moe
    D.mtp_heads(d)                                   # the mtp-*.gguf files that fit the model d

The header reader (GGUFHeader, GGUFModel) is the Python standard library only and reads every key/value and tensor
info but never tensor data, so it is quick on a model of any size; it never buffers more than MAX_HEADER_BYTES, and a
damaged file raises GGUFError with the reason, never another exception. The template probe renders with jinja2; without
jinja2 that signal is not tried.

Command line::

    qwen4moe_detect.py [--json] [--all-signals] [--dump] PATH...     (PATH: a .gguf file or a folder)
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, NamedTuple, NoReturn

ARCH = "qwen4exp"
QWEN38_TRUNK_LAYERS = 48                 # Qwen3.8-Flash-Next (a Qwen3.8 file with its MTP block says block_count 49)

TRUNK_PROBE = "blk.0.hc_attn_norm.weight"          # the first trunk layer (what llama.cpp probes for an MTP-only file)
MOE_PROBE = "blk.0.ffn_gate_inp.weight"            # the router of the first layer: absent in a dense file
PLE_TABLE_TENSOR = "per_layer_token_embd.weight"   # alone in its file: a PLE table

# what a file is
QWEN4MOE = "qwen4moe"        # a Qwen4 MoE model: the qwen4moe engine
QWEN38 = "qwen3.8"           # a Qwen3.8 model: Maya's Qwen3.8 engine (family "qwen")
DENSE = "dense"              # a dense qwen4exp model (Qwen4ForCausalLM): refused (plan, decision 3)
MTP_ONLY = "mtp-only"        # the MTP (NextN) layer alone: goes with its model, never listed or loaded as one
PLE_TABLE = "ple-table"      # per_layer_token_embd.weight alone (a qwen4exp file, or one with no architecture key)
PART = "part"                # a numbered part other than the first: read through the first part
NO_TENSORS = "no-tensors"    # key/values only (a vocabulary or metadata file)
NOT_A_MODEL = "not-a-model"  # qwen4exp tensors without a first trunk layer, and no MTP layer either
OTHER = "other"              # another architecture: not decided here
INVALID = "invalid"          # not a GGUF this reader takes, or a qwen4exp file without a usable block_count

MODEL_KINDS = (QWEN4MOE, QWEN38, DENSE)
FAMILY = {QWEN4MOE: "qwen4moe", QWEN38: "qwen"}    # maya.py's family names

# the Qwen4 signals, in the order they are tried (the first one that holds decides)
SIG_PRE = "pre"                      # tokenizer.ggml.pre is "qwen4"
SIG_THINK = "template-think"         # the template's thinking-off generation prompt ends in <think></think> (rendered)
SIG_TOOL = "template-tool"           # the template has the <|im_start|>tool turn
SIG_TRUNK = "trunk"                  # trunk layers other than Qwen3.8's 48

# how the chat template's think probe went (Detection.probe; None when an earlier signal decided)
PROBE_RENDERED = "rendered"          # rendered with jinja2
PROBE_UNRENDERABLE = "unrenderable"  # the template does not render the probe: no signal (as llama.cpp's probe)
PROBE_NO_JINJA2 = "no-jinja2"        # jinja2 is not installed: not rendered, no signal
PROBE_NO_THINK = "no-think"          # no <think> in the template: the probe does not run (nor does llama.cpp's)
PROBE_NO_TEMPLATE = "no-template"    # no tokenizer.chat_template

# ---------------------------------------------------------------------------------------------------------------------
# the GGUF header
# ---------------------------------------------------------------------------------------------------------------------
UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
TYPE_NAMES = ("u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "string", "array", "u64", "i64", "f64")
_FORMAT = {UINT8: "B", INT8: "b", UINT16: "H", INT16: "h", UINT32: "I", INT32: "i", FLOAT32: "f", BOOL: "?",
           UINT64: "Q", INT64: "q", FLOAT64: "d"}
_SIZE = {t: struct.calcsize("<" + f) for t, f in _FORMAT.items()}
_INTEGER_TYPES = (UINT8, INT8, UINT16, INT16, UINT32, INT32, UINT64, INT64)

_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_ARRAY_HEAD = struct.Struct("<IQ")
_TYPE_OFFSET = struct.Struct("<IQ")
_FILE_HEAD = struct.Struct("<4sIqq")

DEFAULT_ALIGNMENT = 32
MAX_DIMS = 4                       # GGML_MAX_DIMS
MAX_STRING_BYTES = 1 << 30         # gguf.cpp GGUF_MAX_STRING_LENGTH
MAX_ARRAY_ELEMENTS = 1 << 30       # gguf.cpp GGUF_MAX_ARRAY_ELEMENTS
MAX_TENSOR_NAME = 64               # GGML_MAX_NAME: gguf.cpp refuses a tensor name of 64 bytes or more
MAX_HEADER_BYTES = 256 << 20       # this reader's own bound, never buffered past (a real Qwen4 header is 11 MB)
_FIRST_READ = 1 << 21              # the first read: 2 MiB, enough for most headers but the big vocabularies
_MIN_KV_BYTES = 8 + 1 + 4 + 1          # a one-byte key and a one-byte value
_MIN_TENSOR_BYTES = 8 + 1 + 4 + 4 + 8  # a one-byte name, no dimension
_WALK_BATCH = 1 << 16              # strings walked between two looks for a run of empty strings
_ZERO8 = bytes(8)                  # an empty string: its u64 count 0

SPLIT_RE = re.compile(r"^(?P<prefix>.+)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")
MTP_FILE_RE = re.compile(r"^mtp-.+\.gguf$", re.IGNORECASE)     # an MTP head beside its model (plan 2.1b)


class GGUFError(ValueError):
    """The file is not a GGUF header this reader takes. str(): "<path>: <reason>"; .path and .reason apart."""

    def __init__(self, path: str, reason: str):
        super().__init__(path, reason)
        self.path, self.reason = path, reason

    def __str__(self) -> str:
        return f"{self.path}: {self.reason}"


class TensorInfo(NamedTuple):
    name: str
    ne: tuple            # dimensions, fastest first (ggml order)
    type: int            # ggml type id
    offset: int          # from the start of the data section


def _zero_run(data: bytearray, pos: int) -> int:
    """How many zero bytes data holds from pos on (up to its end)."""
    p, end = pos, len(data)
    while p < end:
        chunk = data[p:p + (1 << 16)]
        rest = len(chunk.lstrip(b"\0"))
        if rest:
            return p + len(chunk) - rest - pos
        p += len(chunk)
    return end - pos


class _Buffer:
    """The start of a file, read as far as the parser needs it: never past the header, never past MAX_HEADER_BYTES."""

    __slots__ = ("f", "path", "size", "data")

    def __init__(self, f, path: str, size: int):
        self.f, self.path, self.size = f, path, size
        self.data = bytearray(f.read(min(size, _FIRST_READ, MAX_HEADER_BYTES)))

    def need(self, end: int) -> None:
        """data holds the file's bytes [0, end): read on (at least doubling) when it does not."""
        have = len(self.data)
        if end <= have:
            return
        if end > self.size:
            raise GGUFError(self.path, f"the GGUF header is cut short (it needs {end:,} bytes, the file has "
                                       f"{self.size:,})")
        if end > MAX_HEADER_BYTES:
            raise GGUFError(self.path, f"damaged GGUF header: it would be longer than {MAX_HEADER_BYTES:,} bytes")
        want = min(self.size, MAX_HEADER_BYTES, max(end, 2 * have))
        self.data += bytes(want - have)        # (zeros, then read in place: a big header is not copied twice)
        with memoryview(self.data) as view, view[have:] as tail:
            got = self.f.readinto(tail) or 0
        if got < want - have:
            del self.data[have + got:]
            if have + got < end:
                raise GGUFError(self.path, f"the file ended at {have + got:,} bytes while its header was read")


class GGUFHeader:
    """Every key/value and tensor info of one GGUF file, read without its tensor data.

    Values are decoded when asked for (get), so a big vocabulary costs only the walk over its strings. A file this
    reader does not take raises GGUFError (with the reason), never another exception but OSError for a file that
    cannot be opened or read."""

    def __init__(self, path: str | os.PathLike):
        self.path = os.fspath(path)
        with open(self.path, "rb") as f:
            self.size = os.fstat(f.fileno()).st_size
            buf = _Buffer(f, self.path, self.size)
            try:
                self._parse(buf)
            except (struct.error, OverflowError) as e:   # (every read is bounds-checked first: a last guard only)
                raise GGUFError(self.path, f"damaged GGUF header ({e})") from None
            except MemoryError:
                raise GGUFError(self.path, "out of memory while its GGUF header was read") from None
        self._data = buf.data
        self._cache: dict[str, Any] = {}

    # -- parsing --------------------------------------------------------------------------------------------------
    def _fail(self, reason: str) -> NoReturn:
        raise GGUFError(self.path, reason)

    def _string_at(self, buf: _Buffer, pos: int, what: str) -> tuple[str, int]:
        buf.need(pos + 8)
        (n,) = _U64.unpack_from(buf.data, pos)
        if pos + 8 + n > self.size:
            self._fail(f"{what} at byte {pos:,} is {n:,} bytes long: past the end of the file")
        if n > MAX_STRING_BYTES:
            self._fail(f"{what} at byte {pos:,} is {n:,} bytes long (gguf takes at most {MAX_STRING_BYTES:,})")
        end = pos + 8 + n
        buf.need(end)
        return buf.data[pos + 8:end].decode("utf-8", "replace"), end

    def _skip_strings(self, buf: _Buffer, pos: int, n: int, key: str) -> int:
        """The end of an array of n strings that starts at pos (each a u64 length and its bytes). Between batches of
        strings, a run of empty ones (a damaged count over zero bytes: a sparse or zeroed file) is stepped over at
        once rather than 8 bytes at a time."""
        unpack = _U64.unpack_from
        data = buf.data
        i = 0
        while True:
            try:
                while i < n:
                    stop = min(n, i + _WALK_BATCH)
                    while i < stop:                # the hot loop: a vocabulary's 250k tokens and merges
                        pos += 8 + unpack(data, pos)[0]
                        i += 1
                    if i < n and data[pos:pos + 8] == _ZERO8:
                        k = min(_zero_run(data, pos) // 8, n - i)
                        pos += 8 * k
                        i += k
            except (struct.error, OverflowError):  # the next length is past what was read (read on and go on), or
                if pos + 8 > self.size:            # a damaged length put pos past any offset (OverflowError)
                    self._fail(f"the array {key!r} runs past the end of the file ({i:,} of its {n:,} strings read)")
                buf.need(pos + 8)
                data = buf.data
                continue
            if pos > self.size:
                self._fail(f"the array {key!r} runs past the end of the file (its last string)")
            buf.need(pos)
            return pos

    def _parse(self, buf: _Buffer) -> None:
        if self.size < _FILE_HEAD.size:
            self._fail(f"not a GGUF file ({self.size} bytes)")
        buf.need(_FILE_HEAD.size)
        magic, version, n_tensors, n_kv = _FILE_HEAD.unpack_from(buf.data, 0)
        if magic != b"GGUF":
            self._fail("not a GGUF file")
        if version != 0 and version & 0xFFFF == 0:
            self._fail(f"a big-endian GGUF (version field {version:#x}): only little-endian files are read")
        if version == 1:
            self._fail("GGUF version 1, which llama.cpp no longer reads")
        if version not in (2, 3):
            self._fail(f"GGUF version {version}: versions 2 and 3 are read")
        if n_tensors < 0 or n_kv < 0 or \
                _FILE_HEAD.size + n_kv * _MIN_KV_BYTES + n_tensors * _MIN_TENSOR_BYTES > self.size:
            self._fail(f"damaged GGUF header ({n_kv:,} key/values and {n_tensors:,} tensors do not fit in "
                       f"{self.size:,} bytes)")
        self.version, self.n_tensors, self.n_kv = version, n_tensors, n_kv

        # key -> (value type, array element type or None, element count, offset of the value)
        kv: dict[str, tuple[int, int | None, int, int]] = {}
        pos = _FILE_HEAD.size
        for i in range(n_kv):
            key, pos = self._string_at(buf, pos, "a key")
            if not key:
                self._fail(f"key {i} is empty")
            if "\0" in key:
                self._fail(f"key {i} ({key!r}) has a NUL byte")
            if key in kv:
                self._fail(f"the key {key!r} comes twice")
            buf.need(pos + 4)
            (vtype,) = _U32.unpack_from(buf.data, pos)
            pos += 4
            if vtype == ARRAY:
                buf.need(pos + _ARRAY_HEAD.size)
                sub, n = _ARRAY_HEAD.unpack_from(buf.data, pos)
                pos += _ARRAY_HEAD.size
                if sub == ARRAY:
                    self._fail(f"the key {key!r} is an array of arrays")
                if sub != STRING and sub not in _FORMAT:
                    self._fail(f"the key {key!r} is an array of an unknown type ({sub})")
                least = n * (8 if sub == STRING else _SIZE[sub])     # (a string takes at least its 8-byte count)
                if n > MAX_ARRAY_ELEMENTS:
                    self._fail(f"the array {key!r} has {n:,} elements (gguf takes at most {MAX_ARRAY_ELEMENTS:,})")
                if pos + least > self.size:
                    self._fail(f"the array {key!r} of {n:,} elements runs past the end of the file (it needs at "
                               f"least {least:,} bytes, {self.size - pos:,} are left)")
                if pos + least > MAX_HEADER_BYTES:
                    self._fail(f"damaged GGUF header: the array {key!r} of {n:,} elements would make it longer than "
                               f"{MAX_HEADER_BYTES:,} bytes")
                kv[key] = (ARRAY, sub, n, pos)
                if sub == STRING:
                    pos = self._skip_strings(buf, pos, n, key)
                else:
                    pos += least
                    buf.need(pos)
            elif vtype == STRING:
                kv[key] = (STRING, None, 1, pos)
                _, pos = self._string_at(buf, pos, f"the value of {key!r}")
            elif vtype in _FORMAT:
                kv[key] = (vtype, None, 1, pos)
                pos += _SIZE[vtype]
                buf.need(pos)
            else:
                self._fail(f"the key {key!r} has an unknown value type ({vtype})")
        self._kv = kv

        self.alignment = DEFAULT_ALIGNMENT
        if "general.alignment" in kv:
            vtype, _, _, at = kv["general.alignment"]
            if vtype != UINT32:
                self._fail(f"general.alignment is {TYPE_NAMES[vtype]}, not u32")
            (alignment,) = _U32.unpack_from(buf.data, at)
            if alignment == 0 or alignment & (alignment - 1):
                self._fail(f"general.alignment {alignment} is not a power of two")
            self.alignment = alignment

        tensors: dict[str, TensorInfo] = {}
        for i in range(n_tensors):
            start = pos
            name, pos = self._string_at(buf, pos, "a tensor name")
            if pos - start - 8 >= MAX_TENSOR_NAME:
                self._fail(f"tensor {i}'s name is {pos - start - 8:,} bytes long (gguf takes at most "
                           f"{MAX_TENSOR_NAME - 1}): {name[:MAX_TENSOR_NAME]!r}")
            if "\0" in name:
                self._fail(f"tensor {i}'s name {name!r} has a NUL byte")
            buf.need(pos + 4)
            (n_dims,) = _U32.unpack_from(buf.data, pos)
            pos += 4
            if n_dims > MAX_DIMS:
                self._fail(f"the tensor {name!r} has {n_dims} dimensions (at most {MAX_DIMS})")
            buf.need(pos + 8 * n_dims + _TYPE_OFFSET.size)
            ne = struct.unpack_from(f"<{n_dims}q", buf.data, pos)
            pos += 8 * n_dims
            ttype, offset = _TYPE_OFFSET.unpack_from(buf.data, pos)
            pos += _TYPE_OFFSET.size
            if any(d < 0 for d in ne):
                self._fail(f"the tensor {name!r} has a negative dimension {ne}")
            if name in tensors:
                self._fail(f"the tensor {name!r} comes twice")
            tensors[name] = TensorInfo(name, ne, ttype, offset)
        self.tensors = tensors
        self.header_size = pos
        self.data_offset = pos + (-pos % self.alignment)

    # -- key/values -----------------------------------------------------------------------------------------------
    def __contains__(self, key: str) -> bool:
        return key in self._kv

    def keys(self) -> list[str]:
        """Every key, in file order."""
        return list(self._kv)

    def type_of(self, key: str) -> str:
        """The value type as text: "u32", "string", "array[string]" ..."""
        vtype, sub, _, _ = self._kv[key]
        return f"array[{TYPE_NAMES[sub]}]" if vtype == ARRAY else TYPE_NAMES[vtype]

    def array_len(self, key: str) -> int | None:
        """An array's element count (None for a scalar or a missing key)."""
        entry = self._kv.get(key)
        return entry[2] if entry is not None and entry[0] == ARRAY else None

    def get(self, key: str, default: Any = None) -> Any:
        """A key's value: int, float, bool or str; a list for an array. default when the key is missing."""
        entry = self._kv.get(key)
        if entry is None:
            return default
        if key not in self._cache:
            self._cache[key] = self._decode(*entry)
        return self._cache[key]

    def head(self, key: str, limit: int) -> Any:
        """A key's value as get() gives it, an array cut to its first `limit` elements (a listing's view of it)."""
        entry = self._kv.get(key)
        if entry is None or entry[0] != ARRAY or entry[2] <= limit:
            return self.get(key)
        vtype, sub, _, pos = entry
        return self._decode(vtype, sub, limit, pos)

    def items(self) -> Iterator[tuple[str, Any]]:
        for key in self._kv:
            yield key, self.get(key)

    def _decode(self, vtype: int, sub: int | None, n: int, pos: int) -> Any:
        data = self._data
        if vtype == STRING:
            (length,) = _U64.unpack_from(data, pos)
            return data[pos + 8:pos + 8 + length].decode("utf-8", "replace")
        if vtype != ARRAY:
            return struct.unpack_from("<" + _FORMAT[vtype], data, pos)[0]
        if sub == STRING:
            out = []
            for _ in range(n):
                (length,) = _U64.unpack_from(data, pos)
                out.append(data[pos + 8:pos + 8 + length].decode("utf-8", "replace"))
                pos += 8 + length
            return out
        return list(struct.unpack_from(f"<{n}{_FORMAT[sub]}", data, pos))

    def int_value(self, key: str) -> int | None:
        """An integer key's value; None when the key is missing or not an integer."""
        entry = self._kv.get(key)
        if entry is None or entry[0] not in _INTEGER_TYPES:
            return None
        return int(self.get(key))

    def str_value(self, key: str) -> str | None:
        """A string key's value; None when the key is missing or not a string."""
        entry = self._kv.get(key)
        return self.get(key) if entry is not None and entry[0] == STRING else None


def _why(e: BaseException) -> str:
    """Why a GGUF could not be read, without its path (the caller names the file)."""
    if isinstance(e, GGUFError):
        return e.reason
    if isinstance(e, OSError):
        return f"cannot be read ({e.strerror or e})"
    return f"unreadable GGUF header ({type(e).__name__}: {e})"       # (a reader bug: named, never raised)


def split_names(path: str, count: int) -> list[str] | None:
    """Every part's path of a split model from its first part (<prefix>-00001-of-0000N.gguf), as llama.cpp names them;
    None when the name does not follow that pattern for `count` parts."""
    folder, name = os.path.split(path)
    m = SPLIT_RE.match(name)
    if m is None or int(m.group("no")) != 1 or int(m.group("count")) != count:
        return None
    return [os.path.join(folder, f"{m.group('prefix')}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def first_part_name(path: str) -> str | None:
    """The first part's path of the numbered part `path` (from its name), or None."""
    folder, name = os.path.split(path)
    m = SPLIT_RE.match(name)
    if m is None:
        return None
    return os.path.join(folder, f"{m.group('prefix')}-00001-of-{m.group('count')}.gguf")


class GGUFModel:
    """A model as llama.cpp opens it: one GGUF, or every numbered part of a split one (key/values from the first part,
    tensors from all). Parts that are missing or unreadable are listed, not raised; a first part that cannot be read
    raises as GGUFHeader does."""

    def __init__(self, path: str | os.PathLike, first: GGUFHeader | None = None):
        self.path = os.fspath(path)
        self.first = first if first is not None else GGUFHeader(self.path)
        self.parts = [self.first]
        self.paths = [self.path]
        self.missing: list[str] = []
        self.problems: list[str] = []
        self.tensors: dict[str, TensorInfo] = dict(self.first.tensors)
        count = self.first.int_value("split.count") or 1
        if count <= 1:
            return
        if (self.first.int_value("split.no") or 0) != 0:
            self.problems.append(f"{os.path.basename(self.path)} is not the first part (split.no "
                                 f"{self.first.int_value('split.no')})")
        names = split_names(self.path, count)
        if names is None:
            self.problems.append(f"split.count is {count}, but the name {os.path.basename(self.path)} is not "
                                 f"<name>-00001-of-{count:05d}.gguf, so its other parts cannot be found")
            self.missing = [f"part {i} of {count}" for i in range(2, count + 1)]
            return
        for i, p in enumerate(names[1:], 1):
            if not os.path.isfile(p):
                self.missing.append(p)
                continue
            try:
                h = GGUFHeader(p)
            except Exception as e:  # noqa: BLE001 - a part that cannot be read is listed (GGUFError, OSError, a bug)
                self.problems.append(f"{os.path.basename(p)}: {_why(e)}")
                self.missing.append(p)
                continue
            if h.int_value("split.no") != i:
                self.problems.append(f"{os.path.basename(p)}: split.no is {h.get('split.no')}, not {i}")
            for name, t in h.tensors.items():
                if name in self.tensors:
                    self.problems.append(f"{os.path.basename(p)}: the tensor {name} is in another part too")
                else:
                    self.tensors[name] = t
            self.parts.append(h)
            self.paths.append(p)
        want = self.first.int_value("split.tensors.count")
        if not self.missing and want is not None and want != len(self.tensors):
            self.problems.append(f"split.tensors.count is {want}, the parts hold {len(self.tensors)} tensors")

    @property
    def complete(self) -> bool:
        return not self.missing

    def get(self, key: str, default: Any = None) -> Any:
        return self.first.get(key, default)


# ---------------------------------------------------------------------------------------------------------------------
# the chat template
# ---------------------------------------------------------------------------------------------------------------------
_TOOL_TURN_RE = re.compile(r"<\|im_start\|>tool(?![A-Za-z0-9_])")   # not <|im_start|>tool_response (another model's)
_PROBE_USER = "x"                       # the probe's user turn (common/parsers/qwen3-coder.cpp)
_COMPACT_END = "<think></think>"

_JINJA: list = []                       # [environment or None], made on first use


def _jinja_env():
    """A sandboxed jinja2 environment with transformers' settings (trim_blocks, lstrip_blocks, loopcontrols,
    raise_exception, strftime_now, tojson, the {% generation %} block), or None without jinja2."""
    if _JINJA:
        return _JINJA[0]
    try:
        import jinja2
        from jinja2 import nodes
        from jinja2.ext import Extension
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        _JINJA.append(None)
        return None

    class Generation(Extension):
        """{% generation %} ... {% endgeneration %}: transformers marks the assistant's tokens with it; its body."""
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

        def _body(self, caller):
            return caller()

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def strftime_now(fmt):
        import datetime
        return datetime.datetime.now().strftime(fmt)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    _JINJA.append(env)
    return env


def thinking_off_generation_prompt(source: str, bos_token: str = "", eos_token: str = "") -> str | None:
    """The PR's probe, rendered with jinja2: the generation prompt of a conversation of one user turn "x" with
    enable_thinking false. None when the template cannot render it (as the probe, which then keeps the default
    layout) or jinja2 is not installed. A template that refuses the plain-text turn is given it as typed text, as
    llama.cpp does for a template that only reads typed content."""
    env = _jinja_env()
    if env is None:
        return None
    try:
        template = env.from_string(source)
    except Exception:  # noqa: BLE001 - a template that does not compile gives no signal
        return None
    for content in (_PROBE_USER, [{"type": "text", "text": _PROBE_USER}]):
        ctx = {"messages": [{"role": "user", "content": content}], "bos_token": bos_token, "eos_token": eos_token,
               "enable_thinking": False}
        try:
            without = template.render(**ctx)          # (llama.cpp sets add_generation_prompt only when true)
            with_prompt = template.render(add_generation_prompt=True, **ctx)
        except Exception:  # noqa: BLE001 - any failure to render: no signal (the probe catches std::exception)
            continue
        return with_prompt[len(os.path.commonprefix([without, with_prompt])):]
    return None


def has_tool_turn(source: str) -> bool:
    """Whether the template writes Qwen4's <|im_start|>tool turn (Qwen3.8's tool results go in a user turn)."""
    return _TOOL_TURN_RE.search(source) is not None


def template_compact_think(source: str) -> tuple[bool, str]:
    """(the probe holds, how it went): PROBE_RENDERED, PROBE_UNRENDERABLE (the template does not render the probe: no
    signal, as in llama.cpp), PROBE_NO_JINJA2 (not rendered: no signal) or PROBE_NO_THINK (no <think> in the
    template: the probe does not run, as in llama.cpp). Without jinja2 nothing is guessed from the template's text:
    its conditions decide what it renders (GLM-5.2's, Nemotron's, Spark's and Laguna's templates all spell
    <think></think> or '<think>' then '</think>' and render no compact thinking-off prompt)."""
    if "<think>" not in source:
        return False, PROBE_NO_THINK
    if _jinja_env() is None:
        return False, PROBE_NO_JINJA2
    prompt = thinking_off_generation_prompt(source)
    if prompt is None:
        return False, PROBE_UNRENDERABLE
    return prompt.endswith(_COMPACT_END), PROBE_RENDERED


# ---------------------------------------------------------------------------------------------------------------------
# the decision
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class Detection:
    """What a file is and who runs it. kind: one of the module's kinds; family: maya.py's family ("qwen4moe",
    "qwen") or None; signal: the Qwen4 signal that decided (SIG_*), signals: every one that was found; probe: how the
    template probe went (PROBE_*, None when an earlier signal decided); name: the file as the log names it (its base
    name, or <subfolder>/<name> when a folder scan found it one level down)."""
    path: str
    kind: str
    reason: str = ""
    family: str | None = None
    signal: str | None = None
    signals: list = field(default_factory=list)
    probe: str | None = None
    arch: str | None = None
    block_count: int | None = None
    nextn: int = 0
    n_layer: int | None = None
    n_expert: int | None = None
    pre: str | None = None
    has_mtp: bool | None = None          # the model's own MTP layer (blk.<n_layer>.nextn.eh_proj) is in its files
    files: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    first_part: str | None = None        # PART: the first part that holds the model
    name: str = ""

    def __post_init__(self):
        if not self.name:
            self.name = os.path.basename(self.path)

    @property
    def is_model(self) -> bool:
        """A model (runnable or refused), not a companion file."""
        return self.kind in MODEL_KINDS

    @property
    def refused(self) -> bool:
        return self.kind == DENSE

    @property
    def complete(self) -> bool:
        return not self.missing

    @property
    def folder(self) -> str:
        """The folder the file is in (a quant's own folder in a download with a folder per quant)."""
        return os.path.dirname(self.path)

    def facts(self) -> str:
        bits = []
        if self.n_layer is not None:
            bits.append(f"{self.n_layer} trunk layers" + (f" + {self.nextn} MTP" if self.nextn else ""))
        if self.n_expert:
            bits.append(f"{self.n_expert} experts")
        if self.pre:
            bits.append(f"pre {self.pre}")
        if self.missing:
            bits.append("missing: " + ", ".join(os.path.basename(m) for m in self.missing))
        return ", ".join(bits)

    def line(self) -> str:
        """One line for Maya's log."""
        facts = self.facts()
        facts = f" ({facts})" if facts else ""
        if self.kind == QWEN4MOE:
            return f"{self.name}: Qwen4 MoE{facts} - the qwen4moe engine; {self.reason}"
        if self.kind == QWEN38:
            return f"{self.name}: Qwen3.8{facts} - Maya's Qwen3.8 engine; {self.reason}"
        if self.kind == DENSE:
            return f"{self.name}: refused - {self.reason}; Maya runs the Qwen4 MoE models only"
        return f"{self.name}: not a model - {self.reason}" if self.kind != OTHER else f"{self.name}: {self.reason}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["line"] = self.line()
        return d


def _signal_text(sig: str, n_layer: int | None) -> str:
    return {SIG_PRE: 'decided by tokenizer.ggml.pre "qwen4"',
            SIG_THINK: "decided by the chat template (thinking off renders <think></think>)",
            SIG_TOOL: "decided by the chat template (it has the <|im_start|>tool turn)",
            SIG_TRUNK: f"decided by the trunk layers ({n_layer}, Qwen3.8 has {QWEN38_TRUNK_LAYERS})"}[sig]


# what the chat template said when no signal held (the reason of a Qwen3.8 decision)
_NO_SIGNAL_TEXT = {
    PROBE_NO_TEMPLATE: "no chat template",
    PROBE_NO_THINK: "a chat template without <think> or the <|im_start|>tool turn",
    PROBE_RENDERED: "the chat template renders no <think></think> with thinking off and has no <|im_start|>tool turn",
    PROBE_UNRENDERABLE: "the chat template does not render the thinking-off probe and has no <|im_start|>tool turn",
    PROBE_NO_JINJA2: "the chat template was not rendered (jinja2 is not installed) and has no <|im_start|>tool turn",
}


def qwen4_signals(header: GGUFHeader, n_layer: int, all_signals: bool = False) -> tuple[list[str], str | None]:
    """The Qwen4 signals of a qwen4exp model's first header, in the order they are tried: tokenizer.ggml.pre "qwen4"
    (a hint), the template probe (rendered with jinja2), the <|im_start|>tool turn, trunk layers other than 48. It
    stops at the first that holds unless all_signals. Returns (the signals, how the template probe went: PROBE_*, or
    None when the pre decided before it)."""
    found: list[str] = []
    if header.str_value("tokenizer.ggml.pre") == "qwen4":
        found.append(SIG_PRE)
        if not all_signals:
            return found, None
    template = header.str_value("tokenizer.chat_template") or ""
    probe = PROBE_NO_TEMPLATE
    if template:
        holds, probe = template_compact_think(template)
        if holds:
            found.append(SIG_THINK)
            if not all_signals:
                return found, probe
        if has_tool_turn(template):
            found.append(SIG_TOOL)
            if not all_signals:
                return found, probe
    if n_layer != QWEN38_TRUNK_LAYERS:
        found.append(SIG_TRUNK)
    return found, probe


FITQ_SIDECARS = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json")
FITQ_NEEDED = ("tokenizer.json",)    # (the engine's vocabulary comes from it: without it the model cannot run)


def _fitq_reader():
    """tools/qwen4/fitq_table.py (the FITQ header reader), imported by its path."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen4")
    if here not in sys.path:
        sys.path.insert(0, here)
    import fitq_table  # noqa: E402  (standard library only)
    return fitq_table


def fitq_file(path: str | os.PathLike) -> str | None:
    """The .fitq file a path names: the file itself, or the one .fitq file of a folder (None: none, or two or more -
    the engine refuses a folder with two as ambiguous)."""
    p = os.fspath(path)
    if os.path.isdir(p):
        try:
            found = sorted(n for n in os.listdir(p) if n.lower().endswith(".fitq") and os.path.isfile(os.path.join(p, n)))
        except OSError:
            return None
        return os.path.join(p, found[0]) if len(found) == 1 else None
    return p if p.lower().endswith(".fitq") else None


def detect_fitq(path: str | os.PathLike) -> Detection:
    """What a FITQ 1.0 model file is (FITQ is a trellis quant format: one .fitq file in a model folder, its tokenizer
    files beside it).  A Qwen4 MoE model is QWEN4MOE (the qwen4moe engine reads it in place); a dense one is refused;
    an incomplete or unreadable file is INVALID.  Never raises."""
    p = os.fspath(path)
    det = Detection(p, INVALID, files=[p])
    try:
        F = _fitq_reader()
        hdr = F.read_header(p)
    except Exception as e:  # noqa: BLE001 - a bad file is INVALID, with the reason
        det.reason = f"not a FITQ 1.0 model file this reader takes ({_why(e)})"
        return det
    d = F.describe(hdr)
    det.arch = "fitq"
    det.n_layer, det.n_expert, det.nextn = d["n_layer"], d["n_expert"], int(d["n_mtp"] or 0)
    det.block_count = (d["n_layer"] or 0) + det.nextn
    det.has_mtp = bool(d["has_mtp"])
    folder = os.path.dirname(p) or "."
    others = [n for n in os.listdir(folder) if n.lower().endswith(".fitq")] if os.path.isdir(folder) else []
    if len(others) > 1:
        det.reason = (f"{len(others)} .fitq files in {folder}: a FITQ model folder holds exactly one (the engine "
                      "refuses the folder as ambiguous)")
        return det
    if d["partial"]:
        det.reason = "an incomplete FITQ file (meta.partial is set): the engine refuses it"
        return det
    if not str(d["model_type"] or "").startswith("qwen4"):
        det.kind = OTHER
        det.reason = f"a FITQ model of type {d['model_type']!r}, not Qwen4: not decided here"
        return det
    det.missing = [os.path.join(folder, n) for n in FITQ_NEEDED if not os.path.isfile(os.path.join(folder, n))]
    det.files = [p] + [os.path.join(folder, n) for n in FITQ_SIDECARS if os.path.isfile(os.path.join(folder, n))]
    if not d["n_expert"]:
        det.kind = DENSE
        det.reason = "a dense Qwen4 FITQ model (no experts)"
        return det
    det.kind, det.family = QWEN4MOE, FAMILY[QWEN4MOE]
    det.signal, det.signals = "fitq", ["fitq"]
    codes = ", ".join(f"{c} {n}" for c, n in d["codes"].items())
    det.reason = ("a FITQ 1.0 model (" + (f"expert codes {codes}; " if codes else "") +
                  ("its MTP layer and n-gram table inside" if det.has_mtp and d["has_table"] else
                   "its n-gram table inside" if d["has_table"] else "no n-gram table inside") + ")")
    if det.missing:
        det.reason += "; missing beside it: " + ", ".join(os.path.basename(m) for m in det.missing)
    return det


def detect(path: str | os.PathLike, all_signals: bool = False) -> Detection:
    """What the GGUF `path` is (one file, or a split model's first part) and which engine runs it, from its header;
    a FITQ model (a .fitq file, or its folder) by detect_fitq.  Never raises for a bad file: it is INVALID, with the
    reason."""
    p = os.fspath(path)
    fq = fitq_file(p)
    if fq is not None or (os.path.isfile(p) and _starts_fitq(p)):
        return detect_fitq(fq or p)
    try:
        h = GGUFHeader(p)
    except Exception as e:  # noqa: BLE001 - a bad file is INVALID (GGUFError, OSError; a reader bug is named too)
        return Detection(p, INVALID, reason=_why(e), files=[p])
    arch = h.str_value("general.architecture")
    det = Detection(p, INVALID, arch=arch, files=[p])

    # 1. not a model: a PLE table (one tensor, as llama.cpp's is_ple_only, in a qwen4exp file or one without an
    #    architecture key, as a split part; not the first part of a split model, which opens the model), a later part
    split_no = h.int_value("split.no") or 0
    first_of_parts = split_no == 0 and (h.int_value("split.count") or 1) > 1
    if h.n_tensors == 1 and PLE_TABLE_TENSOR in h.tensors and not first_of_parts and arch in (None, ARCH):
        det.kind, det.reason = PLE_TABLE, f"a PLE table ({PLE_TABLE_TENSOR} alone); it goes with its model"
        return det
    if split_no > 0:
        count = h.int_value("split.count")
        det.kind, det.first_part = PART, first_part_name(p)
        det.reason = (f"part {split_no + 1}" + (f" of {count}" if count else "") + " of a split model, read with its "
                      f"first part ({os.path.basename(det.first_part) if det.first_part else 'its -00001- file'})")
        return det
    if arch != ARCH:
        det.kind = OTHER
        det.reason = (f"architecture {arch!r}, not {ARCH}: not decided here" if arch else
                      "no general.architecture: not decided here")
        return det

    model = GGUFModel(p, h)
    det.files, det.missing, det.problems = list(model.paths), list(model.missing), list(model.problems)
    det.block_count = h.int_value(f"{ARCH}.block_count")
    det.nextn = h.int_value(f"{ARCH}.nextn_predict_layers") or 0
    det.n_expert = h.int_value(f"{ARCH}.expert_count")
    det.pre = h.str_value("tokenizer.ggml.pre")
    if det.block_count is None or det.block_count <= 0:
        det.reason = f"{ARCH}.block_count is missing or not a positive integer"
        return det
    if det.nextn < 0 or det.nextn > det.block_count:
        det.reason = f"{ARCH}.nextn_predict_layers is {det.nextn}, block_count {det.block_count}"
        return det
    det.n_layer = det.block_count - det.nextn
    tensors = model.tensors
    det.has_mtp = (f"blk.{det.n_layer}.nextn.eh_proj.weight" in tensors) if det.nextn else False

    # 1. not a model: the MTP layer alone, no tensors, or no first trunk layer
    if model.complete and TRUNK_PROBE not in tensors:
        if not tensors:
            det.kind, det.reason = NO_TENSORS, "no tensors (a vocabulary or metadata file)"
        elif det.nextn > 0 or any(".nextn." in name for name in tensors):
            det.kind = MTP_ONLY
            det.reason = (f"an MTP-only file (the {ARCH} drafting layer, no trunk layers: no {TRUNK_PROBE}); it goes "
                          "with its model")
        else:
            det.kind, det.reason = NOT_A_MODEL, f"{ARCH} tensors without the first trunk layer ({TRUNK_PROBE})"
        return det

    # 2.-3. trunk layers and the Qwen4 signals
    det.signals, det.probe = qwen4_signals(h, det.n_layer, all_signals)
    qwen4 = bool(det.signals)
    det.signal = det.signals[0] if qwen4 else None

    # 4. dense: refused (whichever model it is: the Qwen3.8 engine runs MoE files only too)
    dense = ("no expert_count key" if det.n_expert is None else "expert_count is 0" if det.n_expert == 0 else
             f"no {MOE_PROBE}" if model.complete and MOE_PROBE not in tensors else None)
    if dense:
        det.kind = DENSE
        det.reason = (f"a dense {'Qwen4' if qwen4 else ARCH} model ({dense}: no experts"
                      + (f"; {_signal_text(det.signal, det.n_layer)}" if qwen4 else "") + ")")
        return det
    if qwen4:
        det.kind, det.family, det.reason = QWEN4MOE, FAMILY[QWEN4MOE], _signal_text(det.signal, det.n_layer)
    else:
        det.kind, det.family = QWEN38, FAMILY[QWEN38]
        det.reason = (f"no Qwen4 signal (pre {det.pre or 'absent'}; {_NO_SIGNAL_TEXT[det.probe]}; {det.n_layer} "
                      "trunk layers)")
    if det.missing:
        det.reason += "; parts missing, so the tensors were not checked"
    return det


def _subfolders(path: str) -> list[str]:
    """The names of a folder's subfolders, sorted; hidden ones (.cache, .git) left out."""
    try:
        with os.scandir(path) as it:
            return sorted(e.name for e in it if not e.name.startswith(".") and e.is_dir())
    except OSError:
        return []


def _starts_fitq(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"FITQ"
    except OSError:
        return False


def _scan_folder(path: str, all_signals: bool) -> list[Detection]:
    try:
        names = sorted(n for n in os.listdir(path) if n.lower().endswith(".gguf"))
        fitq = sorted(n for n in os.listdir(path) if n.lower().endswith(".fitq"))
    except OSError:
        return []
    out = [detect_fitq(os.path.join(path, fitq[0]))] if fitq else []   # (two or more: INVALID, as the engine says)
    for name in names:
        full = os.path.join(path, name)
        m = SPLIT_RE.match(name)
        if m and int(m.group("no")) != 1:
            first = os.path.join(path, f"{m.group('prefix')}-00001-of-{m.group('count')}.gguf")
            if os.path.isfile(first):
                continue                       # (read through its first part)
        if os.path.isfile(full):
            out.append(detect(full, all_signals))
    return out


def scan(path: str | os.PathLike, all_signals: bool = False, subfolders: bool = False) -> list[Detection]:
    """Every GGUF of a folder (or the one file `path`), a split model once through its first part; a later part
    whose first part is not there is listed as a PART. subfolders: when the folder itself holds no qwen4exp model,
    each of its subfolders (hidden ones left out) is scanned too, one level down: a download with a folder per quant,
    as unsloth's (<repo>/UD-Q4_K_XL/<parts>, <repo>/MTP/mtp-*.gguf, the mmproj files at the top). A file found there
    is named <subfolder>/<file> in its log line."""
    p = os.fspath(path)
    if not os.path.isdir(p):
        return [detect(p, all_signals)]
    out = _scan_folder(p, all_signals)
    if subfolders and not any(d.is_model for d in out):
        for sub in _subfolders(p):
            for d in _scan_folder(os.path.join(p, sub), all_signals):
                d.name = os.path.join(sub, d.name)
                out.append(d)
    return out


def qwen4_models(path: str | os.PathLike) -> list[Detection]:
    """The Qwen4 models (runnable or refused) in a folder - one level of subfolders included when the folder holds no
    qwen4exp model itself - or the one file: what choose_family routes to qwen4moe. Each Detection's path (and folder)
    says where it is; with several (a folder per quant), the setup asks which."""
    return [d for d in scan(path, subfolders=True) if d.kind == QWEN4MOE or (d.kind == DENSE and d.signals)]


def mtp_heads(model: Detection) -> list[Detection]:
    """The MTP-only files (mtp-*.gguf, plan 2.1b) that fit the qwen4exp model `model` - the same trunk layers, so their
    MTP layer is its blk.<n_layer> - beside it, then in a sibling MTP folder (unsloth's <repo>/MTP/ beside
    <repo>/<quant>/), nearest first. A model whose own files hold its MTP layer (has_mtp) needs none; the loader still
    checks a head's geometry and vocabulary against the model (plan 2.1b)."""
    if not model.is_model or model.n_layer is None:
        return []
    here = os.path.dirname(os.path.abspath(model.path))
    parent = os.path.dirname(here)
    try:
        siblings = sorted(s for s in os.listdir(parent) if s.lower() == "mtp")
    except OSError:
        siblings = []
    folders = [here] + [f for f in (os.path.join(parent, s) for s in siblings) if f != here and os.path.isdir(f)]
    out = []
    for folder in folders:
        try:
            names = sorted(n for n in os.listdir(folder) if MTP_FILE_RE.match(n))
        except OSError:
            continue
        for name in names:
            full = os.path.join(folder, name)
            if not os.path.isfile(full):
                continue
            d = detect(full)
            if d.kind == MTP_ONLY and d.n_layer == model.n_layer and d.has_mtp:
                out.append(d)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------------------------------
def _short(value: Any, count: int | None = None, limit: int = 6) -> str:
    if isinstance(value, list):
        n = len(value) if count is None else count
        head = ", ".join(_short(v) for v in value[:limit])
        return f"[{head}{', ...' if n > limit else ''}] ({n})"
    if isinstance(value, str) and len(value) > 60:
        return repr(value[:60]) + f"... ({len(value)} chars)"
    return repr(value)


def dump(path: str) -> None:
    h = GGUFHeader(path)
    print(f"{path}: GGUF v{h.version}, {h.n_kv} key/values, {h.n_tensors} tensors, header {h.header_size:,} bytes, "
          f"data at {h.data_offset:,}, file {h.size:,} bytes")
    for key in h.keys():
        print(f"  {key:52s} {h.type_of(key):14s} {_short(h.head(key, 6), h.array_len(key))}")
    for t in h.tensors.values():
        print(f"  {t.name:52s} type {t.type:<3d} {list(t.ne)} at {t.offset:,}")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Which engine runs a qwen4exp GGUF (Qwen4 MoE, Qwen3.8, refused, or "
                                             "no model), from its header.")
    ap.add_argument("paths", nargs="+", metavar="PATH", help="a .gguf file (a split model's first part) or a folder "
                                                             "(and its subfolders when it holds no model itself)")
    ap.add_argument("--json", action="store_true", help="the detections as JSON")
    ap.add_argument("--all-signals", action="store_true", help="try every Qwen4 signal, not only up to the first")
    ap.add_argument("--dump", action="store_true", help="also print every key/value and tensor info of each file")
    a = ap.parse_args(argv)
    found, bad = [], False
    for p in a.paths:
        if not os.path.exists(p):
            print(f"{p}: no such file or folder", file=sys.stderr)
            bad = True
            continue
        for d in scan(p, a.all_signals, subfolders=True):
            found.append(d)
            bad |= d.kind == INVALID
            if a.dump and d.kind != INVALID:
                dump(d.path)
            if not a.json:
                print(d.line())
    if a.json:
        print(json.dumps([d.to_dict() for d in found], indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
