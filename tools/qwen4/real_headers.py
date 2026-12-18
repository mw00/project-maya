#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# The GGUF layout read here is ggml/src/gguf.cpp at c1ba741d (little endian): "GGUF", u32 version, i64 tensor
# count, i64 key/value count; a key/value is a string key, a u32 value type and the value (an array: u32 element
# type, u64 count, the elements); a tensor info is a string name, u32 n_dims, i64 ne[n_dims], u32 ggml type, u64
# offset; a string is a u64 byte count and its bytes. The tensor data starts at the end of the header rounded up
# to general.alignment (default 32). The block sizes are ggml/src/ggml-common.h, the type ids ggml/include/ggml.h.
"""Read the GGUF headers of a Hugging Face repository without its weights.

For a repository and revision (default: unsloth/Qwen4-35B-A3B-GGUF at the revision pinned below) it lists the
files, reads the header of every GGUF-format file (by its magic, so ``.gguf_file`` names are read too) with HTTP
range requests - the range grows until the header parses; no tensor data is read - and writes

  --out FILE     a compact summary (JSON): per file its path, size and sha256, the split keys, every scalar key
                 with its GGUF type, the array keys as element type + length + a sha256 of the values (the values
                 themselves when there are at most 64), and the tensors grouped by role (the block number replaced
                 by N) with the shape and the type of each layer. Long strings (the chat template) are stored once,
                 by sha256, under "texts".
  --stubs DIR    a sparse stub tree with the repository's folder layout: every GGUF-format file is its real header
                 (up to the aligned start of the tensor data) followed by a zero-filled sparse remainder up to its
                 real size, so a loader can open the real layouts without the weights. Small other files (README,
                 LICENSE, scripts; at most --small-max bytes) are copied whole; bigger ones become sparse zeros.

Every tensor's offset and size are checked against the file: the tensors must tile the data section (with the
alignment padding only) and end exactly at the end of the file. A file that breaks this is reported (and recorded
in the summary as "layout"), as is a header that does not parse.

Standard library only; Linux, macOS and Windows. Behind a proxy, urllib reads HTTPS_PROXY; a private CA bundle is
given with --ca-bundle or SSL_CERT_FILE. Downloaded headers can be kept with --cache DIR for later runs.

    real_headers.py [--repo R] [--revision REV] [--out FILE] [--stubs DIR] [--cache DIR] [--listing FILE]
                    [--only GLOB ...] [--jobs N] [--small-max BYTES] [--quiet]
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import ssl
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"   # pinned (Apache-2.0); 61 files, ~992 GB
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
SUMMARY_FORMAT = 1
USER_AGENT = "qwen4moe-real-headers/1"

FIRST_READ = 512 << 10       # the first range: most headers fit; a 250k-token vocabulary needs about 11 MB
MAX_HEADER = 1 << 30          # a header larger than this is not a GGUF this tool reads
INLINE_ARRAY_MAX = 64         # arrays up to this length keep their values in the summary
INLINE_STRING_MAX = 256       # longer strings go to "texts", by sha256
SMALL_FILE_MAX = 1 << 20      # non-GGUF files up to this size are copied whole into the stub tree

# ggml types by block geometry: (values per block, bytes per block) from the block structs of ggml/src/ggml-common.h,
# and the types with that block as name=id (enum ggml_type, ggml/include/ggml.h)
_TYPES_BY_BLOCK = (
    ((1, 1), "I8=24 F8_E4M3=43"),
    ((1, 2), "F16=1 I16=25 BF16=30"),
    ((1, 4), "F32=0 I32=26"),
    ((1, 8), "I64=27 F64=28"),
    ((32, 17), "MXFP4=39"),
    ((32, 18), "Q4_0=2 IQ4_NL=20"),
    ((32, 20), "Q4_1=3"),
    ((32, 22), "Q5_0=6"),
    ((32, 24), "Q5_1=7"),
    ((32, 34), "Q8_0=8"),
    ((32, 36), "Q8_1=9"),
    ((64, 18), "Q2_0=42"),
    ((64, 36), "NVFP4=40"),
    ((128, 18), "Q1_0=41"),
    ((256, 50), "IQ1_S=19"),
    ((256, 54), "TQ1_0=34"),
    ((256, 56), "IQ1_M=29"),
    ((256, 66), "IQ2_XXS=16 TQ2_0=35"),
    ((256, 74), "IQ2_XS=17"),
    ((256, 82), "IQ2_S=22"),
    ((256, 84), "Q2_K=10"),
    ((256, 98), "IQ3_XXS=18"),
    ((256, 110), "Q3_K=11 IQ3_S=21"),
    ((256, 136), "IQ4_XS=23"),
    ((256, 144), "Q4_K=12"),
    ((256, 176), "Q5_K=13"),
    ((256, 210), "Q6_K=14"),
    ((256, 292), "Q8_K=15"),
)
# id -> (name, values per block, bytes per block)
GGML_TYPES = {int(tid): (name, blck, size) for (blck, size), names in _TYPES_BY_BLOCK
              for name, _, tid in (item.partition("=") for item in names.split())}

# GGUF value types (ggml/src/gguf.cpp): id -> (name, struct format or None)
GGUF_VALUE_TYPES = {
    0: ("u8", "B"), 1: ("i8", "b"), 2: ("u16", "H"), 3: ("i16", "h"), 4: ("u32", "I"), 5: ("i32", "i"),
    6: ("f32", "f"), 7: ("bool", "?"), 8: ("str", None), 9: ("arr", None), 10: ("u64", "Q"), 11: ("i64", "q"),
    12: ("f64", "d"),
}
T_STR, T_ARR = 8, 9

BLOCK_RE = re.compile(r"(^|\.)blk\.(\d+)\.")


class NeedMore(Exception):
    """The buffer ends inside the header: at least `need` bytes are required, probably about `hint`."""

    def __init__(self, need: int, hint: int):
        super().__init__(need)
        self.need, self.hint = need, max(need, hint)


class HeaderError(ValueError):
    """Not a GGUF header this tool reads (with the reason)."""


# ------------------------------------------------------------------------------------------------------------------
# the header
# ------------------------------------------------------------------------------------------------------------------
class _Cursor:
    __slots__ = ("b", "o")

    def __init__(self, b: bytes):
        self.b, self.o = b, 0

    def need(self, n: int, hint: int = 0) -> None:
        if self.o + n > len(self.b):
            raise NeedMore(self.o + n, hint)

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        self.need(size)
        v = struct.unpack_from(fmt, self.b, self.o)
        self.o += size
        return v

    def u32(self) -> int:
        return self.unpack("<I")[0]

    def u64(self) -> int:
        return self.unpack("<Q")[0]

    def raw_string(self, hint: int = 0) -> bytes:
        n = self.u64()
        if n > MAX_HEADER:
            raise HeaderError(f"a string of {n} bytes at offset {self.o - 8}")
        self.need(n, hint)
        s = self.b[self.o:self.o + n]
        self.o += n
        return s


def parse_header(buf: bytes) -> dict:
    """Every key/value and tensor info of a GGUF file whose first bytes are `buf`. Raises NeedMore when `buf` ends
    inside the header, HeaderError when it is not a GGUF header."""
    c = _Cursor(buf)
    c.need(24)
    if buf[:4] != b"GGUF":
        raise HeaderError("not a GGUF file (no GGUF magic)")
    c.o = 4
    version = c.u32()
    if version not in (2, 3):
        raise HeaderError(f"GGUF version {version} (2 and 3 are read; a big-endian file reads as a huge number)")
    n_tensors, n_kv = c.unpack("<qq")
    if n_tensors < 0 or n_kv < 0 or n_tensors > 1 << 24 or n_kv > 1 << 24:
        raise HeaderError(f"implausible counts: {n_tensors} tensors, {n_kv} keys")
    kv: dict[str, dict] = {}
    for _ in range(n_kv):
        key = c.raw_string().decode("utf-8", "replace")
        vtype = c.u32()
        if vtype not in GGUF_VALUE_TYPES:
            raise HeaderError(f"key {key!r}: unknown value type {vtype}")
        start = c.o
        if vtype == T_ARR:
            atype, n = c.unpack("<IQ")
            if atype not in GGUF_VALUE_TYPES or atype == T_ARR:
                raise HeaderError(f"key {key!r}: array of type {atype}")
            data_at = c.o
            if atype == T_STR:
                for i in range(n):
                    if c.o + 8 > len(buf):
                        # read on: the strings so far say how long the rest is probably
                        avg = (c.o - data_at) / i if i else 16.0
                        raise NeedMore(c.o + 8, int(c.o + (n - i) * avg * 1.05) + (1 << 20))
                    ln = struct.unpack_from("<Q", buf, c.o)[0]
                    if ln > MAX_HEADER:
                        raise HeaderError(f"key {key!r}: string {i} of {ln} bytes")
                    c.o += 8 + ln
                c.need(0)
                values = None
                if n <= INLINE_ARRAY_MAX:
                    c2 = _Cursor(buf)
                    c2.o = data_at
                    values = [c2.raw_string().decode("utf-8", "replace") for _ in range(n)]
            else:
                fmt = GGUF_VALUE_TYPES[atype][1]
                size = struct.calcsize("<" + fmt) * n
                c.need(size, c.o + size + (1 << 20))
                values = list(struct.unpack_from(f"<{n}{fmt}", buf, c.o)) if n <= INLINE_ARRAY_MAX else None
                c.o += size
            kv[key] = {"type": vtype, "atype": atype, "n": n, "raw": (data_at, c.o), "values": values}
        elif vtype == T_STR:
            s = c.raw_string()
            kv[key] = {"type": vtype, "value": s.decode("utf-8", "replace"), "raw": (start, c.o)}
        else:
            kv[key] = {"type": vtype, "value": c.unpack("<" + GGUF_VALUE_TYPES[vtype][1])[0], "raw": (start, c.o)}
    alignment = 32
    if "general.alignment" in kv:
        a = kv["general.alignment"].get("value")
        if not isinstance(a, int) or a <= 0 or a & (a - 1):
            raise HeaderError(f"general.alignment {a!r} is not a power of two")
        alignment = a
    tensors = []
    for _ in range(n_tensors):
        name = c.raw_string(c.o + (1 << 20)).decode("utf-8", "replace")
        n_dims = c.u32()
        if n_dims < 1 or n_dims > 4:
            raise HeaderError(f"tensor {name!r} has {n_dims} dimensions")
        dims = list(c.unpack(f"<{n_dims}q"))
        ttype, offset = c.unpack("<IQ")
        tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})
    header_end = c.o
    data_offset = (header_end + alignment - 1) // alignment * alignment
    return {"version": version, "n_kv": n_kv, "n_tensors": n_tensors, "kv": kv, "tensors": tensors,
            "header_end": header_end, "alignment": alignment, "data_offset": data_offset}


def tensor_nbytes(ttype: int, dims: list[int]) -> int:
    name, blck, size = GGML_TYPES[ttype]
    if dims[0] % blck:
        raise HeaderError(f"a row of {dims[0]} {name} values is not a whole number of {blck}-value blocks")
    rows = 1
    for d in dims[1:]:
        rows *= d
    return dims[0] // blck * size * rows


def padded(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def check_layout(h: dict, file_size: int) -> tuple[str, int, int]:
    """(problem or "ok", sum of the tensor sizes, size of the data section).

    The rule of ggml/src/gguf.cpp (gguf_init_from_file_impl, "compute the total size of the data section"): in header
    order, every tensor's offset is the sum of the sizes of the tensors before it, each rounded up to the alignment;
    the writer pads the last tensor too (gguf_writer::write_tensor_data), so the file ends at the data offset plus
    that padded total."""
    total, data_size = 0, 0
    problems = []
    for t in h["tensors"]:
        if t["type"] not in GGML_TYPES:
            problems.append(f"{t['name']}: unknown ggml type {t['type']}")
            continue
        try:
            nb = tensor_nbytes(t["type"], t["dims"])
        except HeaderError as e:
            problems.append(f"{t['name']}: {e}")
            continue
        if t["offset"] != data_size:
            problems.append(f"{t['name']}: offset {t['offset']}, expected {data_size}")
            data_size = t["offset"]
        total += nb
        data_size += padded(nb, h["alignment"])
    if h["data_offset"] + data_size != file_size:
        problems.append(f"the data section ends at {h['data_offset'] + data_size}, the file has {file_size} bytes")
    return ("; ".join(problems[:4]) + (f" (+{len(problems) - 4} more)" if len(problems) > 4 else "")
            if problems else "ok"), total, data_size


# ------------------------------------------------------------------------------------------------------------------
# the summary of one file
# ------------------------------------------------------------------------------------------------------------------
def ranges(layers: list[int]) -> str:
    """[0, 1, 2, 4, 40] -> "0-2,4,40"."""
    out, i, s = [], 0, sorted(set(layers))
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[j] + 1:
            j += 1
        out.append(str(s[i]) if i == j else f"{s[i]}-{s[j]}")
        i = j + 1
    return ",".join(out)


def parse_ranges(text: str) -> list[int]:
    """"0-2,4,40" -> [0, 1, 2, 4, 40] (the inverse of ranges)."""
    out: list[int] = []
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def role_of(name: str) -> tuple[str, int | None]:
    """("blk.N.ffn_up_exps.weight", 7) for "blk.7.ffn_up_exps.weight"; (name, None) outside a block."""
    m = BLOCK_RE.search(name)
    if not m:
        return name, None
    return name[:m.start()] + m.group(1) + "blk.N." + name[m.end():], int(m.group(2))


def group_roles(tensors: list[dict]) -> dict:
    by_role: dict[str, list] = {}
    for t in tensors:
        role, layer = role_of(t["name"])
        tname = GGML_TYPES.get(t["type"], (f"type{t['type']}",))[0]
        by_role.setdefault(role, []).append((layer, tuple(t["dims"]), tname))
    out = {}
    for role in sorted(by_role):
        items = by_role[role]
        if items[0][0] is None:      # outside a block: one tensor
            _, dims, tname = items[0]
            out[role] = {"shape": list(dims), "type": tname}
            continue
        entry: dict = {}
        shapes = {}
        for layer, dims, _ in items:
            shapes.setdefault(dims, []).append(layer)
        if len(shapes) == 1:
            entry["shape"] = list(next(iter(shapes)))
        else:
            entry["shapes"] = {"x".join(map(str, d)): ranges(ls) for d, ls in sorted(shapes.items())}
        types: dict[str, list] = {}
        for layer, _, tname in items:
            types.setdefault(tname, []).append(layer)
        entry["types"] = {k: ranges(v) for k, v in sorted(types.items(), key=lambda kv: min(kv[1]))}
        out[role] = entry
    return out


def summarize_kv(h: dict, buf: bytes, texts: dict) -> dict:
    out = {}
    for key, e in h["kv"].items():
        tname = GGUF_VALUE_TYPES[e["type"]][0]
        if e["type"] == T_ARR:
            a, b = e["raw"]
            val = {"n": e["n"], "sha256": hashlib.sha256(buf[a:b]).hexdigest()}
            if e["values"] is not None:
                val["values"] = e["values"]
            out[key] = [f"arr[{GGUF_VALUE_TYPES[e['atype']][0]}]", val]
        elif e["type"] == T_STR and len(e["value"]) > INLINE_STRING_MAX:
            digest = hashlib.sha256(e["value"].encode("utf-8")).hexdigest()
            texts[digest] = e["value"]
            out[key] = [tname, {"len": len(e["value"]), "sha256": digest}]
        else:
            out[key] = [tname, e["value"]]
    return out


def summarize_file(info: dict, h: dict | None, buf: bytes | None, texts: dict, problem: str | None) -> dict:
    s = {"path": info["path"], "size": info["size"]}
    if info.get("sha256"):
        s["sha256"] = info["sha256"]
    elif info.get("blob"):
        s["git_blob"] = info["blob"]
    if h is None:
        s["kind"] = "other"
        if buf is not None and len(buf) == info["size"] and "sha256" not in s:
            s["sha256"] = hashlib.sha256(buf).hexdigest()
        if problem:
            s["problem"] = problem
        return s
    layout, total, data_size = check_layout(h, info["size"])
    s["kind"] = "gguf"
    s["gguf"] = {"version": h["version"], "header_bytes": h["header_end"], "alignment": h["alignment"],
                 "data_offset": h["data_offset"], "n_kv": h["n_kv"], "n_tensors": h["n_tensors"],
                 "tensor_bytes": total, "data_size": data_size, "layout": layout}
    kv = h["kv"]
    if any(k in kv for k in ("split.no", "split.count", "split.tensors.count")):
        s["split"] = {"no": kv.get("split.no", {}).get("value"), "count": kv.get("split.count", {}).get("value"),
                      "tensors_count": kv.get("split.tensors.count", {}).get("value")}
    s["kv"] = summarize_kv(h, buf, texts)
    s["roles"] = group_roles(h["tensors"])
    return s


# ------------------------------------------------------------------------------------------------------------------
# HTTP
# ------------------------------------------------------------------------------------------------------------------
class Http:
    def __init__(self, ca_bundle: str | None, timeout: float = 120.0, retries: int = 4, token: str | None = None):
        self.ctx = ssl.create_default_context(cafile=ca_bundle) if ca_bundle else ssl.create_default_context()
        self.opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=self.ctx))
        self.timeout, self.retries, self.token = timeout, retries, token
        self.bytes = 0
        self.requests = 0
        self.lock = threading.Lock()

    def get(self, url: str, start: int | None = None, end: int | None = None) -> bytes:
        """The bytes [start, end] (inclusive) of url, or all of it; never more than asked for, even when a
        server ignores the Range header."""
        headers = {"User-Agent": USER_AGENT}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        limit = None
        if start is not None:
            headers["Range"] = f"bytes={start}-{end}"
            limit = end - start + 1
        last = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(url, headers=headers)
                with self.opener.open(req, timeout=self.timeout) as r:
                    if start is not None and r.status == 200 and start != 0:
                        raise RuntimeError(f"{url}: the server ignored the range request")
                    chunks, got = [], 0
                    while limit is None or got < limit:
                        chunk = r.read(1 << 20 if limit is None else min(1 << 20, limit - got))
                        if not chunk:
                            break
                        chunks.append(chunk)
                        got += len(chunk)
                    data = b"".join(chunks)
                with self.lock:
                    self.bytes += len(data)
                    self.requests += 1
                return data
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404):
                    raise RuntimeError(f"{url}: HTTP {e.code} {e.reason}") from None
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = e
            time.sleep(min(30.0, 2.0 ** attempt))
        raise RuntimeError(f"{url}: {last}")


def resolve_url(repo: str, revision: str, path: str) -> str:
    return f"{HF_ENDPOINT}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


def list_files(http: Http, repo: str, revision: str, listing: str | None) -> tuple[list[dict], str]:
    """[{path, size, sha256 (LFS files), blob}] of the repository at `revision`, and the commit it resolves to."""
    if listing:
        with open(listing, encoding="utf-8") as f:
            d = json.load(f)
    else:
        url = f"{HF_ENDPOINT}/api/models/{repo}/revision/{urllib.parse.quote(revision, safe='')}?blobs=true"
        d = json.loads(http.get(url).decode("utf-8"))
    files = []
    for s in d.get("siblings") or []:
        lfs = s.get("lfs") or {}
        size = s.get("size", lfs.get("size"))
        if size is None:
            raise RuntimeError(f"the listing has no size for {s.get('rfilename')}: list it with ?blobs=true")
        files.append({"path": s["rfilename"], "size": int(size), "sha256": lfs.get("sha256"),
                      "blob": s.get("blobId")})
    if not files:
        raise RuntimeError("the listing names no files")
    return sorted(files, key=lambda f: f["path"]), d.get("sha") or revision


# ------------------------------------------------------------------------------------------------------------------
# reading one file
# ------------------------------------------------------------------------------------------------------------------
def cache_path(cache: str, revision: str, path: str) -> str:
    return os.path.join(cache, revision, *path.split("/")) + ".head"


def read_file_header(http: Http, repo: str, revision: str, info: dict, cache: str | None,
                     small_max: int) -> tuple[dict | None, bytes | None, str | None]:
    """(parsed header, the header bytes up to the data offset, problem) for a GGUF-format file; (None, the whole
    content when it is small, None) for another file."""
    size, url = info["size"], resolve_url(repo, revision, info["path"])
    if size == 0:
        return None, b"", None
    cp = cache_path(cache, revision, info["path"]) if cache else None
    buf = b""
    if cp and os.path.isfile(cp):
        with open(cp, "rb") as f:
            buf = f.read()
    if not buf:
        buf = http.get(url, 0, min(size, FIRST_READ if size > small_max else small_max) - 1)
    if buf[:4] != b"GGUF":
        return None, (buf if size <= small_max and len(buf) == size else None), None
    while True:
        try:
            h = parse_header(buf)
            break
        except NeedMore as e:
            if len(buf) >= size or e.need > min(size, MAX_HEADER):
                return None, None, f"the header does not end within {min(size, MAX_HEADER)} bytes"
            want = min(size, MAX_HEADER, max(e.hint, e.need, len(buf) + (1 << 20)))
            buf += http.get(url, len(buf), want - 1)
        except HeaderError as e:
            return None, None, str(e)
    keep = buf[:min(h["data_offset"], len(buf))]
    if len(keep) < h["data_offset"] and h["data_offset"] <= size:
        keep += http.get(url, len(keep), h["data_offset"] - 1)
    if cp and not os.path.isfile(cp):
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        tmp = cp + ".tmp"
        with open(tmp, "wb") as f:
            f.write(keep)
        os.replace(tmp, cp)
    return h, keep, None


# ------------------------------------------------------------------------------------------------------------------
# the stub tree
# ------------------------------------------------------------------------------------------------------------------
def _set_sparse_windows(f) -> bool:
    """Mark an open file sparse on NTFS (FSCTL_SET_SPARSE), so that extending it allocates nothing."""
    import ctypes
    import msvcrt
    from ctypes import wintypes
    handle = msvcrt.get_osfhandle(f.fileno())
    returned = wintypes.DWORD(0)
    ok = ctypes.windll.kernel32.DeviceIoControl(wintypes.HANDLE(handle), 0x000900C4, None, 0, None, 0,
                                                ctypes.byref(returned), None)
    return bool(ok)


def allocated_bytes(path: str) -> int | None:
    """The bytes a file occupies on disk (st_blocks), or None where the OS does not say (Windows)."""
    st = os.stat(path)
    blocks = getattr(st, "st_blocks", None)
    return None if blocks is None else blocks * 512


def write_stub(root: str, info: dict, head: bytes | None) -> None:
    """root/<path>: `head` followed by zeros up to the real size, the zeros sparse. A file that exists with the
    right size and the same leading bytes is left as it is."""
    dest = os.path.join(root, *info["path"].split("/"))
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    head = head or b""
    if os.path.isfile(dest) and os.path.getsize(dest) == info["size"]:
        with open(dest, "rb") as f:
            if f.read(len(head)) == head:
                return
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        if os.name == "nt" and info["size"] > len(head) and not _set_sparse_windows(f):
            raise RuntimeError(f"{dest}: the file system cannot make sparse files; a stub tree would take "
                               f"{info['size']:,} bytes of disk for this file alone")
        f.write(head)
        if info["size"] > len(head):
            f.truncate(info["size"])
    os.replace(tmp, dest)
    used = allocated_bytes(dest)
    if used is not None and info["size"] > (64 << 20) and used > len(head) + (64 << 20):
        raise RuntimeError(f"{dest}: the stub occupies {used:,} bytes on disk: the file system does not keep it "
                           "sparse")


# ------------------------------------------------------------------------------------------------------------------
# the summary file
# ------------------------------------------------------------------------------------------------------------------
def _dump(v) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(", ", ": "))


def write_summary(path: str, summary: dict) -> int:
    """One line per key/value and per role, so a diff names what changed. Returns the size in bytes."""
    lines = ["{"]
    head = [k for k in summary if k not in ("files", "texts")]
    for k in head:
        lines.append(f" {_dump(k)}: {_dump(summary[k])},")
    lines.append(' "files": [')
    for i, f in enumerate(summary["files"]):
        lines.append("  {")
        keys = list(f)
        for j, k in enumerate(keys):
            comma = "," if j + 1 < len(keys) else ""
            if k in ("kv", "roles"):
                lines.append(f"   {_dump(k)}: {{")
                items = list(f[k].items())
                for n, (kk, vv) in enumerate(items):
                    lines.append(f"    {_dump(kk)}: {_dump(vv)}{',' if n + 1 < len(items) else ''}")
                lines.append(f"   }}{comma}")
            else:
                lines.append(f"   {_dump(k)}: {_dump(f[k])}{comma}")
        lines.append("  }" + ("," if i + 1 < len(summary["files"]) else ""))
    lines.append(" ],")
    lines.append(' "texts": {')
    texts = sorted(summary["texts"].items())
    for n, (k, v) in enumerate(texts):
        lines.append(f"  {_dump(k)}: {_dump(v)}{',' if n + 1 < len(texts) else ''}")
    lines.append(" }")
    lines.append("}")
    data = ("\n".join(lines) + "\n").encode("utf-8")
    json.loads(data)                                     # (well-formed)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)
    return len(data)


def load_summary(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def kv_value(entry: dict, key: str, default=None, texts: dict | None = None):
    """The value of a key in a file entry of the summary (an array's values when it kept them; a long string from
    texts when given)."""
    e = entry.get("kv", {}).get(key)
    if e is None:
        return default
    t, v = e
    if t.startswith("arr["):
        return v.get("values", default)
    if t == "str" and isinstance(v, dict):
        return texts.get(v["sha256"], default) if texts is not None else default
    return v


# ------------------------------------------------------------------------------------------------------------------
# command line
# ------------------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read the GGUF headers of a Hugging Face repository with range "
                                             "requests: a summary JSON and a sparse stub tree.")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION, help="commit, branch or tag (default: the pinned one)")
    ap.add_argument("--out", help="write the summary JSON here")
    ap.add_argument("--stubs", metavar="DIR", help="write the sparse stub tree here")
    ap.add_argument("--cache", metavar="DIR", help="keep the downloaded headers here and reuse them")
    ap.add_argument("--listing", metavar="FILE", help="a saved /api/models/<repo>/revision/<rev>?blobs=true answer")
    ap.add_argument("--only", nargs="*", default=[], metavar="GLOB", help="only these paths (fnmatch patterns)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--small-max", type=int, default=SMALL_FILE_MAX,
                    help=f"copy non-GGUF files up to this size into the stub tree (default {SMALL_FILE_MAX})")
    ap.add_argument("--ca-bundle", default=os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE"))
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="a Hugging Face token (default $HF_TOKEN)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if not a.out and not a.stubs:
        ap.error("nothing to do: give --out and/or --stubs")
    say = (lambda *x: None) if a.quiet else (lambda *x: print(*x, flush=True))

    http = Http(a.ca_bundle, token=a.token)
    files, commit = list_files(http, a.repo, a.revision, a.listing)
    if a.only:
        files = [f for f in files if any(fnmatch.fnmatch(f["path"], p) for p in a.only)]
    say(f"{a.repo}@{commit}: {len(files)} files, {sum(f['size'] for f in files):,} bytes")

    results: dict[str, tuple] = {}

    def one(info: dict):
        try:
            h, buf, problem = read_file_header(http, a.repo, commit, info, a.cache, a.small_max)
        except Exception as e:  # noqa: BLE001 - reported per file, the others go on
            return info, None, None, f"{type(e).__name__}: {e}"
        return info, h, buf, problem

    t0 = time.time()
    bad = 0
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        for info, h, buf, problem in ex.map(one, files):
            results[info["path"]] = (info, h, buf, problem)
            if problem:
                bad += 1
                say(f"  {info['path']}: PROBLEM {problem}")
            elif h is not None:
                say(f"  {info['path']}: GGUF v{h['version']}, {h['n_kv']} keys, {h['n_tensors']} tensors, header "
                    f"{h['header_end']:,} bytes")
            else:
                say(f"  {info['path']}: not GGUF ({info['size']:,} bytes)")
    say(f"read {http.requests} ranges, {http.bytes:,} bytes, in {time.time() - t0:.1f} s")

    if a.out:
        texts: dict[str, str] = {}
        out_files = []
        for f in files:
            info, h, buf, problem = results[f["path"]]
            entry = summarize_file(info, h, buf, texts, problem)
            if h is not None and entry["gguf"]["layout"] != "ok":
                bad += 1
                say(f"  {info['path']}: LAYOUT {entry['gguf']['layout']}")
            out_files.append(entry)
        summary = {
            "about": "Project Maya - qwen4moe: the GGUF headers of a Hugging Face repository (no weights), made by "
                     "tools/qwen4/real_headers.py",
            "format": SUMMARY_FORMAT,
            "repo": a.repo,
            "revision": commit,
            "notes": {
                "kv": "key: [GGUF type, value]; arr[T]: {n, sha256, values when n <= %d}; a string longer than %d "
                      "characters: {len, sha256}, its text under texts" % (INLINE_ARRAY_MAX, INLINE_STRING_MAX),
                "sha256 of an array": "over its elements as the file stores them: little-endian numbers; each "
                                      "string as a u64 byte count and its UTF-8 bytes",
                "roles": "tensors with the block number replaced by N; shape in ggml order (ne0 first); types: "
                         "ggml type -> the blocks that use it (a-b ranges)",
                "gguf": "header_bytes: end of the tensor infos; data_offset: header rounded up to the alignment; "
                        "tensor_bytes: sum of the tensor sizes; data_size: the sizes each rounded up to the "
                        "alignment (gguf.cpp); layout: ok when the offsets follow in header order and the file "
                        "ends at data_offset + data_size",
            },
            "files": out_files,
            "texts": texts,
        }
        n = write_summary(a.out, summary)
        say(f"wrote {a.out}: {n:,} bytes, {len(out_files)} files")

    if a.stubs:
        made = 0
        for f in files:
            info, h, buf, problem = results[f["path"]]
            if problem and h is None and buf is None and info["size"] > a.small_max:
                say(f"  {info['path']}: no stub ({problem})")
                continue
            write_stub(a.stubs, info, buf)
            made += 1
        say(f"wrote {made} stubs under {a.stubs}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
