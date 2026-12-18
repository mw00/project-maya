#!/usr/bin/env python3
# Project Maya - qwen4moe
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
"""The real Qwen4 vocabulary (Qwen4-35B-A3B) and its tokenizer goldens, from llama.cpp at commit c1ba741d.

  vocab      writes bench/qwen4moe/real-vocab.gguf: the key/values of a real Qwen4-35B-A3B GGUF that the vocabulary
             and the architecture need (general.*, qwen4exp.*, tokenizer.*), byte for byte as the source file holds
             them, with no tensors and without the keys that describe the tensors or the split (general.file_type,
             general.quantization_version, quantize.*, split.*).  The source is the header of one of the repo's
             GGUFs, read with HTTP range requests (its first ~11 MB, never tensor data), or a local file (--from).
             Then it checks the file: the pinned facts below (EXPECT), the chat template against the vendored one,
             Hugging Face's own reading of the repo (its API's eos token and template), and llama.cpp's
             vocabulary-only load (llama-tokenize's log: n_vocab, n_merges, the special tokens).
             Beside it, real-vocab.source.json records where it came from.
  check-all  builds the same file from the header of every main GGUF of the repo (each quant's first file): all
             must be byte-identical; the tokenizer keys of the MTP file must be identical too.
  cases      writes tests/qwen4moe/tokenizer/real_cases.json: the texts to encode (the tiny goldens' texts, what a
             248k vocabulary makes interesting, every prompt of tests/qwen4moe/chat/render_goldens.json) and the
             id runs to decode.
  goldens    writes tests/qwen4moe/tokenizer/real_goldens.json: llama-tokenize's ids for every text with special
             tokens parsed and not (llama-tokenize -f TEXT --ids --no-escape [--no-parse-special]; the second run
             only where the text holds a control token's text, the one place the two modes can differ); and from a
             small program against libllama (its source is below; compiled here): llama_token_to_piece of every id,
             llama_detokenize of every id run, the vocabulary's facts (special ids, end-of-generation set, token
             attributes), and llama_tokenize once more, both ways (it must agree with llama-tokenize on every text).
             --ids-cache keeps llama-tokenize's answers (one run loads the 248k vocabulary: ~0.4 s) for a rerun.
  all        vocab, cases, goldens (add --check-all to run check-all after vocab).

Network: huggingface.co and the CDN it redirects to (set SSL_CERT_FILE where a proxy re-signs TLS); only byte
ranges of headers are read.  llama.cpp: a checkout at c1ba741d with a CPU build in build-cpu/bin (llama-tokenize,
libllama.so): --llama-dir or LLAMA_CPP_DIR.  A C++17 compiler for the oracle program: CXX (default g++).

  python tools/qwen4/make_real_vocab.py all --check-all
  python tools/qwen4/make_real_vocab.py vocab --from /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
QUANTS = ("BF16", "Q8_0", "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_S", "UD-IQ2_M", "UD-IQ3_XXS",
          "UD-IQ3_S", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-IQ4_XS", "UD-IQ4_NL", "UD-Q4_K_S", "UD-Q4_K_M", "UD-Q4_K_XL",
          "UD-Q5_K_S", "UD-Q5_K_M", "UD-Q5_K_XL", "UD-Q6_K", "UD-Q6_K_XL", "UD-Q8_K_XL")
MTP_FILE = "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
DEFAULT_FILE = "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"


def main_file(quant: str) -> str:
    """The first file of a quant (the one with the header the others lack)."""
    parts = 3 if quant == "BF16" else 2
    return f"{quant}/Qwen4-35B-A3B-{quant}-00001-of-{parts:05d}.gguf"


VOCAB_OUT = ROOT / "bench" / "qwen4moe" / "real-vocab.gguf"
CASES_OUT = ROOT / "tests" / "qwen4moe" / "tokenizer" / "real_cases.json"
GOLDENS_OUT = ROOT / "tests" / "qwen4moe" / "tokenizer" / "real_goldens.json"
RENDER_GOLDENS = ROOT / "tests" / "qwen4moe" / "chat" / "render_goldens.json"
VENDORED_TEMPLATE = ROOT / "ref" / "llama.cpp-qwen4" / "models" / "templates" / "Qwen4-35B-A3B.jinja"
DEFAULT_LLAMA = Path(os.environ.get("LLAMA_CPP_DIR", "/home/user/ggml-org/llama.cpp"))
SPEC_COMMIT = "c1ba741d"
SEED = 20261204
PIECE_BLOCK = 4096          # ids per digest block of the pieces of every id

# What the real vocabulary is: checked on every file this tool builds or reads (a later revision of the repo with a
# different vocabulary stops here instead of producing goldens for something else).
EXPECT = {
    "general.architecture": "qwen4exp",
    "tokenizer.ggml.model": "gpt2",
    "tokenizer.ggml.pre": "qwen4",
    "tokenizer.ggml.eos_token_id": 248046,
    "tokenizer.ggml.padding_token_id": 248044,
    "tokenizer.ggml.add_bos_token": False,
    "tokenizer.ggml.add_eos_token": False,
    "tokenizer.ggml.clean_spaces": False,
    "qwen4exp.block_count": 41,
    "qwen4exp.nextn_predict_layers": 1,
    "qwen4exp.embedding_length": 2048,
    "qwen4exp.context_length": 1048576,
    "qwen4exp.expert_count": 256,
    "qwen4exp.expert_used_count": 8,
    "qwen4exp.ple.eos_token_id": 248044,
    "qwen4exp.ple.image_token_id": 248056,
}
EXPECT_COUNTS = {"tokens": 248320, "merges": 247587, "types": {1: 248044, 3: 33, 5: 243}}
EXPECT_TOKENS = {0: "!", 15: "0", 32: "A", 198: "\u010a", 220: "\u0120", 271: "\u010a\u010a", 279: "\u0120the",
                 1814: "\u0120world", 9419: "Hello", 99986: "\u00e4\u00b8\u0143\u00e6\u0138\u0129",
                 169706: "\u00f0\u0141\u013a\u0122", 248044: "<|endoftext|>", 248045: "<|im_start|>",
                 248046: "<|im_end|>", 248056: "<|image_pad|>", 248058: "<tool_call>", 248059: "</tool_call>",
                 248068: "<think>", 248069: "</think>", 248076: "<|audio_pad|>", 248077: "[PAD248077]",
                 248319: "[PAD248319]"}
EXPECT_MERGES = {0: "\u0120 \u0120", 1: "\u0120\u0120 \u0120\u0120", 2: "i n", 3: "\u0120 t"}

# ---------------------------------------------------------------------------------------------------------------
# GGUF headers

UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)
_SCALAR = {UINT8: "B", INT8: "b", UINT16: "H", INT16: "h", UINT32: "I", INT32: "i", FLOAT32: "f", BOOL: "?",
           UINT64: "Q", INT64: "q", FLOAT64: "d"}
_SIZE = {t: struct.calcsize("<" + f) for t, f in _SCALAR.items()}
ATTR_UNKNOWN, ATTR_CONTROL = 1, 8          # llama_token_attr bits
DROP_KEYS = frozenset(("general.file_type", "general.quantization_version", "general.alignment"))
DROP_PREFIXES = ("split.", "quantize.")


def hf_url(path: str, repo: str = REPO, revision: str = REVISION) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


def _https_get(url: str, headers: dict, timeout: float = 300):
    """(status, the response headers (case-insensitive), body)."""
    ctx = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or None)
    req = urllib.request.Request(url, headers={"User-Agent": "maya-qwen4moe-vocab/1", **headers})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return r.status, r.headers, r.read()


class Source:
    """The first bytes of a GGUF file, read as the parser needs them: a local file, or an HTTP URL read with range
    requests (never more than `limit` bytes, so never the tensor data of a model file)."""

    def __init__(self, path: Path | None = None, url: str | None = None, chunk: int = 4 << 20,
                 limit: int = 64 << 20):
        self.path, self.url, self.chunk, self.limit = path, url, chunk, limit
        self.buf = bytearray()
        self.requests = 0
        self.file_size = path.stat().st_size if path else None

    @property
    def name(self) -> str:
        return str(self.path) if self.path else self.url

    def ensure(self, end: int) -> None:
        if end <= len(self.buf):
            return
        if end > self.limit:
            raise ValueError(f"{self.name}: the header runs past {self.limit} bytes")
        start, stop = len(self.buf), min(self.limit, max(end, len(self.buf) + self.chunk))
        if self.path is not None:
            with open(self.path, "rb") as f:
                f.seek(start)
                data = f.read(stop - start)
        else:
            status, headers, data = _https_get(self.url, {"Range": f"bytes={start}-{stop - 1}"})
            if status != 206:
                raise ValueError(f"{self.url}: HTTP {status} to a range request (expected 206)")
            total = (headers.get("Content-Range") or "").rpartition("/")[2]
            if total.isdigit():
                self.file_size = int(total)
        self.requests += 1
        if len(data) < min(end, self.file_size or end) - start:
            raise ValueError(f"{self.name}: the file ends inside its header")
        self.buf += data


class Header:
    """A GGUF header's key/values: per key its value type, its byte span [start, end) (key included) and its value
    (decoded where `decode(key)` says so)."""

    def __init__(self, src: Source, decode=lambda key: True):
        self.src = src
        src.ensure(24)
        buf = src.buf
        if bytes(buf[:4]) != b"GGUF":
            raise ValueError(f"{src.name}: not a GGUF file")
        self.version, self.n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
        if self.version not in (2, 3):
            raise ValueError(f"{src.name}: GGUF version {self.version}")
        self.kv: dict[str, tuple[int, int | None, int, int, object]] = {}
        pos = 24
        for _ in range(n_kv):
            start = pos
            key, pos = self._string(pos)
            src.ensure(pos + 4)
            (vtype,) = struct.unpack_from("<I", src.buf, pos)
            value, subtype, pos = self._value(pos + 4, vtype, decode(key))
            if key in self.kv:
                raise ValueError(f"{src.name}: duplicate key {key}")
            self.kv[key] = (vtype, subtype, start, pos, value)
        self.kv_end = pos

    def _string(self, pos: int, keep: bool = True) -> tuple[str | None, int]:
        self.src.ensure(pos + 8)
        (n,) = struct.unpack_from("<Q", self.src.buf, pos)
        self.src.ensure(pos + 8 + n)
        text = bytes(self.src.buf[pos + 8:pos + 8 + n]).decode("utf-8", "surrogateescape") if keep else None
        return text, pos + 8 + n

    def _value(self, pos: int, vtype: int, keep: bool):
        src = self.src
        if vtype == STRING:
            text, pos = self._string(pos, keep)
            return text, None, pos
        if vtype in _SCALAR:
            src.ensure(pos + _SIZE[vtype])
            return struct.unpack_from("<" + _SCALAR[vtype], src.buf, pos)[0], None, pos + _SIZE[vtype]
        if vtype != ARRAY:
            raise ValueError(f"{src.name}: value type {vtype}")
        src.ensure(pos + 12)
        sub, n = struct.unpack_from("<IQ", src.buf, pos)
        pos += 12
        if sub in _SCALAR:
            end = pos + n * _SIZE[sub]
            src.ensure(end)
            items = list(struct.unpack_from(f"<{n}{_SCALAR[sub]}", src.buf, pos)) if keep else None
            return items, sub, end
        if sub != STRING:
            raise ValueError(f"{src.name}: an array of value type {sub}")
        items = [] if keep else None
        for _ in range(n):
            text, pos = self._string(pos, keep)
            if keep:
                items.append(text)
        return items, sub, pos

    def get(self, key: str, default=None):
        return self.kv[key][4] if key in self.kv else default

    def raw(self, key: str) -> bytes:
        _, _, start, end, _ = self.kv[key]
        return bytes(self.src.buf[start:end])

    def architecture(self) -> str:
        return self.get("general.architecture") or ""


def kept_keys(h: Header) -> tuple[list[str], list[str]]:
    """The keys a vocabulary-only file keeps, in the source's order, and the ones it drops."""
    arch = h.architecture()
    keep, drop = [], []
    for key in h.kv:
        ok = (key.startswith(("general.", "tokenizer.", arch + ".")) and key not in DROP_KEYS
              and not key.startswith(DROP_PREFIXES))
        (keep if ok else drop).append(key)
    return keep, drop


def vocab_file_bytes(h: Header) -> bytes:
    """GGUF magic, the source's version, no tensors, the kept key/values verbatim, padded to 32 bytes (as gguf.cpp's
    writer pads the header of a file without tensors)."""
    keep, _ = kept_keys(h)
    out = bytearray(b"GGUF" + struct.pack("<IQQ", h.version, 0, len(keep)))
    for key in keep:
        out += h.raw(key)
    out += b"\0" * (-len(out) % 32)
    return bytes(out)


def section_digest(h: Header, prefix: str) -> str:
    return hashlib.sha256(b"".join(h.raw(k) for k in h.kv if k.startswith(prefix))).hexdigest()


def sha256_file(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            d.update(block)
    return d.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# vocab

def check_vocabulary(h: Header, name: str) -> list[str]:
    """The pinned facts of the real vocabulary; returns the problems found."""
    bad = []
    for key, want in EXPECT.items():
        got = h.get(key)
        if got != want or type(got) is not type(want):
            bad.append(f"{key} = {got!r}, expected {want!r}")
    tokens, types, merges = (h.get("tokenizer.ggml.tokens") or [], h.get("tokenizer.ggml.token_type") or [],
                             h.get("tokenizer.ggml.merges") or [])
    if len(tokens) != EXPECT_COUNTS["tokens"] or len(types) != len(tokens):
        bad.append(f"{len(tokens)} tokens / {len(types)} types, expected {EXPECT_COUNTS['tokens']}")
    if len(merges) != EXPECT_COUNTS["merges"]:
        bad.append(f"{len(merges)} merges, expected {EXPECT_COUNTS['merges']}")
    counts: dict[int, int] = {}
    for t in types:
        counts[t] = counts.get(t, 0) + 1
    if counts != EXPECT_COUNTS["types"]:
        bad.append(f"token types {counts}, expected {EXPECT_COUNTS['types']}")
    for i, text in EXPECT_TOKENS.items():
        if i >= len(tokens) or tokens[i] != text:
            bad.append(f"token {i} is {tokens[i] if i < len(tokens) else None!r}, expected {text!r}")
    for i, text in EXPECT_MERGES.items():
        if i >= len(merges) or merges[i] != text:
            bad.append(f"merge {i} is {merges[i] if i < len(merges) else None!r}, expected {text!r}")
    if len(set(tokens)) != len(tokens):
        bad.append("duplicate token texts")
    return [f"{name}: {b}" for b in bad]


def llama_vocab_log(llama_tokenize: Path, vocab: Path) -> tuple[dict, str]:
    """llama.cpp's vocabulary-only load of the file (llama-tokenize with its log on): the print_info lines."""
    p = subprocess.run([str(llama_tokenize), "-m", str(vocab), "-p", "Hello world", "--ids", "-v"],
                       capture_output=True, timeout=300)
    if p.returncode != 0:
        raise SystemExit(f"llama-tokenize could not load {vocab} (exit {p.returncode}):\n"
                         f"{p.stderr.decode(errors='replace')[-2000:]}")
    facts = {}
    for line in p.stderr.decode("utf-8", "replace").splitlines():
        m = re.search(r"\bprint_info: (.+?)\s+= (.*)$", line)
        if m:
            facts.setdefault(m.group(1).strip(), []).append(m.group(2).strip())
    return facts, p.stdout.decode().strip()


def hf_api_check(h: Header, repo: str, revision: str) -> list[str]:
    """Hugging Face's own reading of the repo's GGUF (api/models/...: gguf.eos_token, gguf.chat_template)."""
    url = f"https://huggingface.co/api/models/{repo}/revision/{revision}"
    _, _, body = _https_get(url, {})
    info = json.loads(body)
    gguf = info.get("gguf") or {}
    tokens = h.get("tokenizer.ggml.tokens")
    notes = []
    if info.get("sha") != revision:
        notes.append(f"the API names revision {info.get('sha')}")
    if gguf.get("architecture") != h.get("general.architecture"):
        notes.append(f"API architecture {gguf.get('architecture')!r}")
    if gguf.get("context_length") != h.get(f"{h.architecture()}.context_length"):
        notes.append(f"API context_length {gguf.get('context_length')!r}")
    if gguf.get("eos_token") != tokens[h.get("tokenizer.ggml.eos_token_id")]:
        notes.append(f"API eos_token {gguf.get('eos_token')!r}")
    if gguf.get("chat_template") != h.get("tokenizer.chat_template"):
        notes.append("the API's chat template differs")
    return notes


def cmd_vocab(a) -> dict:
    if a.from_file:
        src, origin = Source(path=Path(a.from_file)), {"file": os.path.abspath(a.from_file)}
    else:
        url = hf_url(a.file, a.repo, a.revision)
        src, origin = Source(url=url), {"repo": a.repo, "revision": a.revision, "file": a.file, "url": url}
    t0 = time.monotonic()
    h = Header(src)
    keep, drop = kept_keys(h)
    data = vocab_file_bytes(h)
    origin.update({"file_size": src.file_size, "header_bytes": h.kv_end, "bytes_read": len(src.buf),
                   "read_sha256": hashlib.sha256(bytes(src.buf)).hexdigest(), "range_requests": src.requests,
                   "n_tensors": h.n_tensors})
    print(f"read {len(src.buf)} bytes of {src.name} in {src.requests} request(s), {time.monotonic() - t0:.1f} s: "
          f"{len(h.kv)} keys, key/values end at {h.kv_end}")
    problems = check_vocabulary(h, "source")
    if problems:
        raise SystemExit("not the expected vocabulary:\n  " + "\n  ".join(problems))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"wrote {out} ({len(data)} bytes, sha256 {digest}): kept {len(keep)} keys, dropped {', '.join(drop)}")

    # read it back: the same key/values, byte for byte
    v = Header(Source(path=out))
    if v.n_tensors != 0 or list(v.kv) != keep or any(v.raw(k) != h.raw(k) for k in keep):
        raise SystemExit(f"{out}: does not read back as the kept key/values")
    problems = check_vocabulary(v, str(out))
    if problems:
        raise SystemExit("\n".join(problems))
    template = v.get("tokenizer.chat_template")
    tsha = hashlib.sha256(template.encode("utf-8", "surrogateescape")).hexdigest()
    vendored = VENDORED_TEMPLATE.read_bytes() if VENDORED_TEMPLATE.is_file() else None
    same_template = vendored is not None and hashlib.sha256(vendored).hexdigest() == tsha
    print(f"chat template: {len(template)} characters, sha256 {tsha[:16]}..., "
          f"{'byte-identical to' if same_template else 'DIFFERENT from'} {VENDORED_TEMPLATE.relative_to(ROOT)}")
    record = {"vocab_file": os.path.relpath(out, ROOT), "size": len(data), "sha256": digest, "source": origin,
              "kept_keys": keep, "dropped_keys": drop, "chat_template_sha256": tsha,
              "chat_template_is_vendored": same_template}
    tokens = v.get("tokenizer.ggml.tokens")
    record["facts"] = {"tokens": len(tokens), "merges": len(v.get("tokenizer.ggml.merges")),
                       "eos": [v.get("tokenizer.ggml.eos_token_id"), tokens[v.get("tokenizer.ggml.eos_token_id")]],
                       "pad": [v.get("tokenizer.ggml.padding_token_id"),
                               tokens[v.get("tokenizer.ggml.padding_token_id")]],
                       "tokens_sha256": section_digest(v, "tokenizer.ggml.tokens"),
                       "merges_sha256": section_digest(v, "tokenizer.ggml.merges")}
    if not a.from_file and not a.offline:
        notes = hf_api_check(v, a.repo, a.revision)
        record["hf_api"] = "agrees" if not notes else notes
        print("Hugging Face API (eos token, template, architecture, context length): " +
              ("agrees" if not notes else "; ".join(notes)))
    exe = Path(a.llama_dir) / "build-cpu" / "bin" / "llama-tokenize"
    if exe.is_file():
        facts, ids = llama_vocab_log(exe, out)
        want = {"n_vocab": str(len(tokens)), "n_merges": str(len(v.get("tokenizer.ggml.merges"))),
                "vocab only": "1"}
        seen = {k: (facts.get(k) or [""])[0] for k in ("n_vocab", "n_merges", "vocab type", "EOS token", "EOT token",
                                                        "PAD token", "BOS token", "LF token")}
        seen["EOG tokens"] = facts.get("EOG token", [])
        record["llama_load"] = {"print_info": seen, "Hello world": ids}
        for k, w in want.items():
            if k == "vocab only":
                continue
            if seen.get(k) != w:
                raise SystemExit(f"llama.cpp reads {k} = {seen.get(k)!r}, expected {w}")
        print(f"llama.cpp {SPEC_COMMIT} vocab-only load: n_vocab {seen['n_vocab']}, n_merges {seen['n_merges']}, "
              f"EOS {seen['EOS token']}, EOT {seen['EOT token']}, PAD {seen['PAD token']}, "
              f"EOG {', '.join(seen['EOG tokens'])}; 'Hello world' -> {ids}")
    else:
        print(f"(no {exe}: llama.cpp's load not checked)")
    sidecar = out.with_suffix(".source.json")
    old = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
    if old.get("sha256") == digest and "check_all" in old:
        record["check_all"] = old["check_all"]
    sidecar.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {sidecar}")
    return record


def cmd_check_all(a) -> dict:
    out = Path(a.out)
    ref = out.read_bytes()
    ref_sha = hashlib.sha256(ref).hexdigest()
    ref_h = Header(Source(path=out))
    ref_tok = section_digest(ref_h, "tokenizer.")
    files = [main_file(q) for q in QUANTS]

    def one(path: str):
        src = Source(url=hf_url(path, a.repo, a.revision))
        h = Header(src, decode=lambda key: not key.startswith("tokenizer.ggml."))
        if path == MTP_FILE:
            return path, len(src.buf), section_digest(h, "tokenizer."), h
        return path, len(src.buf), hashlib.sha256(vocab_file_bytes(h)).hexdigest(), h

    same, differ, mtp = [], [], {}
    total = 0
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max(1, a.jobs)) as ex:
        for path, nread, digest, h in ex.map(one, files + [MTP_FILE]):
            total += nread
            if path == MTP_FILE:
                keys = list(h.kv)
                mtp = {"file": path, "tokenizer_keys_identical": digest == ref_tok,
                       "n_tensors": h.n_tensors, "keys_not_in_vocab_file": [k for k in keys if k not in ref_h.kv],
                       "vocab_keys_missing": [k for k in ref_h.kv if k not in h.kv]}
                print(f"  {path}: tokenizer keys {'identical' if digest == ref_tok else 'DIFFER'}")
                continue
            ok = digest == ref_sha
            (same if ok else differ).append(path)
            print(f"  {path}: {nread} bytes read, vocabulary file {'identical' if ok else 'DIFFERS: ' + digest}")
    result = {"revision": a.revision, "identical": same, "differ": differ, "mtp": mtp,
              "bytes_read": total, "seconds": round(time.monotonic() - t0, 1)}
    print(f"{len(same)} of {len(files)} main files give the identical vocabulary file ({total / 1e6:.0f} MB of "
          f"headers read); MTP tokenizer keys {'identical' if mtp.get('tokenizer_keys_identical') else 'DIFFER'}")
    sidecar = out.with_suffix(".source.json")
    if sidecar.is_file():
        record = json.loads(sidecar.read_text())
        if record.get("sha256") == ref_sha:
            record["check_all"] = result
            sidecar.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if differ or not mtp.get("tokenizer_keys_identical"):
        raise SystemExit("the repo's files do not all hold this vocabulary")
    return result


# ---------------------------------------------------------------------------------------------------------------
# cases

_KEEP = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
B2U = {}
for _b in range(256):
    B2U[_b] = chr(_b) if _b in _KEEP else chr(0x100 + sum(1 for _x in range(_b) if _x not in _KEEP))
U2B = {u: b for b, u in B2U.items()}
del _b


def token_bytes_of(text: str) -> bytes | None:
    """A normal token's bytes through the byte-level map (None when a character is outside it)."""
    try:
        return bytes(U2B[c] for c in text)
    except KeyError:
        return None


CATEGORIES = {
    "tiny": "the texts of the tiny goldens (tools/qwen4/make_tokenize_goldens.py texts(), with this vocabulary's "
            "special tokens): contractions, digits, whitespace, scripts, marks, emoji, control characters, code, "
            "long runs, special-token forms, Unicode 16/17 characters, random mixes",
    "numbers": "long numbers and numerals in many scripts (the split takes \\p{N} one at a time)",
    "cjk": "Chinese, Japanese, Korean, CJK punctuation, full-width forms, extension planes",
    "arabic": "Arabic, Persian, Urdu: diacritics, digits, bidi marks, presentation forms",
    "hebrew": "Hebrew and Yiddish: niqqud, maqaf, geresh",
    "thai": "Thai and Lao: no spaces between words, tone marks, digits",
    "indic": "Devanagari and other Indic scripts: virama, conjuncts, nukta, dandas",
    "scripts": "other scripts and letter forms: Cyrillic, Greek, Armenian, Georgian, Ethiopic, Khmer, ..., math "
               "alphanumerics, ligatures, historic scripts",
    "emoji": "emoji: skin tones, ZWJ sequences, flags, subdivision flags, keycaps, presentation selectors",
    "code": "code in many languages: Python, C, C++, JavaScript, TypeScript, Rust, Go, Java, SQL, HTML, CSS, "
            "JSON, YAML, shell, LaTeX, diffs, Makefiles",
    "whitespace": "runs of spaces (up to past the 128-space token), tabs, newlines, CRLF, Unicode spaces",
    "specials": "every control token's text alone, doubled, inside text, cut, and all of them in one text; the "
                "unused [PAD...] tokens' texts",
    "touching": "text touching special tokens; strings that look like special tokens but are not",
    "unicode": "normalization forms, zero-width and bidi controls, combining marks on non-letters, variation "
               "selectors, tags, noncharacters, private use, lone surrogates",
    "long": "long texts: prose, a long Chinese text, JSON, base64, a minified script, random Unicode",
    "random": "random strings over a palette of scripts and symbols, and random code points (seeded)",
    "render": "every prompt in tests/qwen4moe/chat/render_goldens.json (the server's real prompts)",
}

DECODE_CATEGORIES = {
    "bytes": "single-byte tokens: a character split over several tokens, its prefixes and orphan continuation "
             "bytes, and invalid sequences",
    "partial": "multi-byte tokens that end or start inside a character, joined so they complete it or not",
    "specials": "control tokens with text (rendered with special=true, empty without)",
    "unused": "the unused [PAD...] tokens (always empty)",
    "words": "whole-word tokens",
    "every": "every single-byte token in byte order; every control token; every unused token",
    "random": "random ids over the whole vocabulary (seeded)",
}


def _real_texts() -> list[tuple[str, str]]:
    """(category, text) for what the real vocabulary makes interesting."""
    out: list[tuple[str, str]] = []

    def add(cat, *texts):
        out.extend((cat, t) for t in texts)

    add("numbers", "1234567890123456789012345678901234567890", "3.14159265358979323846264338327950288419716939937510",
        "-0.000000000123", "1,234,567,890.12", "1 234 567", "1_000_000", "1e-308", "6.02214076e23",
        "0xDEADBEEFCAFEBABE", "0b1010101010101010", "0o777", "2026-12-04T09:39:10.123Z", "+1 (555) 123-4567",
        "192.168.100.200:8080", "v1.2.3-rc.4+build.5", "2001:db8::ff00:42:8329", "\uff11\uff12\uff13\uff14\uff15",
        "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669", "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5",
        "\u0966\u0967\u0968\u0969\u096a\u096b", "\u0e50\u0e51\u0e52\u0e53\u0e54", "x\u00b2 + y\u00b3 = z\u2074",
        "\u00bd \u2153 \u00bc \u2155 \u215e", "\u2160 \u2161 \u2162 \u216b \u217b", "\u2460\u2461\u2462\u2469\u2473",
        "\U0001d7ce\U0001d7cf\U0001d7d0\U0001d7d1", "1234567890" * 10, "9" * 64, "007", "3 + 4 = 7",
        "\u20ac1.234,56", "\u20b91,00,000", "50%", "1/2", "10^9", "2^64 = 18446744073709551616",
        "\u4e09\u5343\u4e94\u767e\u4e8c\u5341\u4e00", "12\u4e07\u5186", "No.1", "A4", "MP3", "H2O", "COVID-19",
        "3\u00d74=12", "\u221e", "-1", "+-0", "1.", ".5", "1..2", "1,2,3,4,5,6,7,8,9,10")
    add("cjk", "\u6211\u4eec\u4eca\u5929\u53bb\u516c\u56ed\u6563\u6b65\uff0c\u5929\u6c14\u975e\u5e38\u597d\u3002",
        "\u81ea\u7136\u8bed\u8a00\u5904\u7406\u662f\u4eba\u5de5\u667a\u80fd\u7684\u4e00\u4e2a\u91cd\u8981\u5206\u652f"
        "\u3002", "\u7e41\u9ad4\u4e2d\u6587\u7684\u8cc7\u6599\u8655\u7406\u8207\u6a5f\u5668\u5b78\u7fd2",
        "\u6771\u4eac\u306f\u65e5\u672c\u306e\u9996\u90fd\u3067\u3059\u3002",
        "\u3072\u3089\u304c\u306a\u3068\u30ab\u30bf\u30ab\u30ca\u3068Kanji",
        "\uff8a\uff9d\uff76\uff78\uff76\uff80\uff76\uff85",
        "\ud55c\uad6d\uc5b4 \ud615\ud0dc\uc18c \ubd84\uc11d\uae30\ub294 \uc5b4\ub835\uc2b5\ub2c8\ub2e4.",
        "\u300c\u5f15\u7528\u300d\u300e\u4e8c\u91cd\u300f\u3010\u62ec\u5f27\u3011\u3008\u5c71\u3009\u300a\u66f8\u300b",
        "\u3001\u3002\u30fb\u30fc\u301c", "\uff21\uff22\uff23\u3000\uff41\uff42\uff43",
        "\U00020000\U00020001 \U0002a6a5",
        "\u4e2d\u6587English\u6df7\u5408text", "\u4e2d\u6587123\u6570\u5b57", "\u65e5\u672c\u8a9e\u3000\u5168\u89d2",
        "\u3007\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e07\u4ebf",
        "\uf900\uf901\uf902",
        "\u3105\u3106\u3107", "\u6f22\u5b57\u304b\u306a\u4ea4\u3058\u308a\u6587", "\u3131\u3134\u3137",
        "\u4f60\u597d", " \u4f60\u597d", "\u4f60\u597d\uff01\u4f60\u597d\uff1f", "\u4e2d" * 30,
        "\u5728\u81ea\u7136\u8bed\u8a00\u5904\u7406\u9886\u57df\uff0c\u5206\u8bcd\u5668\u5c06\u6587\u672c\u5207\u5206"
        "\u4e3a\u8bcd\u5143\uff0c\u6a21\u578b\u518d\u5bf9\u8fd9\u4e9b\u8bcd\u5143\u8fdb\u884c\u5904\u7406\u3002"
        "\u4e0d\u540c\u7684\u8bed\u8a00\u6709\u4e0d\u540c\u7684\u7279\u70b9\uff1a\u4e2d\u6587\u6ca1\u6709\u7a7a"
        "\u683c\uff0c\u65e5\u6587\u6df7\u7528\u5047\u540d\u548c\u6c49\u5b57\u3002",
        "\uc548\ub155\ud558\uc138\uc694! \ubc18\uac11\uc2b5\ub2c8\ub2e4.", "\u1100\u1161\u11a8 \uac01")
    add("arabic", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645",
        "\u0627\u064e\u0644\u0652\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u0651\u064e\u0629\u064f",
        "\u0627\u0644\u0633\u0644\u0627\u0645 \u0639\u0644\u064a\u0643\u0645 \u0648\u0631\u062d\u0645\u0629 \u0627"
        "\u0644\u0644\u0647",
        "\u0627\u0644\u0639\u062f\u062f \u0661\u0662\u0663 \u0648\u0627\u0644\u0639\u062f\u062f 456",
        "\u0633\u0644\u0627\u0645 \u062f\u0646\u06cc\u0627\u060c \u062d\u0627\u0644 \u0634\u0645\u0627 \u0686\u0637"
        "\u0648\u0631 \u0627\u0633\u062a\u061f", "\u0627\u0631\u062f\u0648 \u0627\u06cc\u06a9 \u062e\u0648\u0628\u0635"
        "\u0648\u0631\u062a \u0632\u0628\u0627\u0646 \u06c1\u06d2", "\u200f\u0645\u0631\u062d\u0628\u0627\u200f",
        "Arabic \u0645\u0631\u062d\u0628\u0627 mixed English",
        "\u0645\u0640\u0640\u0640\u0631\u062d\u0640\u0640\u0628\u0627",
        "\ufdfa \ufdf2", "\ufefb", "\u0628\u0650\u0633\u0652\u0645\u0650 \u0671\u0644\u0644\u0651\u064e\u0647\u0650",
        "\u061f\u060c\u061b", "\u0643\u062a\u0627\u0628: \u0661\u0669\u0668\u0664")
    add("hebrew", "\u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd",
        "\u05d1\u05bc\u05b0\u05e8\u05b5\u05d0\u05e9\u05c1\u05b4\u05d9\u05ea \u05d1\u05bc\u05b8\u05e8\u05b8\u05d0",
        "\u05d1\u05d9\u05ea\u05be\u05e1\u05e4\u05e8",
        "\u05e2\u05d1\u05e8\u05d9\u05ea English \u05de\u05e2\u05d5\u05e8\u05d1",
        "\u05e6\u05f3\u05d9\u05e4\u05e1", "\u05d9\u05d9\u05b4\u05d3\u05d9\u05e9",
        "\u05e9\u05f4\u05e1 \u05d5\u05be\u05d2\u05f3")
    add("thai", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a \u0e22\u0e34\u0e19\u0e14\u0e35",
        "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e44\u0e21\u0e48\u0e21\u0e35\u0e01\u0e32\u0e23\u0e40\u0e27\u0e49"
        "\u0e19\u0e27\u0e23\u0e23\u0e04", "\u0e01\u0e48\u0e01\u0e49\u0e01\u0e4a\u0e01\u0e4b",
        "\u0e44\u0e17\u0e22English\u0e1c\u0e2a\u0e21", "\u0e3f100", "\u0eaa\u0eb0\u0e9a\u0eb2\u0e8d\u0e94\u0eb5",
        "\u0e40\u0e01\u0e35\u0e48\u0e22\u0e27\u0e01\u0e31\u0e1a\u0e01\u0e32\u0e23\u0e15\u0e31\u0e14\u0e04\u0e33")
    add("indic", "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
        "\u0939\u093f\u0928\u094d\u0926\u0940 \u092d\u093e\u0937\u093e \u092c\u0939\u0941\u0924 \u0938\u0941\u0902"
        "\u0926\u0930 \u0939\u0948\u0964", "\u0927\u0930\u094d\u092e\u0915\u094d\u0937\u0947\u0924\u094d\u0930\u0947 "
        "\u0915\u0941\u0930\u0941\u0915\u094d\u0937\u0947\u0924\u094d\u0930\u0947", "\u0915\u094d\u0937 \u0924\u094d"
        "\u0930 \u091c\u094d\u091e \u0936\u094d\u0930", "\u0958 \u0959 \u095a \u095b", "\u0915\u093c \u0916\u093c",
        "\u092e\u0930\u093e\u0920\u0940", "\u09ac\u09be\u0982\u09b2\u09be \u09ad\u09be\u09b7\u09be",
        "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd \u0bae\u0bca\u0bb4\u0bbf", "\u0c24\u0c46\u0c32\u0c41\u0c17\u0c41",
        "\u0a2a\u0a70\u0a1c\u0a3e\u0a2c\u0a40", "\u0a97\u0ac1\u0a9c\u0ab0\u0abe\u0aa4\u0ac0",
        "\u0d2e\u0d32\u0d2f\u0d3e\u0d33\u0d02", "\u0c95\u0ca8\u0ccd\u0ca8\u0ca1", "\u0dc3\u0dd2\u0d82\u0dc4\u0dbd",
        "\u0964\u0965", "\u0950", "Hindi \u0939\u093f\u0928\u094d\u0926\u0940 2026")
    add("scripts", "\u0421\u044a\u0435\u0448\u044c \u0436\u0435 \u0435\u0449\u0451 \u044d\u0442\u0438\u0445 "
        "\u043c\u044f\u0433\u043a\u0438\u0445 \u0444\u0440\u0430\u043d\u0446\u0443\u0437\u0441\u043a\u0438\u0445 "
        "\u0431\u0443\u043b\u043e\u043a", "\u0490\u0430\u043d\u043e\u043a \u0457\u0436\u0430\u043a \u0454",
        "\u039e\u03b5\u03c3\u03ba\u03b5\u03c0\u03ac\u03b6\u03c9 \u03c4\u03b7\u03bd \u03c8\u03c5\u03c7\u03bf\u03c6"
        "\u03b8\u03cc\u03c1\u03b1", "\u1f10\u03bd \u1f00\u03c1\u03c7\u1fc7 \u1f26\u03bd \u1f41 \u03bb\u03cc\u03b3\u03bf"
        "\u03c2", "\u0532\u0561\u0580\u0565\u0582 \u0561\u0577\u056d\u0561\u0580\u0570",
        "\u10d2\u10d0\u10db\u10d0\u10e0\u10ef\u10dd\u10d1\u10d0", "\u1230\u120b\u121d", "\u179f\u17bd\u179f\u17d2"
        "\u178f\u17b8", "\u1019\u1004\u103a\u1039\u1002\u101c\u102c\u1015\u102b", "\u0f56\u0f40\u0fb2\u0f0b\u0f64"
        "\u0f72\u0f66\u0f0d", "\u182e\u1823\u1829\u182d\u1823\u182f", "\u13e3\u13b3\u13a9",
        "Ti\u1ebfng Vi\u1ec7t c\u00f3 d\u1ea5u: \u1eaf \u1eb1 \u1eb3 \u1eb5 \u1eb7", "\u0130stanbul \u0131l\u0131k",
        "Za\u017c\u00f3\u0142\u0107 g\u0119\u015bl\u0105 ja\u017a\u0144",
        "P\u0159\u00edli\u0161 \u017elu\u0165ou\u010dk"
        "\u00fd k\u016f\u0148", "Gr\u00f6\u00dfenwahn \u00c4pfel \u00d6l \u00dcbermut \u00df \u1e9e",
        "L'\u0153uvre d'art \u00e0 l'\u00e9t\u00e9 \u2014 \u00e7a va?", "\u00bfD\u00f3nde est\u00e1? \u00a1Ol\u00e9!",
        "\u00de\u00f3r\u00f0ur \u00c6gir", "\u0109iu\u0135a\u016dde",
        "\U0001d400\U0001d401\U0001d402 \U0001d465\U0001d466",
        "\ufb01 \ufb02 \ufb00", "\u24b6\u24d1", "\u1d00\u0299\u1d04", "\u02c8\u026ant\u0259n\u00e6\u0283\u0259n\u0259l",
        "\U00010300\U00010301", "\U00010330\U00010331", "\U00010000", "\U00012000", "\U00013000",
        "\u2813\u2811\u2807\u2807\u2815", "\u1681\u1682", "\u16a0\u16a2\u16a6", "\ua997\ua9ae", "\u07d2\u07de\u07cf",
        "\u072b\u0720\u0721\u0710", "\u078b\u07a8\u0788\u07ac\u0780\u07a8", "\u2d5c\u2d49\u2d3c\u2d49\u2d4f",
        "\u1403\u14c4\u1483", "\ua188\ua320", "\u0391\u0392\u0393 \u03b1\u03b2\u03b3 \u03c2\u03c3",
        "\u0400\u0401\u0402 \u0450\u0451")
    add("emoji", "\U0001f44b", "\U0001f600\U0001f603\U0001f604\U0001f601",
        "\U0001f44d\U0001f3fb\U0001f44d\U0001f3fc\U0001f44d\U0001f3fd\U0001f44d\U0001f3fe\U0001f44d\U0001f3ff",
        "\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466", "\U0001f469\u200d\u2764\ufe0f\u200d\U0001f48b"
        "\u200d\U0001f468", "\U0001f469\U0001f3fd\u200d\U0001f4bb", "\U0001f9d1\u200d\U0001f680",
        "\U0001f3f3\ufe0f\u200d\U0001f308", "\U0001f3f3\ufe0f\u200d\u26a7\ufe0f", "\U0001f3f4\u200d\u2620\ufe0f",
        "\U0001f43b\u200d\u2744\ufe0f", "\U0001f1fa\U0001f1f8\U0001f1ec\U0001f1e7\U0001f1ef\U0001f1f5\U0001f1e9"
        "\U0001f1ea\U0001f1eb\U0001f1f7\U0001f1e7\U0001f1f7\U0001f1ee\U0001f1f3\U0001f1e8\U0001f1f3", "\U0001f1fa",
        "\U0001f1fa\U0001f1f8\U0001f1ec", "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",
        "\U0001f3f4\U000e0067\U000e0062\U000e0077\U000e006c\U000e0073\U000e007f", "1\ufe0f\u20e32\ufe0f\u20e3#\ufe0f"
        "\u20e3*\ufe0f\u20e3", "\u263a\ufe0e \u263a\ufe0f \u2764 \u2764\ufe0f", "I \u2764\ufe0f NY",
        "Hello \U0001f44b world \U0001f30d!", "\U0001f389" * 5, "\U0001f600" * 20, "\U0001fae0\U0001fae1\U0001fae5",
        "\U0001fabf\U0001face", "\U0001fae9\U0001fac6", "caf\u00e9\u2615", "5\ufe0f\u20e30\ufe0f\u20e3%",
        "\u231a\u231b", "\u00a9\ufe0f\u00ae\ufe0f\u2122\ufe0f", "\u2194\ufe0f\u2195\ufe0f", "\U0001f3fd",
        "\U0001f468\u200d\U0001f468\u200d\U0001f466\u200d\U0001f466\U0001f469\u200d\U0001f469\u200d\U0001f467",
        "\U0001f525\U0001f525 lit", "(\u256f\u00b0\u25a1\u00b0)\u256f\ufe35 \u253b\u2501\u253b",
        "\u00af\\_(\u30c4)_/\u00af",
        ":-) ;-) :D <3", "\U0001f4a9", "\U0001f9d1\U0001f3ff\u200d\U0001f91d\u200d\U0001f9d1\U0001f3fb")
    add("code",
        'class Greeter:\n    """Says hello."""\n\n    def __init__(self, name: str) -> None:\n        self.name = name\n\n'
        '    @property\n    def greeting(self) -> str:\n        return f"Hello, {self.name}!"\n',
        "#include <stdio.h>\n\nint main(int argc, char **argv) {\n\tfor (int i = 0; i < argc; ++i) {\n\t\tprintf(\"%s\\n\""
        ", argv[i]);\n\t}\n\treturn 0;\n}\n",
        "template <typename T>\nstd::vector<T> twice(const std::vector<T> &v) {\n    std::vector<T> out;\n    for (auto"
        " &x : v) out.push_back(x * 2);\n    std::cout << out.size() << std::endl;\n    return out;\n}\n",
        "const sum = (xs) => xs.reduce((a, b) => a + b, 0);\nconsole.log(`total: ${sum([1, 2, 3])}`);\n",
        "interface User {\n  id: number;\n  name?: string;\n}\nexport async function load(id: number): Promise<User> {\n  "
        "return await fetch(`/api/users/${id}`).then(r => r.json());\n}\n",
        "fn longest<'a>(x: &'a str, y: &'a str) -> &'a str {\n    if x.len() > y.len() { x } else { y }\n}\n\nfn main()"
        " {\n    println!(\"{}\", longest(\"ab\", \"c\"));\n}\n",
        "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tch := make(chan int)\n\tgo func() { ch <- 42 }()\n\tfmt."
        "Println(<-ch)\n}\n",
        "public class Main {\n    public static void main(String[] args) {\n        System.out.println(\"Hello\");\n "
        "   }\n}\n",
        "SELECT u.id, COUNT(*) AS n\nFROM users u\nLEFT JOIN orders o ON o.user_id = u.id\nWHERE u.created_at >= '2026-0"
        "1-01'\nGROUP BY u.id\nHAVING COUNT(*) > 5\nORDER BY n DESC;\n",
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head><style>body { margin: 0; font: 14px/1.4 sans-serif; }</style></he"
        "ad>\n<body><p class=\"note\">&lt;hi&gt; &amp; bye</p></body>\n</html>\n",
        '{\n  "name": "maya",\n  "version": "1.2.3",\n  "deps": {"numpy": ">=1.26", "jinja2": "^3.1"},\n  "list": [1,'
        ' 2.5, -3e-7, true, false, null]\n}\n',
        "server:\n  host: 0.0.0.0\n  port: 8080\n  models:\n    - name: qwen4\n      ctx: 262144\n",
        "#!/usr/bin/env bash\nset -euo pipefail\nfor f in \"$@\"; do\n  echo \"$(wc -l < \"$f\") $f\"\ndone | sort -n >"
        " out.txt 2>&1\ncat <<'EOF'\nheredoc $notexpanded\nEOF\n",
        "\\begin{equation}\n  \\frac{\\partial \\mathcal{L}}{\\partial \\theta} = \\sum_{i=1}^{N} x_i^2\n\\end{equa"
        "tion}\n", "^(?:[a-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\\.[a-z0-9!#$%&'*+/=?^_`{|}~-]+)*)$",
        "all: build\n\nbuild:\n\t$(CC) -O2 -o app main.c\n\nclean:\n\trm -f app\n",
        "@@ -1,3 +1,4 @@\n-old line\n+new line\n+another\n context\n",
        "| a | b |\n|---|---|\n| 1 | 2 |\n", "main = putStrLn \"hi\" >> mapM_ print [x | x <- [1..10], even x]\n",
        "def f(x):\r\n    return x\r\n", "!function(e){var t={};function n(r){if(t[r])return t[r].exports}}([]);",
        "x = [i**2 for i in range(10) if i % 2 == 0]  # squares\n", "if (a && b || !c) { a <<= 2; b >>= 1; c ^= a; }",
        "    \n\t\n  \t  \n", "fn(){ :; }; echo $((1+2)) ${HOME:-/tmp} `date`")
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 200, 256, 300):
        add("whitespace", " " * n)
    for n in (2, 3, 4, 7, 8, 9, 16, 17, 64, 128, 129):
        add("whitespace", "a" + " " * n + "b")
    for n in (1, 2, 3, 4, 8, 16, 33):
        add("whitespace", "\t" * n, "\n" * n)
    add("whitespace", "\n" * 12, "\r\n" * 5, "\n \n \n", " \n" * 10, "\t\n" * 5, "  \t  \t", "word   \n",
        "\u00a0" * 5, "\u3000" * 3, "\u2002\u2003\u2009", "\x0c\x0b", "    if x:\n        y\n", "\n\n\n\n\nx",
        "x\n\n\n\n\n", " \n\n\n ", "a , b . c ! d ?", "end.   ", "   start", "\t\tindented\n\t\t\tmore",
        "line \r\n\r\n next", "\n\t \n\t ", "a\u00a0\u00a0b", "  \u00a0 ", "\u2028\u2029", "\x85\x85")
    return out


CHAT_SPECIALS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
                 "<tool_response>", "</tool_response>", "<|image_pad|>")


def _special_texts(controls: list[str], unused: list[str]) -> list[tuple[str, str]]:
    """Every control token (the tiny goldens' texts add each alone, doubled, inside text, before a newline and cut),
    touching text on both sides; the ones chat prompts use in more forms."""
    out = []
    for t in controls:
        forms = [t, "Hello" + t + "\n", "\u4e2d" + t + "\u6587"]
        if t in CHAT_SPECIALS:
            forms += ["\n" + t, t + " ", "Hello" + t, t + "Hello", t.upper(), t[:2] + " " + t[2:]]
        out += [("specials", s) for s in forms]
    out += [("specials", "".join(controls)), ("specials", " ".join(controls)), ("specials", "\n".join(controls))]
    for t in unused[:2] + unused[-2:]:
        out += [("specials", t), ("specials", t + "x"), ("specials", "<|endoftext|>" + t)]
    touching = [
        "Hello<|im_end|>", "<|im_start|>assistant\n<think>\n\n</think>\n\n", "</think>The answer is 42.",
        "<think>\u601d\u8003\u4e2d</think>\u7b54\u6848", "<|im_end|>\n<|im_start|>user\n",
        "<|im_start|>user\nHi<|im_end|><|im_start|>assistant\n", "a<|im_end|>b<|im_start|>c", "<|im_start|><|im_end|>",
        "<|im_start|> <|im_end|>", "<<|im_end|>>", "<|im_end|>>", "<<think>>", "</think></think>", "<think><think>",
        "<|im_end|>\n\n\n", "\n\n\n<|im_end|>", "  <|im_end|>  ", "<|endoftext|>" * 3,
        "<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>", "<|vision_start|><|video_pad|>"
        "<|vision_end|>", "<|audio_start|><|audio_pad|><|audio_end|>",
        "<|fim_prefix|>def f():\n<|fim_suffix|>\n    return x<|fim_middle|>",
        "<|repo_name|>maya<|file_sep|>serve/server.py\nimport os", "<tool_response>\n{\"ok\": true}\n</tool_response>",
        "<tts_text_bos>hello<tts_text_eod>", "<|box_start|>(10,20),(30,40)<|box_end|>",
        "<|object_ref_start|>the cat<|object_ref_end|>", "<|quad_start|>1,2,3,4<|quad_end|>",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        "<|im_middle|>", "<|IM_END|>", "< |im_end| >", "<||>", "<|>", "\"<|im_end|>\"", "&lt;|im_end|&gt;",
        "\\<|im_end|\\>", "<think >", "</ think>", "<thinking>", "<tool_call/>", "<|im_start|>tool\n<tool_response>",
        "<|endoftext|>Hello<|endoftext|>", "<|im_end|><|endoftext|>", "x<|im_start|>\u4f60\u597d<|im_end|>y",
        "\U0001f600<|im_end|>\U0001f600", "<|im_end|>\u0301", "\u0301<|im_end|>", "'s<|im_end|>'s",
        "<|im_end|>   \n", "\n<|im_start|>system\n", "123<|im_end|>456",
    ]
    out += [("touching", s) for s in touching]
    return out


def _unicode_texts() -> list[tuple[str, str]]:
    texts = [
        "\u00e9", "e\u0301", "\ud55c", "\u1112\u1161\u11ab", "\u00c5", "A\u030a", "\u212b", "\ufb01", "\u338f",
        "\u2168", "\u2460", "a\u200bb", "x\u2060y", "mid\ufefftext", "\u202eabc\u202c", "\u2066x\u2069",
        "co\u00adop", "1\u0301", "!\u0301", " \u0301", "\n\u0301", "Z\u0334\u0327\u0322a\u0336\u0327l\u0337g\u0338o"
        "\u0335", "\u845b\U000e0100", "\U000e0041\U000e0042", "\ufdd0", "\U0001fffe", "\U000f0000", "\U0010fffd",
        "\ue000\ue001", "\ud800", "\udfff", "a\ud800b", "\udbff\udfff", "\x00", "a\x00b", "\x1b[31mred\x1b[0m",
        "\x07\x08", "\u0085", "\u00ad", "\u034f", "\u180e", "\u17b4", "\u3164", "\uffa0", "\u115f\u1160",
        "\u2800", "\U0001d159", "\U000e007f", "\u0e33", "\u0e4d\u0e32", "\u0b95\u0bcd\u0bb7", "\u1d00",
        "\u0300\u0301\u0302\u0303\u0304\u0305\u0306\u0307", "a" + "\u0301" * 20, "\uff5e\u301c\u223c",
        "\u2018quoted\u2019 \u201cdouble\u201d", "\u00ab\u00bb \u2039\u203a", "\u2026\u2025", "\u02bc\u02bb",
    ]
    return [("unicode", t) for t in texts]


def _long_texts(rng: random.Random) -> list[tuple[str, str]]:
    prose = ("The tokenizer splits text into pieces with a regular expression, maps each byte to a printable "
             "character, and then merges adjacent symbols by rank until no known pair is left. ")
    words = prose.split()
    para = " ".join(rng.choice(words) for _ in range(700))
    cjk = "".join(rng.choice("\u7684\u4e00\u662f\u4e0d\u4e86\u4eba\u6211\u5728\u6709\u4ed6\u8fd9\u4e2d\u5927\u6765"
                             "\u4e0a\u56fd\u4e2a\u5230\u8bf4\u4eec\u4e3a\u5b50\u548c\u4f60\u5730\u51fa\u9053\u4e5f"
                             "\u65f6\u5e74\uff0c\u3002") for _ in range(1500))
    blob = json.dumps({"items": [{"id": i, "name": f"item-{i}", "tags": ["a", "b"][: i % 3], "price": i * 1.25,
                                  "note": "\u00e9\u4e2d\U0001f600" if i % 7 == 0 else None} for i in range(60)]},
                      ensure_ascii=False)
    b64 = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/") for _ in range(2000))
    url = "https://example.com/search?" + "&".join(f"q{i}=v%20{i}" for i in range(80))
    hexs = "".join(rng.choice("0123456789abcdef") for _ in range(1024))
    minified = ";".join(f"var a{i}=function(b){{return b*{i}+{i % 7}}}" for i in range(80))
    uni = "".join(chr(rng.choice([rng.randint(0x20, 0x7e), rng.randint(0xa0, 0x2fff), rng.randint(0x3000, 0x9fff),
                                  rng.randint(0xac00, 0xd7a3), rng.randint(0x1f300, 0x1f6ff)])) for _ in range(2000))
    md = ("# Title\n\nSome **bold** and _italic_ text with `code` and a [link](https://x.y).\n\n```python\nprint('hi')"
          "\n```\n\n- item \u4e00\n- item \U0001f600\n\n> quote\n\n") * 12
    return [("long", t) for t in (para, cjk, blob, b64, url, hexs, minified, uni, md)]


def _random_texts(rng: random.Random, controls: list[str]) -> list[tuple[str, str]]:
    palette = (list("abcXYZ0129 '\"\t\n\r.,;:!?-_()[]{}<>|/\\#@$%^&*=+~`") +
               ["\u00e9", "\u0301", "\u4e2d", "\u6587", "\u3042", "\u30a2", "\ud55c", "\u0430", "\u03b1", "\u0627",
                "\u05d0", "\u0e01", "\u0e48", "\u0915", "\u094d", "\u0937", "\u00a0", "\u3000", "\u2003", "\u0660",
                "\u00bd", "\U0001f600", "\U0001f44d", "\U0001f3fd", "\u200d", "\ufe0f", "\U0001f1fa", "\U0001f1f8",
                "\u2028", "'s", "'LL", "  ", "\r\n", "\n\n", "    ", "<|", "|>", "<think>", "</think>", "the", "ing",
                " the", "\u4e2d\u6587", "123", "\U00020000"] + controls)
    out = []
    for _ in range(80):
        out.append(("random", "".join(rng.choice(palette) for _ in range(rng.randint(1, 40)))))
    for _ in range(40):
        cps = []
        for _ in range(rng.randint(1, 30)):
            while True:
                cp = rng.choice([rng.randint(0, 0x7f), rng.randint(0x80, 0x7ff), rng.randint(0x800, 0xffff),
                                 rng.randint(0x10000, 0x10ffff)])
                if not 0xd800 <= cp <= 0xdfff:
                    break
            cps.append(chr(cp))
        out.append(("random", "".join(cps)))
    return out


def read_vocab_lists(path: Path) -> tuple[list[str], list[int]]:
    h = Header(Source(path=path))
    problems = check_vocabulary(h, str(path))
    if problems:
        raise SystemExit("\n".join(problems))
    return h.get("tokenizer.ggml.tokens"), h.get("tokenizer.ggml.token_type")


def build_cases(vocab_path: Path) -> dict:
    tokens, types = read_vocab_lists(vocab_path)
    controls = [t for t, ty in zip(tokens, types) if ty == 3]
    unused = [t for t, ty in zip(tokens, types) if ty == 5]
    sys.path.insert(0, str(HERE))
    import make_tokenize_goldens as tiny        # noqa: E402  (the tiny goldens' texts)
    fix_chars: list[str] = []
    try:
        sys.path.insert(0, str(ROOT / "serve"))
        import qwen4_tokenizer as qt            # noqa: E402  (only for the characters whose class differs)
        chars, _ = qt.class_fix()
        fix_chars = sorted(chars)[:: max(1, len(chars) // 24)][:24]
    except ImportError:
        pass
    rng = random.Random(SEED)
    pairs: list[tuple[str, str]] = [("tiny", t) for t in tiny.texts(controls, ["hello", "world", "Hello", "Worlds",
                                                                            "\u4e2d\u6587", "the", "zzz", "qqq"],
                                                                   fix_chars)]
    pairs += _real_texts() + _special_texts(controls, unused) + _unicode_texts() + _long_texts(rng)
    pairs += _random_texts(rng, controls)
    render = json.loads(RENDER_GOLDENS.read_text(encoding="utf-8"))
    encode, seen, counters = [], set(), {}
    for cat, text in pairs:
        if text in seen:
            continue
        seen.add(text)
        counters[cat] = counters.get(cat, 0) + 1
        encode.append({"id": f"{cat}-{counters[cat]:03d}", "category": cat, "text": text})
    for name, prompt in render.items():
        if isinstance(prompt, str):
            encode.append({"id": f"render:{name}", "category": "render", "text": prompt})
    return {
        "about": "Project Maya - qwen4moe: the inputs of the real-vocabulary tokenizer goldens "
                 "(tests/qwen4moe/tokenizer/real_goldens.json), made by tools/qwen4/make_real_vocab.py cases. "
                 "encode: texts, each tokenized with special tokens parsed and not; decode: id runs.",
        "vocab": {"file": os.path.relpath(vocab_path, ROOT), "sha256": sha256_file(vocab_path)},
        "categories": CATEGORIES,
        "decode_categories": DECODE_CATEGORIES,
        "encode": encode,
        "decode": build_decode_cases(tokens, types, rng),
    }


def build_decode_cases(tokens: list[str], types: list[int], rng: random.Random) -> list[dict]:
    ids = {t: i for i, t in enumerate(tokens)}
    byte_id = {b: ids[B2U[b]] for b in range(256)}
    controls = [i for i, ty in enumerate(types) if ty == 3]
    unused = [i for i, ty in enumerate(types) if ty == 5]
    out: list[dict] = []

    def add(cat, run, note):
        out.append({"id": f"{cat}-{sum(1 for c in out if c['category'] == cat) + 1:03d}", "category": cat,
                    "ids": [int(x) for x in run], "note": note})

    def by_bytes(bs: bytes):
        return [byte_id[b] for b in bs]

    for ch in ("\u00e9", "\u4e2d", "\U0001f600", "\u0915\u094d\u0937", "\U00020000"):
        raw = ch.encode("utf-8")
        add("bytes", by_bytes(raw), f"{ch!r} as single-byte tokens")
        for k in range(1, len(raw)):
            add("bytes", by_bytes(raw[:k]), f"the first {k} of the {len(raw)} bytes of {ch!r}")
            add("bytes", by_bytes(raw[k:]), f"the last {len(raw) - k} bytes of {ch!r} (orphan continuation bytes)")
        add("bytes", by_bytes(b"a" + raw + b"b" + raw[:1] + b"c"), f"{ch!r} whole, then its first byte before 'c'")
    for raw, note in ((b"\xff", "0xFF"), (b"\xfe\xff", "0xFE 0xFF"), (b"\xc0\x80", "overlong NUL"),
                      (b"\xe0\x80\x80", "overlong 3-byte"), (b"\xed\xa0\x80", "a surrogate (U+D800) in UTF-8"),
                      (b"\xf4\x90\x80\x80", "above U+10FFFF"), (b"\x80", "a lone continuation byte"),
                      (b"\xe4a", "a lead byte before ASCII"), (b"\xf0\x9f\x98", "a cut emoji at the end"),
                      (b"\xc3\xa9\xc3", "a full character and a cut one"), (b"\x00\x01\x1f\x7f", "control bytes")):
        add("bytes", by_bytes(raw), note)
    # tokens of the vocabulary that hold part of a character
    partial = []
    for i, t in enumerate(tokens):
        if types[i] != 1 or len(t) < 2:
            continue
        b = token_bytes_of(t)
        if b is None:
            continue
        try:
            b.decode("utf-8")
        except UnicodeDecodeError:
            partial.append((i, b))
    rng2 = random.Random(SEED + 1)
    tails = {}
    for i, b in partial:
        tails.setdefault(b[:1], []).append((i, b))
    for i, b in rng2.sample(partial, min(24, len(partial))):
        # complete it with the single-byte tokens it needs, and cut it with an ASCII token
        try:
            b.decode("utf-8")
        except UnicodeDecodeError as e:
            if e.start == 0 and b[0] >= 0xC0:
                need = (2 if b[0] < 0xE0 else 3 if b[0] < 0xF0 else 4) - len(b)
                rest = bytes([0x80 + rng2.randint(0x10, 0x3F)] * max(0, need))
                add("partial", [i] + by_bytes(rest), f"{b.hex()} completed by {rest.hex() or 'nothing'}")
            add("partial", [byte_id[ord("x")], i, byte_id[ord("y")]], f"{b.hex()} between 'x' and 'y'")
    for i, b in partial[:8]:
        add("partial", [i], f"{b.hex()} alone")
    for ch in ("\u4e2d\u6587", "\U0001f600", "\u00e9t\u00e9"):
        raw = ch.encode("utf-8")
        for cut in range(1, len(raw)):
            left, right = raw[:cut], raw[cut:]
            lt, rt = ids.get("".join(B2U[x] for x in left)), ids.get("".join(B2U[x] for x in right))
            if lt is not None and rt is not None:
                add("partial", [lt, rt], f"{ch!r} cut after byte {cut}, both halves tokens")
    text = [ids[w] for w in ("Hello", "\u0120world")]
    for c in controls:
        add("specials", [c], tokens[c])
    add("specials", [ids["<|im_start|>"], ids["assistant"]] + by_bytes(b"\n") + [ids["<think>"]] + text +
        [ids["</think>"]] + by_bytes(b"\n\n") + text + [ids["<|im_end|>"]], "an assistant turn")
    add("specials", [ids["<|vision_start|>"]] + [ids["<|image_pad|>"]] * 4 + [ids["<|vision_end|>"]], "a picture")
    add("specials", [ids["<tool_call>"]] + by_bytes(b"\n<function=f>\n") + [ids["</tool_call>"]], "a tool call")
    add("specials", [ids["<|endoftext|>"], ids["<|endoftext|>"]] + text, "end-of-text twice, then text")
    for u in unused[:3] + unused[-3:]:
        add("unused", [u], tokens[u])
    add("unused", text[:1] + unused[:5] + text[1:], "unused ids inside text")
    for w in ("Hello", "\u0120world", "\u0120the", "\u010a\u010a", "\u0120\u0120\u0120",
              "\u00e4\u00b8\u0143\u00e6\u0138\u0129", "\u00f0\u0141\u013a\u0122", tokens[55036], tokens[248043]):
        add("words", [ids[w]], repr(w))
    add("words", [ids[w] for w in ("Hello", ",", "\u0120world", "!")], "Hello, world!")
    add("every", [byte_id[b] for b in range(256)], "the 256 single-byte tokens, bytes 0x00 to 0xFF")
    add("every", controls, "every control token")
    add("every", unused, "every unused token")
    n = len(tokens)
    for _ in range(40):
        add("random", [rng.randrange(n) for _ in range(rng.randint(1, 24))], "random ids")
    for _ in range(10):
        add("random", [rng.choice(controls + unused) if rng.random() < 0.3 else rng.randrange(0, 248044)
                       for _ in range(rng.randint(2, 16))], "random ids with control and unused ones")
    add("random", [rng.randrange(0, 248044) for _ in range(2000)], "2000 random normal ids")
    add("words", [0, n - 1, 248043, 248044, 248046], "the first and last ids, the last normal one, eos, pad")
    return out


def _dump_lines(obj: dict, list_keys: tuple[str, ...]) -> str:
    """JSON with each element of the named top-level lists (or entries of the named dicts) on a line of its own;
    UTF-8 text (lone surrogates escaped)."""
    def enc(v):
        s = json.dumps(v, ensure_ascii=False, separators=(", ", ": "))
        return re.sub("[\ud800-\udfff]", lambda m: "\\u%04x" % ord(m.group()), s)

    parts = []
    for k, v in obj.items():
        if k in list_keys and isinstance(v, list):
            body = ",\n".join("  " + enc(x) for x in v)
            parts.append(f"{json.dumps(k)}: [\n{body}\n]")
        elif k in list_keys and isinstance(v, dict):
            body = ",\n".join(f"  {json.dumps(kk)}: {enc(vv)}" for kk, vv in v.items())
            parts.append(f"{json.dumps(k)}: {{\n{body}\n}}")
        else:
            parts.append(f"{json.dumps(k)}: {enc(v)}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def cmd_cases(a) -> dict:
    cases = build_cases(Path(a.out))
    out = Path(a.cases)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_dump_lines(cases, ("encode", "decode")), encoding="utf-8")
    cats: dict[str, int] = {}
    for c in cases["encode"]:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
    print(f"wrote {out}: {len(cases['encode'])} texts ({', '.join(f'{k} {v}' for k, v in cats.items())}), "
          f"{len(cases['decode'])} id runs")
    return cases


# ---------------------------------------------------------------------------------------------------------------
# goldens

ORACLE_CPP = r"""
// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
// The vocabulary oracle of tools/qwen4/make_real_vocab.py: llama.cpp's own tokenizer entry points on a
// vocabulary-only GGUF.  One request per line of REQUESTS, one answer (or a block of lines) per request in OUT:
//   T <parse_special> <text hex>     -> ids of llama_tokenize(add_special = false), comma separated
//   B <parse_special> <text hex>     -> "<number of ids> <microseconds>": the same call, timed
//   D <remove_special> <unparse_special> <ids, comma separated>  -> llama_detokenize's bytes, hex
//   P <special>                      -> one line per id: llama_token_to_piece(lstrip = 0), hex
//   F                                -> the vocabulary's facts, "name value" lines, then "end"
#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static void q4o_quiet(enum ggml_log_level, const char *, void *) {}

static std::string q4o_hex(const char * p, size_t n) {
    static const char digits[] = "0123456789abcdef";
    std::string out(2 * n, '0');
    for (size_t i = 0; i < n; ++i) {
        out[2 * i] = digits[(unsigned char) p[i] >> 4];
        out[2 * i + 1] = digits[(unsigned char) p[i] & 15];
    }
    return out;
}

static int q4o_nibble(char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}

static bool q4o_unhex(const std::string & h, std::string & out) {
    out.clear();
    if (h.size() % 2) {
        return false;
    }
    for (size_t i = 0; i < h.size(); i += 2) {
        const int hi = q4o_nibble(h[i]);
        const int lo = q4o_nibble(h[i + 1]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        out.push_back((char) (hi * 16 + lo));
    }
    return true;
}

static std::vector<llama_token> q4o_tokenize(const llama_vocab * vocab, const std::string & text, bool parse_special) {
    std::vector<llama_token> ids(text.size() + 16);
    int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), false,
                               parse_special);
    if (n < 0) {
        ids.resize((size_t) -n);
        n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), false,
                           parse_special);
    }
    ids.resize(n > 0 ? (size_t) n : 0);
    return ids;
}

static std::string q4o_join(const std::vector<llama_token> & ids) {
    std::string out;
    for (size_t i = 0; i < ids.size(); ++i) {
        out += (i ? "," : "") + std::to_string(ids[i]);
    }
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s VOCAB.gguf REQUESTS OUT\n", argv[0]);
        return 2;
    }
    llama_log_set(q4o_quiet, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (model == nullptr) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    std::ifstream in(argv[2], std::ios::binary);
    FILE * out = fopen(argv[3], "wb");
    if (!in || out == nullptr) {
        fprintf(stderr, "cannot open the request or answer file\n");
        return 1;
    }
    std::string line, text;
    std::vector<char> buf(1 << 16);
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const char kind = line[0];
        if ((kind == 'T' || kind == 'B') && line.size() >= 3) {
            const bool ps = line[2] == '1';
            if (!q4o_unhex(line.size() > 4 ? line.substr(4) : std::string(), text)) {
                fprintf(stderr, "bad hex\n");
                return 1;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const std::vector<llama_token> ids = q4o_tokenize(vocab, text, ps);
            const auto t1 = std::chrono::steady_clock::now();
            if (kind == 'T') {
                fprintf(out, "%s\n", q4o_join(ids).c_str());
            } else {
                const long long us = (long long) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                fprintf(out, "%zu %lld\n", ids.size(), us);
            }
        } else if (kind == 'D' && line.size() >= 5) {
            const bool rs = line[2] == '1';
            const bool us = line[4] == '1';
            std::vector<llama_token> ids;
            size_t pos = 6;
            while (pos < line.size()) {
                size_t end = line.find(',', pos);
                if (end == std::string::npos) {
                    end = line.size();
                }
                ids.push_back((llama_token) std::atoi(line.substr(pos, end - pos).c_str()));
                pos = end + 1;
            }
            for (llama_token id : ids) {
                if (id < 0 || id >= n_vocab) {
                    fprintf(stderr, "id %d out of range\n", id);
                    return 1;
                }
            }
            int32_t n = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(), buf.data(), (int32_t) buf.size(),
                                         rs, us);
            if (n < 0) {
                buf.resize((size_t) -n);
                n = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(), buf.data(), (int32_t) buf.size(), rs,
                                     us);
            }
            fprintf(out, "%s\n", q4o_hex(buf.data(), n > 0 ? (size_t) n : 0).c_str());
        } else if (kind == 'P' && line.size() >= 3) {
            const bool special = line[2] == '1';
            for (llama_token id = 0; id < n_vocab; ++id) {
                int32_t n = llama_token_to_piece(vocab, id, buf.data(), (int32_t) buf.size(), 0, special);
                if (n < 0) {
                    buf.resize((size_t) -n);
                    n = llama_token_to_piece(vocab, id, buf.data(), (int32_t) buf.size(), 0, special);
                }
                fprintf(out, "%s\n", q4o_hex(buf.data(), n > 0 ? (size_t) n : 0).c_str());
            }
        } else if (kind == 'F') {
            fprintf(out, "n_tokens %d\n", n_vocab);
            fprintf(out, "type %d\n", (int) llama_vocab_type(vocab));
            fprintf(out, "bos %d\neos %d\neot %d\nsep %d\nnl %d\npad %d\nmask %d\n", llama_vocab_bos(vocab),
                    llama_vocab_eos(vocab), llama_vocab_eot(vocab), llama_vocab_sep(vocab), llama_vocab_nl(vocab),
                    llama_vocab_pad(vocab), llama_vocab_mask(vocab));
            fprintf(out, "fim_pre %d\nfim_suf %d\nfim_mid %d\nfim_pad %d\nfim_rep %d\nfim_sep %d\n",
                    llama_vocab_fim_pre(vocab), llama_vocab_fim_suf(vocab), llama_vocab_fim_mid(vocab),
                    llama_vocab_fim_pad(vocab), llama_vocab_fim_rep(vocab), llama_vocab_fim_sep(vocab));
            fprintf(out, "add_bos %d\nadd_eos %d\nadd_sep %d\n", (int) llama_vocab_get_add_bos(vocab),
                    (int) llama_vocab_get_add_eos(vocab), (int) llama_vocab_get_add_sep(vocab));
            std::string eog, control, attr;
            for (llama_token id = 0; id < n_vocab; ++id) {
                if (llama_vocab_is_eog(vocab, id)) {
                    eog += (eog.empty() ? "" : ",") + std::to_string(id);
                }
                if (llama_vocab_is_control(vocab, id)) {
                    control += (control.empty() ? "" : ",") + std::to_string(id);
                }
                attr += (id ? "," : "") + std::to_string((int) llama_vocab_get_attr(vocab, id));
            }
            fprintf(out, "eog %s\ncontrol %s\nattr %s\nend\n", eog.c_str(), control.c_str(), attr.c_str());
        } else {
            fprintf(stderr, "bad request: %.40s\n", line.c_str());
            return 1;
        }
    }
    fclose(out);
    llama_model_free(model);
    return 0;
}
"""


class Oracle:
    """The libllama program above, compiled against the llama.cpp checkout and run on a request file."""

    def __init__(self, llama_dir: Path, vocab: Path, work: Path):
        self.vocab, self.work = vocab, work
        bindir = llama_dir / "build-cpu" / "bin"
        if not (bindir / "libllama.so").exists():
            raise SystemExit(f"{bindir}/libllama.so not found (build llama.cpp {SPEC_COMMIT} in build-cpu)")
        src = work / "q4_vocab_oracle.cpp"
        src.write_text(ORACLE_CPP.lstrip(), encoding="utf-8")
        self.exe = work / "q4_vocab_oracle"
        cmd = [os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-Wall", "-Wextra", f"-I{llama_dir / 'include'}",
               f"-I{llama_dir / 'ggml' / 'include'}", str(src), "-o", str(self.exe), f"-L{bindir}", "-lllama",
               f"-Wl,-rpath,{bindir}"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if p.returncode != 0 or p.stderr.strip():
            raise SystemExit(f"compiling the oracle failed or warned:\n{' '.join(cmd)}\n{p.stderr[-3000:]}")

    def run(self, requests: list[str]) -> list[str]:
        req, ans = self.work / "requests.txt", self.work / "answers.txt"
        req.write_text("".join(r + "\n" for r in requests), encoding="ascii")
        p = subprocess.run([str(self.exe), str(self.vocab), str(req), str(ans)], capture_output=True, text=True,
                           timeout=3600)
        if p.returncode != 0:
            raise SystemExit(f"the oracle failed ({p.returncode}): {p.stderr[-2000:]}")
        return ans.read_text(encoding="ascii").split("\n")[:-1]


def text_bytes(text: str) -> bytes:
    return text.encode("utf-8", "surrogatepass")


def llama_tokenize_ids(exe: Path, vocab: Path, work: Path, runs: list[tuple[int, str, bool]], jobs: int,
                       cache: Path | None, tag: str) -> tuple[dict, int]:
    """llama-tokenize -f TEXT --ids --no-escape --log-disable [--no-parse-special] for each (index, text,
    parse_special) of `runs`.

    Each run loads the vocabulary again (about 0.4 s of a free core), so the answers go to `cache` (JSON lines,
    `tag` names the vocabulary and the llama.cpp commit) as they come: an interrupted run resumes where it stopped.
    Returns {(text index, parse_special): ids} and the number of runs made."""
    known: dict = {}
    if cache is not None and cache.is_file():
        for line in cache.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue            # a line cut short by an interruption
            if rec.get("tag") == tag:
                known[(rec["sha"], rec["ps"])] = rec["ids"]
    shas = {k: hashlib.sha256(text_bytes(t)).hexdigest() for k, t, _ in runs}
    out: dict = {}
    todo = []
    for k, t, ps in runs:
        if (shas[k], int(ps)) in known:
            out[(k, ps)] = known[(shas[k], int(ps))]
        else:
            todo.append((k, t, ps))

    def one(job):
        k, text, ps = job
        f = work / f"text-{k}-{int(ps)}.txt"
        f.write_bytes(text_bytes(text))
        args = [str(exe), "-m", str(vocab), "-f", str(f), "--ids", "--no-escape", "--log-disable"]
        if not ps:
            args.append("--no-parse-special")
        p = subprocess.run(args, capture_output=True, timeout=600)
        f.unlink()
        if p.returncode != 0:
            raise SystemExit(f"llama-tokenize failed ({p.returncode}) on {text[:60]!r}: "
                             f"{p.stderr.decode(errors='replace')[-500:]}")
        return k, ps, json.loads(p.stdout.decode().strip())

    if todo:
        print(f"llama-tokenize: {len(todo)} runs ({len(out)} answers from {cache}), {jobs} at a time ...", flush=True)
    t0 = time.monotonic()
    sink = cache.open("a", encoding="utf-8") if cache is not None and todo else None
    try:
        with concurrent.futures.ThreadPoolExecutor(max(1, jobs)) as ex:
            for done, (k, ps, ids) in enumerate(ex.map(one, todo), 1):
                out[(k, ps)] = ids
                if sink is not None:
                    sink.write(json.dumps({"tag": tag, "sha": shas[k], "ps": int(ps), "ids": ids}) + "\n")
                    sink.flush()
                if done % 200 == 0:
                    print(f"  {done}/{len(todo)} runs, {time.monotonic() - t0:.0f} s", flush=True)
    finally:
        if sink is not None:
            sink.close()
    return out, len(todo)


def attr_runs(attrs: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for i, a in enumerate(attrs):
        if runs and runs[-1][2] == a and runs[-1][0] + runs[-1][1] == i:
            runs[-1][1] += 1
        else:
            runs.append([i, 1, a])
    return runs


def piece_blocks(pieces: list[bytes], size: int = PIECE_BLOCK) -> list[str]:
    """sha256 (first 16 hex digits) per block of `size` ids of the pieces, each as a 4-byte length and its bytes."""
    out = []
    for s in range(0, len(pieces), size):
        d = hashlib.sha256()
        for p in pieces[s:s + size]:
            d.update(struct.pack("<I", len(p)) + p)
        out.append(d.hexdigest()[:16])
    return out


def cmd_goldens(a) -> dict:
    vocab = Path(a.out)
    cases_path = Path(a.cases)
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    vsha = sha256_file(vocab)
    if cases["vocab"]["sha256"] != vsha:
        raise SystemExit(f"{cases_path} was made for another vocabulary file (rerun the cases step)")
    llama = Path(a.llama_dir)
    exe = llama / "build-cpu" / "bin" / "llama-tokenize"
    if not exe.is_file():
        raise SystemExit(f"{exe} not found (build llama.cpp {SPEC_COMMIT} in build-cpu)")
    commit = subprocess.run(["git", "-C", str(llama), "rev-parse", "HEAD"], capture_output=True, text=True,
                            timeout=30).stdout.strip()
    if not commit.startswith(SPEC_COMMIT):
        print(f"warning: {llama} is at {commit or 'an unknown commit'}, not {SPEC_COMMIT}")
    texts = [c["text"] for c in cases["encode"]]
    work = Path(tempfile.mkdtemp(prefix="q4realvocab-"))
    try:
        # the oracle first: it is quick, a compiler problem shows before the long llama-tokenize step, and its facts
        # tell which texts need llama-tokenize without parse_special
        oracle = Oracle(llama, vocab, work)
        reqs = [f"T {int(ps)} {text_bytes(t).hex()}" for t in texts for ps in (True, False)]
        reqs += [f"D 0 {int(us)} {','.join(map(str, c['ids']))}" for c in cases["decode"] for us in (True, False)]
        reqs += ["P 1", "P 0", "F"]
        t0 = time.monotonic()
        ans = oracle.run(reqs)
        oracle_seconds = time.monotonic() - t0
        pos = 0
        ora = {}
        for k in range(len(texts)):
            for ps in (True, False):
                ora[(k, ps)] = [int(x) for x in ans[pos].split(",")] if ans[pos] else []
                pos += 1
        decode = {}
        for c in cases["decode"]:
            decode[c["id"]] = {"special": ans[pos], "plain": ans[pos + 1]}
            pos += 2
        pieces_special = [bytes.fromhex(x) for x in ans[pos:pos + EXPECT_COUNTS["tokens"]]]
        pos += EXPECT_COUNTS["tokens"]
        pieces_plain = [bytes.fromhex(x) for x in ans[pos:pos + EXPECT_COUNTS["tokens"]]]
        pos += EXPECT_COUNTS["tokens"]
        facts: dict = {}
        for line in ans[pos:]:
            if line == "end":
                break
            name, _, value = line.partition(" ")
            facts[name] = value
        n_tokens = int(facts["n_tokens"])
        if n_tokens != EXPECT_COUNTS["tokens"]:
            raise SystemExit(f"the oracle reads {n_tokens} tokens")
        attrs = [int(x) for x in facts["attr"].split(",")]
        fact = {"n_tokens": n_tokens, "vocab_type": int(facts["type"]),
                "ids": {k: int(facts[k]) for k in ("bos", "eos", "eot", "sep", "nl", "pad", "mask", "fim_pre",
                                                   "fim_suf", "fim_mid", "fim_pad", "fim_rep", "fim_sep")},
                "add_bos": facts["add_bos"] == "1", "add_eos": facts["add_eos"] == "1",
                "add_sep": facts["add_sep"] == "1",
                "eog": [int(x) for x in facts["eog"].split(",") if x],
                "control": [int(x) for x in facts["control"].split(",") if x],
                "attr_runs": attr_runs(attrs)}
        # llama-tokenize on every text with special tokens parsed, and without only where that can change the ids:
        # where the text holds the text of a control or unknown token (the tokens tokenizer_st_partition skips
        # without parse_special).  Elsewhere the partition splits at no such token in either mode, so both runs
        # make the same llama_tokenize call; the oracle's parse_special=false ids must equal the special run's.
        tokens, _ = read_vocab_lists(vocab)
        skipped = [tokens[i] for i, at in enumerate(attrs) if at & (ATTR_CONTROL | ATTR_UNKNOWN)]
        differ = [any(s in t for s in skipped) for t in texts]
        runs = [(k, t, True) for k, t in enumerate(texts)] + [(k, t, False) for k, t in enumerate(texts) if differ[k]]
        t0 = time.monotonic()
        lt, lt_made = llama_tokenize_ids(exe, vocab, work, runs, a.jobs, Path(a.ids_cache) if a.ids_cache else None,
                                         f"{vsha[:16]}:{commit[:12]}")
        lt_seconds = time.monotonic() - t0
        encode, mismatch = {}, []
        for k, c in enumerate(cases["encode"]):
            special = lt[(k, True)]
            plain = lt[(k, False)] if differ[k] else special
            if special != ora[(k, True)] or plain != ora[(k, False)]:
                mismatch.append(c["id"])
            encode[c["id"]] = {"special": special} if plain == special else {"special": special, "plain": plain}
        if mismatch:
            raise SystemExit(f"llama-tokenize and the oracle's llama_tokenize disagree on {len(mismatch)} texts: "
                             f"{mismatch[:5]}")
        lt_runs = {"special": len(texts), "plain": sum(differ)}
        # llama_detokenize (special tokens rendered) gives every text back from its ids, both ways
        back = oracle.run([f"D 0 1 {','.join(map(str, ids))}" for g in encode.values() for ids in g.values()])
        want = [text_bytes(t).hex() for t, g in zip(texts, encode.values()) for _ in g]
        lost = [i for i, (x, y) in enumerate(zip(back, want)) if x != y]
        if lost or len(back) != len(want):
            raise SystemExit(f"llama_detokenize does not give {len(lost)} texts back from their ids")
        # the oracle's timing of llama_tokenize on the benchmark text (1 MiB of the cases' texts), best of 3
        bench = bench_text(texts)
        timing = {}
        for mode, ps in (("special", 1), ("plain", 0)):
            runs = [[int(x) for x in line.split()] for line in oracle.run([f"B {ps} {text_bytes(bench).hex()}"] * 3)]
            timing[mode] = {"ids": runs[0][0], "best_of_3_ms": round(min(us for _, us in runs) / 1000, 1)}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    source = {}
    sidecar = vocab.with_suffix(".source.json")
    if sidecar.is_file():
        rec = json.loads(sidecar.read_text(encoding="utf-8"))
        if rec.get("sha256") == vsha:
            source = rec
    golden = {
        "about": "Project Maya - qwen4moe: tokenizer goldens of the real Qwen4-35B-A3B vocabulary for "
                 "serve/qwen4_tokenizer.py, made by tools/qwen4/make_real_vocab.py goldens from "
                 "tests/qwen4moe/tokenizer/real_cases.json.  encode: per case id, llama-tokenize's ids with special "
                 "tokens parsed (special) and not (plain, only where it differs); llama_detokenize gives each text "
                 "back from them.  decode: per case id, llama_detokenize(remove_special false) with unparse_special "
                 "true (special) and false (plain), hex.  piece_blocks: llama_token_to_piece of every id with "
                 "special true and false, as sha256 (16 hex digits) per block of ids, each piece as a 4-byte "
                 "little-endian length and its bytes.  facts: what llama.cpp's vocabulary load resolves.",
        "llama_cpp": {"commit": commit, "llama_tokenize": "llama-tokenize -m VOCAB -f TEXT --ids --no-escape "
                                                          "--log-disable [--no-parse-special]",
                      "oracle": "a libllama program in tools/qwen4/make_real_vocab.py (llama_tokenize, "
                                "llama_detokenize, llama_token_to_piece, llama_vocab_*); its llama_tokenize gave "
                                "llama-tokenize's ids on every text, both ways",
                      "llama_tokenize_runs": lt_runs,
                      "plain_runs": "llama-tokenize --no-parse-special ran on the texts that hold the text of a "
                                    "control (or unknown) token; on the others the plain ids are the special run's: "
                                    "without such text tokenizer_st_partition splits at no token that parse_special "
                                    "decides, so both runs are the same llama_tokenize call (the oracle agrees)",
                      "llama_tokenize_on_bench_text": {"bytes": len(text_bytes(bench)), **timing}},
        "vocab": {"file": os.path.relpath(vocab, ROOT), "sha256": vsha, "size": vocab.stat().st_size,
                  "source": source.get("source"), "check_all": source.get("check_all")},
        # LF line ends, as serve/test_qwen4_tokenizer_real.py hashes it (a CRLF checkout hashes the same)
        "cases_sha256": hashlib.sha256(cases_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "facts": fact,
        "piece_blocks": {"block": PIECE_BLOCK, "special": piece_blocks(pieces_special),
                         "plain": piece_blocks(pieces_plain)},
        "encode": encode,
        "decode": decode,
    }
    out = Path(a.goldens)
    out.write_text(_dump_lines(golden, ("encode", "decode")), encoding="utf-8")
    n_ids = sum(len(v) for g in encode.values() for v in g.values())
    print(f"wrote {out} ({out.stat().st_size} bytes): {len(encode)} texts ({n_ids} ids stored), {len(decode)} id "
          f"runs; llama-tokenize {lt_runs} ({lt_made} made now) in {lt_seconds:.0f} s, oracle {oracle_seconds:.1f} s; "
          f"llama_tokenize on {len(text_bytes(bench))} bytes: special {timing['special']}, plain {timing['plain']}")
    return golden


def bench_text(texts: list[str], size: int = 1 << 20) -> str:
    """About 1 MiB (UTF-8) of the cases' texts in a seeded order (the throughput benchmark's text)."""
    rng = random.Random(SEED)
    pool = [t for t in texts if t and not any("\ud800" <= c <= "\udfff" for c in t)]
    out, n = [], 0
    while n < size:
        t = rng.choice(pool)
        out.append(t)
        n += len(t.encode("utf-8")) + 1
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("command", choices=("vocab", "check-all", "cases", "goldens", "all"))
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--file", default=DEFAULT_FILE, help="the repo file whose header is read (vocab)")
    ap.add_argument("--from", dest="from_file", help="read the header from this local GGUF instead (vocab)")
    ap.add_argument("--offline", action="store_true", help="skip the Hugging Face API cross-check (vocab)")
    ap.add_argument("--check-all", action="store_true", help="with 'all': run check-all after vocab")
    ap.add_argument("--out", default=str(VOCAB_OUT), help="the vocabulary-only GGUF")
    ap.add_argument("--cases", default=str(CASES_OUT))
    ap.add_argument("--goldens", default=str(GOLDENS_OUT))
    ap.add_argument("--llama-dir", default=str(DEFAULT_LLAMA))
    ap.add_argument("--jobs", type=int, default=2, help="parallel llama-tokenize runs / header downloads")
    ap.add_argument("--ids-cache", help="goldens: keep llama-tokenize's answers in this JSON-lines file, so that an "
                                        "interrupted run resumes")
    a = ap.parse_args(argv)
    if a.command in ("vocab", "all"):
        cmd_vocab(a)
    if a.command == "check-all" or (a.command == "all" and a.check_all):
        cmd_check_all(a)
    if a.command in ("cases", "all"):
        cmd_cases(a)
    if a.command in ("goldens", "all"):
        cmd_goldens(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
