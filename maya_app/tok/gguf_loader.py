# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/model-template.md
"""Clean-room GGUF KV metadata reader/writer and HuggingFace tokenizer.json loader.

Loads Byte-level BPE, SentencePiece BPE, and Unigram tokenizers directly from:
1. GGUF binary files/streams (`tokenizer.ggml.model`, `tokens`, `scores`, `merges`,
   `token_type`, `bos_token_id`, `eos_token_id`, `unknown_token_id`, `padding_token_id`,
   `add_bos_token`, `add_eos_token`, `add_space_prefix`, `tokenizer.chat_template`).
2. HuggingFace `tokenizer.json` files or parsed JSON dicts (with optional sibling
   `tokenizer_config.json` lookup for `chat_template` / BOS / EOS metadata).
"""
from __future__ import annotations

import functools
import io
import json
import os
import re
import struct
import unicodedata
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Mapping

from .bpe import (
    BaseTokenizer,
    ByteLevelBPETokenizer,
    DEFAULT_BPE_PRETOKENIZE_PATTERN,
    PreTokRule,
    SP_SPACE,
    SentencePieceBPETokenizer,
)
from .unigram import UnigramTokenizer

GGUF_MAGIC = b"GGUF"


class GGUFError(ValueError):
    """Raised when a GGUF header or KV section is malformed or truncated."""


class GGUFValueType(IntEnum):
    """GGUF v2/v3 metadata value type tags."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class TokenType(IntEnum):
    """GGUF tokenizer.ggml.token_type values."""

    NORMAL = 1
    UNKNOWN = 2
    CONTROL = 3
    USER_DEFINED = 4
    UNUSED = 5
    BYTE = 6


_SCALAR_STRUCT: dict[GGUFValueType, str] = {
    GGUFValueType.UINT8: "<B",
    GGUFValueType.INT8: "<b",
    GGUFValueType.UINT16: "<H",
    GGUFValueType.INT16: "<h",
    GGUFValueType.UINT32: "<I",
    GGUFValueType.INT32: "<i",
    GGUFValueType.FLOAT32: "<f",
    GGUFValueType.BOOL: "<?",
    GGUFValueType.UINT64: "<Q",
    GGUFValueType.INT64: "<q",
    GGUFValueType.FLOAT64: "<d",
}


@dataclass
class GGUFMetadata:
    """Parsed GGUF header and key-value metadata table."""

    version: int
    tensor_count: int
    kv_count: int
    kv: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.kv.get(key, default)


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise GGUFError(f"Unexpected EOF in GGUF stream (wanted {n} bytes, got {len(data)})")
    return data


def _read_string(stream: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    if length > 256 * 1024 * 1024:
        raise GGUFError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(stream, length)
    return raw.decode("utf-8", errors="replace")


def _read_value(stream: BinaryIO, vtype: GGUFValueType) -> Any:
    if vtype == GGUFValueType.STRING:
        return _read_string(stream)
    if vtype == GGUFValueType.ARRAY:
        (elem_raw, count) = struct.unpack("<IQ", _read_exact(stream, 12))
        try:
            elem_type = GGUFValueType(elem_raw)
        except ValueError as exc:
            raise GGUFError(f"Unknown GGUF array element type: {elem_raw}") from exc
        if count > 16 * 1024 * 1024:
            raise GGUFError(f"Unreasonable GGUF array count: {count}")
        if elem_type in _SCALAR_STRUCT:
            fmt = _SCALAR_STRUCT[elem_type]
            size = struct.calcsize(fmt)
            raw = _read_exact(stream, size * count)
            return list(struct.unpack(f"<{count}{fmt[1:]}", raw))
        return [_read_value(stream, elem_type) for _ in range(count)]
    fmt = _SCALAR_STRUCT.get(vtype)
    if fmt is None:
        raise GGUFError(f"Unsupported GGUF value type: {vtype}")
    return struct.unpack(fmt, _read_exact(stream, struct.calcsize(fmt)))[0]


def read_gguf_metadata(
    source: str | os.PathLike[str] | bytes | bytearray | memoryview | BinaryIO,
) -> GGUFMetadata:
    """Parse a GGUF v2/v3 header and KV metadata section from a file path, bytes, or stream."""
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as fp:
            return read_gguf_metadata(fp)
    if isinstance(source, (bytes, bytearray, memoryview)):
        return read_gguf_metadata(io.BytesIO(bytes(source)))

    magic = _read_exact(source, 4)
    if magic != GGUF_MAGIC:
        raise GGUFError(f"Invalid GGUF magic: {magic!r}")
    (version, tensor_count, kv_count) = struct.unpack("<IQQ", _read_exact(source, 20))
    if version not in (2, 3):
        raise GGUFError(f"Unsupported GGUF version: {version}")
    if kv_count > 1_000_000:
        raise GGUFError(f"Unreasonable GGUF kv_count: {kv_count}")

    kv: dict[str, Any] = {}
    for _ in range(kv_count):
        key = _read_string(source)
        (vtype_raw,) = struct.unpack("<I", _read_exact(source, 4))
        try:
            vtype = GGUFValueType(vtype_raw)
        except ValueError as exc:
            raise GGUFError(f"Unknown GGUF KV value type {vtype_raw} for key {key!r}") from exc
        kv[key] = _read_value(source, vtype)

    return GGUFMetadata(version=version, tensor_count=tensor_count, kv_count=kv_count, kv=kv)


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _infer_gguf_type(val: Any) -> tuple[GGUFValueType, Any]:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], GGUFValueType):
        return val[0], val[1]
    if isinstance(val, bool):
        return GGUFValueType.BOOL, val
    if isinstance(val, int):
        return (GGUFValueType.UINT32 if val >= 0 else GGUFValueType.INT32), val
    if isinstance(val, float):
        return GGUFValueType.FLOAT32, val
    if isinstance(val, str):
        return GGUFValueType.STRING, val
    if isinstance(val, (list, tuple)):
        return GGUFValueType.ARRAY, list(val)
    raise GGUFError(f"Cannot infer GGUF type for value of type {type(val).__name__}")


def _pack_value(vtype: GGUFValueType, val: Any) -> bytes:
    if vtype == GGUFValueType.STRING:
        return _pack_string(str(val))
    if vtype == GGUFValueType.ARRAY:
        if isinstance(val, tuple) and len(val) == 2 and isinstance(val[0], GGUFValueType):
            elem_type, items = val[0], list(val[1])
        else:
            items = list(val)
            if not items:
                elem_type = GGUFValueType.STRING
            else:
                elem_type, _ = _infer_gguf_type(items[0])
        buf = bytearray(struct.pack("<IQ", int(elem_type), len(items)))
        for item in items:
            buf += _pack_value(elem_type, item)
        return bytes(buf)
    fmt = _SCALAR_STRUCT.get(vtype)
    if fmt is None:
        raise GGUFError(f"Unsupported GGUF pack type: {vtype}")
    return struct.pack(fmt, val)


def write_gguf_metadata(
    kv: Mapping[str, Any],
    *,
    version: int = 3,
    tensor_count: int = 0,
) -> bytes:
    """Serialize a valid minimal GGUF v2/v3 header and KV metadata section to bytes."""
    if version not in (2, 3):
        raise GGUFError(f"Unsupported GGUF version: {version}")
    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<IQQ", version, tensor_count, len(kv))
    for key, raw_val in kv.items():
        vtype, val = _infer_gguf_type(raw_val)
        buf += _pack_string(key)
        buf += struct.pack("<I", int(vtype))
        buf += _pack_value(vtype, val)
    return bytes(buf)


# Clean-room pre-tokenization patterns for Unicode-property GGUF profiles.
# All patterns below are compiled lazily through _translate_unicode_properties() with
# Python stdlib `re` + `unicodedata` (zero third-party `regex` dependency).
#
# - Tekken / tekken-num3 (Mistral Tekken / NemoChonk specification):
#   case-aware Unicode letter/mark runs, right-aligned 1-3 digit grouping (e.g. 1234 -> 1, 234),
#   punctuation/slash/newline runs, and whitespace; pairs with ignore_merges=True.
TEKKEN_NUM3_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])(?:[^a-z]))*(?:(?=[\p{L}\p{M}])(?:[^A-Z]))+"
    r"|[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])(?:[^a-z]))+(?:(?=[\p{L}\p{M}])(?:[^A-Z]))*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# - joyai-llm (DeepSeek-V3 / JoyAI / Hunyuan-Dense 3-stage Isolated split specification):
#   1) 1-3 Unicode digit runs, 2) CJK Unified Ideographs + Hiragana/Katakana runs,
#   3) ASCII punct+letter prefix, Unicode letter+mark words, punct/symbol runs, and whitespace.
JOYAI_LLM_PATTERNS: tuple[str, ...] = (
    r"\p{N}{1,3}",
    r"[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    (
        r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"
        r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
        r"| ?[\p{P}\p{S}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
)


@functools.lru_cache(maxsize=1)
def _tekken_num3_rules() -> tuple[PreTokRule, ...]:
    return (PreTokRule("regex_find", _compile_hf_regex(TEKKEN_NUM3_PATTERN)),)


@functools.lru_cache(maxsize=1)
def _joyai_llm_rules() -> tuple[PreTokRule, ...]:
    return tuple(
        PreTokRule("split", pattern=_compile_hf_regex(pat), behavior="Isolated")
        for pat in JOYAI_LLM_PATTERNS
    )


_GGUF_PRE_PROFILES: dict[str, tuple[PreTokRule, ...]] = {
    "default": (PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),),
    "gpt-2": (PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),),
    "qwen2": (
        PreTokRule("regex_find", re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+|\d| ?(?:_|[^\s\w])+|\s+(?!\S)|\s+|[^\s]", re.IGNORECASE)),
    ),
    "qwen4": (
        PreTokRule("regex_find", re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+|\d| ?(?:_|[^\s\w])+|\s+(?!\S)|\s+|[^\s]", re.IGNORECASE)),
    ),
    "deepseek-r1-qwen": (
        PreTokRule("regex_find", re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+|\d| ?(?:_|[^\s\w])+|\s+(?!\S)|\s+|[^\s]", re.IGNORECASE)),
    ),
    "deepseek-v3": (
        PreTokRule("digits", individual_digits=True),
        PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),
    ),
    "deepseek3": (
        PreTokRule("digits", individual_digits=True),
        PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),
    ),
    "deepseek-llm": (
        PreTokRule("digits", individual_digits=True),
        PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),
    ),
    "glm4": (
        PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),
    ),
    "llama3": (
        PreTokRule("regex_find", re.compile(r"'(?:[sdmt]|ll|ve|re)|[^\r\n\w]?\w+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", re.IGNORECASE)),
    ),
    "smollm": (PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),),
    "nemochonk": (PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),),
    "hy4": (PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),),
    "hy_v4": (PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),),
    "ik2": (PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),),
    "inkling2": (PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN)),),
}


_UNICODE_PROP_ALIASES: dict[str, str] = {
    "Letter": "L",
    "Mark": "M",
    "Number": "N",
    "Punctuation": "P",
    "Symbol": "S",
    "Separator": "Z",
    "Other": "C",
}


def _escape_char_class_ch(cp: int) -> str:
    ch = chr(cp)
    if ch in "\\-[]^":
        return "\\" + ch
    return ch


@functools.lru_cache(maxsize=64)
def _unicode_category_range_str(prop: str, negated: bool = False) -> str:
    """Return a compact stdlib-re character-class range fragment for a Unicode general category."""
    key = _UNICODE_PROP_ALIASES.get(prop, prop)
    if not key or len(key) > 2 or not key[0].isalpha():
        raise ValueError(f"Unsupported Unicode property escape: \\p{{{prop}}}")
    if len(key) == 1 and key not in ("L", "M", "N", "P", "S", "Z", "C"):
        raise ValueError(f"Unsupported Unicode property escape: \\p{{{prop}}}")

    out: list[str] = []
    start: int | None = None
    prev = -2
    is_major = len(key) == 1
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            if start is not None:
                out.append(
                    _escape_char_class_ch(start)
                    if start == prev
                    else f"{_escape_char_class_ch(start)}-{_escape_char_class_ch(prev)}"
                )
                start = None
            continue
        cat = unicodedata.category(chr(cp))
        matched = (cat[0] == key) if is_major else (cat == key)
        if negated:
            matched = not matched
        if matched:
            if start is None:
                start = cp
            elif cp != prev + 1:
                out.append(
                    _escape_char_class_ch(start)
                    if start == prev
                    else f"{_escape_char_class_ch(start)}-{_escape_char_class_ch(prev)}"
                )
                start = cp
            prev = cp
    if start is not None:
        out.append(
            _escape_char_class_ch(start)
            if start == prev
            else f"{_escape_char_class_ch(start)}-{_escape_char_class_ch(prev)}"
        )
    if not out:
        raise ValueError(f"Unsupported Unicode property escape: \\p{{{prop}}}")
    return "".join(out)


def _translate_unicode_properties(raw_pat: str) -> str:
    """Translate ``\\p{...}`` / ``\\P{...}`` escapes to stdlib ``re`` character ranges."""
    if "\\p{" not in raw_pat and "\\P{" not in raw_pat:
        return raw_pat
    out: list[str] = []
    in_class = False
    class_first = False
    i = 0
    n = len(raw_pat)
    while i < n:
        ch = raw_pat[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw_pat[i + 1]
            if nxt in ("p", "P") and i + 2 < n and raw_pat[i + 2] == "{":
                end = raw_pat.find("}", i + 3)
                if end != -1:
                    prop = raw_pat[i + 3 : end].strip()
                    neg = nxt == "P"
                    if in_class:
                        out.append(_unicode_category_range_str(prop, negated=neg))
                        class_first = False
                    else:
                        frag = _unicode_category_range_str(prop, negated=False)
                        out.append(f"[^{frag}]" if neg else f"[{frag}]")
                    i = end + 1
                    continue
            out.append(raw_pat[i : i + 2])
            i += 2
            class_first = False
            continue
        if not in_class and ch == "[":
            in_class = True
            class_first = True
            out.append(ch)
            i += 1
            if i < n and raw_pat[i] == "^":
                out.append("^")
                i += 1
            continue
        if in_class and ch == "]" and not class_first:
            in_class = False
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        class_first = False
        i += 1
    return "".join(out)


@functools.lru_cache(maxsize=64)
def _compile_hf_regex(raw_pat: str) -> re.Pattern[str]:
    """Compile a HuggingFace tokenizer.json regex pattern with Unicode property support."""
    if "\\p{" not in raw_pat and "\\P{" not in raw_pat:
        return re.compile(raw_pat)
    translated = _translate_unicode_properties(raw_pat)
    return re.compile(translated)


def _parse_hf_normalizer(norm: Any) -> list[tuple[str, Any]]:
    """Parse supported HuggingFace normalizer specs or fail explicitly on unsupported ones (P1-04)."""
    if norm is None:
        return []
    if not isinstance(norm, Mapping):
        raise ValueError(f"Unsupported HuggingFace normalizer specification: {type(norm).__name__}")
    ntype = str(norm.get("type") or "").strip()
    if not ntype:
        return []
    if ntype in ("NFC", "NFD", "NFKC", "NFKD"):
        return [(ntype, None)]
    if ntype == "Sequence":
        steps: list[tuple[str, Any]] = []
        for sub in norm.get("normalizers") or []:
            steps.extend(_parse_hf_normalizer(sub))
        return steps
    if ntype == "Prepend":
        return [("Prepend", str(norm.get("prepend") or ""))]
    if ntype == "Strip":
        return [("Strip", (bool(norm.get("strip_left", True)), bool(norm.get("strip_right", True))))]
    if ntype == "Replace":
        pat_obj = norm.get("pattern")
        repl = str(norm.get("content") or "")
        if isinstance(pat_obj, Mapping) and "String" in pat_obj:
            return [("Replace", (str(pat_obj["String"]), repl))]
        if isinstance(pat_obj, Mapping) and "Regex" in pat_obj:
            try:
                return [("Replace", (_compile_hf_regex(str(pat_obj["Regex"])), repl))]
            except (re.error, ValueError) as exc:
                raise ValueError(f"Unsupported regex in HuggingFace Replace normalizer: {exc}") from exc
        raise ValueError(f"Unsupported Replace normalizer pattern: {pat_obj!r}")
    raise ValueError(f"Unsupported HuggingFace normalizer type: {ntype!r}")


def _parse_hf_pretokenizer(pre_tok: Any) -> tuple[list[PreTokRule], bool, bool, bool, bool]:
    """Parse HuggingFace pre_tokenizer into ordered rules and flags, rejecting unsupported specs (P1-04).

    Returns ``(rules, is_byte_level, is_metaspace, add_prefix_space, has_explicit_prefix_flag)``.
    """
    if pre_tok is None or pre_tok == {}:
        return [], False, False, False, False
    if not isinstance(pre_tok, Mapping):
        raise ValueError(f"Unsupported HuggingFace pre_tokenizer specification: {type(pre_tok).__name__}")
    ptype = str(pre_tok.get("type") or "").strip()
    if not ptype:
        return [], False, False, False, False

    if ptype == "Sequence":
        rules: list[PreTokRule] = []
        is_bl = False
        is_ms = False
        add_ps = False
        has_ps = False
        for sub in pre_tok.get("pretokenizers") or []:
            sr, sbl, sms, saps, shps = _parse_hf_pretokenizer(sub)
            rules.extend(sr)
            is_bl = is_bl or sbl
            is_ms = is_ms or sms
            if shps:
                add_ps = saps
                has_ps = True
        return rules, is_bl, is_ms, add_ps, has_ps

    if ptype == "ByteLevel":
        add_ps = bool(pre_tok.get("add_prefix_space", False))
        use_regex = bool(pre_tok.get("use_regex", True))
        rules = [PreTokRule("regex_find", re.compile(DEFAULT_BPE_PRETOKENIZE_PATTERN))] if use_regex else []
        return rules, True, False, add_ps, ("add_prefix_space" in pre_tok)

    if ptype == "Metaspace":
        add_ps = bool(pre_tok.get("add_prefix_space", True))
        repl = str(pre_tok.get("replacement", SP_SPACE))
        if repl != SP_SPACE:
            raise ValueError(f"Unsupported Metaspace replacement character: {repl!r}")
        return [], False, True, add_ps, ("add_prefix_space" in pre_tok)

    if ptype == "Digits":
        return [PreTokRule("digits", individual_digits=bool(pre_tok.get("individual_digits", False)))], False, False, False, False

    if ptype == "Split":
        pat_obj = pre_tok.get("pattern")
        behavior = str(pre_tok.get("behavior") or "Isolated")
        invert = bool(pre_tok.get("invert", False))
        if behavior not in ("Isolated", "Removed", "MergedWithPrevious", "MergedWithNext", "Contiguous"):
            raise ValueError(f"Unsupported HuggingFace Split behavior: {behavior!r}")
        if isinstance(pat_obj, Mapping) and "String" in pat_obj:
            compiled = re.compile(re.escape(str(pat_obj["String"])))
        elif isinstance(pat_obj, Mapping) and "Regex" in pat_obj:
            raw_pat = str(pat_obj["Regex"])
            try:
                compiled = _compile_hf_regex(raw_pat)
            except (re.error, ValueError) as exc:
                raise ValueError(f"Unsupported regex pattern in HuggingFace Split pre_tokenizer: {raw_pat!r}") from exc
        else:
            raise ValueError(f"Unsupported HuggingFace Split pattern: {pat_obj!r}")
        return [PreTokRule("split", pattern=compiled, behavior=behavior, invert=invert)], False, False, False, False

    if ptype == "WhitespaceSplit":
        return [PreTokRule("split", pattern=re.compile(r"\s+"), behavior="Removed")], False, False, False, False

    raise ValueError(f"Unsupported HuggingFace pre_tokenizer type: {ptype!r}")


def from_gguf(
    source: str | os.PathLike[str] | bytes | bytearray | memoryview | BinaryIO | GGUFMetadata,
) -> BaseTokenizer:
    """Construct a tokenizer directly from GGUF KV metadata."""
    meta = source if isinstance(source, GGUFMetadata) else read_gguf_metadata(source)
    kv = meta.kv

    tokens = kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise GGUFError("GGUF metadata is missing non-empty 'tokenizer.ggml.tokens'")

    model_kind = str(kv.get("tokenizer.ggml.model", "gpt2")).lower()
    if model_kind not in ("gpt2", "bpe", "llama", "spm", "t5", "unigram", "ugm"):
        raise GGUFError(f"Unsupported GGUF tokenizer.ggml.model: {model_kind!r}")

    scores = kv.get("tokenizer.ggml.scores")
    merges = kv.get("tokenizer.ggml.merges") or []
    token_types = kv.get("tokenizer.ggml.token_type") or []
    pre_name = kv.get("tokenizer.ggml.pre")
    pre_rules: tuple[PreTokRule, ...] | None = None
    ignore_merges = False
    if pre_name is not None and str(pre_name).strip():
        pre_key = str(pre_name).strip().lower()
        if pre_key in ("tekken", "tekken-num3"):
            pre_rules = _tekken_num3_rules()
            ignore_merges = True
        elif pre_key == "joyai-llm":
            pre_rules = _joyai_llm_rules()
        elif pre_key in _GGUF_PRE_PROFILES:
            pre_rules = _GGUF_PRE_PROFILES[pre_key]
        else:
            raise GGUFError(f"Unsupported GGUF tokenizer.ggml.pre profile: {pre_name!r}")
    if "tokenizer.ggml.ignore_merges" in kv:
        ignore_merges = bool(kv["tokenizer.ggml.ignore_merges"])

    normalizer_steps: list[tuple[str, Any]] = []
    if kv.get("tokenizer.ggml.normalizer.nfc"):
        normalizer_steps.append(("NFC", None))

    bos_id = kv.get("tokenizer.ggml.bos_token_id")
    eos_id = kv.get("tokenizer.ggml.eos_token_id")
    unk_id = kv.get("tokenizer.ggml.unknown_token_id")
    pad_id = kv.get("tokenizer.ggml.padding_token_id")
    add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", False))
    add_eos = bool(kv.get("tokenizer.ggml.add_eos_token", False))
    add_space_prefix = kv.get("tokenizer.ggml.add_space_prefix")
    chat_template = kv.get("tokenizer.chat_template")

    vocab: dict[str, int] = {}
    special_tokens: dict[str, int] = {}
    user_defined_tokens: dict[str, int] = {}
    for idx, tok in enumerate(tokens):
        vocab[tok] = idx
        ttype = token_types[idx] if idx < len(token_types) else int(TokenType.NORMAL)
        if ttype == int(TokenType.CONTROL):
            special_tokens[tok] = idx
        elif ttype == int(TokenType.USER_DEFINED):
            user_defined_tokens[tok] = idx

    for sid in (bos_id, eos_id):
        if isinstance(sid, int) and 0 <= sid < len(tokens):
            special_tokens.setdefault(tokens[sid], sid)
            user_defined_tokens.pop(tokens[sid], None)

    common_kwargs: dict[str, Any] = {
        "special_tokens": special_tokens,
        "added_tokens": user_defined_tokens,
        "bos_token_id": int(bos_id) if bos_id is not None else None,
        "eos_token_id": int(eos_id) if eos_id is not None else None,
        "unk_token_id": int(unk_id) if unk_id is not None else None,
        "pad_token_id": int(pad_id) if pad_id is not None else None,
        "add_bos": add_bos,
        "add_eos": add_eos,
        "chat_template": str(chat_template) if chat_template is not None else None,
        "normalizer_steps": normalizer_steps,
    }

    if model_kind in ("t5", "unigram", "ugm"):
        piece_scores = scores if isinstance(scores, list) and len(scores) == len(tokens) else [0.0] * len(tokens)
        pieces = [(tok, float(sc)) for tok, sc in zip(tokens, piece_scores)]
        return UnigramTokenizer(
            pieces,
            add_dummy_prefix=True if add_space_prefix is None else bool(add_space_prefix),
            pretokenize_rules=pre_rules,
            **{k: v for k, v in common_kwargs.items() if k != "unk_token_id"},
            unk_token_id=int(unk_id) if unk_id is not None else 0,
        )

    if model_kind in ("llama", "spm"):
        return SentencePieceBPETokenizer(
            vocab,
            merges=merges,
            scores=scores if isinstance(scores, list) else None,
            add_dummy_prefix=True if add_space_prefix is None else bool(add_space_prefix),
            pretokenize_rules=pre_rules,
            **common_kwargs,
        )

    return ByteLevelBPETokenizer(
        vocab,
        merges=merges,
        pretokenize_rules=pre_rules,
        ignore_merges=ignore_merges,
        **common_kwargs,
    )


def _extract_token_str(val: Any) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, Mapping) and isinstance(val.get("content"), str):
        return val["content"]
    return None


def from_hf_json(
    source: str | os.PathLike[str] | Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
) -> BaseTokenizer:
    """Load a tokenizer from HuggingFace `tokenizer.json` (path or parsed dict)."""
    cfg: Mapping[str, Any] = config or {}
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_dir():
            path = path / "tokenizer.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if not cfg:
            sibling = path.parent / "tokenizer_config.json"
            if sibling.is_file():
                cfg = json.loads(sibling.read_text(encoding="utf-8"))
    else:
        data = source

    model = data.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("Invalid HuggingFace tokenizer.json: missing 'model' object")

    model_type = str(model.get("type", "")).lower()
    added_tokens = data.get("added_tokens") or []
    special_tokens: dict[str, int] = {}
    all_added: dict[str, int] = {}
    normalizer_steps = _parse_hf_normalizer(data.get("normalizer"))
    raw_pre_tok = data.get("pre_tokenizer")
    pre_rules, pre_is_bl, pre_is_ms, pre_add_ps, pre_has_ps = _parse_hf_pretokenizer(raw_pre_tok)
    # Preserve explicit empty [] no-split pre-tokenizer (e.g. ByteLevel(use_regex=False)) instead of collapsing to None (P1-04).
    effective_pre_rules = pre_rules if raw_pre_tok is not None else None

    for entry in added_tokens:
        if not isinstance(entry, Mapping):
            continue
        content = entry.get("content")
        tid = entry.get("id")
        if isinstance(content, str) and isinstance(tid, int):
            # Explicitly reject unsupported declared added-token matching attributes rather than silently ignoring them (P1-04).
            for unsupported_attr in ("lstrip", "rstrip", "single_word"):
                if entry.get(unsupported_attr) is True:
                    raise ValueError(
                        f"Unsupported HuggingFace added_token attribute {unsupported_attr}=True for token {content!r}"
                    )
            if entry.get("normalized") is True and normalizer_steps:
                raise ValueError(
                    f"Unsupported HuggingFace added_token attribute normalized=True with active normalizer for token {content!r}"
                )
            all_added[content] = tid
            if entry.get("special", False):
                special_tokens[content] = tid

    chat_template = cfg.get("chat_template") if isinstance(cfg.get("chat_template"), str) else None
    ordinary_added = {k: v for k, v in all_added.items() if k not in special_tokens}

    if model_type == "unigram":
        raw_vocab = model.get("vocab") or []
        pieces = [(str(item[0]), float(item[1])) for item in raw_vocab]
        unk_id = int(model.get("unk_id", 0))
        bos_tok = _extract_token_str(cfg.get("bos_token"))
        eos_tok = _extract_token_str(cfg.get("eos_token"))
        vocab_map = {tok: idx for idx, (tok, _) in enumerate(pieces)}
        vocab_map.update(all_added)
        add_prefix = pre_add_ps if pre_has_ps else True
        return UnigramTokenizer(
            pieces,
            special_tokens=special_tokens,
            added_tokens=ordinary_added,
            bos_token_id=vocab_map.get(bos_tok) if bos_tok else None,
            eos_token_id=vocab_map.get(eos_tok) if eos_tok else None,
            unk_token_id=unk_id,
            add_dummy_prefix=add_prefix,
            pretokenize_rules=pre_rules or None,
            chat_template=chat_template,
            normalizer_steps=normalizer_steps,
        )

    if model_type == "bpe" or ("vocab" in model and isinstance(model.get("vocab"), Mapping)):
        vocab = {str(k): int(v) for k, v in (model.get("vocab") or {}).items()}
        vocab.update(all_added)
        merges = model.get("merges") or []
        bos_tok = _extract_token_str(cfg.get("bos_token"))
        eos_tok = _extract_token_str(cfg.get("eos_token"))
        unk_tok = _extract_token_str(model.get("unk_token")) or _extract_token_str(cfg.get("unk_token"))
        pad_tok = _extract_token_str(cfg.get("pad_token"))

        decoder = data.get("decoder") or {}
        dec_json = json.dumps(decoder)

        is_byte_level = pre_is_bl or "ByteLevel" in dec_json
        is_metaspace = (
            bool(model.get("byte_fallback", False))
            or pre_is_ms
            or "Metaspace" in dec_json
            or (not is_byte_level and any(SP_SPACE in tok for tok in vocab))
        )

        common_kwargs: dict[str, Any] = {
            "special_tokens": special_tokens,
            "added_tokens": ordinary_added,
            "bos_token_id": vocab.get(bos_tok) if bos_tok else None,
            "eos_token_id": vocab.get(eos_tok) if eos_tok else None,
            "unk_token_id": vocab.get(unk_tok) if unk_tok else None,
            "pad_token_id": vocab.get(pad_tok) if pad_tok else None,
            "chat_template": chat_template,
            "normalizer_steps": normalizer_steps,
        }

        if is_metaspace and not is_byte_level:
            add_prefix = pre_add_ps if pre_has_ps else True
            return SentencePieceBPETokenizer(
                vocab,
                merges=merges,
                add_dummy_prefix=add_prefix,
                byte_fallback=bool(model.get("byte_fallback", True)),
                pretokenize_rules=pre_rules or None,
                **common_kwargs,
            )

        return ByteLevelBPETokenizer(
            vocab,
            merges=merges,
            pretokenize_rules=effective_pre_rules,
            add_prefix_space=(pre_add_ps if pre_has_ps else False),
            **common_kwargs,
        )

    raise ValueError(f"Unsupported HuggingFace tokenizer model type: {model_type!r}")


def load_tokenizer(source: str | os.PathLike[str] | bytes | bytearray | Mapping[str, Any]) -> BaseTokenizer:
    """Auto-detect and load a tokenizer from GGUF file/bytes or HuggingFace tokenizer.json."""
    if isinstance(source, Mapping):
        return from_hf_json(source)
    if isinstance(source, (bytes, bytearray)):
        if bytes(source[:4]) == GGUF_MAGIC:
            return from_gguf(source)
        return from_hf_json(json.loads(bytes(source).decode("utf-8")))

    path = Path(source)
    if path.is_dir():
        return from_hf_json(path / "tokenizer.json")
    if path.suffix.lower() == ".gguf":
        return from_gguf(path)
    if path.suffix.lower() == ".json":
        return from_hf_json(path)
    if path.suffix.lower() in (".fitq", ".safetensors"):
        sib = path.parent / "tokenizer.json"
        if sib.is_file():
            return from_hf_json(sib)
    with open(path, "rb") as fp:
        head = fp.read(4)
    if head == GGUF_MAGIC:
        return from_gguf(path)
    sib = path.parent / "tokenizer.json"
    if sib.is_file() and path.name != "tokenizer.json":
        return from_hf_json(sib)
    return from_hf_json(path)
