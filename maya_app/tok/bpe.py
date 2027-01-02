# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/model-template.md
"""Clean-room Byte-level BPE and SentencePiece BPE tokenizers.

Implements:
- GPT-2 byte-to-unicode / unicode-to-byte bijection
- Longest-match special token splitting with opt-in literal mode
- ByteLevelBPETokenizer (merge-rank BPE over UTF-8 byte-mapped symbols)
- SentencePieceBPETokenizer (`▁` space marker + `<0xXX>` byte fallback + merge-rank or score-guided BPE)
"""
from __future__ import annotations

import codecs
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

SP_SPACE = "\u2581"  # ▁
_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

# Lossless Unicode partition pattern for Byte-level BPE pre-tokenization:
# covers contractions, letters, digits, punctuation/symbols/underscores, and whitespace.
DEFAULT_BPE_PRETOKENIZE_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:_|[^\s\w])+|\s+(?!\S)|\s+|[^\s]"
)


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """Return the bijective GPT-2 mapping from raw byte values (0..255) to printable Unicode chars."""
    raw_bytes = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    codepoints = list(raw_bytes)
    extra = 0
    present = set(raw_bytes)
    for byte_val in range(256):
        if byte_val not in present:
            raw_bytes.append(byte_val)
            codepoints.append(256 + extra)
            extra += 1
    return {b: chr(cp) for b, cp in zip(raw_bytes, codepoints)}


@lru_cache(maxsize=1)
def unicode_to_bytes() -> dict[str, int]:
    """Return the exact inverse of bytes_to_unicode()."""
    return {ch: b for b, ch in bytes_to_unicode().items()}


def split_with_special_tokens(
    text: str,
    special_tokens: Mapping[str, int] | Sequence[str],
    *,
    compiled_regex: re.Pattern[str] | None = None,
) -> list[tuple[str, bool]]:
    """Split text into (segment, is_special) tuples using longest-match-first special tokens."""
    if not text:
        return []
    if compiled_regex is None:
        keys = list(special_tokens.keys()) if isinstance(special_tokens, Mapping) else list(special_tokens)
        keys = [k for k in keys if k]
        if not keys:
            return [(text, False)]
        keys.sort(key=len, reverse=True)
        compiled_regex = re.compile("(" + "|".join(re.escape(k) for k in keys) + ")")

    parts: list[tuple[str, bool]] = []
    pos = 0
    for match in compiled_regex.finditer(text):
        start, end = match.span()
        if start > pos:
            parts.append((text[pos:start], False))
        parts.append((match.group(0), True))
        pos = end
    if pos < len(text):
        parts.append((text[pos:], False))
    return parts


def _compile_special_regex(special_tokens: Mapping[str, int]) -> re.Pattern[str] | None:
    keys = [k for k in special_tokens if k]
    if not keys:
        return None
    keys.sort(key=len, reverse=True)
    return re.compile("(" + "|".join(re.escape(k) for k in keys) + ")")


def _parse_merges(merges: Sequence[tuple[str, str] | Sequence[str] | str]) -> dict[tuple[str, str], int]:
    ranks: dict[tuple[str, str], int] = {}
    for idx, entry in enumerate(merges):
        if isinstance(entry, str):
            parts = entry.split(" ")
            if len(parts) != 2:
                continue
            pair = (parts[0], parts[1])
        else:
            if len(entry) != 2:
                continue
            pair = (str(entry[0]), str(entry[1]))
        if pair not in ranks:
            ranks[pair] = idx
    return ranks


def _apply_bpe_ranks(symbols: list[str], merge_ranks: Mapping[tuple[str, str], int]) -> list[str]:
    """Iteratively merge the lowest-rank adjacent pair in `symbols` until convergence."""
    if len(symbols) <= 1 or not merge_ranks:
        return symbols
    word = list(symbols)
    while len(word) > 1:
        best_rank: int | None = None
        best_pair: tuple[str, str] | None = None
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            rank = merge_ranks.get(pair)
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank = rank
                best_pair = pair
        if best_pair is None:
            break
        first, second = best_pair
        merged: list[str] = []
        i = 0
        n = len(word)
        while i < n:
            if i < n - 1 and word[i] == first and word[i + 1] == second:
                merged.append(first + second)
                i += 2
            else:
                merged.append(word[i])
                i += 1
        word = merged
    return word


@dataclass(frozen=True)
class PreTokRule:
    """Ordered pre-tokenizer split rule (P1-04)."""

    kind: str  # "regex_find", "split", "digits"
    pattern: re.Pattern[str] | None = None
    behavior: str = "Isolated"
    invert: bool = False
    individual_digits: bool = False


def apply_pretok_rules(text: str, rules: Sequence[PreTokRule]) -> list[str]:
    """Apply declared pre-tokenizer split rules in order, losslessly preserving spans (P1-04)."""
    if not text:
        return []
    chunks = [text]
    for rule in rules:
        next_chunks: list[str] = []
        for ch in chunks:
            if not ch:
                continue
            local_chunks: list[str] = []
            if rule.kind == "digits":
                pat = re.compile(r"\d" if rule.individual_digits else r"\d+")
                cursor = 0
                for m in pat.finditer(ch):
                    if m.start() > cursor:
                        local_chunks.append(ch[cursor : m.start()])
                    local_chunks.append(m.group(0))
                    cursor = m.end()
                if cursor < len(ch):
                    local_chunks.append(ch[cursor:])
                next_chunks.extend(local_chunks)
                continue
            if rule.kind == "regex_find" and rule.pattern is not None:
                cursor = 0
                for m in rule.pattern.finditer(ch):
                    if m.start() > cursor:
                        local_chunks.append(ch[cursor : m.start()])
                    piece = m.group(0)
                    if piece:
                        local_chunks.append(piece)
                    cursor = m.end()
                if cursor < len(ch):
                    local_chunks.append(ch[cursor:])
                next_chunks.extend(local_chunks)
                continue
            if rule.kind == "split" and rule.pattern is not None:
                # Partition ch into (substring, is_match) spans, flipping if invert=True.
                spans: list[tuple[str, bool]] = []
                cursor = 0
                for m in rule.pattern.finditer(ch):
                    if m.start() > cursor:
                        spans.append((ch[cursor : m.start()], False))
                    if m.end() > m.start():
                        spans.append((m.group(0), True))
                    cursor = m.end()
                if cursor < len(ch):
                    spans.append((ch[cursor:], False))
                if rule.invert:
                    spans = [(s, not is_m) for s, is_m in spans]
                beh = rule.behavior
                if beh == "Isolated":
                    for s, _ in spans:
                        if s:
                            local_chunks.append(s)
                elif beh == "Removed":
                    for s, is_m in spans:
                        if s and not is_m:
                            local_chunks.append(s)
                elif beh == "MergedWithPrevious":
                    for s, is_m in spans:
                        if not s:
                            continue
                        if is_m and local_chunks:
                            local_chunks[-1] += s
                        else:
                            local_chunks.append(s)
                elif beh == "MergedWithNext":
                    pending = ""
                    for s, is_m in spans:
                        if not s:
                            continue
                        if is_m:
                            pending += s
                        else:
                            local_chunks.append(pending + s)
                            pending = ""
                    if pending:
                        local_chunks.append(pending)
                elif beh == "Contiguous":
                    last_was_match = False
                    for s, is_m in spans:
                        if not s:
                            continue
                        if is_m and last_was_match and local_chunks:
                            local_chunks[-1] += s
                        else:
                            local_chunks.append(s)
                        last_was_match = is_m
                else:
                    raise ValueError(f"Unsupported Split behavior: {beh!r}")
                next_chunks.extend(local_chunks)
                continue
            next_chunks.append(ch)
        chunks = next_chunks
    return chunks


class BaseTokenizer:
    """Common interface shared by Byte-level BPE, SentencePiece BPE, and Unigram tokenizers."""

    def __init__(
        self,
        vocab: Mapping[str, int],
        *,
        special_tokens: Mapping[str, int] | None = None,
        added_tokens: Mapping[str, int] | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        unk_token_id: int | None = None,
        pad_token_id: int | None = None,
        add_bos: bool = False,
        add_eos: bool = False,
        chat_template: str | None = None,
        normalizer_steps: Sequence[tuple[str, Any]] = (),
    ) -> None:
        self.vocab: dict[str, int] = dict(vocab)
        self.special_tokens: dict[str, int] = dict(special_tokens or {})
        self.added_tokens: dict[str, int] = {}
        for tok, tid in (added_tokens or {}).items():
            if tok and tok not in self.special_tokens:
                self.added_tokens[str(tok)] = int(tid)
                self.vocab[str(tok)] = int(tid)
        for tok, tid in self.special_tokens.items():
            self.vocab.setdefault(tok, tid)
        self.id_to_token: dict[int, str] = {tid: tok for tok, tid in self.vocab.items()}
        self.special_ids_set: set[int] = set(self.special_tokens.values())
        self.added_ids_set: set[int] = set(self.added_tokens.values()) - self.special_ids_set
        self.user_defined_tokens: dict[str, int] = dict(self.added_tokens)
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id
        self.pad_token_id = pad_token_id
        self.add_bos = bool(add_bos)
        self.add_eos = bool(add_eos)
        self.chat_template = chat_template
        self._normalizer_steps: tuple[tuple[str, Any], ...] = tuple(normalizer_steps)
        self._special_re = _compile_special_regex(self.special_tokens)
        self._added_re = _compile_special_regex(self.added_tokens)
        self._added_and_special: dict[str, int] = dict(self.added_tokens)
        self._added_and_special.update(self.special_tokens)
        self._all_atomic_re = _compile_special_regex(self._added_and_special)

    def _normalize_text(self, text: str) -> str:
        out = text
        for kind, arg in self._normalizer_steps:
            if kind in ("NFC", "NFD", "NFKC", "NFKD"):
                out = unicodedata.normalize(kind, out)
            elif kind == "Prepend":
                if out and isinstance(arg, str):
                    out = arg + out
            elif kind == "Replace":
                pat, repl = arg
                out = pat.sub(repl, out) if isinstance(pat, re.Pattern) else out.replace(pat, repl)
            elif kind == "Strip":
                left, right = arg
                if left:
                    out = out.lstrip()
                if right:
                    out = out.rstrip()
        return out

    def _split_atomic_segments(self, text: str, *, parse_special: bool) -> list[tuple[str, int | None]]:
        """Split text matching ordinary added tokens atomically always, and special tokens when parse_special=True (P1-04)."""
        if not text:
            return []
        if parse_special and self._all_atomic_re is not None:
            lookup = self._added_and_special
            segs = split_with_special_tokens(text, lookup, compiled_regex=self._all_atomic_re)
            return [(seg, lookup[seg] if is_at else None) for seg, is_at in segs]
        if self._added_re is not None:
            lookup = self.added_tokens
            segs = split_with_special_tokens(text, lookup, compiled_regex=self._added_re)
            return [(seg, lookup[seg] if is_at else None) for seg, is_at in segs]
        return [(text, None)]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def token_to_id(self, token: str) -> int | None:
        return self.vocab.get(token)

    def id_to_piece(self, token_id: int) -> str:
        return self.id_to_token[token_id]

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        parse_special: bool = True,
    ) -> list[int]:
        raise NotImplementedError

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> str:
        raise NotImplementedError

    def create_stream_decoder(
        self,
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> IncrementalTokenDecoder:
        """Create a fresh per-request incremental UTF-8 token decoder."""
        return IncrementalTokenDecoder(
            self,
            skip_special_tokens=skip_special_tokens,
            errors=errors,
        )


class IncrementalTokenDecoder:
    """Per-request stateful incremental UTF-8 decoder for streaming token IDs.

    Holds incomplete multi-byte UTF-8 sequences across adjacent BPE byte tokens
    or SentencePiece ``<0xXX>`` byte-fallback tokens so multi-byte characters
    never fracture into spurious U+FFFD replacement characters mid-stream.
    """

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> None:
        self._tok = tokenizer
        self._skip_special_tokens = bool(skip_special_tokens)
        self._errors = errors
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors=errors)
        self._has_pending_bytes = False
        self._stripped_prefix = False
        self._seen_any_output = False
        self._is_byte_bpe = isinstance(tokenizer, ByteLevelBPETokenizer)
        self._id_to_byte: Mapping[int, int] = getattr(tokenizer, "_id_to_byte", {})
        self._add_dummy_prefix: bool = bool(getattr(tokenizer, "add_dummy_prefix", False))
        self._u2b: Mapping[str, int] = getattr(tokenizer, "_u2b", {})

    def _flush_pending_bytes(self) -> str:
        if not self._has_pending_bytes:
            return ""
        self._has_pending_bytes = False
        out = self._utf8.decode(b"", final=True)
        self._utf8.reset()
        return out

    def decode_token(self, token_id: int) -> str:
        tid = int(token_id)
        tok = self._tok

        if tid in tok.special_ids_set:
            if self._skip_special_tokens:
                return ""
            prefix = self._flush_pending_bytes()
            self._seen_any_output = True
            return prefix + tok.id_to_token[tid]

        if tid in tok.added_ids_set:
            prefix = self._flush_pending_bytes()
            self._seen_any_output = True
            return prefix + tok.id_to_token[tid]

        if self._is_byte_bpe:
            piece = tok.id_to_token.get(tid)
            if piece is None:
                raise KeyError(f"Unknown token id: {tid}")
            out_parts: list[str] = []
            raw_chunk = bytearray()
            u2b = self._u2b
            for ch in piece:
                b = u2b.get(ch)
                if b is not None:
                    raw_chunk.append(b)
                else:
                    if raw_chunk:
                        self._has_pending_bytes = True
                        decoded = self._utf8.decode(bytes(raw_chunk), final=False)
                        raw_chunk.clear()
                        if decoded:
                            out_parts.append(decoded)
                    flushed = self._flush_pending_bytes()
                    if flushed:
                        out_parts.append(flushed)
                    out_parts.append(ch)
            if raw_chunk:
                self._has_pending_bytes = True
                decoded = self._utf8.decode(bytes(raw_chunk), final=False)
                if decoded:
                    out_parts.append(decoded)
            self._seen_any_output = True
            return "".join(out_parts)

        if self._id_to_byte:
            bval = self._id_to_byte.get(tid)
            if bval is not None:
                self._has_pending_bytes = True
                self._seen_any_output = True
                return self._utf8.decode(bytes((bval,)), final=False)
            prefix = self._flush_pending_bytes()
            piece = tok.id_to_token.get(tid)
            if piece is None:
                raise KeyError(f"Unknown token id: {tid}")
            rendered = piece.replace(SP_SPACE, " ")
            if (
                not self._seen_any_output
                and not self._stripped_prefix
                and self._add_dummy_prefix
                and rendered.startswith(" ")
            ):
                rendered = rendered[1:]
                self._stripped_prefix = True
            self._seen_any_output = True
            return prefix + rendered

        prefix = self._flush_pending_bytes()
        self._seen_any_output = True
        return prefix + tok.decode([tid], skip_special_tokens=self._skip_special_tokens, errors=self._errors)

    def flush(self) -> str:
        """Flush any trailing incomplete UTF-8 bytes at end of generation."""
        return self._flush_pending_bytes()


class ByteLevelBPETokenizer(BaseTokenizer):
    """Byte-level BPE tokenizer (GPT-2 / Qwen / DeepSeek style)."""

    def __init__(
        self,
        vocab: Mapping[str, int],
        merges: Sequence[tuple[str, str] | Sequence[str] | str] = (),
        *,
        special_tokens: Mapping[str, int] | None = None,
        added_tokens: Mapping[str, int] | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        unk_token_id: int | None = None,
        pad_token_id: int | None = None,
        add_bos: bool = False,
        add_eos: bool = False,
        pretokenize_pattern: str | None = DEFAULT_BPE_PRETOKENIZE_PATTERN,
        pretokenize_rules: Sequence[PreTokRule] | None = None,
        add_prefix_space: bool = False,
        ignore_merges: bool = False,
        chat_template: str | None = None,
        normalizer_steps: Sequence[tuple[str, Any]] = (),
    ) -> None:
        super().__init__(
            vocab,
            special_tokens=special_tokens,
            added_tokens=added_tokens,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            unk_token_id=unk_token_id,
            pad_token_id=pad_token_id,
            add_bos=add_bos,
            add_eos=add_eos,
            chat_template=chat_template,
            normalizer_steps=normalizer_steps,
        )
        self.merge_ranks: dict[tuple[str, str], int] = _parse_merges(merges)
        self._b2u = bytes_to_unicode()
        self._u2b = unicode_to_bytes()
        self._pre_re = re.compile(pretokenize_pattern) if pretokenize_pattern else None
        # Preserve explicit empty [] as intentional no-split (distinct from None -> default regex) (P1-04).
        self._pre_rules: tuple[PreTokRule, ...] | None = (
            tuple(pretokenize_rules) if pretokenize_rules is not None else None
        )
        self.add_prefix_space = bool(add_prefix_space)
        # Whole-piece vocab bypass (Tekken / Mistral-style ignore_merges): when enabled,
        # an exact non-special vocabulary hit for the byte-mapped pre-token piece is emitted
        # directly without running BPE merges; only misses go through _bpe().
        self.ignore_merges = bool(ignore_merges)
        self._piece_cache: dict[str, tuple[str, ...]] = {}

    def _bpe(self, token_str: str) -> tuple[str, ...]:
        cached = self._piece_cache.get(token_str)
        if cached is not None:
            return cached
        merged = tuple(_apply_bpe_ranks(list(token_str), self.merge_ranks))
        if len(self._piece_cache) < 65536:
            self._piece_cache[token_str] = merged
        return merged

    def _split_pre_pieces(self, chunk: str) -> list[str]:
        """Apply ordered pre-tokenization split rules losslessly, honoring explicit empty [] no-split (P1-04)."""
        if self._pre_rules is not None:
            if not self._pre_rules:
                return [chunk] if chunk else []
            return apply_pretok_rules(chunk, self._pre_rules)
        if self._pre_re is None:
            return [chunk] if chunk else []
        pieces: list[str] = []
        cursor = 0
        for m in self._pre_re.finditer(chunk):
            if m.start() > cursor:
                pieces.append(chunk[cursor:m.start()])
            piece = m.group(0)
            if piece:
                pieces.append(piece)
            cursor = m.end()
        if cursor < len(chunk):
            pieces.append(chunk[cursor:])
        return pieces

    def _encode_chunk(self, chunk: str, out: list[int], *, is_first: bool = False) -> None:
        text = self._normalize_text(chunk)
        if is_first and self.add_prefix_space and text and not text.startswith(" "):
            text = " " + text
        pieces = self._split_pre_pieces(text)
        b2u = self._b2u
        vocab = self.vocab
        unk = self.unk_token_id
        for piece in pieces:
            if not piece:
                continue
            byte_str = "".join(b2u[b] for b in piece.encode("utf-8"))
            if self.ignore_merges:
                whole_id = vocab.get(byte_str)
                if whole_id is not None and whole_id not in self.special_ids_set:
                    out.append(whole_id)
                    continue
            for sym in self._bpe(byte_str):
                tid = vocab.get(sym)
                if tid is not None:
                    out.append(tid)
                    continue
                # Fallback to individual byte-mapped chars if merged piece isn't in vocab.
                for ch in sym:
                    ctid = vocab.get(ch)
                    if ctid is not None:
                        out.append(ctid)
                    elif unk is not None:
                        out.append(unk)
                    else:
                        raise KeyError(f"Byte-level BPE symbol not in vocabulary: {ch!r}")

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        parse_special: bool = True,
    ) -> list[int]:
        out: list[int] = []
        if add_special_tokens and self.add_bos and self.bos_token_id is not None:
            out.append(self.bos_token_id)

        if text:
            for idx, (seg, atomic_id) in enumerate(self._split_atomic_segments(text, parse_special=parse_special)):
                if atomic_id is not None:
                    out.append(atomic_id)
                else:
                    self._encode_chunk(seg, out, is_first=(idx == 0))

        if add_special_tokens and self.add_eos and self.eos_token_id is not None:
            out.append(self.eos_token_id)
        return out

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> str:
        u2b = self._u2b
        out_parts: list[str] = []
        raw_buf = bytearray()

        def flush_raw() -> None:
            if raw_buf:
                out_parts.append(raw_buf.decode("utf-8", errors=errors))
                raw_buf.clear()

        for tid in token_ids:
            if tid in self.special_ids_set:
                if skip_special_tokens:
                    continue
                flush_raw()
                out_parts.append(self.id_to_token[tid])
                continue
            if tid in self.added_ids_set:
                flush_raw()
                out_parts.append(self.id_to_token[tid])
                continue
            piece = self.id_to_token.get(tid)
            if piece is None:
                raise KeyError(f"Unknown token id: {tid}")
            for ch in piece:
                b = u2b.get(ch)
                if b is not None:
                    raw_buf.append(b)
                else:
                    flush_raw()
                    out_parts.append(ch)
        flush_raw()
        return "".join(out_parts)


class SentencePieceBPETokenizer(BaseTokenizer):
    """SentencePiece BPE tokenizer with `▁` space marker and `<0xXX>` byte fallback.

    Supports both explicit merge-rank tables (HF/GGUF BPE) and score-guided SentencePiece BPE
    (when `merges` is empty and token `scores` are supplied).
    """

    def __init__(
        self,
        vocab: Mapping[str, int],
        merges: Sequence[tuple[str, str] | Sequence[str] | str] = (),
        *,
        scores: Sequence[float] | Mapping[int, float] | None = None,
        special_tokens: Mapping[str, int] | None = None,
        added_tokens: Mapping[str, int] | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        unk_token_id: int | None = None,
        pad_token_id: int | None = None,
        add_bos: bool = False,
        add_eos: bool = False,
        add_dummy_prefix: bool = True,
        byte_fallback: bool = True,
        pretokenize_rules: Sequence[PreTokRule] | None = None,
        chat_template: str | None = None,
        normalizer_steps: Sequence[tuple[str, Any]] = (),
    ) -> None:
        super().__init__(
            vocab,
            special_tokens=special_tokens,
            added_tokens=added_tokens,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            unk_token_id=unk_token_id,
            pad_token_id=pad_token_id,
            add_bos=add_bos,
            add_eos=add_eos,
            chat_template=chat_template,
            normalizer_steps=normalizer_steps,
        )
        self.merge_ranks: dict[tuple[str, str], int] = _parse_merges(merges)
        self.add_dummy_prefix = bool(add_dummy_prefix)
        self.byte_fallback = bool(byte_fallback)
        self._pre_rules: tuple[PreTokRule, ...] = tuple(pretokenize_rules or ())

        self.scores: dict[int, float] = {}
        if isinstance(scores, Mapping):
            self.scores = {int(k): float(v) for k, v in scores.items()}
        elif scores is not None:
            self.scores = {idx: float(val) for idx, val in enumerate(scores)}

        # Index <0xXX> byte fallback tokens in both directions.
        self._byte_to_id: dict[int, int] = {}
        self._id_to_byte: dict[int, int] = {}
        for tok, tid in self.vocab.items():
            m = _BYTE_TOKEN_RE.match(tok)
            if m:
                bval = int(m.group(1), 16)
                self._byte_to_id.setdefault(bval, tid)
                self._id_to_byte[tid] = bval

    def _merge_by_scores(self, symbols: list[str]) -> list[str]:
        """Merge adjacent symbols by highest combined-token score (SentencePiece SPM priority)."""
        if len(symbols) <= 1 or not self.scores:
            return symbols
        word = list(symbols)
        vocab = self.vocab
        scores = self.scores
        specials = self.special_ids_set
        byte_ids = self._id_to_byte
        while len(word) > 1:
            best_score: float | None = None
            best_idx = -1
            for i in range(len(word) - 1):
                cand = word[i] + word[i + 1]
                tid = vocab.get(cand)
                if tid is None or tid in specials or tid in byte_ids:
                    continue
                sc = scores.get(tid, -1e9)
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_idx = i
            if best_idx < 0:
                break
            word[best_idx : best_idx + 2] = [word[best_idx] + word[best_idx + 1]]
        return word

    def _encode_normal(self, text: str, *, prepend_prefix: bool) -> list[int]:
        if not text:
            return []
        normalized = text.replace(" ", SP_SPACE)
        if prepend_prefix and self.add_dummy_prefix:
            normalized = SP_SPACE + normalized

        # Build initial symbol list; expand out-of-vocab characters via <0xXX> byte fallback.
        symbols: list[str] = []
        vocab = self.vocab
        specials = self.special_ids_set
        for ch in normalized:
            tid = vocab.get(ch)
            if tid is not None and tid not in specials:
                symbols.append(ch)
            elif self.byte_fallback and self._byte_to_id:
                for b in ch.encode("utf-8"):
                    btid = self._byte_to_id.get(b)
                    if btid is not None:
                        symbols.append(self.id_to_token[btid])
                    elif self.unk_token_id is not None:
                        symbols.append(self.id_to_token[self.unk_token_id])
                    else:
                        raise KeyError(f"Missing byte fallback token for 0x{b:02X}")
            elif self.unk_token_id is not None:
                symbols.append(self.id_to_token[self.unk_token_id])
            else:
                raise KeyError(f"Character not in SentencePiece vocab: {ch!r}")

        if self.merge_ranks:
            merged = _apply_bpe_ranks(symbols, self.merge_ranks)
        elif self.scores:
            merged = self._merge_by_scores(symbols)
        else:
            merged = symbols

        out: list[int] = []
        for sym in merged:
            tid = vocab.get(sym)
            if tid is not None:
                out.append(tid)
            elif self.byte_fallback and self._byte_to_id:
                for b in sym.encode("utf-8"):
                    out.append(self._byte_to_id[b])
            elif self.unk_token_id is not None:
                out.append(self.unk_token_id)
            else:
                raise KeyError(f"Merged symbol not in SentencePiece vocab: {sym!r}")
        return out

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        parse_special: bool = True,
    ) -> list[int]:
        out: list[int] = []
        if add_special_tokens and self.add_bos and self.bos_token_id is not None:
            out.append(self.bos_token_id)

        if text:
            for idx, (seg, atomic_id) in enumerate(self._split_atomic_segments(text, parse_special=parse_special)):
                if atomic_id is not None:
                    out.append(atomic_id)
                else:
                    norm_seg = self._normalize_text(seg)
                    if self._pre_rules:
                        for p_idx, piece in enumerate(apply_pretok_rules(norm_seg, self._pre_rules)):
                            out.extend(self._encode_normal(piece, prepend_prefix=(idx == 0 and p_idx == 0)))
                    else:
                        out.extend(self._encode_normal(norm_seg, prepend_prefix=(idx == 0)))

        if add_special_tokens and self.add_eos and self.eos_token_id is not None:
            out.append(self.eos_token_id)
        return out

    def decode(
        self,
        token_ids: Iterable[int],
        *,
        skip_special_tokens: bool = False,
        errors: str = "replace",
    ) -> str:
        out_parts: list[str] = []
        raw_buf = bytearray()
        stripped_prefix = False
        seen_any_output = False

        def flush_raw() -> None:
            if raw_buf:
                out_parts.append(raw_buf.decode("utf-8", errors=errors))
                raw_buf.clear()

        for tid in token_ids:
            if tid in self.special_ids_set:
                if skip_special_tokens:
                    continue
                flush_raw()
                out_parts.append(self.id_to_token[tid])
                seen_any_output = True
                continue
            if tid in self.added_ids_set:
                flush_raw()
                out_parts.append(self.id_to_token[tid])
                seen_any_output = True
                continue
            bval = self._id_to_byte.get(tid)
            if bval is not None:
                raw_buf.append(bval)
                seen_any_output = True
                continue
            flush_raw()
            piece = self.id_to_token.get(tid)
            if piece is None:
                raise KeyError(f"Unknown token id: {tid}")
            rendered = piece.replace(SP_SPACE, " ")
            if not seen_any_output and not stripped_prefix and self.add_dummy_prefix and rendered.startswith(" "):
                rendered = rendered[1:]
                stripped_prefix = True
            out_parts.append(rendered)
            seen_any_output = True

        flush_raw()
        return "".join(out_parts)
