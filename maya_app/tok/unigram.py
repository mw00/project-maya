# SPDX-License-Identifier: MIT
"""Clean-room Unigram Language Model tokenizer using Viterbi dynamic programming.

Finds the maximum log-probability segmentation over vocabulary pieces with `▁` space
normalization, optional `<0xXX>` UTF-8 byte fallback, and exact special-token splitting.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable, Mapping, Sequence

from .bpe import BaseTokenizer, PreTokRule, SP_SPACE, apply_pretok_rules, split_with_special_tokens

_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


class UnigramTokenizer(BaseTokenizer):
    """SentencePiece / HuggingFace Unigram Viterbi DP tokenizer."""

    def __init__(
        self,
        pieces: Sequence[tuple[str, float]] | Mapping[str, float],
        *,
        special_tokens: Mapping[str, int] | None = None,
        added_tokens: Mapping[str, int] | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        unk_token_id: int = 0,
        pad_token_id: int | None = None,
        add_bos: bool = False,
        add_eos: bool = False,
        add_dummy_prefix: bool = True,
        byte_fallback: bool = True,
        unk_penalty: float = -10.0,
        pretokenize_rules: Sequence[PreTokRule] | None = None,
        chat_template: str | None = None,
        normalizer_steps: Sequence[tuple[str, Any]] = (),
    ) -> None:
        if isinstance(pieces, Mapping):
            items = [(str(k), float(v)) for k, v in pieces.items()]
        else:
            items = [(str(tok), float(sc)) for tok, sc in pieces]

        vocab: dict[str, int] = {}
        score_by_id: dict[int, float] = {}
        for idx, (tok, sc) in enumerate(items):
            vocab[tok] = idx
            score_by_id[idx] = sc

        for tok, tid in (added_tokens or {}).items():
            if tok and (special_tokens is None or tok not in special_tokens):
                score_by_id.setdefault(int(tid), 0.0)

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
        self.scores: dict[int, float] = score_by_id
        self._pre_rules: tuple[PreTokRule, ...] = tuple(pretokenize_rules or ())
        self.add_dummy_prefix = bool(add_dummy_prefix)
        self.byte_fallback = bool(byte_fallback)
        self.unk_penalty = float(unk_penalty)

        # Index byte fallback tokens (<0x00>..<0xFF>).
        self._byte_to_id: dict[int, int] = {}
        self._id_to_byte: dict[int, int] = {}
        for tok, tid in self.vocab.items():
            m = _BYTE_TOKEN_RE.match(tok)
            if m:
                bval = int(m.group(1), 16)
                self._byte_to_id.setdefault(bval, tid)
                self._id_to_byte[tid] = bval

        # Build normal piece lookup table (excluding special/byte/unk tokens).
        self._piece_table: dict[str, tuple[int, float]] = {}
        self._max_piece_len = 0
        normal_scores: list[float] = []
        for idx, (tok, sc) in enumerate(items):
            if not tok or idx in self.special_ids_set or idx in self._id_to_byte or idx == self.unk_token_id:
                continue
            prev = self._piece_table.get(tok)
            if prev is None or sc > prev[1]:
                self._piece_table[tok] = (idx, sc)
                if len(tok) > self._max_piece_len:
                    self._max_piece_len = len(tok)
                normal_scores.append(sc)

        min_score = min(normal_scores) if normal_scores else -10.0
        self._unk_step_score = min_score + self.unk_penalty

    def viterbi_segment(self, normalized: str) -> tuple[list[int], float]:
        """Run Viterbi DP over a normalized string and return (token_ids, total_log_prob)."""
        n = len(normalized)
        if n == 0:
            return [], 0.0

        neg_inf = -math.inf
        best_score = [neg_inf] * (n + 1)
        best_score[0] = 0.0
        # backptr[j] = (prev_i, token_id_or_minus_one_for_fallback)
        backptr: list[tuple[int, int]] = [(-1, -1)] * (n + 1)

        table = self._piece_table
        max_len = self._max_piece_len
        unk_step_score = self._unk_step_score

        for i in range(n):
            base = best_score[i]
            if base == neg_inf:
                continue
            matched_single = False
            limit = min(max_len, n - i)
            for length in range(1, limit + 1):
                entry = table.get(normalized[i : i + length])
                if entry is not None:
                    tid, sc = entry
                    cand = base + sc
                    j = i + length
                    if cand > best_score[j]:
                        best_score[j] = cand
                        backptr[j] = (i, tid)
                    if length == 1:
                        matched_single = True
            if not matched_single:
                cand = base + unk_step_score
                j = i + 1
                if cand > best_score[j]:
                    best_score[j] = cand
                    backptr[j] = (i, -1)

        # Backtrack optimal path.
        rev_spans: list[tuple[int, int, int]] = []
        pos = n
        while pos > 0:
            prev_i, tid = backptr[pos]
            if prev_i < 0:
                raise RuntimeError("Viterbi DP failed to reach start of sequence")
            rev_spans.append((prev_i, pos, tid))
            pos = prev_i
        rev_spans.reverse()

        out: list[int] = []
        for start, end, tid in rev_spans:
            if tid >= 0:
                out.append(tid)
                continue
            sub = normalized[start:end]
            if self.byte_fallback and self._byte_to_id:
                encoded = sub.encode("utf-8")
                if all(b in self._byte_to_id for b in encoded):
                    for b in encoded:
                        out.append(self._byte_to_id[b])
                    continue
            if self.unk_token_id is not None:
                out.append(self.unk_token_id)
            else:
                raise KeyError(f"Unigram unknown piece with no fallback: {sub!r}")

        return out, best_score[n]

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
                    pieces = apply_pretok_rules(norm_seg, self._pre_rules) if self._pre_rules else [norm_seg]
                    for p_idx, piece in enumerate(pieces):
                        norm = piece.replace(" ", SP_SPACE)
                        if idx == 0 and p_idx == 0 and self.add_dummy_prefix:
                            norm = SP_SPACE + norm
                        ids, _ = self.viterbi_segment(norm)
                        out.extend(ids)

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
