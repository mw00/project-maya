# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests for clean-room maya_app.tok and maya_app.chat (Task H15).

Covers:
- Byte-level BPE (GPT-2 byte mapping, merge ranks, special tokens, multi-byte UTF-8 round-trip)
- SentencePiece BPE (`▁` space marker, `<0xXX>` byte fallback, merge-rank & score-guided BPE)
- Unigram Viterbi DP tokenizer (provable Viterbi optimality, byte fallback, round-trip)
- GGUF v2/v3 metadata reader/writer and HuggingFace tokenizer.json loader with token-for-token parity
- Jinja2 + pure-Python fallback chat template renderer (`tojson`, `strftime_now`, `raise_exception`)
- Golden render and streaming parse parity across all 6 in-scope dialects:
  qwen4moe, ik2, nemochonk (#1989, #1993, #2235), glm53, ds4, hy4
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maya_app.chat import (  # noqa: E402
    ALL_DIALECTS,
    HAS_JINJA2,
    ChatTemplateRenderer,
    DS4Dialect,
    GLM53Dialect,
    Hy4Dialect,
    IK2Dialect,
    NemoChonkDialect,
    Qwen4MoEDialect,
    TemplateRenderError,
    ToolCall,
    detect_dialect,
    get_dialect,
    list_dialects,
)
from maya_app.tok import (  # noqa: E402
    ByteLevelBPETokenizer,
    GGUFError,
    GGUFValueType,
    SentencePieceBPETokenizer,
    TokenType,
    UnigramTokenizer,
    bytes_to_unicode,
    from_gguf,
    from_hf_json,
    load_tokenizer,
    read_gguf_metadata,
    split_with_special_tokens,
    unicode_to_bytes,
    write_gguf_metadata,
)

HY4_FIXTURE_TPL = ROOT / "serve" / "fixtures" / "hy4_flash" / "chat_template.jinja"
NC_TPL = ROOT / "tools" / "nemochonk" / "chat_template.jinja"
QWEN4_TPL = ROOT / "serve" / "chat_template.jinja"
IK2_TPL = ROOT / "tools" / "ik2" / "chat_template.jinja"
GLM53_TPL = ROOT / "serve" / "glm5_chat_template.jinja"
DS4_TPL = ROOT / "tools" / "ds4" / "chat_template.jinja"


def _build_full_byte_bpe_vocab(
    extra_merges: list[str],
    specials: list[str],
) -> tuple[dict[str, int], list[str], dict[str, int]]:
    """Build a complete 256-byte GPT-2 BPE vocab plus merged pieces and special tokens."""
    b2u = bytes_to_unicode()
    vocab: dict[str, int] = {}
    for b in range(256):
        vocab[b2u[b]] = b
    next_id = 256
    for merge in extra_merges:
        a, b = merge.split(" ")
        piece = a + b
        if piece not in vocab:
            vocab[piece] = next_id
            next_id += 1
    special_map: dict[str, int] = {}
    for sp in specials:
        vocab[sp] = next_id
        special_map[sp] = next_id
        next_id += 1
    return vocab, extra_merges, special_map


def _build_sp_bpe_vocab(
    base_chars: str,
    extra_pieces: list[str],
    specials: list[str],
) -> tuple[dict[str, int], dict[str, int]]:
    """Build a SentencePiece BPE vocab with <unk>, specials, all 256 <0xXX> byte tokens, and pieces."""
    vocab: dict[str, int] = {"<unk>": 0}
    special_map: dict[str, int] = {}
    next_id = 1
    for sp in specials:
        vocab[sp] = next_id
        special_map[sp] = next_id
        next_id += 1
    for b in range(256):
        vocab[f"<0x{b:02X}>"] = next_id
        next_id += 1
    for ch in "\u2581" + base_chars:
        if ch not in vocab:
            vocab[ch] = next_id
            next_id += 1
    for piece in extra_pieces:
        if piece not in vocab:
            vocab[piece] = next_id
            next_id += 1
    return vocab, special_map


class TestByteLevelBPE(unittest.TestCase):
    def setUp(self) -> None:
        self.merges = [
            "h e",
            "l l",
            "he ll",
            "hell o",
            "Ġ w",
            "o r",
            "l d",
            "Ġw or",
            "Ġwor ld",
            "t h",
            "th e",
        ]
        self.specials = ["<s>", "</s>", "<|im_start|>", "<|im_end|>", "<|im_start|>system"]
        self.vocab, _, self.special_map = _build_full_byte_bpe_vocab(self.merges, self.specials)
        self.tok = ByteLevelBPETokenizer(
            self.vocab,
            self.merges,
            special_tokens=self.special_map,
            bos_token_id=self.special_map["<s>"],
            eos_token_id=self.special_map["</s>"],
            add_bos=True,
            add_eos=True,
        )

    def test_gpt2_byte_bijection(self) -> None:
        b2u = bytes_to_unicode()
        u2b = unicode_to_bytes()
        self.assertEqual(len(b2u), 256)
        self.assertEqual(len(u2b), 256)
        self.assertEqual(b2u[0x20], "\u0120")  # Ġ
        self.assertEqual(b2u[0x0A], "\u010A")  # Ċ
        for b in range(256):
            self.assertEqual(u2b[b2u[b]], b)

    def test_merge_rank_exact_ids(self) -> None:
        ids = self.tok.encode("hello world")
        self.assertEqual(ids, [self.vocab["hello"], self.vocab["\u0120world"]])
        self.assertEqual(self.tok.decode(ids), "hello world")

    def test_roundtrip_utf8_multibyte_and_whitespace(self) -> None:
        samples = [
            "",
            "hello world!",
            "  leading and trailing spaces  ",
            "line1\nline2\r\n\ttabbed",
            "café naïve résumé \u2014 π ≈ 3.14",
            "你好世界，欢迎使用 Maya！",
            "Привет мир 🚀🧪🎉",
            "mix: [THINK]hello[/THINK] {\"k\": \"v\\n1\"} _under_score_ 12345",
        ]
        for text in samples:
            with self.subTest(text=text):
                ids = self.tok.encode(text)
                self.assertEqual(self.tok.decode(ids), text)

    def test_special_token_splitting_longest_match_and_literal_mode(self) -> None:
        text = "<|im_start|>system\nhello<|im_end|>"
        ids = self.tok.encode(text, parse_special=True)
        # Longest-match-first picks "<|im_start|>system" over "<|im_start|>".
        self.assertEqual(ids[0], self.special_map["<|im_start|>system"])
        self.assertEqual(ids[-1], self.special_map["<|im_end|>"])
        self.assertEqual(self.tok.decode(ids), text)
        self.assertEqual(self.tok.decode(ids, skip_special_tokens=True), "\nhello")

        # Literal mode (parse_special=False) encodes special strings as ordinary bytes.
        lit_ids = self.tok.encode(text, parse_special=False)
        self.assertNotIn(self.special_map["<|im_start|>system"], lit_ids)
        self.assertNotIn(self.special_map["<|im_end|>"], lit_ids)
        self.assertEqual(self.tok.decode(lit_ids), text)

        # add_special_tokens wraps with BOS/EOS.
        wrapped = self.tok.encode("hello", add_special_tokens=True)
        self.assertEqual(wrapped[0], self.special_map["<s>"])
        self.assertEqual(wrapped[-1], self.special_map["</s>"])
        self.assertEqual(self.tok.decode(wrapped, skip_special_tokens=True), "hello")

    def test_split_with_special_tokens_helper(self) -> None:
        parts = split_with_special_tokens("a<|im_start|>b<|im_start|>systemc", self.special_map)
        self.assertEqual(
            parts,
            [
                ("a", False),
                ("<|im_start|>", True),
                ("b", False),
                ("<|im_start|>system", True),
                ("c", False),
            ],
        )


class TestSentencePieceBPE(unittest.TestCase):
    def setUp(self) -> None:
        self.merges = [
            "\u2581 h",
            "\u2581h e",
            "\u2581he l",
            "\u2581hel l",
            "\u2581hell o",
            "\u2581 w",
            "\u2581w o",
            "\u2581wo r",
            "\u2581wor l",
            "\u2581worl d",
        ]
        extra_pieces = [
            "\u2581h",
            "\u2581he",
            "\u2581hel",
            "\u2581hell",
            "\u2581hello",
            "\u2581w",
            "\u2581wo",
            "\u2581wor",
            "\u2581worl",
            "\u2581world",
        ]
        self.specials = ["<s>", "</s>", "[INST]", "[/INST]"]
        self.vocab, self.special_map = _build_sp_bpe_vocab(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?:-_/\n",
            extra_pieces,
            self.specials,
        )
        self.tok = SentencePieceBPETokenizer(
            self.vocab,
            self.merges,
            special_tokens=self.special_map,
            bos_token_id=self.special_map["<s>"],
            eos_token_id=self.special_map["</s>"],
            unk_token_id=0,
            add_dummy_prefix=True,
            byte_fallback=True,
        )

    def test_metaspace_merge_and_byte_fallback_roundtrip(self) -> None:
        ids = self.tok.encode("hello world")
        self.assertEqual(ids, [self.vocab["\u2581hello"], self.vocab["\u2581world"]])
        self.assertEqual(self.tok.decode(ids), "hello world")

        # Out-of-vocab multi-byte UTF-8 characters go through <0xXX> byte fallback and round-trip cleanly.
        for text in (
            "hello 世界!",
            " leading space",
            "café 🚀 test",
            "[INST]hello こんにちは[/INST]",
            "quote [INST] literally",
        ):
            with self.subTest(text=text):
                parse_sp = text.startswith("[INST]")
                enc = self.tok.encode(text, parse_special=parse_sp)
                self.assertEqual(self.tok.decode(enc), text)

        # Verify byte tokens were actually used for CJK characters.
        cjk_ids = self.tok.encode("世")
        utf8_bytes = "世".encode("utf-8")
        expected_byte_ids = [self.vocab[f"<0x{b:02X}>"] for b in utf8_bytes]
        self.assertEqual(cjk_ids[1:], expected_byte_ids)

    def test_score_guided_sp_bpe(self) -> None:
        # Without explicit merges, SentencePiece BPE merges pairs by highest combined-token score.
        vocab, specials = _build_sp_bpe_vocab("abcd", ["\u2581a", "\u2581ab", "bc", "cd", "\u2581abcd"], ["<s>"])
        scores = {tid: -10.0 for tid in vocab.values()}
        scores[vocab["\u2581a"]] = -1.0
        scores[vocab["\u2581ab"]] = -0.5
        scores[vocab["cd"]] = -0.2  # merged first
        scores[vocab["\u2581abcd"]] = -0.1  # then merged into single token!
        tok = SentencePieceBPETokenizer(vocab, merges=(), scores=scores, special_tokens=specials, unk_token_id=0)
        ids = tok.encode("abcd")
        self.assertEqual(ids, [vocab["\u2581abcd"]])
        self.assertEqual(tok.decode(ids), "abcd")


class TestUnigramViterbi(unittest.TestCase):
    def test_viterbi_optimality_beats_greedy(self) -> None:
        # Crafted vocabulary where greedy longest-match chooses ["▁abc", "d"] (-10.0 + -1.0 = -11.0),
        # whereas Viterbi DP finds the globally optimal ["▁ab", "cd"] (-1.0 + -1.0 = -2.0).
        pieces: list[tuple[str, float]] = [
            ("<unk>", 0.0),
            ("<s>", 0.0),
            ("</s>", 0.0),
            ("\u2581", -5.0),
            ("a", -5.0),
            ("b", -5.0),
            ("c", -5.0),
            ("d", -1.0),
            ("\u2581ab", -1.0),
            ("cd", -1.0),
            ("\u2581abc", -10.0),
        ]
        # Add byte fallback tokens <0x00>..<0xFF>
        for b in range(256):
            pieces.append((f"<0x{b:02X}>", -20.0))

        tok = UnigramTokenizer(
            pieces,
            special_tokens={"<s>": 1, "</s>": 2},
            bos_token_id=1,
            eos_token_id=2,
            unk_token_id=0,
            add_dummy_prefix=True,
            byte_fallback=True,
        )
        ids, score = tok.viterbi_segment("\u2581abcd")
        self.assertEqual([tok.id_to_piece(i) for i in ids], ["\u2581ab", "cd"])
        self.assertAlmostEqual(score, -2.0, places=6)
        self.assertEqual(tok.decode(tok.encode("abcd")), "abcd")

        # Multi-byte UTF-8 falls back cleanly via <0xXX> tokens and round-trips identically.
        for sample in ("abcd 🚀", "ab 你好 cd", "<s>abcd</s>"):
            with self.subTest(sample=sample):
                enc = tok.encode(sample, parse_special=True)
                self.assertEqual(tok.decode(enc), sample)


class TestGGUFAndHFLoaders(unittest.TestCase):
    def test_gguf_v3_and_v2_roundtrip_and_token_parity_bpe(self) -> None:
        merges = ["h e", "l l", "he ll", "hell o", "\u0120 w", "o r", "l d", "\u0120w or", "\u0120wor ld"]
        specials = ["<s>", "</s>", "<|im_start|>", "<|im_end|>"]
        vocab, _, sp_map = _build_full_byte_bpe_vocab(merges, specials)
        tokens = [None] * len(vocab)
        for tok, tid in vocab.items():
            tokens[tid] = tok
        token_types = [
            int(TokenType.CONTROL) if tok in sp_map else int(TokenType.NORMAL)
            for tok in tokens
        ]
        tpl = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"

        kv = {
            "general.architecture": "qwen4moe",
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.tokens": (GGUFValueType.ARRAY, (GGUFValueType.STRING, tokens)),
            "tokenizer.ggml.merges": (GGUFValueType.ARRAY, (GGUFValueType.STRING, merges)),
            "tokenizer.ggml.token_type": (GGUFValueType.ARRAY, (GGUFValueType.INT32, token_types)),
            "tokenizer.ggml.bos_token_id": (GGUFValueType.UINT32, sp_map["<s>"]),
            "tokenizer.ggml.eos_token_id": (GGUFValueType.UINT32, sp_map["</s>"]),
            "tokenizer.ggml.add_bos_token": (GGUFValueType.BOOL, False),
            "tokenizer.chat_template": tpl,
        }

        direct = ByteLevelBPETokenizer(
            vocab,
            merges,
            special_tokens=sp_map,
            bos_token_id=sp_map["<s>"],
            eos_token_id=sp_map["</s>"],
            chat_template=tpl,
        )

        # Test both GGUF v3 (in-memory + file) and GGUF v2.
        for ver in (3, 2):
            raw = write_gguf_metadata(kv, version=ver)
            meta = read_gguf_metadata(raw)
            self.assertEqual(meta.version, ver)
            self.assertEqual(meta.kv["tokenizer.chat_template"], tpl)

            from_mem = from_gguf(raw)
            self.assertIsInstance(from_mem, ByteLevelBPETokenizer)
            self.assertEqual(from_mem.chat_template, tpl)
            self.assertEqual(from_mem.bos_token_id, sp_map["<s>"])
            self.assertEqual(from_mem.eos_token_id, sp_map["</s>"])

            for s in ("hello world", "<|im_start|>hello 你好 🚀<|im_end|>"):
                self.assertEqual(from_mem.encode(s), direct.encode(s))
                self.assertEqual(from_mem.decode(from_mem.encode(s)), s)

        # Also write to temp .gguf file and temp HF tokenizer.json + tokenizer_config.json and verify parity!
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            gguf_path = td_path / "mini.gguf"
            gguf_path.write_bytes(write_gguf_metadata(kv, version=3))
            tok_gguf = load_tokenizer(gguf_path)

            hf_json = {
                "version": "1.0",
                "added_tokens": [
                    {"id": tid, "content": sp, "special": True} for sp, tid in sp_map.items()
                ],
                "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False},
                "decoder": {"type": "ByteLevel"},
                "model": {
                    "type": "BPE",
                    "vocab": {k: v for k, v in vocab.items() if k not in sp_map},
                    "merges": [m.split(" ") for m in merges],  # HF v0.20+ pair-list format
                },
            }
            hf_cfg = {"bos_token": "<s>", "eos_token": "</s>", "chat_template": tpl}
            (td_path / "tokenizer.json").write_text(json.dumps(hf_json), encoding="utf-8")
            (td_path / "tokenizer_config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
            tok_hf = load_tokenizer(td_path)

            for s in ("hello world!", "<|im_start|>hello world 123\n你好<|im_end|>"):
                self.assertEqual(tok_gguf.encode(s), direct.encode(s))
                self.assertEqual(tok_hf.encode(s), direct.encode(s))
                self.assertEqual(tok_hf.decode(tok_hf.encode(s)), s)
            self.assertEqual(tok_hf.chat_template, tpl)

    def test_gguf_and_hf_parity_sentencepiece_and_unigram(self) -> None:
        # 1. SentencePiece BPE GGUF + HF parity
        merges = ["\u2581 h", "\u2581h i"]
        vocab, sp_map = _build_sp_bpe_vocab("hi!", ["\u2581h", "\u2581hi"], ["<s>", "</s>"])
        tokens = [None] * len(vocab)
        for k, v in vocab.items():
            tokens[v] = k
        token_types = [
            int(TokenType.CONTROL)
            if t in sp_map
            else int(TokenType.BYTE)
            if t.startswith("<0x")
            else int(TokenType.UNKNOWN)
            if t == "<unk>"
            else int(TokenType.NORMAL)
            for t in tokens
        ]
        sp_gguf_bytes = write_gguf_metadata(
            {
                "tokenizer.ggml.model": "llama",
                "tokenizer.ggml.tokens": (GGUFValueType.ARRAY, (GGUFValueType.STRING, tokens)),
                "tokenizer.ggml.merges": (GGUFValueType.ARRAY, (GGUFValueType.STRING, merges)),
                "tokenizer.ggml.token_type": (GGUFValueType.ARRAY, (GGUFValueType.INT32, token_types)),
                "tokenizer.ggml.bos_token_id": (GGUFValueType.UINT32, sp_map["<s>"]),
                "tokenizer.ggml.eos_token_id": (GGUFValueType.UINT32, sp_map["</s>"]),
                "tokenizer.ggml.unknown_token_id": (GGUFValueType.UINT32, 0),
                "tokenizer.ggml.add_space_prefix": (GGUFValueType.BOOL, True),
            }
        )
        tok_sp_gguf = from_gguf(sp_gguf_bytes)
        self.assertIsInstance(tok_sp_gguf, SentencePieceBPETokenizer)
        tok_sp_hf = from_hf_json(
            {
                "added_tokens": [{"id": tid, "content": s, "special": True} for s, tid in sp_map.items()],
                "pre_tokenizer": {"type": "Metaspace", "add_prefix_space": True},
                "model": {"type": "BPE", "vocab": vocab, "merges": merges, "byte_fallback": True, "unk_token": "<unk>"},
            }
        )
        for sample in ("hi!", "hi 世界"):
            self.assertEqual(tok_sp_gguf.encode(sample), tok_sp_hf.encode(sample))
            self.assertEqual(tok_sp_gguf.decode(tok_sp_gguf.encode(sample)), sample)

        # 2. Unigram GGUF + HF parity
        uni_pieces = [("<unk>", 0.0), ("<s>", 0.0), ("</s>", 0.0), ("\u2581", -5.0), ("a", -4.0), ("b", -4.0), ("\u2581ab", -0.5)]
        for b in range(256):
            uni_pieces.append((f"<0x{b:02X}>", -20.0))
        uni_tokens = [p for p, _ in uni_pieces]
        uni_scores = [s for _, s in uni_pieces]
        uni_types = [
            int(TokenType.UNKNOWN) if t == "<unk>" else int(TokenType.CONTROL) if t in ("<s>", "</s>") else int(TokenType.NORMAL)
            for t in uni_tokens
        ]
        uni_gguf_bytes = write_gguf_metadata(
            {
                "tokenizer.ggml.model": "t5",
                "tokenizer.ggml.tokens": (GGUFValueType.ARRAY, (GGUFValueType.STRING, uni_tokens)),
                "tokenizer.ggml.scores": (GGUFValueType.ARRAY, (GGUFValueType.FLOAT32, uni_scores)),
                "tokenizer.ggml.token_type": (GGUFValueType.ARRAY, (GGUFValueType.INT32, uni_types)),
                "tokenizer.ggml.bos_token_id": (GGUFValueType.UINT32, 1),
                "tokenizer.ggml.eos_token_id": (GGUFValueType.UINT32, 2),
                "tokenizer.ggml.unknown_token_id": (GGUFValueType.UINT32, 0),
            }
        )
        tok_uni_gguf = from_gguf(uni_gguf_bytes)
        self.assertIsInstance(tok_uni_gguf, UnigramTokenizer)
        tok_uni_hf = from_hf_json(
            {
                "added_tokens": [{"id": 1, "content": "<s>", "special": True}, {"id": 2, "content": "</s>", "special": True}],
                "pre_tokenizer": {"type": "Metaspace", "add_prefix_space": True},
                "model": {"type": "Unigram", "unk_id": 0, "vocab": [[p, s] for p, s in uni_pieces]},
            }
        )
        for sample in ("ab", "ab 🚀", "<s>ab</s>"):
            self.assertEqual(tok_uni_gguf.encode(sample), tok_uni_hf.encode(sample))
            self.assertEqual(tok_uni_gguf.decode(tok_uni_gguf.encode(sample)), sample)

    def test_gguf_malformed_raises(self) -> None:
        with self.assertRaises(GGUFError):
            read_gguf_metadata(b"NOTG")
        with self.assertRaises(GGUFError):
            read_gguf_metadata(b"GGUF\x03\x00\x00\x00")


class TestRendererAndFallback(unittest.TestCase):
    def test_jinja2_and_pure_python_fallback_parity(self) -> None:
        tpl = (
            "{#- Header comment -#}"
            "Date={{ strftime_now('%Y-%m-%d') }}\n"
            "{% for m in messages %}"
            "[{{ loop.index }}/{{ loop.length }}:{{ m.role | upper }}]"
            "{% if m.content is string %}{{ m.content | trim }}{% else %}{{ m.content | tojson }}{% endif %}{{ '\n' }}"
            "{% endfor %}"
            "{% generation %}{% if add_generation_prompt %}<ASST>{% endif %}{% endgeneration %}"
        )
        msgs = [
            {"role": "system", "content": " Be helpful. "},
            {"role": "user", "content": {"k": "你好", "n": 7}},
        ]
        fixed_clock = lambda: datetime.datetime(2026, 12, 26, 10, 30, 0)
        fb = ChatTemplateRenderer(tpl, force_fallback=True, clock=fixed_clock)
        out_fb = fb.render(msgs, add_generation_prompt=True)
        expected = 'Date=2026-12-26\n[1/2:SYSTEM]Be helpful.\n[2/2:USER]{"k": "你好", "n": 7}\n<ASST>'
        self.assertEqual(out_fb, expected)

        if HAS_JINJA2:
            j2 = ChatTemplateRenderer(tpl, force_fallback=False, clock=fixed_clock)
            self.assertTrue(j2.using_jinja2)
            self.assertEqual(j2.render(msgs, add_generation_prompt=True), expected)

        # Also verify trim_blocks parity (newline directly after block tag is trimmed in both).
        trim_tpl = "{% for m in messages %}{{ m.role }}{% if true %}!{% endif %}\n{% endfor %}"
        trim_fb = ChatTemplateRenderer(trim_tpl, force_fallback=True).render(msgs)
        self.assertEqual(trim_fb, "system!user!")
        if HAS_JINJA2:
            self.assertEqual(ChatTemplateRenderer(trim_tpl, force_fallback=False).render(msgs), trim_fb)

    def test_all_six_dialects_fallback_matches_jinja2(self) -> None:
        if not HAS_JINJA2:
            self.skipTest("jinja2 not installed")
        msgs = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "reasoning_content": "Think", "content": "Hi there!"},
            {"role": "user", "content": "Follow-up"},
        ]
        for name in list_dialects():
            with self.subTest(dialect=name):
                d = get_dialect(name)
                out_j2 = d.render(msgs, force_fallback=False)
                out_fb = d.render(msgs, force_fallback=True)
                self.assertEqual(out_fb, out_j2)

    def test_raise_exception_in_both_backends(self) -> None:
        tpl = "{% if not messages %}{{ raise_exception('empty convo') }}{% endif %}"
        for fb in (False, True):
            with self.subTest(force_fallback=fb):
                r = ChatTemplateRenderer(tpl, force_fallback=fb)
                with self.assertRaises(TemplateRenderError) as ctx:
                    r.render([])
                self.assertIn("empty convo", str(ctx.exception))


class TestDialectRegistryAndDetection(unittest.TestCase):
    def test_all_six_dialects_registered_and_detected(self) -> None:
        self.assertEqual(set(list_dialects()), {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"})
        self.assertEqual(len(ALL_DIALECTS), 6)

        for alias, expected_cls in (
            ("qwen4moe", Qwen4MoEDialect),
            ("qwen4", Qwen4MoEDialect),
            ("ik2", IK2Dialect),
            ("inkling2", IK2Dialect),
            ("nemochonk", NemoChonkDialect),
            ("nc", NemoChonkDialect),
            ("glm53", GLM53Dialect),
            ("glm-5.3", GLM53Dialect),
            ("ds4", DS4Dialect),
            ("deepseek-v4.1", DS4Dialect),
            ("hy4", Hy4Dialect),
            ("hy4.1-flash", Hy4Dialect),
        ):
            self.assertIsInstance(get_dialect(alias), expected_cls)

        # Auto-detect from the real repository Jinja templates!
        for path, expected_name in (
            (QWEN4_TPL, "qwen4moe"),
            (IK2_TPL, "ik2"),
            (NC_TPL, "nemochonk"),
            (GLM53_TPL, "glm53"),
            (DS4_TPL, "ds4"),
            (HY4_FIXTURE_TPL, "hy4"),
        ):
            if path.is_file():
                d = detect_dialect(template_source=path.read_text(encoding="utf-8"))
                self.assertEqual(d.name, expected_name, str(path))


class TestNemoChonkDialect(unittest.TestCase):
    def setUp(self) -> None:
        self.dialect = NemoChonkDialect()
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]

    def test_golden_render_builtin_and_real_template_parity(self) -> None:
        msgs = [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "reasoning_content": "Need weather tool.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "22C sunny"},
            {"role": "user", "content": "Summarize"},
        ]
        out_builtin = self.dialect.render(
            msgs,
            tools=self.tools,
            reasoning_effort="low",
            response_format={"type": "json_object"},
        )
        self.assertTrue(out_builtin.startswith("<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"))
        self.assertIn(
            '[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, '
            '"reasoning_effort": "low"}[/MODEL_SETTINGS]',
            out_builtin,
        )
        self.assertIn(
            '[THINK]Need weather tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>',
            out_builtin,
        )
        self.assertIn("[TOOL_RESULTS]22C sunny[/TOOL_RESULTS][INST]Summarize[/INST]", out_builtin)

        # Also verify pure-Python fallback matches Jinja2 on the built-in template!
        out_fb = self.dialect.render(
            msgs,
            tools=self.tools,
            reasoning_effort="low",
            response_format={"type": "json_object"},
            force_fallback=True,
        )
        self.assertEqual(out_fb, out_builtin)

        # Verify against real tools/nemochonk/chat_template.jinja if present.
        if HAS_JINJA2 and NC_TPL.is_file():
            out_real = self.dialect.render(
                msgs,
                tools=self.tools,
                reasoning_effort="low",
                response_format={"type": "json_object"},
                template_source=NC_TPL.read_text(encoding="utf-8"),
            )
            self.assertEqual(out_real, out_builtin)

    def test_1989_maya_nc_think_off_mode(self) -> None:
        msgs = [{"role": "user", "content": "Return JSON {\"ok\": true}"}]
        old = os.environ.pop("MAYA_NC_THINK_OFF", None)
        try:
            # Unset: prompt does NOT end in [THINK][/THINK]
            out_unset = self.dialect.render(msgs, enable_thinking=False)
            self.assertIn('"reasoning_effort": "low"', out_unset)
            self.assertFalse(out_unset.endswith("[THINK][/THINK]"))

            # Enabled via env var: enable_thinking=False and reasoning_effort="none" append [THINK][/THINK]
            os.environ["MAYA_NC_THINK_OFF"] = "1"
            out_off_1 = self.dialect.render(msgs, enable_thinking=False)
            self.assertTrue(out_off_1.endswith("[/INST][THINK][/THINK]"))
            out_off_2 = self.dialect.render(msgs, reasoning_effort="none")
            self.assertTrue(out_off_2.endswith("[/INST][THINK][/THINK]"))

            # With thinking enabled (high/low): NOT appended
            out_high = self.dialect.render(msgs, reasoning_effort="high")
            self.assertFalse(out_high.endswith("[THINK][/THINK]"))
            out_low = self.dialect.render(msgs, reasoning_effort="low")
            self.assertFalse(out_low.endswith("[THINK][/THINK]"))

            # With tools present: NOT appended (tools can still think/call)
            out_tools = self.dialect.render(msgs, tools=self.tools, enable_thinking=False)
            self.assertFalse(out_tools.endswith("[THINK][/THINK]"))

            # With prefill active: NOT appended
            out_prefill = self.dialect.render(msgs, enable_thinking=False, prefill='{"ok":')
            self.assertTrue(out_prefill.endswith('{"ok":'))
            self.assertFalse("[THINK][/THINK]" in out_prefill)
        finally:
            if old is None:
                os.environ.pop("MAYA_NC_THINK_OFF", None)
            else:
                os.environ["MAYA_NC_THINK_OFF"] = old

    def test_1993_preserve_and_clear_thinking_history(self) -> None:
        # Multi-turn conversation with string [THINK], reasoning_content, multimodal thinking,
        # AND an active tool loop after the last user turn.
        msgs = [
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "reasoning_content": "old thought 1", "content": "Answer 1"},
            {"role": "user", "content": "Turn 2"},
            {"role": "assistant", "content": "[THINK]old inline thought 2[/THINK]Answer 2"},
            {"role": "user", "content": "Turn 3"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "old block thought 3"},
                    {"type": "text", "text": "Answer 3"},
                ],
            },
            {"role": "user", "content": "Turn 4"},
            {
                "role": "assistant",
                "reasoning_content": "current loop thought",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "Sunny"},
        ]

        # Default preserves all history thinking.
        kept = self.dialect.render(msgs, tools=self.tools)
        self.assertIn("[THINK]old thought 1[/THINK]Answer 1", kept)
        self.assertIn("[THINK]old inline thought 2[/THINK]Answer 2", kept)
        self.assertIn("[THINK]old block thought 3[/THINK]Answer 3", kept)
        self.assertIn("[THINK]current loop thought[/THINK]", kept)

        # preserve_thinking=False and clear_thinking=True strip prior turns but keep current tool loop!
        for kw in (
            {"preserve_thinking": False},
            {"clear_thinking": True},
            {"chat_template_kwargs": {"preserve_thinking": False}},
            {"chat_template_kwargs": {"clear_thinking": True}},
        ):
            with self.subTest(kw=kw):
                stripped = self.dialect.render(msgs, tools=self.tools, **kw)
                self.assertNotIn("old thought 1", stripped)
                self.assertNotIn("old inline thought 2", stripped)
                self.assertNotIn("old block thought 3", stripped)
                self.assertIn("Answer 1</s>", stripped)
                self.assertIn("Answer 2</s>", stripped)
                self.assertIn("Answer 3</s>", stripped)
                self.assertIn("[THINK]current loop thought[/THINK]", stripped)

    def test_2235_streamed_tool_calls_never_fabricates_empty_and_recovers_args(self) -> None:
        # 1. Valid multi-call + thinking + genuinely empty {} call + trailing text across all chunk sizes
        stream = (
            '[THINK]plan <tag>[/THINK]Result: '
            '[TOOL_CALLS]write_file[ARGS]{"path": "/tmp/a<b", "n": 42}'
            '[TOOL_CALLS]done[ARGS]{}tail'
        )
        for chunk in (1, 2, 3, 7, len(stream)):
            with self.subTest(case="valid", chunk=chunk):
                res = self.dialect.parse(stream, chunk_size=chunk)
                self.assertEqual(res.reasoning_content, "plan <tag>")
                self.assertEqual(res.content, "Result: tail")
                self.assertEqual(
                    [(c.name, c.arguments) for c in res.tool_calls],
                    [("write_file", {"path": "/tmp/a<b", "n": 42}), ("done", {})],
                )

        # 2. #2235: Truncated calls MUST NEVER fabricate silent empty {} tool_calls!
        truncated_streams = [
            '[TOOL_CALLS]run_cmd[ARGS]{"cmd":',
            '[TOOL_CALLS]run_cmd[ARGS]{"cmd"',
            '[TOOL_CALLS]run_cmd[ARGS]{',
            '[TOOL_CALLS]run_cmd[ARGS]',
            '[TOOL_CALLS]run_cmd',
            '[TOOL_CALLS]run_cmd[ARGS]{"cmd": ["unterminated',
        ]
        for trunc in truncated_streams:
            for chunk in (1, 4, len(trunc)):
                with self.subTest(trunc=trunc, chunk=chunk):
                    res = self.dialect.parse(trunc, chunk_size=chunk)
                    self.assertEqual(res.tool_calls, [], f"Fabricated tool call on truncated input: {trunc!r}")

        # 3. #2235: Literal newlines & tabs inside array/object string args decode cleanly!
        multiline = '[TOOL_CALLS]exec[ARGS]{"cmd": ["bash", "-c", "echo line1\necho line2\tok"]}'
        for chunk in (1, 3, 9, len(multiline)):
            with self.subTest(case="multiline_array", chunk=chunk):
                res = self.dialect.parse(multiline, chunk_size=chunk)
                self.assertEqual(
                    [(c.name, c.arguments) for c in res.tool_calls],
                    [("exec", {"cmd": ["bash", "-c", "echo line1\necho line2\tok"]})],
                )

        # 4. P1-05: Missing outer closing '}' MUST NOT dispatch truncated call; preserve as text and requeue only complete siblings!
        missing_eof = '[TOOL_CALLS]exec[ARGS]{"cmd": ["ls", "-la"]'
        for chunk in (1, 3, len(missing_eof)):
            with self.subTest(case="missing_brace_eof", chunk=chunk):
                res = self.dialect.parse(missing_eof, chunk_size=chunk)
                self.assertEqual(res.tool_calls, [])
                self.assertIn("exec", res.content)

        missing_before_next = '[TOOL_CALLS]first[ARGS]{"items": [1, 2][TOOL_CALLS]second[ARGS]{"x": 3}'
        for chunk in (1, 2, 5, len(missing_before_next)):
            with self.subTest(case="missing_brace_chained", chunk=chunk):
                res = self.dialect.parse(missing_before_next, chunk_size=chunk)
                self.assertEqual(
                    [(c.name, c.arguments) for c in res.tool_calls],
                    [("second", {"x": 3})],
                )
                self.assertIn("first", res.content)

        # 5. Primitive value at EOF with missing outer '}' preserved as text (never dispatched incomplete)
        prim_eof = '[TOOL_CALLS]calc[ARGS]{"n": 42'
        for chunk in (1, 4, len(prim_eof)):
            with self.subTest(case="prim_eof", chunk=chunk):
                res = self.dialect.parse(prim_eof, chunk_size=chunk)
                self.assertEqual(res.tool_calls, [])
                self.assertIn("calc", res.content)

        # 6. Malformed JSON recovers trailing text cleanly with zero fabricated calls
        bad = "[TOOL_CALLS]broken_fn[ARGS]{not valid json} trailing text"
        for chunk in (1, 5, len(bad)):
            with self.subTest(case="malformed", chunk=chunk):
                res = self.dialect.parse(bad, chunk_size=chunk)
                self.assertEqual(res.tool_calls, [])
                self.assertIn("trailing text", res.content)

        # 7. #2290: Malformed JSON argument in one [TOOL_CALLS] must preserve valid sibling calls
        sibling_stream = (
            "I will inspect the parser."
            '[TOOL_CALLS]run_commands[ARGS]{"commands": ["pwd", "description": "Inspect layout"]}'
            '[TOOL_CALLS]read_files[ARGS]{"files": [{"path": "src/a.py"}, {"path": "src/b.py"}]}'
            '[TOOL_CALLS]run_commands[ARGS]{"commands": ["git status"]}'
        )
        expected_siblings = [
            ("read_files", {"files": [{"path": "src/a.py"}, {"path": "src/b.py"}]}),
            ("run_commands", {"commands": ["git status"]}),
        ]
        for chunk in (1, 3, 17, len(sibling_stream)):
            with self.subTest(case="malformed_sibling_2290", chunk=chunk):
                res = self.dialect.parse(sibling_stream, chunk_size=chunk)
                self.assertEqual([(c.name, c.arguments) for c in res.tool_calls], expected_siblings)
                self.assertIn("I will inspect the parser.", res.content)
                self.assertIn("run_commands", res.content)
                self.assertNotIn("read_files", res.content)

        # A marker inside an unclosed quoted string is data, even at EOF.
        trunc_sibling = (
            '[TOOL_CALLS]run_commands[ARGS]{"commands": ["unterminated'
            '[TOOL_CALLS]read_files[ARGS]{"files": [{"path": "src/a.py"}]}'
        )
        for chunk in (1, 7, len(trunc_sibling)):
            with self.subTest(case="quoted_truncation", chunk=chunk):
                res = self.dialect.parse(trunc_sibling, chunk_size=chunk)
                self.assertFalse(res.tool_calls)
                self.assertIn("read_files", res.content)

        # Outside a quoted value a malformed container can yield to a real sibling.
        unquoted = trunc_sibling.replace('"unterminated', '1,')
        for chunk in (1, 7, len(unquoted)):
            with self.subTest(case="unquoted_truncation", chunk=chunk):
                res = self.dialect.parse(unquoted, chunk_size=chunk)
                self.assertEqual(
                    [(c.name, c.arguments) for c in res.tool_calls],
                    [("read_files", {"files": [{"path": "src/a.py"}]})],
                )

        # Literal "[TOOL_CALLS]" inside a valid JSON string stays intact
        quoted_marker = '[TOOL_CALLS]run_commands[ARGS]{"commands": ["echo [TOOL_CALLS]"]}'
        for chunk in (1, 5, len(quoted_marker)):
            with self.subTest(case="quoted_marker_2290", chunk=chunk):
                res = self.dialect.parse(quoted_marker, chunk_size=chunk)
                self.assertEqual(
                    [(c.name, c.arguments) for c in res.tool_calls],
                    [("run_commands", {"commands": ["echo [TOOL_CALLS]"]})],
                )


class TestHy4Dialect(unittest.TestCase):
    def setUp(self) -> None:
        self.dialect = Hy4Dialect()
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "The weather of a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                        "required": ["city"],
                    },
                },
            }
        ]

    def test_hy4_render_parity_with_fixture_template(self) -> None:
        tag = ":opensource"
        hy_start, hy_mid, hy_end = (f"<｜hy_{k}{tag}｜>" for k in ("start", "middle", "end"))
        ask = [{"role": "user", "content": "Weather in Paris?"}]

        # Check high / max (clamped to high) / no_think generation prompts
        for kw, want_eff, want_tail in (
            ({}, "high", f"{hy_start}assistant{hy_mid}<think{tag}>"),
            ({"reasoning_effort": "max"}, "high", f"{hy_start}assistant{hy_mid}<think{tag}>"),
            ({"enable_thinking": False}, "no_think", f"{hy_start}assistant{hy_mid}<think{tag}></think{tag}>"),
            ({"reasoning_effort": "none"}, "no_think", f"{hy_start}assistant{hy_mid}<think{tag}></think{tag}>"),
        ):
            with self.subTest(kw=kw):
                out = self.dialect.render(ask, **kw)
                self.assertIn(f"<｜reasoning_mode{tag}｜>reasoning_effort:{want_eff}{hy_end}", out)
                self.assertTrue(out.endswith(want_tail), out[-90:])
                # Verify against the actual serve/fixtures/hy4_flash/chat_template.jinja!
                if HAS_JINJA2 and HY4_FIXTURE_TPL.is_file():
                    fixture_out = self.dialect.render(
                        ask,
                        template_source=HY4_FIXTURE_TPL.read_text(encoding="utf-8"),
                        **kw,
                    )
                    self.assertEqual(out, fixture_out)

        # Tool loop + out-of-order tool responses reordered by preceding assistant tool_call IDs
        history = [
            {"role": "user", "content": "Check Paris and Tokyo"},
            {
                "role": "assistant",
                "reasoning_content": "Call both.",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}},
                    {"id": "c2", "function": {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 1}}},
                ],
            },
            # Intentionally reversed tool message order: c2 before c1
            {"role": "tool", "tool_call_id": "c2", "content": '{"temp": 18}'},
            {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'},
        ]
        out_tools = self.dialect.render(history, tools=self.tools)
        self.assertIn(f"<think{tag}>Call both.</think{tag}>", out_tools)
        self.assertIn(
            f"<tool_calls{tag}><tool_call{tag}>get_weather"
            f"<arg_key{tag}>city</arg_key{tag}><arg_value{tag}>Paris</arg_value{tag}>"
            f"<arg_key{tag}>days</arg_key{tag}><arg_value{tag}>2</arg_value{tag}>"
            f"</tool_call{tag}>",
            out_tools,
        )
        # Reordered: c1 (21) must precede c2 (18)
        p1 = out_tools.index('{"temp": 21}')
        p2 = out_tools.index('{"temp": 18}')
        self.assertLess(p1, p2)

        # Verify pure-Python fallback produces identical tool-loop output too!
        self.assertEqual(self.dialect.render(history, tools=self.tools, force_fallback=True), out_tools)

    def test_hy4_parse_suffixed_and_alias_forms_streaming(self) -> None:
        tag = ":opensource"
        suffixed = (
            f"Let's check.</think{tag}>Calling now."
            f"<tool_calls{tag}><tool_call{tag}>get_weather"
            f"<arg_key{tag}>city</arg_key{tag}><arg_value{tag}>Paris</arg_value{tag}>"
            f"<arg_key{tag}>days</arg_key{tag}><arg_value{tag}>2</arg_value{tag}>"
            f"</tool_call{tag}></tool_calls{tag}>"
        )
        unsuffixed = (
            "Let's check.</think>Calling now."
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
            "<arg_key>days</arg_key><arg_value>2</arg_value></tool_call>"
        )
        for text in (suffixed, unsuffixed):
            for chunk in (1, 3, 7, len(text)):
                with self.subTest(unsuffixed=(text == unsuffixed), chunk=chunk):
                    res = self.dialect.parse(text, thinking=True, tools=self.tools, chunk_size=chunk)
                    self.assertEqual(res.reasoning_content, "Let's check.")
                    self.assertEqual(res.content, "Calling now.")
                    self.assertEqual(
                        [(c.name, c.arguments) for c in res.tool_calls],
                        [("get_weather", {"city": "Paris", "days": 2})],
                    )


class TestRemainingFourDialects(unittest.TestCase):
    def setUp(self) -> None:
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search docs",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer"},
                            "tag": {"type": ["string", "null"]},
                        },
                    },
                },
            }
        ]

    def test_qwen4moe_render_and_parse(self) -> None:
        d = Qwen4MoEDialect()
        msgs = [
            {"role": "developer", "content": "Follow rules."},
            {"role": "user", "content": "Find Maya docs"},
            {
                "role": "assistant",
                "reasoning_content": "Search first.",
                "content": "",
                "tool_calls": [{"id": "q1", "function": {"name": "search", "arguments": '{"query": "maya", "limit": 5}'}}],
            },
            {"role": "tool", "tool_call_id": "q1", "content": "3 hits"},
            {"role": "user", "content": "Thanks"},
        ]
        out = d.render(msgs, tools=self.tools, preserve_thinking=False, reasoning_effort="low")
        self.assertIn("<|im_start|>system\nReasoning effort is set to low.", out)
        self.assertIn("Follow rules.<|im_end|>\n", out)
        self.assertNotIn("Search first.", out)  # stripped because preserve_thinking=False before last user
        self.assertIn("<tool_call>\n<function=search>\n<parameter=query>\nmaya\n</parameter>\n", out)
        self.assertIn("<tool_response>\n3 hits\n</tool_response>", out)
        self.assertTrue(out.endswith("<|im_start|>assistant\n<think>\n"))

        # Thinking off prompt
        out_off = d.render([{"role": "user", "content": "hi"}], enable_thinking=False)
        self.assertTrue(out_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

        # Streaming parse including <tool_call> closing unclosed <think>
        gen = (
            "Checking index.\n</think>\n\nSearching now.\n"
            "<tool_call>\n<function=search>\n"
            "<parameter=query>\n12345\n</parameter>\n"
            "<parameter=limit>\n5\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        for chunk in (1, 4, len(gen)):
            res = d.parse(gen, thinking=True, tools=self.tools, chunk_size=chunk)
            self.assertEqual(res.reasoning_content.strip(), "Checking index.")
            self.assertEqual(res.content.strip(), "Searching now.")
            # query is string by schema ("12345" stays str!), limit is int (5)!
            self.assertEqual(
                [(c.name, c.arguments) for c in res.tool_calls],
                [("search", {"query": "12345", "limit": 5})],
            )

    def test_ik2_render_and_parse(self) -> None:
        d = IK2Dialect()
        msgs = [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Find docs"},
            {
                "role": "assistant",
                "reasoning_content": "Plan search",
                "content": "",
                "tool_calls": [{"id": "ik1", "function": {"name": "search", "arguments": {"limit": 3, "query": "ik2"}}}],
            },
            {"role": "tool", "tool_call_id": "ik1", "content": "ok"},
        ]
        out = d.render(msgs, tools=self.tools, reasoning_effort="medium")
        self.assertIn("<|message_system|>tool_declare<|content_xml|>", out)
        self.assertIn("<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>", out)
        self.assertIn("<|message_model|><|content_thinking|>Plan search<|end_message|>", out)
        self.assertIn(
            '<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"limit":3,"query":"ik2"}}<|end_message|>',
            out,
        )
        self.assertIn("<|message_tool|>search<|content_text|>ok<|end_message|>", out)

        # Verify against real tools/ik2/chat_template.jinja!
        if HAS_JINJA2 and IK2_TPL.is_file():
            out_real = d.render(msgs, tools=self.tools, reasoning_effort="medium", template_source=IK2_TPL.read_text(encoding="utf-8"))
            self.assertEqual(out_real, out)

        gen = (
            "<|message_model|><|content_thinking|>Thinking hard<|end_message|>"
            "<|message_model|><|content_text|>Here you go<|end_message|>"
            '<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"query":"abc","limit":2}}<|end_message|>'
            "<|content_model_end_sampling|>"
        )
        for chunk in (1, 5, len(gen)):
            res = d.parse(gen, thinking=False, chunk_size=chunk)
            self.assertEqual(res.reasoning_content, "Thinking hard")
            self.assertEqual(res.content, "Here you go")
            self.assertEqual([(c.name, c.arguments) for c in res.tool_calls], [("search", {"query": "abc", "limit": 2})])

    def test_glm53_render_and_parse(self) -> None:
        d = GLM53Dialect()
        msgs = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "reasoning_content": "old glm thought", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ]
        out_keep = d.render(msgs, reasoning_effort="high", clear_thinking=False)
        self.assertTrue(out_keep.startswith("[gMASK]<sop><|system|>Reasoning Effort: High"))
        self.assertIn("<think>old glm thought</think>A1", out_keep)
        self.assertTrue(out_keep.endswith("<|assistant|><think>"))

        out_clear = d.render(msgs, reasoning_effort="low", clear_thinking=True)
        self.assertIn("Reasoning Effort: Low", out_clear)
        self.assertNotIn("old glm thought", out_clear)
        self.assertIn("<think></think>A1", out_clear)

        # String-union schema (`tag: ["string", "null"]`) keeps "123" as string!
        gen = (
            "Reasoning step</think>Answer."
            "<tool_call>search<arg_key>query</arg_key><arg_value>hi</arg_value>"
            "<arg_key>limit</arg_key><arg_value>10</arg_value>"
            "<arg_key>tag</arg_key><arg_value>123</arg_value></tool_call>"
        )
        for chunk in (1, 3, len(gen)):
            res = d.parse(gen, thinking=True, tools=self.tools, chunk_size=chunk)
            self.assertEqual(res.reasoning_content, "Reasoning step")
            self.assertEqual(res.content, "Answer.")
            self.assertEqual(
                [(c.name, c.arguments) for c in res.tool_calls],
                [("search", {"query": "hi", "limit": 10, "tag": "123"})],
            )

    def test_ds4_render_and_parse(self) -> None:
        d = DS4Dialect()
        msgs = [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Search it"},
            {
                "role": "assistant",
                "reasoning_content": "Need tool",
                "content": "Calling.",
                "tool_calls": [{"id": "d1", "function": {"name": "search", "arguments": {"query": "ds4", "limit": 4}}}],
            },
            {"role": "tool", "tool_call_id": "d1", "content": "Found 4"},
        ]
        out = d.render(msgs, tools=self.tools, reasoning_effort="max")
        self.assertTrue(out.startswith("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100"))
        self.assertIn('<｜DSML｜ invoke name="search">', out)
        self.assertIn('<｜DSML｜ parameter name="query" string="true">ds4</｜DSML｜ parameter>', out)
        self.assertIn('<｜DSML｜ parameter name="limit" string="false">4</｜DSML｜ parameter>', out)
        self.assertIn("<｜User｜><tool_result>Found 4</tool_result><｜Assistant｜><think>", out)

        gen = (
            "Deep thought</think>Done.\n"
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="search">\n'
            '<｜DSML｜ parameter name="query" string="true">42</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="limit" string="false">7</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls><｜end▁of▁sentence｜>"
        )
        for chunk in (1, 4, len(gen)):
            res = d.parse(gen, thinking=True, chunk_size=chunk)
            self.assertEqual(res.reasoning_content, "Deep thought")
            self.assertEqual(res.content.strip(), "Done.")
            self.assertEqual(
                [(c.name, c.arguments) for c in res.tool_calls],
                [("search", {"query": "42", "limit": 7})],
            )


if __name__ == "__main__":
    unittest.main()
