# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Unit tests for v2.0.5 tokenizer and vision registry compatibility fixes.

Covers:
- Clean-room 'joyai-llm' GGUF pre-tokenizer profile (3-stage Isolated splits via stdlib re)
- Clean-room 'tekken' and 'tekken-num3' GGUF pre-tokenizer profiles (right-aligned 3-digit
  number splitting + case-aware Unicode runs via stdlib re, zero 'regex' pip dependency)
- ByteLevelBPETokenizer ignore_merges whole-piece emission and BPE fallback
- core_registry.classify_file_role recognition of vision.json / vision.bin
"""
from __future__ import annotations

import ast
import importlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maya_app.tok import (  # noqa: E402
    ByteLevelBPETokenizer,
    GGUFValueType,
    TokenType,
    bytes_to_unicode,
    from_gguf,
    write_gguf_metadata,
)


def _make_byte_bpe_gguf(
    pre_profile: str,
    *,
    extra_tokens: list[str] | None = None,
    merges: list[str] | None = None,
    specials: list[str] | None = None,
    extra_kv: dict[str, object] | None = None,
) -> bytes:
    """Build a minimal valid GGUF v3 byte-level BPE tokenizer blob."""
    b2u = bytes_to_unicode()
    tokens: list[str] = [b2u[b] for b in range(256)]
    ttypes: list[int] = [int(TokenType.NORMAL)] * 256
    for tok in extra_tokens or ():
        if tok not in tokens:
            tokens.append(tok)
            ttypes.append(int(TokenType.NORMAL))
    for sp in specials or ("<s>", "</s>"):
        if sp not in tokens:
            tokens.append(sp)
            ttypes.append(int(TokenType.CONTROL))

    kv: dict[str, object] = {
        "general.architecture": "llama",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": pre_profile,
        "tokenizer.ggml.tokens": (GGUFValueType.ARRAY, (GGUFValueType.STRING, tokens)),
        "tokenizer.ggml.token_type": (GGUFValueType.ARRAY, (GGUFValueType.INT32, ttypes)),
        "tokenizer.ggml.merges": (GGUFValueType.ARRAY, (GGUFValueType.STRING, list(merges or ()))),
        "tokenizer.ggml.bos_token_id": tokens.index("<s>") if "<s>" in tokens else 0,
        "tokenizer.ggml.eos_token_id": tokens.index("</s>") if "</s>" in tokens else 0,
    }
    if extra_kv:
        kv.update(extra_kv)
    return write_gguf_metadata(kv)


class TestNoThirdPartyRegexDep(unittest.TestCase):
    def test_tok_modules_do_not_import_regex(self) -> None:
        for rel in ("maya_app/tok/gguf_loader.py", "maya_app/tok/bpe.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name.split(".")[0], "regex", f"Forbidden regex import in {rel}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        self.assertNotEqual(node.module.split(".")[0], "regex", f"Forbidden regex import in {rel}")


class TestJoyAILlmProfile(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = from_gguf(_make_byte_bpe_gguf("joyai-llm"))
        self.assertIsInstance(self.tok, ByteLevelBPETokenizer)
        assert isinstance(self.tok, ByteLevelBPETokenizer)
        self.assertFalse(self.tok.ignore_merges)

    def _pieces(self, text: str) -> list[str]:
        assert isinstance(self.tok, ByteLevelBPETokenizer)
        return self.tok._split_pre_pieces(text)

    def test_numbers_split_1_to_3_left_aligned(self) -> None:
        self.assertEqual(self._pieces("1"), ["1"])
        self.assertEqual(self._pieces("12"), ["12"])
        self.assertEqual(self._pieces("123"), ["123"])
        self.assertEqual(self._pieces("1234"), ["123", "4"])
        self.assertEqual(self._pieces("1234567"), ["123", "456", "7"])
        self.assertEqual(self._pieces("v2027"), ["v", "202", "7"])

    def test_punctuation_and_ascii_prefix_pairing(self) -> None:
        self.assertEqual(self._pieces(".abc"), [".abc"])
        self.assertEqual(self._pieces("foo.bar"), ["foo", ".bar"])
        self.assertEqual(self._pieces("a+b=c"), ["a", "+b", "=c"])
        self.assertEqual(self._pieces("hello, world!"), ["hello", ",", " world", "!"])

    def test_cjk_and_kana_isolation(self) -> None:
        self.assertEqual(self._pieces("你好世界1234テスト"), ["你好世界", "123", "4", "テスト"])
        self.assertEqual(self._pieces("hello世界!"), ["hello", "世界", "!"])
        self.assertEqual(self._pieces("東京2027年"), ["東京", "202", "7", "年"])

    def test_whitespace_and_newlines(self) -> None:
        self.assertEqual(self._pieces("a   b\n\n  c\r\n"), ["a", "  ", " b", "\n\n", " ", " c", "\r\n"])
        self.assertEqual(self._pieces("   "), ["   "])

    def test_lossless_roundtrip(self) -> None:
        samples = [
            "",
            "DeepSeek-V4.1-Flash 1234567890",
            "def f(x): return x + 1  # ok\n",
            "你好世界，テスト 12345! Café naïve 🚀",
            "   \t\n\r\n  leading & trailing   ",
            "{\"k\": [1, 23, 456, 7890]}",
        ]
        for s in samples:
            with self.subTest(sample=s):
                ids = self.tok.encode(s)
                self.assertEqual(self.tok.decode(ids), s)


class TestTekkenNum3AndIgnoreMerges(unittest.TestCase):
    def setUp(self) -> None:
        self.tok_tekken = from_gguf(_make_byte_bpe_gguf("tekken"))
        self.tok_num3 = from_gguf(_make_byte_bpe_gguf("tekken-num3"))
        assert isinstance(self.tok_tekken, ByteLevelBPETokenizer)
        assert isinstance(self.tok_num3, ByteLevelBPETokenizer)
        self.assertTrue(self.tok_tekken.ignore_merges)
        self.assertTrue(self.tok_num3.ignore_merges)

    def _pieces(self, tok: ByteLevelBPETokenizer, text: str) -> list[str]:
        return tok._split_pre_pieces(text)

    def test_right_aligned_3digit_number_splitting(self) -> None:
        cases = {
            "1": ["1"],
            "12": ["12"],
            "123": ["123"],
            "1234": ["1", "234"],
            "12345": ["12", "345"],
            "123456": ["123", "456"],
            "1234567": ["1", "234", "567"],
            "12345678": ["12", "345", "678"],
            "123456789": ["123", "456", "789"],
            "price=1234": ["price", "=", "1", "234"],
        }
        assert isinstance(self.tok_tekken, ByteLevelBPETokenizer)
        assert isinstance(self.tok_num3, ByteLevelBPETokenizer)
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(self._pieces(self.tok_tekken, text), expected)
                self.assertEqual(self._pieces(self.tok_num3, text), expected)

    def test_case_aware_unicode_and_punctuation_splits(self) -> None:
        assert isinstance(self.tok_num3, ByteLevelBPETokenizer)
        self.assertEqual(self._pieces(self.tok_num3, "HelloWorld"), ["Hello", "World"])
        self.assertEqual(self._pieces(self.tok_num3, "foo///\nbar"), ["foo", "///\n", "bar"])
        self.assertEqual(self._pieces(self.tok_num3, "Café naïve 2027"), ["Café", " naïve", " ", "2", "027"])
        # Both aliases produce identical pieces on every sample.
        samples = [
            "HelloWorld 1234567",
            "HTTPServer/v2.0.5\r\n",
            "ÉCOLE naïve café 你好 98765",
            "   spaces   \n\n  end",
        ]
        assert isinstance(self.tok_tekken, ByteLevelBPETokenizer)
        for s in samples:
            self.assertEqual(self._pieces(self.tok_tekken, s), self._pieces(self.tok_num3, s))

    def test_ignore_merges_whole_piece_vs_bpe_fallback(self) -> None:
        # Vocabulary contains whole-piece tokens "hello" and "234" WITHOUT merge rules to construct them,
        # plus merge rules "w o" and "wo r" for a piece ("wor") that is NOT a single whole-piece hit for "world".
        extra = ["hello", "234", "wo", "wor"]
        merges = ["w o", "wo r"]
        tok_im = from_gguf(_make_byte_bpe_gguf("tekken-num3", extra_tokens=extra, merges=merges))
        tok_bpe = from_gguf(_make_byte_bpe_gguf("llama3", extra_tokens=extra, merges=merges))
        assert isinstance(tok_im, ByteLevelBPETokenizer)
        assert isinstance(tok_bpe, ByteLevelBPETokenizer)

        # Whole-piece hit: "hello" emits directly as one token under ignore_merges, but splits into bytes under llama3.
        self.assertEqual(tok_im.encode("hello"), [tok_im.vocab["hello"]])
        self.assertEqual(len(tok_bpe.encode("hello")), 5)

        # Number "1234" splits as ["1", "234"] under tekken-num3 and hits whole-piece "234".
        self.assertEqual(tok_im.encode("1234"), [tok_im.vocab["1"], tok_im.vocab["234"]])

        # Off-vocab piece "world" falls back to BPE merges: "wor" + "l" + "d".
        self.assertEqual(
            tok_im.encode("world"),
            [tok_im.vocab["wor"], tok_im.vocab["l"], tok_im.vocab["d"]],
        )
        self.assertEqual(tok_im.decode(tok_im.encode("hello 1234 world")), "hello 1234 world")

    def test_ignore_merges_respects_parse_special_false(self) -> None:
        tok = from_gguf(_make_byte_bpe_gguf("tekken-num3", specials=["<s>", "</s>"]))
        assert isinstance(tok, ByteLevelBPETokenizer)
        bos_id = tok.special_tokens["<s>"]
        self.assertEqual(tok.encode("<s>", parse_special=True), [bos_id])
        lit_ids = tok.encode("<s>", parse_special=False)
        self.assertNotIn(bos_id, lit_ids)
        self.assertEqual(tok.decode(lit_ids), "<s>")

    def test_lossless_roundtrip(self) -> None:
        samples = [
            "",
            "1234567890",
            "Mistral NemoChonk / tekken-num3: Café naïve 🚀",
            "你好世界 42 + 12345 = 12387\r\n",
            "   \t  trailing spaces   ",
        ]
        for s in samples:
            with self.subTest(sample=s):
                ids = self.tok_num3.encode(s)
                self.assertEqual(self.tok_num3.decode(ids), s)


class TestCoreRegistryVisionRole(unittest.TestCase):
    def test_vision_json_and_bin_classified_as_mmproj(self) -> None:
        py_reg_dir = str(ROOT / "maya-core" / "python")
        if py_reg_dir not in sys.path:
            sys.path.insert(0, py_reg_dir)
        cr = importlib.import_module("core_registry")
        self.assertEqual(cr.classify_file_role("vision/vision.json"), "mmproj")
        self.assertEqual(cr.classify_file_role("vision/vision.bin"), "mmproj")
        self.assertEqual(cr.classify_file_role("/models/ds4/vision/VISION.JSON"), "mmproj")


if __name__ == "__main__":
    unittest.main()
