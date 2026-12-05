"""tools/test_tokenizer_qwen4.py - Qwen4-35B-A3B's pre-tokenizer, checked without a model.

Unsloth's Qwen4-35B-A3B GGUFs name it "qwen4": llama.cpp splits it with the qwen35 rule and sets ignore_merges, so a
piece that is a token is that token (src/llama-vocab.cpp: pre_type = QWEN35; ignore_merges = true).
"""
from __future__ import annotations

import importlib
import json
import pathlib
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from gguf_writer import GGUFWriter  # noqa: E402


def tokenizer_module():
    """The legacy tokenizer module, found by what it defines: Tokenizer and QWEN35_PATTERN."""
    tools = pathlib.Path(__file__).resolve().parent
    found = [p.stem for p in sorted(tools.glob("*.py")) if not p.name.startswith("test_")
             and all(re.search(rx, p.read_text(encoding="utf-8"), re.M)
                     for rx in (r"^class Tokenizer\b", r"^QWEN35_PATTERN\s*="))]
    if len(found) != 1:
        raise RuntimeError(f"tools/: {len(found)} modules define Tokenizer and QWEN35_PATTERN, not one")
    return importlib.import_module(found[0])


S = tokenizer_module()
QWEN35_PATTERN, Tokenizer = S.QWEN35_PATTERN, S.Tokenizer

TOKENS = ["a", "b", "c", "ab", "abc", "á", "́-"]


class Qwen4Pre(unittest.TestCase):
    def test_qwen35_split_with_ignore_merges(self):
        q4, q35 = Tokenizer(TOKENS, ["a b"], None, "qwen4"), Tokenizer(TOKENS, ["a b"], None, "qwen35")
        self.assertEqual((q4.ignore_merges, q35.ignore_merges), (True, False))
        self.assertEqual(q4._re.pattern, QWEN35_PATTERN)
        self.assertEqual(q4._re.findall("á-"), ["á", "-"])   # (the combining mark stays with its letter)
        self.assertEqual(q4.encode("abc"), [4])                     # (a whole-vocabulary hit)
        self.assertEqual(q35.encode("abc"), [3, 2])                 # (the merges: "ab", "c")

    def test_from_the_gguf(self):
        w = GGUFWriter()
        w.add("tokenizer.ggml.model", "gpt2")
        w.add("tokenizer.ggml.pre", "qwen4")
        w.add("tokenizer.ggml.tokens", ["a", "b", "c", "ab", "abc"], "array:string")
        w.add("tokenizer.ggml.merges", ["a b"], "array:string")
        with tempfile.TemporaryDirectory() as d:
            tk = Tokenizer.from_gguf(w.write(pathlib.Path(d) / "qwen4.gguf"))
        self.assertEqual((tk.pre, tk.ignore_merges, tk.encode("abc")), ("qwen4", True, [4]))

    def test_written_pattern(self):
        """extract ships qwen35's pattern with ignore_merges, and the folder reads back as the same tokenizer."""
        tk = Tokenizer(TOKENS, ["a b"], None, "qwen4")
        orig = S.Tokenizer.from_gguf
        try:
            S.Tokenizer.from_gguf = staticmethod(lambda path: tk)
            with tempfile.TemporaryDirectory() as d:
                tpl = pathlib.Path(d) / "t.jinja"
                tpl.write_text("{{ messages }}", encoding="utf-8")
                S.extract("unused.gguf", d, chat_template=tpl)
                cfg = json.loads((pathlib.Path(d) / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"))
                back = S.Tokenizer.from_dir(pathlib.Path(d) / "tokenizer")
        finally:
            S.Tokenizer.from_gguf = orig
        self.assertEqual((cfg["pre"], cfg["ignore_merges"], cfg["pre_pattern"]), ("qwen4", True, QWEN35_PATTERN))
        self.assertIn("QWEN35", cfg["pre_pattern_source"])
        self.assertEqual((back.pre, back.ignore_merges, back.encode("abc")), ("qwen4", True, [4]))


if __name__ == "__main__":
    unittest.main()
