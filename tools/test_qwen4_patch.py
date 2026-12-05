"""tools/vision/qwen4_patch.py: Qwen4-35B-A3B's "qwen4" pre-tokenizer in the pinned llama.cpp's vocabulary.

The edit (upstream 74e7f4465's five lines after the "qwen35" branch, applied once, a missing anchor refused), and with
the pinned llama.cpp's src in third_party/llama.cpp (CI checks it out): a fresh file and a second run."""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
VOCAB = ROOT / "third_party" / "llama.cpp" / "src" / "llama-vocab.cpp"

QWEN35 = ('            } else if (\n'
          '                    tokenizer_pre == "qwen35") {\n'
          '                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n'
          '                clean_spaces = false;\n')
UPSTREAM = ('            } else if (\n'                       # (llama.cpp 74e7f4465, "model: qwen4 (#33626)")
            '                    tokenizer_pre == "qwen4") {\n'
            '                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;\n'
            '                ignore_merges = true;\n'
            '                clean_spaces = false;\n')
NEXT = ('            } else if (\n'
        '                tokenizer_pre == "stablelm2") {\n')


def load_patch():
    spec = importlib.util.spec_from_file_location("qwen4_patch", ROOT / "tools" / "vision" / "qwen4_patch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = load_patch()


class Tree(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.root = self.tmp / "llama.cpp"
        (self.root / "src").mkdir(parents=True)
        self.f = self.root / "src" / "llama-vocab.cpp"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_patch(self):
        argv = sys.argv
        sys.argv = ["qwen4_patch.py", str(self.root)]
        try:
            P.main()
        finally:
            sys.argv = argv


class Edit(Tree):
    def test_upstreams_branch_after_qwen35(self):
        self.f.write_text("x\n" + QWEN35 + NEXT + "y\n", encoding="utf-8")
        self.run_patch()
        self.assertEqual(self.f.read_text(encoding="utf-8"), "x\n" + QWEN35 + UPSTREAM + NEXT + "y\n")

    def test_applied_once(self):
        self.f.write_text("x\n" + QWEN35 + NEXT, encoding="utf-8")
        self.run_patch()
        once = self.f.read_bytes()
        self.run_patch()
        self.assertEqual(self.f.read_bytes(), once)

    def test_a_newer_llama_cpp_keeps_its_own(self):
        newer = "x\n" + QWEN35 + UPSTREAM + NEXT
        self.f.write_text(newer, encoding="utf-8")
        self.run_patch()
        self.assertEqual(self.f.read_text(encoding="utf-8"), newer)

    def test_missing_anchor_refused(self):
        for text in ("x\n" + NEXT, "x\n" + QWEN35 + QWEN35 + NEXT):
            with self.subTest(anchors=text.count(QWEN35)):
                self.f.write_text(text, encoding="utf-8")
                with self.assertRaises(SystemExit):
                    self.run_patch()
                self.assertEqual(self.f.read_text(encoding="utf-8"), text)


@unittest.skipUnless(VOCAB.exists(), "the pinned llama.cpp's src is not in third_party")
class PinnedSource(Tree):
    def test_fresh_and_twice(self):
        pinned = VOCAB.read_text(encoding="utf-8")
        self.assertNotIn('tokenizer_pre == "qwen4"', pinned)
        shutil.copyfile(VOCAB, self.f)
        self.run_patch()
        once = self.f.read_text(encoding="utf-8")
        self.assertEqual(once.count(UPSTREAM), 1)
        self.assertEqual(once.replace(QWEN35 + UPSTREAM, QWEN35), pinned)
        self.run_patch()
        self.assertEqual(self.f.read_text(encoding="utf-8"), once, "a second run changed the source")


if __name__ == "__main__":
    unittest.main()
