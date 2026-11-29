"""tools/vision/inkling2v_patch.py: Inkling 2's vision tower in the pinned llama.cpp's mtmd - Mini's mmproj and Small's.

The edit helper (applied once, idempotent, an earlier version brought up to date, a missing anchor refused), and with
the pinned llama.cpp's tools/mtmd in third_party/llama.cpp (CI checks it out): a fresh folder, a second run, and a
folder patched by v1.1.72-v1.1.84 all end with the same sources."""
from __future__ import annotations

import importlib.util
import pathlib
import shutil
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MTMD = ROOT / "third_party" / "llama.cpp" / "tools" / "mtmd"


def load_patch():
    spec = importlib.util.spec_from_file_location("inkling2v_patch", ROOT / "tools" / "vision" / "inkling2v_patch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = load_patch()


class Edit(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.f = self.tmp / "a.cpp"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_applied_once(self):
        self.f.write_text("x\nANCHOR\ny\n", encoding="utf-8")
        P.edit(self.f, [("ANCHOR\n", "NEW\nANCHOR\n")])
        P.edit(self.f, [("ANCHOR\n", "NEW\nANCHOR\n")])
        self.assertEqual(self.f.read_text(encoding="utf-8"), "x\nNEW\nANCHOR\ny\n")

    def test_earlier_version_brought_up_to_date(self):
        self.f.write_text("x\nOLD\nANCHOR\ny\n", encoding="utf-8")          # (patched by an earlier version)
        P.edit(self.f, [("ANCHOR\n", "NEW\nANCHOR\n", "OLD\nANCHOR\n")])
        self.assertEqual(self.f.read_text(encoding="utf-8"), "x\nNEW\nANCHOR\ny\n")
        P.edit(self.f, [("ANCHOR\n", "NEW\nANCHOR\n", "OLD\nANCHOR\n")])
        self.assertEqual(self.f.read_text(encoding="utf-8"), "x\nNEW\nANCHOR\ny\n")

    def test_missing_anchor_refused(self):
        self.f.write_text("x\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            P.edit(self.f, [("ANCHOR\n", "NEW\nANCHOR\n", "OLD\nANCHOR\n")])

    def test_earlier_versions_keep_their_anchor(self):
        # an upgraded edit replaces the same pinned anchor: the earlier text ends with it, the new one too
        for new, old in ((P.HPARAMS, P.HPARAMS_V1), (P.TENSORS, P.TENSORS_V1)):
            self.assertNotEqual(new, old)
            self.assertEqual(new.splitlines()[-3:], old.splitlines()[-3:])
            self.assertEqual(new.splitlines()[:2], old.splitlines()[:2])

    def test_mini_names_first(self):
        # Mini's file keeps its own names and keys; Small's are the fallback (and its mean/std only for "inkling2")
        self.assertIn('ik2_small ? "v.class_pos_embd" : TN_CLASS_POS_EMBD', P.TENSORS)
        self.assertIn('ik2_small ? "mm.down.weight" : string_format(TN_LLAVA_PROJ, 2, "weight")', P.TENSORS)
        self.assertIn("gguf_find_key(ctx_gguf.get(), KEY_SPATIAL_MERGE_SIZE) >= 0", P.HPARAMS)
        self.assertIn('if (type == "inkling2")', P.HPARAMS)


@unittest.skipUnless((MTMD / "clip.cpp").exists(), "the pinned llama.cpp's tools/mtmd is not in third_party")
class PinnedSources(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def tree(self, name):
        root = self.tmp / name
        shutil.copytree(MTMD, root / "tools" / "mtmd")
        return root

    def run_patch(self, root):
        argv = sys.argv
        sys.argv = ["inkling2v_patch.py", str(root)]
        try:
            P.main()
        finally:
            sys.argv = argv

    def files(self, root):
        m = root / "tools" / "mtmd"
        return {p.relative_to(m).as_posix(): p.read_bytes() for p in sorted(m.rglob("*")) if p.is_file()}

    def test_fresh_twice_and_upgrade(self):
        a = self.tree("a")
        self.run_patch(a)
        once = self.files(a)
        self.run_patch(a)
        self.assertEqual(self.files(a), once, "a second run changed the sources")

        clip = once["clip.cpp"].decode("utf-8")
        self.assertEqual(clip.count("case PROJECTOR_TYPE_INKLING2V:"), 8)
        self.assertEqual(clip.count('if (proj_type == "inkling2") {'), 1)
        self.assertEqual(clip.count(P.HPARAMS), 1)
        self.assertEqual(clip.count(P.TENSORS), 1)

        # a folder patched by v1.1.72-v1.1.84: the same edits with the earlier texts, no "inkling2" name
        b = self.tree("b")
        self.run_patch(b)
        c = b / "tools" / "mtmd" / "clip.cpp"
        s = c.read_text(encoding="utf-8").replace(P.HPARAMS, P.HPARAMS_V1).replace(P.TENSORS, P.TENSORS_V1)
        s = s.replace('            if (proj_type == "inkling2") {\n'
                      '                proj_type = "inkling2v"; // (Inkling 2 Small\'s mmproj: the same tower, another '
                      'converter)\n'
                      '            }\n', "")
        self.assertNotIn("inkling2\"", s.replace('"inkling2v"', ""))
        c.write_text(s, encoding="utf-8", newline="\n")
        self.run_patch(b)
        self.assertEqual(self.files(b), once, "an earlier patched folder did not end as a fresh one")


if __name__ == "__main__":
    unittest.main()
