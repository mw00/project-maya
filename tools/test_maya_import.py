"""--import-model (#666): files downloaded some other way are found by size + sha256, whatever their names, and placed in
the models folder's layout.  Fake small files and a patched catalog; no GPU, no network."""
import argparse
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maya
import maya_import as MI


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


BIG = b"A" * 5000
BIG2 = b"B" * 7000
SMALL = b'{"a": 1}'
SHARED = b"GGUF" + b"v" * 2000
SHAPE = b"GGUF" + b"x" * 3000          # a GGUF whose size the table does not list


class ImportTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(MI, "SHARED_SMALL", 1000)     # (the fake files are small)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(MI, "MIN_UNLISTED", 1000)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.models = self.root / "models"
        self.src = self.root / "downloads"
        self.src.mkdir()
        self.cat = [
            {"label": "Model-A", "rel": "Model-A/a-00001.safetensors", "size": len(BIG), "sha": [sha(BIG)]},
            {"label": "Model-A", "rel": "Model-A/a-00002.safetensors", "size": len(BIG2), "sha": [sha(BIG2)]},
            {"label": "Model-A", "rel": "Model-A/config.json", "size": len(SMALL), "sha": [sha(SMALL)]},
            {"label": "Model-B", "rel": "Model-B/shard-00001.gguf", "size": None, "sha": [sha(SHAPE)]},
            {"label": "Model-A", "rel": "Model-A/vision/mm.gguf", "size": None, "sha": [sha(SHARED)]},
            {"label": "Model-B", "rel": "Model-B/vision/mm.gguf", "size": None, "sha": [sha(SHARED)]},
        ]

    def tearDown(self):
        self._tmp.cleanup()

    def put(self, rel, data):
        p = self.src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def run_import(self, copy=True, yes=True):
        a = argparse.Namespace(models_dir=str(self.models), copy=copy, yes=yes)
        with patch.object(maya, "import_catalog", return_value=self.cat), patch.object(maya, "configs", return_value=[]), \
                patch.object(maya, "say"), patch.object(maya, "ok"), patch.object(maya, "warn") as warn:
            code = maya.import_model(a, str(self.src))
        return code, warn

    def test_found_by_content_not_name_moved_and_recorded(self):
        a = self.put("xl/new folder/IMG_0001.bin", BIG)
        b = self.put("x2.tmp.zip", BIG2)
        self.put("any/cfg (1).json", SMALL)
        self.put("other/same-size-wrong.bin", b"C" * len(BIG))     # the right size, other bytes
        self.put("other/notes.txt", b"hello")
        code, _ = self.run_import()
        self.assertEqual(code, 0)
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertEqual((self.models / "Model-A/a-00002.safetensors").read_bytes(), BIG2)
        self.assertEqual((self.models / "Model-A/config.json").read_bytes(), SMALL)
        self.assertFalse(a.exists() or b.exists())                 # same drive: moved, not copied
        self.assertEqual((self.src / "other/same-size-wrong.bin").read_bytes(), b"C" * len(BIG))
        self.assertTrue((self.src / "other/notes.txt").exists())   # what did not match is untouched
        # recorded as verified: Maya's own check does not read the file again
        with patch.object(maya, "sha256_ok", side_effect=AssertionError("read again")), patch.object(maya, "say"):
            self.assertTrue(maya.sha256_checked(self.models / "Model-A/a-00001.safetensors", sha(BIG)))

    def test_unlisted_size_gguf_matched_by_hash_and_shared_file_follows_its_model(self):
        self.put("dl/1.part1", SHAPE)
        self.put("dl/2.dat", SHARED)
        self.run_import()
        self.assertEqual((self.models / "Model-B/shard-00001.gguf").read_bytes(), SHAPE)
        self.assertTrue((self.models / "Model-B/vision/mm.gguf").exists())    # B's file is there: B gets it
        self.assertFalse((self.models / "Model-A/vision/mm.gguf").exists())

    def test_shared_file_alone_is_not_guessed_into_a_model(self):
        self.put("dl/2.dat", SHARED)
        code, _ = self.run_import()
        self.assertFalse(self.models.exists() and any(self.models.rglob("mm.gguf")))
        self.assertTrue((self.src / "dl/2.dat").exists())

    def test_another_drive_is_copied_only_with_copy_and_the_original_stays(self):
        a = self.put("a.bin", BIG)
        with patch.object(MI, "same_drive", return_value=False):
            code, warn = self.run_import(copy=False)               # --yes, no --copy: nothing is copied
            self.assertFalse((self.models / "Model-A/a-00001.safetensors").exists())
            self.assertTrue(a.exists())
            self.assertTrue(any("--copy" in str(c) for c in warn.call_args_list))
            self.run_import(copy=True)
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertTrue(a.exists())                                # the original is never deleted by a copy
        self.assertFalse(list(self.models.rglob("*.maya-import")))

    def test_existing_destination_is_not_replaced(self):
        dest = self.models / "Model-A/a-00001.safetensors"
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b"partial")
        a = self.put("a.bin", BIG)
        _, warn = self.run_import()
        self.assertEqual(dest.read_bytes(), b"partial")
        self.assertTrue(a.exists())
        self.assertTrue(warn.called)

    def test_a_hugging_face_cache_is_copied_and_left_whole(self):
        blob = self.put("hub/models--x--y/blobs/" + sha(BIG)[:20], BIG)
        snap = self.src / "hub/models--x--y/snapshots/abc/a-00001.safetensors"
        snap.parent.mkdir(parents=True)
        try:
            os.symlink(blob, snap)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        self.run_import()
        self.assertEqual((self.models / "Model-A/a-00001.safetensors").read_bytes(), BIG)
        self.assertTrue(blob.exists() and snap.is_symlink())       # the cache still works

    def test_report_names_what_is_missing(self):
        self.put("a.bin", BIG)
        got = MI.find(self.src, self.cat)
        placed, _ = MI.choose(got["found"])
        _, missing = MI.report_lines(self.cat, placed, self.models)
        self.assertEqual(missing, [("Model-A", ["a-00002.safetensors", "config.json", "mm.gguf"])])

    def test_round12_record_protects_symlink_hardlink_and_bad_books(self):
        """R11 #41 & #47: import move and same-file match never overwrite a linked/hard-linked/non-dict book."""
        dest_dir = self.models / "Model-A"
        dest_dir.mkdir(parents=True)
        # 1) Symlinked .maya-verified.json on move and on same-file match
        ext = self.root / "unrelated.txt"
        ext.write_text("KEEP-UNRELATED", encoding="utf-8")
        vpath = dest_dir / MI.VERIFIED
        try:
            vpath.symlink_to(ext)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        self.put("move-me.bin", BIG)
        self.run_import()
        self.assertEqual(ext.read_text(encoding="utf-8"), "KEEP-UNRELATED")
        # Same-file match against already-present destination
        dest = dest_dir / "a-00001.safetensors"
        MI.place(dest, dest, len(BIG), [self.cat[0]], self.models, True, lambda *a: None)
        self.assertEqual(ext.read_text(encoding="utf-8"), "KEEP-UNRELATED")

        # 2) Hard-linked .maya-verified.json
        vpath.unlink()
        ext2 = self.root / "backup.txt"
        ext2.write_text("KEEP-HARDLINK", encoding="utf-8")
        os.link(ext2, vpath)
        MI.record(dest, sha(BIG))
        self.assertEqual(ext2.read_text(encoding="utf-8"), "KEEP-HARDLINK")

        # 3) Non-dict JSON book and non-dict entry left byte-identical
        vpath.unlink()
        for raw in ("[]", '{"a-00001.safetensors": "bad"}'):
            vpath.write_text(raw, encoding="utf-8")
            MI.record(dest, sha(BIG))
            self.assertEqual(vpath.read_text(encoding="utf-8"), raw)

    def test_round12_copy_uses_exclusive_temp_and_protects_siblings(self):
        """R11 #42: copied import never writes through or deletes a pre-existing, symlinked, or hard-linked
        <dest>.maya-import sibling, on both successful and failed copies."""
        import shutil

        a = self.put("src.bin", BIG)
        dest_dir = self.models / "Model-A"
        dest_dir.mkdir(parents=True)
        dest = dest_dir / "a-00001.safetensors"
        sib = dest.with_name(dest.name + ".maya-import")

        # 1) Pre-existing regular sibling survives success and failure
        sib.write_bytes(b"KEEP-SIBLING")
        with patch.object(MI, "same_drive", return_value=False):
            self.run_import(copy=True)
        self.assertEqual(sib.read_bytes(), b"KEEP-SIBLING")
        self.assertEqual(dest.read_bytes(), BIG)

        dest.unlink()
        real_fdopen = os.fdopen
        def fail_fdopen(fd, *args, **kwargs):
            f = real_fdopen(fd, *args, **kwargs)
            class _BoomFile:
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    f.close()
                    return False
                def write(self, _data):
                    raise OSError("disk full")
            return _BoomFile()
        with patch.object(MI, "same_drive", return_value=False), \
             patch.object(os, "fdopen", side_effect=fail_fdopen):
            self.run_import(copy=True)
        self.assertEqual(sib.read_bytes(), b"KEEP-SIBLING")
        self.assertFalse(dest.exists())

        # 2) Symlinked sibling survives success and failure
        sib.unlink()
        target = self.root / "symlink-target.txt"
        target.write_text("KEEP-SYMLINK-TARGET", encoding="utf-8")
        try:
            sib.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        with patch.object(MI, "same_drive", return_value=False):
            self.run_import(copy=True)
        self.assertTrue(sib.is_symlink())
        self.assertEqual(target.read_text(encoding="utf-8"), "KEEP-SYMLINK-TARGET")
        self.assertEqual(dest.read_bytes(), BIG)

        # 3) Hard-linked backup sibling survives failure
        dest.unlink()
        sib.unlink()
        bak = self.root / "hardlink-backup.txt"
        bak.write_text("KEEP-HARDLINK-BACKUP", encoding="utf-8")
        os.link(bak, sib)
        with patch.object(MI, "same_drive", return_value=False), \
             patch.object(os, "fdopen", side_effect=fail_fdopen):
            self.run_import(copy=True)
        self.assertEqual(bak.read_text(encoding="utf-8"), "KEEP-HARDLINK-BACKUP")
        self.assertFalse(dest.exists())
        self.assertTrue(a.exists())

    def test_round13_find_place_race_keyboard_interrupt_and_summary(self):
        """R12 #50, #54, #56: replacement between find and place is rejected; KeyboardInterrupt cleans up random
        temp copy; linked cache warns honestly and wholly failed import exits 1."""
        # 1) #50: same-length replacement between find() and place() on move and copy
        src_f = self.put("race.bin", BIG)
        got = MI.find(self.src, self.cat)
        placed, _ = MI.choose(got["found"])
        path, real, size, hits = placed[0]
        vstat = got["stats"][os.path.normcase(str(real))][1]
        tmp_rep = self.root / "replacement.bin"
        tmp_rep.write_bytes(b"Z" * len(BIG))
        os.replace(tmp_rep, real)
        r_move = MI.place(path, real, size, hits, self.models, False, lambda *a: None, verified_stat=vstat)
        self.assertEqual(r_move["moved"], 0)
        self.assertEqual(r_move["recorded"], 0)
        self.assertFalse((self.models / "Model-A/a-00001.safetensors").exists())
        with patch.object(MI, "same_drive", return_value=False):
            r_copy = MI.place(path, real, size, hits, self.models, True, lambda *a: None, verified_stat=vstat)
        self.assertEqual(r_copy["copied"], 0)
        self.assertEqual(r_copy["recorded"], 0)
        self.assertFalse((self.models / "Model-A/a-00001.safetensors").exists())
        src_f.unlink()

        # 2) #54: KeyboardInterrupt removes exclusive temp copy and keeps source + sibling intact
        a = self.put("ki.bin", BIG)
        dest_dir = self.models / "Model-A"
        dest_dir.mkdir(parents=True, exist_ok=True)
        sib = dest_dir / "a-00001.safetensors.maya-import"
        sib.write_bytes(b"KEEP-SIB")
        real_fdopen = os.fdopen
        def interrupt_fdopen(fd, *args, **kwargs):
            f = real_fdopen(fd, *args, **kwargs)
            class _KiFile:
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    f.close()
                    return False
                def write(self, data):
                    f.write(data[:64])
                    raise KeyboardInterrupt()
            return _KiFile()
        with patch.object(MI, "same_drive", return_value=False), \
             patch.object(os, "fdopen", side_effect=interrupt_fdopen):
            with self.assertRaises(KeyboardInterrupt):
                self.run_import(copy=True)
        self.assertEqual(sib.read_bytes(), b"KEEP-SIB")
        self.assertTrue(a.exists())
        self.assertEqual(list(dest_dir.glob("*.maya-import")), [sib])

        # 3) #56: linked cache reports skipped verification cache; wholly failed copy returns exit 1
        ext = self.root / "ext-r13.txt"
        ext.write_text("UNTOUCHED", encoding="utf-8")
        vpath = dest_dir / MI.VERIFIED
        try:
            vpath.symlink_to(ext)
        except (OSError, NotImplementedError):
            self.skipTest("no symlinks here")
        ok_msgs = []
        args_ns = argparse.Namespace(models_dir=str(self.models), copy=True, yes=True)
        with patch.object(maya, "import_catalog", return_value=self.cat), patch.object(maya, "configs", return_value=[]), \
             patch.object(maya, "say"), patch.object(maya, "ok", side_effect=ok_msgs.append), patch.object(maya, "warn"):
            code_ok = maya.import_model(args_ns, str(self.src))
        self.assertEqual(code_ok, 0)
        self.assertTrue(any("verification cache was skipped" in m and "no second check" not in m for m in ok_msgs), ok_msgs)
        self.assertEqual(ext.read_text(encoding="utf-8"), "UNTOUCHED")

        # Wholly failed copy -> exit code 1
        (dest_dir / "a-00001.safetensors").unlink()
        self.put("boom.bin", BIG)
        def boom_fdopen(fd, *args, **kwargs):
            f = real_fdopen(fd, *args, **kwargs)
            class _Boom:
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    f.close()
                    return False
                def write(self, _d):
                    raise OSError("boom")
            return _Boom()
        ok_msgs2 = []
        with patch.object(MI, "same_drive", return_value=False), \
             patch.object(os, "fdopen", side_effect=boom_fdopen), \
             patch.object(maya, "import_catalog", return_value=self.cat), patch.object(maya, "configs", return_value=[]), \
             patch.object(maya, "say"), patch.object(maya, "ok", side_effect=ok_msgs2.append), patch.object(maya, "warn"):
            code_fail = maya.import_model(args_ns, str(self.src))
        self.assertEqual(code_fail, 1)
        self.assertEqual(ok_msgs2, [])


if __name__ == "__main__":
    unittest.main()
