"""tools/test_slot_keep.py - tools/ds4/slot_keep_test.py's environment, without a GPU: a model config's DeepSeek
settings reach the engine the test starts (a unified-memory APU's DS4_POOL_GB), and the test's own slot settings win
over the config's.  And its reading of a slots folder: a .meta with its pieces (DS4META4) and without (DS4META3), the
folder's bytes, a folder whose pieces are not what its conversations list.

    python -m unittest tools.test_slot_keep -v
"""
from pathlib import Path
import json
import struct
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parent / "ds4")]
import slot_keep_test as SK  # noqa: E402


class ConfigEnv(unittest.TestCase):
    def env_of(self, env: dict) -> dict:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "maya-ds4.json"
            path.write_text(json.dumps({"exe": "engine", "args": [], "env": env}), encoding="utf-8")
            return SK.config_env(str(path))

    def test_the_engines_settings_reach_it_under_its_names(self):
        self.assertEqual(self.env_of({"DS4_POOL_GB": "88", "MAYA_DS4_STREAM": "0", "MAYA_DS4_SLOT_CAP": 8}),
                         {"DS4_POOL_GB": "88", "MAYA_DS4_STREAM": "0", "MAYA_DS4_SLOT_CAP": "8"})

    def test_another_engines_settings_stay_out(self):
        self.assertEqual(self.env_of({"MAYA_GLM_RAM_GB": "65", "MAYA_GLM_SLOTS": "0", "CUDA_VISIBLE_DEVICES": "1"}),
                         {})


class EngineEnv(unittest.TestCase):
    def test_the_tests_slot_settings_win_over_a_config(self):
        self.assertEqual(SK.engine_env({"MAYA_DS4_SLOT_KEEP": "0", "MAYA_DS4_SLOT_DIR": "/elsewhere"}, True,
                                       "/tmp/slots", None),
                         {"MAYA_DS4_SLOT_KEEP": "1", "MAYA_DS4_SLOT_DIR": "/tmp/slots"})

    def test_the_cap_is_passed_only_when_the_run_sets_one(self):
        self.assertEqual(SK.engine_env({"DS4_POOL_GB": "88"}, False, "/tmp/slots", 0.05),
                         {"DS4_POOL_GB": "88", "MAYA_DS4_SLOT_KEEP": "0", "MAYA_DS4_SLOT_DIR": "/tmp/slots",
                          "MAYA_DS4_SLOT_GB": "0.05"})
        self.assertNotIn("MAYA_DS4_SLOT_GB", SK.engine_env({}, False, "/tmp/slots", None))


def meta_bytes(magic: int, toks: list, size: int, pieces: list | None) -> bytes:
    """A slot's .meta as src/ds4/ds4_main.cpp writes it: one checkpoint, one picture, `pieces` ((hash, ranges) each;
    None: the DS4META3 layout, which has no piece list)."""
    ident = b"maya-ds4-session-2 test"
    out = struct.pack("<QQ", magic, len(ident)) + ident + struct.pack("<QQ", size, len(toks))
    out += struct.pack("<%di" % len(toks), *toks) + struct.pack("<Qq", 1, len(toks)) + struct.pack("<QqQ", 1, 2, 77)
    if pieces is not None:
        out += struct.pack("<Q", len(pieces))
        for h, ranges in pieces:
            out += struct.pack("<QQ", h, len(ranges)) + b"".join(struct.pack("<QQ", o, n) for o, n in ranges)
    return out + struct.pack("<Q", magic)


class Folder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        # a 100-byte state: one piece of rows in two ranges (30 bytes), one checkpoint (20 bytes), 50 bytes left
        self.pieces = [(0xabc, [(10, 20), (40, 10)]), (0x1, [(70, 20)])]
        (self.dir / "slot-1-1.meta").write_bytes(meta_bytes(SK.META_MAGIC, [5, 6, 7, 8], 100, self.pieces))
        (self.dir / "slot-1-1.bin").write_bytes(b"r" * 50)
        (self.dir / "slot-0000000000000abc-30.piece").write_bytes(SK.PIECE_MAGIC + b"p" * 30 + SK.PIECE_MAGIC)
        (self.dir / "slot-0000000000000001-20.piece").write_bytes(SK.PIECE_MAGIC + b"c" * 20 + SK.PIECE_MAGIC)

    def tearDown(self):
        self.tmp.cleanup()

    def test_a_meta_with_its_pieces(self):
        m = SK.meta_read(str(self.dir / "slot-1-1.meta"))
        self.assertEqual((m["bytes"], m["tokens"], m["pics"]), (100, [5, 6, 7, 8], [(2, 77)]))
        self.assertEqual(m["pieces"],
                         [("slot-0000000000000abc-30.piece", 30, 2), ("slot-0000000000000001-20.piece", 20, 1)])
        self.assertEqual(SK.meta_tokens(str(self.dir / "slot-1-1.meta")), [5, 6, 7, 8])

    def test_a_meta_from_before_the_pieces(self):
        path = self.dir / "slot-2-1.meta"
        path.write_bytes(meta_bytes(SK.META_MAGIC_3, [1, 2, 3], 64, None))
        self.assertEqual(SK.meta_read(str(path)), {"bytes": 64, "tokens": [1, 2, 3], "pics": [(2, 77)], "pieces": []})

    def test_a_damaged_meta_is_none(self):
        whole = meta_bytes(SK.META_MAGIC, [5, 6, 7, 8], 100, self.pieces)
        for name, data in (("cut", whole[:-9]), ("other", b"x" * 64),
                           ("old-magic-new-layout", meta_bytes(SK.META_MAGIC_3, [5], 100, self.pieces))):
            path = self.dir / f"slot-9-{name}.meta"
            path.write_bytes(data)
            self.assertIsNone(SK.meta_read(str(path)), name)

    def test_the_folders_bytes_are_its_bins_and_pieces(self):
        self.assertEqual(SK.folder_bytes(str(self.dir)), 50 + (30 + 16) + (20 + 16))
        self.assertEqual(sorted(SK.folder_files(str(self.dir))),
                         ["slot-0000000000000001-20.piece", "slot-0000000000000abc-30.piece", "slot-1-1.bin"])

    def test_a_folder_whose_pieces_are_what_its_conversations_list(self):
        self.assertEqual(SK.pieces_wrong(str(self.dir)), "")

    def test_a_piece_missing_short_torn_or_unlisted_and_a_bin_of_another_size_are_named(self):
        piece = self.dir / "slot-0000000000000abc-30.piece"
        whole = piece.read_bytes()
        for torn in (whole[:-1], bytes(len(whole)), whole[:-8] + bytes(8), bytes(8) + whole[8:]):
            piece.write_bytes(torn)   # (a byte short; all zeros; no magic at its end; none at its start)
            self.assertIn("slot-0000000000000abc-30.piece", SK.pieces_wrong(str(self.dir)))
        piece.unlink()
        self.assertIn("slot-0000000000000abc-30.piece", SK.pieces_wrong(str(self.dir)))
        piece.write_bytes(whole)
        self.assertEqual(SK.pieces_wrong(str(self.dir)), "")
        (self.dir / "slot-00000000000000ff-5.piece").write_bytes(b"u" * 5)
        self.assertIn("no conversation lists", SK.pieces_wrong(str(self.dir)))
        (self.dir / "slot-00000000000000ff-5.piece").unlink()
        (self.dir / "slot-1-1.bin").write_bytes(b"r" * 51)
        self.assertIn("slot-1-1.bin", SK.pieces_wrong(str(self.dir)))

    def test_a_planted_claim_is_this_models_meta_with_a_piece_that_is_not_there(self):
        name = SK.plant_claim(str(self.dir), [9, 9, 9])
        m = SK.meta_read(str(self.dir / name))
        self.assertEqual((m["bytes"], m["tokens"]), (10 + 2**60, [9, 9, 9]))
        self.assertEqual(m["pieces"], [(f"slot-0000000000001234-{2**60}.piece", 2**60, 1)])
        self.assertEqual((self.dir / (name[:-5] + ".bin")).stat().st_size, 10)
        self.assertGreater((self.dir / name).stat().st_mtime, (self.dir / "slot-1-1.meta").stat().st_mtime)
        self.assertIn(f"slot-0000000000001234-{2**60}.piece", SK.pieces_wrong(str(self.dir)))


if __name__ == "__main__":
    unittest.main()
