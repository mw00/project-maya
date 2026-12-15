"""tools/test_setup_ds1214_unsloth.py - unsloth's GGUFs of DeepSeek-V4.1-Flash-1214 in the setup: the pinned manifest,
names and ids, the files and folders, Maya's n-gram tables, drafter and vision tower beside them, the list (CPU only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "ds4")]

import maya  # noqa: E402
import maya_quants as Q  # noqa: E402
from serve import model_pull  # noqa: E402

HEX40, HEX64 = re.compile(r"[0-9a-f]{40}$"), re.compile(r"[0-9a-f]{64}$")


def manifest() -> dict:
    return json.loads(maya.DS4_1214_MANIFEST.read_text(encoding="utf-8"))


class Manifest(unittest.TestCase):
    def test_every_variant_pinned_with_its_table_shard(self):
        un = manifest()["unsloth"]
        self.assertEqual(un["repo"], "unsloth/DeepSeek-V4.1-Flash-1214-GGUF")
        self.assertRegex(un["revision"], HEX40)
        self.assertEqual(set(un["quants"]), set(maya.DS4_1214_UD.values()))
        for name, q in un["quants"].items():
            files = q["files"]
            n = len(files)
            for rel, (size, sha) in files.items():
                self.assertTrue(rel.startswith(name + "/"), rel)
                self.assertRegex(rel, r"-0000\d-of-%05d\.gguf$" % n)
                self.assertIsInstance(size, int)
                self.assertGreater(size, 0)
                self.assertRegex(sha, HEX64)
            self.assertIn(q["table"], files)
            rest = sum(v[0] for k, v in files.items() if k != q["table"])
            self.assertEqual(q["memory_gb"], math.ceil(rest / 1e9), name)   # (the fit planner's figure)
            self.assertIn("n-gram table", q["about"])

    def test_side_files_pinned_in_mayas_1214_repo(self):
        side = manifest()["unsloth"]["side"]
        self.assertEqual(side["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF")
        self.assertRegex(side["revision"], HEX40)
        t = maya.ds4_1214_side("tables")
        self.assertEqual(sorted(t["files"]), ["DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf",
                                              "DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf"])
        self.assertEqual(t["folder"], "Maya-XS")
        self.assertAlmostEqual(maya.ds4_1214_tables_gb(), 161.28, places=1)
        dr = maya.ds4_1214_side("drafter")
        self.assertEqual((dr["json"], dr["folder"]), ("dspark-xs2.json", "dspark"))
        self.assertEqual(set(maya.ds4_1214_side("vision")["files"]), {"vision.bin", "vision.json"})
        # the Maya-XS part of the manifest stays as the release lane left it (its own filler fills it)
        self.assertTrue(manifest()["revision"].startswith("TBD"))

    def test_1017_manifest_untouched(self):
        man = json.loads(maya.DS4_GGUF_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(man["repo"], "unsloth/DeepSeek-V4.1-Flash-1017-GGUF")
        self.assertNotIn("unsloth", man)


class Repin(unittest.TestCase):
    def fake(self, man: dict, bump: str | None = None, drop: str | None = None):
        tree = []
        for q in man["unsloth"]["quants"].values():
            for rel, (size, sha) in q["files"].items():
                if rel == drop:
                    continue
                if rel == bump:
                    size, sha = size + 1, "f" * 64
                tree.append({"type": "file", "path": rel, "size": size, "lfs": {"oid": sha, "size": size}})

        def http_get(url, token=None, timeout=30.0):
            if "/tree/" in url:
                return json.dumps(tree).encode()
            return json.dumps({"sha": "e" * 40}).encode()
        return http_get

    def test_repin_updates_pins_and_memory_and_refuses_a_reshard(self):
        import pin_1214_unsloth as P
        man = manifest()
        q = man["unsloth"]["quants"]["UD-IQ1_S"]
        one = next(k for k in q["files"] if k != q["table"])
        out, changed = P.repin(man, http_get=self.fake(man, bump=one))
        self.assertEqual(changed, [one])
        self.assertEqual(out["unsloth"]["revision"], "e" * 40)
        self.assertEqual(out["unsloth"]["quants"]["UD-IQ1_S"]["files"][one][1], "f" * 64)
        self.assertEqual(out["revision"], man["revision"])   # (Maya-XS's part untouched)
        same, none = P.repin(man, http_get=self.fake(man))
        self.assertEqual(none, [])
        self.assertEqual(same["unsloth"]["quants"], man["unsloth"]["quants"])
        with self.assertRaisesRegex(RuntimeError, "re-shard"):
            P.repin(man, http_get=self.fake(man, drop=one))


class NamesAndModels(unittest.TestCase):
    def test_names_ids_and_resolve(self):
        self.assertEqual(Q.shown("deepseek", "1214-gguf-iq1_m"), "DeepSeek V4.1 1214 · unsloth UD-IQ1_M")
        self.assertEqual(Q.setup_id("deepseek", "1214-gguf-q8"), "deepseek-1214-ud-q8_k_xl")
        self.assertEqual(Q.full_name("deepseek", "1214-gguf-iq3_s"), "DeepSeek-V4.1-Flash-1214-UD-IQ3_S")
        self.assertEqual(Q.config_stem("deepseek", "1214-gguf-iq3_s"), "maya-deepseek-1214-ud-iq3_s")
        self.assertIsNone(Q.tier("deepseek", "1214-gguf-iq3_s"))   # (not a Maya quant)
        for k in maya.DS4_1214_UD:
            self.assertEqual(Q.resolve(Q.setup_id("deepseek", k)), ("deepseek", k))
            self.assertEqual(Q.resolve(Q.full_name("deepseek", k).upper()), ("deepseek", k))
            self.assertIn(k, maya.DS4_QUANTS)
            self.assertTrue(maya.ds4_is_1214(k) and maya.ds4_1214_ud(k))
        self.assertEqual(Q.resolve("deepseek-1214"), ("deepseek", "1214-maya-xs"))
        self.assertEqual(Q.shown("deepseek", "gguf-iq1_m"), "DeepSeek V4.1 · UD-IQ1_M")   # (1017's as before)

    def test_model_entries_tables_memory_and_folders(self):
        a = SimpleNamespace(model_dir=None)
        models = Path("/m")
        for k, name in maya.DS4_1214_UD.items():
            m = maya.ds4_gguf_model(k)
            q = manifest()["unsloth"]["quants"][name]
            self.assertEqual((m["repo"], m["folder"], m["format"]), ("unsloth/DeepSeek-V4.1-Flash-1214-GGUF", name,
                                                                     "ds4-gguf"))
            self.assertEqual(m["revision"], manifest()["unsloth"]["revision"])
            self.assertEqual(len(m["files"]), len(q["files"]))
            self.assertEqual(maya.ds4_own_table(k), Path(q["table"]).name)
            self.assertEqual(maya.ds4_memory_gb(k), float(q["memory_gb"]))
            self.assertEqual(maya.ds4_dir(a, models, {}, k), models / "DeepSeek-V4.1-Flash-1214-GGUF" / name)
            self.assertEqual(maya.ds4_quant_drafter(k)["json"], "dspark-xs2.json")
            self.assertEqual(maya.ds4_vision_1214_model(k)["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF")
        # 1017's entries as before
        self.assertEqual(maya.ds4_gguf_model("gguf-iq1_m")["repo"], "unsloth/DeepSeek-V4.1-Flash-1017-GGUF")
        self.assertEqual(maya.ds4_dir(a, models, {}, "gguf-iq1_m"), models / "DeepSeek-V4.1-Flash-1017-GGUF" / "UD-IQ1_M")

    def test_listed_and_by_hand(self):
        self.assertEqual(maya.ds4_1214_ud_offered(), list(maya.DS4_1214_UD_LISTED))
        self.assertIn("1214-gguf-q4", maya.DS4_BY_HAND)


class ChooseFiles(unittest.TestCase):
    def a(self, **kw):
        return SimpleNamespace(**{"ds4_quant": None, "ds4_1214": True, "yes": True, "check": False, "backend": None,
                                  **kw})

    def test_1214_list_recommends_what_fits(self):
        with patch.object(maya, "setup_gpus", return_value=[{"index": 0, "vram_gb": 24.0}]), \
                patch.object(maya, "mem_gb", return_value=(192.0, 180.0)), \
                patch.object(maya, "choose", side_effect=lambda t, intro, rows, d, yes: d) as ch:
            k = maya.choose_ds4_quant(self.a(), {})
        self.assertIn(k, maya.DS4_1214_UD_LISTED)
        rows = ch.call_args[0][2]
        self.assertEqual(len(rows), len(maya.DS4_1214_UD_LISTED) + (1 if maya.ds4_maya_published("1214-maya-xs") else 0))
        self.assertTrue(all("DeepSeek V4.1 1214" in r[0] for r in rows))
        self.assertEqual(k, "1214-gguf-iq1_m")   # (216 GB of VRAM + RAM: the 140 GB one, not the 263 GB one)

    def test_given_quant_and_1017_list_untouched(self):
        self.assertEqual(maya.choose_ds4_quant(self.a(ds4_quant="1214-gguf-q2_k_xl"), {}), "1214-gguf-q2_k_xl")
        with patch.object(maya, "setup_gpus", return_value=[]), patch.object(maya, "mem_gb", return_value=(0.0, 0.0)), \
                patch.object(maya.S, "gpus", return_value=[]), \
                patch.object(maya, "choose", side_effect=lambda t, intro, rows, d, yes: d) as ch:
            maya.choose_ds4_quant(self.a(ds4_1214=False), {})
        self.assertFalse(any("1214" in r[0] for r in ch.call_args[0][2]))   # (1017's list: no 1214 files in it)


class TablesStep(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_linked_from_a_maya_xs_install(self):
        models = self.tmp / "models"
        xs = models / "DeepSeek-V4.1-Flash-1214-Maya-GGUF" / "Maya-XS"
        xs.mkdir(parents=True)
        t = maya.ds4_1214_side("tables")
        small = {}
        for i, f in enumerate(sorted(t["files"])):
            (xs / f).write_bytes(b"x" * (i + 3))
            small[f] = i + 3
        side = dict(t, files=small)
        d = models / "DeepSeek-V4.1-Flash-1214-GGUF" / "UD-IQ1_M"
        d.mkdir(parents=True)
        with patch.object(maya, "ds4_1214_side", return_value=side), \
                patch.object(maya, "sha256_checked", return_value=True), \
                patch.object(maya, "offer_download", side_effect=AssertionError("nothing to download")):
            self.assertTrue(maya.ds4_1214_tables_there(d, models))
            e = maya.ds4_1214_tables_step(SimpleNamespace(), d, models)
        self.assertEqual(e, d.parent / "Engram-Q6_K")
        for f in small:
            self.assertTrue((e / f).samefile(xs / f))   # (one copy on the disk)

    def test_downloaded_when_nowhere(self):
        models = self.tmp / "models"
        d = models / "DeepSeek-V4.1-Flash-1214-GGUF" / "UD-IQ3_S"
        d.mkdir(parents=True)
        got = {}

        def offer(a, what, where, files, m):
            got.update(what=what, where=where, repo=m["repo"], rev=m["revision"], n=len(files))
            return False
        self.assertFalse(maya.ds4_1214_tables_there(d, models))
        with patch.object(maya, "offer_download", side_effect=offer):
            self.assertIsNone(maya.ds4_1214_tables_step(SimpleNamespace(), d, models))
        self.assertEqual(got["where"], d.parent / "Engram-Q6_K")
        self.assertEqual((got["repo"], got["n"]), ("peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF", 2))
        self.assertEqual(got["rev"], manifest()["unsloth"]["side"]["revision"])


class ModelsPage(unittest.TestCase):
    def test_rows_and_setup_command(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        cat = {r["id"]: r for r in model_pull.catalog(tmp, {}, {"backend": "cuda"}, [86], other_sizes={})}
        for k in maya.DS4_1214_UD:
            ident = f"deepseek-{k}"
            if k in maya.DS4_BY_HAND:
                self.assertNotIn(ident, cat)
                continue
            self.assertEqual((cat[ident]["by"], cat[ident]["group"]), ("unsloth", "other"))
            self.assertTrue(cat[ident]["name"].startswith("DeepSeek V4.1 1214 · unsloth UD-"))
            cmd = model_pull.setup_command(ident, {})
            self.assertEqual(cmd[cmd.index("--model") + 1], Q.setup_id("deepseek", k))
            self.assertNotIn("--ds4-quant", cmd)
        self.assertGreater(model_pull._other_sizes().get("deepseek-1214-gguf-iq1_m", 0), 280)   # (140 + 161 tables)


if __name__ == "__main__":
    unittest.main()
