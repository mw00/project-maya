"""tools/test_setup_ds1214_unsloth.py - unsloth's GGUFs of DeepSeek-V4.1-Flash-1214 in the setup: the pinned manifest,
names and ids, the files and folders, Maya's n-gram tables, drafter and vision tower beside them, the list (CPU only)."""
from __future__ import annotations

import contextlib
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
        # the Maya-XS part of the manifest is its own filler's (tools/ds4/fill_ds1214_pins.py): placeholders or a commit
        self.assertRegex(manifest()["revision"], r"^(TBD.*|[0-9a-f]{40})$")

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
        self.assertEqual(Q.resolve("deepseek-1214"), ("deepseek", Q.DS4_1214_MODEL_KEY))   # (the model: files asked)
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

    def test_listed_smallest_first_and_low_bit_unlisted(self):
        """The owner, 17 Dec 2026: unsloth's low- and 3-bit 1214 GGUFs (IQ1/IQ2/Q2_K_XL/IQ3/Q3_K_XL) are unlisted from
        pickers while Q4..Q8 stay listed smallest first; all nine keep pins and work when added by name."""
        self.assertEqual(maya.DS4_1214_RETIRED,
                         ("1214-gguf-iq1_s", "1214-gguf-iq1_m", "1214-gguf-iq2_xxs", "1214-gguf-q2_k_xl",
                          "1214-gguf-iq3_xxs", "1214-gguf-iq3_s", "1214-gguf-q3_k_xl"))
        self.assertEqual(maya.DS4_1214_UD_LISTED, ("1214-gguf-q4", "1214-gguf-q8"))
        self.assertEqual(set(maya.DS4_1214_UD_LISTED) | set(maya.DS4_1214_RETIRED), set(maya.DS4_1214_UD))
        self.assertEqual(maya.ds4_1214_ud_offered(), list(maya.DS4_1214_UD_LISTED))
        self.assertEqual(maya.ds4_1214_ud_span(), "UD-Q4_K_XL to UD-Q8_K_XL")
        mem = [maya.ds4_memory_gb(k) for k in maya.DS4_1214_UD_LISTED]
        self.assertEqual(mem, sorted(mem))   # (a ladder of sizes)
        man = manifest()["unsloth"]["quants"]
        for k in maya.DS4_1214_RETIRED:
            name = maya.DS4_1214_UD[k]
            self.assertIs(man[name].get("listed"), False, name)
            self.assertTrue(man[name].get("files"), name)
        for k in maya.DS4_1214_UD_LISTED:
            name = maya.DS4_1214_UD[k]
            self.assertIsNot(man[name].get("listed"), False, name)
        self.assertFalse(set(maya.DS4_BY_HAND) & set(maya.DS4_1214_UD))
        self.assertEqual(maya.DS4_BY_HAND, ("gguf-q4",))   # (1017's UD-Q4_K_XL as before)


class ChooseFiles(unittest.TestCase):
    def a(self, **kw):
        return SimpleNamespace(**{"ds4_quant": None, "ds4_1214": True, "yes": True, "check": False, "backend": None,
                                  **kw})

    def test_1214_list_recommends_what_fits(self):
        with patch.object(maya, "setup_gpus", return_value=[{"index": 0, "vram_gb": 24.0}]), \
                patch.object(maya, "mem_gb", return_value=(192.0, 180.0)), \
                patch.object(maya, "choose", side_effect=lambda t, intro, rows, d, yes: d) as ch:
            k = maya.choose_ds4_quant(self.a(), {})
        own = [k for k in maya.DS4_1214_MAYA if maya.ds4_maya_published(k)]
        self.assertIn(k, own) if own else self.assertIn(k, maya.DS4_1214_UD_LISTED)
        rows = ch.call_args[0][2]
        self.assertEqual(len(rows), len(maya.DS4_1214_UD_LISTED) + len(maya.DS4_1214_EXL3) + len(own))
        self.assertTrue(all("DeepSeek V4.1 1214" in r[0] for r in rows))
        for hidden in ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-Q2_K_XL", "UD-IQ3_XXS", "UD-IQ3_S", "UD-Q3_K_XL"):
            self.assertFalse(any(hidden in r[0] for r in rows), (hidden, rows))
        self.assertLess(maya.ds4_memory_gb(k), 216)

    def test_given_quant_and_1017_list_untouched(self):
        warns = []
        with patch.object(maya, "warn", warns.append):
            self.assertEqual(maya.choose_ds4_quant(self.a(ds4_quant="1214-gguf-q2_k_xl"), {}), "1214-gguf-q2_k_xl")
        self.assertEqual(len(warns), 1)
        self.assertIn("not in the picker any more; added because you asked for it by name", warns[0])
        with patch.object(maya, "setup_gpus", return_value=[]), patch.object(maya, "mem_gb", return_value=(0.0, 0.0)), \
                patch.object(maya.S, "gpus", return_value=[]), \
                patch.object(maya, "choose", side_effect=lambda t, intro, rows, d, yes: d) as ch:
            maya.choose_ds4_quant(self.a(ds4_1214=False), {})
        self.assertFalse(any("1214" in r[0] for r in ch.call_args[0][2]))   # (1017's list: no 1214 files in it)

    def test_unlisted_1214_existing_config_and_manual_paths(self):
        for k in maya.DS4_1214_RETIRED:
            # Explicit --model / --ds4-quant accepted with the plain notice
            ident = Q.setup_id("deepseek", k)
            a = SimpleNamespace(model=ident, ds4_quant=None, mm3_quant=None)
            self.assertIsNone(maya.model_option(a), ident)
            self.assertEqual(a.ds4_quant, k)
            warns = []
            with patch.object(maya, "warn", warns.append):
                self.assertEqual(maya.choose_ds4_quant(self.a(ds4_quant=k), {}), k)
            self.assertEqual(len(warns), 1)
            self.assertIn("not in the picker any more; added because you asked for it by name", warns[0])
            # Existing config stays in the 1214 picker as default
            with patch.object(maya, "setup_gpus", return_value=[{"index": 0, "vram_gb": 24.0}]), \
                    patch.object(maya, "mem_gb", return_value=(192.0, 180.0)), \
                    patch.object(maya, "choose", side_effect=lambda t, intro, rows, d, yes: d) as ch:
                self.assertEqual(maya.choose_ds4_quant(self.a(), {"installer": {"ds4_quant": k}}), k)
            self.assertTrue(any(maya.DS4_1214_UD[k] in r[0] for r in ch.call_args[0][2]))
            # Existing install start notice
            note = Q.retired_notice({"installer": {"family": "deepseek", "ds4_quant": k}})
            self.assertIsNotNone(note)
            self.assertIn("no longer listed in the setup picker or the Models page", note)
        # import_catalog still includes unlisted 1214 variants for --import-model
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        labels = {e["label"] for e in maya.import_catalog(tmp)}
        for k in maya.DS4_1214_RETIRED:
            self.assertIn(f"DeepSeek-V4.1-Flash-1214-GGUF/{maya.DS4_1214_UD[k]}", labels)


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
        rows = [r["id"] for r in cat.values() if r.get("section") == model_pull.DS4_1214_SECTION]
        own = [Q.setup_id("deepseek", k) for k in maya.DS4_1214_MAYA if maya.ds4_maya_published(k)]
        self.assertEqual(rows, own + [Q.setup_id("deepseek", k) for k in maya.DS4_1214_UD_LISTED]
                         + [Q.setup_id("deepseek", k) for k in maya.DS4_1214_EXL3])
        for k in maya.DS4_1214_UD_LISTED:
            ident = Q.setup_id("deepseek", k)
            self.assertEqual((cat[ident]["by"], cat[ident]["group"]), ("unsloth", "other"))
            self.assertTrue(cat[ident]["name"].startswith("DeepSeek V4.1 1214 · unsloth UD-"))
            cmd = model_pull.setup_command(ident, {})
            self.assertEqual(cmd[cmd.index("--model") + 1], Q.setup_id("deepseek", k))
            self.assertNotIn("--ds4-quant", cmd)
        for k in maya.DS4_1214_EXL3:
            ident = Q.setup_id("deepseek", k)
            self.assertEqual((cat[ident]["by"], cat[ident]["group"]), ("LibertAIDAI", "other"))
            self.assertTrue(cat[ident]["name"].startswith("DeepSeek V4.1 1214 · EXL3 "))
            cmd = model_pull.setup_command(ident, {})
            self.assertEqual(cmd[cmd.index("--model") + 1], ident)
            self.assertNotIn("--ds4-quant", cmd)
        for k in maya.DS4_1214_RETIRED:
            ident = Q.setup_id("deepseek", k)
            self.assertNotIn(ident, cat)
            cmd = model_pull.setup_command(ident, {})
            self.assertEqual(cmd[cmd.index("--model") + 1], ident)
        self.assertGreater(model_pull._other_sizes().get("deepseek-1214-ud-q4_k_xl", 0), 450)   # (298 + 161 tables)
        self.assertGreater(model_pull._other_sizes().get("deepseek-1214-exl3-2.9bpw", 0), 410)
        self.assertGreater(model_pull._other_sizes().get("deepseek-1214-exl3-3.5bpw", 0), 460)


if __name__ == "__main__":
    unittest.main()


class SideFilesFromMayasRepo(unittest.TestCase):
    """The owner, 15 Dec 2026: for unsloth's GGUFs, the n-gram tables, vision tower and drafter the setup downloads come
    from Maya's repo, not theirs.  The whole setup run for each variant, every download it would make captured."""

    def run_setup(self, quant: str, tmp: Path, keep_pack: bool = False) -> list:
        got = []
        models = tmp / "models"
        models.mkdir(parents=True, exist_ok=True)

        def offer(a, what, where, files, m):
            got.append(("download", what, m["repo"], m["revision"], sorted(m["files"])))
            return True

        def model_step(a, d, m, announce=True):
            got.append(("model", "model files", m["repo"], m["revision"], sorted(m["files"])))
            d.mkdir(parents=True, exist_ok=True)
            return [d / n for n in m["files"]]

        def preflight(a, q, d, shards, m=None, **kw):
            got.append(("preflight", q, m["repo"], m["revision"], sorted(m["files"])))
            return True
        a = SimpleNamespace(ds4_quant=quant, ds4_1214=False, yes=True, check=False, backend=None, models_dir=str(models),
                            model_dir=None, download_model=True, rebuild=False, parallel=None, no_vision=False,
                            repack=False, port=None)
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 24.0}]}
        with patch.object(maya, "check_pc", return_value=pc), patch.object(maya, "mem_gb", return_value=(192.0, 180.0)), \
                patch.object(maya, "choose_context", return_value=65536), \
                patch.object(maya, "check_build_disk_space"), patch.object(maya, "tools_step"), \
                patch.object(maya, "build_step", return_value={}), patch.object(maya, "mixed_builds"), \
                patch.object(maya, "preflight_download", side_effect=preflight), \
                patch.object(maya, "ds4_model_step", side_effect=model_step), \
                patch.object(maya, "offer_download", side_effect=offer), \
                patch.object(maya, "sha256_checked", return_value=True), \
                patch.object(maya, "ds4_vision_blocker", return_value=None), \
                (contextlib.nullcontext() if keep_pack else patch.object(maya, "ds4_pack_step", return_value=tmp / "pack")), \
                patch.object(maya, "ds4_pack_has_vision", return_value=True), \
                patch.object(maya, "ds4_table_dupes", return_value=[]), \
                patch.object(maya, "write_config_ds4", return_value=tmp / "cfg.json"), \
                patch.object(maya, "ablate_step"), patch.object(maya.CDS, "has_drafter", return_value=False):
            maya.set_up_ds4(a, {})
        return got

    def test_their_table_file_on_disk_is_never_used(self):
        """A folder that already holds unsloth's own table file whole (copied by hand): still left out, Maya's read."""
        un = manifest()["unsloth"]
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        q = un["quants"]["UD-IQ1_S"]
        d = tmp / "models" / "DeepSeek-V4.1-Flash-1214-GGUF" / "UD-IQ1_S"
        d.mkdir(parents=True)
        table = d / Path(q["table"]).name
        with table.open("wb") as f:
            f.truncate(q["files"][q["table"]][0])   # (sparse: its size alone)
        packs = []
        with patch.object(maya, "ds4_pack_step", side_effect=lambda *a, **k: packs.append(k) or tmp / "pack"):
            got = self.run_setup("1214-gguf-iq1_s", tmp, keep_pack=True)
        self.assertTrue(packs)
        self.assertEqual(packs[0]["without"], [table.name])
        self.assertEqual(packs[0]["engram"], d.parent / "Engram-Q6_K")
        self.assertIn(("download", "the n-gram tables"), [(g[0], g[1]) for g in got])

    def test_every_variant_downloads_only_its_model_files_from_unsloth(self):
        un = manifest()["unsloth"]
        side = un["side"]
        for k, name in maya.DS4_1214_UD.items():
            with self.subTest(variant=name):
                tmp = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, tmp, True)
                got = self.run_setup(k, tmp)
                q = un["quants"][name]
                table = Path(q["table"]).name
                theirs = [g for g in got if g[2] == un["repo"]]
                ours = [g for g in got if g[2] == side["repo"]]
                self.assertEqual(len(theirs) + len(ours), len(got), got)   # (no third repo)
                for g in theirs:   # (their model files only, at the pinned revision: never their table shard)
                    self.assertEqual(g[3], un["revision"])
                    self.assertNotIn(table, g[4])
                    self.assertEqual(set(g[4]), {Path(r).name for r in q["files"]} - {table})
                    self.assertNotIn(g[0], ("download",))   # (nothing else of theirs is offered for download)
                whats = {g[1] for g in ours if g[0] == "download"}
                self.assertEqual(whats, {"the n-gram tables", "the DSpark drafter", "the vision tower"})
                for g in ours:
                    self.assertEqual(g[3], side["revision"])
                files = {f for g in ours for f in g[4]}
                self.assertEqual(files, {Path(r).name for part in ("tables", "drafter", "vision")
                                         for r in side[part]["files"]})
                self.assertIn(k, maya.DS4_1214_UD_ALL)   # (every variant set up here is a known 1214 unsloth quant)


class Maya1214FirstAndRecommended(unittest.TestCase):
    """The owner, 15 Dec 2026: Maya's own 1214 GGUF always on top and recommended; unsloth's below."""

    def choose(self, xs: bool, prev: dict | None = None, ram: float = 512.0, s: bool = False, m: bool = False,
               vram: float = 96.0):
        got = {}

        def pick(t, intro, rows, d, yes):
            got.update(rows=rows, default=d, intro=intro)
            return d
        real = maya.ds4_maya_published
        xs_model = {"download_gb": 322.9, "files": {}, "sha256": {}, "repo": "peasantsmith/x", "revision": "r"}
        s_model = {"download_gb": 310.6, "files": {}, "sha256": {}, "repo": "peasantsmith/x", "revision": "r2"}
        m_model = {"download_gb": 333.2, "files": {}, "sha256": {}, "repo": "peasantsmith/x", "revision": "r3"}
        pub = {"1214-maya-xs": xs, "1214-maya-s": s, "1214-maya-m": m}
        mods = {"1214-maya-xs": xs_model, "1214-maya-s": s_model, "1214-maya-m": m_model}
        with patch.object(maya, "ds4_maya_published", side_effect=lambda k: pub[k] if k in pub else real(k)), \
                patch.object(maya, "ds4_gguf_model", side_effect=lambda k: mods[k] if k in mods
                             else GGUF_MODEL(k)), \
                patch.object(maya, "setup_gpus", return_value=[{"index": 0, "vram_gb": vram}]), \
                patch.object(maya, "mem_gb", return_value=(ram, ram - 10)), \
                patch.object(maya, "choose", side_effect=pick):
            k = maya.choose_ds4_1214_quant(SimpleNamespace(yes=True, check=False), prev or {})
        return k, got

    def test_maya_xs_first_recommended_default_whatever_the_memory(self):
        for ram in (64.0, 512.0):
            k, got = self.choose(True, ram=ram, s=False)
            self.assertEqual(k, "1214-maya-xs")
            self.assertEqual(got["default"], 0)
            self.assertEqual(got["rows"][0][0].split(" (")[0], "DeepSeek V4.1 1214 · Maya-XS")
            self.assertEqual(got["rows"][0][1], "recommended")
            self.assertIn("dense Q6_K", got["rows"][0][2])
            self.assertTrue(all(r[1] is None for r in got["rows"][1:]))
            self.assertEqual(len(got["rows"]), 1 + len(maya.DS4_1214_UD_LISTED) + len(maya.DS4_1214_EXL3))

    def test_maya_s_fit_choice_when_both_published(self):
        # 128 GB PC (24 GB VRAM + 96 GB RAM): Maya-XS fits, Maya-S (~154 GB + KV) does not -> recommends Maya-XS
        k_small, got_small = self.choose(True, s=True, ram=96.0, vram=24.0)
        self.assertEqual(k_small, "1214-maya-xs")
        self.assertEqual(got_small["default"], 0)
        self.assertEqual(got_small["rows"][0][1], "recommended")
        self.assertIsNone(got_small["rows"][1][1])
        self.assertEqual(got_small["rows"][1][0].split(" (")[0], "DeepSeek V4.1 1214 · Maya-S")
        self.assertEqual(len(got_small["rows"]), 2 + len(maya.DS4_1214_UD_LISTED) + len(maya.DS4_1214_EXL3))
        # 256 GB PC (96 GB VRAM + 192 GB RAM): Maya-S fits with VRAM share -> recommends Maya-S
        k_big, got_big = self.choose(True, s=True, ram=192.0, vram=96.0)
        self.assertEqual(k_big, "1214-maya-s")
        self.assertEqual(got_big["default"], 1)
        self.assertIsNone(got_big["rows"][0][1])
        self.assertEqual(got_big["rows"][1][1], "recommended")
        self.assertIn("149 GB", got_big["rows"][1][2])

    def test_maya_m_fit_choice_when_all_three_published(self):
        # 256 GB PC (96 GB VRAM + 192 GB RAM): Maya-M (~177 GB) fits -> recommends Maya-M
        k_m, got_m = self.choose(True, s=True, m=True, ram=192.0, vram=96.0)
        self.assertEqual(k_m, "1214-maya-m")
        self.assertEqual(got_m["default"], 2)
        self.assertIsNone(got_m["rows"][0][1])
        self.assertIsNone(got_m["rows"][1][1])
        self.assertEqual(got_m["rows"][2][1], "recommended")
        self.assertEqual(got_m["rows"][2][0].split(" (")[0], "DeepSeek V4.1 1214 · Maya-M")
        self.assertIn("172 GB", got_m["rows"][2][2])
        self.assertEqual(len(got_m["rows"]), 3 + len(maya.DS4_1214_UD_LISTED) + len(maya.DS4_1214_EXL3))
        # 192 GB PC (32 GB VRAM + 160 GB RAM): Maya-S fits (~154 GB), Maya-M (~177 GB) does not -> recommends Maya-S
        k_s, got_s = self.choose(True, s=True, m=True, ram=160.0, vram=32.0)
        self.assertEqual(k_s, "1214-maya-s")
        self.assertEqual(got_s["default"], 1)
        self.assertEqual(got_s["rows"][1][1], "recommended")
        self.assertIsNone(got_s["rows"][2][1])

    def test_a_file_set_up_before_stays_the_default(self):
        prev = {"installer": {"ds4_quant": "1214-gguf-q2_k_xl"}}
        k, got = self.choose(True, prev=prev)
        self.assertEqual(k, "1214-gguf-q2_k_xl")   # (set up before: the default on a re-run)
        self.assertEqual(got["rows"][0][1], "recommended")   # (Maya-XS still marked)

    def test_before_maya_xs_is_published(self):
        k, got = self.choose(False, ram=192.0)
        self.assertIn(k, maya.DS4_1214_UD_LISTED + maya.DS4_1214_EXL3)
        self.assertTrue(all(r[1] is None for r in got["rows"]))   # (nothing is marked recommended)
        self.assertTrue(any("not published yet" in line for line in got["intro"]))

    def test_1017_list_never_holds_a_1214_file(self):
        rows = []
        with patch.object(maya, "ds4_maya_published", return_value=True), \
                patch.object(maya, "setup_gpus", return_value=[]), patch.object(maya, "mem_gb", return_value=(0.0, 0.0)), \
                patch.object(maya.S, "gpus", return_value=[]), \
                patch.object(maya, "ds4_gguf_model", side_effect=lambda k: {"download_gb": 100.0, "files": {}}), \
                patch.object(maya, "choose", side_effect=lambda t, i, r, d, y: rows.extend(r) or d):
            maya.choose_ds4_quant(SimpleNamespace(ds4_quant=None, ds4_1214=False, yes=True, check=False, backend=None),
                                  {})
        self.assertTrue(rows)
        self.assertFalse(any("1214" in r[0] for r in rows), [r[0] for r in rows])

    def test_model_name(self):
        a = SimpleNamespace(model="deepseek-1214", ds4_quant=None)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual((a.model, a.ds4_1214), (maya.DS4, True))   # (the 1214 list is asked next)
        a = SimpleNamespace(model="DeepSeek-V4.1-Flash-1214", ds4_quant="gguf-q8")
        self.assertIn("is a file of DeepSeek-V4.1-Flash-1017", maya.model_option(a))
        a = SimpleNamespace(model="deepseek-1214-ud-iq3_s", ds4_quant=None)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(a.ds4_quant, "1214-gguf-iq3_s")

    def test_models_page_section(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        xs = {"download_gb": 322.9}
        ms = {"download_gb": 310.6}
        mm = {"download_gb": 333.2}
        fake_1214 = {"1214-maya-xs": xs, "1214-maya-s": ms, "1214-maya-m": mm}
        with patch.object(model_pull, "_ds4_1214_download", side_effect=fake_1214.get):
            cat = model_pull.catalog(tmp, {}, {"backend": "cuda"}, [86], other_sizes={})
        sec = [r for r in cat if r.get("section") == model_pull.DS4_1214_SECTION]
        self.assertEqual(sec[0]["id"], "deepseek-1214-maya-xs")
        self.assertTrue(sec[0]["recommended"])
        self.assertEqual(sec[1]["id"], "deepseek-1214-maya-s")
        self.assertEqual(sec[1]["group"], "maya")
        self.assertFalse(sec[1].get("recommended"))
        self.assertEqual(sec[2]["id"], "deepseek-1214-maya-m")
        self.assertEqual(sec[2]["group"], "maya")
        self.assertFalse(sec[2].get("recommended"))
        self.assertEqual({r["group"] for r in sec[3:]}, {"other"})
        self.assertFalse(any(r.get("recommended") for r in sec[3:]))
        self.assertFalse(any("1214" in r["name"] for r in cat if r.get("section") != model_pull.DS4_1214_SECTION))
        js = (ROOT / "serve" / "web" / "models.js").read_text(encoding="utf-8")
        self.assertIn('c.section === "deepseek-1214"', js)
        self.assertIn("<b class=\"mdl-add__group\">DeepSeek-V4.1-Flash-1214</b>", js)


GGUF_MODEL = maya.ds4_gguf_model


class RevisionFallback(unittest.TestCase):
    """A third-party publisher rewrote its repo's history (unsloth, 15 Dec 2026): the pinned revision answers 404.  The
    downloader takes the same path from main only when the Hub names the pinned size and sha256 there; else it stops
    before any byte is downloaded.  The owner's own repo never falls back."""

    def entry(self, repo="unsloth/DeepSeek-V4.1-Flash-1214-GGUF"):
        return {"repo": repo, "revision": "a" * 40, "folder": "UD-IQ1_S", "files": {"f-00002-of-00005.gguf": 1000},
                "sha256": {"f-00002-of-00005.gguf": "b" * 64}, "about": "x", "download_gb": 1e-6}

    def heads(self, main_size=1000, main_sha="b" * 64, pinned=404):
        asked = []

        def head(url, token=None):
            asked.append(url)
            if "/resolve/main/" in url:
                return 302, {"x-linked-size": str(main_size), "x-linked-etag": f'"{main_sha}"'}
            return pinned, {"x-error-code": "EntryNotFound"} if pinned == 404 else {}
        return head, asked

    def run_offer(self, m, head):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        s = tmp / "f-00002-of-00005.gguf"
        got = {}

        def fetch(mm, shards, missing, urls):
            got["urls"] = dict(urls)
            for f in missing:
                f.write_bytes(b"x" * 1000)
        a = SimpleNamespace(_download_confirmed={(str(tmp), (s.name,))}, download_model=True, yes=True)
        with patch.object(maya, "hf_head", side_effect=head), patch.object(maya, "fetch_files", side_effect=fetch), \
                patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                patch.object(maya, "sha256_checked", return_value=True):
            r = maya.offer_download(a, "q", tmp, [s], m)
        _, stage_s, _ = maya._download_target_info(s)
        if r:
            self.assertEqual(s.read_bytes(), b"x" * 1000)
        return r, got, stage_s

    def test_same_bytes_on_main_accepted(self):
        head, asked = self.heads()
        r, got, s = self.run_offer(self.entry(), head)
        self.assertTrue(r)
        self.assertIn("/resolve/main/UD-IQ1_S/f-00002-of-00005.gguf", got["urls"][s])

    def test_changed_bytes_refused_before_any_download(self):
        for kw in ({"main_sha": "c" * 64}, {"main_size": 999}):
            with self.subTest(**kw):
                head, asked = self.heads(**kw)
                with self.assertRaises(SystemExit):
                    self.run_offer(self.entry(), head)

    def test_pinned_revision_there_no_fallback(self):
        head, asked = self.heads(pinned=302)
        r, got, s = self.run_offer(self.entry(), head)
        self.assertIn("/resolve/" + "a" * 40 + "/", got["urls"][s])
        self.assertFalse(any("/resolve/main/" in u for u in asked))

    def test_owner_repo_never_falls_back(self):
        head, asked = self.heads()
        m = self.entry(repo="peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF")
        r, got, s = self.run_offer(m, head)
        self.assertEqual(asked, [])   # (not even asked: a missing revision there stays the download's own error)
        self.assertIn("/resolve/" + "a" * 40 + "/", got["urls"][s])
