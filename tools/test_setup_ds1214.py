"""tools/test_setup_ds1214.py - DeepSeek-V4.1-Flash-1214 setup, picker, pins filler, and 1017 isolation (CPU only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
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
import fill_ds1214_pins as F  # noqa: E402
from serve import model_pull  # noqa: E402


def _fake_hub_http(manifest: dict, omit: set[str] | None = None):
    omit = omit or set()
    sha = "a" * 40
    small_payloads = {
        "dspark/dspark-xs2.json": b'{"tensors":[]}\n',
        "vision/vision.json": b'{"config":{"vision.num_hidden_layers":27},"tensors":[]}\n',
    }
    tree = []
    idx = 0
    for q in (manifest.get("quants") or {}).values():
        for rel in q.get("files") or {}:
            if rel in omit:
                continue
            idx += 1
            size = 47_000_000_000 if idx <= 3 else (80_641_295_472 if idx == 4 else 80_643_503_412)
            tree.append({"type": "file", "path": rel, "size": size,
                         "lfs": {"oid": f"{idx:064x}", "size": size}})
        for rel in (q.get("drafter") or {}).get("files") or {}:
            if rel in omit:
                continue
            if rel in small_payloads:
                tree.append({"type": "file", "path": rel, "size": len(small_payloads[rel])})
            else:
                tree.append({"type": "file", "path": rel, "size": 4_251_725_568,
                             "lfs": {"oid": "b" * 64, "size": 4_251_725_568}})
    for rel in (manifest.get("vision") or {}).get("files") or {}:
        if rel in omit:
            continue
        if rel in small_payloads:
            tree.append({"type": "file", "path": rel, "size": len(small_payloads[rel])})
        else:
            tree.append({"type": "file", "path": rel, "size": 970_500_000,
                         "lfs": {"oid": "c" * 64, "size": 970_500_000}})

    def http_get(url: str, token: str | None = None, timeout: float = 30.0) -> bytes:
        if "/api/models/" in url and "/tree/" in url:
            return json.dumps(tree).encode("utf-8")
        if "/api/models/" in url:
            return json.dumps({"sha": sha}).encode("utf-8")
        for rel, body in small_payloads.items():
            if url.endswith("/" + rel):
                return body
        raise AssertionError(f"unexpected url: {url}")

    return sha, small_payloads, http_get


class DeepSeek1214NamingAndAliases(unittest.TestCase):
    def test_names_ids_and_aliases(self):
        self.assertEqual(Q.full_name("deepseek", "1214-maya-xs"), "DeepSeek-V4.1-Flash-1214-Maya-XS")
        self.assertEqual(Q.shown("deepseek", "1214-maya-xs"), "DeepSeek V4.1 1214 · Maya-XS")
        self.assertEqual(Q.setup_id("deepseek", "1214-maya-xs"), "deepseek-1214-maya-xs")
        self.assertEqual(Q.config_stem("deepseek", "1214-maya-xs"), "maya-deepseek-1214-maya-xs")
        for alias in (
            "deepseek-1214-maya-xs",
            "DeepSeek-V4.1-Flash-1214-Maya-XS",
            "ds1214-maya-xs",
        ):
            self.assertEqual(Q.resolve(alias), ("deepseek", "1214-maya-xs"), alias)
        self.assertEqual(Q.full_name("deepseek", "1214-maya-s"), "DeepSeek-V4.1-Flash-1214-Maya-S")
        self.assertEqual(Q.shown("deepseek", "1214-maya-s"), "DeepSeek V4.1 1214 · Maya-S")
        self.assertEqual(Q.setup_id("deepseek", "1214-maya-s"), "deepseek-1214-maya-s")
        self.assertEqual(Q.config_stem("deepseek", "1214-maya-s"), "maya-deepseek-1214-maya-s")
        for alias in (
            "deepseek-1214-maya-s",
            "DeepSeek-V4.1-Flash-1214-Maya-S",
            "ds1214-maya-s",
        ):
            self.assertEqual(Q.resolve(alias), ("deepseek", "1214-maya-s"), alias)
        self.assertEqual(Q.full_name("deepseek", "1214-maya-m"), "DeepSeek-V4.1-Flash-1214-Maya-M")
        self.assertEqual(Q.shown("deepseek", "1214-maya-m"), "DeepSeek V4.1 1214 · Maya-M")
        self.assertEqual(Q.setup_id("deepseek", "1214-maya-m"), "deepseek-1214-maya-m")
        self.assertEqual(Q.config_stem("deepseek", "1214-maya-m"), "maya-deepseek-1214-maya-m")
        for alias in (
            "deepseek-1214-maya-m",
            "DeepSeek-V4.1-Flash-1214-Maya-M",
            "deepseek-v4.1-1214-maya-m",
            "ds1214-maya-m",
        ):
            self.assertEqual(Q.resolve(alias), ("deepseek", "1214-maya-m"), alias)
        # the model by its own names: the model, its files asked - Maya-XS first and recommended (the owner, 15 Dec)
        for alias in ("deepseek-v4.1-flash-1214", "deepseek-v4.1-1214", "deepseek-1214", "ds1214"):
            self.assertEqual(Q.resolve(alias), ("deepseek", Q.DS4_1214_MODEL_KEY), alias)

    def test_1017_names_and_configs_untouched(self):
        self.assertEqual(Q.full_name("deepseek", "maya-xs"), "DeepSeek-V4.1-Flash-1017-Maya-XS")
        self.assertEqual(Q.shown("deepseek", "maya-xs"), "DeepSeek V4.1 · Maya-XS")
        self.assertEqual(Q.resolve("deepseek-maya-xs"), ("deepseek", "maya-xs"))
        self.assertEqual(Q.resolve("DeepSeek-V4.1-Flash-1017"), ("deepseek", None))
        self.assertIsNone(Q.config_stem("deepseek", "maya-xs"))


class DeepSeek1214ManifestAndPins(unittest.TestCase):
    def test_committed_manifest_placeholders_or_complete_pins(self):
        man = json.loads(maya.DS4_1214_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(man["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF")
        files = man["quants"]["Maya-XS"]["files"]
        self.assertEqual(len(files), 5)
        self.assertEqual(files["Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00004-of-00005.gguf"][0], 80641295472)
        self.assertEqual(files["Maya-XS/DeepSeek-V4.1-Flash-1214-Maya-XS-IQ1_S-00005-of-00005.gguf"][0], 80643503412)
        pinned = lambda fm: all(isinstance(v[0], int) and v[0] > 0 and len(str(v[1])) == 64 for v in fm.values())
        complete = not man["revision"].startswith("TBD") and pinned(files) and \
            pinned(man["quants"]["Maya-XS"]["drafter"]["files"]) and pinned(man["vision"]["files"])
        if complete:
            # (pinned by tools/ds4/fill_ds1214_pins.py after the upload: every file, the drafter and the tower ready)
            self.assertTrue(maya.ds4_maya_published("1214-maya-xs"))
            self.assertIsNotNone(maya.ds4_quant_drafter("1214-maya-xs"))
            self.assertIsNotNone(maya.ds4_vision_1214_model())
            self.assertEqual(maya.ds4_gguf_model("1214-maya-xs")["revision"], man["revision"])
            # Maya-S: 6-shard split pinned at its own revision while Maya-XS stays at man["revision"]
            s_q = man["quants"]["Maya-S"]
            self.assertEqual(len(s_q["files"]), 6)
            self.assertTrue(maya.ds4_maya_published("1214-maya-s"))
            s_mod = maya.ds4_gguf_model("1214-maya-s")
            self.assertEqual(s_mod["revision"], s_q["revision"])
            self.assertEqual(len(s_mod["files"]), 6)
            self.assertEqual(maya.ds4_memory_gb("1214-maya-s"), 154.0)
            s_dr = maya.ds4_quant_drafter("1214-maya-s")
            self.assertIsNotNone(s_dr)
            self.assertEqual(s_dr["json"], "dspark-xs2.json")
            self.assertEqual(s_dr["sha256"], maya.ds4_quant_drafter("1214-maya-xs")["sha256"])
            # Maya-M: 6-shard IQ3_XXS split pinned at its own revision, sharing the 161 GB Q6_K tables and drafter
            m_q = man["quants"]["Maya-M"]
            self.assertEqual(len(m_q["files"]), 6)
            self.assertTrue(maya.ds4_maya_published("1214-maya-m"))
            m_mod = maya.ds4_gguf_model("1214-maya-m")
            self.assertEqual(m_mod["revision"], m_q["revision"])
            self.assertEqual(len(m_mod["files"]), 6)
            self.assertEqual(maya.ds4_memory_gb("1214-maya-m"), 177.0)
            m_tbl = maya.ds4_1214_maya_table_files("1214-maya-m")
            self.assertEqual(len(m_tbl), 2)
            self.assertEqual(sorted(v[0] for v in m_tbl.values()), [80641295472, 80643503412])
            m_dr = maya.ds4_quant_drafter("1214-maya-m")
            self.assertIsNotNone(m_dr)
            self.assertEqual(m_dr["json"], "dspark-xs2.json")
            self.assertEqual(m_dr["sha256"], maya.ds4_quant_drafter("1214-maya-xs")["sha256"])
            return
        self.assertFalse(maya.ds4_maya_published("1214-maya-xs"))   # (placeholders, or some files not pinned yet)
        if man["revision"].startswith("TBD"):
            self.assertIsNone(maya.ds4_quant_drafter("1214-maya-xs"))
            self.assertIsNone(maya.ds4_vision_1214_model())
        with self.assertRaises(SystemExit):
            maya.ds4_gguf_model("1214-maya-xs")

    def test_maya_xs_descriptions_name_its_dense_format(self):
        """Maya-XS 1214's dense weights are Q6_K: no setup text or manifest line may say Q8_0 for them."""
        man = json.loads(maya.DS4_1214_MANIFEST.read_text(encoding="utf-8"))
        about = man["quants"]["Maya-XS"]["about"]
        self.assertIn("dense weights Q6_K", about)
        self.assertNotIn("Q8_0", about)
        src = (ROOT / "maya.py").read_text(encoding="utf-8")
        self.assertNotIn("dense Q8_0, n-gram", src)

    def test_model_step_names_the_1214_checkpoint(self):
        """Step 5's heading and line name the checkpoint set up (1214), not 1017's."""
        said = []
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        for about, want in ((f"{maya.DS4_1214} Maya-XS, Maya's quant", maya.DS4_1214), ("unsloth's GGUF", maya.DS4)):
            said.clear()
            m = {"about": about, "format": "ds4-gguf", "folder": "Maya-XS", "files": {}, "sha256": {}}
            with patch.object(maya, "step", side_effect=lambda n, t: said.append(t)), \
                    patch.object(maya, "ok", side_effect=lambda t: said.append(t)):
                maya.ds4_model_step(SimpleNamespace(), d, m)
            self.assertEqual(said[0], f"the model ({want})")
            self.assertTrue(said[1].startswith(f"{want} (Maya-XS)"), said[1])

    def test_balanced_is_the_default_of_maya_xs_1214_alone(self):
        """The web page's Balanced preset is 1214 Maya-XS's default sampling; unsloth's 1214 files, 1017's Maya-XS and
        the other DeepSeek files keep DeepSeek's own; a request's own values are not touched (the server's rule)."""
        balanced = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
        js = (ROOT / "serve" / "web" / "state.js").read_text(encoding="utf-8")
        self.assertIn("balanced: {temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0}", js)   # (the page's preset)
        cfg = lambda k, q: {"exe": "/m/build/maya-ds4", "args": ["--pack", "/p"],
                            "installer": {"family": "deepseek", "quant": q, "ds4_quant": k}}
        self.assertEqual(Q.model_defaults(cfg("1214-maya-xs", maya.DS4_1214)), (balanced, "high"))
        deepseek = ({"temperature": 1.0, "top_p": 1.0}, "high")
        for k, q in (("1214-maya-s", maya.DS4_1214), ("1214-maya-m", maya.DS4_1214),
                     ("1214-gguf-iq1_s", maya.DS4_1214), ("1214-gguf-q8", maya.DS4_1214), ("maya-xs", maya.DS4),
                     ("maya-s", maya.DS4), ("exl3", maya.DS4)):
            with self.subTest(quant=k):
                self.assertEqual(Q.model_defaults(cfg(k, q)), deepseek)

    def test_refusal_direction_optional_pin(self):
        """1214's refusal-direction file: a pin slot of its own, filled by fill_ds1214_pins.py when the file is on the
        Hub (then maya.ablate_pin pins its download), its placeholders kept while it is not (no ablation offered, no
        failed setup, no "missing" error)."""
        name = "DeepSeek-V4.1-Flash-1214-refusal-direction.bin"   # (its Hub name: .bin; saved locally as .gguf)
        man = json.loads(maya.DS4_1214_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(maya.ABLATE_HUB_NAMES.get("deepseek-1214"), name)
        self.assertEqual((man["ablate"]["repo"], man["ablate"]["folder"]),
                         ("peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF", "refusal-directions"))
        self.assertEqual(maya.ABLATE_DIRECTIONS["deepseek-1214"][1], man["ablate"]["repo"])
        if man["ablate"]["revision"].startswith("TBD"):
            self.assertIsNone(maya.ablate_pin("deepseek-1214", name))
        sha, _, http_get = _fake_hub_http(man)
        filled, updated, missing = F.fill_manifest(man, http_get=http_get)   # (no direction on the fake Hub)
        self.assertEqual(missing, [])
        self.assertEqual(filled["ablate"]["files"][name], man["ablate"]["files"][name])

        def with_direction(url, token=None, timeout=30.0):
            body = http_get(url, token, timeout)
            if "/tree/" in url:
                tree = json.loads(body) + [{"type": "file", "path": f"refusal-directions/{name}", "size": 28768,
                                            "lfs": {"oid": "d" * 64, "size": 28768}}]
                return json.dumps(tree).encode("utf-8")
            return body
        filled, updated, missing = F.fill_manifest(man, http_get=with_direction)
        self.assertEqual(filled["ablate"]["files"][name], [28768, "d" * 64])
        self.assertEqual(filled["ablate"]["revision"], sha)
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        path = tmp / "download_1214.json"
        path.write_text(json.dumps(filled), encoding="utf-8")
        with patch.dict(maya.ABLATE_MANIFESTS, {"deepseek-1214": path}):
            self.assertEqual(maya.ablate_pin("deepseek-1214", name), (sha, 28768, "d" * 64))

    def test_fill_ds1214_pins_fills_lfs_and_small_json_files(self):
        man = json.loads(maya.DS4_1214_MANIFEST.read_text(encoding="utf-8"))
        sha, smalls, http_get = _fake_hub_http(man)
        filled, updated, missing = F.fill_manifest(man, http_get=http_get)
        self.assertEqual(filled["revision"], sha)
        self.assertEqual(missing, [])
        expected_count = sum(len(q.get("files") or {}) + len((q.get("drafter") or {}).get("files") or {})
                             for q in (man.get("quants") or {}).values()) + len((man.get("vision") or {}).get("files") or {})
        self.assertEqual(len(updated), expected_count)
        for rel, body in smalls.items():
            section = filled["quants"]["Maya-XS"]["drafter"]["files"] if rel.startswith("dspark/") else filled["vision"]["files"]
            self.assertEqual(section[rel], [len(body), hashlib.sha256(body).hexdigest()])

        # Missing file raises by default, allowed with allow_missing=True
        _, _, http_missing = _fake_hub_http(man, omit={"vision/vision.bin"})
        with self.assertRaisesRegex(RuntimeError, "Missing files on Hub: vision/vision.bin"):
            F.fill_manifest(man, http_get=http_missing)
        partial, _, miss = F.fill_manifest(man, allow_missing=True, http_get=http_missing)
        self.assertEqual(miss, ["vision/vision.bin"])
        self.assertEqual(partial["vision"]["files"]["vision/vision.bin"], man["vision"]["files"]["vision/vision.bin"])


class DeepSeek1214SetupAndCatalog(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        man = json.loads(maya.DS4_1214_MANIFEST.read_text(encoding="utf-8"))
        _, _, http_get = _fake_hub_http(man)
        self.filled, _, _ = F.fill_manifest(man, http_get=http_get)
        self.filled_path = self.tmp / "download_1214.json"
        self.filled_path.write_text(json.dumps(self.filled, indent=1) + "\n", encoding="utf-8")

    def test_pinned_manifest_enables_model_drafter_vision_and_catalog(self):
        with patch.object(maya, "DS4_1214_MANIFEST", self.filled_path):
            self.assertTrue(maya.ds4_maya_published("1214-maya-xs"))
            m = maya.ds4_gguf_model("1214-maya-xs")
            self.assertEqual(m["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF")
            self.assertEqual(len(m["files"]), 5)
            dr = maya.ds4_quant_drafter("1214-maya-xs")
            self.assertIsNotNone(dr)
            self.assertEqual(dr["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF")
            self.assertEqual(dr["json"], "dspark-xs2.json")
            vis = maya.ds4_vision_1214_model()
            self.assertIsNotNone(vis)
            self.assertEqual(vis["repo"], "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF")
            self.assertEqual(set(vis["files"]), {"vision.bin", "vision.json"})

            cat = {r["id"]: r for r in model_pull.catalog(self.tmp, {}, {"backend": "cuda"}, [86], other_sizes={})}
            self.assertIn("deepseek-1214-maya-xs", cat)
            self.assertEqual(cat["deepseek-1214-maya-xs"]["name"], "DeepSeek V4.1 1214 · Maya-XS")
            self.assertGreater(cat["deepseek-1214-maya-xs"]["size_gb"], 290.0)
            self.assertIn("deepseek-1214-maya-s", cat)
            self.assertEqual(cat["deepseek-1214-maya-s"]["name"], "DeepSeek V4.1 1214 · Maya-S")
            self.assertGreater(cat["deepseek-1214-maya-s"]["size_gb"], 300.0)
            self.assertIn("deepseek-1214-maya-m", cat)
            self.assertEqual(cat["deepseek-1214-maya-m"]["name"], "DeepSeek V4.1 1214 · Maya-M")
            self.assertGreater(cat["deepseek-1214-maya-m"]["size_gb"], 330.0)
            self.assertIn("172 GB", cat["deepseek-1214-maya-m"]["note"])

    def test_dir_config_path_and_written_config_isolated_from_1017(self):
        models = self.tmp / "models"
        pack = models / "DeepSeek-V4.1-Flash-1214-Maya-GGUF" / "Maya-XS" / "maya-ds4"
        pack.mkdir(parents=True)
        (pack / "ds4.txt").write_text("vision.num_hidden_layers 27\nmodel_name DeepSeek-V4.1-Flash-1214-Maya-XS\n", encoding="utf-8")
        # Write a pre-existing 1017 maya-ds4.json that 1214 must NOT overwrite or inherit from
        old_1017 = self.tmp / "maya-ds4.json"
        old_1017.write_text(json.dumps({"args": ["--pack", "/old", "--dspark", "off"],
                                        "installer": {"family": "deepseek", "ds4_quant": "maya-xs"}}), encoding="utf-8")

        a = SimpleNamespace(model_dir=None, port=8080, host=None, api_key=None, env=[], no_vision=False,
                            parallel=None, mmap_experts=None, vram_reserve_mib=None, fast_prefill=None, mixed_gpus=None)
        pc = {"backend": "cuda", "gpus": [{"index": 0, "vram_gb": 32}]}

        with patch.object(maya, "ROOT", self.tmp), \
             patch.object(maya, "DS4_1214_MANIFEST", self.filled_path), \
             patch.object(maya, "write_run_script", return_value=self.tmp / "run.sh"), \
             patch.object(maya, "ds4_seed_profile", return_value=False), \
             patch.object(maya, "saved_calibration", return_value=None):
            d = maya.ds4_dir(a, models, {}, "1214-maya-xs")
            self.assertEqual(d, models / "DeepSeek-V4.1-Flash-1214-Maya-GGUF" / "Maya-XS")
            self.assertEqual(maya.ds4_config_path(pc, "1214-maya-xs"), self.tmp / "maya-deepseek-1214-maya-xs.json")
            self.assertEqual(maya.ds4_config_path({"backend": "hip", "gpus": []}, "1214-maya-xs"),
                             self.tmp / "maya-deepseek-1214-maya-xs-hip.json")
            cfg_path = maya.write_config_ds4(a, pc, {}, pack, 262144, models, d, quant="1214-maya-xs", vision=True)
            self.assertEqual(cfg_path, self.tmp / "maya-deepseek-1214-maya-xs.json")
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["model_name"], "deepseek-v4.1-flash-1214")
            self.assertEqual(cfg["sampling"], {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0})   # (Balanced)
            self.assertEqual(cfg["reasoning_effort"], "high")
            self.assertEqual(Q.model_defaults(cfg), (cfg["sampling"], "high"))   # (the Models page writes the same)
            self.assertEqual(cfg["installer"]["quant"], "DeepSeek-V4.1-Flash-1214")
            self.assertEqual(cfg["installer"]["ds4_quant"], "1214-maya-xs")
            self.assertNotIn("--dspark", cfg["args"])  # did not inherit 1017's --dspark off
            # 1017 config untouched
            self.assertEqual(json.loads(old_1017.read_text(encoding="utf-8"))["installer"]["ds4_quant"], "maya-xs")

    def test_maya_m_reuses_existing_engram_tables(self):
        models = self.tmp / "models"
        s_dir = models / f"{maya.DS4_1214}-Maya-GGUF" / "Maya-S"
        m_dir = models / f"{maya.DS4_1214}-Maya-GGUF" / "Maya-M"
        s_dir.mkdir(parents=True)
        m_dir.mkdir(parents=True)
        b1, b2 = b"engram-table-0" * 8, b"engram-table-1" * 9
        h1, h2 = hashlib.sha256(b1).hexdigest(), hashlib.sha256(b2).hexdigest()
        (s_dir / "s-00005-of-00006.gguf").write_bytes(b1)
        (s_dir / "s-00006-of-00006.gguf").write_bytes(b2)
        fake_man = {
            "quants": {
                "Maya-XS": {"files": {"Maya-XS/xs-00001-of-00005.gguf": [10, "a" * 64],
                                      "Maya-XS/xs-00004-of-00005.gguf": [len(b1), "e" * 64],
                                      "Maya-XS/xs-00005-of-00005.gguf": [len(b2), "f" * 64]}},
                "Maya-S": {"files": {"Maya-S/s-00001-of-00006.gguf": [20, "b" * 64],
                                     "Maya-S/s-00005-of-00006.gguf": [len(b1), h1],
                                     "Maya-S/s-00006-of-00006.gguf": [len(b2), h2]}},
                "Maya-M": {"files": {"Maya-M/m-00001-of-00006.gguf": [30, "c" * 64],
                                     "Maya-M/m-00005-of-00006.gguf": [len(b1), h1],
                                     "Maya-M/m-00006-of-00006.gguf": [len(b2), h2]}},
            },
            "unsloth": {"side": {"tables": {"files": {
                "Maya-XS/xs-00004-of-00005.gguf": [len(b1), "e" * 64],
                "Maya-XS/xs-00005-of-00005.gguf": [len(b2), "f" * 64],
            }}}},
        }
        mod = {
            "files": {"m-00001-of-00006.gguf": 30, "m-00005-of-00006.gguf": len(b1), "m-00006-of-00006.gguf": len(b2)},
            "sha256": {"m-00001-of-00006.gguf": "c" * 64, "m-00005-of-00006.gguf": h1, "m-00006-of-00006.gguf": h2},
            "download_gb": (30 + len(b1) + len(b2)) / 1e9,
        }
        with patch.object(maya, "read_json", return_value=fake_man), patch.object(maya, "say"):
            plan = maya.ds4_shared_tables("1214-maya-m", m_dir, models, mod)
        self.assertIsNotNone(plan)
        self.assertEqual(sorted(plan["without"]), ["m-00005-of-00006.gguf", "m-00006-of-00006.gguf"])
        self.assertEqual(list(plan["model"]["files"]), ["m-00001-of-00006.gguf"])
        self.assertEqual(set(plan["src"]), {"s-00005-of-00006.gguf", "s-00006-of-00006.gguf"})
        self.assertEqual(plan["folder"], models / f"{maya.DS4_1214}-Maya-GGUF" / "Engram-Q6_K")


if __name__ == "__main__":
    unittest.main()
