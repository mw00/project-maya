"""The setup's refusal direction (maya.ablate_step): downloaded from the model's own repo and recorded as the config's
"ablate" with --ablate FILE --ablate-default off; a repo without one, no connection or a wrong file - the setup goes
on without it (the switch stays off); an earlier copy and a file set by hand are kept."""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import ablate_fit as AF  # noqa: E402
import maya  # noqa: E402


class AblateStep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = pathlib.Path(self.tmp.name)
        self.models = self.d / "models"
        self.cfg = self.d / "maya-ds4.json"
        self.cfg.write_text(json.dumps({"installer": {"family": "deepseek"}, "args": ["--pack", "/p", "--ctx", "8192"]}))
        self.good = AF.write_direction(self.d / "good.gguf", np.ones(16), "DeepSeek-V4.1-Flash", "Maya-S", 30)
        self.other = AF.write_direction(self.d / "other.gguf", np.ones(16), "MiniMax-M3.1-Flash", "Maya-S", 30)
        self.urls = []

    def tearDown(self):
        self.tmp.cleanup()

    def curl(self, src: pathlib.Path | None, rc: int = 0):
        def run(cmd, **kw):
            self.urls.append(cmd[-1])
            if src is not None:
                pathlib.Path(cmd[cmd.index("-o") + 1]).write_bytes(src.read_bytes())
            return subprocess.CompletedProcess(cmd, rc, "", "" if rc in (0, 22) else "curl: (6) Could not resolve host")
        return patch.object(maya.subprocess, "run", side_effect=run)

    def step(self, src, rc=0):
        with self.curl(src, rc), patch.object(maya.shutil, "which", return_value="curl"), patch.object(maya, "ok"):
            maya.ablate_step(self.cfg, "deepseek", self.models)
        return json.loads(self.cfg.read_text())

    def test_downloaded_and_recorded_off_by_default(self):
        cfg = self.step(self.good)
        f = self.models / "refusal-directions" / "DeepSeek-V4.1-Flash-refusal-direction.gguf"
        self.assertTrue(f.is_file())
        self.assertEqual(self.urls, ["https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/resolve/main/"
                                     "refusal-directions/DeepSeek-V4.1-Flash-refusal-direction.gguf"])
        self.assertEqual(cfg["ablate"], {"file": str(f), "model": "DeepSeek-V4.1-Flash", "fitted_on": "Maya-S"})
        a = cfg["args"]
        self.assertEqual(a[a.index("--ablate") + 1], str(f))
        self.assertEqual(a[a.index("--ablate-default") + 1], "off")
        self.assertFalse(list(f.parent.glob("*.part")))

    def test_a_repo_with_it_at_its_top_still_works(self):
        """The repo's refusal-directions/ folder first; a repo that has the file at its top (as before) still serves it."""
        def run(cmd, **kw):
            self.urls.append(cmd[-1])
            if "/refusal-directions/" in cmd[-1]:
                return subprocess.CompletedProcess(cmd, 22, "", "")
            pathlib.Path(cmd[cmd.index("-o") + 1]).write_bytes(self.good.read_bytes())
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with patch.object(maya.subprocess, "run", side_effect=run), patch.object(maya.shutil, "which", return_value="curl"), \
                patch.object(maya, "ok"):
            maya.ablate_step(self.cfg, "deepseek", self.models)
        base = "https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF/resolve/main/"
        self.assertEqual(self.urls, [base + "refusal-directions/DeepSeek-V4.1-Flash-refusal-direction.gguf",
                                     base + "DeepSeek-V4.1-Flash-refusal-direction.gguf"])
        self.assertIn("ablate", json.loads(self.cfg.read_text()))

    def test_1214_asks_the_hub_for_bin_and_saves_gguf(self):
        """DeepSeek-V4.1-Flash-1214's direction is stored on the Hub as .bin (the model box keeps describing the model);
        it is asked under that name and saved as .gguf; 1017's, GLM's and Qwen4's names are unchanged; absent: silent."""
        good = AF.write_direction(self.d / "good1214.gguf", np.ones(16), "DeepSeek-V4.1-Flash-1214", "Maya-XS", 30)
        with self.curl(good), patch.object(maya.shutil, "which", return_value="curl"), patch.object(maya, "ok"), \
                patch.object(maya, "ablate_pin", return_value=None):
            maya.ablate_step(self.cfg, "deepseek-1214", self.models)
        f = self.models / "refusal-directions" / "DeepSeek-V4.1-Flash-1214-refusal-direction.gguf"
        self.assertTrue(f.is_file())
        self.assertEqual(self.urls, ["https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF/resolve/main/"
                                     "refusal-directions/DeepSeek-V4.1-Flash-1214-refusal-direction.bin"])
        self.assertEqual(json.loads(self.cfg.read_text())["ablate"]["file"], str(f))
        for key, url in (("deepseek", "DeepSeek-V4.1-Flash-1017-Maya-GGUF/resolve/main/refusal-directions/"
                                      "DeepSeek-V4.1-Flash-refusal-direction.gguf"),
                         ("glm", "GLM-5.3-Flash-Maya-GGUF/resolve/main/refusal-directions/"
                                 "GLM-5.3-Flash-refusal-direction.gguf")):
            self.urls.clear()
            with self.curl(None, 22), patch.object(maya.shutil, "which", return_value="curl"), patch.object(maya, "ok"):
                self.assertIsNone(maya.fetch_ablate_direction(key, self.d / ("m-" + key)))
            self.assertEqual(self.urls[0], "https://huggingface.co/peasantsmith/" + url)
        self.assertNotIn("qwen4moe", maya.ABLATE_HUB_NAMES)
        # absent on the Hub: no file, no config entry, nothing said
        self.urls.clear()
        cfg = self.d / "maya-1214.json"
        cfg.write_text(json.dumps({"installer": {"family": "deepseek"}, "args": ["--pack", "/p"]}))
        with self.curl(None, 22), patch.object(maya.shutil, "which", return_value="curl"), \
                patch.object(maya, "ok"), patch.object(maya, "warn") as w, patch.object(maya, "ablate_pin", return_value=None):
            maya.ablate_step(cfg, "deepseek-1214", self.d / "m-absent")
        self.assertNotIn("ablate", json.loads(cfg.read_text()))
        self.assertFalse(w.called)
        self.assertTrue(all(u.endswith(".bin") for u in self.urls), self.urls)

    def test_a_repo_without_one_changes_nothing(self):
        cfg = self.step(None, 22)
        self.assertNotIn("ablate", cfg)
        self.assertEqual(cfg["args"], ["--pack", "/p", "--ctx", "8192"])
        self.assertFalse(list((self.models / "refusal-directions").glob("*")))

    def test_a_wrong_file_is_not_taken(self):
        cfg = self.step(self.other)
        self.assertNotIn("ablate", cfg)
        self.assertNotIn("--ablate", cfg["args"])
        self.assertFalse(list((self.models / "refusal-directions").glob("*")))

    def test_offline_keeps_the_earlier_copy_and_the_default(self):
        self.step(self.good)
        cfg = json.loads(self.cfg.read_text())
        cfg["ablate"]["default"] = True
        self.cfg.write_text(json.dumps(cfg))
        cfg = self.step(None, 6)
        self.assertTrue(cfg["ablate"]["default"])
        self.assertIn("--ablate", cfg["args"])

    def test_a_file_set_by_hand_stays(self):
        cfg = json.loads(self.cfg.read_text())
        cfg["ablate"] = {"file": str(self.good)}
        cfg["args"] += ["--ablate", str(self.good), "--ablate-default", "off"]
        self.cfg.write_text(json.dumps(cfg))
        with patch.object(maya.subprocess, "run", side_effect=AssertionError("no download")), patch.object(maya, "ok"):
            maya.ablate_step(self.cfg, "deepseek", self.models)
        self.assertEqual(json.loads(self.cfg.read_text())["ablate"], {"file": str(self.good)})

    def test_every_model_has_its_own_repo_and_name(self):
        self.assertEqual(set(maya.ABLATE_DIRECTIONS), {"glm", "glm-dsa", "deepseek", "deepseek-1214", "minimax", "ik2",
                                                     "qwen4moe", "nemochonk", "hy41"})
        self.assertEqual(maya.ABLATE_DIRECTIONS["deepseek-1214"],   # (1214: its own direction file, its own repo)
                         ("DeepSeek-V4.1-Flash-1214", "peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF"))
        for model, repo in maya.ABLATE_DIRECTIONS.values():
            self.assertTrue(repo.startswith("peasantsmith/") and repo.endswith("-Maya-GGUF"), repo)
            self.assertTrue(repo.split("/")[1].startswith(model), (model, repo))


class Qwen4Direction(unittest.TestCase):
    """Qwen4-35B-A3B's direction: from peasantsmith/Qwen4-35B-A3B-Maya-GGUF's refusal-directions/, pinned by
    tools/qwen4/download.json's "ablate" once its revision is filled in (the repo's main, checked by shape, before)."""
    NAME = "Qwen4-35B-A3B-refusal-direction.gguf"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = pathlib.Path(self.tmp.name)
        self.models = self.d / "models"
        self.urls = []
        self.good = AF.write_direction(self.d / "good.gguf", np.ones(16), "DeepSeek-V4.1-Flash", "Maya-S", 30)
        self.cfg = self.d / "maya-qwen4-ud-q4_k_xl.json"
        self.cfg.write_text(json.dumps({"installer": {"family": "qwen4moe"}, "backend": "cuda", "gpu": [0],
                                        "args": ["--serve", "--model", "/m/a.gguf", "--backend", "cuda"]}))
        self.q4 = AF.write_direction(self.d / "q4.gguf", np.ones(16), "Qwen4-35B-A3B", "UD-Q4_K_XL", 20, 1.5)

    def step(self, src, rc=0, manifest=None):
        real = maya.read_json
        with AblateStep.curl(self, src, rc), patch.object(maya.shutil, "which", return_value="curl"), \
                patch.object(maya, "ok"), patch.object(maya, "read_json", lambda p: manifest if (
                    manifest is not None and p == maya.ABLATE_MANIFESTS["qwen4moe"]) else real(p)):
            maya.ablate_step(self.cfg, "qwen4moe", self.models)
        return json.loads(self.cfg.read_text())

    def test_the_manifest_entry(self):
        man = json.loads(maya.ABLATE_MANIFESTS["qwen4moe"].read_text(encoding="utf-8"))["ablate"]
        self.assertEqual((man["repo"], man["folder"]), ("peasantsmith/Qwen4-35B-A3B-Maya-GGUF", "refusal-directions"))
        self.assertEqual(list(man["files"]), [self.NAME])
        size, sha = man["files"][self.NAME]
        self.assertIsInstance(size, int)
        self.assertLess(size, maya.ABLATE_MAX_BYTES)
        self.assertRegex(sha, r"^[0-9a-f]{64}$")
        self.assertEqual(maya.ABLATE_DIRECTIONS["qwen4moe"], ("Qwen4-35B-A3B", man["repo"]))
        self.assertEqual(maya.ABLATE_MANIFESTS["qwen4moe"], maya.Q4S.MANIFEST)
        if man["revision"] == "PLACEHOLDER":                 # (not uploaded yet: the repo's main, checked by shape)
            self.assertIsNone(maya.ablate_pin("qwen4moe", self.NAME))
        else:
            self.assertRegex(man["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual(maya.ablate_pin("qwen4moe", self.NAME), (man["revision"], size, sha))

    def test_downloaded_from_main_before_the_pin(self):
        cfg = self.step(self.q4, manifest={"ablate": {"revision": "PLACEHOLDER",
                                                      "files": {self.NAME: [9000, "c" * 64]}}})
        f = self.models / "refusal-directions" / self.NAME
        self.assertEqual(self.urls, ["https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF/resolve/main/"
                                     "refusal-directions/" + self.NAME])
        self.assertEqual(cfg["ablate"], {"file": str(f), "model": "Qwen4-35B-A3B", "fitted_on": "UD-Q4_K_XL"})
        a = cfg["args"]
        self.assertEqual((a[a.index("--ablate") + 1], a[a.index("--ablate-default") + 1]), (str(f), "off"))
        self.assertNotIn("--ablate-scale", a)                # (the file's own maya.ablate.scale)
        self.assertEqual(cfg["installer"]["ablate"], "loaded")

    def test_a_pinned_file_is_checked(self):
        data = self.q4.read_bytes()
        import hashlib
        pin = {"ablate": {"revision": "a" * 40, "files": {self.NAME: [len(data), hashlib.sha256(data).hexdigest()]}}}
        cfg = self.step(self.q4, manifest=pin)
        self.assertEqual(self.urls, ["https://huggingface.co/peasantsmith/Qwen4-35B-A3B-Maya-GGUF/resolve/" + "a" * 40 +
                                     "/refusal-directions/" + self.NAME])
        self.assertIn("ablate", cfg)
        (self.models / "refusal-directions" / self.NAME).unlink()
        pin["ablate"]["files"][self.NAME][1] = "0" * 64      # (another file than the pinned one: not taken)
        self.urls.clear()
        cfg = self.step(self.q4, manifest=pin)
        self.assertNotIn("ablate", cfg)
        self.assertNotIn("--ablate", cfg["args"])
        self.assertEqual(cfg["installer"]["ablate"], "none")

    def test_another_models_file_is_not_taken(self):
        cfg = self.step(self.good, manifest={"ablate": {"revision": "PLACEHOLDER", "files": {}}})
        self.assertNotIn("ablate", cfg)
        self.assertNotIn("--ablate", cfg["args"])


if __name__ == "__main__":
    unittest.main()
