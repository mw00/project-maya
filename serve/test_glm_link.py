"""serve/glm_link.py: a GLM config without "mixed_gpus" starts unchanged; with it, the CUDA lead + the HIP helper, or
an Intel lead (one card, or several by the layer split) + a HIP helper program a card."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import glm_link as GL


def builds(root: Path) -> Path:
    for d, names in (("build-hip", ("maya", "maya-glm-helper")), ("build-cuda", ("maya",))):
        (root / d).mkdir(parents=True, exist_ok=True)
        for n in names:
            (root / d / n).write_text("")
    return root / "build-hip" / "maya"


def config(exe: Path, **kw) -> dict:
    return {"exe": str(exe), "backend": "hip", "gpu": [0], "args": ["--glm-pack", "/m/pack", "--max-context", "65536"],
            "env": {"MAYA_GLM_RESERVE_MB": "1024", "MAYA_HIPBLASLT_TUNING": "/t.txt", "MAYA_GLM_PREFILL_SUB": "1024"},
            **kw}


class GlmLinkTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.exe = builds(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_key_unchanged(self):
        c = config(self.exe)
        before = json.dumps(c, sort_keys=True)
        with mock.patch.object(GL, "nvidia_cards", return_value=[0]):
            out, line = GL.at_start(c)
        self.assertEqual(json.dumps(out, sort_keys=True), before)
        self.assertEqual(line, "")
        out, line = GL.at_start(config(self.exe, mixed_gpus=False))
        self.assertEqual(line, "")
        self.assertEqual(out["exe"], str(self.exe))

    @unittest.skipIf(not Path("/proc").exists(), "Linux only")
    def test_on_is_link(self):
        with mock.patch.object(GL, "nvidia_cards", return_value=[1]):
            out, line = GL.at_start(config(self.exe, mixed_gpus=True))
        self.assertIn("both GPUs ON", line)
        self.assertEqual(out["backend"], "cuda")
        self.assertEqual(Path(out["exe"]), Path(self.tmp.name).resolve() / "build-cuda" / "maya")
        self.assertEqual(out["gpu"], [1])
        e = out["env"]
        self.assertEqual(e["MAYA_GLM_EXPERT_HELPER"], "link")
        self.assertEqual(e["HIP_VISIBLE_DEVICES"], "0")
        self.assertTrue(e["MAYA_GLM_HELPER_EXE"].endswith("maya-glm-helper"))
        self.assertNotIn("MAYA_HIPBLASLT_TUNING", e)
        self.assertEqual(e["MAYA_GLM_RESERVE_MB"], "1024")

    @unittest.skipIf(not Path("/proc").exists(), "Linux only")
    def test_exl3_pack_opts_in(self):
        pack = Path(self.tmp.name) / "pack"
        pack.mkdir()
        c = config(self.exe, mixed_gpus=True)
        c["args"][1] = str(pack)
        with mock.patch.object(GL, "nvidia_cards", return_value=[0]):
            out, _ = GL.at_start(dict(c))
            self.assertNotIn("MAYA_GLM_HELPER_EXL3", out["env"])   # (a GGUF pack: as before)
            (pack / "exl3.txt").write_text("# maya exl3 pack v1")
            out, line = GL.at_start(dict(c))
        self.assertIn("both GPUs ON", line)
        self.assertEqual(out["env"]["MAYA_GLM_HELPER_EXL3"], "1")

    @unittest.skipIf(not Path("/proc").exists(), "Linux only")
    def test_falls_back(self):
        with mock.patch.object(GL, "nvidia_cards", return_value=[]):
            out, line = GL.at_start(config(self.exe, mixed_gpus=True))
        self.assertIn("AMD GPU alone", line)
        self.assertEqual(out["backend"], "hip")
        (Path(self.tmp.name) / "build-hip" / "maya-glm-helper").unlink()
        with mock.patch.object(GL, "nvidia_cards", return_value=[0]):
            self.assertIn("helper", GL.why_not(config(self.exe)))
        self.assertIsNotNone(GL.why_not(config(self.exe, backend="cuda"), [0]))
        self.assertIsNotNone(GL.why_not({"exe": str(self.exe), "backend": "hip", "args": ["--pack", "x"]}, [0]))

    def test_draft_length_kept(self):
        log = ("glm mtp: 97 rounds, 2.64 tokens a round | rounds by draft length 1:5 2:88 3:4\n"
               "glm mtp: 12 rounds | rounds by draft length 0:4 1:30 2:3\n")
        self.assertEqual(GL.draft_pick(log), 2)
        self.assertIsNone(GL.draft_pick("no drafting here"))
        c = config(self.exe, installer={"mixed_gpus_calibration": {"mtp_draft": 1}})
        self.assertEqual(GL.link_config(c, [0])["env"]["MAYA_GLM_MTP_FIXED"], "1")
        self.assertNotIn("MAYA_GLM_MTP_FIXED", GL.link_config(config(self.exe), [0])["env"])
        self.assertTrue(GL.link_config(c, [0])["env"]["MAYA_GLM_CPU_CAL"].endswith("glm-link-cpu-cal.txt"))
        c["env"]["MAYA_GLM_MTP_FIXED"] = "3"   # (the user's own setting wins)
        self.assertEqual(GL.link_config(c, [0])["env"]["MAYA_GLM_MTP_FIXED"], "3")


def intel_config(exe: Path, helper: Path, **kw) -> dict:
    return {"exe": str(exe), "backend": "intel", "gpu": [1], "helper_exe": str(helper),
            "args": ["--glm-pack", "/m/pack", "--max-context", "65536"],
            "env": {"MAYA_GLM_RESERVE_MB": "2048", "ONEAPI_DEVICE_SELECTOR": "level_zero:1"}, **kw}


class IntelLeadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "build-sycl").mkdir()
        self.exe = root / "build-sycl" / "maya"
        self.exe.write_text("")
        (root / "build-hip").mkdir()
        self.helper = root / "build-hip" / "maya-glm-helper"
        self.helper.write_text("")
        p = mock.patch.object(GL, "amd_cards", return_value=[0, 1])
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        self.tmp.cleanup()

    @unittest.skipIf(not Path("/proc").exists(), "Linux only")
    def test_one_card_is_link(self):
        out, line = GL.at_start(intel_config(self.exe, self.helper, mixed_gpus=True))
        self.assertIn("both GPUs ON", line)
        self.assertIn("Intel card 1 leads", line)
        self.assertEqual(out["backend"], "intel")                       # (its own build, its own card)
        self.assertEqual(Path(out["exe"]), self.exe)
        self.assertEqual(out["gpu"], [1])
        e = out["env"]
        self.assertEqual(e["MAYA_GLM_EXPERT_HELPER"], "link")
        self.assertEqual(e["MAYA_GLM_LINK_SPLIT"], "1")
        self.assertEqual(e["MAYA_GLM_HELPER_EXE"], str(self.helper))
        self.assertEqual(e["HIP_VISIBLE_DEVICES"], "0")                 # (the first AMD GPU the driver lists)
        self.assertEqual(e["MAYA_GLM_HELPER_REG_GB"], "0")
        self.assertEqual(e["MAYA_GLM_CPU_CAL"], str(Path(self.tmp.name).resolve() / "data" / "glm-link-cpu-cal.txt"))
        self.assertEqual(e["ONEAPI_DEVICE_SELECTOR"], "level_zero:1")   # (the lead's own settings stay)
        self.assertEqual(e["MAYA_GLM_RESERVE_MB"], "2048")
        self.assertTrue(out["mixed_gpus_active"])
        out, line = GL.at_start(intel_config(self.exe, self.helper))    # (not asked for: the cards alone)
        self.assertEqual(line, "")
        self.assertNotIn("mixed_gpus_active", out)
        self.assertNotIn("MAYA_GLM_EXPERT_HELPER", out["env"])

    @unittest.skipIf(not Path("/proc").exists(), "Linux only")
    def test_split_a_helper_a_card(self):
        cfg = intel_config(self.exe, self.helper, mixed_gpus=True, gpu=[0, 1])
        out, line = GL.at_start(dict(cfg))
        self.assertIn("Intel cards 0, 1 lead", line)
        self.assertIn("one card's layers", line)
        self.assertEqual(out["gpu"], [0, 1])
        self.assertEqual(out["env"]["HIP_VISIBLE_DEVICES"], "0,1")      # (the first helper's card first)
        self.assertEqual(GL.at_start(dict(cfg, helper_gpu=1))[0]["env"]["HIP_VISIBLE_DEVICES"], "1,0")
        self.assertEqual(GL.helper_cards(intel_config(self.exe, self.helper, gpu=[0, 1, 2]), [0, 1]), [0, 1])
        alone = dict(cfg, helper_gpu=1)
        with mock.patch.object(GL, "amd_cards", return_value=[1]):
            out, line = GL.at_start(dict(alone))
        self.assertIn("2 Intel cards need 2 AMD GPUs for their helpers", line)
        self.assertIn("the amdgpu driver lists 1 (1)", line)
        self.assertIn("the model runs on the Intel cards alone", line)
        self.assertEqual(out, alone)                                    # (as it was: nothing of the link in it)

    @unittest.skipIf(not Path("/proc").exists(), "Linux only")
    def test_falls_back(self):
        cfg = intel_config(self.exe, self.helper, mixed_gpus=True)
        self.helper.unlink()
        out, line = GL.at_start(dict(cfg))
        self.assertIn("no helper program", line)
        self.assertEqual(GL.helper_exe(intel_config(self.exe, self.helper) | {"helper_exe": None}),
                         self.exe.with_name("maya-glm-helper"))        # (not named: beside the maya)
        with mock.patch.object(GL, "amd_cards", return_value=[]):
            self.assertIn("lists none", GL.why_not(intel_config(self.exe, self.exe)))   # (a helper program that exists)
        self.assertIn("a GLM config only", GL.why_not(dict(cfg, args=["--pack", "x"])))
        self.assertEqual(GL.why_not(dict(cfg, parallel=2)), "not with --parallel")


class SameAnswersEnv(unittest.TestCase):
    def test_cpu_lane_timing_kept_for_every_glm_config(self):
        """Every GLM start reads the CPU lane's timing from one file in the data folder (the first start on this PC
        writes it), so the split of RAM-tier experts between the CPU and the GPU - and the greedy answer - is the same
        start to start; the link mode keeps its own file; other engines get none."""
        import serve.server as SV
        c = {"exe": "/b/build/maya", "args": ["--glm-pack", "/m/pack"]}
        self.assertEqual(SV.child_env(c)["MAYA_GLM_CPU_CAL"], str(SV.ROOT / "data" / "glm-cpu-cal.txt"))
        own = dict(c, env={"MAYA_GLM_CPU_CAL": "/x/cal.txt"})
        self.assertEqual(SV.child_env(own)["MAYA_GLM_CPU_CAL"], "/x/cal.txt")
        self.assertNotIn("MAYA_GLM_CPU_CAL", SV.child_env({"exe": "/b/maya-ds4", "args": ["--model", "/m/x.gguf"]}))


if __name__ == "__main__":
    unittest.main()
