"""serve/glm_link.py: a GLM config without "mixed_gpus" starts unchanged; with it, the CUDA lead + the HIP helper."""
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
    def test_a_sycl_build_leads_from_its_card(self):
        """A SYCL build keeps its card and its build; the AMD GPU is the helper through the link's switches."""
        exe = Path(self.tmp.name) / "build-sycl" / "maya"
        exe.parent.mkdir(parents=True)
        exe.write_text("")
        c = config(exe, backend="sycl", gpu=[1], mixed_gpus=True, env={"MAYA_GLM_RESERVE_MB": "2048"})
        with mock.patch.object(GL, "amd_cards", return_value=[0, 1]):
            out, line = GL.at_start(dict(c))
        self.assertIn("both GPUs ON (mixed_gpus, link mode): Intel card 1 leads, the AMD GPU computes", line)
        self.assertEqual((out["backend"], out["exe"], out["gpu"]), ("sycl", str(exe), [1]))
        e = out["env"]
        self.assertEqual((e["MAYA_GLM_EXPERT_HELPER"], e["HIP_VISIBLE_DEVICES"], e["MAYA_GLM_RESERVE_MB"]),
                         ("link", "0", "2048"))
        self.assertNotIn("MAYA_GLM_SPLIT", e)
        self.assertEqual(e["MAYA_GLM_HELPER_REG_GB"], "0")      # (the lead's tier blocks go to the helper whole)
        self.assertEqual(Path(e["MAYA_GLM_HELPER_EXE"]),
                         Path(self.tmp.name).resolve() / "build-hip" / "maya-glm-helper")
        self.assertTrue(out["mixed_gpus_active"])
        other = self.tmp.name + "-elsewhere"
        Path(other).mkdir()
        (Path(other) / "maya-glm-helper").write_text("")
        with mock.patch.object(GL, "amd_cards", return_value=[0, 1]):
            out, _ = GL.at_start(dict(c, helper_gpu=1, helper_exe=other + "/maya-glm-helper"))
        self.assertEqual((out["env"]["HIP_VISIBLE_DEVICES"], out["env"]["MAYA_GLM_HELPER_EXE"]),
                         ("1", other + "/maya-glm-helper"))
        with mock.patch.object(GL, "amd_cards", return_value=[0, 1]):
            out, _ = GL.at_start(dict(c, env={"MAYA_GLM_HELPER_REG_GB": "1"}))
        self.assertEqual(out["env"]["MAYA_GLM_HELPER_REG_GB"], "1")

    @unittest.skipIf(not Path("/proc").exists(), "Linux only")
    def test_a_sycl_split_starts_a_helper_a_card(self):
        """A SYCL config that names several cards (the layer split) keeps its split and shows the helpers as many AMD
        GPUs as it names cards, the first helper's card first (the lead's n-th link starts on the n-th); with fewer AMD
        GPUs than cards the config starts untouched and without the helper."""
        exe = Path(self.tmp.name) / "build-sycl" / "maya"
        exe.parent.mkdir(parents=True)
        exe.write_text("")
        c = config(exe, backend="sycl", gpu=[0, 1], mixed_gpus=True, env={"MAYA_GLM_RESERVE_MB": "2048"})
        with mock.patch.object(GL, "amd_cards", return_value=[0, 1]):
            out, _ = GL.at_start(dict(c))
            self.assertEqual((out["gpu"], out["env"]["HIP_VISIBLE_DEVICES"]), ([0, 1], "0,1"))
            self.assertNotIn("MAYA_GLM_SPLIT", out["env"])
            self.assertTrue(out["mixed_gpus_active"])
            self.assertEqual(GL.sycl_helpers(out), [0, 1])      # (the Monitor reads the helpers by these)
            out, _ = GL.at_start(dict(c, helper_gpu=1))
            self.assertEqual(out["env"]["HIP_VISIBLE_DEVICES"], "1,0")
            self.assertEqual(GL.sycl_helpers(out), [1, 0])
        four = dict(c, gpu=[0, 1, 2, 3])
        with mock.patch.object(GL, "amd_cards", return_value=[0]):
            out, line = GL.at_start(dict(four))
        self.assertIn("not this start - ", line)
        self.assertEqual(json.dumps(out, sort_keys=True), json.dumps(four, sort_keys=True))
        self.assertEqual(GL.sycl_helpers(out), [])                 # (the link off: no helper to read)

    def test_the_label_names_the_two_vendors(self):
        self.assertEqual(GL.pair_label("sycl"), " · Intel + AMD")
        self.assertEqual(GL.pair_label("hip"), " · AMD + NVIDIA")
        self.assertEqual(GL.pair_label(None), " · AMD + NVIDIA")

    @unittest.skipIf(not Path("/proc").exists(), "Linux only")
    def test_a_sycl_lead_falls_back_saying_why(self):
        exe = Path(self.tmp.name) / "build-sycl" / "maya"
        exe.parent.mkdir(parents=True)
        exe.write_text("")
        c = config(exe, backend="sycl", mixed_gpus=True)
        with mock.patch.object(GL, "amd_cards", return_value=[]):
            out, line = GL.at_start(dict(c))
        self.assertIn("no AMD GPU for the helper", line)
        self.assertIn("Intel card(s) alone", line)
        self.assertEqual(out["env"], c["env"])
        (Path(self.tmp.name) / "build-hip" / "maya-glm-helper").unlink()
        named_helper = Path(self.tmp.name) / "elsewhere" / "maya-glm-helper"
        named_helper.parent.mkdir()
        named_helper.write_text("")
        with mock.patch.object(GL, "amd_cards", return_value=[0]):
            self.assertIn("helper program", GL.why_not(c))
            named = dict(c, helper_exe=str(named_helper))
            self.assertIn("helper_gpu 3", GL.why_not(dict(named, helper_gpu=3)))
            self.assertIn("not with --parallel", GL.why_not(dict(named, parallel=2)))
            self.assertEqual(GL.why_not(dict(named, args=["--model", "x"])), "a GLM config only")
            self.assertIsNone(GL.why_not(dict(named, helper_gpu=0)))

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
    def test_helper_prompt_goes_to_the_engine(self):
        """"helper_prompt" of a config is the engine's MAYA_GLM_HELPER_PROMPT: where a prompt takes an expert the
        helper owns and no host tier holds.  Not set: nothing is passed (the engine's own default)."""
        with mock.patch.object(GL, "nvidia_cards", return_value=[0]):
            for prompt in GL.HELPER_PROMPTS:
                out, _ = GL.at_start(config(self.exe, mixed_gpus=True, helper_prompt=prompt))
                self.assertEqual(out["env"]["MAYA_GLM_HELPER_PROMPT"], prompt)
            out, _ = GL.at_start(config(self.exe, mixed_gpus=True))
            self.assertNotIn("MAYA_GLM_HELPER_PROMPT", out["env"])
        exe = Path(self.tmp.name) / "build-sycl" / "maya"
        exe.parent.mkdir(parents=True)
        exe.write_text("")
        with mock.patch.object(GL, "amd_cards", return_value=[0]):
            out, _ = GL.at_start(config(exe, backend="sycl", mixed_gpus=True, helper_prompt="helper"))
        self.assertEqual(out["env"]["MAYA_GLM_HELPER_PROMPT"], "helper")

    def test_a_bad_helper_prompt_refuses_the_start(self):
        for bad in ("P2P", "disk", "", True, 2):
            with self.assertRaises(SystemExit) as raised:
                GL.link_config(config(self.exe, helper_prompt=bad), [0])
            self.assertNotEqual(raised.exception.code, 0)
            self.assertIn(f"helper_prompt={bad!r}", str(raised.exception))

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
