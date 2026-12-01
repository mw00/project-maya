"""tools/test_setup_hy4_link.py - Hy4-Flash's setup on a PC with an AMD GPU beside the card (maya.py, serve/hy4_link.py):
the GPU found, its engine compiled (the HIP build of maya-hy4) with the ROCm the PC has or AMD's SDK offered, the
config's "mixed_gpus" and its speed check - and a PC without such a GPU: no line, no question, nothing compiled.
No GPU, no network.

    python -m unittest tools.test_setup_hy4_link -v
"""
from pathlib import Path
import json
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import maya  # noqa: E402

HALO = {"index": 0, "name": "AMD Radeon 8060S", "vram_gb": 1.0, "arch": "gfx1151", "vendor": "amd"}
XTX = {"index": 1, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100", "vendor": "amd"}
IGPU = {"index": 0, "name": "Radeon Graphics", "vram_gb": 0.5, "arch": "gfx1036", "vendor": "amd"}
RTX = {"index": 0, "name": "NVIDIA GeForce RTX 3090", "vram_gb": 24.0, "arch": 86}
CUDA_PC = {"backend": "cuda", "gpus": [RTX], "archs": [86]}


class Hy4LinkSetup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rocm = self.root / "rocm"
        (self.rocm / "llvm/bin").mkdir(parents=True)
        (self.rocm / "llvm/bin/clang++").touch()
        (self.rocm / "lib").mkdir()
        (self.rocm / "lib/libhipblas.so").touch()
        for d in ("build", "build-hip"):
            (self.root / d).mkdir()
        env = {k: v for k, v in os.environ.items() if k not in ("ROCM_PATH", "ROCM_VENV", "MAYA_HIP_ALLOW_ROCM6")}
        for ctx in (
            patch.object(maya, "ROOT", self.root),
            patch.object(maya, "BUILD", self.root / "build"),
            patch.object(maya, "STAMP", self.root / "build/MAYA-BUILD.json"),
            patch.object(maya, "EXE", self.root / "build/maya"),
            patch.object(maya, "HY4_EXE", self.root / "build/maya-hy4"),
            patch.object(maya, "WIN", False),
            patch.object(maya.sys, "platform", "linux"),
            patch.dict(os.environ, {**env, "MAYA_SH": "1"}, clear=True),
            patch.object(maya, "linux_rocm", side_effect=lambda: self.rocm.resolve()),
            patch.object(maya, "tool_version", return_value=(7, 14)),
            patch.object(maya.S, "amd_gpus", return_value=[HALO]),
            patch.object(maya.S, "source_hash", return_value="src-now"),
            patch.object(sys, "base_prefix", "/somewhere/else"),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.a = SimpleNamespace(mixed_gpus=None, check=False, yes=True, rebuild=False)
        self.llama = self.root / "llama.cpp"

    def hy4_cfg(self, **kw) -> dict:
        (self.root / "build/maya-hy4").touch()
        return {"exe": str(self.root / "build/maya-hy4"), "gpu": [0], "args": ["--pack", "/m/maya-hy4", "--mtp"], **kw}

    def hip_stamp(self, src="src-now", exe=True, **kw):
        if exe:
            (self.root / "build-hip/maya-hy4").touch()
        (self.root / "build-hip/MAYA-BUILD.json").write_text(json.dumps(
            {"backend": "hip", "src": src, "archs": ["gfx1151"], "rocm": str(self.rocm), "gpu_ids": [0],
             "llama": str(self.llama), "lib_dirs": [str(self.rocm / "lib")], "targets": ["maya-hy4"], **kw}))

    # ---- which GPU
    def test_the_gpu_beside_the_card(self):
        self.assertEqual(maya.hy4_link_gpu(CUDA_PC), HALO)
        with patch.object(maya.S, "amd_gpus", return_value=[XTX, HALO]):
            self.assertEqual(maya.hy4_link_gpu(CUDA_PC), HALO)                  # unified memory first
            hip = {"backend": "hip", "gpus": [XTX], "archs": ["gfx1100"]}
            self.assertEqual(maya.hy4_link_gpu(hip), HALO)                      # an AMD card leads: not itself
        with patch.object(maya.S, "amd_gpus", return_value=[XTX]):
            self.assertEqual(maya.hy4_link_gpu(CUDA_PC), XTX)                   # a Radeon card of 8 GB or more
            self.assertIsNone(maya.hy4_link_gpu({"backend": "hip", "gpus": [XTX], "archs": ["gfx1100"]}))
        for none in ([], [IGPU], [dict(XTX, vram_gb=6.0)]):                     # no AMD GPU, a desktop CPU's, a small card
            with patch.object(maya.S, "amd_gpus", return_value=none):
                self.assertIsNone(maya.hy4_link_gpu(CUDA_PC), none)
        self.assertIsNone(maya.hy4_link_gpu(dict(CUDA_PC, gpus=[RTX, dict(RTX, index=1)])))   # several cards lead
        self.assertIsNone(maya.hy4_link_gpu({"backend": "metal", "gpus": [RTX]}))
        with patch.object(maya, "WIN", True), patch.object(maya.S, "amd_gpus", side_effect=AssertionError("Linux only")):
            self.assertIsNone(maya.hy4_link_gpu(CUDA_PC))
        with patch.object(maya.S, "amd_gpus", side_effect=OSError("no KFD")):
            self.assertIsNone(maya.hy4_link_gpu(CUDA_PC))

    # ---- a PC without such a GPU: nothing
    def test_no_amd_gpu_no_line_no_question_nothing_compiled(self):
        quiet = dict(side_effect=AssertionError("a PC without an AMD GPU beside the card: nothing"))
        with patch.object(maya.S, "amd_gpus", return_value=[]), patch.object(maya, "say", **quiet), \
                patch.object(maya, "ok", **quiet), patch.object(maya, "warn", **quiet), \
                patch.object(maya, "ask", **quiet), patch.object(maya, "run", **quiet), \
                patch.object(maya, "venv_rocm", **quiet), patch.object(maya, "compile_engine_hip", **quiet):
            self.assertIsNone(maya.hy4_link_step(self.a, CUDA_PC, self.llama))
        self.assertEqual(maya.BUILD, self.root / "build")

    def test_mixed_gpus_off_skips_it_all(self):
        self.a.mixed_gpus = "off"
        quiet = dict(side_effect=AssertionError("--mixed-gpus off: nothing"))
        with patch.object(maya.S, "amd_gpus", **quiet), patch.object(maya, "say", **quiet), \
                patch.object(maya, "compile_engine_hip", **quiet):
            self.assertIsNone(maya.hy4_link_step(self.a, CUDA_PC, self.llama))

    # ---- the helper's engine
    def test_compiles_the_hip_build_with_the_systems_rocm_and_puts_the_build_folder_back(self):
        seen = {}

        def compile_hip(pc, llama, src, soft=False, target="maya", also=()):
            seen.update(pc=pc, target=target, build=maya.BUILD, src=src)
            return {}
        with patch.object(maya, "compile_engine_hip", side_effect=compile_hip), \
                patch.object(maya, "venv_rocm", side_effect=AssertionError("a system ROCm 7: no SDK lookup")), \
                patch.object(maya, "run", side_effect=AssertionError("a system ROCm 7: nothing is installed")):
            self.assertEqual(maya.hy4_link_step(self.a, CUDA_PC, self.llama), HALO)
        self.assertEqual(seen["target"], "maya-hy4")
        self.assertEqual(seen["pc"]["archs"], ["gfx1151"])
        self.assertEqual(seen["pc"]["rocm"], str(self.rocm.resolve()))
        self.assertEqual(seen["build"], self.root / "build-hip")                # compiled in build-hip/
        self.assertEqual(maya.BUILD, self.root / "build")                       # ... and the card's own folder is back
        self.assertEqual(maya.HY4_EXE, self.root / "build/maya-hy4")

    def test_a_current_build_is_not_compiled_again(self):
        self.hip_stamp()
        with patch.object(maya, "compile_engine_hip", side_effect=AssertionError("already compiled")):
            self.assertEqual(maya.hy4_link_step(self.a, CUDA_PC, self.llama), HALO)
        self.hip_stamp(src="older")
        with patch.object(maya, "compile_engine_hip", return_value={}) as c:
            self.assertEqual(maya.hy4_link_step(self.a, CUDA_PC, self.llama), HALO)
        self.assertEqual(c.call_count, 1)

    def test_no_rocm_offers_amds_sdk_and_a_no_leaves_the_card_alone(self):
        (self.rocm / "llvm/bin/clang++").unlink()                                 # no ROCm on the system
        sdk = self.root / "venv/_rocm_sdk_devel"
        (sdk / "lib/llvm/bin").mkdir(parents=True)
        (sdk / "lib/llvm/bin/clang++").touch()
        (sdk / "lib/libhipblas.so").touch()
        found = iter([(None, None), (sdk, sdk / "bin")])
        with patch.object(maya, "venv_rocm", side_effect=lambda: next(found)), patch.object(maya, "run") as pip, \
                patch.object(maya, "rocm_devices_missing", return_value=[]), \
                patch.object(maya, "compile_engine_hip", return_value={}) as c:
            self.assertEqual(maya.hy4_link_step(self.a, CUDA_PC, self.llama), HALO)
        self.assertIn(f"rocm[libraries,devel,device-gfx1151]=={maya.THEROCK_VERSION}", pip.call_args.args[0])
        self.assertEqual(c.call_args.args[0]["rocm"], str(sdk.resolve()))
        # asked, and the answer is no: no pip, no build, the setup goes on
        self.a.yes = False
        with patch.object(maya, "venv_rocm", return_value=(None, None)), patch.object(maya, "ask", return_value="n"), \
                patch.object(maya, "run", side_effect=AssertionError("not installed against the answer")), \
                patch.object(maya, "compile_engine_hip", side_effect=AssertionError("no ROCm: no build")):
            self.assertIsNone(maya.hy4_link_step(self.a, CUDA_PC, self.llama))
        # --check: the command is said, nothing is installed
        self.a.check, self.a.yes = True, True
        with patch.object(maya, "venv_rocm", return_value=(None, None)), patch.object(maya, "say") as said, \
                patch.object(maya, "run", side_effect=AssertionError("--check installs nothing")):
            self.assertIsNone(maya.hy4_link_step(self.a, CUDA_PC, self.llama))
        self.assertTrue(any(maya.THEROCK_INDEX in str(c.args[0]) for c in said.call_args_list))

    def test_a_build_that_fails_does_not_stop_the_setup(self):
        with patch.object(maya, "compile_engine_hip", side_effect=SystemExit(1)), patch.object(maya, "warn") as warned:
            self.assertIsNone(maya.hy4_link_step(self.a, CUDA_PC, self.llama))
        self.assertTrue(any("on its card alone" in c.args[0] for c in warned.call_args_list))
        self.assertEqual(maya.BUILD, self.root / "build")

    def test_an_amd_card_that_leads_needs_no_second_build(self):
        hip = {"backend": "hip", "gpus": [XTX], "archs": ["gfx1100"], "rocm": str(self.rocm)}
        with patch.object(maya.S, "amd_gpus", return_value=[XTX, HALO]), \
                patch.object(maya, "compile_engine_hip", side_effect=AssertionError("its own build is the helper's")):
            self.assertEqual(maya.hy4_link_step(self.a, hip, self.llama), HALO)

    # ---- the config's switch
    def test_family_and_the_switch(self):
        cfg = self.hy4_cfg()
        self.assertEqual(maya.mixed_family(cfg), "hy4")
        self.assertEqual(maya.mixed_family({"exe": "/b/maya", "backend": "hip", "args": ["--glm-pack", "/p"]}), "glm")
        self.assertIsNone(maya.mixed_family({"exe": "/b/maya-mm3", "args": ["--pack", "/p"]}))
        self.hip_stamp()
        maya.set_mixed_gpus(cfg, "on")
        self.assertIs(cfg["mixed_gpus"], True)
        maya.set_mixed_gpus(cfg, "off")
        self.assertIs(cfg["mixed_gpus"], False)
        maya.set_mixed_gpus(cfg, "helper")                                        # (DeepSeek's layouts: taken as on)
        self.assertIs(cfg["mixed_gpus"], True)
        maya.set_mixed_gpus(cfg, None)
        self.assertIs(cfg["mixed_gpus"], True)
        self.assertIsNone(maya.mixed_why_not(cfg))
        (self.root / "build-hip/maya-hy4").unlink()
        self.assertIn("no AMD build of maya-hy4", maya.mixed_why_not(cfg))

    def test_measured_once_and_only_where_it_can_run(self):
        cfg = self.hy4_cfg()
        self.assertFalse(maya.needs_link_calibration(cfg))                        # no helper build: nothing to measure
        self.hip_stamp()
        self.assertTrue(maya.needs_link_calibration(cfg))
        self.assertFalse(maya.needs_link_calibration(dict(cfg, mixed_gpus=False)))   # the user's choice stays
        self.assertFalse(maya.needs_link_calibration(dict(cfg, installer={"mixed_gpus_calibration": {}})))
        with patch.object(maya.S, "amd_gpus", return_value=[]):
            self.assertFalse(maya.needs_link_calibration(cfg))                    # no AMD GPU: never asked

    def test_the_speed_check_turns_it_on_only_where_it_is_faster(self):
        self.hip_stamp()
        path = self.root / "maya-hy4-flash-maya-l.json"

        def res(read, write, gain):
            return {"other": {"read_tok_s": 200.0, "write_tok_s": 35.0, "doc_tokens": 4000},
                    "both": {"read_tok_s": read, "write_tok_s": write, "doc_tokens": 4000}, "gain": gain}
        for read, write, gain, want in ((800.0, 50.0, 1.39, True), (205.0, 35.2, 0.015, False),
                                        (900.0, 30.0, 0.96, False)):     # (reads faster, writes slower: off)
            cfg = self.hy4_cfg()
            path.write_text(json.dumps(cfg))
            with patch.object(maya.CD, "run_phases", return_value=res(read, write, gain)) as run, \
                    patch.object(maya, "busy_skip", return_value=False):
                self.assertTrue(maya.link_calibration(path, "asked for"))
            alone, both = run.call_args.args[:2]
            self.assertIs(alone["mixed_gpus"], False)
            self.assertNotIn("HY4_LINK_EXE", alone.get("env") or {})
            self.assertEqual(both["env"]["HY4_LINK_EXE"], str(self.root.resolve() / "build-hip/maya-hy4"))
            self.assertEqual(both["env"]["HY4_LINK_DEVICE"], "0")
            out = json.loads(path.read_text())
            self.assertIs(out["mixed_gpus"], want, (read, write, gain))
            self.assertEqual(out["installer"]["mixed_gpus_calibration"]["both_tok_s"], write)
            self.assertNotIn("env", out)                                          # (the link's settings are the start's)
        cfg = self.hy4_cfg()
        path.write_text(json.dumps(cfg))
        with patch.object(maya.CD, "run_phases", side_effect=RuntimeError("the engine stopped")), \
                patch.object(maya, "busy_skip", return_value=False):
            self.assertFalse(maya.link_calibration(path, "asked for"))
        out = json.loads(path.read_text())
        self.assertNotIn("mixed_gpus", out)                                       # (not measured: the card alone)
        self.assertIn("failed", out["installer"]["mixed_gpus_calibration"])

    # ---- a start
    def test_a_start_compiles_the_helper_again_after_an_update(self):
        cfg = self.hy4_cfg(mixed_gpus=True)
        self.hip_stamp()
        with patch.object(maya, "compile_engine_hip", side_effect=AssertionError("current: nothing to compile")), \
                patch.object(maya, "mixed_builds", side_effect=AssertionError("not GLM's or DeepSeek's second engine")):
            maya.refresh_mixed_builds(cfg)
        self.hip_stamp(src="older")
        (self.llama / "ggml").mkdir(parents=True)
        (self.llama / "ggml/CMakeLists.txt").touch()
        with patch.object(maya, "compile_engine_hip", return_value={}) as c, \
                patch.object(maya, "mixed_builds", side_effect=AssertionError("not GLM's or DeepSeek's second engine")):
            maya.refresh_mixed_builds(cfg)
        self.assertEqual(c.call_args.kwargs["target"], "maya-hy4")
        self.assertEqual(maya.BUILD, self.root / "build")
        quiet = dict(side_effect=AssertionError("nothing to compile here"))
        with patch.object(maya, "compile_engine_hip", **quiet):
            maya.refresh_mixed_builds(dict(cfg, mixed_gpus=False))                # off: left alone
            maya.refresh_mixed_builds(dict(cfg, backend="hip"))                   # an AMD lead: refresh_engine's own
            (self.root / "build-hip/MAYA-BUILD.json").unlink()
            maya.refresh_mixed_builds(cfg)                                        # the setup never built a helper


if __name__ == "__main__":
    unittest.main()
