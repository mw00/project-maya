"""serve/mixed_gpus.py: the two-GPU mode's config switch (on by itself where found), its arguments, and its fallback to one GPU."""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mixed_gpus as MG  # noqa: E402

CFG = {"exe": "/x/build-hip/maya-ds4", "backend": "hip", "args": ["--pack", "/p"]}


class Base:
    """A stand-in for StrataEngine: records the command it was started with."""

    def __init__(self, exe, args, cwd=None, log=None, env=None):
        self.spawn = (exe, list(args), cwd, log, env)
        self.started = self.spawn

    def alive(self):
        return True


class TestMixedGpus(unittest.TestCase):
    def test_auto_where_found(self):
        real = (MG.nvidia_listed, MG.windows, MG.Path.is_file, MG.AUTO)
        try:
            MG.Path.is_file = lambda self: True
            MG.windows = lambda: False
            MG.nvidia_listed = lambda: False   # (no NVIDIA card: as before)
            self.assertIsNone(MG.config_of(dict(CFG)))
            MG.nvidia_listed = lambda: True    # (a card and a CUDA build: on by itself where AUTO)
            MG.AUTO = False
            self.assertIsNone(MG.config_of(dict(CFG)))   # (AUTO False: only said)
            MG.AUTO = True
            self.assertEqual(MG.config_of(dict(CFG))["layers"], "auto")
            self.assertIsNone(MG.config_of(dict(CFG, mixed_gpus=False)))   # (switched off)
            self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=6))["layers"], 6)
            self.assertIsNone(MG.config_of(dict(CFG, backend="cuda")))
            MG.windows = lambda: True           # (Windows: as before)
            self.assertIsNone(MG.config_of(dict(CFG)))
        finally:
            MG.nvidia_listed, MG.windows, MG.Path.is_file, MG.AUTO = real

    def test_off_when_not_found(self):
        real = MG.nvidia_listed
        try:
            MG.nvidia_listed = lambda: False
            self.assertIsNone(MG.config_of(dict(CFG)))
        finally:
            MG.nvidia_listed = real
        self.assertIsNone(MG.config_of(dict(CFG, mixed_gpus=False)))

    def test_on_and_layers(self):
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True))["layers"], "auto")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=8))["layers"], 8)
        self.assertTrue(MG.config_of(dict(CFG, mixed_gpus=True))["exe"].endswith(os.path.join("build-cuda", "maya-ds4")))

    def test_mode(self):
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True))["mode"], MG.MODE)
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_mode="helper"))["mode"], "helper")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_mode="split"))["mode"], "split")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_mode="x"))["mode"], MG.MODE)
        # the helper's experts (hot: the most-routed; cold: the ones the AMD GPU's VRAM does not hold) and its CPUs
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True))["experts"], "hot")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_experts="cold"))["experts"], "cold")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_experts="x"))["experts"], "hot")
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True))["cpus"], [])
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_cpus="14,15,30-31"))["cpus"], [14, 15, 30, 31])
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_cpus=[3, 2]))["cpus"], [2, 3])
        self.assertEqual(MG.config_of(dict(CFG, mixed_gpus=True, mixed_helper_cpus="a"))["cpus"], [])

    def test_only_hip_deepseek(self):
        self.assertIsNone(MG.config_of(dict(CFG, mixed_gpus=True, backend="cuda")))
        self.assertIsNone(MG.config_of(dict(CFG, mixed_gpus=True, exe="/x/build/maya")))

    def test_flags(self):
        a = ["--pack", "/p", "--ablate", "d.gguf", "--ablate-default", "off", "--threads", "off"]
        self.assertEqual(MG.set_flag(MG.strip_flags(a, MG.ABLATE_FLAGS), "--threads", "on"),
                         ["--pack", "/p", "--threads", "on"])
        self.assertEqual(MG.set_flag(["--prefill-chunk", "2048"], "--prefill-chunk", "4096", keep=True),
                         ["--prefill-chunk", "2048"])

    def test_no_cuda_build_runs_one_gpu(self):
        cls = MG.engine_class(Base, lambda pid: None)
        e = cls("/x/build-hip/maya-ds4", ["--pack", "/p"], mixed={"layers": "auto", "exe": "/nope/maya-ds4", "gpu": 0})
        self.assertEqual(e.started[0], "/x/build-hip/maya-ds4")   # the AMD GPU alone, its own command
        self.assertFalse(e.mixed_on)
        self.assertIn("not on Windows" if os.name == "nt" else "no CUDA build", e.mixed_off)

    def test_parallel_runs_one_gpu(self):
        cls = MG.engine_class(Base, lambda pid: None)
        e = cls("/x/build-hip/maya-ds4", ["--pack", "/p", "--parallel", "2"],
                mixed={"layers": "auto", "exe": sys.executable, "gpu": 0})
        self.assertFalse(e.mixed_on)
        self.assertIn("not on Windows" if os.name == "nt" else "--parallel", e.mixed_off)

    def test_nemochonk_cuda_and_hip_both_directions(self):
        nc_hip = {"exe": "/x/build-hip/maya-nemochonk", "backend": "hip", "args": ["--model", "/m.gguf"]}
        nc_cuda = {"exe": "/x/build-cuda/maya-nemochonk", "backend": "cuda", "args": ["--model", "/m.gguf"]}
        nc_sycl = {"exe": "/x/build-sycl/maya-nemochonk", "backend": "sycl", "args": ["--model", "/m.gguf"]}

        real = (MG.nvidia_listed, MG.amd_listed, MG.windows, MG.Path.is_file, MG.AUTO)
        try:
            MG.Path.is_file = lambda self: True
            MG.windows = lambda: False
            MG.AUTO = True

            # HIP lead + NVIDIA CUDA helper
            MG.nvidia_listed = lambda: True
            MG.amd_listed = lambda: False
            m1 = MG.config_of(dict(nc_hip))
            self.assertIsNotNone(m1)
            self.assertEqual(m1["engine"], "maya-nemochonk")
            self.assertEqual(m1["lead_backend"], "hip")
            self.assertEqual(m1["helper_backend"], "cuda")
            self.assertEqual(m1["mode"], "helper")
            self.assertEqual(m1["experts"], "auto")
            self.assertTrue(m1["exe"].endswith(os.path.join("build-cuda", "maya-nemochonk")))
            self.assertIsNone(MG.why_not(dict(nc_hip)))

            # CUDA lead + AMD HIP helper
            MG.nvidia_listed = lambda: False
            MG.amd_listed = lambda: True
            m2 = MG.config_of(dict(nc_cuda))
            self.assertIsNotNone(m2)
            self.assertEqual(m2["engine"], "maya-nemochonk")
            self.assertEqual(m2["lead_backend"], "cuda")
            self.assertEqual(m2["helper_backend"], "hip")
            self.assertEqual(m2["mode"], "helper")
            self.assertEqual(m2["experts"], "auto")
            self.assertTrue(m2["exe"].endswith(os.path.join("build-hip", "maya-nemochonk")))
            self.assertIsNone(MG.why_not(dict(nc_cuda)))

            # Expert placement mode override (cold / hot / invalid -> auto)
            self.assertEqual(MG.config_of(dict(nc_cuda, mixed_gpus=True, mixed_helper_experts="cold"))["experts"], "cold")
            self.assertEqual(MG.config_of(dict(nc_cuda, mixed_gpus=True, mixed_helper_experts="hot"))["experts"], "hot")
            self.assertEqual(MG.config_of(dict(nc_cuda, mixed_gpus=True, mixed_helper_experts="bogus"))["experts"], "auto")

            # Explicit mixed_gpus=False disables auto
            self.assertIsNone(MG.config_of(dict(nc_cuda, mixed_gpus=False)))

            # SYCL is NOT enabled (CUDA + AMD only)
            self.assertIsNone(MG.config_of(dict(nc_sycl, mixed_gpus=True)))
            self.assertIsNotNone(MG.why_not(dict(nc_sycl)))

            # run_env_clean strips stale NC_RHELPER vars
            cleaned = MG.run_env_clean({"MAYA_NC_RHELPER": "old", "MAYA_NC_RHELPER_SERVE": "old2",
                                        "MAYA_NC_RHELPER_MODE": "cold", "KEEP_ME": "1"})
            self.assertEqual(cleaned, {"KEEP_ME": "1"})
        finally:
            MG.nvidia_listed, MG.amd_listed, MG.windows, MG.Path.is_file, MG.AUTO = real

    def test_nemochonk_missing_helper_falls_back(self):
        cls = MG.engine_class(Base, lambda pid: None)
        e = cls("/x/build-cuda/maya-nemochonk", ["--model", "/m.gguf"],
                mixed={"engine": "maya-nemochonk", "lead_backend": "cuda", "helper_backend": "hip",
                       "layers": "auto", "exe": "/nope/maya-nemochonk", "gpu": 0, "mode": "helper", "experts": "auto"})
        self.assertEqual(e.started[0], "/x/build-cuda/maya-nemochonk")
        self.assertFalse(e.mixed_on)
        self.assertIn("not on Windows" if os.name == "nt" else "no HIP build", e.mixed_off)


if __name__ == "__main__":
    unittest.main()
