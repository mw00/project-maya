"""serve/mixed_gpus.py: the two-GPU mode's config switch (on by itself where found), its arguments, and its fallback to one GPU."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
    @unittest.skipUnless(hasattr(os, "pread"), "Linux remote helper")
    def test_ds4_helper_vram_is_from_this_start_only(self):
        class Lead(Base):
            def __init__(self, *args):
                super().__init__(*args)
                self.info = {}

        cls = MG.engine_class(Lead, lambda pid: None)
        mixed = {"engine": "maya-ds4", "mode": "helper", "exe": sys.executable, "gpu": 0}
        row = b"VRAM dev=0 pci=00000000:C5:00.0 total=1000 free=200 helper=600\n"
        with tempfile.TemporaryDirectory() as tmp, patch.object(MG.subprocess, "Popen") as spawn:
            log = str(Path(tmp) / "test.log")
            for target, output, expected in ((log, row, 600), (log, b"no report\n", None),
                                             (None, row, 600), (log, b"VRAM dev=0 pci=- helper=1\n", None)):
                with self.subTest(log=target, output=output):
                    def launch(*args, **kwargs):
                        os.write(kwargs["stdout"].fileno(), output)
                        return spawn.return_value

                    spawn.side_effect = launch
                    eng = cls("maya-ds4", ["--pack", "/p"], log=target, mixed=mixed)
                    self.assertEqual((eng.helper_vram or {}).get("helper"), expected)
                    if expected:
                        self.assertEqual(eng.helper_vram["pci"], "0000:c5:00")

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

    def test_nemochonk_helper_env_mixed_gpu_nonzero(self):
        if os.name == "nt":
            return
        launched = []

        class FakeProc:
            pid = 42424

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                return 0

        def fake_popen(cmd, **kw):
            launched.append((list(cmd), dict(kw.get("env") or {})))
            return FakeProc()

        class BaseWithInfo(Base):
            def __init__(self, exe, args, cwd=None, log=None, env=None):
                super().__init__(exe, args, cwd, log, env)
                self.info = {}

            def close(self):
                pass

        cls = MG.engine_class(BaseWithInfo, lambda pid: None)
        real = (MG.subprocess.Popen, MG.Path.is_file)
        try:
            MG.subprocess.Popen = fake_popen
            MG.Path.is_file = lambda self: True

            # HIP helper with mixed_gpu=1: must set only ROCR_VISIBLE_DEVICES=1 (never HIP_VISIBLE_DEVICES=1 too)
            parent_env = {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
            e = cls("/x/build-cuda/maya-nemochonk", ["--model", "/m.gguf"], env=parent_env,
                    mixed={"engine": "maya-nemochonk", "lead_backend": "cuda", "helper_backend": "hip",
                           "layers": "auto", "exe": "/x/build-hip/maya-nemochonk", "gpu": 1,
                           "mode": "helper", "experts": "cold"})
            self.assertTrue(e.mixed_on)
            self.assertEqual(len(launched), 1)
            hcmd, henv = launched[0]
            self.assertEqual(henv.get("ROCR_VISIBLE_DEVICES"), "1")
            self.assertNotIn("HIP_VISIBLE_DEVICES", henv)
            self.assertNotIn("CUDA_VISIBLE_DEVICES", henv)
            self.assertEqual(hcmd[hcmd.index("--gpus") + 1], "0")
            shm_name = hcmd[hcmd.index("--rhelper-serve") + 1]
            self.assertEqual(e.started[4].get("MAYA_NC_RHELPER"), shm_name)
            e.close()

            # CUDA helper with mixed_gpu=2: must set CUDA_VISIBLE_DEVICES=2 and drop both HIP/ROCR vars
            e2 = cls("/x/build-hip/maya-nemochonk", ["--model", "/m.gguf"], env=parent_env,
                     mixed={"engine": "maya-nemochonk", "lead_backend": "hip", "helper_backend": "cuda",
                            "layers": "auto", "exe": "/x/build-cuda/maya-nemochonk", "gpu": 2,
                            "mode": "helper", "experts": "hot"})
            self.assertTrue(e2.mixed_on)
            self.assertEqual(len(launched), 2)
            _, henv2 = launched[1]
            self.assertEqual(henv2.get("CUDA_VISIBLE_DEVICES"), "2")
            self.assertEqual(henv2.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")
            self.assertNotIn("HIP_VISIBLE_DEVICES", henv2)
            self.assertNotIn("ROCR_VISIBLE_DEVICES", henv2)
            e2.close()
        finally:
            MG.subprocess.Popen, MG.Path.is_file = real

    def test_nemochonk_explicit_off_skips_autodetect_both_vendors(self):
        """Explicit mixed_gpus=False / 'off' must short-circuit BEFORE auto_found for both CUDA and HIP leads."""
        nc_hip = {"exe": "/x/build-hip/maya-nemochonk", "backend": "hip", "args": ["--model", "/m.gguf"]}
        nc_cuda = {"exe": "/x/build-cuda/maya-nemochonk", "backend": "cuda", "args": ["--model", "/m.gguf"]}
        probed = []
        real = (MG.auto_found, MG.nvidia_listed, MG.amd_listed)
        try:
            MG.auto_found = lambda cfg: probed.append(cfg.get("backend")) or True
            MG.nvidia_listed = lambda: probed.append("nvidia") or True
            MG.amd_listed = lambda: probed.append("amd") or True
            for cfg in (nc_hip, nc_cuda):
                for off_val in (False, 0, "off", "false", "0", ""):
                    self.assertIsNone(MG.config_of(dict(cfg, mixed_gpus=off_val)))
            self.assertEqual(probed, [], "explicit off must not invoke auto_found / vendor probes")
        finally:
            MG.auto_found, MG.nvidia_listed, MG.amd_listed = real

    def test_stale_managed_partner_skip_preserves_custom_exe_and_preference(self):
        """MAYA_MIXED_SKIP_MANAGED=1 skips stale managed partner binary for this launch
        (both auto and explicit on, both vendors) while preserving custom mixed_exe."""
        nc_hip = {"exe": "/x/build-hip/maya-nemochonk", "backend": "hip", "args": ["--model", "/m.gguf"]}
        nc_cuda = {"exe": "/x/build-cuda/maya-nemochonk", "backend": "cuda", "args": ["--model", "/m.gguf"]}
        real = (MG.windows, MG.nvidia_listed, MG.amd_listed, MG.Path.is_file, MG.AUTO)
        old_env = os.environ.get("MAYA_MIXED_SKIP_MANAGED")
        try:
            MG.windows = lambda: False
            MG.nvidia_listed = lambda: True
            MG.amd_listed = lambda: True
            MG.Path.is_file = lambda self: True
            MG.AUTO = True
            os.environ["MAYA_MIXED_SKIP_MANAGED"] = "1"
            for cfg in (nc_hip, nc_cuda):
                # Auto selection must skip stale managed binary
                self.assertFalse(MG.auto_found(cfg))
                self.assertIsNone(MG.config_of(dict(cfg)))
                # Explicit mixed_gpus=True must also skip stale managed binary for this launch
                self.assertIsNone(MG.config_of(dict(cfg, mixed_gpus=True)))
                # Custom mixed_exe must NOT be skipped by managed refresh failure
                custom = dict(cfg, mixed_gpus=True, mixed_exe="/custom/bin/maya-nemochonk")
                got = MG.config_of(custom)
                self.assertIsNotNone(got)
                self.assertEqual(got["exe"], "/custom/bin/maya-nemochonk")
        finally:
            if old_env is None:
                os.environ.pop("MAYA_MIXED_SKIP_MANAGED", None)
            else:
                os.environ["MAYA_MIXED_SKIP_MANAGED"] = old_env
            MG.windows, MG.nvidia_listed, MG.amd_listed, MG.Path.is_file, MG.AUTO = real

    def test_failed_discovery_with_stale_managed_binary_skips_in_real_launch_env(self):
        """Empty, raising, and unrecognised discovery results on both CUDA and HIP leads
        cause maya.server_command() to return MAYA_MIXED_SKIP_MANAGED=1 when the managed partner
        binary is stale, and passing that real env into MG.config_of / MG.auto_found skips the
        old binary for both explicit-on and auto selection even when the server probe succeeds."""
        import json
        import tempfile
        from types import SimpleNamespace
        from unittest import mock
        import maya

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "build-cuda").mkdir()
            (root / "build-hip").mkdir()
            cuda_exe = root / "build-cuda" / "maya-nemochonk"
            hip_exe = root / "build-hip" / "maya-nemochonk"
            cuda_exe.write_bytes(b"#!/bin/sh\n")
            hip_exe.write_bytes(b"#!/bin/sh\n")
            tok_dir = root / "tok"
            tok_dir.mkdir()
            (tok_dir / "vocab.json").write_text("{}", encoding="utf-8")
            (tok_dir / "chat_template.jinja").write_text("", encoding="utf-8")
            (root / "m.gguf").write_bytes(b"GGUF")

            for lead_be, lead_exe, partner_dir in (
                ("cuda", cuda_exe, "build-hip"),
                ("hip", hip_exe, "build-cuda"),
            ):
                stamp = root / f"build-{lead_be}" / "MAYA-BUILD.json"
                stamp.write_text(
                    json.dumps({"src": "cur-src", "archs": ["gfx1151"] if lead_be == "hip" else [86],
                                "rocm": "/opt/rocm", "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                (root / partner_dir / "MAYA-BUILD.json").write_text(
                    json.dumps({"src": "old-src", "archs": ["gfx1151"] if partner_dir == "build-hip" else [86],
                                "targets": ["maya-nemochonk"]}),
                    encoding="utf-8",
                )
                disc_cases = (
                    ("empty", lambda: []),
                    ("raising", mock.Mock(side_effect=OSError("discovery crashed"))),
                    ("unrecognised", lambda _be=lead_be: (
                        [{"index": 0, "arch": "gfx9999", "name": "UnlistedAMD", "vram_gb": 16.0}]
                        if _be == "cuda"
                        else [{"index": 0, "arch": 30, "name": "TooOldNV", "vram_gb": 4.0}]
                    )),
                )
                for case_name, disc_fn in disc_cases:
                    for mixed_val in (True, None):
                        cfg_p = root / f"cfg-{lead_be}-{case_name}-{mixed_val}.json"
                        cfg = {
                            "exe": str(lead_exe),
                            "backend": lead_be,
                            "gpu": [0],
                            "tokenizer": str(tok_dir),
                            "chat_template": str(tok_dir / "chat_template.jinja"),
                            "args": ["--serve", "--model", str(root / "m.gguf")],
                            "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
                        }
                        if mixed_val is not None:
                            cfg["mixed_gpus"] = mixed_val
                        cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
                        a_start = SimpleNamespace(port=8080, host="127.0.0.1", api_key=None, gpus=None, gpu=None,
                                                  no_start=False, yes=True)
                        with mock.patch.object(maya, "WIN", False), \
                             mock.patch.object(maya, "ROOT", root), \
                             mock.patch.object(maya, "STAMP", stamp), \
                             mock.patch.object(maya, "refresh_engine", lambda c: None), \
                             mock.patch.object(maya, "unattended_start", return_value="yes"), \
                             mock.patch.object(maya, "skip_start_calibrations", lambda *a: None), \
                             mock.patch.object(maya, "add_profile", return_value=False), \
                             mock.patch.object(maya, "stale_tuning", return_value=None), \
                             mock.patch.object(maya, "warn", lambda *a: None), \
                             mock.patch.object(maya, "say", lambda *a: None), \
                             mock.patch.object(maya.S, "UI", None), \
                             mock.patch.object(maya.S, "source_hash", return_value="cur-src"), \
                             mock.patch.object(maya.S, "amd_gpus", side_effect=disc_fn if lead_be == "cuda" else (lambda: [])), \
                             mock.patch.object(maya.S, "gpus", side_effect=disc_fn if lead_be == "hip" else (lambda: [])):
                            _cmd, launch_env, _info = maya.server_command(cfg_p, a_start)

                        self.assertEqual(launch_env.get("MAYA_MIXED_SKIP_MANAGED"), "1", f"{lead_be}/{case_name}/{mixed_val}")
                        with mock.patch.dict("os.environ", launch_env, clear=True), \
                             mock.patch.object(MG, "windows", return_value=False), \
                             mock.patch.object(MG, "AUTO", True), \
                             mock.patch.object(MG, "nvidia_listed", return_value=True), \
                             mock.patch.object(MG, "amd_listed", return_value=True):
                            self.assertFalse(MG.auto_found(cfg))
                            self.assertIsNone(MG.config_of(cfg))
                            # Explicit off stays off and custom mixed_exe stays usable
                            self.assertIsNone(MG.config_of(dict(cfg, mixed_gpus=False)))
                            custom = dict(cfg, mixed_gpus=True, mixed_exe="/custom/maya-nemochonk")
                            self.assertEqual(MG.config_of(custom)["exe"], "/custom/maya-nemochonk")




class TestIssue2032GuardsAndFallback(unittest.TestCase):
    def test_ds4_multi_gpu_helper_refused_up_front(self):
        from unittest import mock
        cfg = {
            "exe": "/opt/maya/build-hip/maya-ds4",
            "backend": "hip",
            "gpu": [0, 1],
            "mixed_gpus": True,
            "mixed_mode": "helper",
            "mixed_exe": "/opt/maya/build-cuda/maya-ds4",
        }
        with mock.patch.dict("os.environ", {}, clear=False), \
             mock.patch.object(MG, "windows", return_value=False), \
             mock.patch.object(MG, "nvidia_listed", return_value=True), \
             mock.patch("pathlib.Path.is_file", return_value=True):
            os.environ.pop("MAYA_DS4_RHELPER_TP", None)
            os.environ.pop("DS4_RHELPER_TP", None)
            why = MG.why_not(cfg)
            self.assertIsNotNone(why)
            self.assertIn("one GPU", why)
            self.assertFalse(MG.auto_found(cfg))
            self.assertIsNone(MG.config_of(cfg))
            # Split mode on multi-GPU lead stays allowed
            self.assertIsNone(MG.why_not(dict(cfg, mixed_mode="split")))
            self.assertEqual(MG.config_of(dict(cfg, mixed_mode="split"))["mode"], "split")
            # Single-GPU lead in helper mode stays allowed
            self.assertIsNone(MG.why_not(dict(cfg, gpu=[0])))
            self.assertEqual(MG.config_of(dict(cfg, gpu=[0]))["mode"], "helper")
        # Multi-GPU cold helper with MAYA_DS4_RHELPER_TP=1 stays allowed
        with mock.patch.dict("os.environ", {"MAYA_DS4_RHELPER_TP": "1"}, clear=False), \
             mock.patch.object(MG, "windows", return_value=False), \
             mock.patch.object(MG, "nvidia_listed", return_value=True), \
             mock.patch("pathlib.Path.is_file", return_value=True):
            cold_cfg = dict(cfg, mixed_helper_experts="cold")
            self.assertIsNone(MG.why_not(cold_cfg))
            self.assertEqual(MG.config_of(cold_cfg)["mode"], "helper")

    def test_fallback_waits_for_gpu_release_when_failed_proc_already_exited(self):
        from unittest import mock

        class FakeBase:
            init_calls = []

            def __init__(self, *spawn):
                self.init_calls.append(spawn)

        waited = []
        Mixed = MG.engine_class(FakeBase, waited.append)
        dead_proc = mock.Mock()
        dead_proc.pid = 424242
        dead_proc.poll.return_value = 1

        # 1) __init__ fallback path
        def fail_start(self_obj, spawn):
            self_obj.proc = dead_proc
            raise MG.Unavailable("helper failed")

        FakeBase.init_calls = []
        with mock.patch.object(Mixed, "_start_mixed", fail_start):
            obj = Mixed.__new__(Mixed)
            obj.mixed_cfg = {"engine": "maya-ds4", "lead_backend": "hip", "mode": "helper"}
            obj.__init__("maya-ds4", ["--serve"], "/tmp", None, {})
        dead_proc.kill.assert_not_called()
        self.assertEqual(waited, [424242])
        self.assertEqual(len(FakeBase.init_calls), 1)

        # 2) _use fallback path (returning from alone_for back to mixed)
        waited.clear()
        FakeBase.init_calls = []
        dead_proc2 = mock.Mock()
        dead_proc2.pid = 535353
        dead_proc2.poll.return_value = 1

        def fail_start2(self_obj, spawn):
            self_obj.proc = dead_proc2
            raise MG.Unavailable("helper failed on reload")

        with mock.patch.object(Mixed, "_start_mixed", fail_start2), \
             mock.patch.object(Mixed, "_end_engine", lambda self_obj: None), \
             mock.patch.object(Mixed, "_stop_part", lambda self_obj: None):
            obj.mixed_on = False
            obj.alone_for = "vision"
            obj._use(None, ("maya-ds4", ["--serve"], "/tmp", None, {}))
        dead_proc2.kill.assert_not_called()
        self.assertEqual(waited, [535353])
        self.assertEqual(len(FakeBase.init_calls), 1)


if __name__ == "__main__":
    unittest.main()
