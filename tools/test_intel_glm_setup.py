"""tools/test_intel_glm_setup.py - maya.py's setup of GLM-5.3-Flash Maya-XS on the Intel backend (experimental):

  a) the Intel model question lists Inkling 2 Mini first (the default, --yes's answer), then GLM-5.3-Flash Maya-XS,
     Maya-M and Maya-L; --model with those quants' names is accepted with --backend intel;
  b) every other model, every other GLM quant and GGUF files of the user's own are refused there in one line;
  c) no memory check on Intel (glm_fit_gate is not asked): the disk alone, and one line when the RAM is under the
     model's size - an NVIDIA setup still asks glm_fit_gate;
  d) the config written on Intel: the backend, the four engine settings, the cache in VRAM as int8, no --parallel,
     no drafter, no pictures;
  e) the config of the same model on an NVIDIA card or an AMD GPU is what it was;
  f) under WSL2 only: files on a Windows drive copied once to the Linux disk (asked; --yes copies), a copy made
     before used, one line when there is no room; the WSL2 memory line with the setting to raise.
No GPU, no model.

    python -m unittest tools.test_intel_glm_setup -v
"""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import maya  # noqa: E402

QUANT = maya.INTEL_GLM_QUANT
ARC = {"index": 0, "name": "Intel(R) Arc(TM) B580 Graphics", "vram_gb": 12.0, "discrete": True, "vendor": "intel"}
ARC2 = {"index": 1, "name": "Intel(R) Arc(TM) B580 Graphics", "vram_gb": 12.0, "discrete": True, "vendor": "intel"}
INTEL_PC = {"backend": "intel", "gpus": [ARC], "archs": []}
INTEL_PC2 = {"backend": "intel", "gpus": [ARC, ARC2], "archs": []}
CUDA_PC = {"backend": "cuda", "gpus": [{"index": 0, "name": "RTX", "vram_gb": 24.0, "arch": 86}], "archs": [86]}
HIP_PC = {"backend": "hip", "gpus": [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100",
                                      "vram_gb": 24.0}], "archs": ["gfx1100"]}


class Stop(Exception):
    """Ends a setup under test at a known place."""


def args(**kw) -> SimpleNamespace:
    base = dict(backend="intel", model=None, model_dir=None, gguf_dir=None, draft=None, parallel=None, yes=False,
                gpu=None, gpus=None, models_dir=None, context=None, env=[], port=None, host=None, api_key=None,
                qwen_quant=None, hy4_quant=None, mm3_quant=None, calibrate=False, no_start=False)
    return SimpleNamespace(**{**base, **kw})


class Picker(unittest.TestCase):
    def test_rows_and_default(self):
        with patch.object(maya, "qwen4_fitq_runs_here", return_value=True), patch.object(maya.S, "is_wsl", return_value=False):
            with patch.object(maya, "choose", return_value=0) as choose:
                self.assertEqual(maya.choose_intel_model(args(), {}), maya.QWEN4)
            rows, default = choose.call_args.args[2], choose.call_args.args[3]
            self.assertEqual(rows[0][0], maya.QWEN4_SHOWN)           # (Qwen4-35B-A3B first and recommended with FITQ)
            self.assertEqual(rows[0][1], "recommended")
            self.assertEqual(rows[1][0], maya.IK2_SHOWN)
            self.assertEqual(rows[2][0], maya.INTEL_GLM_SHOWN)
            self.assertIn("experimental", rows[2][1])
            self.assertEqual([r[0] for r in rows[3:5]], [maya.Q.shown("glm", q) for q in maya.INTEL_GLM_QUANTS[1:]])
            self.assertIn("GB of files", rows[3][2])                   # (Maya-M's and Maya-L's rows, as Maya-XS's)
            self.assertEqual(rows[5][0], maya.NEMOCHONK_SHOWN)
            self.assertIn(maya.Q.SHOWN["deepseek"], rows[6][0])        # (DeepSeek Maya-XS last, experimental)
            self.assertIn("experimental", rows[6][1])
            self.assertEqual(len(rows), 7)
            self.assertEqual(default, 0)
            with patch.object(maya, "choose", return_value=1):
                self.assertEqual(maya.choose_intel_model(args(), {}), maya.IK2)
            with patch.object(maya, "choose", return_value=2):
                self.assertEqual(maya.choose_intel_model(args(), {}), QUANT)
            with patch.object(maya, "choose", return_value=4):
                self.assertEqual(maya.choose_intel_model(args(), {}), "Maya-L")
        with patch.object(maya, "qwen4_fitq_runs_here", return_value=False), \
                patch.object(maya, "choose", return_value=1) as choose:
            self.assertEqual(maya.choose_intel_model(args(), {}), maya.IK2)
            self.assertEqual(choose.call_args.args[3], 1)            # (FITQ does not fit: Inkling stays default)

    def test_yes_keeps_inkling(self):
        with patch.object(maya, "say"), patch.object(maya, "qwen4_fitq_runs_here", return_value=True):
            self.assertEqual(maya.choose_intel_model(args(yes=True), {}), maya.QWEN4)
        with patch.object(maya, "say"), patch.object(maya, "qwen4_fitq_runs_here", return_value=False):
            self.assertEqual(maya.choose_intel_model(args(yes=True), {}), maya.IK2)

    def test_default_follows_the_setup_before(self):
        prev = {"backend": "intel", "args": ["--glm-pack", "x"], "installer": {"quant": QUANT}}
        with patch.object(maya, "qwen4_fitq_runs_here", return_value=True), \
                patch.object(maya, "choose", return_value=2) as choose:
            maya.choose_intel_model(args(), prev)
        self.assertEqual(choose.call_args.args[3], 2)
        for q, at in (("Maya-M", 3), ("Maya-L", 4)):               # (the quant set up before is the default)
            with patch.object(maya, "qwen4_fitq_runs_here", return_value=True), \
                    patch.object(maya, "choose", return_value=at) as choose:
                self.assertEqual(maya.choose_intel_model(args(), {**prev, "installer": {"quant": q}}), q)
            self.assertEqual(choose.call_args.args[3], at)

    def test_model_name_accepted(self):
        for name in (maya.INTEL_GLM_ID, QUANT, "GLM-5.3-Flash-Maya-XS"):
            a = args(model=name)
            self.assertIsNone(maya.model_option(a))
            self.assertEqual(a.model, QUANT)
            self.assertTrue(maya.intel_glm_asked(a, maya.choose_family(a, {})))
        for name, q in ((maya.Q.setup_id("glm", "Maya-M"), "Maya-M"), ("Maya-M", "Maya-M"),
                        (maya.Q.setup_id("glm", "Maya-L"), "Maya-L"), ("Maya-L", "Maya-L")):
            a = args(model=name)
            self.assertIsNone(maya.model_option(a))
            self.assertEqual(a.model, q)
            self.assertTrue(maya.intel_glm_asked(a, maya.choose_family(a, {})))
        a = args(model=QUANT)
        with patch.object(maya, "step"), patch.object(maya, "check_intel_pc", return_value=INTEL_PC) as check:
            self.assertIs(maya.check_pc(a, "glm"), INTEL_PC)
        self.assertEqual(check.call_args.kwargs, {"glm": True, "family": "glm"})

    def test_inkling_check_as_before(self):
        a = args(model=maya.IK2)
        with patch.object(maya, "step"), patch.object(maya, "check_intel_pc", return_value=INTEL_PC) as check:
            maya.check_pc(a, "ik2")
        self.assertEqual(check.call_args.args, (a,))
        self.assertEqual(check.call_args.kwargs, {})


class Refusals(unittest.TestCase):
    def refused(self, a, family):
        with patch.object(maya, "fail", side_effect=Stop) as fail, patch.object(maya, "step"), \
                patch.object(maya, "check_intel_pc", return_value=INTEL_PC):
            with self.assertRaises(Stop):
                maya.check_pc(a, family)
        self.assertEqual(fail.call_args.args[0], maya.INTEL_MODELS_ONLY)

    def test_other_models(self):
        self.refused(args(model=maya.MM3), "minimax")

    def test_deepseek_goes_to_the_intel_check(self):
        # (DeepSeek-V4.1-Flash: experimental on Intel - set_up_ds4 keeps to INTEL_DS4_QUANTS itself)
        with patch.object(maya, "fail", side_effect=Stop), patch.object(maya, "step"), \
                patch.object(maya.S, "is_wsl", return_value=False), \
                patch.object(maya, "check_intel_pc", return_value=INTEL_PC) as chk:
            self.assertEqual(maya.check_pc(args(model=maya.DS4), "deepseek"), INTEL_PC)
        self.assertTrue(chk.call_args.kwargs["glm"])
        self.assertIn(maya.Q.setup_id("deepseek", "1214-maya-xs"), maya.INTEL_MODELS_ONLY)

    def test_hy4_goes_to_the_intel_check(self):
        # (Hy4-Flash's Maya sizes: experimental on Intel - set_up_hy4 refuses Tencent's Q4_K_M there itself)
        with patch.object(maya, "fail", side_effect=Stop), patch.object(maya, "step"), \
                patch.object(maya, "check_intel_pc", return_value=INTEL_PC) as chk:
            self.assertEqual(maya.check_pc(args(model=maya.HY4), "hy4"), INTEL_PC)
        self.assertEqual(chk.call_args.kwargs, {"glm": True})
        self.assertIn(maya.Q.setup_id("hy4", "maya-xs"), maya.INTEL_MODELS_ONLY)

    def test_other_glm_quants(self):
        others = [q for q in maya.glm_downloads() if q not in maya.INTEL_GLM_QUANTS]
        self.assertTrue(others)
        for q in others:
            self.refused(args(model=q), "glm")

    def test_own_files(self):
        self.refused(args(model=QUANT, gguf_dir="somewhere"), "glm")
        self.refused(args(gguf_dir="somewhere"), "glm")

    def test_setup_refuses_before_the_pc_check(self):
        a = args(model=next(q for q in maya.MODELS if q not in maya.INTEL_GLM_QUANTS))
        with patch.object(maya, "fail", side_effect=Stop) as fail, patch.object(maya, "check_pc") as check:
            with self.assertRaises(Stop):
                maya._set_up(a, {})
        self.assertEqual(fail.call_args.args[0], maya.INTEL_MODELS_ONLY)
        check.assert_not_called()

    def test_parallel_refused(self):
        with patch.object(maya, "fail", side_effect=Stop) as fail:
            with self.assertRaises(Stop):
                maya._set_up(args(model=QUANT, parallel=2), {})
        self.assertIn("--parallel is not on Intel", fail.call_args.args[0])

    def test_refusal_line(self):
        self.assertIn("Intel backend runs", maya.INTEL_MODELS_ONLY)
        self.assertIn("only for now", maya.INTEL_MODELS_ONLY)
        self.assertIn(maya.INTEL_GLM_ID, maya.INTEL_MODELS_ONLY)


class Fit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def run_setup(self, a, pc):
        """_set_up up to the context question: (glm_fit_gate's calls, intel_glm_fit's calls)."""
        with patch.object(maya, "check_pc", return_value=pc), patch.object(maya, "step"), patch.object(maya, "ok"), \
                patch.object(maya.S, "model_named"), patch.object(maya, "configs", return_value=[]), \
                patch.object(maya, "choose_model", return_value=("download", QUANT)), \
                patch.object(maya, "glm_fit_gate", return_value=None) as gate, \
                patch.object(maya, "intel_glm_fit") as intel_fit, \
                patch.object(maya, "recommended_context", side_effect=Stop):
            with self.assertRaises(Stop):
                maya._set_up(a, {})
        return gate.call_count, intel_fit.call_count

    def test_gate_skipped_on_intel_only(self):
        self.assertEqual(self.run_setup(args(model=QUANT, models_dir=str(self.root)), INTEL_PC), (0, 1))
        self.assertEqual(self.run_setup(args(model=QUANT, backend="cuda", models_dir=str(self.root)), CUDA_PC), (1, 0))
        self.assertEqual(self.run_setup(args(model=QUANT, backend="hip", models_dir=str(self.root)), HIP_PC), (1, 0))

    def test_nvidia_gate_still_refuses(self):
        small = {"backend": "cuda", "gpus": [{"index": 0, "name": "small", "vram_gb": 4.0, "arch": 86}]}
        with patch.object(maya, "fail", side_effect=Stop):
            with self.assertRaises(Stop):
                maya.glm_fit_gate(args(backend="cuda"), QUANT, small, used={})

    def files(self, d: Path) -> None:
        d.mkdir(parents=True)
        for s in maya.local_shards(maya.MODELS[QUANT], d):
            s.write_bytes(b"x")

    def fit(self, a, ram, free_gb, complete):
        with patch.object(maya, "mem_gb", return_value=(ram, ram / 2)), patch.object(maya, "ok") as ok, \
                patch.object(maya.S, "is_wsl", return_value=False), \
                patch.object(maya, "warn") as warn, patch.object(maya, "fail", side_effect=Stop) as fail, \
                patch.object(maya, "file_incomplete", return_value=None if complete else "not all there"), \
                patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=free_gb * 1e9)):
            try:
                maya.intel_glm_fit(a, self.root / "models", QUANT)
            except Stop:
                pass
        return ok, warn, fail

    def test_little_ram_is_a_line_never_a_refusal(self):
        d = self.root / "have"
        self.files(d)
        ok, warn, fail = self.fit(args(model=QUANT, model_dir=str(d)), 16.0, 1.0, True)
        fail.assert_not_called()                                  # (no memory refusal, and no disk need: files there)
        self.assertEqual(warn.call_count, 1)
        self.assertIn("works on this PC, slower", warn.call_args.args[0])
        self.assertIn("read from the drive", warn.call_args.args[0])

    def test_enough_ram_says_no_check(self):
        d = self.root / "have"
        self.files(d)
        ok, warn, fail = self.fit(args(model=QUANT, model_dir=str(d)), 128.0, 1.0, True)
        fail.assert_not_called()
        warn.assert_not_called()
        self.assertTrue(any("no memory check on Intel" in c.args[0] for c in ok.call_args_list))
        self.assertTrue(any("drafting, pictures, several conversations" in c.args[0] for c in ok.call_args_list))

    def test_disk_is_checked_for_a_download(self):
        need = maya.MODELS[QUANT]["download_gb"] + maya.INTEL_GLM_DISK_SPARE_GB
        _, _, fail = self.fit(args(model=QUANT), 128.0, need - 5, False)
        self.assertEqual(fail.call_count, 1)
        self.assertIn("not enough free space", fail.call_args.args[0])
        _, _, fail = self.fit(args(model=QUANT), 128.0, need + 5, False)
        fail.assert_not_called()

    def test_model_dir_is_the_models_folder_on_intel_only(self):
        d = self.root / "have"
        self.assertEqual(maya.intel_model_dir(args(model=QUANT, model_dir=str(d))), d.resolve())
        self.assertIsNone(maya.intel_model_dir(args(model=QUANT)))
        self.assertIsNone(maya.intel_model_dir(args(model=QUANT, backend="cuda", model_dir=str(d))))
        self.assertIsNone(maya.intel_model_dir(args(model=QUANT, backend="hip", model_dir=str(d))))


class Wsl(unittest.TestCase):
    """GLM-5.3-Flash on Intel under WSL2: files on a Windows drive copied once to the Linux disk (asked), the WSL2
    memory line - and nothing of it anywhere else."""
    MOUNTS = ("/dev/sdd / ext4 rw,relatime 0 0\n"
              "C:\\134 /mnt/c 9p rw,noatime,aname=drvfs;path=C:\\;uid=0 0 0\n"
              "none /mnt/wsl tmpfs rw 0 0\n")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.win = self.root / "win" / QUANT
        self.win.mkdir(parents=True)
        for s in maya.local_shards(maya.MODELS[QUANT], self.win):
            s.write_bytes(b"model bytes " + s.name.encode())

    def test_windows_drive_by_mounts(self):
        self.assertTrue(maya.S.wsl_windows_drive("/mnt/c/Users/x/models", self.MOUNTS))
        self.assertTrue(maya.S.wsl_windows_drive("/mnt/c", self.MOUNTS))
        self.assertFalse(maya.S.wsl_windows_drive("/root/models", self.MOUNTS))
        self.assertFalse(maya.S.wsl_windows_drive("/mnt/cc/x", self.MOUNTS))
        self.assertFalse(maya.S.wsl_windows_drive("/mnt/wsl/x", self.MOUNTS))
        with patch.object(maya.S, "is_wsl", return_value=False):
            self.assertFalse(maya.S.wsl_windows_drive("/mnt/c/x"))

    def test_no_hard_disk_line_from_wsl_virtual_disks(self):
        with patch.object(maya, "WIN", False), patch.object(maya.S, "is_wsl", return_value=True), \
                patch.object(maya.S, "out", return_value="1\n") as out:
            self.assertFalse(maya.rotational(self.root))
        out.assert_not_called()

    def run_wsl(self, a, pick=0, wsl=True, host=0.0, vm=31.0, free_gb=500.0):
        on_win = lambda p: str(self.root / "win") in str(p)   # noqa: E731
        with patch.object(maya.S, "is_wsl", return_value=wsl), patch.object(maya.S, "wsl_windows_drive", on_win), \
                patch.object(maya.S, "wsl_host_ram_gb", return_value=host), \
                patch.object(maya, "mem_gb", return_value=(vm, vm / 2)), \
                patch.object(maya, "file_incomplete", return_value=None), \
                patch.object(maya, "choose", return_value=pick) as choose, \
                patch.object(maya, "wsl_copy_files") as copy, patch.object(maya, "ok") as ok, \
                patch.object(maya, "warn") as warn, \
                patch.object(maya.shutil, "disk_usage", return_value=SimpleNamespace(free=free_gb * 1e9)):
            maya.intel_glm_wsl(a, self.root / "models", QUANT)
        return choose, copy, ok, warn

    def test_nothing_outside_wsl(self):
        a = args(model=QUANT, model_dir=str(self.win))
        choose, copy, ok, warn = self.run_wsl(a, wsl=False, host=64.0)
        choose.assert_not_called(), copy.assert_not_called(), warn.assert_not_called(), ok.assert_not_called()
        self.assertEqual(a.model_dir, str(self.win))

    def test_files_on_a_windows_drive_are_copied_when_asked(self):
        a = args(model=QUANT, model_dir=str(self.win))
        choose, copy, _, warn = self.run_wsl(a, pick=0)
        self.assertEqual(choose.call_count, 1)
        self.assertEqual(choose.call_args.args[3], 0)                 # (copying is the default, --yes's answer)
        dst = self.root / "models" / QUANT
        self.assertEqual(copy.call_args.args[1], dst)
        self.assertEqual(a.model_dir, str(dst))
        warn.assert_not_called()

    def test_no_room_for_a_copy_is_a_line(self):
        a = args(model=QUANT, model_dir=str(self.win))
        choose, copy, _, warn = self.run_wsl(a, free_gb=50.0)
        choose.assert_not_called(), copy.assert_not_called()
        self.assertIn("no room to copy them", warn.call_args_list[0].args[0])
        self.assertEqual(a.model_dir, str(self.win))

    def test_files_used_where_they_are_on_the_other_answer(self):
        a = args(model=QUANT, model_dir=str(self.win))
        _, copy, _, _ = self.run_wsl(a, pick=1)
        copy.assert_not_called()
        self.assertEqual(a.model_dir, str(self.win))

    def test_a_copy_made_before_is_used(self):
        dst = self.root / "models" / QUANT
        dst.mkdir(parents=True)
        for s in maya.local_shards(maya.MODELS[QUANT], self.win):
            (dst / s.name).write_bytes(s.read_bytes())
        a = args(model=QUANT, model_dir=str(self.win))
        choose, copy, ok, _ = self.run_wsl(a)
        choose.assert_not_called(), copy.assert_not_called()
        self.assertEqual(a.model_dir, str(dst))
        self.assertIn("copy on the Linux disk is used", ok.call_args.args[0])

    def test_files_on_the_linux_disk_are_left_alone(self):
        lin = self.root / "lin"
        a = args(model=QUANT, model_dir=str(lin))
        choose, copy, _, warn = self.run_wsl(a)
        choose.assert_not_called(), copy.assert_not_called(), warn.assert_not_called()

    def test_memory_line(self):
        _, _, _, warn = self.run_wsl(args(model=QUANT), host=63.7, vm=31.0)
        self.assertEqual(warn.call_count, 1)
        self.assertIn("31 GB of this PC's 64 GB", warn.call_args.args[0])
        self.assertIn("memory=55GB", warn.call_args.args[0])
        self.assertIn(".wslconfig", warn.call_args.args[0])
        _, _, _, warn = self.run_wsl(args(model=QUANT), host=63.7, vm=55.0)   # (raised already: no line)
        warn.assert_not_called()
        _, _, _, warn = self.run_wsl(args(model=QUANT), host=0.0, vm=31.0)    # (Windows' RAM unknown: no line)
        warn.assert_not_called()

    @unittest.skipUnless(hasattr(os, "pread"), "WSL2's copy: Linux only")
    def test_copy_files(self):
        dst = self.root / "lin" / QUANT
        files = maya.local_shards(maya.MODELS[QUANT], self.win)
        big = files[0]
        big.write_bytes(bytes(range(256)) * 1000 + b"end")
        with patch.object(maya.S, "progress"):
            maya.wsl_copy_files(files, dst, threads=3, block=4096)
        for f in files:
            self.assertEqual((dst / f.name).read_bytes(), f.read_bytes())
        self.assertEqual([p for p in dst.iterdir() if p.name.endswith(".part")], [])


class Config(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pack = self.root / "models" / QUANT / "pack"
        for ctx in (
            patch.object(maya, "ROOT", self.root),
            patch.object(maya, "EXE", self.root / "build/maya"),
            patch.object(maya, "CAL_STORE", self.root / "calibration.json"),
            patch.object(maya, "say"),
            patch.object(maya.S, "say"),
            patch.object(maya, "step"),
            patch.object(maya.S, "gpus", return_value=[]),
            patch.object(maya, "mem_gb", return_value=(63.7, 40.0)),
            patch.object(maya, "profile_fits", return_value=False),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def write(self, pc, a=None) -> tuple:
        p = maya.write_config(a or args(backend=pc["backend"]), pc, {}, self.pack, QUANT, 32768, self.root / "models",
                              None, ("download", QUANT))
        return p, json.loads(p.read_text(encoding="utf-8"))

    def test_intel_defaults(self):
        p, cfg = self.write(INTEL_PC)
        self.assertEqual(p.name, f"maya-{QUANT.lower()}-intel.json")
        self.assertEqual(cfg["backend"], "intel")
        self.assertEqual(cfg["args"], ["--glm-pack", str(self.pack), "--max-context", "32768", "--expert-cache",
                                       "auto", "--prefill", "auto", "--kv-streaming", "off", "--kv", "int8"])
        env = maya.read_json(p).get("env") or {}
        for k, v in {"MAYA_GLM_NO_MTP": "1", "MAYA_GLM_NO_SPEC": "1", "MAYA_GLM_KDA_GRAPH": "0",
                     "MAYA_GLM_DSA_FFN_GRAPH": "0"}.items():
            self.assertEqual(env.get(k), v, k)
        for k, v in maya.INTEL_RUNTIME_ENV.items():
            self.assertEqual(env.get(k), v, k)
        self.assertNotIn("vision", cfg)
        self.assertNotIn("--parallel", cfg["args"])
        self.assertNotIn("--dflash", cfg["args"])
        self.assertEqual(cfg["installer"]["quant"], QUANT)
        self.assertTrue(maya.intel_glm_cfg(maya.read_json(p)))

    def test_intel_two_cards_switch_the_multi_device_layer_on(self):
        p, cfg = self.write(INTEL_PC2)
        self.assertEqual(cfg["gpu"], [0, 1])
        self.assertEqual(maya.read_json(p)["env"].get("MAYA_SYCL_MULTI_DEVICE"), "1")
        _, one = self.write(INTEL_PC)
        self.assertEqual(one["gpu"], [0])
        self.assertNotIn("MAYA_SYCL_MULTI_DEVICE", one.get("env") or {})

    def test_intel_again_drops_parallel_and_keeps_an_env_given(self):
        p, cfg = self.write(INTEL_PC)
        cfg["args"] += ["--parallel", "3"]
        p.write_text(json.dumps(cfg), encoding="utf-8")
        _, again = self.write(INTEL_PC, args(env=["MAYA_GLM_KDA_GRAPH=1"]))
        self.assertNotIn("--parallel", again["args"])
        self.assertEqual(again["args"][again["args"].index("--kv-streaming") + 1], "off")
        self.assertEqual(again["env"]["MAYA_GLM_KDA_GRAPH"], "1")     # (--env given now wins)
        self.assertEqual(again["env"]["MAYA_GLM_NO_MTP"], "1")

    def test_nvidia_config_unchanged(self):
        p, cfg = self.write(CUDA_PC)
        self.assertEqual(p.name, f"maya-{QUANT.lower()}.json")
        self.assertNotIn("backend", cfg)
        self.assertNotIn("env", cfg)
        self.assertEqual(cfg["args"], ["--glm-pack", str(self.pack), "--max-context", "32768", "--expert-cache",
                                       "auto", "--prefill", "auto", "--kv-streaming", maya.KV_STREAMING, "--kv", "int8"])
        a = args(backend="cuda", parallel=2)
        _, par = self.write(CUDA_PC, a)
        self.assertEqual(par["args"][par["args"].index("--parallel") + 1], "2")   # (--parallel stays NVIDIA's)

    def test_amd_config_unchanged(self):
        p, cfg = self.write(HIP_PC)
        self.assertEqual(p.name, f"maya-{QUANT.lower()}-hip.json")
        self.assertEqual(cfg["backend"], "hip")
        self.assertEqual(cfg["args"][cfg["args"].index("--kv-streaming") + 1], maya.KV_STREAMING)
        env = maya.read_json(p).get("env") or {}
        for k in list(maya.INTEL_GLM_ENV) + list(maya.INTEL_RUNTIME_ENV):
            self.assertNotIn(k, env)

    def test_which_configs_are_intel_glm(self):
        self.assertFalse(maya.intel_glm_cfg({}))
        self.assertFalse(maya.intel_glm_cfg({"backend": "intel", "args": ["--model", "x"],
                                             "installer": {"family": "ik2"}}))
        self.assertFalse(maya.intel_glm_cfg({"args": ["--glm-pack", "x"]}))          # (an NVIDIA GLM config)
        self.assertFalse(maya.intel_glm_cfg({"backend": "hip", "args": ["--glm-pack", "x"]}))


class FirstStart(unittest.TestCase):
    def test_held_line_from_the_log(self):
        with tempfile.TemporaryDirectory() as t:
            log = Path(t) / "maya.log"
            log.write_text("an older start\n" + maya.INTEL_GLM_HELD + " 1.0 GiB in VRAM\n", encoding="utf-8")
            seen = log.stat().st_size
            self.assertEqual(maya.intel_glm_held_line(log, seen, 0.0, 0.0), "")       # (an earlier start's: not shown)
            with open(log, "a", encoding="utf-8") as f:
                f.write("loading\n" + maya.INTEL_GLM_HELD + " 10.4 GiB in VRAM / 46.1 GiB in RAM / 10.2 GiB read "
                        "from the drive\nREADY\n")
            line = maya.intel_glm_held_line(log, seen, 0.0, 0.0)
            self.assertTrue(line.startswith(maya.INTEL_GLM_HELD))
            self.assertIn("10.2 GiB read from the drive", line)

    def test_other_configs_start_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            for cfg in ({"args": ["--glm-pack", "x"]}, {"backend": "hip", "args": ["--glm-pack", "x"]},
                        {"backend": "intel", "args": ["--model", "x"], "installer": {"family": "ik2"}}):
                p = Path(t) / "c.json"
                p.write_text(json.dumps(cfg), encoding="utf-8")
                with patch("threading.Thread") as thread:
                    maya.intel_glm_first_start(p, args())
                thread.assert_not_called()

    def test_build_lines_for_the_glm_engine_only(self):
        import inspect
        src = inspect.getsource(maya.compile_engine_intel)
        self.assertIn('if target == "maya":', src)
        self.assertIn("about 7 minutes", src)
        self.assertIn("about 1.5 minutes", src)
        self.assertNotIn("per_kernel", src)                           # (MAYA_SYCL_GLM_SPLIT stays at its default)
        self.assertNotIn("MAYA_SYCL_GLM_SPLIT", src)


if __name__ == "__main__":
    unittest.main()
