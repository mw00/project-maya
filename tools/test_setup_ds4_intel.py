"""DeepSeek-V4.1-Flash on Intel Arc (maya-ds4's SYCL build): the setup's quant list, its refusal of the others, the
config it writes (backend, the Arc runtime's environment, experimental), its config file name and the WSL2 pack folder."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import maya  # noqa: E402


class Stop(Exception):
    pass


def args(**kw) -> SimpleNamespace:
    base = dict(backend="intel", model=maya.DS4, ds4_quant=None, model_dir=None, gguf_dir=None, draft=None,
                parallel=None, yes=True, gpu=None, gpus=None, models_dir=None, context=None, env=[], port=None,
                host=None, api_key=None, no_vision=False, mmap_experts=None, vram_reserve_mib=None, fast_prefill=None,
                mixed_gpus=None, download_model=False, rebuild=False)
    return SimpleNamespace(**{**base, **kw})


class Quants(unittest.TestCase):
    def test_intel_quants_are_known(self):
        self.assertEqual(maya.INTEL_DS4_QUANTS, ("1214-maya-xs", "1214-maya-s"))
        for q in maya.INTEL_DS4_QUANTS:
            self.assertIn(q, maya.DS4_QUANTS)
            self.assertIn(maya.Q.setup_id("deepseek", q), maya.INTEL_MODELS_ONLY)

    def test_intel_gets_1214_maya_quants_only(self):
        # (an Arc card: DeepSeek offers 1214 Maya-XS and Maya-S, unsloth's 1214 files left out;
        #  64 GB RAM defaults to Maya-XS, >= 192 GB defaults to Maya-S)
        seen = []

        def fake_choose(q, intro, rows, default, yes, *x):
            seen.append((rows, default))
            return default

        mods = {"1214-maya-xs": {"download_gb": 278.0}, "1214-maya-s": {"download_gb": 311.0}}
        with patch.object(maya, "ds4_maya_published", return_value=True), \
                patch.object(maya, "ds4_1214_ud_offered", return_value=["1214-gguf-iq3_xxs"]), \
                patch.object(maya, "ds4_gguf_model", side_effect=mods.__getitem__), \
                patch.object(maya, "setup_gpus", return_value=[{"vram_gb": 12.0}]), \
                patch.object(maya, "mem_gb", return_value=(64.0, 50.0)), \
                patch.object(maya, "choose", side_effect=fake_choose):
            self.assertEqual(maya.choose_ds4_quant(args(), {}), "1214-maya-xs")
        self.assertEqual(len(seen[-1][0]), 2)
        self.assertIn("Maya-XS", seen[-1][0][0][0])
        self.assertIn("Maya-S", seen[-1][0][1][0])
        with patch.object(maya, "ds4_maya_published", return_value=True), \
                patch.object(maya, "ds4_1214_ud_offered", return_value=["1214-gguf-iq3_xxs"]), \
                patch.object(maya, "ds4_gguf_model", side_effect=mods.__getitem__), \
                patch.object(maya, "setup_gpus", return_value=[{"vram_gb": 64.0}]), \
                patch.object(maya, "mem_gb", return_value=(192.0, 170.0)), \
                patch.object(maya, "choose", side_effect=fake_choose):
            self.assertEqual(maya.choose_ds4_quant(args(), {}), "1214-maya-s")

    def test_intel_explicit_maya_s_accepted(self):
        with patch.object(maya, "WIN", True), \
                patch.object(maya, "check_intel_pc", return_value={"backend": "intel"}) as check:
            maya.check_pc(args(check=True), "deepseek", True, "1214-maya-s")
        check.assert_called_once()

    def test_other_quants_refused(self):
        for bad in ("gguf-q8", "maya-xs", "maya-s", "1214-maya-m", "1214-gguf-iq3_xxs"):
            with patch.object(maya, "fail", side_effect=Stop) as fail, \
                    patch.object(maya, "choose_ds4_quant", return_value=bad):
                with self.assertRaises(Stop):
                    maya.set_up_ds4(args(ds4_quant=bad), {})
            self.assertIn("on Intel", fail.call_args.args[0])
            self.assertIn("Maya-S", fail.call_args.args[0])

    def test_1214_maya_s_reuses_maya_xs_engram_tables(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp)
            xs_dir = models / f"{maya.DS4_1214}-Maya-GGUF" / "Maya-XS"
            s_dir = models / f"{maya.DS4_1214}-Maya-GGUF" / "Maya-S"
            xs_dir.mkdir(parents=True)
            s_dir.mkdir(parents=True)
            b1, b2 = b"engram-table-0" * 8, b"engram-table-1" * 9
            h1, h2 = hashlib.sha256(b1).hexdigest(), hashlib.sha256(b2).hexdigest()
            (xs_dir / "xs-00004-of-00005.gguf").write_bytes(b1)
            (xs_dir / "xs-00005-of-00005.gguf").write_bytes(b2)
            fake_man = {
                "quants": {
                    "Maya-XS": {"files": {"Maya-XS/xs-00001-of-00005.gguf": [10, "a" * 64],
                                          "Maya-XS/xs-00004-of-00005.gguf": [len(b1), h1],
                                          "Maya-XS/xs-00005-of-00005.gguf": [len(b2), h2]}},
                    "Maya-S": {"files": {"Maya-S/s-00001-of-00006.gguf": [20, "b" * 64],
                                         "Maya-S/s-00005-of-00006.gguf": [len(b1), "c" * 64],
                                         "Maya-S/s-00006-of-00006.gguf": [len(b2), "d" * 64]}},
                },
                "unsloth": {"side": {"tables": {"files": {
                    "Maya-XS/xs-00004-of-00005.gguf": [len(b1), h1],
                    "Maya-XS/xs-00005-of-00005.gguf": [len(b2), h2],
                }}}},
            }
            m = {
                "files": {"s-00001-of-00006.gguf": 20, "s-00005-of-00006.gguf": len(b1), "s-00006-of-00006.gguf": len(b2)},
                "sha256": {"s-00001-of-00006.gguf": "b" * 64, "s-00005-of-00006.gguf": "c" * 64, "s-00006-of-00006.gguf": "d" * 64},
                "download_gb": (20 + len(b1) + len(b2)) / 1e9,
            }
            with patch.object(maya, "read_json", return_value=fake_man), patch.object(maya, "say"):
                plan = maya.ds4_shared_tables("1214-maya-s", s_dir, models, m)
            self.assertIsNotNone(plan)
            self.assertEqual(sorted(plan["without"]), ["s-00005-of-00006.gguf", "s-00006-of-00006.gguf"])
            self.assertEqual(list(plan["model"]["files"]), ["s-00001-of-00006.gguf"])
            self.assertEqual(set(plan["src"]), {"xs-00004-of-00005.gguf", "xs-00005-of-00005.gguf"})
            self.assertEqual(plan["folder"], models / f"{maya.DS4_1214}-Maya-GGUF" / "Engram-Q6_K")


class DraftingMeasured(unittest.TestCase):
    """On Intel the DSpark drafter is measured on the PC (the speed calibration keeps the faster), as on NVIDIA/AMD."""
    def step(self, how: str, calibrated: bool = True, backend: str = "intel"):
        with patch.object(maya.CDS, "has_drafter", return_value=True), patch.object(maya, "read_json", return_value={}), \
                patch.object(maya, "drafting_choice", return_value=how) as choice, \
                patch.object(maya, "keep_drafting") as keep, \
                patch.object(maya, "speed_calibration", return_value=calibrated) as cal, \
                patch.object(maya, "say") as say:
            maya.ds4_drafting_step(args(), Path("c.json"), {"backend": backend}, True)
        return choice, keep, cal, say

    def test_measured_by_default(self):
        choice, keep, cal, _ = self.step("measure")
        cal.assert_called_once()
        keep.assert_not_called()
        self.assertEqual(choice.call_args.args[2], "20-45")

    def test_users_choice_kept(self):
        for how, on in (("on", True), ("off", False)):
            _, keep, cal, _ = self.step(how)
            keep.assert_called_once_with(Path("c.json"), on)
            cal.assert_not_called()

    def test_failed_measurement_leaves_it_off_in_words(self):
        _, _, _, say = self.step("measure", calibrated=False)
        self.assertIn("without drafting", " ".join(str(c.args[0]) for c in say.call_args_list))

    def test_other_gpus_unchanged(self):
        choice, _, cal, say = self.step("measure", calibrated=False, backend="cuda")
        self.assertEqual(choice.call_args.args[2], "10-30")
        cal.assert_called_once()
        say.assert_not_called()


class AheadOfTime(unittest.TestCase):
    """Linux / WSL2: maya-ds4 is compiled ahead of time for the card's chip."""
    def test_chips(self):
        for name, want in (("Intel(R) Arc(TM) B580 Graphics", "intel_gpu_bmg_g21"),
                           ("Intel(R) Arc(TM) B570 Graphics", "intel_gpu_bmg_g21"),
                           ("Intel(R) Arc(TM) A770 Graphics", "intel_gpu_acm_g10"),
                           ("Intel(R) Arc(TM) A580 Graphics", "intel_gpu_acm_g10"),
                           ("Intel(R) Arc(TM) A380 Graphics", "intel_gpu_acm_g11"),
                           ("Intel(R) Arc(TM) Pro B70 Graphics", "intel_gpu_bmg_g31"),
                           ("Intel(R) Arc(TM) Pro B65 Graphics", "intel_gpu_bmg_g31"),
                           ("Intel Arc (Battlemage, e20b)", "intel_gpu_bmg_g21"),
                           ("Intel Arc (Battlemage, e223)", "intel_gpu_bmg_g31"),
                           ("Intel Arc (Alchemist, 56a0)", "intel_gpu_acm_g10"),
                           ("Intel(R) UHD Graphics 770", None)):
            self.assertEqual(maya.intel_ds4_aot_target({"gpus": [{"name": name}]}), want, name)


class NotPinnedYet(unittest.TestCase):
    def test_refused_in_words(self):
        with patch.object(maya, "ds4_maya_published", return_value=False), \
                patch.object(maya, "ds4_1214_ud_offered", return_value=["1214-gguf-iq1_s"]), \
                patch.object(maya, "fail", side_effect=Stop) as fail:
            with self.assertRaises(Stop):
                maya.choose_ds4_quant(args(), {})
        self.assertIn("not ready to download", fail.call_args.args[0])


class LinuxRuntime(unittest.TestCase):
    """Linux / WSL2: Intel's GPU runtime 26.x or newer (the older one reset the card under WSL2)."""
    OLD, NEW = "25.18.33578.15-1146~24.04", "26.40.40196.15-1~24.04~ppa1"

    def test_old_runtime_refused(self):
        with patch.object(maya, "WIN", False), patch.object(maya.S, "is_wsl", return_value=True), \
                patch.object(maya, "intel_linux_runtime", return_value=self.OLD), \
                patch.object(maya, "fail", side_effect=Stop) as fail, \
                patch.object(maya, "choose_ds4_quant", return_value="1214-maya-xs"):
            with self.assertRaises(Stop):
                maya.set_up_ds4(args(ds4_quant="1214-maya-xs"), {})
        self.assertIn("26.x", fail.call_args.args[0])
        self.assertIn("WSL2", fail.call_args.args[0])
        self.assertIn("kobuk-team", fail.call_args.args[1])

    def test_check_passes_with_the_new_runtime(self):
        with patch.object(maya, "WIN", False), patch.object(maya.S, "is_wsl", return_value=True), \
                patch.object(maya, "intel_linux_runtime", return_value=self.NEW), \
                patch.object(maya, "check_intel_pc", return_value={"backend": "intel"}) as check:
            maya.check_pc(args(check=True), "deepseek", True, "1214-maya-xs")
        check.assert_called_once()
        self.assertIn("pictures", check.call_args.kwargs["what"])
        self.assertEqual(check.call_args.kwargs["family"], "deepseek")

    def test_unreadable_version_said_not_refused(self):
        with patch.object(maya, "WIN", False), patch.object(maya, "intel_linux_runtime", return_value=None), \
                patch.object(maya, "warn") as warn, patch.object(maya, "fail", side_effect=Stop):
            maya.intel_ds4_runtime_ok()
        warn.assert_called_once()

    def test_windows_not_asked(self):
        with patch.object(maya, "WIN", True), patch.object(maya, "intel_linux_runtime") as rt:
            maya.intel_ds4_runtime_ok()
        rt.assert_not_called()

    def test_picker_row_on_windows_and_wsl(self):
        rows = []

        def pick(question, intro, opts, default, yes, *x):
            rows[:] = opts
            return 0
        for wsl in (False, True):
            with patch.object(maya, "choose", pick), patch.object(maya.S, "is_wsl", return_value=wsl), \
                    patch.object(maya, "qwen4_fitq_runs_here", return_value=False):
                maya.choose_intel_model(args(model=None), {})
            self.assertTrue(any(maya.Q.SHOWN["deepseek"] in r[0] for r in rows))


class IntelConfigEnv(unittest.TestCase):
    """DeepSeek on Intel: one card keeps the Arc runtime; several cards add the multi-device layer for the layer split."""
    def test_one_card(self):
        env = maya.intel_ds4_config([0], {"MAYA_SYCL_MULTI_DEVICE": "1"})
        self.assertNotIn("MAYA_SYCL_MULTI_DEVICE", env)
        for k, v in maya.INTEL_RUNTIME_ENV.items():
            self.assertEqual(env.get(k), v, k)
        self.assertEqual(env.get("MAYA_DS4_WATCHDOG_S"), str(maya.INTEL_DS4_WATCHDOG_S))

    def test_two_cards(self):
        env = maya.intel_ds4_config([0, 1], {})
        self.assertEqual(env.get("MAYA_SYCL_MULTI_DEVICE"), "1")
        self.assertEqual(env.get("MAYA_DS4_WATCHDOG_S"), str(maya.INTEL_DS4_WATCHDOG_S))

    def test_nonzero_single_card(self):
        env = maya.intel_ds4_config([1], {})
        self.assertEqual(env.get("MAYA_SYCL_MULTI_DEVICE"), "1")
        self.assertEqual(env.get("MAYA_DS4_WATCHDOG_S"), str(maya.INTEL_DS4_WATCHDOG_S))


class TwoCardConfig(unittest.TestCase):
    """Two Intel cards: gpu [0,1], --tp 1 (the layer split), --gpus, MAYA_SYCL_MULTI_DEVICE; one card at 0 leaves them out."""
    ARC = {"index": 0, "name": "Intel Arc (Battlemage, e223)", "vram_gb": 32.0, "discrete": True, "vendor": "intel"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pack = self.root / "pack"
        (self.pack / "tokenizer").mkdir(parents=True)

    def write(self, pc):
        with patch.object(maya, "ROOT", self.root), patch.object(maya, "DS4_EXE", self.root / "maya-ds4"), \
                patch.object(maya, "CAL_STORE", self.root / "cal.json"), patch.object(maya, "say"), \
                patch.object(maya, "step"), patch.object(maya, "ok"), patch.object(maya, "warn"), \
                patch.object(maya.S, "say"), patch.object(maya, "read_json", return_value={}), \
                patch.object(maya, "saved_calibration", return_value=None), \
                patch.object(maya, "ds4_seed_profile", return_value=False), \
                patch.object(maya.CDS, "has_drafter", return_value=False), \
                patch.object(maya, "ds4_pack_has_vision", return_value=False):
            p = maya.write_config_ds4(args(no_vision=True), pc, {}, self.pack, 32768, self.root, self.root,
                                      quant="1214-maya-xs", vision=False)
        return p, json.loads(p.read_text(encoding="utf-8"))

    def test_two_cards(self):
        pc = {"backend": "intel", "gpus": [self.ARC, dict(self.ARC, index=1)], "archs": []}
        p, cfg = self.write(pc)
        self.assertEqual(cfg["gpu"], [0, 1])
        self.assertEqual(cfg["args"][cfg["args"].index("--tp") + 1], "1")
        self.assertEqual(cfg["args"][cfg["args"].index("--gpus") + 1], "0,1")
        self.assertEqual(cfg["env"].get("MAYA_SYCL_MULTI_DEVICE"), "1")
        self.assertEqual(cfg["backend"], "intel")

    def test_one_card(self):
        pc = {"backend": "intel", "gpus": [self.ARC], "archs": []}
        _, cfg = self.write(pc)
        self.assertEqual(cfg["gpu"], [0])
        self.assertEqual(cfg["args"][cfg["args"].index("--tp") + 1], "1")
        self.assertNotIn("--gpus", cfg["args"])
        self.assertNotIn("MAYA_SYCL_MULTI_DEVICE", cfg.get("env") or {})

    def test_nonzero_single_card(self):
        pc = {"backend": "intel", "gpus": [dict(self.ARC, index=1)], "archs": []}
        _, cfg = self.write(pc)
        self.assertEqual(cfg["gpu"], [1])
        self.assertEqual(cfg["args"][cfg["args"].index("--tp") + 1], "1")
        self.assertEqual(cfg["args"][cfg["args"].index("--gpus") + 1], "1")
        self.assertEqual(cfg["env"].get("MAYA_SYCL_MULTI_DEVICE"), "1")


class ConfigPath(unittest.TestCase):
    def test_intel_name(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(maya, "ROOT", Path(tmp)):
            p = maya.ds4_config_path({"backend": "intel"}, "maya-xs")
            self.assertTrue(p.name.endswith("-intel.json"), p.name)
            self.assertFalse(maya.ds4_config_path({"backend": "cuda"}, "maya-xs").name.endswith("-intel.json"))


class WslPack(unittest.TestCase):
    def test_pack_beside_the_files_off_wsl(self):
        d = Path("/x/DeepSeek-V4.1-Flash-1017-GGUF/Maya-XS")
        with patch.object(maya.S, "is_wsl", return_value=False):
            self.assertEqual(maya.ds4_pack_dir(args(), d), d / "maya-ds4")
        with patch.object(maya.S, "is_wsl", return_value=True), patch.object(maya.S, "wsl_windows_drive",
                                                                             return_value=False):
            self.assertEqual(maya.ds4_pack_dir(args(), d), d / "maya-ds4")
        self.assertEqual(maya.ds4_pack_dir(args(backend="cuda"), d), d / "maya-ds4")

    def test_pack_on_the_linux_disk_under_wsl(self):
        d = Path("/mnt/c/m/DeepSeek-V4.1-Flash-1017-GGUF/Maya-XS")
        with tempfile.TemporaryDirectory() as tmp, patch.object(maya.S, "is_wsl", return_value=True), \
                patch.object(maya.S, "wsl_windows_drive", side_effect=lambda p: p.as_posix().startswith("/mnt/")), \
                patch.object(maya, "warn") as warn:
            a = args(models_dir=tmp)
            p = maya.ds4_pack_dir(a, d)
            self.assertEqual(p, Path(tmp) / "wsl-packs" / "DeepSeek-V4.1-Flash-1017-GGUF-Maya-XS" / "maya-ds4")
            maya.ds4_pack_dir(a, d)
        self.assertEqual(warn.call_count, 1)   # (said once)


if __name__ == "__main__":
    unittest.main()
