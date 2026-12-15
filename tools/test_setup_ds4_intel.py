"""DeepSeek-V4.1-Flash on Intel Arc (maya-ds4's SYCL build): the setup's quant list, its refusal of the others, the
config it writes (backend, the Arc runtime's environment, experimental), its config file name and the WSL2 pack folder."""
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
        for q in maya.INTEL_DS4_QUANTS:
            self.assertIn(q, maya.DS4_QUANTS)

    def test_intel_gets_the_1214_maya_xs(self):
        # (an Arc card: DeepSeek is the 1214 Maya-XS alone - no question, unsloth's 1214 files left out)
        with patch.object(maya, "ds4_maya_published", return_value=True), \
                patch.object(maya, "ds4_1214_ud_offered", return_value=["1214-gguf-iq1_s"]), \
                patch.object(maya, "choose") as choose:
            self.assertEqual(maya.choose_ds4_quant(args(), {}), "1214-maya-xs")
        choose.assert_not_called()

    def test_other_quants_refused(self):
        with patch.object(maya, "fail", side_effect=Stop) as fail, \
                patch.object(maya, "choose_ds4_quant", return_value="gguf-q8"):
            with self.assertRaises(Stop):
                maya.set_up_ds4(args(ds4_quant="gguf-q8"), {})
        self.assertIn("on Intel", fail.call_args.args[0])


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
                           ("Intel Arc (Battlemage, e20b)", "intel_gpu_bmg_g21"),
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
