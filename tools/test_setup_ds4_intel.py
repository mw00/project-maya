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

    def test_intel_list_is_kept(self):
        with patch.object(maya, "choose", side_effect=lambda q, intro, rows, d, yes: d) as choose, \
                patch.object(maya, "setup_gpus", return_value=[]), patch.object(maya, "mem_gb", return_value=(64, 60)), \
                patch.object(maya, "ds4_maya_published", return_value=True), \
                patch.object(maya, "ds4_gguf_model", return_value={"download_gb": 117.0, "files": {}}):
            try:
                maya.choose_ds4_quant(args(), {})
            except Exception:  # noqa: BLE001 - the list is what is checked, not the manifests' state
                pass
        self.assertIsNotNone(choose.call_args)
        if choose.call_args is not None:
            for row in choose.call_args.args[2]:
                self.assertTrue(any(maya.Q.shown("deepseek", q) in row[0] for q in maya.INTEL_DS4_QUANTS), row)

    def test_other_quants_refused(self):
        with patch.object(maya, "fail", side_effect=Stop) as fail, \
                patch.object(maya, "choose_ds4_quant", return_value="gguf-q8"):
            with self.assertRaises(Stop):
                maya.set_up_ds4(args(ds4_quant="gguf-q8"), {})
        self.assertIn("on Intel", fail.call_args.args[0])


class NotPinnedYet(unittest.TestCase):
    def test_refused_in_words(self):
        with patch.object(maya, "ds4_maya_published", return_value=False), patch.object(maya, "fail",
                                                                                       side_effect=Stop) as fail, \
                patch.object(maya, "setup_gpus", return_value=[]), patch.object(maya, "mem_gb", return_value=(64, 60)):
            with self.assertRaises(Stop):
                maya.choose_ds4_quant(args(), {})
        self.assertIn("not ready to download", fail.call_args.args[0])


class WslNotYet(unittest.TestCase):
    def test_refused_under_wsl(self):
        with patch.object(maya.S, "is_wsl", return_value=True), patch.object(maya, "fail", side_effect=Stop) as fail, \
                patch.object(maya, "choose_ds4_quant", return_value="maya-xs"):
            with self.assertRaises(Stop):
                maya.set_up_ds4(args(ds4_quant="maya-xs"), {})
        self.assertIn("WSL2", fail.call_args.args[0])

    def test_check_refused_under_wsl(self):
        with patch.object(maya.S, "is_wsl", return_value=True), patch.object(maya, "fail", side_effect=Stop) as fail, \
                patch.object(maya, "check_intel_pc") as check:
            with self.assertRaises(Stop):
                maya.check_pc(args(check=True), "deepseek", True, "1214-maya-xs")
        self.assertIn("WSL2", fail.call_args.args[0])
        check.assert_not_called()

    def test_check_on_windows_says_pictures(self):
        with patch.object(maya.S, "is_wsl", return_value=False), patch.object(maya, "check_intel_pc",
                                                                             return_value={"backend": "intel"}) as check:
            maya.check_pc(args(check=True), "deepseek", True, "1214-maya-xs")
        self.assertIn("pictures", check.call_args.kwargs["what"])

    def test_picker_row_windows_only(self):
        rows = []

        def pick(question, intro, opts, default, yes, *x):
            rows[:] = opts
            return 0
        for wsl in (False, True):
            with patch.object(maya, "choose", pick), patch.object(maya.S, "is_wsl", return_value=wsl), \
                    patch.object(maya, "qwen4_fitq_runs_here", return_value=False):
                maya.choose_intel_model(args(model=None), {})
            self.assertEqual(any(maya.Q.SHOWN["deepseek"] in r[0] for r in rows), not wsl)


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
