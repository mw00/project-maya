"""Visual Studio discovery with an Installer copy of vswhere or a standalone one on PATH. No VS/CUDA required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup as S


class VswhereDiscovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.program_files = self.root / "Program Files (x86)"
        self.default = self.program_files / "Microsoft Visual Studio/Installer/vswhere.exe"
        self.standalone = self.root / "Standalone tools/vswhere.exe"
        self.standalone.parent.mkdir(parents=True)
        self.standalone.touch()
        self.vs2019 = self.root / "Custom install/2019/BuildTools"
        self.vs2022 = self.root / "Custom install/2022/BuildTools"
        self.vs2022_newer = self.root / "Custom install/2022/Community"
        self.vs2026 = self.root / "Custom install/2026/BuildTools"
        for install in (self.vs2019, self.vs2022, self.vs2022_newer, self.vs2026):
            vcvars = install / "VC/Auxiliary/Build/vcvars64.bat"
            vcvars.parent.mkdir(parents=True)
            vcvars.touch()

        p = patch.object(S, "vcvars_arch", lambda: "x64")   # these tests ask which -version ranges and which
        p.start(); self.addCleanup(p.stop)                  #  tools component vswhere is queried for, on a
                                                            #  PC that is not necessarily x64; find()
                                                            #  re-patches per test, the ARM test below among them

    def find(self, *, entries=None, installs=None, locator=True, release="12.8", json_ok=True, arch="x64", **kwargs):
        if entries is None and installs is None:
            entries = [{"installationPath": str(self.vs2022), "installationVersion": "17.12.35707.178"}]

        def output(cmd):
            if cmd[1:] == ["--version"]:
                return f"Cuda compilation tools, release {release}, V{release}.0" if release else ""
            if "-format" in cmd:
                if not json_ok:
                    return ""
                return json.dumps(entries if entries is not None else [])
            version = cmd[cmd.index("-version") + 1]
            return str(installs[version]) + "\n" if installs and version in installs else ""

        with patch.dict(os.environ, {"ProgramFiles(x86)": str(self.program_files)}), \
                patch.object(S, "vcvars_arch", lambda: arch), \
                patch.object(S.shutil, "which", return_value=str(self.standalone) if locator else None) as which, \
                patch.object(S, "out", side_effect=output) as out:
            result = S.find_vcvars(**kwargs)
        return result, which, out

    def test_arm64_host_asks_per_architecture(self):
        """On Windows on ARM: the ARM64 toolchain is asked for first, and one absent there falls back to x64."""
        arm = self.vs2022 / "VC/Auxiliary/Build/vcvarsarm64.bat"   # (setUp makes only vcvars64.bat, as an
        #  (a real vswhere answers -requires ARM64 with NOTHING when no install carries it, which the empty
        #   entries below models; the per-range fallback is then what finds the x64 tools.)
        result, _, out = self.find(entries=[], installs={"[17.0,18.0)": self.vs2022}, arch="arm64")
        self.assertEqual(result, self.vs2022 / "VC/Auxiliary/Build/vcvars64.bat")
        asked = [c.args[0][c.args[0].index("-requires") + 1] for c in out.call_args_list if "-requires" in c.args[0]]
        self.assertEqual(asked[0], "Microsoft.VisualStudio.Component.VC.Tools.ARM64")   # ARM asked first, and the
        self.assertIn("Microsoft.VisualStudio.Component.VC.Tools.x86.x64", asked[1:])   #  x64 tools only as fallback
        arm.touch()
        self.assertEqual(self.find(entries=[], installs={"[17.0,18.0)": self.vs2022}, arch="arm64")[0], arm)          # with the component present, it is the one used

    def test_missing_installer_copy_uses_path(self):
        result, which, out = self.find()
        self.assertEqual(result, self.vs2022 / "VC/Auxiliary/Build/vcvars64.bat")
        which.assert_called_once_with("vswhere.exe")
        self.assertEqual(out.call_args.args[0], [
            str(self.standalone), "-all", "-prerelease", "-products", "*",
            "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-utf8", "-format", "json"])

    def test_installer_copy_stays_first(self):
        self.default.parent.mkdir(parents=True)
        self.default.touch()
        result, which, out = self.find()
        self.assertEqual(result, self.vs2022 / "VC/Auxiliary/Build/vcvars64.bat")
        which.assert_not_called()
        self.assertEqual(out.call_args.args[0][0], str(self.default))

    def test_no_vswhere_returns_none(self):
        result, which, out = self.find(locator=False)
        self.assertIsNone(result)
        which.assert_called_once_with("vswhere.exe")
        out.assert_not_called()

    def test_installer_directory_is_not_an_executable(self):
        self.default.mkdir(parents=True)
        result, _, out = self.find()
        self.assertEqual(result, self.vs2022 / "VC/Auxiliary/Build/vcvars64.bat")
        self.assertEqual(out.call_args.args[0][0], str(self.standalone))

    def test_vs2022_preferred_over_more_recently_updated_vs2019(self):
        # Issue #1678: vswhere lists VS 2019 first (newer installDate) beside VS 2022.
        entries = [
            {"installationPath": str(self.vs2019), "installationVersion": "16.11.35130.168",
             "installDate": "2026-12-01T00:00:00Z"},
            {"installationPath": str(self.vs2022), "installationVersion": "17.10.35013.160",
             "installDate": "2025-06-01T00:00:00Z"},
            {"installationPath": str(self.vs2022_newer), "installationVersion": "17.12.35707.178",
             "installDate": "2025-01-01T00:00:00Z"},
        ]
        result, _, _ = self.find(entries=entries)
        self.assertEqual(result, self.vs2022_newer / "VC/Auxiliary/Build/vcvars64.bat")

    def test_vs2026_preferred_over_vs2019_when_allowed(self):
        entries = [
            {"installationPath": str(self.vs2019), "installationVersion": "16.11.35130.168"},
            {"installationPath": str(self.vs2026), "installationVersion": "18.0.12345.0"},
        ]
        # CUDA 12.8 cannot use VS 2026 -> falls back to VS 2019
        result, _, _ = self.find(entries=entries, nvcc="nvcc.exe", release="12.8")
        self.assertEqual(result, self.vs2019 / "VC/Auxiliary/Build/vcvars64.bat")
        # CUDA 13.2 accepts VS 2026 -> picks VS 2026 over VS 2019
        result, _, _ = self.find(entries=entries, nvcc="nvcc.exe", release="13.2")
        self.assertEqual(result, self.vs2026 / "VC/Auxiliary/Build/vcvars64.bat")
        # HIP (cuda=False) accepts VS 2026 -> picks VS 2026 over VS 2019
        result, _, _ = self.find(entries=entries, cuda=False)
        self.assertEqual(result, self.vs2026 / "VC/Auxiliary/Build/vcvars64.bat")

    def test_path_lookup_preserves_cuda_version_limits(self):
        vs2026_only = [{"installationPath": str(self.vs2026), "installationVersion": "18.0.12345.0"}]
        for release in (None, "12.8", "13.0", "13.1", "13.2"):
            with self.subTest(release=release):
                result, _, _ = self.find(entries=vs2026_only, release=release, nvcc="nvcc.exe")
                expected = self.vs2026 / "VC/Auxiliary/Build/vcvars64.bat" if release == "13.2" else None
                self.assertEqual(result, expected)

    def test_unknown_cuda_keeps_2026_excluded(self):
        vs2026_only = [{"installationPath": str(self.vs2026), "installationVersion": "18.0.12345.0"}]
        result, _, out = self.find(entries=vs2026_only)
        self.assertIsNone(result)
        self.assertEqual(out.call_count, 1)

    def test_older_vs_stays_preferred_with_new_cuda(self):
        entries = [
            {"installationPath": str(self.vs2026), "installationVersion": "18.0.12345.0"},
            {"installationPath": str(self.vs2022), "installationVersion": "17.12.35707.178"},
        ]
        result, _, out = self.find(entries=entries, nvcc="nvcc.exe", release="13.2")
        self.assertEqual(result, self.vs2022 / "VC/Auxiliary/Build/vcvars64.bat")
        # VS 2022 matched directly: no nvcc --version call needed
        self.assertEqual(out.call_count, 1)

    def test_hip_can_find_vs2026_on_path(self):
        vs2026_only = [{"installationPath": str(self.vs2026), "installationVersion": "18.0.12345.0"}]
        result, _, out = self.find(entries=vs2026_only, cuda=False)
        self.assertEqual(result, self.vs2026 / "VC/Auxiliary/Build/vcvars64.bat")
        self.assertFalse(any("--version" in call.args[0] for call in out.call_args_list))

    def test_fallback_when_json_unavailable(self):
        result, _, out = self.find(
            json_ok=False,
            installs={"[17.0,18.0)": self.vs2022, "[16.0,17.0)": self.vs2019},
        )
        self.assertEqual(result, self.vs2022 / "VC/Auxiliary/Build/vcvars64.bat")
        versions = [call.args[0][call.args[0].index("-version") + 1]
                    for call in out.call_args_list if "-version" in call.args[0]]
        self.assertEqual(versions, ["[17.0,18.0)"])

        # Only VS 2019 installed with fallback
        result, _, out = self.find(json_ok=False, installs={"[16.0,17.0)": self.vs2019})
        self.assertEqual(result, self.vs2019 / "VC/Auxiliary/Build/vcvars64.bat")
        versions = [call.args[0][call.args[0].index("-version") + 1]
                    for call in out.call_args_list if "-version" in call.args[0]]
        self.assertEqual(versions, ["[17.0,18.0)", "[16.0,17.0)"])

    def test_no_compatible_cpp_install_returns_none(self):
        result, _, _ = self.find(entries=[])
        self.assertIsNone(result)

    def test_missing_vcvars_is_not_accepted(self):
        (self.vs2022 / "VC/Auxiliary/Build/vcvars64.bat").unlink()
        result, _, _ = self.find()
        self.assertIsNone(result)

    def test_non_utf8_vswhere_output_does_not_crash(self):
        # Issue #1695: localised Windows (GBK, German) vswhere bytes must not raise UnicodeDecodeError or return None.
        payload = json.dumps([{
            "installationPath": str(self.vs2022),
            "installationVersion": "17.12.35707.178",
            "displayName": "Visual Studio 生成工具 2022",
            "description": "使用 C++ 的桌面开发",
        }], ensure_ascii=False).encode("gbk")
        seen = []

        def fake_run(cmd, **kwargs):
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr=b"")

        with patch.dict(os.environ, {"ProgramFiles(x86)": str(self.program_files)}), \
                patch.object(S.shutil, "which", return_value=str(self.standalone)), \
                patch.object(S.subprocess, "run", side_effect=fake_run):
            result = S.find_vcvars()
        self.assertEqual(result, self.vs2022 / "VC/Auxiliary/Build/vcvars64.bat")
        self.assertIn("-utf8", seen[0])

        # Also verify out() directly handles CP1252/CP850 bytes and None stdout without crashing.
        german = b"Visual Studio Community 2022 \xfcberpr\xfcfen\r\n"
        with patch.object(S.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=german, stderr=b"")):
            decoded = S.out(["fake"])
        self.assertIsInstance(decoded, str)
        self.assertIn("Visual Studio Community 2022", decoded)
        self.assertNotIn("\r", decoded)
        with patch.object(S.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=None, stderr=b"")):
            self.assertEqual(S.out(["fake"]), "")


class ToolsetChoice(unittest.TestCase):
    """#992: CUDA 13.3 with MSVC 14.52 (VS 2026, Build Tools 18.12.0) crashes nvcc's cudafe++; an older toolset is asked
    for where one is installed.  A fake Visual Studio folder and a fake `nvcc --version`; nothing is compiled."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.install = Path(temp.name) / "18/BuildTools"
        self.vcvars = self.install / "VC/Auxiliary/Build/vcvars64.bat"
        self.vcvars.parent.mkdir(parents=True)
        self.vcvars.touch()

    def toolsets(self, *names):
        for n in names:
            (self.install / "VC/Tools/MSVC" / n).mkdir(parents=True)

    def pick(self, release):
        with patch.object(S, "out", return_value=f"Cuda compilation tools, release {release}, V{release}.0"):
            return S.vcvars_args(self.vcvars, "nvcc.exe")

    def test_lists_the_installed_toolsets(self):
        self.toolsets("14.52.36231", "14.44.35207", "14.50.35717")
        (self.install / "VC/Tools/MSVC/stray.txt").touch()
        self.assertEqual(S.msvc_toolsets(self.vcvars), [(14, 44), (14, 50), (14, 52)])
        self.assertEqual(S.msvc_toolsets(self.install / "nothing/Build/vcvars64.bat"), [])

    def test_newest_good_toolset_where_the_newest_is_the_bad_pair(self):
        self.toolsets("14.52.36231", "14.44.35207", "14.50.35717")
        args, note = self.pick("13.3")
        self.assertEqual(args, " -vcvars_ver=14.50")
        self.assertIn("MSVC 14.52", note)
        self.assertIn("14.50", note)
        (self.install / "VC/Tools/MSVC/14.50.35717").rmdir()
        self.assertEqual(self.pick("13.3")[0], " -vcvars_ver=14.44")
        self.assertEqual(self.pick("13.4")[0], " -vcvars_ver=14.44")      # (newer CUDA: the same pair holds)

    def test_only_the_bad_toolset_installed_says_the_fix(self):
        self.toolsets("14.52.36231")
        args, note = self.pick("13.3")
        self.assertEqual(args, "")                          # (the default stays: nothing else to ask for)
        self.assertIn("14.44", note)
        self.assertIn("MSVC v143", note)
        self.assertIn("no older toolset", note)

    def test_everything_else_is_left_alone(self):
        self.toolsets("14.52.36231", "14.44.35207")
        for release in ("12.8", "13.1", "13.2"):            # (an older CUDA: no change)
            self.assertEqual(self.pick(release), ("", None), release)
        with patch.object(S, "out", return_value=""):       # (no readable nvcc)
            self.assertEqual(S.vcvars_args(self.vcvars, "nvcc.exe"), ("", None))
        self.assertEqual(S.vcvars_args(self.vcvars, None), ("", None))
        (self.install / "VC/Tools/MSVC/14.52.36231").rmdir()   # (the newest is not the bad one: nothing to avoid)
        self.assertEqual(self.pick("13.3"), ("", None))


if __name__ == "__main__":
    unittest.main()
