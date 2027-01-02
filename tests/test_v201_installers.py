# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Installer signature compatibility and Windows failure reporting for issue #2468."""

import contextlib
import io
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maya_app import tui
from maya_app.install import crypto, manager
from tools import check_version_consistency as gate

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux GPU runtime detection")
class LinuxPackSelection(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manager = manager.InstallManager(self.root)
        self.available = ["cuda12", "cuda13", "hip-rocm7", "sycl"]

    def select(self, *, backend=None, packs=None, available=None, installed=None):
        return self.manager._select_target_packs(
            self.available if available is None else available, "linux-x86_64",
            packs=packs, preferred=backend, select_for_host=True, installed=installed,
        )

    def test_2499_ryzen_display_and_hidden_pci_use_parsed_nvidia_query(self):
        devices = []
        for vendor in ("0x1002", "0x10de"):
            device = self.root / vendor
            device.mkdir()
            (device / "class").write_text("0x030000")
            (device / "vendor").write_text(vendor)
            devices.append(device)
        for visible in (devices, [], [devices[0]]):
            with self.subTest(pci=visible), mock.patch.object(Path, "iterdir", return_value=visible), \
                    mock.patch.object(manager.os, "access", return_value=False), \
                    mock.patch.object(shutil, "which", return_value="nvidia-smi"), \
                    mock.patch.object(subprocess, "run", return_value=mock.Mock(stdout="8.6, 595.4")) as smi:
                self.assertNotIn("hip", self.manager._detect_gpu_adapters())
                self.assertEqual(self.select(), ["cuda13"])
                self.assertIn("--query-gpu=compute_cap,driver_version", smi.call_args.args[0])
                self.assertEqual(self.select(installed=["cuda13", "hip-rocm7"]), ["cuda13"])
                smi.return_value.stdout = "8.6, 595.4\n7.0, 580.1"
                self.assertEqual(self.select(), ["cuda12"])
                smi.return_value.stdout = "N/A"
                with self.assertRaisesRegex(manager.InstallIndexError, "--backend"):
                    self.select()
                with self.assertRaisesRegex(manager.InstallIndexError, "--backend"):
                    self.select(available=["hip-rocm7"])
                with self.assertRaisesRegex(manager.InstallIndexError, "--backend"):
                    self.select(available=["cuda13"])

    def test_2499_kfd_and_matching_runtime_required_and_dual_vendor_is_ambiguous(self):
        with mock.patch.object(Path, "iterdir", return_value=[]), \
                mock.patch.object(manager.os, "access", side_effect=lambda path, mode: str(path) == "/dev/kfd"), \
                mock.patch("ctypes.util.find_library", return_value="libamdhip64.so.6") as lib, \
                mock.patch.object(self.manager, "_detect_cuda_pack", return_value=None) as cuda:
            with self.assertRaisesRegex(manager.InstallIndexError, "--cpu"):
                self.select()
            lib.return_value = "libamdhip64.so.7"
            self.assertEqual(self.select(), ["hip-rocm7"])
            cuda.return_value = "cuda13"
            with self.assertRaisesRegex(manager.InstallIndexError, "--backend"):
                self.select()
            self.assertEqual(self.select(backend="cuda"), ["cuda13"])
            self.assertEqual(self.select(backend="cuda12"), ["cuda12"])
            self.assertEqual(self.select(packs=["cuda12", "hip-rocm7"]), ["cuda12", "hip-rocm7"])

    def test_2499_explicit_targets_and_empty_cpu_do_not_fall_back(self):
        with mock.patch.object(self.manager, "_detect_cuda_pack", side_effect=AssertionError("unrelated CUDA")), \
                mock.patch.object(self.manager, "_detect_gpu_vendors", side_effect=AssertionError("auto selection")):
            for backend, expected in (("cpu", []), ("hip", ["hip-rocm7"]), ("sycl", ["sycl"])):
                self.assertEqual(self.select(backend=backend, installed=["cuda13"]), expected)
            self.assertEqual(self.select(packs=[], installed=["hip-rocm7"]), [])
            self.assertEqual(self.select(installed=[]), [])
            for backend, packs in (("cpu", ["cuda13"]), ("hip", ["cuda13"]), ("cuda", []),
                                   ("cuda", ["cuda13", "hip-rocm7"]), ("cuda12", ["cuda13"]),
                                   (None, ["cuda12", "cuda13"]), (None, ["hip-rocm7", "hip-rocm7"])):
                with self.assertRaises(manager.InstallIndexError):
                    self.select(backend=backend, packs=packs)
            for backend in ("hip", "hip-rocm7", "sycl", "cuda12"):
                with self.assertRaisesRegex(manager.InstallIndexError, "unavailable"):
                    self.select(backend=backend, available=["cuda13"])


class InstallerChecks(unittest.TestCase):
    def test_offline_payload_imports_under_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            deps = Path(tmp) / "_tui_deps"
            subprocess.run([sys.executable, "-B", "-I", "-X", "utf8", str(ROOT / "maya_app/tui/__init__.py"),
                            "--vendor", str(deps)], check=True, cwd=tmp)
            self.assertEqual(len(list(deps.glob("*.dist-info"))), 9)
            subprocess.run([sys.executable, "-B", "-I", "-S", "-X", "utf8", "-c",
                            "import sys; sys.path[:0] = sys.argv[1:]; import textual; "
                            "from maya_app.tui.app import SetupApp; assert textual.__version__ == '8.2.8'",
                            str(ROOT), str(deps)], check=True, cwd=tmp)

    def test_repair_failing_python_stub_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = root / ".venv"
            python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            python.parent.mkdir(parents=True)
            if os.name == "nt":
                # A real executable that fails the bootstrap's -I -c check.
                shutil.copyfile(Path(os.environ["SystemRoot"]) / "System32" / "where.exe", python)
            else:
                python.write_text("#!/bin/sh\nexit 1\n", encoding="ascii")
                python.chmod(0o755)
            stale = env / "stale"
            stale.touch()
            with mock.patch.object(tui, "ROOT", root), mock.patch.dict(os.environ, TERM="xterm", MAYA_HEADLESS=""), \
                    mock.patch.object(sys.stdin, "isatty", return_value=True), \
                    mock.patch.object(sys.stdout, "isatty", return_value=True):
                self.assertTrue(tui.bootstrap([]))
                self.assertFalse(stale.exists())
                subprocess.run([str(python), "-I", "-X", "utf8", "-c",
                                "import pip, textual; from textual.app import App; assert textual.__version__ == '8.2.8'"],
                               check=True)
                stale.touch()
                self.assertTrue(tui.bootstrap([]))
                self.assertTrue(stale.exists(), "a usable environment should not be cleared")

    def test_default_shortcuts_launch_console(self):
        desktop = (ROOT / "packaging/linux/MayaEngine.desktop").read_text(encoding="utf-8")
        self.assertIn("Terminal=true", desktop)
        windows = ROOT / "packaging/windows"
        stage = (windows / "install-per-user.ps1").read_text(encoding="utf-8")
        self.assertIn(r'$scObj.TargetPath = Join-Path $InstallDir "bin\maya.cmd"', stage)
        self.assertIn(r'bin\maya-gui.cmd', stage)
        run = (windows / "MayaEngine.iss").read_text(encoding="utf-8").split("[Run]")[1].split("[Code]")[0]
        self.assertIn(r'Filename: "{app}\bin\maya.cmd"', run)
        self.assertNotIn("launcher.pyw", run)

    def test_linux_localized_help_uses_release_version(self):
        script = ROOT / "packaging/linux/install.py"
        canonical = (ROOT / "VERSION").read_text().strip()
        for lang in ("en", "de", "es", "ja", "pt-BR", "zh-CN"):
            for override in ("", "9.8.7"):
                with self.subTest(lang=lang, override=override):
                    help_text = subprocess.check_output(
                        [sys.executable, "-I", "-X", "utf8", str(script), "--lang", lang, "--help"],
                        env=dict(os.environ, MAYA_INSTALLER_VERSION=override), encoding="utf-8",
                    )
                    self.assertIn("v" + (override or canonical), help_text)
                    self.assertNotIn("v2.0.0", help_text)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux installer wrapper")
    def test_linux_wrapper_passes_build_version_to_help(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "installer.sh"
            subprocess.run(
                ["sh", str(ROOT / "packaging/linux/build-installer.sh"), "--allow-dev-unsigned",
                 "--version", "9.8.7", "--out", str(output)], check=True, stdout=subprocess.PIPE,
            )
            help_text = subprocess.check_output(
                ["sh", str(output), "--lang", "de", "--help"], encoding="utf-8",
                env=dict(os.environ, MAYA_INSTALLER_VERSION="wrong"),
            )
            self.assertIn("v9.8.7", help_text)

    def signed_installer(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "installer.sh"
        payload = b"signed installer prefix"
        seed, pub = crypto.generate_ed25519_keypair()
        sig = crypto.sign_ed25519(seed, payload)
        path.write_bytes(payload + gate._LINUX_SIGNATURE_MAGIC + sig)
        return path, payload, pub, sig

    @unittest.skipUnless(crypto.HAS_CRYPTOGRAPHY and os.name == "posix", "POSIX installer with cryptography")
    def test_embedded_verifier_retries_unsupported_memoryview_only(self):
        from cryptography.exceptions import InvalidSignature

        path, payload, pub, sig = self.signed_installer()
        script = (ROOT / "packaging/linux/build-installer.sh").read_text(encoding="utf-8")
        verifier = script.split("<<'VERIFY_CONTAINER_SIG_PY'\n", 1)[1].split("\nVERIFY_CONTAINER_SIG_PY", 1)[0]
        args = ["-", str(path), str(path) + ".sig", pub.hex(), "0", "0"]
        ns = {}
        with (
            mock.patch.object(sys, "argv", args),
            mock.patch("cryptography.hazmat.primitives.asymmetric.ed25519.Ed25519PublicKey") as key,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            verify = key.from_public_bytes.return_value.verify
            verify.side_effect = TypeError("argument 'data': 'memoryview' object cannot be converted to 'PyBytes'")
            exec(verifier, ns)
            self.assertIsInstance(verify.call_args.args[1], memoryview)
            self.assertEqual(output.getvalue().strip(), f"pure {gate._LINUX_TRAILER_SIZE}")
            self.assertEqual(ns["_verify_one"](pub, memoryview(payload + b"!"), sig), (False, "pure"))
            _, wrong_key = crypto.generate_ed25519_keypair()
            self.assertEqual(ns["_verify_one"](wrong_key, memoryview(payload), sig), (False, "pure"))
            for error in (InvalidSignature, ValueError):
                verify.side_effect = error
                self.assertEqual(ns["_verify_one"](pub, memoryview(payload), sig), (False, "cryptography"))
            Path(args[2]).write_bytes(b"too short")
            with self.assertRaisesRegex(SystemExit, "detached Ed25519 signature"):
                exec(verifier, {})

    @unittest.skipUnless(crypto.HAS_CRYPTOGRAPHY, "cryptography mmap backend")
    def test_version_gate_retries_unsupported_mmap_only(self):
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric import ed25519

        path, payload, pub, sig = self.signed_installer()
        bad_sig = bytes([sig[0] ^ 1]) + sig[1:]
        real_key = ed25519.Ed25519PublicKey.from_public_bytes(pub)

        def bytes_only(signature, data):
            if isinstance(data, mmap.mmap):
                raise TypeError("argument 'data': 'mmap' object cannot be converted to 'PyBytes'")
            self.assertIsInstance(data, bytes)
            self.assertEqual(data, payload)
            real_key.verify(signature, data)

        check = gate._verify_file_detached_ed25519_with_key
        with (
            mock.patch.dict(os.environ, MAYA_ED25519_FORCE_PURE="0"),
            mock.patch.object(ed25519, "Ed25519PublicKey") as key,
            path.open("rb") as fh,
        ):
            verify = key.from_public_bytes.return_value.verify
            for file_obj in (None, fh):
                options = dict(file_obj=file_obj, signed_size=len(payload))
                verify.side_effect = bytes_only
                self.assertEqual(check(path, sig, [pub], **options), ("cryptography", pub.hex()))
                self.assertEqual(check(path, bad_sig, [pub], **options), ("", ""))
                verify.reset_mock()
                verify.side_effect = InvalidSignature
                self.assertEqual(check(path, bad_sig, [pub], **options), ("", ""))
                self.assertEqual(verify.call_count, 1)
                self.assertIsInstance(verify.call_args.args[1], mmap.mmap)

    def test_windows_postinstall_surfaces_fatal_diagnostic(self):
        windows = ROOT / "packaging/windows"
        ps = (windows / "install-per-user.ps1").read_text(encoding="utf-8")
        self.assertIn('[string]$ErrorLogPath = ""', ps.split("\n)", 1)[0])
        fatal = ps.rsplit("\n} catch {", 1)[1]
        for token in ('Join-Path $env:TEMP "MayaEngine-install-error.log"', "[DateTime]::UtcNow",
                      "$_.Exception.Message", "Rollback: $RollbackStatus", "WriteAllText($ErrorLogPath",
                      "System.Text.UTF8Encoding($false)", "\n    throw\n"):
            self.assertIn(token, fatal)
        iss = (windows / "MayaEngine.iss").read_text(encoding="utf-8")
        post = iss.split("if CurStep = ssPostInstall then", 1)[1].split("procedure CurUninstall", 1)[0]
        for token in (r"ExpandConstant('{tmp}\maya-install-error.log')", "' -ErrorLogPath ' + QuotePS(ErrorLogPath)",
                      "LoadStringFromFile(ErrorLogPath, LogBytes)", "Utf8Decode(LogBytes)", "Length(Summary) > 400",
                      "Failure + #13#10 + Summary", "CopyFile(ErrorLogPath, SavedLogPath, False)",
                      "'Log: ' + SavedLogPath", "RaiseException(Failure)"):
            self.assertIn(token, post)


if __name__ == "__main__":
    unittest.main()
