# SPDX-License-Identifier: MIT
"""Installer signature compatibility and Windows failure reporting for issue #2468."""

import contextlib
import io
import mmap
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maya_app.install import crypto
from tools import check_version_consistency as gate

ROOT = Path(__file__).resolve().parents[1]


class InstallerChecks(unittest.TestCase):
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
