# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md
"""Cold Windows pack discovery in the installer and the staged core manifest."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maya_app.install import manager


def timed_out_process():
    proc = mock.Mock()
    proc.communicate.side_effect = [subprocess.TimeoutExpired("--packs", 45), ("partial", "")]
    return proc


class PackProbeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.binary = self.root / "maya-core.exe"
        self.binary.touch()
        if os.name != "nt":
            # Exercise the Windows policy on Linux without changing pathlib's host.
            windows = mock.patch.object(manager, "os", wraps=os)
            windows.start().name = "nt"
            self.addCleanup(windows.stop)

    def manifest_probe(self, arg, **kwargs):
        meta = {"entrypoint": self.binary.name, "probe_args": [arg]}
        (self.root / "core_manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        installer = manager.InstallManager(self.root, **kwargs)
        return installer.verify_core_dir(self.root, version="2.0.0")["_probe_outcome"]["output"]

    def test_both_pack_probes_reap_then_retry_once(self):
        controller = manager.DownloadCancelController()
        for probe in (lambda: self.manifest_probe("--packs"),
                      lambda: manager.probe_native_binary(self.binary, expected_packs=["sycl"],
                                                          cancel_controller=controller)):
            first = timed_out_process()
            second = mock.Mock(returncode=0)
            second.communicate.return_value = ("cpu\nsycl\n", "")
            def spawn(*args, **kwargs):
                if start.call_count == 1:
                    return first
                self.assertEqual(first.method_calls, [mock.call.communicate(timeout=45.0), mock.call.kill(),
                                                      mock.call.communicate()])
                self.assertEqual(controller.active_process_count(), 0)
                return second

            with self.subTest(probe=probe), mock.patch.object(subprocess, "Popen", side_effect=spawn) as start:
                self.assertEqual(probe(), "cpu\nsycl")
                self.assertEqual([c.args[0] for c in start.call_args_list], [[str(self.binary), "--packs"]] * 2)
                second.communicate.assert_called_once_with(timeout=45.0)
                self.assertEqual(controller.active_process_count(), 0)

    def test_second_timeout_fails_and_respects_explicit_limit(self):
        children = [timed_out_process(), timed_out_process()]
        with mock.patch.object(subprocess, "Popen", side_effect=children) as start:
            with self.assertRaisesRegex(manager.ModuleCheckError, "timed out"):
                self.manifest_probe("--packs", probe_timeout=2.5)
        self.assertEqual(start.call_count, 2)
        for proc in children:
            proc.kill.assert_called_once_with()
            self.assertEqual(proc.communicate.call_args_list, [mock.call(timeout=2.5), mock.call()])

    def test_hard_failure_never_retries(self):
        proc = mock.Mock(returncode=7)
        proc.communicate.return_value = ("", "driver error")
        for probe in (lambda: self.manifest_probe("--packs"), lambda: manager.probe_native_binary(self.binary)):
            with self.subTest(probe=probe), mock.patch.object(subprocess, "Popen", return_value=proc) as start:
                with self.assertRaisesRegex(manager.ModuleCheckError, "code 7: driver error"):
                    probe()
                start.assert_called_once()
                proc.kill.assert_not_called()

    def test_exec_error_never_retries(self):
        with mock.patch.object(subprocess, "Popen", side_effect=OSError("access denied")) as start:
            with self.assertRaisesRegex(manager.ModuleCheckError, "access denied"):
                manager.probe_native_binary(self.binary)
        start.assert_called_once()

    def test_missing_pack_never_retries(self):
        proc = mock.Mock(returncode=0)
        proc.communicate.return_value = ("cpu", "")
        with mock.patch.object(subprocess, "Popen", return_value=proc) as start:
            with self.assertRaisesRegex(manager.ModuleCheckError, "did not load"):
                manager.probe_native_binary(self.binary, expected_packs=["sycl"])
        start.assert_called_once()

    def test_cancel_during_timeout_stops_before_retry(self):
        controller = manager.DownloadCancelController()
        proc = timed_out_process()
        proc.kill.side_effect = controller.event.set
        with mock.patch.object(subprocess, "Popen", return_value=proc) as start:
            with self.assertRaisesRegex(manager.ModuleCheckError, "cancelled"):
                manager.probe_native_binary(self.binary, cancel_controller=controller)
        start.assert_called_once()
        self.assertEqual(controller.active_process_count(), 0)

    def test_other_probes_and_platforms_keep_one_short_attempt(self):
        for platform, arg in (("nt", "--version"), ("posix", "--packs")):
            proc = timed_out_process()
            with self.subTest(platform=platform, arg=arg), mock.patch.object(manager, "os", wraps=os) as host, \
                    mock.patch.object(subprocess, "Popen", return_value=proc) as start:
                host.name = platform
                with self.assertRaisesRegex(manager.ModuleCheckError, "timed out"):
                    self.manifest_probe(arg)
                start.assert_called_once()
                self.assertEqual(proc.communicate.call_args_list, [mock.call(timeout=15.0), mock.call()])


if __name__ == "__main__":
    unittest.main()
