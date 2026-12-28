"""setup.py's llama.cpp source download: a damaged zip is never kept as done, and a git checkout is never deleted."""
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import setup as S  # noqa: E402


class LlamaCppSource(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "third_party").mkdir()
        self.root_patch = patch.object(S, "ROOT", self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.tmp.cleanup()

    def test_a_cut_zip_is_removed_with_its_done_mark(self):
        def cut(url, dst, what=None):            # a server that ended early with no Content-Length
            dst.write_bytes(b"PK\x03\x04 not a whole zip")
            S.mark(dst)
        with patch.object(S, "download", cut), patch.object(S, "say"), self.assertRaises(SystemExit):
            S.get_llama_cpp()
        self.assertEqual(sorted(p.name for p in (self.root / "third_party").iterdir()), [])

    def test_a_git_checkout_missing_pieces_is_kept(self):
        llama = self.root / "third_party" / "llama.cpp"
        (llama / ".git").mkdir(parents=True)
        (llama / "mine.txt").write_text("local work")
        with patch.object(S, "download") as dl, patch.object(S, "say"), self.assertRaises(SystemExit):
            S.get_llama_cpp()
        dl.assert_not_called()
        self.assertEqual((llama / "mine.txt").read_text(), "local work")


class ParallelDownloads(unittest.TestCase):
    def setUp(self):
        import maya
        self.maya = maya
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.shards = [Path(tmp.name) / f"part-{i}" for i in range(maya.DL_JOBS + 1)]

    def fetch(self):
        files = {s.name: 4 for s in self.shards}
        urls = {s: f"https://example.invalid/{s.name}" for s in self.shards}
        self.maya.fetch_files({"files": files}, self.shards, self.shards, urls)

    def screen(self):
        from setup_bridge import Bridge
        bridge = Bridge(None)
        self.addCleanup(bridge.log.close)
        bridge.thread = threading.current_thread()
        return bridge

    def test_interrupt_reaps_every_curl_and_keeps_partial_files(self):
        self.shards[0].write_bytes(b"ab")
        children = [Mock() for _ in range(self.maya.DL_JOBS)]
        for child in children:
            child.poll.return_value = None
        with patch.object(self.maya.subprocess, "Popen", side_effect=children), \
                patch.object(self.maya.time, "sleep", side_effect=KeyboardInterrupt), \
                patch.object(S, "progress"), self.assertRaises(KeyboardInterrupt):
            self.fetch()
        for child in children:
            child.terminate.assert_called_once()
            child.wait.assert_called_once()
            child.stderr.close.assert_called_once()
        self.assertEqual(self.shards[0].read_bytes(), b"ab")

    def test_stop_during_launch_waits_for_curl_and_starts_no_more(self):
        bridge = self.screen()
        launching, interrupted = threading.Event(), threading.Event()
        child = Mock()
        child.poll.return_value = None

        def launch(*args, **kwargs):
            launching.set()
            bridge.stopped.wait(5)                    # the stop lands before Popen returns its handle
            return child

        def worker():
            try:
                self.fetch()
            except KeyboardInterrupt:
                interrupted.set()

        psutil = Mock()
        psutil.Process.return_value.children.return_value = []
        with patch.object(S, "UI", bridge), patch.dict(sys.modules, {"psutil": psutil}), \
                patch.object(self.maya.subprocess, "Popen", side_effect=launch) as popen:
            bridge.thread = threading.Thread(target=worker, daemon=True)
            bridge.thread.start()
            self.assertTrue(launching.wait(5))
            bridge.stop()
            waited = child.wait.called
            bridge.thread.join(5)
            self.assertFalse(bridge.thread.is_alive())
            self.assertTrue(interrupted.is_set())
            self.assertTrue(waited)
            psutil.Process.assert_not_called()
            popen.assert_called_once()
            child.terminate.assert_called_once()

    def test_a_stopped_screen_never_launches_curl(self):
        bridge = self.screen()
        bridge.stopped.set()
        with patch.object(S, "UI", bridge), patch.object(self.maya.subprocess, "Popen") as popen, \
                patch.object(self.maya.time, "sleep", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            self.fetch()
        popen.assert_not_called()

    def test_stop_between_progress_updates_prevents_a_retry(self):
        bridge = self.screen()
        self.shards = self.shards[:1]
        shard = self.shards[0]
        parts = iter([b"a", b"ab"])

        def partial():
            data = next(parts)
            shard.write_bytes(data)
            if data == b"ab":
                bridge.stopped.set()
            return None, b"short transfer"

        child = Mock()
        child.poll.return_value = 18
        child.communicate.side_effect = partial
        with patch.object(S, "UI", bridge), patch.object(bridge.stopped, "wait", return_value=False), \
                patch.object(self.maya.time, "sleep"), patch.object(self.maya.time, "time", return_value=100), \
                patch.object(self.maya.subprocess, "Popen", side_effect=[child, child, KeyboardInterrupt]) as popen, \
                self.assertRaises(KeyboardInterrupt):
            self.fetch()
        self.assertEqual(popen.call_count, 2)          # progress permits the first retry, the stop rules out the next
        self.assertEqual(shard.read_bytes(), b"ab")

    def test_sharing_violation_keeps_the_oversized_file_and_reaps_the_other_curl(self):
        self.shards = self.shards[:2]
        shard = self.shards[0]
        shard.write_bytes(b"extra")
        busy = PermissionError()
        busy.winerror = 32
        finished, other = Mock(), Mock()
        finished.poll.return_value = 0
        finished.communicate.return_value = (None, b"")

        def fail(msg, hint):
            self.assertIn(shard.name, msg)
            other.wait.assert_called_once()
            raise SystemExit(1)

        with patch.object(self.maya.subprocess, "Popen", side_effect=[finished, other]), \
                patch.object(Path, "unlink", side_effect=busy), patch.object(self.maya.time, "sleep"), \
                patch.object(S, "progress"), patch.object(self.maya, "fail", fail), self.assertRaises(SystemExit):
            self.fetch()
        self.assertEqual(shard.read_bytes(), b"extra")


class PreBuildDownloadPreflight(unittest.TestCase):
    """Step 2.5 pre-build checks: ROOT build space, model disk space, HF token, and interactive confirmation."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.exe = self.root / "build/maya"
        self.m = {
            "about": "test model",
            "repo": "example/model",
            "folder": "",
            "revision": "abc",
            "download_gb": 50.0,
            "files": {"part.gguf": 50_000_000_000},
            "sha256": {"part.gguf": "0" * 64},
        }
        self.shards = [self.models / "part.gguf"]

    def _du(self, gb):
        from collections import namedtuple
        DU = namedtuple("usage", "total used free")
        return DU(int(500e9), int(500e9 - gb * 1e9), int(gb * 1e9))

    def test_build_disk_space_thresholds(self):
        import maya
        warns = []
        with patch.object(maya, "ROOT", self.root), patch.object(maya, "warn", side_effect=warns.append):
            with patch.object(maya.shutil, "disk_usage", return_value=self._du(2.0)):
                with self.assertRaises(SystemExit):
                    maya.check_build_disk_space(self.exe)
            with patch.object(maya.shutil, "disk_usage", return_value=self._du(7.0)):
                maya.check_build_disk_space(self.exe)
                self.assertEqual(len(warns), 1)
                self.assertIn("low disk space", warns[0])
            warns.clear()
            with patch.object(maya.shutil, "disk_usage", return_value=self._du(40.0)):
                maya.check_build_disk_space(self.exe)
                self.assertEqual(warns, [])
            # Already built: skip check unless rebuild=True
            self.exe.parent.mkdir(parents=True)
            self.exe.touch()
            with patch.object(maya.shutil, "disk_usage", return_value=self._du(1.0)):
                maya.check_build_disk_space(self.exe, rebuild=False)
                with self.assertRaises(SystemExit):
                    maya.check_build_disk_space(self.exe, rebuild=True)

    def test_interactive_decline_stops_before_build_and_uses_clear_prompt(self):
        import maya
        from types import SimpleNamespace
        a = SimpleNamespace(yes=False, download_model=False, rebuild=False)
        asked = []

        def fake_ask(q, choices, default, yes):
            asked.append((q, choices, default, yes))
            return "n"

        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya.shutil, "disk_usage", return_value=self._du(200.0)), \
                patch.object(maya, "rotational", return_value=False), \
                patch.object(maya, "ask", side_effect=fake_ask), \
                patch.object(maya, "say"):
            ok = maya.preflight_download(a, "Test-Model", self.models, self.shards, self.m, exe=self.exe)
        self.assertFalse(ok)
        self.assertEqual(len(asked), 1)
        self.assertIn("after building the engine", asked[0][0])
        self.assertIn("Enter skips", asked[0][0])
        self.assertEqual(asked[0][2], "n")

    def test_interactive_accept_does_not_reask_in_offer_download(self):
        import maya
        from types import SimpleNamespace
        a = SimpleNamespace(yes=False, download_model=False, rebuild=False)
        m = dict(self.m, download_gb=0.001, files={"part.gguf": 4}, sha256={"part.gguf": ""})
        shards = [self.models / "part.gguf"]
        asks = []

        def fake_fetch(_m, _shards, missing, _urls):
            for s in missing:
                s.write_bytes(b"1234")

        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya.shutil, "disk_usage", return_value=self._du(200.0)), \
                patch.object(maya.shutil, "which", return_value="/usr/bin/curl"), \
                patch.object(maya, "rotational", return_value=False), \
                patch.object(maya, "ask", side_effect=lambda *x: asks.append(x) or "y"), \
                patch.object(maya, "fetch_files", side_effect=fake_fetch), \
                patch.object(maya, "say"), patch.object(maya, "ok"):
            self.assertTrue(maya.preflight_download(a, "Test-Model", self.models, shards, m, exe=self.exe))
            self.assertEqual(len(asks), 1)
            self.assertTrue(maya.offer_download(a, "Test-Model", self.models, shards, m))
            self.assertEqual(len(asks), 1)   # (did not ask a second time in Step 5)

    def test_short_disk_and_missing_hf_token_fail_before_build(self):
        import maya
        from types import SimpleNamespace
        a = SimpleNamespace(yes=True, download_model=True, rebuild=False)
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya, "rotational", return_value=False), \
                patch.object(maya, "say"):
            # Short disk space for model fails immediately even with --yes --download-model
            with patch.object(maya.shutil, "disk_usage", return_value=self._du(20.0)):
                with self.assertRaises(SystemExit):
                    maya.preflight_download(a, "Test-Model", self.models, self.shards, self.m, exe=self.exe)
            # Gated repo without HF_TOKEN fails immediately before build
            gated = dict(self.m, gated=True)
            with patch.object(maya.shutil, "disk_usage", return_value=self._du(200.0)), \
                    patch.object(maya, "hf_token", return_value=None):
                with self.assertRaises(SystemExit):
                    maya.preflight_download(a, "Gated-Model", self.models, self.shards, gated, exe=self.exe)

    def test_yes_without_download_model_keeps_compile_only_path(self):
        import maya
        from types import SimpleNamespace
        a = SimpleNamespace(yes=True, download_model=False, rebuild=False)
        with patch.object(maya, "ROOT", self.root), \
                patch.object(maya.shutil, "disk_usage", return_value=self._du(20.0)), \
                patch.object(maya, "ask", side_effect=AssertionError("should not ask")):
            self.assertTrue(maya.preflight_download(a, "Test-Model", self.models, self.shards, self.m, exe=self.exe))


if __name__ == "__main__":
    unittest.main()
