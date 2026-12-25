"""Exercise the browser's real chat modules without model or GPU access."""
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class ChatQueueBrowserModules(unittest.TestCase):
    def test_per_chat_targets_and_queued_request_ownership(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory)
            shutil.copytree(root / "serve/web", fixture / "serve/web")
            (fixture / "package.json").write_text('{"type":"module"}', encoding="utf-8")
            result = subprocess.run(
                [shutil.which("node"), str(root / "tools/test_chat_queue.mjs"), str(fixture)],
                cwd=fixture, capture_output=True, text=True, timeout=120,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS: distinguishable config choices", result.stdout)

    def test_module_fixture_is_isolated_and_cleaned_up(self):
        root = Path(__file__).resolve().parents[1]
        for returncode in (0, 9):
            fixtures = []

            def invoke(argv, **kwargs):
                self.assertEqual(len(argv), 3)
                self.assertEqual(argv[1], str(root / "tools/test_chat_queue.mjs"))
                fixture = Path(argv[2])
                fixtures.append(fixture)
                self.assertNotEqual(fixture, root)
                self.assertEqual(kwargs["cwd"], fixture)
                self.assertEqual(json.loads((fixture / "package.json").read_text()), {"type": "module"})
                self.assertEqual((fixture / "serve/web/chat-target.js").read_bytes(),
                                 (root / "serve/web/chat-target.js").read_bytes())
                (fixture / "fixture-only").write_text("temporary", encoding="utf-8")
                return subprocess.CompletedProcess(argv, returncode,
                                                   "PASS: distinguishable config choices", "")

            with self.subTest(returncode=returncode), mock.patch.object(subprocess, "run", side_effect=invoke):
                if returncode:
                    with self.assertRaises(AssertionError):
                        self.test_per_chat_targets_and_queued_request_ownership()
                else:
                    self.test_per_chat_targets_and_queued_request_ownership()
            self.assertEqual(len(fixtures), 1)
            self.assertFalse(fixtures[0].exists())


if __name__ == "__main__":
    unittest.main()
