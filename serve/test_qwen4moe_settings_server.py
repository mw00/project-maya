"""Offline Qwen4 calibration environment: no process, calibration files or GPU."""
import unittest
from pathlib import Path
from unittest import mock

from serve import server as SV


class DraftEnvironment(unittest.TestCase):
    def test_only_effective_auto_prepares_calibration(self):
        for args, auto in (([], True), (["--drafting", "auto"], True),
                           (["--drafting", "lookup", "--drafting", "auto"], True),
                           (["--drafting", "auto", "--drafting", "lookup"], False),
                           *[(["--drafting", mode], False) for mode in ("on", "off", "mtp", "lookup", "mtp+lookup")]):
            with self.subTest(args=args), mock.patch.dict(SV.os.environ, {}, clear=True), \
                    mock.patch.object(SV, "qwen4_draft_ids", return_value=Path("fixture-ids")) as ids:
                cfg = {"exe": "maya-qwen4moe", "args": list(args)}
                env = SV.child_env(cfg)
                self.assertEqual(ids.call_count, int(auto))
                self.assertEqual(env.get("MAYA_Q4_DRAFT_IDS"), "fixture-ids" if auto else None)
                self.assertEqual(cfg["args"], args)
        with mock.patch.dict(SV.os.environ, {"MAYA_Q4_DRAFT_IDS": "user-ids"}, clear=True), \
                mock.patch.object(SV, "qwen4_draft_ids") as ids:
            env = SV.child_env({"exe": "maya-qwen4moe", "args": []})
            ids.assert_not_called()
            self.assertEqual(env["MAYA_Q4_DRAFT_IDS"], "user-ids")


if __name__ == "__main__":
    unittest.main()
