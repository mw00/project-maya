"""GPU-free unit tests for opt-in MAYA_GLM_ANSWER_RESERVE in Service.lowered_think_budget."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import server as SV  # noqa: E402


class TestGlmAnswerReserve(unittest.TestCase):
    def test_disabled_by_default_matches_upstream(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAYA_GLM_ANSWER_RESERVE", None)
            # Tiny limits <= 1024 still reserve half
            self.assertEqual(SV.Service.lowered_think_budget(32768, 512), (255, None))
            self.assertEqual(SV.Service.lowered_think_budget(32768, 1024), (511, None))
            # Larger limits leave default budget untouched
            self.assertEqual(SV.Service.lowered_think_budget(32768, 1536), (32768, None))
            self.assertEqual(SV.Service.lowered_think_budget(32768, 2048), (32768, None))
            self.assertEqual(SV.Service.lowered_think_budget(32768, 4096), (32768, None))
            self.assertEqual(SV.Service.lowered_think_budget(32768, 8192), (32768, None))

    def test_enabled_scales_smoothly_across_limits(self):
        with mock.patch.dict(os.environ, {"MAYA_GLM_ANSWER_RESERVE": "1"}, clear=False):
            # <= 1024 unchanged
            self.assertEqual(SV.Service.lowered_think_budget(32768, 256), (127, None))
            self.assertEqual(SV.Service.lowered_think_budget(32768, 1024), (511, None))

            # 1536: reserve=614 -> soft=921, hard=921+307=1228 (always leaves >= 307 hard, ~614 soft)
            hard, soft = SV.Service.lowered_think_budget(32768, 1536)
            self.assertEqual((hard, soft), (1228, 921))
            self.assertLess(hard, 1536)

            # 2048: reserve=819 -> soft=1228, hard=1228+409=1637
            self.assertEqual(SV.Service.lowered_think_budget(32768, 2048), (1637, 1228))

            # 4096: reserve=1638 -> soft=2457, hard=2457+512=2969
            self.assertEqual(SV.Service.lowered_think_budget(32768, 4096), (2969, 2457))

            # 8192: reserve=2048 (capped) -> soft=6143, hard=6143+512=6655
            self.assertEqual(SV.Service.lowered_think_budget(32768, 8192), (6655, 6143))

            # 16384: reserve=2048 -> soft=14335, hard=14335+512=14847
            self.assertEqual(SV.Service.lowered_think_budget(32768, 16384), (14847, 14335))

    def test_respects_unbounded_and_explicit_smaller_budgets(self):
        with mock.patch.dict(os.environ, {"MAYA_GLM_ANSWER_RESERVE": "true"}, clear=False):
            # Unbounded max_new=None or very large context leaves 32768 untouched
            self.assertEqual(SV.Service.lowered_think_budget(32768, None), (32768 + SV.THINK_GRACE, 32768))
            self.assertEqual(SV.Service.lowered_think_budget(32768, 65536), (32768 + SV.THINK_GRACE, 32768))
            # Explicit smaller user budget (e.g., 1024 at max_new=4096) is preserved
            self.assertEqual(SV.Service.lowered_think_budget(1024, 4096), (1024 + SV.THINK_GRACE, 1024))

    def test_forced_multi_token_close_and_server_env(self):
        with mock.patch.dict(os.environ, {"MAYA_GLM_ANSWER_RESERVE": "on"}, clear=False):
            hard, soft = SV.Service.lowered_think_budget(32768, 1536, forced=3)
            self.assertEqual(soft, 919)
            self.assertLess(hard + 3, 1536)
        self.assertIn("MAYA_GLM_ANSWER_RESERVE", SV.SERVER_ENV)


if __name__ == "__main__":
    unittest.main()
