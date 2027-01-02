# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Keyboard shortcuts for the setup selection menu."""

import sys
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

from maya_app import tui


class _Widget:
    def __init__(self, *args, **kwargs):
        pass


# Load SetupApp with UI stubs even if another test imported the real frontend first.
with patch.dict(sys.modules), patch.dict(vars(tui), {name: _Widget for name in tui._COMPONENTS}):
    sys.modules.pop("maya_app.tui.app", None)
    from maya_app.tui.app import SetupApp


class TestChooseKeys(unittest.TestCase):
    def setUp(self):
        self.app = SetupApp(None, None, "", "", None)
        self.app.screen = Mock()
        self.app.query_one = Mock()
        self.app.show_keys = Mock()

    def test_ignored_keys_leave_the_menu_open(self):
        choice = Future()
        self.app.pending = prompt = (choice, [0, 1, 2], "choose")
        for key in ("²", "³", "₂", "0", "4"):
            with self.subTest(key=key):
                event = Mock(key=key)
                self.app.on_key(event)
                event.stop.assert_not_called()
                self.assertIs(self.app.pending, prompt)
                self.assertFalse(choice.done())

    def test_decimal_shortcuts_select_the_matching_option(self):
        for key, index in (("1", 0), ("٢", 1), ("3", 2)):
            with self.subTest(key=key):
                choice = Future()
                self.app.pending = (choice, [0, 1, 2], "choose")
                event = Mock(key=key)
                self.app.on_key(event)
                event.stop.assert_called_once_with()
                self.assertEqual(choice.result(timeout=0), index)
                self.assertIsNone(self.app.pending)
