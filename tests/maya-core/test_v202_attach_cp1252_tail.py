# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Regression tests for plain-text attachments ending in non-ASCII bytes."""

import unittest

from maya_app.serve import attach


class AttachmentTextTests(unittest.TestCase):
    def test_cp1252_price_keeps_currency_and_digits(self):
        result = attach.extract("bill.txt", b"Total: \x8010", want_images=False, text_limit=80)
        self.assertEqual(result["text"], "Total: \u20ac10")

    def test_other_cp1252_tails(self):
        for data, expected in (
            (b"10\xa3", "10\u00a3"),
            (b"a\x96b", "a\u2013b"),
            (b"caf\xe9\n", "caf\u00e9"),
        ):
            with self.subTest(data=data):
                result = attach.extract("note.txt", data, want_images=False, text_limit=80)
                self.assertEqual(result["text"], expected)

    def test_incomplete_utf8_keeps_the_decoded_prefix(self):
        # A lone final 0xe9 can start a UTF-8 character. The newline above rules that out.
        self.assertEqual(attach.as_text(b"caf\xe9"), "caf")
        self.assertEqual(attach.as_text(b"caf\xc3\xa9\xf0\x9f\x98"), "caf\u00e9")
        data = b"hello \xe4\xb8"
        self.assertEqual(attach.as_text(data), "hello ")
        result = attach.extract("note.txt", data, want_images=False, text_limit=80)
        self.assertEqual(result["text"], "hello")
