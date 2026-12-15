"""serve/test_hy4_reply_reuse.py - Hy4-Flash's server-side answer memory, opt-in with MAYA_HY4_REPLY_REUSE=1.

A client sends the previous answer as text.  The template may render that text with different whitespace or token
boundaries than the engine actually wrote.  With the flag on, the server puts the remembered ids back: the next prompt
starts with the answer's end instead of reading it again.  Offline, with the Hy4 template and tokenizer from
serve/test_hy4_frontend.py.

    python -m unittest serve.test_hy4_reply_reuse
"""
from __future__ import annotations

import os
import re
import unittest
from unittest.mock import patch

from serve.frontend import openai_to_messages
from serve.test_hy4_frontend import CLOSE, HY_END, service


class ReplyReuse(unittest.TestCase):
    def test_history_splices_when_the_client_trims_the_answer(self):
        svc, eng, tok = service()
        # the pack's tokenizer reports bytes and types; the test stand-in only has special_tokens
        tok.token_bytes = lambda t: tok.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        tok.token_types = [0] * 256 + [4] * len(tok.SPECIALS)
        u1 = {"role": "user", "content": "Read the file and tell me."}
        ids = svc.render_ids(*openai_to_messages({"messages": [u1]}))
        reasoning, answer = "I should read the file first.\n", "The quick brown fox."
        own = tok.encode(reasoning, parse_special=True) + [tok.special_tokens[CLOSE]] + \
            tok.encode("\n\n", parse_special=True) + tok.encode(answer + "\n\n", parse_special=True) + \
            [tok.special_tokens[HY_END]]
        a1 = {"role": "assistant", "content": answer, "reasoning_content": reasoning}
        canon = svc.render_ids(*openai_to_messages({"messages": [u1, a1]}))
        self.assertIn(tok.special_tokens[HY_END], svc.stop_ids)
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)   # the premise: whitespace trimmed on the way back

        with patch.dict(os.environ, {"MAYA_HY4_REPLY_REUSE": "0", "MAYA_HY4_OWN_IDS": "0"}):
            svc._note_written(ids, own, None)
            self.assertFalse(getattr(svc, "_written", None))            # opt-in: off by default

        with patch.dict(os.environ, {"MAYA_HY4_REPLY_REUSE": "1"}):
            svc._note_written(ids, own, None)
            nxt = svc._as_written(canon)
            self.assertEqual(nxt[:len(ids) + len(own)], ids + own)

        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(nxt)), squash(tok.decode(canon)))

    def test_history_splices_when_an_older_answer_changed_token_boundaries(self):
        svc, eng, tok = service()
        tok.token_bytes = lambda t: tok.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        tok.token_types = [0] * 256 + [4] * len(tok.SPECIALS)
        stop = tok.special_tokens[HY_END]
        # An older answer in the head was written as "A B" but comes back as "AB ": the first different
        # id lies before this turn's answer (k < plen), yet the text from there to the stop is the same.
        head = [1, 2, 3, ord("A"), ord(" "), ord("B")]
        written = head + [ord("X"), ord("Y"), stop]
        new = [1, 2, 3, ord("A"), ord("B"), ord(" "), ord("X"), ord("Y"), stop]
        svc._written = [(len(head), written)]
        with patch.dict(os.environ, {"MAYA_HY4_REPLY_REUSE": "1"}):
            got = svc._as_written(new)
        self.assertEqual(got, written)
        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(got)), squash(tok.decode(new)))
