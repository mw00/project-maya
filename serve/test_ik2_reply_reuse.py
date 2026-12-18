"""serve/test_ik2_reply_reuse.py - Inkling-2's server-side answer memory, opt-in with MAYA_IK2_REPLY_REUSE=1.

The client sends the past answer back as text.  Inkling's template renders it as typed segments
(<|message_model|><|content_thinking|> ... <|end_message|>, then <|content_text|> ...), and a client may trim the
reasoning's whitespace.  With the flag on, the server puts the engine's own ids back, so the next prompt starts at the
answer's end.  Offline, with the IK2 template and tokenizer from serve/test_inkling2_frontend.py.

    python -m unittest serve.test_ik2_reply_reuse
"""
from __future__ import annotations

import os
import re
import unittest
from unittest.mock import patch

from serve.frontend import openai_to_messages
from serve.test_inkling2_frontend import END, EOS, MODEL, TEXT, THINK, service


class ReplyReuse(unittest.TestCase):
    def test_history_splices_when_the_client_trims_the_reasoning(self):
        svc, eng, tok = service()
        # the pack's tokenizer reports bytes and types; the test stand-in only has special_tokens
        tok.token_bytes = lambda t: tok.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        tok.token_types = [0] * 256 + [4] * len(tok.SPECIALS)
        u1 = {"role": "user", "content": "Read the file and tell me."}
        u2 = {"role": "user", "content": "And then?"}
        reasoning, answer = "I should read the file first.\n", "The quick brown fox."
        own = tok.encode(MODEL + THINK + reasoning + END + MODEL + TEXT + answer + END + EOS, parse_special=True)
        ids = svc.render_ids(*openai_to_messages({"messages": [u1]}))
        a1 = {"role": "assistant", "content": answer, "reasoning_content": reasoning.strip()}
        canon = svc.render_ids(*openai_to_messages({"messages": [u1, a1, u2]}))
        self.assertIn(tok.special_tokens[EOS], svc.stop_ids)
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)   # whitespace trimmed on the way back

        with patch.dict(os.environ, {"MAYA_IK2_REPLY_REUSE": "0"}):
            svc._note_written(ids, own, None)
            self.assertFalse(getattr(svc, "_written", None))            # opt-in: off by default

        with patch.dict(os.environ, {"MAYA_IK2_REPLY_REUSE": "1"}):
            svc._note_written(ids, own, None)
            nxt = svc._as_written(canon)
            self.assertEqual(nxt[:len(ids) + len(own)], ids + own)

        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(nxt)), squash(tok.decode(canon)))
