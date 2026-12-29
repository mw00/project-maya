"""serve/test_minimax_reply_reuse.py - MiniMax-M3.1's server-side answer memory, opt-in with MAYA_MM3_REPLY_REUSE=1.

The client sends the past answer as text.  MiniMax's template renders its reasoning again; a client that strips the
reasoning's trailing newline gives the engine the same words with different ids.  With the flag on, the server puts the
ids the engine wrote back, so the next prompt starts at the answer's end.  Offline, with the pack's own template and a
tokenizer from serve/test_prompt_memo.py.

    python -m unittest serve.test_minimax_reply_reuse
"""
from __future__ import annotations

import os
import re
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import MockEngine, Service
from serve.test_prompt_memo import MODELS, make_tokenizer

ROOT = Path(__file__).resolve().parents[1]


class ReplyReuse(unittest.TestCase):
    def setUp(self):
        _, pre, control, user = MODELS["minimax"]
        self.tok = make_tokenizer(pre, control, user)
        self.svc = Service(MockEngine(self.tok, "ok"), self.tok,
                           ChatTemplate(ROOT / "tools" / "mm3" / "chat_template.jinja"))

    def test_trimmed_reasoning_splices(self):
        svc, tok = self.svc, self.tok
        u1 = {"role": "user", "content": "Read the file and tell me."}
        reasoning, answer = "I should read the file first.\n", "The quick brown fox."
        think_end = tok.encode("</mm:think>", parse_special=True)[0]
        stop_id = tok.encode("[e~[", parse_special=True)[0]
        self.assertIn(stop_id, svc.stop_ids)
        own = tok.encode("<mm:think>", parse_special=True) + tok.encode(reasoning, parse_special=True) + \
              [think_end] + tok.encode(answer, parse_special=True) + [stop_id]
        ids = svc.render_ids(*openai_to_messages({"messages": [u1]}))
        a1 = {"role": "assistant", "content": answer, "reasoning_content": reasoning.strip()}
        canon = svc.render_ids(*openai_to_messages({"messages": [u1, a1]}))
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)   # the premise: newline trimmed on the way back

        with patch.dict(os.environ, {"MAYA_MM3_REPLY_REUSE": "0"}):
            svc._note_written(ids, own, None)
            self.assertFalse(getattr(svc, "_written", None))            # opt-in: off by default

        with patch.dict(os.environ, {"MAYA_MM3_REPLY_REUSE": "1"}):
            svc._note_written(ids, own, None)
            nxt = svc._as_written(canon)
            self.assertEqual(nxt[:len(ids) + len(own)], ids + own)

        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(nxt)), squash(tok.decode(canon)))
