"""serve/test_glm_reply_reuse.py - GLM-5.3's server-side answer memory, opt-in with MAYA_GLM_REPLY_REUSE=1.

The client sends the past answer back as text.  GLM's template renders its reasoning again and strips the answer's
outer whitespace, so the next prompt can hold the same words with different ids.  With the flag on, the server puts
the engine's own ids back and the next request starts at the answer's end.  Offline, with the GLM-5.3 template and a
byte-level tokenizer, like serve/test_glm_dsa_serve.py.

    python -m unittest serve.test_glm_reply_reuse
"""
from __future__ import annotations

import os
import re
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT))
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import MockEngine, Service  # noqa: E402
from serve.test_prompt_memo import MODELS, make_tokenizer  # noqa: E402


class ReplyReuse(unittest.TestCase):
    def setUp(self):
        path, pre, control, user = MODELS["glm5"]
        self.tok = make_tokenizer(pre, control, user)
        self.svc = Service(MockEngine(self.tok, "ok"), self.tok, ChatTemplate(ROOT / path))

    def test_history_splices_when_the_client_trims_the_reasoning(self):
        svc, tok = self.svc, self.tok
        u1 = {"role": "user", "content": "Read the file and tell me."}
        u2 = {"role": "user", "content": "And then?"}
        reasoning, answer = "I should read the file first.\n", "The quick brown fox."
        think_end = tok.encode("</think>", parse_special=True)[0]
        stop_id = tok.encode("<|user|>", parse_special=True)[0]
        self.assertIn(stop_id, svc.stop_ids)
        own = tok.encode(reasoning) + [think_end] + tok.encode(answer) + [stop_id]
        ids = svc.render_ids(*openai_to_messages({"messages": [u1]}))
        a1 = {"role": "assistant", "content": answer, "reasoning_content": reasoning.strip()}
        canon = svc.render_ids(*openai_to_messages({"messages": [u1, a1, u2]}))
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)   # whitespace trimmed on the way back

        with patch.dict(os.environ, {"MAYA_GLM_REPLY_REUSE": "0"}):
            svc._note_written(ids, own, None)
            self.assertFalse(getattr(svc, "_written", None))            # opt-in: off by default

        with patch.dict(os.environ, {"MAYA_GLM_REPLY_REUSE": "1"}):
            svc._note_written(ids, own, None)
            nxt = svc._as_written(canon)
            self.assertEqual(nxt[:len(ids) + len(own)], ids + own)

        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(nxt)), squash(tok.decode(canon)))
