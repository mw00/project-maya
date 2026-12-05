"""serve/test_ds4_reply_reuse.py - DeepSeek-V4.1's server-side answer memory, opt-in with MAYA_DS4_REPLY_REUSE=1.

The pinned encoder ({reasoning_content}</think>{content}{DSML calls}{eos}) writes a past turn back byte for byte when
the client returns the reasoning verbatim - no fix is needed there.  Two client-side rewrites do break the prefix: a
trimmed reasoning and a tool argument that a JSON round trip re-serializes with different spaces.  With the flag on,
the server puts the engine's own ids back and the next prompt starts at the answer's end.

    python -m unittest serve.test_ds4_reply_reuse
"""
from __future__ import annotations

import json
import os
import re
import unittest
from unittest.mock import patch

from serve.ds41_encoding import eos_token
from serve.frontend import openai_to_messages
from serve import test_ds41_conformance as ds4conf


def render(svc, messages):
    msgs, tools, kwargs = openai_to_messages({"messages": messages, "tools": [ds4conf.TOOL]}, deepseek=True)
    return svc.render_ids(msgs, tools, kwargs)


class ReplyReuse(unittest.TestCase):
    def setUp(self):
        self.svc = ds4conf.ServiceIntegration().service()
        tok = self.svc.tok
        # the pack's tokenizer reports bytes and types; the test stand-in only has special_tokens
        tok.token_bytes = lambda t: tok.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        tok.token_types = [0] * 256 + [4] * len(tok.SPECIALS)

    def test_trimmed_reasoning_splices(self):
        svc, tok = self.svc, self.svc.tok
        base = [{"role": "system", "content": "System"},
                {"role": "user", "content": "Read the file and tell me."}]
        reasoning, answer = "I should read the file first.\n", "The quick brown fox."
        own = tok.encode(reasoning, parse_special=True) + [tok.special_tokens["</think>"]] + \
            tok.encode(answer, parse_special=True) + [tok.special_tokens[eos_token]]
        ids = render(svc, base)
        a1 = {"role": "assistant", "content": answer, "reasoning_content": reasoning.strip()}
        canon = render(svc, base + [a1])
        self.assertIn(tok.special_tokens[eos_token], svc.stop_ids)
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)

        with patch.dict(os.environ, {"MAYA_DS4_REPLY_REUSE": "0"}):
            svc._note_written(ids, own, None)
            self.assertFalse(getattr(svc, "_written", None))            # opt-in: off by default

        with patch.dict(os.environ, {"MAYA_DS4_REPLY_REUSE": "1"}):
            svc._note_written(ids, own, None)
            nxt = svc._as_written(canon)
            self.assertEqual(nxt[:len(ids) + len(own)], ids + own)

        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(nxt)), squash(tok.decode(canon)))

    def test_compact_tool_argument_splices(self):
        svc, tok = self.svc, self.svc.tok
        base = [{"role": "system", "content": "System"},
                {"role": "user", "content": "Read the file and tell me."}]
        reasoning, compact = "Look.\n", '{"n":1}'
        call_text = ds4conf.dsml('<｜DSML｜ parameter name="q" string="false">' + compact +
                         '</｜DSML｜ parameter>')
        own = tok.encode(reasoning, parse_special=True) + [tok.special_tokens["</think>"]] + \
            tok.encode(call_text, parse_special=True) + [tok.special_tokens[eos_token]]
        ids = render(svc, base)
        a1 = {"role": "assistant", "content": "", "reasoning_content": reasoning,
              "tool_calls": [{"id": "c1", "type": "function", "function":
                              {"name": "lookup", "arguments": json.dumps({"q": {"n": 1}})}}]}
        canon = render(svc, base + [a1])
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)

        with patch.dict(os.environ, {"MAYA_DS4_REPLY_REUSE": "1"}):
            svc._note_written(ids, own, None)
            nxt = svc._as_written(canon)
            self.assertEqual(nxt[:len(ids) + len(own)], ids + own)

        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(nxt)), squash(tok.decode(canon)))
