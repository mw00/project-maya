"""serve/test_ling_reply_reuse.py - Ling-3.2-air's server-side answer memory, opt-in with MAYA_LING_REPLY_REUSE=1.

The client sends the past answer back as text.  The template renders a past turn with its own whitespace
(`reasoning_content.strip('\\n')`, `content.lstrip('\\n')` and tool-call arguments in `items()` order), while the engine
read its own ids when it wrote the turn.  With the flag on, the server puts those ids back into the next prompt, so the
engine starts at the answer's end instead of re-reading it.  Offline, with the Ling template and a byte tokenizer.

    python -m unittest serve.test_ling_reply_reuse
"""
from __future__ import annotations

import os
import re
import unittest
from unittest.mock import patch

from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import MockEngine, Service
from serve.test_ling_frontend import LingTok, TPL_PATH


# The template writes one tool call in four lines; built in pieces so the test module stays readable.
CALL = ("\n<tool_" + "call>shell"
        "\n<arg_" + "key>cmd</arg_" + "key>"
        "\n<arg_" + "value>ls</arg_" + "value>"
        "\n</tool_" + "call>")

TOOLS = [{"type": "function", "function": {"name": "shell", "description": "Run a command",
          "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}]


class ReplyReuse(unittest.TestCase):
    def setUp(self):
        tok = LingTok()
        # the pack's tokenizer reports bytes and types; the test stand-in only has special_tokens
        tok.token_bytes = lambda t: tok.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        tok.token_types = [0] * 256 + [4] * len(tok.SPECIALS)
        self.tok = tok
        self.svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TPL_PATH))

    def test_history_splices_when_the_client_trims_the_reasoning(self):
        svc, tok = self.svc, self.tok
        u1 = {"role": "user", "content": "Read the file and tell me."}
        u2 = {"role": "user", "content": "And then?"}
        reasoning, answer = "I should read the file first.\n", "The quick brown fox."
        end = tok.special_tokens["</think>"]
        stop = tok.special_tokens["<|role_end|>"]
        own = tok.encode(reasoning, parse_special=True) + [end] + \
            tok.encode("\n" + answer, parse_special=True) + [stop]
        ids = svc.render_ids(*openai_to_messages({"messages": [u1]}))
        a1 = {"role": "assistant", "content": answer, "reasoning_content": reasoning.strip()}
        canon = svc.render_ids(*openai_to_messages({"messages": [u1, a1, u2]}))
        self.assertIn(stop, svc.stop_ids)
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)   # whitespace trimmed on the way back

        with patch.dict(os.environ, {"MAYA_LING_REPLY_REUSE": "0"}):
            svc._note_written(ids, own, None)
            self.assertFalse(getattr(svc, "_written", None))            # opt-in: off by default

        with patch.dict(os.environ, {"MAYA_LING_REPLY_REUSE": "1"}):
            svc._note_written(ids, own, None)
            nxt = svc._as_written(canon)
            self.assertEqual(nxt[:len(ids) + len(own)], ids + own)

        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(nxt)), squash(tok.decode(canon)))

    def test_tool_call_turn_splices(self):
        svc, tok = self.svc, self.tok
        u1 = {"role": "user", "content": "List the files."}
        reasoning = "Look.\n"
        stop = tok.special_tokens["<|role_end|>"]
        own = tok.encode(reasoning, parse_special=True) + [tok.special_tokens["</think>"]] + \
            tok.encode(CALL, parse_special=True) + [stop]
        ids = svc.render_ids(*openai_to_messages({"messages": [u1], "tools": TOOLS}))
        a1 = {"role": "assistant", "content": "", "reasoning_content": reasoning.strip(),
              "tool_calls": [{"id": "c1", "type": "function", "function":
                              {"name": "shell", "arguments": '{"cmd":"ls"}'}}]}
        req = {"messages": [u1, a1], "tools": TOOLS}
        canon = svc.render_ids(*openai_to_messages(req))
        self.assertNotEqual(canon[:len(ids) + len(own)], ids + own)

        with patch.dict(os.environ, {"MAYA_LING_REPLY_REUSE": "1"}):
            svc._note_written(ids, own, None)
            nxt = svc._as_written(canon)
            self.assertEqual(nxt[:len(ids) + len(own)], ids + own)

        squash = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(squash(tok.decode(nxt)), squash(tok.decode(canon)))
