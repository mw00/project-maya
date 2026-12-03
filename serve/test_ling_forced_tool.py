"""serve/test_ling_forced_tool.py - Ling-3.2-air: a required tool call (tool_choice naming a tool, an agent's notes
turn) keeps the prompt of the conversation it continues.  Ling's template writes its thinking switch at the end of
the SYSTEM block ("detailed thinking on|off", after the tools), so a required call rendered with thinking off read
the whole context again (no restore point lies before that line).  The prompt is now rendered as the free request's
and only the prefill closes the thinking: both give the same ids up to the generation prompt, and the call is read
as before.

    python -m unittest serve.test_ling_forced_tool

Offline, no GPU: the template is tools/ling/chat_template.jinja; the tokenizer the model's own where
MAYA_TEST_LING_TOKENIZER (default ~/maya-data/Ling-3.2-air-Maya-L/maya-ling/tokenizer) has one, else a byte
stand-in with the template's marks as single tokens; the engine a scripted one.
"""
from __future__ import annotations

import os
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, effort_kwargs, openai_to_messages  # noqa: E402
from serve.server import Service  # noqa: E402
from serve.test_ling_frontend import LingTok  # noqa: E402

TPL_PATH = ROOT / "tools" / "ling" / "chat_template.jinja"
TOK_DIR = Path(os.environ.get("MAYA_TEST_LING_TOKENIZER",
                              str(Path.home() / "maya-data" / "Ling-3.2-air-Maya-L" / "maya-ling" / "tokenizer")))

TOOLS = [
    {"type": "function", "function": {"name": "shell", "description": "Run a shell command",
                                      "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}},
                                                     "required": ["cmd"]}}},
    {"type": "function", "function": {"name": "notes_write", "description": "Write the notes",
                                      "parameters": {"type": "object",
                                                     "properties": {"text": {"type": "string"},
                                                                    "goal": {"type": "string"}},
                                                     "required": ["text"]}}},
]
MESSAGES = [
    {"role": "system", "content": "You are a careful office assistant."},
    {"role": "user", "content": "Check the invoices in the inbox."},
    {"role": "assistant", "content": "", "reasoning_content": "First list the files.",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shell", "arguments": "{\"cmd\": \"ls\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "a.pdf\nb.pdf"},
    {"role": "user", "content": "Write your notes now."},
]
CALL = "\n<arg_key>text</arg_key>\n<arg_value>two invoices: a.pdf, b.pdf</arg_value>\n" \
       "<arg_key>goal</arg_key>\n<arg_value>check both</arg_value>\n</tool_call>"


def tokenizer():
    if (TOK_DIR / "vocab.json").exists() and (TOK_DIR / "tokenizer.json").exists():
        import strata_tokenizer as ST
        return ST.Tokenizer.from_dir(TOK_DIR), True
    return LingTok(), False


class Scripted:
    """Every request's answer is `script` then the turn's end; records each prompt."""

    def __init__(self, tok, script):
        self.tok, self.max_context, self.script, self.prompts = tok, 32768, script, []
        self.info = {"engine": "ling", "engine_kind": "ling"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        out = self.tok.encode(self.script, parse_special=True) + [self.tok.special_tokens["<|role_end|>"]]
        yield from out[:max_new]


class LingForcedTool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.real = tokenizer()
        cls.tpl = ChatTemplate(TPL_PATH)
        assert cls.tpl.ling

    def service(self, script="", default_effort=None):
        svc = Service(Scripted(self.tok, script), self.tok, self.tpl)
        svc.default_effort = default_effort
        return svc

    def req(self, forced, effort="xhigh"):
        r = {"messages": MESSAGES, "tools": TOOLS}
        if effort is not None:
            r["reasoning_effort"] = effort
        if forced:
            r["tool_choice"] = {"type": "function", "function": {"name": "notes_write"}}
        return r

    def prepared(self, svc, req):
        msgs, tools, kw = openai_to_messages(req)
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 500)
        return ids, thinking, kw

    def test_tokenizer_in_use(self):
        print(f"\n[test_ling_forced_tool] tokenizer: {'the model' + chr(39) + 's (' + str(TOK_DIR) + ')' if self.real else 'byte stand-in'}")

    def test_forced_prompt_is_the_free_prompt_up_to_the_generation_prompt(self):
        for effort, default in (("xhigh", None), ("high", None), (None, "high"), (None, None)):
            with self.subTest(effort=effort, default=default):
                svc = self.service(default_effort=default)
                free, free_thinking, _ = self.prepared(svc, self.req(False, effort))
                forced, forced_thinking, kw = self.prepared(svc, self.req(True, effort))
                self.assertTrue(free_thinking)
                self.assertFalse(forced_thinking)          # the answer is read with thinking off
                self.assertEqual(forced[:len(free)], free)  # same ids up to (and with) "<role>ASSISTANT</role>\n<think>"
                tail = self.tok.decode(forced[len(free):])
                self.assertEqual(tail, "</think><tool_call>notes_write")
                self.assertEqual(kw["_prefill"], "<tool_call>notes_write")   # what the parser reads, as before
                text = self.tok.decode(forced)
                self.assertIn("detailed thinking on<|role_end|>", text)
                self.assertNotIn("detailed thinking off", text)

    def test_forced_with_thinking_off_unchanged(self):
        # a request that asks for no thinking: its prompt is the free one with thinking off (closed by the template)
        svc = self.service()
        free, _, _ = self.prepared(svc, self.req(False, "none"))
        forced, thinking, _ = self.prepared(svc, self.req(True, "none"))
        self.assertFalse(thinking)
        self.assertEqual(forced[:len(free)], free)
        self.assertEqual(self.tok.decode(forced[len(free):]), "<tool_call>notes_write")
        self.assertTrue(self.tok.decode(free).endswith("\n<think></think>"))

    def test_forced_generation_prompt_as_before(self):
        # the generation prompt's ids are those of the earlier rendering (thinking off: "\n<think></think>" + call)
        svc = self.service()
        forced, _, _ = self.prepared(svc, self.req(True))
        old = self.tok.encode(self.tpl.render(openai_to_messages(self.req(False))[0], tools=[t["function"] for t in TOOLS],
                                              enable_thinking=False) + "<tool_call>notes_write", parse_special=True)
        cut = self.tok.encode("<role>ASSISTANT</role>\n<think></think><tool_call>notes_write", parse_special=True)
        self.assertEqual(forced[-len(cut):], cut)
        self.assertEqual(old[-len(cut):], cut)

    def test_any_tool_required(self):
        svc = self.service()
        free, _, _ = self.prepared(svc, self.req(False))
        r = self.req(False)
        r["tool_choice"] = "required"
        forced, thinking, kw = self.prepared(svc, r)
        self.assertFalse(thinking)
        self.assertEqual(forced[:len(free)], free)
        self.assertEqual(self.tok.decode(forced[len(free):]), "</think><tool_call>")
        self.assertEqual(kw["_prefill"], "<tool_call>")

    def test_forced_call_parsed(self):
        svc = self.service(script=CALL)
        msgs, tools, kw = openai_to_messages(self.req(True))
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 500)
        sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume", "_starts")}
        events = [x for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()) if kind == "event"]
        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
        self.assertEqual(calls, [("notes_write", {"text": "two invoices: a.pdf, b.pdf", "goal": "check both"})])
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "")
        self.assertEqual("".join(e.text for e in events if e.kind == "content").strip(), "")
        self.assertEqual(svc.engine.prompts[-1], ids)


if __name__ == "__main__":
    unittest.main()
