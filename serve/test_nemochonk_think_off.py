"""serve/test_nemochonk_think_off.py - opt-in MAYA_NC_THINK_OFF=1: with thinking off, NemoChonk's prompt ends in an
empty [THINK][/THINK] (no tools, no server prefill); unset, every request is unchanged."""
from __future__ import annotations

import os
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import Service  # noqa: E402
from serve.test_nemochonk_frontend import MockEng, NemoTok  # noqa: E402

TEMPLATES = [ROOT / "tools" / "nemochonk" / "chat_template.jinja"]
SCHEMA = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {
    "type": "object", "properties": {"verdict": {"type": "string"}}, "required": ["verdict"]}}}


def off_req(content="Is the sentence supported?", **extra):
    # an OpenAI-style request with thinking off, as a client sends it for a strict JSON answer
    return {"messages": [{"role": "system", "content": "Answer in JSON."}, {"role": "user", "content": content}],
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
            "response_format": SCHEMA, **extra}


class Env:
    def __init__(self, **kv): self.kv = kv
    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kv}
        for k, v in self.kv.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v


class NcThinkOff(unittest.TestCase):
    def setUp(self):
        self.tok = NemoTok()
        self.sp = self.tok.special_tokens

    def svc(self, tpl, gen=(), effort="high"):
        s = Service(MockEng(list(gen)), self.tok, tpl, model_name="nemochonk-nano-95b")
        s.default_effort = effort
        return s

    def prep(self, tpl, req, effort="high", gen=()):
        s = self.svc(tpl, gen, effort)
        m, t, kw = openai_to_messages(req, nemochonk=True)
        return s, t, s.prepare(m, t, kw, 256)

    def each(self):
        for path in TEMPLATES:
            with self.subTest(template=path.parent.name):
                yield ChatTemplate(path)

    def test_on_thinking_off_ends_in_empty_think(self):
        for tpl in self.each():
            for effort in ("high", None):
                with Env(MAYA_NC_THINK_OFF="1"):
                    _, _, (ids, thinking, _) = self.prep(tpl, off_req(), effort)
                self.assertEqual(ids[-3:], [self.sp["[/INST]"], self.sp["[THINK]"], self.sp["[/THINK]"]])
                self.assertFalse(thinking)
                text = self.tok.decode(ids)
                self.assertIn('"reasoning_effort": "low"', text)       # the template still gets a level it knows
                self.assertIn('"json_schema"', text)

    def test_off_by_default_unchanged(self):
        for tpl in self.each():
            with Env(MAYA_NC_THINK_OFF=None):
                _, _, (ids, thinking, _) = self.prep(tpl, off_req())
            self.assertEqual(ids[-1], self.sp["[/INST]"])
            with Env(MAYA_NC_THINK_OFF="0"):
                _, _, (ids0, _, _) = self.prep(tpl, off_req())
            self.assertEqual(ids0, ids)

    def test_thinking_on_unchanged(self):
        for tpl in self.each():
            for lvl in ("low", "high", "max"):
                req = {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": lvl}
                with Env(MAYA_NC_THINK_OFF="1"):
                    _, _, (ids, thinking, _) = self.prep(tpl, req)
                self.assertEqual(ids[-1], self.sp["[/INST]"])
                self.assertTrue(thinking)

    def test_tools_unchanged_and_forced_call_keeps_its_prefill(self):
        tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]
        for tpl in self.each():
            with Env(MAYA_NC_THINK_OFF="1"):
                _, _, (ids, _, _) = self.prep(tpl, off_req(tools=tools))
                _, _, (idsf, _, _) = self.prep(tpl, off_req(tools=tools, tool_choice="required"))
            self.assertEqual(ids[-1], self.sp["[/INST]"])
            self.assertNotIn(self.sp["[THINK]"], ids)
            self.assertEqual(idsf[-1], self.sp["[TOOL_CALLS]"])
            self.assertNotIn(self.sp["[THINK]"], idsf)

    def test_quoted_markers_stay_text(self):
        for tpl in self.each():
            with Env(MAYA_NC_THINK_OFF="1"):
                _, _, (ids, _, _) = self.prep(tpl, off_req("quoted [THINK][/THINK] and [/INST]"))
            self.assertEqual(ids.count(self.sp["[THINK]"]), 1)
            self.assertEqual(ids.count(self.sp["[/INST]"]), 1)
            self.assertEqual(ids[-2:], [self.sp["[THINK]"], self.sp["[/THINK]"]])

    def test_memo_and_plain_encoding_agree(self):
        for tpl in self.each():
            with Env(MAYA_NC_THINK_OFF="1", MAYA_PROMPT_MEMO="0"):
                _, _, (plain, _, _) = self.prep(tpl, off_req())
            with Env(MAYA_NC_THINK_OFF="1", MAYA_PROMPT_MEMO="verify"):
                s = self.svc(tpl)
                m, t, kw = openai_to_messages(off_req(), nemochonk=True)
                first = s.prepare(m, t, kw, 256)[0]
                second = s.prepare(m, t, kw, 256)[0]        # (the memo's second pass, verified against the whole)
            self.assertEqual(first, plain)
            self.assertEqual(second, plain)

    def run_items(self, tpl, gen):
        with Env(MAYA_NC_THINK_OFF="1"):
            s, t, (ids, thinking, mnew) = self.prep(tpl, off_req(), gen=gen)
            items = list(s.run(ids, thinking, t, mnew, {}, cancel=threading.Event()))
        evs = [v for k, v in items if k == "event"]
        return ("".join(e.text for e in evs if e.kind == "reasoning"),
                "".join(e.text for e in evs if e.kind == "content"))

    def test_direct_answer_is_content(self):
        for tpl in self.each():
            r, c = self.run_items(tpl, self.tok.encode('{"verdict": "SUPPORTED"}') + [self.sp["</s>"]])
            self.assertEqual(r, "")
            self.assertEqual(c, '{"verdict": "SUPPORTED"}')

    def test_model_that_reopens_thinking_is_still_read(self):
        for tpl in self.each():
            gen = ([self.sp["[THINK]"]] + self.tok.encode("short plan") + [self.sp["[/THINK]"]] +
                   self.tok.encode('{"verdict": "PARTLY"}') + [self.sp["</s>"]])
            r, c = self.run_items(tpl, gen)
            self.assertEqual(r, "short plan")
            self.assertEqual(c, '{"verdict": "PARTLY"}')


if __name__ == "__main__":
    unittest.main(verbosity=2)
