"""serve/test_glimmer_frontend.py - Muse Glimmer 1.5's chat template (tools/glimmer/chat_template.jinja), its
recipient dialect (`<|start|>assistant to=NAME<|message|>BODY<|eom|>|<|eot|>`), the ATEM tool-call form, effort
mapping and Service integration (the parser's turn ends on <|eot|>).
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, OutputParser, anthropic_to_messages, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

TPL_PATH = ROOT / "tools" / "glimmer" / "chat_template.jinja"
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                       "required": ["city"]},
    },
}]


class GlimmerTok(ByteTokenizer):
    SPECIALS = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|begin_of_text|>", "<|end_of_text|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"bos": 256 + 4, "eos": 256 + 5, "eot": 256 + 3}


class MockEng:
    max_context = 32768
    info = {}
    last = {}

    def __init__(self, out_ids):
        self.out_ids = out_ids

    def generate(self, ids, max_new, sampling, cancel):
        for x in self.out_ids:
            yield x


def parse(text: str, tools=None, chunk: int = 3):
    p = OutputParser(thinking=False, tools=tools or [], stream_tools=True, glimmer=True)
    evs = []
    for i in range(0, len(text), chunk):
        evs += p.feed(text[i:i + chunk])
    evs += p.finish()
    return p, evs


class TestGlimmerFrontend(unittest.TestCase):
    def setUp(self):
        self.tpl = ChatTemplate(TPL_PATH)
        self.tok = GlimmerTok()

    def test_template_flags_and_levels(self):
        self.assertTrue(self.tpl.glimmer)
        self.assertTrue(self.tpl.keeps_thinking)
        self.assertEqual(self.tpl.thinking_levels(), ["low", "medium", "high", "max"])
        self.assertEqual(self.tpl.effort_shown("low"), "low")
        self.assertEqual(self.tpl.effort_shown("medium"), "medium")
        self.assertEqual(self.tpl.effort_shown("high"), "high")
        self.assertEqual(self.tpl.effort_shown("xhigh"), "max")
        self.assertEqual(self.tpl.effort_shown("max"), "max")
        self.assertEqual(self.tpl.effort_shown("auto"), "max")
        self.assertEqual(self.tpl.effort_shown("none"), "low")

    def test_effort_render(self):
        m, tools, kw = openai_to_messages({"messages": [{"role": "user", "content": "hi"}]}, glimmer=True)
        off = self.tpl.render(m, tools=tools, enable_thinking=False)
        self.assertIn("Reasoning strength: 8.", off)
        low = self.tpl.render(m, tools=tools, reasoning_effort="low")
        self.assertIn("Reasoning strength: 8.", low)
        high = self.tpl.render(m, tools=tools, reasoning_effort="high")
        self.assertIn("Reasoning strength: 256.", high)
        mx = self.tpl.render(m, tools=tools, reasoning_effort="max")
        self.assertIn("Reasoning strength: 512.", mx)
        dflt = self.tpl.render(m, tools=tools)       # the template's own default: xhigh (512)
        self.assertIn("Reasoning strength: 512.", dflt)
        self.assertTrue(high.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertIn("Current date: ", high)
        self.assertTrue(high.endswith("<|start|>assistant"))

    def test_openai_render_history_tools_and_reasoning(self):
        req = {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "reasoning_content": "Need weather tool.", "content": "Hi",
                 "tool_calls": [{"id": "call_1", "type": "function",
                                 "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "22C sunny"},
                {"role": "user", "content": "Summarize"},
            ],
            "tools": TOOLS,
            "reasoning_effort": "max",
        }
        m, tools, kw = openai_to_messages(req, glimmer=True)
        out = self.tpl.render(m, tools=tools, **kw)
        self.assertIn("Reasoning strength: 512.", out)
        self.assertIn("to=get_weather", out)       # the valid-recipients list includes the tool
        self.assertIn("<|start|>user<|message|>Weather in Paris?<|eot|>", out)
        self.assertIn("<|start|>assistant to=self<|message|>Need weather tool.<|eom|>", out)
        self.assertIn("<|start|>assistant to=commentary<|message|>Hi<|eom|>", out)
        self.assertIn(
            '<|start|>assistant to=get_weather<|message|><atem:function_calls>\n'
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>', out)
        self.assertIn(
            '<|start|>tool get_weather<|message|><tool_output name="get_weather">\n'
            '22C sunny\n</tool_output><|eot|>', out)
        self.assertIn("<|start|>user<|message|>Summarize<|eot|><|start|>assistant", out)

    def test_anthropic_render_history(self):
        req = {
            "system": "Sys",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hmm"},
                    {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "Oslo"}},
                ]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "3C snow"}]},
                {"role": "user", "content": "and now?"},
            ],
            "tools": [{"name": "get_weather", "description": "Ping",
                       "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        }
        m, tools, kw = anthropic_to_messages(req, glimmer=True)
        out = self.tpl.render(m, tools=tools, **kw)
        self.assertIn("<|start|>assistant to=self<|message|>hmm<|eom|>", out)
        self.assertIn('<|start|>assistant to=get_weather<|message|><atem:function_calls>', out)
        self.assertIn('<atem:parameter name="city">Oslo</atem:parameter>', out)
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\n3C snow\n</tool_output>', out)

    def test_parser_recipient_dialect(self):
        stream = (" to=self<|message|>plan step 1<|eom|><|start|>assistant to=commentary<|message|>Working on it."
                  "<|eom|><|start|>assistant to=self<|message|>more<|eom|><|start|>assistant to=user<|message|>"
                  "Done.<|eot|>")
        for chunk in (1, 2, 3, 7, len(stream)):
            with self.subTest(chunk=chunk):
                p, evs = parse(stream, chunk=chunk)
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "plan step 1more")
                self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Working on it.Done.")
                self.assertFalse(any("to=" in e.text or "<|" in e.text for e in evs if e.kind in ("content", "reasoning")))
                self.assertEqual(p.state, "content")

    def test_parser_tool_call(self):
        stream = (" to=self<|message|>need weather<|eom|><|start|>assistant to=get_weather<|message|>"
                  "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                  "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                  "<atem:parameter name=\"days\">3</atem:parameter>\n"
                  "</atem:invoke>\n</atem:function_calls><|eot|>")
        tools = [t["function"] for t in TOOLS]
        for chunk in (1, 3, 5, len(stream)):
            with self.subTest(chunk=chunk):
                p, evs = parse(stream, tools=tools, chunk=chunk)
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "need weather")
                calls = [e for e in evs if e.kind == "tool_call"]
                self.assertEqual([(c.call.name, c.call.arguments) for c in calls], [("get_weather", {"city": "Paris", "days": 3})])
                starts = [e for e in evs if e.kind == "tool_start"]
                self.assertEqual([e.call.name for e in starts], ["get_weather"])
                args = "".join(e.text for e in evs if e.kind == "tool_args")
                self.assertEqual(__import__("json").loads(args), {"city": "Paris", "days": 3})
                self.assertFalse(p.malformed)

    def test_parser_tool_call_without_reasoning_and_plain_fallback(self):
        text = (" to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Rome</atem:parameter>\n</atem:invoke>\n"
                "</atem:function_calls><|eot|>")
        p, evs = parse(text, tools=[t["function"] for t in TOOLS])
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Rome"})])
        self.assertFalse([e for e in evs if e.kind in ("reasoning", "content") and e.text.strip()])
        # plain text with no recipient header is still the answer
        p, evs = parse("Just plain text, no header.")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Just plain text, no header.")

    def test_service_turn_ends_on_eot(self):
        gen = self.tok.encode(" to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>",
                              parse_special=True)
        svc = Service(MockEng(gen), self.tok, self.tpl, model_name="muse-glimmer-1.5-30b")
        eot = self.tok.special_tokens["<|eot|>"]
        self.assertIn(eot, svc.stop_ids)
        self.assertIn(eot, svc.eos_ids)
        m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "hi"}]}, glimmer=True)
        ids, thinking, mnew = svc.prepare(m, t, kw, 200)
        items = list(svc.run(ids, thinking, t, mnew, {}, cancel=threading.Event()))
        evs = [v for k, v in items if k == "event"]
        done = next(v for k, v in items if k == "done")
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "think")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Hello!")
        self.assertEqual(done["finish"], "stop")

    def test_service_forced_tool_prefill(self):
        body = ("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">Tokyo</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>")
        gen = self.tok.encode(body, parse_special=True)
        svc = Service(MockEng(gen), self.tok, self.tpl, model_name="muse-glimmer-1.5-30b")
        m, t, kw = openai_to_messages(
            {"messages": [{"role": "user", "content": "weather in Tokyo?"}], "tools": TOOLS,
             "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}, glimmer=True)
        ids, thinking, mnew = svc.prepare(m, t, kw, 200)
        self.assertEqual(kw.get("_prefill"), " to=get_weather<|message|>")
        items = list(svc.run(ids, thinking, t, mnew, {"_prefill": kw["_prefill"]}, cancel=threading.Event()))
        evs = [v for k, v in items if k == "event"]
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("get_weather", {"city": "Tokyo"})])


if __name__ == "__main__":
    unittest.main()
