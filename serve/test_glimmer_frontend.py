# SPDX-License-Identifier: MIT
"""serve/test_glimmer_frontend.py - Muse Glimmer 1.5 ATEM template, message prep, and streaming GlimmerRewriter."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, OutputParser, anthropic_to_messages, openai_to_messages  # noqa: E402

SAMPLE_TEMPLATE = """{%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}
    {{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort) -}}
{%- endif -%}
{{- bos_token -}}
{{- '<|start|>system<|message|>Reasoning strength: ' ~ reasoning_effort_map[reasoning_effort] ~ '.<|eot|>' -}}
{%- for m in messages -%}
  {%- if m['role'] == 'user' -%}
    {{- '<|start|>user<|message|>' ~ m['content'] ~ '<|eot|>' -}}
  {%- elif m['role'] == 'tool' -%}
    {{- '<|start|>tool ' ~ (m.get('name') or m.get('tool_call_id') or '') ~ '<|message|><tool_output>' ~ m['content'] ~ '</tool_output><|eot|>' -}}
  {%- elif m['role'] == 'assistant' -%}
    {%- generation %}
    {%- if m.get('reasoning_content') -%}
      {{- '<|start|>assistant to=self<|message|>' ~ m['reasoning_content'] ~ '<|eom|>' -}}
    {%- endif -%}
    {%- if m.get('tool_calls') -%}
      {%- for tc in m['tool_calls'] -%}
        {{- '<|start|>assistant to=' ~ tc.function.name ~ '<|message|><atem:function_calls><atem:invoke name="' ~ tc.function.name ~ '"></atem:invoke></atem:function_calls><|eot|>' -}}
      {%- endfor -%}
    {%- elif m.get('content') -%}
      {{- '<|start|>assistant to=user<|message|>' ~ m['content'] ~ '<|eot|>' -}}
    {%- endif -%}
    {%- endgeneration %}
  {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}
"""


def parse_stream(text: str, chunk_size: int = 1, tools=None):
    p = OutputParser(thinking=False, tools=tools, glimmer=True)
    events = []
    for i in range(0, len(text), chunk_size):
        events.extend(p.feed(text[i:i + chunk_size]))
    events.extend(p.finish())
    return events


def collect(events):
    reasoning = "".join(e.text for e in events if e.kind == "reasoning")
    content = "".join(e.text for e in events if e.kind == "content")
    calls = []
    for e in events:
        if e.kind == "tool_call" and e.call is not None:
            calls.append({"name": e.call.name, "args": e.call.arguments})
    return reasoning, content, calls


class GlimmerTemplateTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tpl_path = Path(self._td.name) / "chat_template.jinja"
        self.tpl_path.write_text(SAMPLE_TEMPLATE, encoding="utf-8")
        self.tpl = ChatTemplate(self.tpl_path)

    def tearDown(self):
        self._td.cleanup()

    def test_detects_glimmer_and_effort_levels(self):
        self.assertTrue(self.tpl.glimmer)
        self.assertTrue(self.tpl.keeps_thinking)
        self.assertEqual(self.tpl.thinking_levels(), ["none", "low", "medium", "high", "max"])
        self.assertEqual(self.tpl.effort_shown("low"), "low")
        self.assertEqual(self.tpl.effort_shown("max"), "max")
        self.assertEqual(self.tpl.effort_shown("none"), "none")

    def test_render_maps_effort_and_bos(self):
        p_low = self.tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="low")
        self.assertIn("<|begin_of_text|>", p_low)
        self.assertIn("Reasoning strength: 8.", p_low)
        self.assertTrue(p_low.endswith("<|start|>assistant"))

        p_max = self.tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="max")
        self.assertIn("Reasoning strength: 512.", p_max)

        # thinking off / reasoning_effort='none' must not crash Muse's Jinja validator
        p_off = self.tpl.render([{"role": "user", "content": "hi"}], enable_thinking=False)
        self.assertIn("Reasoning strength: 8.", p_off)

    def test_openai_and_anthropic_message_prep_preserves_ids_and_names(self):
        req = {
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "reasoning_content": "call weather",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": '{"temp": 72}'},
            ]
        }
        msgs, _, _ = openai_to_messages(req, glimmer=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(msgs[1]["tool_calls"][0]["function"]["arguments"], {"city": "NYC"})
        self.assertEqual(msgs[2]["tool_call_id"], "call_1")
        self.assertEqual(msgs[2]["name"], "get_weather")

        areq = {
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "check weather"},
                    {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "NYC"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "72F"},
                ]},
            ]
        }
        amsgs, _, _ = anthropic_to_messages(areq, glimmer=True)
        self.assertEqual(amsgs[1]["tool_calls"][0]["id"], "tu_1")
        self.assertEqual(amsgs[2]["role"], "tool")
        self.assertEqual(amsgs[2]["tool_call_id"], "tu_1")
        self.assertEqual(amsgs[2]["name"], "get_weather")


class GlimmerRewriterTests(unittest.TestCase):
    def test_reasoning_then_user_across_chunk_sizes(self):
        raw = (
            " to=self<|message|>Let me think.\n2+2=4.<|eom|>"
            "<|start|>assistant to=user<|message|>The answer is 4.<|eot|>"
        )
        for sz in (1, 2, 3, 7, 19, len(raw)):
            r, c, calls = collect(parse_stream(raw, chunk_size=sz))
            self.assertEqual(r, "Let me think.\n2+2=4.", f"chunk_size={sz}")
            self.assertEqual(c, "The answer is 4.", f"chunk_size={sz}")
            self.assertEqual(calls, [], f"chunk_size={sz}")

    def test_commentary_and_parallel_atem_tool_calls_with_schema_coercion(self):
        tools = [
            {
                "name": "calc",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "number"},
                        "flag": {"type": "boolean"},
                        "label": {"type": "string"},
                        "items": {"type": "array"},
                    },
                },
            },
            {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        ]
        raw = (
            " to=self<|message|>Need calc and weather.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"
            "<|start|>assistant to=calc<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"calc\">\n"
            "<atem:parameter name=\"a\">42</atem:parameter>\n"
            "<atem:parameter name=\"b\">3.5</atem:parameter>\n"
            "<atem:parameter name=\"flag\">true</atem:parameter>\n"
            "<atem:parameter name=\"label\">  keep spaces  </atem:parameter>\n"
            "<atem:parameter name=\"items\">[1, 2, 3]</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n"
            "<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Austin</atem:parameter>\n"
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>"
        )
        for sz in (1, 5, 17, len(raw)):
            r, c, calls = collect(parse_stream(raw, chunk_size=sz, tools=tools))
            self.assertEqual(r, "Need calc and weather.")
            self.assertEqual(c, "Checking now.")
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]["name"], "calc")
            self.assertEqual(calls[0]["args"], {
                "a": 42, "b": 3.5, "flag": True, "label": "  keep spaces  ", "items": [1, 2, 3]
            })
            self.assertEqual(calls[1], {"name": "get_weather", "args": {"city": "Austin"}})

    def test_malformed_atem_falls_back_safely(self):
        raw = " to=calc<|message|><atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"a\">unclosed"
        r, c, calls = collect(parse_stream(raw, chunk_size=3))
        self.assertEqual(r, "")
        self.assertEqual(calls, [])
        self.assertIn("unclosed", c)


if __name__ == "__main__":
    unittest.main()
