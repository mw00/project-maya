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

    def test_plain_assistant_header_and_literal_start_never_hang(self):
        # <|start|>assistant<|message|> (without to=) enters user content cleanly.
        raw_plain = "<|start|>assistant<|message|>Hello world.<|eot|>"
        for sz in (1, 2, 5, len(raw_plain)):
            r, c, calls = collect(parse_stream(raw_plain, chunk_size=sz))
            self.assertEqual(r, "")
            self.assertEqual(c, "Hello world.", f"chunk_size={sz}")
            self.assertEqual(calls, [])

        # Literal <|start|> tokens in prose (not valid assistant headers) must never loop infinitely.
        for literal in (
            " to=user<|message|>Use <|start|>foo in templates.<|eot|>",
            " to=user<|message|><|start|>assistant invalid\nnext line<|eot|>",
            " to=user<|message|><|start|>assistant to=a b<|message|>after<|eot|>",
        ):
            for sz in (1, 3, 11, len(literal)):
                r, c, calls = collect(parse_stream(literal, chunk_size=sz))
                self.assertEqual(r, "")
                self.assertEqual(calls, [])
                self.assertIn("<|start|>", c, f"literal={literal!r} sz={sz}")

    def test_literal_close_think_in_reasoning_does_not_leak_cot(self):
        raw = (
            " to=self<|message|>The prompt mentions </think> literally; keep thinking.<|eom|>"
            "<|start|>assistant to=user<|message|>Final answer.<|eot|>"
        )
        for sz in (1, 2, 7, len(raw)):
            r, c, calls = collect(parse_stream(raw, chunk_size=sz))
            self.assertEqual(r, "The prompt mentions </think> literally; keep thinking.", f"sz={sz}")
            self.assertEqual(c, "Final answer.", f"sz={sz}")
            self.assertEqual(calls, [])

    def test_tool_arg_with_xml_closing_tags_round_trips_verbatim(self):
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {"body": {"type": "string"}}}}]
        payload = "prefix </arg_value> mid </tool_call> suffix"
        raw = (
            " to=write_file<|message|><atem:function_calls>"
            f"<atem:invoke name=\"write_file\"><atem:parameter name=\"body\">{payload}</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eot|>"
        )
        for sz in (1, 4, 19, len(raw)):
            r, c, calls = collect(parse_stream(raw, chunk_size=sz, tools=tools))
            self.assertEqual(r, "")
            self.assertEqual(c, "", f"sz={sz}")
            self.assertEqual(len(calls), 1, f"sz={sz}")
            self.assertEqual(calls[0], {"name": "write_file", "args": {"body": payload}}, f"sz={sz}")

    def test_leading_whitespace_and_eom_newline_headers(self):
        raw = (
            "  to=self<|message|>Double leading space.<|eom|>\n"
            "<|start|>assistant to=user<|message|>Clean answer.<|eot|>"
        )
        for sz in (1, 2, 5, len(raw)):
            r, c, calls = collect(parse_stream(raw, chunk_size=sz))
            self.assertEqual(r, "Double leading space.", f"sz={sz}")
            self.assertEqual(c, "Clean answer.", f"sz={sz}")
            self.assertEqual(calls, [])

    def test_atem_in_prose_without_tools_and_malformed_closed_block(self):
        # Without tools, <atem:function_calls> inside to=user stays literal prose.
        raw_prose = " to=user<|message|>Example: <atem:function_calls>hello</atem:function_calls><|eot|>"
        for sz in (1, 5, len(raw_prose)):
            r, c, calls = collect(parse_stream(raw_prose, chunk_size=sz, tools=None))
            self.assertEqual(r, "")
            self.assertEqual(calls, [])
            self.assertEqual(c, "Example: <atem:function_calls>hello</atem:function_calls>", f"sz={sz}")

        # Even with tools, a closed <atem:function_calls> without any <atem:invoke> preserves its tags verbatim.
        tools = [{"name": "calc", "parameters": {"type": "object", "properties": {}}}]
        for sz in (1, 5, len(raw_prose)):
            r, c, calls = collect(parse_stream(raw_prose, chunk_size=sz, tools=tools))
            self.assertEqual(r, "")
            self.assertEqual(calls, [])
            self.assertEqual(c, "Example: <atem:function_calls>hello</atem:function_calls>", f"sz={sz}")

    def test_response_format_json_object_without_schema_injects_note(self):
        req_obj = {
            "messages": [{"role": "user", "content": "list fruits"}],
            "response_format": {"type": "json_object"},
        }
        msgs, _, kw = openai_to_messages(req_obj, glimmer=True)
        self.assertNotIn("response_format", kw)
        self.assertTrue(any("JSON" in str(m.get("content", "")) for m in msgs))

        req_schema = {
            "messages": [{"role": "user", "content": "list fruits"}],
            "response_format": {"type": "json_object", "schema": {"type": "object"}},
        }
        _, _, kw2 = openai_to_messages(req_schema, glimmer=True)
        self.assertEqual(kw2["response_format"]["type"], "json_schema")

    def test_tool_call_followed_by_reasoning_never_leaks_cot_or_sentinel(self):
        tools = [{"name": "calc", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}]
        raw = (
            " to=calc<|message|><atem:function_calls>"
            "<atem:invoke name=\"calc\"><atem:parameter name=\"a\">7</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eom|>"
            "<|start|>assistant to=self<|message|>Secret chain of thought.<|eom|>"
            "<|start|>assistant to=user<|message|>Done.<|eot|>"
        )
        for sz in (1, 3, 7, 19, len(raw)):
            r, c, calls = collect(parse_stream(raw, chunk_size=sz, tools=tools))
            self.assertEqual(r, "Secret chain of thought.", f"sz={sz}")
            self.assertEqual(c, "Done.", f"sz={sz}")
            self.assertNotIn("\x00", c, f"sz={sz}")
            self.assertNotIn("\x00", r, f"sz={sz}")
            self.assertEqual(calls, [{"name": "calc", "args": {"a": 7}}], f"sz={sz}")

        # Two reasoning blocks in one chunk must both stay in reasoning without leaking THINK_CLOSE.
        raw2 = (
            " to=self<|message|>First.<|eom|>"
            "<|start|>assistant to=commentary<|message|>Mid.<|eom|>"
            "<|start|>assistant to=self<|message|>Second.<|eom|>"
            "<|start|>assistant to=user<|message|>End.<|eot|>"
        )
        for sz in (1, 5, len(raw2)):
            r, c, calls = collect(parse_stream(raw2, chunk_size=sz))
            self.assertEqual(r, "First.Second.", f"sz={sz}")
            self.assertEqual(c, "Mid.End.", f"sz={sz}")
            self.assertNotIn("\x00", c, f"sz={sz}")
            self.assertEqual(calls, [], f"sz={sz}")

    def test_streaming_matches_whole_with_interior_atem_close_and_eom(self):
        tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {"body": {"type": "string"}}}}]
        payload = "literal </atem:function_calls> inside param"
        raw = (
            " to=write_file<|message|><atem:function_calls>\n"
            f"<atem:invoke name=\"write_file\"><atem:parameter name=\"body\">{payload}</atem:parameter></atem:invoke>\n"
            "</atem:function_calls><|eot|>"
        )
        for sz in (1, 2, 5, 13, len(raw)):
            r, c, calls = collect(parse_stream(raw, chunk_size=sz, tools=tools))
            self.assertEqual(r, "", f"sz={sz}")
            self.assertEqual(c, "", f"sz={sz}")
            self.assertEqual(calls, [{"name": "write_file", "args": {"body": payload}}], f"sz={sz}")

        # A turn boundary <|eom|> inside an unclosed invoke must behave identically across all chunk sizes.
        raw_eom = (
            " to=write_file<|message|><atem:function_calls>"
            "<atem:invoke name=\"write_file\"><atem:parameter name=\"body\">a<|eom|>b</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eot|>"
        )
        ref = collect(parse_stream(raw_eom, chunk_size=len(raw_eom), tools=tools))
        for sz in (1, 2, 5, 17):
            self.assertEqual(collect(parse_stream(raw_eom, chunk_size=sz, tools=tools)), ref, f"sz={sz}")

    def test_no_tools_fenced_atem_truncated_header_empty_block_and_nbsp(self):
        tools = [{"name": "calc", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}]

        # Without declared tools, even to=calc<|message|><atem:function_calls>... must NOT emit a tool call.
        raw_notools = (
            " to=calc<|message|><atem:function_calls>"
            "<atem:invoke name=\"calc\"><atem:parameter name=\"a\">1</atem:parameter></atem:invoke>"
            "</atem:function_calls><|eot|>"
        )
        for sz in (1, 7, len(raw_notools)):
            r, c, calls = collect(parse_stream(raw_notools, chunk_size=sz, tools=None))
            self.assertEqual(calls, [], f"sz={sz}")
            self.assertIn("<atem:function_calls>", c, f"sz={sz}")

        # Code-fenced ATEM inside to=user stays literal text even when tools are declared.
        raw_fence = (
            " to=user<|message|>Example:\n```xml\n"
            "<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"a\">1</atem:parameter></atem:invoke></atem:function_calls>\n"
            "```\nDone.<|eot|>"
        )
        for sz in (1, 3, 11, len(raw_fence)):
            r, c, calls = collect(parse_stream(raw_fence, chunk_size=sz, tools=tools))
            self.assertEqual(calls, [], f"sz={sz}")
            self.assertIn("<atem:function_calls>", c, f"sz={sz}")
            self.assertIn("Done.", c, f"sz={sz}")

        # Truncated protocol header at max_tokens must not leak raw <|start|>assistant to=... into content.
        raw_trunc = " to=self<|message|>Thinking.<|eom|><|start|>assistant to=user"
        for sz in (1, 4, len(raw_trunc)):
            r, c, calls = collect(parse_stream(raw_trunc, chunk_size=sz))
            self.assertEqual(r, "Thinking.", f"sz={sz}")
            self.assertEqual(c, "", f"sz={sz}")
            self.assertEqual(calls, [], f"sz={sz}")

        # Empty <atem:function_calls></atem:function_calls> inside to=user is preserved and stays in text mode.
        raw_empty = " to=user<|message|>Empty: <atem:function_calls></atem:function_calls> to=bar<|message|> tail.<|eot|>"
        for sz in (1, 5, len(raw_empty)):
            r, c, calls = collect(parse_stream(raw_empty, chunk_size=sz, tools=tools))
            self.assertEqual(calls, [], f"sz={sz}")
            self.assertEqual(c, "Empty: <atem:function_calls></atem:function_calls> to=bar<|message|> tail.", f"sz={sz}")

        # Non-breaking space (\xa0) must not vanish differently depending on chunk boundaries.
        raw_nbsp = " to=calc<|message|>\xa0<atem:function_calls><atem:invoke name=\"calc\"><atem:parameter name=\"a\">2</atem:parameter></atem:invoke></atem:function_calls><|eot|>"
        ref = collect(parse_stream(raw_nbsp, chunk_size=len(raw_nbsp), tools=tools))
        for sz in (1, 2, 7):
            self.assertEqual(collect(parse_stream(raw_nbsp, chunk_size=sz, tools=tools)), ref, f"sz={sz}")


if __name__ == "__main__":
    unittest.main()
