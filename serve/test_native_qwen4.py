"""Native Qwen4 chat protocol; the offline BPE excerpt is from unsloth's pinned Q6_K_XL GGUF."""
import json
import threading
import unittest
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from serve import loop_guard
from serve.frontend import ChatTemplate, OutputParser, anthropic_to_messages
from serve.qwen4_encoding import Qwen4ChatEncoder, parse_assistant_response_ids
from serve.responses import response_events
from serve.server import (MockEngine, Service, anthropic_collect, anthropic_events, openai_chunks, openai_collect,
                          run_with_mcp, serve)
from tools.strata_tokenizer import Tokenizer


class Qwen4Chat(unittest.TestCase):
    def setUp(self):
        fixture = json.loads((Path(__file__).parent / "fixtures/qwen4_bpe_excerpt.json").read_text())
        self.vocab = fixture["vocab"]
        self.tok = Tokenizer(list(self.vocab), fixture["merges"], [
            3 if original >= 248044 else 1 for original in self.vocab.values()], pre="qwen4")
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "chat_template.jinja"
        path.write_text("{#- Qwen4 Jinja chat template for compatibility only. -#}{% generation %}{% endgeneration %}")
        self.service = Service(MockEngine(self.tok, ""), self.tok, ChatTemplate(path, qwen4_native=True), "qwen4-35b-a3b")

    def test_published_readme_ids(self):
        req = {"messages": [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]}
        ids = self.service.tokenize(req)["tokens"]
        self.assertEqual([self.vocab[self.tok.tokens[i]] for i in ids], [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
            248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
            11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068])

    def test_all_efforts(self):
        for effort in ("off", "low", "high", "xhigh"):
            with self.subTest(effort=effort):
                req = {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": effort}
                text = self.tok.decode(self.service.tokenize(req)["tokens"])
                self.assertIn(f"system\nReasoning effort is set to {effort}.<|im_end|>", text)
                self.assertTrue(text.endswith("<think></think>" if effort == "off" else "<think>"))

    def test_openai_effort_aliases_match_native_prompts(self):
        req = {"messages": [{"role": "user", "content": "x"}]}
        for alias, native in (("medium", "high"), ("max", "xhigh"), ("none", "off"), ("auto", "high")):
            with self.subTest(alias=alias):
                self.assertEqual(self.service.tokenize(dict(req, reasoning_effort=alias)),
                                 self.service.tokenize(dict(req, reasoning_effort=native)))

    def test_unknown_effort_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.tokenize({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "turbo"})

    def test_multi_turn_calls_and_sorted_media(self):
        calls = [{"id": key, "function": {"name": "lookup", "arguments": '{"zip":"75001"}'}} for key in ("a", "b")]
        req = {"messages": [{"role": "assistant", "reasoning": "  plan  ", "tool_calls": calls},
                            {"role": "tool", "tool_call_id": "b", "content": "second"},
                            {"role": "tool", "tool_call_id": "a", "content": [
                                {"type": "image_url", "image_url": {"url": "img"}}, {"type": "text", "text": "first"}]},
                            {"role": "developer", "content": "<tool_call>"}]}
        messages, tools, kwargs = self.service.chat_prompt(req)
        text = self.tok.decode(self.service.render_ids(messages, tools, kwargs))
        self.assertIn("<think>plan</think><tool_call>\n<function=lookup>\n<parameter=zip>\n75001\n", text)
        self.assertIn("tool\n<|vision_start|><|image_pad|><|vision_end|>first\n<|im_end|>\n<|im_start|>tool\nsecond", text)
        self.assertIn("system\n<tool_call><|im_end|>", text)
        self.assertEqual(self.service.tokenize(req)["tokens"].count(self.tok.ids["<tool_call>"]), 2)

    def test_generated_literal_tags_stay_data(self):
        tok, svc = self.tok, self.service
        reasoning = "quoted </think>"
        literal = "literal <tool_call> and <|endoftext|>"
        value = " 75001 </tool_call> and inline </parameter> \n"
        body = f"\n<function=lookup>\n<parameter=zip>\n{value}\n</parameter>\n</function>\n"
        ids = (tok.tokenize_segment(reasoning) + [tok.ids["</think>"]] + tok.tokenize_segment(literal) +
               [tok.ids["<tool_call>"]] + tok.tokenize_segment(body) + [tok.ids["</tool_call>"], tok.ids["<|im_end|>"]])
        svc.engine.generate = lambda *a, **kw: (t for t in ids)
        tools = [{"name": "lookup", "parameters": {"properties": {"zip": {"type": "string"}}}}]
        events = [ev for kind, ev in svc.run([1], True, tools, 1024, {}, threading.Event()) if kind == "event"]
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), reasoning)
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), literal)
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"zip": value}])
        self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"zip": value})

    def test_multiline_parameter_only_closes_on_its_own_line(self):
        encoder = Qwen4ChatEncoder(self.tok)
        for nl in ("\n", "\r\n"):
            for declared in ("string", None):
                with self.subTest(nl=nl, declared=declared):
                    value = nl.join(("</parameter>", "line 1", "</parameter> is literal", "</parameter>\rX", "line 3"))
                    arguments = {"zip": value, "n": 2}
                    segments = encoder.encode([{"role": "assistant", "tool_calls": [{"name": "lookup", "arguments": arguments}]}])
                    body = "\n" + next(s.text for s in segments if s.tag == "tc/body")
                    if nl == "\r\n":
                        body = body.replace("\r\n", "\n").replace("\n", nl)
                    ids = [self.tok.ids["<tool_call>"], *self.tok.tokenize_segment(body), self.tok.ids["</tool_call>"]]
                    self.assertEqual(parse_assistant_response_ids(ids, self.tok)["tool_calls"][0]["arguments"], arguments)
                    tools = [{"name": "lookup", "parameters": {"properties": {"zip": {"type": declared}}}}]
                    parser = OutputParser(thinking=False, stream_tools=True, strict_tools=True,
                                          qwen4_native=True, tools=tools)
                    events = parser.call_control("<tool_call>")
                    for char in body:
                        events.extend(parser.feed(char))
                    events.extend(parser.call_control("</tool_call>"))
                    call, = [e for e in events if e.kind == "tool_call"]
                    self.assertTrue(call.complete)
                    self.assertEqual(call.call.arguments, arguments)
                    self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), arguments)

    def test_tool_schema_wrapper_is_literal_and_keeps_field_order(self):
        tool = {"function": {"name": "lookup", "description": "literal <think>"}, "type": "function", "strict": True}
        ids = self.service.tokenize({"messages": [{"role": "user", "content": "x"}], "tools": [tool]})["tokens"]
        self.assertIn(json.dumps(tool), self.tok.decode(ids))
        self.assertEqual(ids.count(self.tok.ids["<think>"]), 1)

    def test_anthropic_preserves_adjacent_text_boundaries(self):
        parts = [{"type": "text", "text": s} for s in ("u", "ser")]
        messages, tools, kwargs = anthropic_to_messages(
            {"messages": [{"role": "user", "content": parts}]}, **self.service.message_modes())
        expected = self.service.tokenize({"messages": [{"role": "user", "content": parts}]})["tokens"]
        self.assertEqual(self.service.render_ids(messages, tools, kwargs), expected)

    def test_loop_continuation_quotes_tags_as_data(self):
        ids, thinks = self.service._keep_suffix(None, {}, "Quote <tool_call>.")
        self.assertNotIn(self.tok.ids["<tool_call>"], ids)
        self.assertIn("Quote <tool_call>.", self.tok.decode(ids))
        self.assertTrue(thinks)

    def test_off_sampling_and_explicit_request_override(self):
        captured = []
        def generate(ids, count, sampling, *a, **kw):
            captured.append(sampling)
            yield self.tok.ids["<|im_end|>"]
        self.service.engine.generate = generate
        list(self.service.run([1], False, [], 32, {"temperature": 0.25}, threading.Event()))
        self.assertEqual((captured[0]["top_p"], captured[0]["presence_penalty"], captured[0]["temperature"]),
                         (0.8, 1.5, 0.25))

    def test_responses_reports_sampling_used_for_generation(self):
        service = self.service
        generate = Mock(wraps=service.engine.generate)
        service.engine.generate = generate
        url = self.responses_url()
        for overrides, expected in (({}, (0.7, 0.8)), ({"temperature": 0}, (0, 0.8))):
            with self.subTest(overrides=overrides):
                payload = {"input": "x", "reasoning": {"effort": "none"}, **overrides}
                request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                                 headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=10) as response:
                    reply = json.load(response)
                for values in (generate.call_args.args[2], reply):
                    self.assertEqual((values.get("temperature"), values.get("top_p")), expected)

    def responses_url(self):
        httpd = serve(self.service, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f"http://127.0.0.1:{httpd.server_port}/v1/responses"

    def script_lookup(self, body):
        self.service.engine = MockEngine(self.tok, "<tool_call>\n<function=lookup>\n" + body)
        return [{"name": "lookup", "parameters": {"properties": {"zip": {"type": "string"}}}}]

    def test_null_parameter_schema_leaves_arguments_untyped(self):
        tools = self.script_lookup("<parameter=zip>\n75001\n</parameter>\n</function>\n</tool_call>")
        tools[0]["parameters"] = None
        run = self.service.run([1], False, tools, 256, {}, threading.Event())
        call, = [ev for kind, ev in run if kind == "event" and ev.kind == "tool_call"]
        self.assertTrue(call.complete)
        self.assertEqual(call.call.arguments, {"zip": 75001})

    def run_mcp(self, tools, request):
        hub = Mock(settings={"max_rounds": 1})
        hub.routes.return_value = {}
        hub.call.return_value = {"ok": True, "text": "unused", "chars": 6, "ms": 0, "truncated": False}
        run = run_with_mcp(self.service, hub, [{"role": "user", "content": "x"}], tools, {}, [1], False,
                           256, 256, request, threading.Event(), {"lookup"})
        activity = [value for kind, value in run if kind == "mcp"]
        return hub, activity

    def test_incomplete_mcp_call_is_reported_as_skipped(self):
        tools = self.script_lookup("<parameter=zip>\n750")
        hub, activity = self.run_mcp(tools, {})
        hub.call.assert_not_called()
        self.assertEqual([item["event"] for item in activity], ["start", "result"])
        self.assertEqual(activity[1]["id"], activity[0]["id"])
        self.assertTrue(activity[1]["skipped"])

    def test_only_a_deliverable_client_call_takes_priority_over_mcp(self):
        lookup = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
        client = "<tool_call>\n<function=client_tool>\n"
        tools = [{"name": name, "parameters": {"type": "object"}} for name in ("lookup", "client_tool")]
        for complete in (False, True):
            with self.subTest(complete=complete):
                script = lookup + client + ("</function>\n</tool_call>" if complete else "")
                self.service.engine = MockEngine(self.tok, [script, "done"])
                hub, activity = self.run_mcp(tools, {})
                self.assertEqual(hub.call.call_count, int(not complete))
                self.assertEqual(self.service.engine.turns, 1 if complete else 2)
                self.assertEqual(activity[-1].get("skipped", False), complete)

    def test_explicit_stop_after_complete_mcp_call_ends_the_request(self):
        lookup = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
        for stop, suffix in (("<|im_end|>", ""), ("STOP", "STOP after")):
            with self.subTest(stop=stop):
                self.service.engine = MockEngine(self.tok, [lookup + suffix, "after"])
                hub, activity = self.run_mcp([{"name": "lookup"}], {"stop": stop})
                hub.call.assert_not_called()
                self.assertEqual(self.service.engine.turns, 1)
                self.assertTrue(activity[-1]["skipped"])

    def test_unpaired_json_surrogate_never_reaches_mcp(self):
        for value in (r'{"items":["\ud800"]}', r'{"\udfff":0}'):
            with self.subTest(value=value):
                tools = self.script_lookup(f"<parameter=zip>\n{value}\n</parameter>\n</function>\n</tool_call>")
                tools[0]["parameters"]["properties"]["zip"]["type"] = "object"
                hub, activity = self.run_mcp(tools, {})
                hub.call.assert_not_called()
                self.assertTrue(activity[-1]["skipped"])

    def test_unicode_surrogate_pair_and_literal_escape_reach_mcp(self):
        value = r'{"\ud83d\udc31":"\\ud800"}'
        tools = self.script_lookup(f"<parameter=zip>\n{value}\n</parameter>\n</function>\n</tool_call>")
        tools[0]["parameters"]["properties"]["zip"]["type"] = "object"
        hub, _ = self.run_mcp(tools, {})
        self.assertEqual(hub.call.call_args.args[1], {"zip": {"🐱": r"\ud800"}})

    def test_surrogate_error_terminates_http_responses_stream(self):
        tools = self.script_lookup('<parameter=zip>\n{"x":"\\ud800"}\n</parameter>\n</function>\n</tool_call>')
        tools[0]["parameters"]["properties"]["zip"]["type"] = "object"
        payload = {"input": "x", "tools": [dict(type="function", **tools[0])], "reasoning": {"effort": "none"},
                   "stream": True}
        req = urllib.request.Request(self.responses_url(), data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as res:
            events = [json.loads(line[6:]) for line in res if line.startswith(b"data: ")]
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertNotIn("response.function_call_arguments.done", [e["type"] for e in events])

    def test_malformed_parameter_never_executes(self):
        for body in ("<parameter=zip>75001\n</parameter>\n", "garbage\n<parameter=zip>\n75001\n</parameter>\n",
                     "<parameter=zip>\n75001\n</parameter>",
                     "<parameter=zip>75001\n</parameter>\n<parameter=other>\n1\n</parameter>\n"):
            with self.subTest(body=body):
                tools = self.script_lookup(body + "</function>\n</tool_call>")
                hub, activity = self.run_mcp(tools, {})
                hub.call.assert_not_called()
                self.assertEqual([item["event"] for item in activity], ["start", "result"])
                self.assertTrue(activity[-1]["skipped"])

    def test_non_finite_argument_never_executes(self):
        for kind, value in (("number", "NaN"), ("number", "Infinity"), ("number", "-1e999"),
                            ("object", '{"values":[0,-Infinity]}'), ("object", '{"n":NaN,"n":1}')):
            with self.subTest(value=value):
                tools = self.script_lookup(f"<parameter=zip>\n{value}\n</parameter>\n</function>\n</tool_call>")
                tools[0]["parameters"]["properties"]["zip"]["type"] = kind
                hub, activity = self.run_mcp(tools, {})
                hub.call.assert_not_called()
                self.assertTrue(activity[-1]["skipped"])

    def test_nan_spelling_in_string_remains_valid(self):
        tools = self.script_lookup("<parameter=zip>\r\nNaN\r\n</parameter>\r\n</function>\n</tool_call>")
        hub, _ = self.run_mcp(tools, {})
        self.assertEqual(hub.call.call_args.args[:2], ("lookup", {"zip": "NaN"}))

    def test_client_stop_prevents_mcp_announcement_and_execution(self):
        tools = self.script_lookup("<parameter=zip>\n75001\n</parameter>\n</function>\n</tool_call>")
        script = self.service.engine.script
        for stop in ("<tool_call>", "x<tool_call>", "<tool_call>\n<function=", "call>\n"):
            with self.subTest(stop=stop):
                self.service.engine.script = self.tok.encode("x") + script
                hub, activity = self.run_mcp(tools, {"stop": stop})
                hub.call.assert_not_called()
                self.assertEqual(activity, [])

    def test_forced_call_also_respects_client_stop(self):
        tools = self.script_lookup("")
        self.service.engine = MockEngine(self.tok, "<parameter=zip>\n75001\n</parameter>\n</function>\n</tool_call>")
        request = {"_prefill": "<tool_call>\n<function=lookup>\n", "stop": "<tool_call>"}
        hub, activity = self.run_mcp(tools, request)
        hub.call.assert_not_called()
        self.assertEqual(activity, [])

    def test_control_after_incomplete_utf8_still_opens_call(self):
        tools = self.script_lookup("</function>\n</tool_call>")
        # A leading byte without its continuation decodes to U+FFFD when the ASCII delimiter follows.
        self.service.engine.script.insert(0, next(i for i in range(len(self.tok.tokens))
                                                  if self.tok.token_bytes(i) == b"\xc3"))
        choice, = openai_collect(openai_chunks(self.service, {}, [1], False, tools, 256,
                                               threading.Event()))["choices"]
        self.assertEqual(choice["message"]["content"], "\ufffd")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "lookup")

    def test_unmatched_stop_preserves_control_tokens(self):
        tools = self.script_lookup("<parameter=zip>\n75001\n</parameter>\n</function>\n</tool_call>")
        req = {"stop": ["<tool_call>!", "</tool_call>!"]}
        reply = openai_collect(openai_chunks(self.service, req, [1], False, tools, 256, threading.Event()))
        call, = reply["choices"][0]["message"]["tool_calls"]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"zip": "75001"})

    def test_stop_spanning_end_of_turn_skips_mcp(self):
        tools = self.script_lookup("</function>\n</tool_call>")
        hub, activity = self.run_mcp(tools, {"stop": "</tool_call><|im_end|>"})
        hub.call.assert_not_called()
        self.assertEqual([item["event"] for item in activity], ["start", "result"])
        self.assertTrue(activity[-1]["skipped"])

    def test_anthropic_reports_stop_spanning_end_of_turn(self):
        tools = self.script_lookup("</function>\n</tool_call>")
        stop = "</tool_call><|im_end|>"
        reply = anthropic_collect(anthropic_events(self.service, {"stop_sequences": [stop]}, [1], False,
                                                   tools, 256, threading.Event()))
        self.assertEqual((reply["stop_reason"], reply["stop_sequence"]), ("stop_sequence", stop))
        self.assertFalse(any(b["type"] == "tool_use" for b in reply["content"]))

    def test_overlapping_stops_in_one_token(self):
        self.service.engine = MockEngine(self.tok, "before<tool_call>")
        req = {"stop": ["<tool_call>", "<tool"]}
        reply = anthropic_collect(anthropic_events(self.service, req, [1], False, [], 256, threading.Event()))
        self.assertEqual(reply["stop_sequence"], "<tool")
        self.assertEqual(reply["content"][0]["text"], "before")

    def test_responses_fails_on_bare_call_opening(self):
        tools = self.script_lookup("")
        first = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
        for prefix in ("", first):
            with self.subTest(prefix=prefix):
                self.service.engine = MockEngine(self.tok, prefix + "<tool_call>")
                run = self.service.run([1], False, tools, 256, {"_responses": True}, threading.Event())
                req = {"tools": [dict(type="function", **tools[0])]}
                events = [data for name, data in response_events(self.service.model, req, run)]
                self.assertEqual(events[-1]["type"], "response.failed")
                output = events[-1]["response"]["output"]
                self.assertEqual([(item["name"], item["status"]) for item in output],
                                 [("lookup", "completed")] if prefix else [])

    def test_unmatched_stop_preserves_loop_guard_at_end_of_turn(self):
        body = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
        tools = self.script_lookup("")
        self.service.engine = MockEngine(self.tok, [body, "ok"])
        key = ("lookup", loop_guard.args_key({}))
        request = {"stop": "</tool_call>!", "_blocked": {key: (loop_guard.ToolRepeat("lookup", 5), [1], False)}}
        hub, activity = self.run_mcp(tools, request)
        hub.call.assert_not_called()
        self.assertEqual(activity, [])
        self.assertEqual(self.service.engine.turns, 2)

    def test_chat_completions_omits_truncated_calls(self):
        partial = "<parameter=zip>\n750"
        full = "<parameter=zip>\n75001\n</parameter>\n</function>\n</tool_call>"
        for first in ("", full + "<tool_call>\n<function=lookup>\n"):
            with self.subTest(first=first):
                tools = self.script_lookup(first + partial)
                chunks = list(openai_chunks(self.service, {"stream": True}, [1], False, tools, 256, threading.Event()))
                calls = [c for chunk in chunks if chunk for c in chunk["choices"][0]["delta"].get("tool_calls", [])]
                self.assertEqual({c["index"] for c in calls}, {0} if first else set())
                choice, = openai_collect(chunks)["choices"]
                self.assertEqual(choice["finish_reason"], "tool_calls" if first else "stop")
                self.assertEqual([json.loads(c["function"]["arguments"]) for c in choice["message"].get("tool_calls", [])],
                                 [{"zip": "75001"}] if first else [])

    def test_anthropic_truncation_omits_unfinished_tool(self):
        tools = self.script_lookup("<parameter=zip>\n750")
        for prefix in ("<tool_call>\n<function=lo", "<tool_call>\n<function=lookup>\n<parameter=zip>\n750"):
            with self.subTest(prefix=prefix):
                limit = len(self.tok.encode(prefix, parse_special=True))
                events = list(anthropic_events(self.service, {}, [1], False, tools, limit, threading.Event()))
                reply = anthropic_collect(events)
                self.assertEqual(reply["stop_reason"], "max_tokens")
                self.assertFalse(any(b["type"] == "tool_use" for b in reply["content"]))
                self.assertFalse(any(e["content_block"]["type"] == "tool_use"
                                     for name, e in events if name == "content_block_start"))

    def test_anthropic_completed_tool_keeps_its_arguments(self):
        tools = self.script_lookup("<parameter=zip>\n75001\n</parameter>\n</function>\n</tool_call>")
        reply = anthropic_collect(anthropic_events(self.service, {}, [1], False, tools, 256, threading.Event()))
        self.assertEqual(reply["stop_reason"], "tool_use")
        self.assertEqual(reply["content"][0]["input"], {"zip": "75001"})
