"""Tool calls in GLM-5.x's own form (issue #5: every GLM call was "malformed") and Qwen's, streamed and whole, and a
call quoted in a code fence or inline code staying text (Strata #1058).
    python -m unittest serve.test_tools"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, OutputParser, parse_tool_call  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [
    {"name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"},
        "where": {"type": "object"}, "note": {"type": "string"}}}},
    {"name": "bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}},
]
GLM = ("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>"
       "\n<arg_value>3</arg_value>\n<arg_key>metric</arg_key>\n<arg_value>true</arg_value>\n<arg_key>where</arg_key>"
       "\n<arg_value>{\"lat\": 48.9, \"lon\": 2.35}</arg_value>\n<arg_key>note</arg_key>\n<arg_value>123</arg_value>"
       "\n</tool_call>")
GLM_ARGS = {"city": "Paris", "days": 3, "metric": True, "where": {"lat": 48.9, "lon": 2.35}, "note": "123"}
QWEN = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>"
        "\n</function>\n</tool_call>")


def run(text: str, pieces: int | None = None, tools=TOOLS) -> list:
    """The parser's events for `text` after </think>, fed whole (pieces=None) or `pieces` characters at a time."""
    p = OutputParser(thinking=True, tools=tools, stream_tools=True)
    text = "Let me look.</think>\n\n" + text
    out = []
    step = pieces or len(text)
    for i in range(0, len(text), step):
        out += p.feed(text[i:i + step])
    return out + p.finish()


def calls(events) -> list:
    return [e.call for e in events if e.kind == "tool_call"]


def content(events) -> str:
    return "".join(e.text for e in events if e.kind == "content")


class GlmCalls(unittest.TestCase):
    def test_whole(self):
        c = parse_tool_call(GLM[len("<tool_call>"):-len("</tool_call>")], TOOLS[0])
        self.assertEqual((c.name, c.arguments), ("get_weather", GLM_ARGS))

    def test_without_a_schema_and_without_arguments(self):
        c = parse_tool_call("get_weather<arg_key>days</arg_key><arg_value>3</arg_value>")
        self.assertEqual(c.arguments, {"days": 3})
        self.assertEqual(parse_tool_call("now").arguments, {})

    def test_malformed(self):
        for body in ("<arg_key>a</arg_key><arg_value>1</arg_value>", "f<arg_key>a<arg_value>1</arg_value>",
                     "f junk <b>", "<function=f><parameter=a>1</parameter><parameter=b",
                     "<function=f><parameter=a"):   # (#706: an unclosed <parameter= tag is malformed, not a crash)
            with self.assertRaises(ValueError, msg=body):
                parse_tool_call(body)

    def test_malformed_carries_the_whole_body(self):   # (#613: the log shows all of it, the message 80 characters)
        body = "f<arg_key>a<arg_value>" + "x" * 300
        with self.assertRaises(ValueError) as cm:
            parse_tool_call(body)
        self.assertEqual(cm.exception.body, body)
        self.assertLess(len(str(cm.exception)), 120)

    def test_streamed_as_whole(self):
        for pieces in (None, 1, 3, 7):
            ev = run("Checking the weather.\n\n" + GLM, pieces)
            got = calls(ev)
            self.assertEqual(len(got), 1, pieces)
            self.assertEqual((got[0].name, got[0].arguments), ("get_weather", GLM_ARGS), pieces)
            starts = [e for e in ev if e.kind == "tool_start"]
            self.assertEqual([s.call.name for s in starts], ["get_weather"], pieces)
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), GLM_ARGS, pieces)       # the pieces add up to the arguments
            self.assertEqual(starts[0].call.id, got[0].id)
            self.assertEqual(content(ev), "Checking the weather.", pieces)

    def test_a_string_value_keeps_its_newlines(self):
        body = "bash<arg_key>command</arg_key><arg_value>\nls -la\n</arg_value>"
        self.assertEqual(parse_tool_call(body, TOOLS[1]).arguments["command"], "\nls -la\n")
        for pieces in (None, 1):
            ev = run("<tool_call>" + body + "</tool_call>", pieces)
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {"command": "\nls -la\n"}, pieces)

    def test_two_calls(self):
        two = GLM + "\n<tool_call>bash<arg_key>command</arg_key><arg_value>date</arg_value></tool_call>"
        for pieces in (None, 2):
            got = calls(run(two, pieces))
            self.assertEqual([c.name for c in got], ["get_weather", "bash"], pieces)
            self.assertEqual(got[1].arguments, {"command": "date"})

    def test_qwen_form_still_works(self):
        for pieces in (None, 1, 5):
            ev = run(QWEN, pieces)
            got = calls(ev)
            self.assertEqual((got[0].name, got[0].arguments), ("get_weather", {"city": "Paris", "days": 3}), pieces)
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), {"city": "Paris", "days": 3}, pieces)


BROWSER = [{"name": "browser", "parameters": {"type": "object", "properties": {
    "action": {"type": "string"}, "targetUrl": {"type": "string"}, "timeoutMs": {"type": "integer"},
    "note": {"type": "string"}}}}]


STRUCT = [{"name": "store", "parameters": {"type": "object", "properties": {
    "data": {"type": "object"}, "action": {"type": "string"}, "count": {"type": "integer"}}}}]


class GlmLeftOutEndTag(unittest.TestCase):
    """GLM now and then leaves out a value's </arg_value> and writes the next pair straight away (GLM-5.3: 10 of
    18,002 recorded calls of an agent framework arrived as `"action": "open<arg_key>targetUrl</arg_key><arg_value>https://.."`).
    The value ends where the next pair starts, when that pair names a declared parameter the call has not given yet
    and an end tag is in fact missing - whole and streamed alike, decided in one place (glm_pairs)."""

    def both(self, body, want, tools=BROWSER, ended=True):
        self.assertEqual(parse_tool_call(body, tools[0] if tools else None).arguments, want)
        for pieces in (None, 1, 2, 3, 5, 7, 11):
            ev = run("<tool_call>" + body + ("</tool_call>" if ended else ""), pieces, tools)
            got = calls(ev)
            self.assertEqual(len(got), 1, pieces)
            if ended:
                self.assertEqual(got[0].arguments, want, pieces)
            streamed = "".join(e.text for e in ev if e.kind == "tool_args")
            self.assertEqual(json.loads(streamed), want, pieces)

    def strict(self, body, pieces):
        """The streamed arguments with the undeclared-field check on (GLM over the OpenAI API)."""
        p = OutputParser(thinking=True, tools=BROWSER, stream_tools=True, reject_tool_protocol=True)
        text = "Let me look.</think>\n\n<tool_call>" + body + "</tool_call>"
        ev = []
        step = pieces or len(text)
        for i in range(0, len(text), step):
            ev += p.feed(text[i:i + step])
        ev += p.finish()
        return json.loads("".join(e.text for e in ev if e.kind == "tool_args"))

    def test_an_undeclared_field_without_its_end_tag(self):
        """The name of an undeclared field is held until its value is known; a value that ends at an implied end
        is known when the body is complete, and holds no markup then - it is not refused for the pair after it."""
        body = ("browser<arg_key>action</arg_key><arg_value>open</arg_value><arg_key>memo</arg_key><arg_value>first try"
                "<arg_key>targetUrl</arg_key><arg_value>https://example.org/</arg_value>")
        for pieces in (None, 1, 3, 7):
            self.assertEqual(self.strict(body, pieces),
                             {"action": "open", "memo": "first try", "targetUrl": "https://example.org/"}, pieces)

    def test_an_undeclared_field_that_holds_markup_is_still_refused(self):
        """The check for serialized tool markup in an undeclared field holds for the pairs written after a wait."""
        body = ("browser<arg_key>action</arg_key><arg_value>open<arg_key>targetUrl</arg_key><arg_value>https://example.org/"
                "</arg_value><arg_key>memo</arg_key><arg_value><arg_key>x</arg_key></arg_value>")
        for pieces in (None, 1, 3, 7):
            with self.assertRaises(ValueError, msg=pieces):
                self.strict(body, pieces)

    def test_a_string_value_without_its_end_tag(self):
        self.both("browser<arg_key>action</arg_key><arg_value>open<arg_key>targetUrl</arg_key>"
                  "<arg_value>https://example.com/a?b=1</arg_value>",
                  {"action": "open", "targetUrl": "https://example.com/a?b=1"})

    def test_with_newlines_between_the_tags(self):
        self.both("browser\n<arg_key>action</arg_key>\n<arg_value>open<arg_key>targetUrl</arg_key>\n"
                  "<arg_value>https://example.com/</arg_value>\n<arg_key>note</arg_key>\n<arg_value>x</arg_value>\n",
                  {"action": "open", "targetUrl": "https://example.com/", "note": "x"})

    def test_a_number_without_its_end_tag(self):
        self.both("browser<arg_key>timeoutMs</arg_key><arg_value>5000<arg_key>action</arg_key><arg_value>open</arg_value>",
                  {"timeoutMs": 5000, "action": "open"})

    def test_two_values_in_a_row_without_end_tags(self):
        self.both("browser<arg_key>action</arg_key><arg_value>open<arg_key>timeoutMs</arg_key><arg_value>7"
                  "<arg_key>targetUrl</arg_key><arg_value>https://example.com/</arg_value>",
                  {"action": "open", "timeoutMs": 7, "targetUrl": "https://example.com/"})

    def test_an_object_without_its_end_tag(self):
        self.both('store<arg_key>data</arg_key><arg_value>{"x": [1, 2]}<arg_key>action</arg_key><arg_value>put</arg_value>',
                  {"data": {"x": [1, 2]}, "action": "put"}, STRUCT)

    def test_a_value_that_quotes_the_tags_stays_whole(self):
        # "city" is no parameter of this tool: the text is the value's, as before
        quoted = "write <arg_key>city</arg_key><arg_value>Paris and <arg_key>targetUr then stop"
        self.both("browser<arg_key>note</arg_key><arg_value>" + quoted + "</arg_value><arg_key>action</arg_key>"
                  "<arg_value>open</arg_value>", {"note": quoted, "action": "open"})

    def test_a_value_that_quotes_a_pair_of_a_parameter_already_given_stays_whole(self):
        # only a parameter the call has not given yet can start a next pair
        quoted = "the call was <arg_key>action</arg_key><arg_value>open and <arg_key>note</arg_key><arg_value>again"
        self.both("browser<arg_key>action</arg_key><arg_value>open</arg_value><arg_key>note</arg_key><arg_value>"
                  + quoted + "</arg_value>", {"action": "open", "note": quoted})
        self.both("browser<arg_key>action</arg_key><arg_value>open</arg_value><arg_key>note</arg_key><arg_value>"
                  + quoted + "</arg_value><arg_key>targetUrl</arg_key><arg_value>https://example.com/</arg_value>",
                  {"action": "open", "note": quoted, "targetUrl": "https://example.com/"})

    def test_a_value_that_quotes_a_pair_of_a_parameter_given_later_stays_whole(self):
        # read with the rule, `action` would be given twice: the value quoted a pair, the body is read as written
        quoted = "use <arg_key>action</arg_key><arg_value>click"
        self.both("browser<arg_key>note</arg_key><arg_value>" + quoted + "</arg_value><arg_key>action</arg_key>"
                  "<arg_value>open</arg_value>", {"note": quoted, "action": "open"})

    def test_no_end_tag_is_missing_so_nothing_is_implied(self):
        # as many </arg_value> as <arg_value>: the value quotes a whole pair, and the body is read as it always was
        self.both("browser<arg_key>note</arg_key><arg_value>e.g. <arg_key>targetUrl</arg_key><arg_value>u</arg_value>"
                  " and more</arg_value><arg_key>action</arg_key><arg_value>close</arg_value>",
                  {"note": "e.g. <arg_key>targetUrl</arg_key><arg_value>u", "action": "close"})

    def test_an_object_that_holds_the_tags_stays_whole(self):
        # a JSON object, array or string that is still open contains the tags as its own text
        self.both('store<arg_key>data</arg_key><arg_value>{"x":"<arg_key>action</arg_key><arg_value>open"}</arg_value>',
                  {"data": {"x": "<arg_key>action</arg_key><arg_value>open"}}, STRUCT)
        self.both('store<arg_key>data</arg_key><arg_value>{"x":"<arg_key>action</arg_key><arg_value>open"}'
                  '<arg_key>count</arg_key><arg_value>3</arg_value>',
                  {"data": {"x": "<arg_key>action</arg_key><arg_value>open"}, "count": 3}, STRUCT)

    def test_what_cannot_be_told_apart_from_the_fault(self):
        # a string that quotes, with no end tag after it, the start of a pair of a parameter the call never gives:
        # the same characters as the fault.  It is read as the fault (and the server's log says so).
        notes = []
        body = "browser<arg_key>note</arg_key><arg_value>Example: <arg_key>action</arg_key><arg_value>open</arg_value>"
        self.assertEqual(parse_tool_call(body, BROWSER[0], notes=notes).arguments, {"note": "Example: ", "action": "open"})
        self.assertEqual(len(notes), 1)
        self.assertIn("no </arg_value> after note", notes[0])
        self.both(body, {"note": "Example: ", "action": "open"})

    def test_a_cut_off_start_of_a_pair_at_the_end_is_the_values_text(self):
        for tail in ("<", "<a", "<arg_ke", "<arg_key>", "<arg_key>act", "<arg_key>action</arg_key>",
                     "<arg_key>action</arg_key><arg_val", "</t", "</tool_cal", "</arg_valu"):
            self.both("browser<arg_key>note</arg_key><arg_value>see " + tail + "</arg_value>", {"note": "see " + tail})
            if not tail.startswith("</t"):           # (the end of the call's own tag is not the value's)
                self.both("browser<arg_key>note</arg_key><arg_value>see " + tail, {"note": "see " + tail})
            self.both("browser<arg_key>note</arg_key><arg_value>see " + tail, {"note": "see " + tail}, ended=False)

    def test_the_last_value_without_its_end_tag(self):
        # (as before this change: the call's end closes the value)
        body = "browser<arg_key>action</arg_key><arg_value>open<arg_key>targetUrl</arg_key><arg_value>https://example.com/"
        self.both(body, {"action": "open", "targetUrl": "https://example.com/"})
        self.both(body, {"action": "open", "targetUrl": "https://example.com/"}, ended=False)
        self.both("browser<arg_key>timeoutMs</arg_key><arg_value>5000", {"timeoutMs": 5000})
        self.both("browser<arg_key>timeoutMs</arg_key><arg_value>5000", {"timeoutMs": 5000}, ended=False)

    def test_without_a_schema_nothing_is_implied(self):
        body = "browser<arg_key>action</arg_key><arg_value>open<arg_key>targetUrl</arg_key><arg_value>u</arg_value>"
        self.both(body, {"action": "open<arg_key>targetUrl</arg_key><arg_value>u"}, tools=[])

    def test_a_long_run_of_spaces_after_a_tag_costs_nothing(self):
        # (a pattern with optional whitespace on both sides of the name took seconds on this, one character at a time)
        import time
        quoted = "x <arg_key>" + " " * 6000 + "action</arg_key>" + " " * 6000 + "<arg_value>open"
        body = "browser<arg_key>note</arg_key><arg_value>" + quoted + "</arg_value>"
        t0 = time.time()
        self.assertEqual(parse_tool_call(body, BROWSER[0]).arguments, {"note": quoted})
        ev = run("<tool_call>" + body + "</tool_call>", 1, BROWSER)
        self.assertEqual(json.loads("".join(e.text for e in ev if e.kind == "tool_args")), {"note": quoted})
        self.assertLess(time.time() - t0, 5.0)

    def test_a_well_formed_call_is_untouched(self):
        notes = []
        body = GLM[len("<tool_call>"):-len("</tool_call>")]
        self.assertEqual(parse_tool_call(body, TOOLS[0], notes=notes).arguments, GLM_ARGS)
        self.assertEqual(notes, [])
        self.both(body, GLM_ARGS, TOOLS)


class QuotedCalls(unittest.TestCase):
    """A call quoted in the answer's code fence or inline code is text; at the top level it is a call."""

    def test_in_a_fence(self):
        for fence in ("```", "~~~", "```xml"):
            text = f"The format looks like this:\n\n{fence}\n" + GLM + "\n" + fence[:3] + "\n\nThat's all."
            for pieces in (None, 1, 4):
                ev = run(text, pieces)
                self.assertEqual(calls(ev), [], (fence, pieces))
                self.assertIn("<tool_call>get_weather", content(ev))
                self.assertTrue(content(ev).endswith("That's all."), (fence, pieces))

    def test_in_inline_code(self):
        text = "Write `<tool_call>bash<arg_key>command</arg_key><arg_value>rm -rf build</arg_value></tool_call>` to run it."
        for pieces in (None, 1, 3):
            ev = run(text, pieces)
            self.assertEqual(calls(ev), [], pieces)
            self.assertEqual(content(ev), text, pieces)

    def test_after_a_closed_fence_and_mid_sentence(self):
        text = "Example:\n```\n<tool_call>x</tool_call>\n```\nNow for real. " + GLM
        for pieces in (None, 1):
            got = calls(run(text, pieces))
            self.assertEqual([c.name for c in got], ["get_weather"], pieces)


class HttpToolCalls(unittest.TestCase):
    """Through the server: a GLM call reaches an OpenAI and an Anthropic client as a tool call."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "Let me look.</think>\n\n" + GLM, max_context=8192), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            return resp.status, json.loads(resp.read())

    def test_openai(self):
        tools = [{"type": "function", "function": t} for t in TOOLS]
        code, b = self.post("/v1/chat/completions", {"model": "m", "tools": tools,
                                                      "messages": [{"role": "user", "content": "weather?"}]})
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls")
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("get_weather", GLM_ARGS))

    def test_anthropic(self):
        tools = [{"name": t["name"], "input_schema": t["parameters"]} for t in TOOLS]
        code, b = self.post("/v1/messages", {"model": "m", "max_tokens": 4000, "tools": tools,
                                             "messages": [{"role": "user", "content": "weather?"}]})
        self.assertEqual(code, 200, b)
        use = [c for c in b["content"] if c["type"] == "tool_use"]
        self.assertEqual((use[0]["name"], use[0]["input"]), ("get_weather", GLM_ARGS))
        self.assertEqual(b["stop_reason"], "tool_use")


class ClientStops(unittest.TestCase):
    """The client's stop strings (OpenAI "stop", Anthropic "stop_sequences") end the answer - not the reasoning - and
    tool_choice "none" offers no tools; an empty assistant turn is not rendered (from Strata 0.1.40)."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "Thinking: END is a word.</think>\n\nHello there END and more", max_context=8192)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.tok = tok

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    post = HttpToolCalls.post

    def test_openai_stop(self):
        msgs = [{"role": "user", "content": "hi"}]
        for stop in ("END", ["nope", "END"]):
            code, b = self.post("/v1/chat/completions", {"model": "m", "messages": msgs, "stop": stop})
            self.assertEqual(code, 200, b)
            self.assertEqual(b["choices"][0]["message"]["content"].strip(), "Hello there")
            self.assertEqual(b["choices"][0]["finish_reason"], "stop")
            self.assertIn("END is a word", b["choices"][0]["message"].get("reasoning_content", ""))  # not cut there

    def test_openai_stop_streamed(self):
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(
            {"model": "m", "stream": True, "stop": ["END"], "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=30) as resp:
            body = resp.read().decode()
        text = "".join((json.loads(line[6:])["choices"][0]["delta"].get("content") or "")
                       for line in body.splitlines() if line.startswith("data: {"))
        self.assertEqual(text.strip(), "Hello there")
        self.assertNotIn("EN", text.replace("Hello there", ""))

    def test_anthropic_stop_sequence(self):
        code, b = self.post("/v1/messages", {"model": "m", "max_tokens": 200, "stop_sequences": ["END"],
                                             "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200, b)
        self.assertEqual((b["stop_reason"], b["stop_sequence"]), ("stop_sequence", "END"))
        self.assertEqual("".join(c.get("text", "") for c in b["content"] if c["type"] == "text").strip(), "Hello there")
        code, b = self.post("/v1/messages", {"model": "m", "max_tokens": 200,
                                             "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((b["stop_reason"], b["stop_sequence"]), ("end_turn", None))

    def test_tool_choice_none(self):
        tools = [{"type": "function", "function": TOOLS[0]}]
        self.post("/v1/chat/completions", {"model": "m", "tools": tools, "tool_choice": "none",
                                           "messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn("get_weather", self.tok.decode(self.engine.last_prompt))
        self.post("/v1/chat/completions", {"model": "m", "tools": tools, "messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("get_weather", self.tok.decode(self.engine.last_prompt))

    def test_empty_assistant_turns_are_dropped(self):
        from serve.frontend import openai_to_messages
        msgs, _, _ = openai_to_messages({"messages": [{"role": "user", "content": "a"},
                                                      {"role": "assistant", "content": ""},
                                                      {"role": "user", "content": "b"}]})
        self.assertEqual([m["role"] for m in msgs], ["user", "user"])

    def test_held_stop_prefix_before_a_quoted_marker_is_not_dropped(self):
        # the client stop "User:" holds back its prefix "Use"; a model stop marker inside a code fence is quoted
        # (not the turn's end) - the quoted branch cleared the held tail instead of releasing it before the
        # marker's text, so "Use" vanished from the stream.
        import threading
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "```\nUse<|endoftext|>tail", max_context=8192), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        out = "".join(v.text for k, v in svc.run(tok.encode("hi"), False, None, 30, {"stop": ["User:"]},
                                                 threading.Event()) if k == "event" and v.kind == "content")
        self.assertEqual(out, "```\nUse<|endoftext|>tail")


class JsonMode(unittest.TestCase):
    """response_format json_object: the JSON alone, out of a code fence or the prose around it (Strata #762)."""

    def test_extraction(self):
        from serve.server import json_from_text
        cases = [('{"a": 1}', '{"a": 1}'), ('Sure:\n```json\n{"a": [1, 2]}\n```\nDone.', '{"a": [1, 2]}'),
                 ('Here it is: {"ok": true, "n": {"x": "}"}} - enjoy', '{"ok": true, "n": {"x": "}"}}'),
                 ('[1, 2, 3]', '[1, 2, 3]'), ('no json here', 'no json here')]
        for given, want in cases:
            self.assertEqual(json_from_text(given), want, given)
        # a long run of stray brackets stays bounded (used to scan the rest for each: 8 KB took 1.3 s)
        import time
        bad = "[" * 8000
        t0 = time.perf_counter()
        self.assertEqual(json_from_text(bad), bad)
        self.assertLess(time.perf_counter() - t0, 0.2)
        # a long answer with a few stray brackets before the real JSON still extracts that JSON (a budget that
        # shrank with len(text) used to stop after the first brackets and return the whole text)
        prose = "[note] " + "x" * 100000 + " [a] [b] [c] {\"ok\": 1} " + "x" * 100000
        self.assertEqual(json_from_text(prose), '{"ok": 1}')
        # nested past the JSON reader's depth: left as written (from 114; no RecursionError escapes)
        deep = "[" * 10000 + "]" * 10000
        self.assertEqual(json_from_text(deep), deep)
        self.assertEqual(json_from_text("Sure: " + deep + " done"), "Sure: " + deep + " done")

    def test_over_http(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, '</think>\n\nSure! ```json\n{"city": "Paris"}\n```', max_context=8192), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        code, b = HttpToolCalls.post(self, "/v1/chat/completions", {
            "model": "m", "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "json"}]})
        self.assertEqual(json.loads(b["choices"][0]["message"]["content"]), {"city": "Paris"})

    SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
              "additionalProperties": False}
    MESSAGES = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Where?"}]

    def prompt_for(self, body, template="serve/chat_template.jinja"):
        """What the engine is given for a chat request, and the server's own count of that prompt (/api/tokens)."""
        tok = ByteTokenizer()
        engine = MockEngine(tok, '</think>\n\n{"city": "Paris"}', max_context=8192)
        svc = Service(engine, tok, ChatTemplate(ROOT / template))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        code, b = HttpToolCalls.post(self, "/v1/chat/completions", {"model": "m", **body})
        self.assertEqual(code, 200, b)
        self.assertEqual(json.loads(b["choices"][0]["message"]["content"]), {"city": "Paris"})
        return tok.decode(engine.last_prompt), svc.count_tokens(body)["tokens"], len(engine.last_prompt)

    def test_schema_reaches_the_model(self):
        """A json_schema request: the model is told the schema, at the end of the leading system message - the
        client's system prompt stays one, ahead of it - and the prompt's count includes it."""
        rf = {"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": self.SCHEMA}}
        for template, user in (("serve/chat_template.jinja", "<|im_start|>user"), ("tools/ds4/chat_template.jinja",
                                                                                    "<｜User｜>")):
            with self.subTest(template=template):
                prompt, counted, given = self.prompt_for({"messages": self.MESSAGES, "response_format": rf}, template)
                self.assertLess(prompt.index("You are terse."), prompt.index(json.dumps(self.SCHEMA)))
                self.assertLess(prompt.index(json.dumps(self.SCHEMA)), prompt.index(user))
                self.assertEqual(prompt.count(user), 1)
                self.assertEqual(counted, given)

    def test_json_object_and_no_format(self):
        """json_object: a plain JSON note, or the schema when one comes as llama.cpp sends it (response_format.schema,
        and no system message to add to); a request without a JSON format: the prompt as before."""
        prompt, _, _ = self.prompt_for({"messages": self.MESSAGES, "response_format": {"type": "json_object"}})
        self.assertIn("Return only a valid JSON object", prompt)
        prompt, _, _ = self.prompt_for({"messages": self.MESSAGES[1:],
                                        "response_format": {"type": "json_object", "schema": self.SCHEMA}})
        self.assertIn("<|im_start|>system\n", prompt)
        self.assertIn(json.dumps(self.SCHEMA), prompt)
        for rf in (None, {"type": "text"}):
            body = {"messages": self.MESSAGES, **({"response_format": rf} if rf else {})}
            prompt, _, _ = self.prompt_for(body)
            self.assertNotIn("Return only", prompt)


class ConditionalThinkingTools(unittest.TestCase):
    """A RED-SNOW-style template must open the block the server's parser expects by default."""

    TEMPLATE = ("{% if tools %}<tools>{% for tool in tools %}{{ tool.name }}{% endfor %}</tools>{% endif %}"
                "<|assistant|>{% if enable_thinking is defined and enable_thinking %}<think>{% endif %}"
                "{# <arg_key> #}")
    TOOL = {"name": "add_numbers", "description": "Add two integers", "parameters": {"type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}
    CALL = ("<tool_call>add_numbers<arg_key>a</arg_key><arg_value>137</arg_value>"
            "<arg_key>b</arg_key><arg_value>268</arg_value></tool_call>")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name) / "chat_template.jinja"
        path.write_text(self.TEMPLATE, encoding="utf-8")
        self.template = ChatTemplate(path)

    def server(self, script):
        tok = ByteTokenizer()
        engine = MockEngine(tok, script, max_context=8192)
        svc = Service(engine, tok, self.template, model_name="red-snow")
        svc.default_effort = "max"
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return engine, tok

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())

    def test_auto_max_opens_thinking_and_parses_tool_call(self):
        engine, tok = self.server("I should use the function.</think>\n\n" + self.CALL)
        body = self.post({"model": "red-snow", "reasoning_effort": "max", "tools": [
            {"type": "function", "function": self.TOOL}], "tool_choice": "auto",
            "messages": [{"role": "user", "content": "Use add_numbers for 137+268."}]})
        prompt = tok.decode(engine.last_prompt)
        self.assertIn("<tools>add_numbers</tools>", prompt)
        self.assertTrue(prompt.endswith("<|assistant|><think>"))
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        fn = body["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("add_numbers", {"a": 137, "b": 268}))

    def test_required_call_keeps_thinking_off(self):
        engine, tok = self.server(self.CALL[len("<tool_call>"):])
        body = self.post({"model": "red-snow", "reasoning_effort": "max", "tools": [
            {"type": "function", "function": self.TOOL}], "tool_choice": "required",
            "messages": [{"role": "user", "content": "Use add_numbers for 137+268."}]})
        prompt = tok.decode(engine.last_prompt)
        self.assertTrue(prompt.endswith("<|assistant|><tool_call>"))
        self.assertNotIn("<think>", prompt[-40:])
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        fn = body["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("add_numbers", {"a": 137, "b": 268}))


class ForcedToolCalls(unittest.TestCase):
    """tool_choice "required" / a named function (Anthropic "any" / "tool"): the answer starts with the call - the
    prompt ends with its opening, thinking off - and the model's continuation is the call (from Strata #790)."""

    BODY = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"

    def server(self, script):
        tok = ByteTokenizer()
        engine = MockEngine(tok, script, max_context=8192)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        return engine, tok

    post = HttpToolCalls.post

    def test_named(self):
        engine, tok = self.server(self.BODY)
        tools = [{"type": "function", "function": TOOLS[0]}]
        code, b = self.post("/v1/chat/completions", {"model": "m", "tools": tools, "messages": [
            {"role": "user", "content": "hi"}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        self.assertEqual(code, 200, b)
        self.assertTrue(tok.decode(engine.last_prompt).endswith("<tool_call>\n<function=get_weather>\n"))
        fn = b["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((fn["name"], json.loads(fn["arguments"])), ("get_weather", {"city": "Paris"}))

    def test_required_and_anthropic_any(self):
        engine, tok = self.server("<function=get_weather>\n" + self.BODY)
        tools = [{"type": "function", "function": TOOLS[0]}]
        code, b = self.post("/v1/chat/completions", {"model": "m", "tools": tools, "tool_choice": "required",
                                                      "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(b["choices"][0]["finish_reason"], "tool_calls", b)
        self.assertTrue(tok.decode(engine.last_prompt).endswith("<tool_call>\n"))
        atools = [{"name": "get_weather", "input_schema": TOOLS[0]["parameters"]}]
        code, b = self.post("/v1/messages", {"model": "m", "max_tokens": 300, "tools": atools,
                                             "tool_choice": {"type": "any"},
                                             "messages": [{"role": "user", "content": "hi"}]})
        use = [c for c in b["content"] if c["type"] == "tool_use"]
        self.assertEqual((b["stop_reason"], use[0]["name"], use[0]["input"]), ("tool_use", "get_weather", {"city": "Paris"}))

    def test_auto_adds_nothing(self):
        engine, tok = self.server("</think>\n\nhello")
        tools = [{"type": "function", "function": TOOLS[0]}]
        self.post("/v1/chat/completions", {"model": "m", "tools": tools, "tool_choice": "auto",
                                           "messages": [{"role": "user", "content": "hi"}]})
        self.assertFalse(tok.decode(engine.last_prompt).rstrip().endswith("<tool_call>"))


class CallEndRescan(unittest.TestCase):
    """In call state the parser searched for </tool_call> from offset 0 on every delta while the
    body accumulated - O(body) per token on a large file-write argument.  The search now resumes where
    the last one stopped (less a possible partial tag); every split of the same text must parse the same."""

    BODY = ("<tool_call>bash\n<arg_key>command</arg_key>\n<arg_value>"
            + "echo line </tool_cal and </tool_callx and </tool_call\n" * 60
            + "</arg_value>\n</tool_call>done")

    def shape(self, events):
        return (content(events),
                [(c.name, c.arguments) for c in calls(events)],
                "".join(e.text for e in events if e.kind == "tool_args"))

    def test_every_split_agrees_with_whole(self):
        whole = self.shape(run(self.BODY))
        self.assertEqual(len(whole[1]), 1)
        self.assertTrue(whole[1][0][1]["command"].startswith("echo line"))
        for pieces in (1, 2, 3, 5, 11, 64):
            self.assertEqual(self.shape(run(self.BODY, pieces=pieces)), whole, f"pieces={pieces}")

    def test_search_resume_advances_with_the_body(self):
        p = OutputParser(thinking=True, tools=TOOLS, stream_tools=True)
        p.feed("think</think>\n\n<tool_call>bash\n<arg_key>command</arg_key>\n<arg_value>")
        p.feed("x" * 5000)
        self.assertGreater(p._call_resume, 4000)
        p.feed("</arg_value>\n</tool_cal")          # a partial end tag: not a close, and not skipped either
        self.assertEqual(p.state, "call")
        out = p.feed("l>")
        self.assertEqual([e.kind for e in out].count("tool_call"), 1)


class NemoChonkMalformedSibling(unittest.TestCase):
    """Issue #2290: one malformed [TOOL_CALLS] entry must not drop valid sibling calls to plain text."""

    def test_malformed_call_does_not_swallow_valid_siblings(self):
        text = (
            "Checking workspace."
            '[TOOL_CALLS]run_commands[ARGS]{"commands": ["pwd", "description": "bad"]}'
            '[TOOL_CALLS]read_files[ARGS]{"files": [{"path": "a.py"}]}'
            '[TOOL_CALLS]run_commands[ARGS]{"commands": ["ls"]}'
        )
        for chunk in (1, 5, len(text)):
            with self.subTest(chunk=chunk):
                p = OutputParser(thinking=False, nemochonk=True, stream_tools=True)
                evs = []
                for i in range(0, len(text), chunk):
                    evs.extend(p.feed(text[i:i + chunk]))
                evs.extend(p.finish())
                self.assertEqual(
                    [(c.name, c.arguments) for c in calls(evs)],
                    [("read_files", {"files": [{"path": "a.py"}]}), ("run_commands", {"commands": ["ls"]})],
                )
                self.assertIn("Checking workspace.", content(evs))
                self.assertNotIn("read_files", content(evs))


if __name__ == "__main__":
    unittest.main()
