"""serve/test_inkling2_frontend.py - Inkling-2-Small in the frontend and the server: thinkingmachines' own chat
template detected and rendered at every level a client names (its effort_map's names, thinking off as "none"), the
messages it refuses as clients send them (a tool call's arguments as a JSON string, None content) taken, its answers
- typed segments, not tags - read into reasoning, answer and tool calls however the stream is cut, its end of turn
a stop, a required tool call opened in its own form, and pictures refused in plain words (maya-ik2 has no vision
tower yet).

    python -m unittest serve.test_inkling2_frontend

Offline, no GPU: the template is tools/ik2/chat_template.jinja, the tokenizer a small stand-in with the template's
marks as single tokens, the engine a scripted one.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import server
from serve.frontend import ChatTemplate, InklingRewriter, OutputParser, anthropic_to_messages, effort_kwargs, \
    inkling_messages, openai_to_messages
from serve.server import ByteTokenizer, Service, StrataEngine

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "ik2" / "chat_template.jinja"
PUBLIC_SHA256 = "e9cfd8e75d1272633c2e72b3cc76e99567e2bc8912b960483aed483ad35d54c7"
USER, MODEL, SYSTEM, TOOL = "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>"
THINK, TEXT, CALL, END = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|end_message|>"
EOS = "<|content_model_end_sampling|>"
EFFORT = "<|message_system|><|content_text|>Thinking effort level: "
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]
ASK = [{"role": "user", "content": "Weather in Paris?"}]
PICTURE = {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}


def public() -> ChatTemplate:
    return ChatTemplate(PUBLIC)


def call(name, args) -> str:
    """A tool call as the model writes it (and its template renders a past one)."""
    return MODEL + name + CALL + json.dumps({"name": name, "args": args}, separators=(",", ":")) + END


class InkTok(ByteTokenizer):
    """ByteTokenizer with the template's marks as one token each; its eos the end of sampling (the GGUF's)."""
    SPECIALS = ByteTokenizer.SPECIALS + [USER, MODEL, SYSTEM, TOOL, THINK, TEXT, CALL, END, EOS, "<|content_xml|>",
                                         "<|content_image|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": special_tokens[EOS]}


class Scripted:
    """Request k's answer is scripts[k] (the last one again after that), then the end of sampling.  Records every
    prompt.  Like maya-ik2: no logprobs, no logit bias, one conversation."""

    def __init__(self, tok, *scripts):
        self.tok, self.max_context, self.scripts = tok, 32768, scripts
        self.prompts, self.sampling = [], []
        self.info = {"engine": "ik2", "engine_kind": "ik2"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.sampling.append(dict(sampling or {}))
        text = self.scripts[min(len(self.prompts), len(self.scripts)) - 1]
        for t in (self.tok.encode(text, parse_special=True) + [self.tok.special_tokens[EOS]])[:max_new]:
            yield t


def service(*scripts):
    tok = InkTok()
    eng = Scripted(tok, *scripts)
    return Service(eng, tok, public()), eng, tok


def answer(svc, req):
    msgs, tools, kw = openai_to_messages(req)
    ids, thinking, max_new = svc.prepare(msgs, tools, kw, 500)
    sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
    events, done = [], None
    for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
        if kind == "event":
            events.append(x)
        elif kind == "done":
            done = x
    return {"content": "".join(e.text for e in events if e.kind == "content"),
            "reasoning": "".join(e.text for e in events if e.kind == "reasoning"),
            "calls": [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], "done": done}


class Template(unittest.TestCase):
    def test_public_copy(self):   # (line endings aside: a checkout may rewrite them)
        raw = PUBLIC.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PUBLIC_SHA256)

    def test_detected(self):
        t = public()
        self.assertTrue(t.inkling)
        self.assertFalse(t.minimax or t.deepseek or t.qwen or t.hy4 or t.glm_effort or t.glm_dsa)

    def test_other_templates_are_not(self):
        for path in ("serve/chat_template.jinja", "serve/glm5_chat_template.jinja", "tools/mm3/chat_template.jinja",
                     "serve/fixtures/hy4_flash/chat_template.jinja"):
            self.assertFalse(ChatTemplate(ROOT / path).inkling, path)

    def test_levels(self):
        # its own names reach it as they are; thinking off is its "none" (0); none named: its default, 0.9
        t = public()
        for word, num in (("none", "0"), (False, "0"), ("off", "0"), ("minimal", "0.1"), ("low", "0.2"),
                          ("medium", "0.7"), ("high", "0.9"), ("xhigh", "0.99"), ("max", "0.99"), ("auto", "0.9"),
                          (None, "0.9")):
            with self.subTest(word=word):
                out = t.render(ASK, **effort_kwargs(word))
                self.assertIn(EFFORT + num + END, out)
                self.assertFalse(t.opens_thinking(out))   # (the model opens its own segments)

    def test_render(self):
        out = public().render([{"role": "system", "content": "Be terse."}] + ASK)
        self.assertEqual(out, SYSTEM + TEXT + "Be terse." + END + EFFORT + "0.9" + END + USER + TEXT +
                         "Weather in Paris?" + END)

    def test_history_as_clients_send_it(self):
        # a past call's arguments as a JSON string (OpenAI's form) and its content None: the template refuses both
        # as given - they go in as an object and ""; the same prompt as the canonical form
        t = public()
        flat = [x["function"] for x in TOOLS]
        tc = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"days": 2, "city": "Paris"}'}}
        given = ASK + [{"role": "assistant", "content": None, "reasoning_content": "Look it up.", "tool_calls": [tc]},
                       {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'}]
        canon = json.loads(json.dumps(given))
        canon[1]["content"] = ""
        canon[1]["tool_calls"][0]["function"]["arguments"] = {"city": "Paris", "days": 2}
        out = t.render(given, tools=flat)
        self.assertEqual(out, t.template.render(messages=canon, tools=TOOLS, add_generation_prompt=True))
        self.assertIn('<|message_system|>tool_declare<|content_xml|>[{"description":"The weather of a city."', out)
        self.assertIn(MODEL + THINK + "Look it up." + END + call("get_weather", {"city": "Paris", "days": 2}) + EOS,
                      out)
        self.assertIn(TOOL + "get_weather" + TEXT + '{"temp": 21}' + END, out)

    def test_messages(self):
        got = inkling_messages([{"role": "developer", "content": "x"},
                                {"role": "assistant", "content": None, "reasoning": "r", "tool_calls": [
                                    {"function": {"name": "f", "arguments": ""}},
                                    {"function": {"name": "g", "arguments": "not json"}}]}])
        self.assertEqual(got[0], {"role": "system", "content": "x"})
        self.assertEqual((got[1]["content"], got[1]["reasoning_content"]), ("", "r"))
        self.assertEqual([c["function"]["arguments"] for c in got[1]["tool_calls"]], [{}, {"_raw": "not json"}])


class Parser(unittest.TestCase):
    OUT = {
        "think+text": (MODEL + THINK + "Let me see." + END + MODEL + TEXT + "The answer is 4." + END + EOS,
                       "Let me see.", "The answer is 4.", []),
        "text only": (MODEL + TEXT + "Hi there!" + END + EOS, "", "Hi there!", []),
        "plain": ("Just words.", "", "Just words.", []),
        "think+call": (MODEL + THINK + "Need it." + END +
                       call("get_weather", {"city": "a <b> \"c\"", "days": 3, "opts": {"x": [1, 2]}}) + EOS,
                       "Need it.", "", [("get_weather", {"city": "a <b> \"c\"", "days": 3, "opts": {"x": [1, 2]}})]),
        "text+call": (MODEL + TEXT + "Looking." + END + call("get_weather", {"city": "Rome"}) + EOS,
                      "", "Looking.", [("get_weather", {"city": "Rome"})]),
    }

    def feed(self, text, thinking, step):
        p, events = OutputParser(thinking=thinking, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 inkling=True), []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content").strip(),
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])

    def test_however_cut(self):
        for name, (text, reasoning, content, calls) in self.OUT.items():
            for thinking in (False, True):
                for step in (1, 2, 3, 7, 1000):
                    with self.subTest(name=name, thinking=thinking, step=step):
                        self.assertEqual(self.feed(text, thinking, step), (reasoning, content, calls))

    # A call streams once its name and the opening of "args" are there (see InklingRewriter), so a call that breaks after
    # that point can no longer become text: what a client has been sent stays a call, ended where the model's JSON stops
    # - the way OutputParser ends a streamed call of any model.  Before streaming these were text.
    def test_streamed_call_ends_where_its_json_stops(self):
        for body, args in (('{"name":"get_weather","args":{"city":"Paris"}} and more', {"city": "Paris"}),
                           ('{"name":"get_weather","args":{"ci', {})):
            for step in (1, 5, 1000):
                with self.subTest(body=body, step=step):
                    self.assertEqual(self.feed(MODEL + "get_weather" + CALL + body + END, False, step),
                                     ("", "", [("get_weather", args)]))
        # cut off by the end of the answer (max_tokens): a streaming client has the call's pieces - its JSON closed by
        # OutputParser.finish as for any model (that final event carries no parsed arguments: OutputParser's own way)
        for step in (1, 5, 1000):
            p, events = OutputParser(thinking=False, stream_tools=True, inkling=True), []
            text = MODEL + "get_weather" + CALL + '{"name":"get_weather","args":{"city":"Pa'
            for i in range(0, len(text), step):
                events += p.feed(text[i:i + step])
            events += p.finish()
            self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"city": "Pa"})
            self.assertEqual([e.call.name for e in events if e.kind == "tool_call"], ["get_weather"])

    def test_unfinished_call_is_left_open(self):
        # the answer cut off inside a streamed call (max_tokens): the rewriter leaves it open, OutputParser.finish ends it
        r = InklingRewriter(thinking=False)
        out = r.feed(MODEL + "get_weather" + CALL + '{"name":"get_weather","args":{"ci') + r.finish()
        self.assertEqual(out, "<tool_call>get_weather")

    def test_other_shapes_as_before(self):
        # a body the stream does not start on goes out whole at its end, as before streaming: a call where it is JSON,
        # its text where it is not (here the comma before "args" left out, or no JSON at all)
        for body in ('{"name":"get_weather"args":{"city":"Paris"}}', 'not json at all', '{"name":"get_wea'):
            with self.subTest(body=body):
                r = InklingRewriter(thinking=False)
                out = r.feed(MODEL + "get_weather" + CALL + body + END) + r.finish()
                self.assertEqual(out, body)
                self.assertEqual(r.streamed_calls, 0)
        r = InklingRewriter(thinking=False)
        out = r.feed(MODEL + "get_weather" + CALL + '{"args":{"city":"Rome"},"name":"get_weather"}' + END) + r.finish()
        self.assertEqual(out, "<tool_call>get_weather<arg_key>city</arg_key><arg_value>\"Rome\"</arg_value></tool_call>")


class Streaming(unittest.TestCase):
    """A call goes out as it is written: tool_start and tool_args pieces long before its end, the pieces one JSON object
    equal to the call's arguments, the same call however the output is cut."""

    BODIES = (
        {},
        {"city": "Paris"},
        {"city": "a <b> \"c\" </arg_value></tool_call> <|x|>?", "days": -3, "x": 1.5e3, "t": True, "n": None},
        {"path": "C:\\dir\\f.txt", "content": "line1\nline2\t\u00e9\u2603 \U0001f600 \\\" end"},
        {"opts": {"x": [1, 2, {"y": "<z>"}], "s": "}{][,"}, "list": ["a", "b<", {}], "e": ""},
        {"k\u00e9y \"q\"": "v", "<tag>": "<tag>"},
    )

    @staticmethod
    def run_out(text, step):
        p, events, first = OutputParser(thinking=True, stream_tools=True, inkling=True), [], None
        for i in range(0, len(text), step):
            got = p.feed(text[i:i + step])
            if first is None and any(e.kind in ("tool_start", "tool_args") for e in got):
                first = i + step
            events += got
        events += p.finish()
        return events, first

    def check(self, body_text, args, step):
        text = MODEL + THINK + "Plan." + END + MODEL + "write" + CALL + body_text + END + EOS
        events, first = self.run_out(text, step)
        calls = [e for e in events if e.kind == "tool_call"]
        self.assertEqual([(c.call.name, c.call.arguments) for c in calls], [("write", args)])
        pieces = "".join(e.text for e in events if e.kind == "tool_args")
        # (a call with no arguments has no pieces: it goes out as its one final event, as it always did)
        self.assertEqual(sum(e.kind == "tool_start" for e in events), 1 if args else 0)
        if args:
            self.assertEqual(json.loads(pieces), args)
        return text, first

    def test_bodies_however_cut(self):
        for args in self.BODIES:
            for body_text in (json.dumps({"name": "write", "args": args}),
                              json.dumps({"name": "write", "args": args}, ensure_ascii=False, indent=2)):
                for step in (1, 2, 3, 5, 13, 1000):
                    with self.subTest(body=body_text[:60], step=step):
                        self.check(body_text, args, step)

    def test_a_long_write_streams(self):
        content = "<html>\n" + "\n".join(f'<p class="x">line {i} \u00e9 "q" \\ </p>' for i in range(2000)) + "\n</html>"
        args = {"path": "pelican.html", "content": content}
        text, first = self.check(json.dumps({"name": "write", "args": args}), args, 7)
        self.assertLess(first, len(text) // 20)        # the first pieces within the first 5% of the output


class Serving(unittest.TestCase):
    def test_stop(self):
        svc, _, tok = service("x")
        self.assertIn(tok.special_tokens[EOS], svc.stop_ids)
        self.assertEqual(svc.eos_ids, {tok.special_tokens[EOS]})

    def test_thinking_and_answer(self):
        svc, eng, tok = service(MODEL + THINK + "Thinking." + END + MODEL + TEXT + "Hello." + END)
        got = answer(svc, {"messages": ASK})
        self.assertEqual((got["reasoning"], got["content"], got["calls"]), ("Thinking.", "Hello.", []))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(USER + TEXT + "Weather in Paris?" + END))

    def test_effort(self):
        svc, eng, tok = service(MODEL + TEXT + "Hello." + END)
        answer(svc, {"messages": ASK, "reasoning_effort": "none"})
        answer(svc, {"messages": ASK, "reasoning_effort": "low"})
        svc.default_effort = "xhigh"
        answer(svc, {"messages": ASK})
        said = [tok.decode(p) for p in eng.prompts]
        for text, num in zip(said, ("0", "0.2", "0.99")):
            self.assertIn(EFFORT + num + END, text)

    def test_tool_call(self):
        svc, _, _ = service(MODEL + THINK + "Look it up." + END + call("get_weather", {"city": "Paris", "days": 2}))
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris", "days": 2})])
        self.assertEqual(got["reasoning"], "Look it up.")

    def test_required_call_opens_in_its_own_form(self):
        svc, eng, tok = service('{"name":"get_weather","args":{"city":"Rome"}}' + END)
        got = answer(svc, {"messages": ASK, "tools": TOOLS,
                           "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        want = tok.encode(MODEL + "get_weather" + CALL, parse_special=True)
        self.assertEqual(eng.prompts[0][-len(want):], want)
        self.assertIn(EFFORT + "0" + END, tok.decode(eng.prompts[0]))   # (thinking off for a required call)
        self.assertEqual(got["calls"], [("get_weather", {"city": "Rome"})])

    def test_any_required_call_opens_with_a_tools_name(self):
        # tool_choice "required" names no tool, and Inkling's call opens with the tool's name: the prompt can open the
        # model's message only.  Where the engine reads starts=, the message must go on with one of the tools' names and
        # the call's segment (the model's pick among them), not with words
        svc, eng, tok = service("get_weather" + CALL + '{"name":"get_weather","args":{"city":"Rome"}}' + END)
        eng.info["starts"] = 1
        tools = TOOLS + [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]
        msgs, tools, kw = openai_to_messages({"messages": ASK, "tools": tools, "tool_choice": "required"})
        ids, _, _ = svc.prepare(msgs, tools, kw, 500)
        self.assertEqual(tok.decode(ids[-1:]), MODEL)
        seg = tok.special_tokens[CALL]
        self.assertEqual(sorted(kw["_starts"]),
                         sorted([tok.encode("get_weather") + [seg], tok.encode("get_time") + [seg]]))
        self.assertIn(EFFORT + "0" + END, tok.decode(ids))   # (thinking off, as for a named call)

    def test_openings_only_where_needed_and_read(self):
        for choice, info in (("required", {}),                                       # (an engine without it)
                             ({"type": "function", "function": {"name": "get_weather"}}, {"starts": 1}),
                             ("auto", {"starts": 1})):
            svc, eng, _ = service("x")
            eng.info.update(info)
            msgs, tools, kw = openai_to_messages({"messages": ASK, "tools": TOOLS, "tool_choice": choice})
            svc.prepare(msgs, tools, kw, 500)
            self.assertIsNone(kw["_starts"], choice)

    def test_openings_go_to_the_engine_for_the_answers_start(self):
        self.assertIn("starts=3,7;9", StrataEngine.sampling_keys({"_starts": [[3, 7], [9]]}).split())
        self.assertIn("starts=3", StrataEngine.sampling_keys({"_starts": [[3]], "temperature": 0}).split())
        self.assertNotIn("starts", StrataEngine.sampling_keys({"_starts": None, "temperature": 0.7}))
        # a later call for the same answer goes on after what was written: cut inside the opening, with what the
        # sequences it matches have left; once one is whole (or none matches), freely
        self.assertEqual(server.openings_left([[1, 2, 3], [1, 4], [5]], [1]), [[2, 3], [4]])
        self.assertEqual(server.openings_left([[1, 2, 3], [1, 4], [5]], [1, 2]), [[3]])
        self.assertIsNone(server.openings_left([[1, 2, 3], [1, 4]], [1, 4, 9]))
        self.assertIsNone(server.openings_left([[1, 2, 3]], [7]))
        # (through _sliced: the thinking budget's close at a sentence's end stops the first call after "Hi.", the
        # next goes on - the opening was written whole)
        svc, eng, tok = service("Hi. There.")
        hi = tok.encode("Hi.")
        smp = {"_starts": [hi, [2]], "_think_soft": 1, "_think_end": tok.special_tokens[END]}
        list(svc._sliced(tok.encode("Q"), 50, smp, threading.Event(), None, [True, True], {}))
        self.assertEqual([x.get("_starts") for x in eng.sampling], [[hi, [2]], None])

    def test_pictures_are_refused_in_plain_words(self):
        svc, eng, _ = service("x")
        msgs, tools, kw = openai_to_messages({"messages": [PICTURE]})
        with self.assertRaises(ValueError) as e:
            svc.prepare(msgs, tools, kw, 100)
        self.assertIn("on maya-ik2 reads text only without the image encoder", str(e.exception))
        self.assertEqual(eng.prompts, [])

    def test_logprobs_and_bias_are_refused(self):   # (an engine whose INFO names neither)
        svc, _, _ = service("x")
        with self.assertRaises(ValueError):
            svc.check_request({"messages": ASK, "logprobs": True})
        with self.assertRaises(ValueError):
            svc.check_request({"messages": ASK, "logit_bias": {"65": 5}})


class PicTok(InkTok):
    """InkTok with the picture's placeholder as one token (the GGUF's)."""
    SPECIALS = InkTok.SPECIALS + ["<|unused_200054|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": special_tokens[EOS]}


class PicturesThinkingOff(unittest.TestCase):
    """Thinking off with a picture (v1.1.85 pre-release check): at that level the model still reasons first, and with
    the prompt opening its text segment it wrote that reasoning as the answer ("The user is asking ... I should answer
    directly.The word written is ...").  The prompt now opens its thinking segment, and the reasoning stays out of the
    answer.  Text requests, and pictures with thinking on, are as before."""

    PIC_FIRST = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                                             {"type": "text", "text": "What word is written?"}]}

    def service(self, script, small=True):
        tok = PicTok()
        eng = Scripted(tok, script)
        svc = Service(eng, tok, public())
        if small:
            svc.ik2_hidden_think = True                   # (main(): Inkling 2 Small's config)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        class Vision:
            dir, owed = Path(tmp.name), False

            def active(self):
                return contextlib.nullcontext()

            def encode(self, source):
                path = self.dir / "pic.sve"
                path.write_bytes(b"rows")
                return path, 3

        svc.vision = Vision()
        svc.ensure_engine = lambda *a, **k: None
        svc.engine_for = lambda *a, **k: None
        return svc, eng, tok

    def test_reasoning_stays_out_of_the_answer(self):
        script = "The user is asking what word is written. I should answer directly." + END + MODEL + TEXT + \
            "The word is SATURN." + END
        for off in ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}):
            for pic in (self.PIC_FIRST, PICTURE):
                with self.subTest(off=off, picture_first=pic is self.PIC_FIRST):
                    svc, eng, tok = self.service(script)
                    got = answer(svc, {"messages": [pic], **off})
                    self.assertEqual((got["content"], got["reasoning"]), ("The word is SATURN.", ""))
                    prompt = tok.decode(eng.prompts[0])
                    self.assertTrue(prompt.endswith(END + MODEL + THINK), prompt[-80:])
                    self.assertIn(EFFORT + "0" + END, prompt)          # (still the template's lowest level)
                    self.assertEqual(eng.prompts[0].count(tok.special_tokens["<|unused_200054|>"]), 3)

    def test_mini_as_before(self):
        """Inkling 2 Mini answers a picture plainly with thinking off: its prompt and answer as in v1.1.84 (off unless
        main() reads a Small config)."""
        self.assertFalse(Service.ik2_hidden_think)
        svc, eng, tok = self.service("SATURN" + END, small=False)
        got = answer(svc, {"messages": [self.PIC_FIRST], "reasoning_effort": "none"})
        self.assertEqual((got["content"], got["reasoning"]), ("SATURN", ""))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(END + MODEL + TEXT))

    def test_which_configs_get_it(self):   # (main(): not maya_quants.is_ik2_mini(cfg))
        Q = server.maya_quants
        self.assertFalse(Q.is_ik2_mini(Defaults.CFG))                                    # Small: on
        self.assertTrue(Q.is_ik2_mini({"installer": {"family": "ik2", "ik2_quant": Q.IK2_QUANT}}))   # Mini: off

    def test_text_requests_as_before(self):
        svc, eng, tok = self.service("Paris" + END)
        got = answer(svc, {"messages": ASK, "reasoning_effort": "none"})
        self.assertEqual((got["content"], got["reasoning"]), ("Paris", ""))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(END + MODEL + TEXT))

    def test_pictures_with_thinking_on_as_before(self):
        svc, eng, tok = self.service(MODEL + THINK + "A word." + END + MODEL + TEXT + "SATURN." + END)
        got = answer(svc, {"messages": [self.PIC_FIRST], "reasoning_effort": "high"})
        self.assertEqual((got["content"], got["reasoning"]), ("SATURN.", "A word."))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(USER + TEXT + "What word is written?" + END))   # (no prefill)

    def test_only_the_hidden_thinking_is_filtered(self):
        evs = [("event", server.Event("reasoning", "r")), ("event", server.Event("content", "c")), ("done", {})]
        closed = []

        def gen():
            try:
                yield from evs
            finally:
                closed.append(True)
        self.assertEqual(list(server.without_reasoning(gen())), evs[1:])
        g = server.without_reasoning(gen())
        next(g)
        g.close()
        self.assertEqual(closed, [True, True])                     # (closing it closes the answer)


class Defaults(unittest.TestCase):
    CFG = {"exe": "/opt/maya/build/maya-ik2", "args": ["--model", "/models/Inkling-2-Small-UD-Q3_K_XL-00001-of-00005.gguf",
                                                       "--max-context", "32768"], "model_name": "inkling-2-small"}

    def test_models_own(self):
        Q = server.maya_quants
        self.assertEqual(Q.family_of(self.CFG), "ik2")
        self.assertEqual(Q.model_defaults(self.CFG), ({"temperature": 1.0, "top_p": 1.0}, "high"))   # (its template's 0.9)

    def test_config_effort(self):
        cfg = server.checked_config_effort(dict(self.CFG), public(), True)
        self.assertEqual(cfg["reasoning_effort"], "high")



class Http(unittest.TestCase):
    """A required call through each API: the openings reach the engine with the request (OpenAI's chat, Anthropic's
    messages, Responses)."""

    def setUp(self):
        self.svc, self.eng, self.tok = service("get_weather" + CALL + '{"name":"get_weather","args":{"city":"Rome"}}'
                                               + END)
        self.eng.info["starts"] = 1
        self.httpd = server.serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def check(self, path, body):
        code, out = self.post(path, body)
        self.assertEqual(code, 200, out)
        self.assertEqual(self.eng.sampling[0].get("_starts"),
                         [self.tok.encode("get_weather") + [self.tok.special_tokens[CALL]]])
        return out

    def test_chat(self):
        out = self.check("/v1/chat/completions", {"model": "x", "messages": ASK, "tools": TOOLS,
                                                  "tool_choice": "required"})
        self.assertEqual(out["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")

    def test_messages(self):
        tools = [{"name": "get_weather", "description": "Weather.", "input_schema": TOOLS[0]["function"]["parameters"]}]
        out = self.check("/v1/messages", {"model": "x", "max_tokens": 100, "messages": ASK, "tools": tools,
                                          "tool_choice": {"type": "any"}})
        self.assertEqual([b["name"] for b in out["content"] if b["type"] == "tool_use"], ["get_weather"])

    def test_responses(self):
        out = self.check("/v1/responses", {"model": "x", "input": "Weather in Paris?", "tool_choice": "required",
                                           "tools": [{"type": "function", **TOOLS[0]["function"]}]})
        self.assertEqual([o["name"] for o in out["output"] if o["type"] == "function_call"], ["get_weather"])


class ToolRoundTrip(unittest.TestCase):
    """A tool result goes back to Inkling 2 under the tool's name: its template writes `<|message_tool|>NAME` from the
    result's own name, or looks the name up by the result's tool_call_id among the assistant's tool call ids.  The
    adapters used to drop name, tool_call_id and the calls' ids (they kept them for GLM-5.3 only), so the result had no
    name and the model answered the follow-up turn with nothing."""

    RESULT = '{"temp":18}'
    CALL_OPENAI = {"id": "call_1", "type": "function",
                   "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}
    OPENAI = {"messages": ASK + [{"role": "assistant", "content": None, "tool_calls": [CALL_OPENAI]},
                                 {"role": "tool", "tool_call_id": "call_1", "content": RESULT}],
              "tools": TOOLS}
    ANTHROPIC_TOOLS = [{"name": "get_weather", "description": "Weather.", "input_schema": TOOLS[0]["function"]["parameters"]}]
    ANTHROPIC = {"max_tokens": 100, "tools": ANTHROPIC_TOOLS, "messages": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                                           "input": {"city": "Paris"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": RESULT}]}]}
    NAMED = TOOL + "get_weather" + TEXT + RESULT + END      # the result as the template writes it
    NAMELESS = TOOL + TEXT + RESULT + END                   # ... and as it was written without the name

    def render(self, msgs, tools, **kw):
        return public().render(msgs, tools=tools, **kw)

    def test_openai_ids_reach_the_template(self):
        msgs, tools, kw = openai_to_messages(self.OPENAI, inkling=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(msgs[2]["tool_call_id"], "call_1")
        prompt = self.render(msgs, tools, **kw)
        self.assertIn(self.NAMED, prompt)
        self.assertIn(call("get_weather", {"city": "Paris"}), prompt)    # (the call's own segment: as before)
        self.assertNotIn(self.NAMELESS, prompt)

    def test_openai_tool_name_is_used_as_sent(self):
        # a client that names the result and sends no ids (OpenAI's older tool messages): the name is the header
        req = {"messages": [dict(m, tool_calls=[{k: v for k, v in m["tool_calls"][0].items() if k != "id"}])
                            if m.get("tool_calls") else dict(m) for m in self.OPENAI["messages"]], "tools": TOOLS}
        req["messages"][2] = {"role": "tool", "name": "get_weather", "content": self.RESULT}
        msgs, tools, kw = openai_to_messages(req, inkling=True)
        self.assertEqual(msgs[2], {"role": "tool", "name": "get_weather", "content": self.RESULT})
        self.assertIn(self.NAMED, self.render(msgs, tools, **kw))

    def test_openai_parallel_results_each_get_their_own_name(self):
        calls = [{"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Rome"}'}},
                 {"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]
        req = {"messages": ASK + [{"role": "assistant", "content": "", "tool_calls": calls},
                                  {"role": "tool", "tool_call_id": "call_b", "content": "noon"},      # out of order
                                  {"role": "tool", "tool_call_id": "call_a", "content": "sunny"}]}
        msgs, _, kw = openai_to_messages(req, inkling=True)
        prompt = self.render(msgs, None, **kw)
        self.assertIn(TOOL + "get_time" + TEXT + "noon" + END + TOOL + "get_weather" + TEXT + "sunny" + END, prompt)

    def test_anthropic_ids_reach_the_template(self):
        msgs, tools, kw = anthropic_to_messages(self.ANTHROPIC, inkling=True)
        self.assertEqual(msgs[1]["tool_calls"][0]["id"], "toolu_1")
        self.assertEqual(msgs[2], {"role": "tool", "content": self.RESULT, "tool_call_id": "toolu_1"})
        prompt = self.render(msgs, tools, **kw)
        self.assertIn(self.NAMED, prompt)
        self.assertNotIn(self.NAMELESS, prompt)

    def test_the_names_were_lost_before(self):   # (what inkling=False gives Inkling's template: the bug)
        for msgs in (openai_to_messages(self.OPENAI)[0], anthropic_to_messages(self.ANTHROPIC)[0]):
            prompt = self.render(msgs, None)
            self.assertIn(self.NAMELESS, prompt)
            self.assertNotIn(self.NAMED, prompt)

    def test_assistant_name_is_not_forwarded(self):
        # the template raises where an assistant's name is not its tool call's: a participant's name stays out
        req = {"messages": [dict(m, name="Alice") if m["role"] == "assistant" else m for m in self.OPENAI["messages"]]}
        msgs, _, kw = openai_to_messages(req, inkling=True)
        self.assertNotIn("name", msgs[1])
        self.assertIn(self.NAMED, self.render(msgs, None, **kw))

    def test_other_models_as_before(self):
        # no flag (every other template, GLM-5.1's and Qwen's included): a message carries what it carried before
        oai, _, _ = openai_to_messages({"messages": [
            {"role": "user", "content": "q"}, {"role": "assistant", "content": None, "tool_calls": [self.CALL_OPENAI]},
            {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": self.RESULT}]})
        self.assertEqual(oai, [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather",
                                                                             "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "content": self.RESULT}])
        ant, _, _ = anthropic_to_messages(self.ANTHROPIC)
        self.assertEqual(ant[1:], [
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather",
                                                                             "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "content": self.RESULT}])
        # GLM-5.3 (glm_dsa) keeps its ids and nothing more - not the tool's name
        glm, _, _ = openai_to_messages({"messages": [
            {"role": "assistant", "content": None, "tool_calls": [self.CALL_OPENAI]},
            {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": self.RESULT}]}, glm_dsa=True)
        self.assertEqual(glm[0]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(glm[1], {"role": "tool", "content": self.RESULT, "tool_call_id": "call_1"})
        # ... and Inkling's flag is the template's own: only an Inkling template has it
        for path in ("serve/chat_template.jinja", "serve/glm5_chat_template.jinja", "tools/mm3/chat_template.jinja"):
            self.assertFalse(getattr(ChatTemplate(ROOT / path), "inkling"), path)

    def test_deepseek_is_untouched(self):
        # DeepSeek's branch returns before any of this: the flag changes nothing there
        self.assertEqual(openai_to_messages(self.OPENAI, deepseek=True), openai_to_messages(self.OPENAI, deepseek=True,
                                                                                            inkling=True))


class ToolRoundTripHttp(unittest.TestCase):
    """The same round trip through the server's three APIs, where the template tells the adapters (the flag is
    ChatTemplate.inkling): the prompt the engine gets has the tool's name in the result's header."""

    def setUp(self):
        self.svc, self.eng, self.tok = service(MODEL + TEXT + "It is 18C in Paris." + END)
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_address[1]}{path}",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def sent(self):
        return self.tok.decode(self.eng.prompts[0])

    def test_chat(self):
        out = self.post("/v1/chat/completions", {"model": "x", **ToolRoundTrip.OPENAI})
        self.assertEqual(out["choices"][0]["message"]["content"], "It is 18C in Paris.")
        self.assertIn(ToolRoundTrip.NAMED, self.sent())

    def test_messages(self):
        out = self.post("/v1/messages", {"model": "x", **ToolRoundTrip.ANTHROPIC})
        self.assertEqual([b["text"] for b in out["content"] if b["type"] == "text"], ["It is 18C in Paris."])
        self.assertIn(ToolRoundTrip.NAMED, self.sent())

    def test_responses(self):
        out = self.post("/v1/responses", {"model": "x", "tools": [{"type": "function", **TOOLS[0]["function"]}], "input": [
            {"role": "user", "content": "Weather in Paris?"},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city":"Paris"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": ToolRoundTrip.RESULT}]})
        self.assertIn("It is 18C in Paris.", json.dumps(out))
        self.assertIn(ToolRoundTrip.NAMED, self.sent())


if __name__ == "__main__":
    unittest.main()
