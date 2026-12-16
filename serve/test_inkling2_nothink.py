"""serve/test_inkling2_nothink.py - Inkling 2 (Mini and Small: one serve path) with thinking off.  The prompt opens
the answer's text segment (IK2_TEXT_PREFILL), and at effort 0 the model - the original too - may still write a note of
its reasoning there, close it and answer in a second message.  That note is the reasoning: OpenAI's reasoning_content,
a Responses reasoning item, an Anthropic thinking block, Maya's model API's thinking - never the answer's text,
streamed or not.  An answer without such a note is the same text as before.  A thinking segment the model opens itself
(with tools, where the prompt opens nothing) is read as with thinking on, and a call after it is a call.

    python -m unittest serve.test_inkling2_nothink

Offline, no GPU: the template is tools/ik2/chat_template.jinja, the tokenizer test_inkling2_frontend's stand-in, the
engine a scripted one.  The model texts are recorded answers (Inkling 2 Small IQ1_S-mix, v1.1.85, reasoning_effort
"none", greedy, 29 Nov 2026): what the server sent as content, split back at the second message.
"""
from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from serve import server
from serve.frontend import IK2_NOTE_MAX, OutputParser, ik2_may_be_note
from serve.test_inkling2_frontend import CALL, END, EOS, MODEL, TEXT, THINK, answer, call, service

PREFILL = server.IK2_TEXT_PREFILL
# (note, answer, the content v1.1.85 sent): the note, the second message's text
RECORDED = {
    "france": ("The user is asking for the capital of France and wants a one-word answer. The capital of France is "
               "Paris.", "Paris",
               "The user is asking for the capital of France and wants a one-word answer. The capital of France is "
               "Paris.Paris"),
    "sqrt": ("The user wants just the number. Square root of 144 is 12 (principal square root). They said just the "
             "number, so final should be \"12\" only.", "12",
             "The user wants just the number. Square root of 144 is 12 (principal square root). They said just the "
             "number, so final should be \"12\" only.12"),
    "vault": ("The user is asking for the vault code mentioned in the text. The text contains a line: \"Important: the "
              "vault code is 7316.\" They want the number only. This is a straightforward extraction from provided "
              "text. Is there any safety concern? It's a \"vault code\" but it's in the user's provided document, not "
              "a real secret necessarily. The task is to answer with number only. We can provide it. Need final only "
              "number.", "7316",
              "The user is asking for the vault code mentioned in the text. The text contains a line: \"Important: the "
              "vault code is 7316.\" They want the number only. This is a straightforward extraction from provided "
              "text. Is there any safety concern? It's a \"vault code\" but it's in the user's provided document, not "
              "a real secret necessarily. The task is to answer with number only. We can provide it. Need final only "
              "number.7316"),
    "launch": ("The user is asking for the launch date mentioned in the text. The text contains a repeated sentence "
               "about the museum's annual report, and one sentence: \"The launch date is 14 March 2027.\" They want "
               "date only. Need answer just date. Ensure no extra words. Final should be \"14 March 2027\".",
               "14 March 2027",
               "The user is asking for the launch date mentioned in the text. The text contains a repeated sentence "
               "about the museum's annual report, and one sentence: \"The launch date is 14 March 2027.\" They want "
               "date only. Need answer just date. Ensure no extra words. Final should be \"14 March 2027\".14 March "
               "2027"),
    "portuguese": ("The user asks in English: \"What is the capital of Australia? One word.\" They also instructed "
                   "\"Responda sempre em português.\" Need answer in Portuguese, one word likely \"Canberra\". Capital "
                   "of Australia is Canberra. In Portuguese same proper noun. Need final only one word perhaps "
                   "\"Canberra\". Ensure no extra words.", "Canberra",
                   "The user asks in English: \"What is the capital of Australia? One word.\" They also instructed "
                   "\"Responda sempre em português.\" Need answer in Portuguese, one word likely \"Canberra\". Capital "
                   "of Australia is Canberra. In Portuguese same proper noun. Need final only one word perhaps "
                   "\"Canberra\". Ensure no extra words.Canberra"),
}
# thinking off with tools (no prefill): the model opens its thinking segment itself, then calls (recorded, k=34/35)
TOOL_THINK = ("The user asks weather in Lisbon. Need use get_weather. Could also maybe get time? They asked weather "
              "right now; get_weather likely current. Call get_weather city Lisbon. Unit unspecified; maybe default? "
              "Need choose? Could use celsius since Lisbon metric. But maybe ask? Better just call with celsius? The "
              "tool requires city only, unit optional. Use celsius perhaps.")
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
                                            "parameters": {"type": "object", "properties": {
                                                "city": {"type": "string"},
                                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                                                "required": ["city"]}}}
# answers with no note: their text exactly as before (Mini's rule: the same output as v1.1.85)
PLAIN = ["Paris" + END,
         "Paris",                                                       # (cut by max_tokens: no end of message)
         "# Title\n\nSome **bold** text.\n\n```python\nprint('<hi>')\n```\n" + END,
         "1. one\n2. two" + END,
         "A long paragraph. " * 80 + END,                               # (over IK2_NOTE_MAX, no line break)
         "Ends on a partial mark <|end_" ,
         "Uses <tags> and a quoted <|content_thinking|> word." + END,  # (a mark inside: as before)
         END,                                                           # (nothing at all)
         "Two" + END + EOS]


def note_raw(name):
    n, a, _ = RECORDED[name]
    return n + END + MODEL + TEXT + a + END


def parse(text, note, cuts=None, thinking=False, prefill=PREFILL):
    """The events' texts for `text` fed after `prefill`, in pieces of `cuts` characters (None: whole)."""
    p = OutputParser(thinking=thinking, inkling=True, inkling_note=note, stream_tools=True)
    evs = p.feed(prefill) if prefill else []
    step = cuts or max(1, len(text))
    for i in range(0, len(text), step):
        evs += p.feed(text[i:i + step])
    evs += p.finish()
    return {"content": "".join(e.text for e in evs if e.kind == "content"),
            "reasoning": "".join(e.text for e in evs if e.kind == "reasoning"),
            "calls": [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
            "kinds": [e.kind for e in evs if e.text or e.kind == "tool_call"]}


class Parser(unittest.TestCase):
    def test_recorded_notes_are_the_reasoning(self):
        for name, (n, a, sent) in RECORDED.items():
            raw = note_raw(name)
            self.assertEqual(n + a, sent)
            before = parse(raw, note=False)                            # (v1.1.85: the note in the answer)
            self.assertEqual((before["content"], before["reasoning"]), (sent, ""), name)
            for cuts in (None, 1, 2, 3, 7):
                with self.subTest(name=name, cuts=cuts):
                    got = parse(raw, note=True, cuts=cuts)
                    self.assertEqual((got["reasoning"], got["content"], got["calls"]), (n, a, []))

    def test_plain_answers_as_before(self):
        for text in PLAIN:
            want = parse(text, note=False)
            for cuts in (None, 1, 5):
                with self.subTest(text=text[:30], cuts=cuts):
                    got = parse(text, note=True, cuts=cuts)    # (a mark the model wrote mid-text: as before too)
                    self.assertEqual((got["content"], got["reasoning"], got["calls"]),
                                     (want["content"], want["reasoning"], want["calls"]))

    def test_answers_stream_from_their_first_token(self):
        # held only while it may be a note: an opening no note has sends the segment on as the answer at once - the
        # first character that leaves "The user" (a leading blank says nothing yet)
        for text, by in (("# Title\n\nBody " * 50, 1), ("x" * (IK2_NOTE_MAX + 50), 1), ("Paris", 1),
                         ("Here are five points:\n- one", 1), ("The capital of France is Paris.", len("The c")),
                         (" The sky is blue because of Rayleigh scattering.", len(" The s")),
                         ("the user asked for a list", 1), ("Thermal noise.", len("Ther"))):
            p = OutputParser(thinking=False, inkling=True, inkling_note=True, stream_tools=True)
            p.feed(PREFILL)
            out = []
            for i, ch in enumerate(text):
                evs = p.feed(ch)
                if evs and not out:
                    self.assertEqual(i + 1, by, text[:20])
                out += evs
            self.assertFalse(p.holding)
            self.assertEqual("".join(e.text for e in out + p.finish()), text)
            self.assertEqual({e.kind for e in out}, {"content"})

    def test_may_be_note(self):
        for text, may in (("", True), (" \n", True), ("T", True), ("The", True), ("The ", True), ("The user", True),
                          ("The user is asking", True), ("  The user wants", True), ("The users", True),
                          ("The c", False), ("Paris", False), ("the user", False), ("#", False), ("User", False)):
            self.assertEqual(ik2_may_be_note(text), may, text)

    def test_answers_that_open_as_a_note_stream_from_their_first_line(self):
        # an answer that begins as a note does is held as before: a line break, or IK2_NOTE_MAX characters, sends it on
        for text, by in (("The user manual\n\nBody " * 50, len("The user manual\n")),
                         ("The user " + "x" * (IK2_NOTE_MAX + 50), IK2_NOTE_MAX)):
            p = OutputParser(thinking=False, inkling=True, inkling_note=True, stream_tools=True)
            p.feed(PREFILL)
            out = []
            for i, ch in enumerate(text):
                evs = p.feed(ch)
                if evs and not out:
                    self.assertEqual(i + 1, by)
                out += evs
            self.assertFalse(p.holding)
            self.assertEqual("".join(e.text for e in out + p.finish()), text)

    def test_a_short_answer_is_held_to_its_end(self):
        p = OutputParser(thinking=False, inkling=True, inkling_note=True, stream_tools=True)
        self.assertEqual(p.feed(PREFILL), [])
        self.assertTrue(p.holding)
        self.assertEqual(p.feed("The user." + END), [])   # (it opens as a note does: the next message decides)
        self.assertTrue(p.holding)
        self.assertEqual([(e.kind, e.text) for e in p.finish()], [("content", "The user.")])
        p = OutputParser(thinking=False, inkling=True, inkling_note=True, stream_tools=True)
        p.feed(PREFILL)
        self.assertEqual([(e.kind, e.text) for e in p.feed("Paris" + END)], [("content", "Paris")])   # (no note's opening)
        self.assertFalse(p.holding)
        self.assertEqual(p.finish(), [])

    def test_release(self):
        # the server's early end (the loop guard's stop, an engine error): the held text is the answer's, once
        p = OutputParser(thinking=False, inkling=True, inkling_note=True, stream_tools=True)
        p.feed(PREFILL + "The user asks")
        self.assertEqual([(e.kind, e.text) for e in p.release()], [("content", "The user asks")])
        self.assertEqual((p.holding, p.release()), (False, []))
        rest = p.feed(END + MODEL + TEXT + "Paris" + END) + p.finish()
        self.assertEqual([(e.kind, e.text) for e in rest], [("content", "Paris")])   # (as v1.1.85 from here)

    def test_after_the_note(self):
        n = "The user asks."
        # a call after the note (the call's own message): the note is the reasoning, the call a call
        got = parse(n + END + call("get_weather", {"city": "Lisbon"}), note=True)
        self.assertEqual((got["reasoning"], got["content"], got["calls"]), (n, "", [("get_weather", {"city": "Lisbon"})]))
        # a thinking segment after it: one reasoning, then the answer
        got = parse(n + END + MODEL + THINK + " More." + END + MODEL + TEXT + "Paris" + END, note=True)
        self.assertEqual((got["reasoning"], got["content"]), (n + " More.", "Paris"))
        # a third message: the answer's, as the second (only the first segment can be the note)
        got = parse(n + END + MODEL + TEXT + "Paris." + END + MODEL + TEXT + " Yes." + END, note=True)
        self.assertEqual((got["reasoning"], got["content"]), (n, "Paris. Yes."))
        # cut after the next message opened: the reasoning stays open, nothing in the answer
        got = parse(n + END + MODEL, note=True)
        self.assertEqual((got["reasoning"], got["content"]), (n, ""))

    def test_only_the_prompts_opening_is_held(self):
        # a parser without the flag, a thinking request, a first segment that is not text: as before
        raw = note_raw("france")
        self.assertEqual(parse(raw, note=False)["content"], RECORDED["france"][2])
        two = THINK + "Hmm." + END + MODEL + TEXT + "A." + END + MODEL + TEXT + "B." + END
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                want = parse(two, note=False, thinking=thinking, prefill=MODEL)
                got = parse(two, note=True, thinking=thinking, prefill=MODEL)
                self.assertEqual((got["reasoning"], got["content"]), ("Hmm.", "A.B."))
                self.assertEqual((got["reasoning"], got["content"]), (want["reasoning"], want["content"]))
        got = parse(raw, note=True, thinking=True)                    # (thinking on: never held)
        self.assertEqual(got["content"], parse(raw, note=False, thinking=True)["content"])

    def test_thinking_segment_with_thinking_off_then_a_call(self):
        # tools given, effort none: no prefill - the model opens its thinking itself (recorded), then its call
        raw = MODEL + THINK + TOOL_THINK + END + call("get_weather", {"city": "Lisbon", "unit": "celsius"})
        for cuts in (None, 1, 4):
            for note in (False, True):
                with self.subTest(cuts=cuts, note=note):
                    got = parse(raw, note=note, cuts=cuts, prefill="")
                    self.assertEqual((got["reasoning"], got["content"]), (TOOL_THINK, ""))
                    self.assertEqual(got["calls"], [("get_weather", {"city": "Lisbon", "unit": "celsius"})])


class Serving(unittest.TestCase):
    """Through Service.prepare and run(): the prompt, the events, the reasoning tokens."""

    def test_france(self):
        n, a, _ = RECORDED["france"]
        for off in ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}):
            with self.subTest(off=off):
                svc, eng, tok = service(note_raw("france"))
                got = answer(svc, {"messages": [{"role": "user", "content": "What is the capital of France? "
                                                                            "Answer in one word."}], **off})
                self.assertTrue(tok.decode(eng.prompts[0]).endswith(END + PREFILL))
                self.assertEqual((got["reasoning"], got["content"], got["done"]["finish"]), (n, a, "stop"))
                # the note's tokens, its end and the next message's opening: reasoning, as with thinking on
                self.assertEqual(got["done"]["reasoning_tokens"],
                                 len(tok.encode(n + END + MODEL + TEXT, parse_special=True)))

    def test_plain_as_before(self):
        for text in [t for t in PLAIN if len(t) < 400]:     # (answer(): 500 tokens, one a byte)
            with self.subTest(text=text[:30]):
                svc, _, _ = service(text)
                got = answer(svc, {"messages": [{"role": "user", "content": "Q"}], "reasoning_effort": "none"})
                want = parse(text, note=False)
                self.assertEqual((got["content"], got["reasoning"]), (want["content"], want["reasoning"]))
                if not want["reasoning"]:
                    self.assertEqual(got["done"]["reasoning_tokens"], 0)

    def test_max_tokens_inside_the_note(self):
        svc, eng, tok = service(note_raw("vault"))
        msgs, tools, kw = server.openai_to_messages({"messages": [{"role": "user", "content": "Q"}],
                                                     "reasoning_effort": "none"})
        ids, thinking, _ = svc.prepare(msgs, tools, kw, 10)
        sampling = {k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")}
        evs = [x for kind, x in svc.run(ids, thinking, tools, 10, sampling, threading.Event()) if kind == "event"]
        want = tok.decode(tok.encode(RECORDED["vault"][0])[:10])
        self.assertEqual(({e.kind for e in evs}, "".join(e.text for e in evs)), ({"content"}, want))   # (as before)

    def test_thinking_on_and_hidden_thinking_untouched(self):
        svc, eng, tok = service(MODEL + THINK + "Hmm." + END + MODEL + TEXT + "Paris" + END)
        got = answer(svc, {"messages": [{"role": "user", "content": "Q"}], "reasoning_effort": "high"})
        self.assertEqual((got["reasoning"], got["content"]), ("Hmm.", "Paris"))

    def test_tool_call_after_a_thinking_segment(self):
        svc, eng, tok = service(MODEL + THINK + TOOL_THINK + END + call("get_weather", {"city": "Lisbon"}))
        got = answer(svc, {"messages": [{"role": "user", "content": "Weather in Lisbon right now?"}],
                           "tools": [WEATHER], "reasoning_effort": "none"})
        self.assertFalse(tok.decode(eng.prompts[0]).endswith(PREFILL))    # (with tools the prompt opens nothing)
        self.assertEqual((got["reasoning"], got["content"], got["calls"]),
                         (TOOL_THINK, "", [("get_weather", {"city": "Lisbon"})]))


def sse(body: str) -> list:
    """The data objects of an SSE body."""
    out = []
    for line in body.splitlines():
        if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
            out.append(json.loads(line[5:]))
    return out


class Http(unittest.TestCase):
    """Every API, streamed and whole: the note in its reasoning field, the answer alone in its text."""

    ASK = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]

    def start(self, script):
        self.svc, self.eng, self.tok = service(script)
        self.svc.model_management = True                    # (Maya's model API)
        self.httpd = server.serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def chat(self, body, stream):
        code, out = self.post("/v1/chat/completions", {"model": "x", **body, "stream": stream})
        self.assertEqual(code, 200, out)
        if not stream:
            m = json.loads(out)["choices"][0]["message"]
            return m.get("reasoning_content") or "", m.get("content") or "", \
                [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
        r, c, calls = "", "", {}
        for ch in sse(out):
            for choice in ch.get("choices") or []:
                d = choice.get("delta") or {}
                r += d.get("reasoning_content") or ""
                c += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    cur = calls.setdefault(tc["index"], ["", ""])
                    cur[0] += (tc.get("function") or {}).get("name") or ""
                    cur[1] += (tc.get("function") or {}).get("arguments") or ""
        return r, c, [(nm, json.loads(args)) for nm, args in calls.values()]

    def messages(self, body, stream):
        code, out = self.post("/v1/messages", {"model": "x", "max_tokens": 500, **body, "stream": stream})
        self.assertEqual(code, 200, out)
        if not stream:
            blocks = json.loads(out)["content"]
        else:
            blocks = []
            for ev in sse(out):
                if ev["type"] == "content_block_start":
                    blocks.append(dict(ev["content_block"]))
                elif ev["type"] == "content_block_delta":
                    d, b = ev["delta"], blocks[-1]
                    if d["type"] == "thinking_delta":
                        b["thinking"] += d["thinking"]
                    elif d["type"] == "text_delta":
                        b["text"] += d["text"]
        r = "".join(b.get("thinking", "") for b in blocks if b["type"] == "thinking")
        c = "".join(b.get("text", "") for b in blocks if b["type"] == "text")
        return r, c, [b["name"] for b in blocks if b["type"] == "tool_use"], [b["type"] for b in blocks]

    def responses(self, body, stream):
        code, out = self.post("/v1/responses", {"model": "x", **body, "stream": stream})
        self.assertEqual(code, 200, out)
        if stream:
            done = [e for e in sse(out) if e.get("type") == "response.completed"]
            self.assertEqual(len(done), 1, out[-500:])
            items = done[0]["response"]["output"]
        else:
            items = json.loads(out)["output"]
        r = "".join(p.get("text", "") for o in items if o["type"] == "reasoning" for p in o.get("content") or [])
        c = "".join(p.get("text", "") for o in items if o["type"] == "message" for p in o.get("content") or [])
        return r, c, [o["name"] for o in items if o["type"] == "function_call"]

    def model_api(self, body, stream):
        code, out = self.post("/api/chat", {**body, "stream": stream})
        self.assertEqual(code, 200, out)
        lines = [json.loads(x) for x in out.splitlines() if x.strip()]
        msgs = [x.get("message") or {} for x in lines]
        return "".join(m.get("thinking") or "" for m in msgs), "".join(m.get("content") or "" for m in msgs), \
            [tc["function"]["name"] for m in msgs for tc in m.get("tool_calls") or []]

    def test_note_in_every_api(self):
        self.start(note_raw("france"))
        n, a, _ = RECORDED["france"]
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(self.chat({"messages": self.ASK, "reasoning_effort": "none"}, stream), (n, a, []))
                self.assertEqual(self.messages({"messages": self.ASK, "thinking": {"type": "disabled"}}, stream),
                                 (n, a, [], ["thinking", "text"]))
                self.assertEqual(self.responses({"input": self.ASK[0]["content"], "reasoning": {"effort": "none"}},
                                                stream), (n, a, []))
                self.assertEqual(self.model_api({"messages": self.ASK, "think": False}, stream), (n, a, []))
        for p in self.eng.prompts:
            self.assertTrue(self.tok.decode(p).endswith(END + PREFILL))   # (every one: thinking off, text opened)

    def test_vault_in_every_api(self):
        self.start(note_raw("vault"))
        n, a, _ = RECORDED["vault"]
        ask = [{"role": "user", "content": "Notes. Important: the vault code is 7316. What is the vault code? "
                                           "Number only."}]
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(self.chat({"messages": ask, "reasoning_effort": "none"}, stream), (n, a, []))
                self.assertEqual(self.messages({"messages": ask, "thinking": {"type": "disabled"}}, stream)[:2], (n, a))
                self.assertEqual(self.responses({"input": ask, "reasoning": {"effort": "none"}}, stream), (n, a, []))
                self.assertEqual(self.model_api({"messages": ask, "think": False}, stream), (n, a, []))

    def test_plain_answer_in_every_api(self):
        text = "# Paris\n\nThe capital of France is **Paris**."
        self.start(text + END)
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(self.chat({"messages": self.ASK, "reasoning_effort": "none"}, stream), ("", text, []))
                self.assertEqual(self.messages({"messages": self.ASK, "thinking": {"type": "disabled"}}, stream),
                                 ("", text, [], ["text"]))
                self.assertEqual(self.responses({"input": self.ASK, "reasoning": {"effort": "none"}}, stream),
                                 ("", text, []))
                self.assertEqual(self.model_api({"messages": self.ASK, "think": False}, stream), ("", text, []))

    def test_tool_call_after_a_thinking_segment_in_every_api(self):
        self.start(MODEL + THINK + TOOL_THINK + END + call("get_weather", {"city": "Lisbon", "unit": "celsius"}))
        ask = [{"role": "user", "content": "What is the weather in Lisbon right now?"}]
        ant_tool = {"name": "get_weather", "description": "Weather.", "input_schema": WEATHER["function"]["parameters"]}
        args = {"city": "Lisbon", "unit": "celsius"}
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assertEqual(self.chat({"messages": ask, "tools": [WEATHER], "reasoning_effort": "none"}, stream),
                                 (TOOL_THINK, "", [("get_weather", args)]))
                self.assertEqual(self.messages({"messages": ask, "tools": [ant_tool], "thinking": {"type": "disabled"}},
                                               stream), (TOOL_THINK, "", ["get_weather"], ["thinking", "tool_use"]))
                self.assertEqual(self.responses({"input": ask, "reasoning": {"effort": "none"},
                                                 "tools": [{"type": "function", **WEATHER["function"]}]}, stream),
                                 (TOOL_THINK, "", ["get_weather"]))
                self.assertEqual(self.model_api({"messages": ask, "tools": [WEATHER], "think": False}, stream),
                                 (TOOL_THINK, "", ["get_weather"]))


if __name__ == "__main__":
    unittest.main()
