"""serve/test_nemochonk_frontend.py - NemoChonk chat template (tools/nemochonk/chat_template.jinja),
thinking levels, tool call parsing ([TOOL_CALLS]name[ARGS]{...}), [THINK]/[/THINK] handling,
response_format in [MODEL_SETTINGS], and Service integration.
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, OutputParser, anthropic_to_messages, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

TPL_PATH = ROOT / "tools" / "nemochonk" / "chat_template.jinja"


class NemoTok(ByteTokenizer):
    SPECIALS = [
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "[ARGS]", "[THINK]", "[/THINK]",
        "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
    ]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"bos": special_tokens["<s>"], "eos": special_tokens["</s>"]}

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            s = self.SPECIALS[t - 256] if t >= 256 else None
            raw += s.encode("utf-8") if s is not None else bytes([t])
        return raw.decode("utf-8", errors=errors)


class MockEng:
    max_context = 32768
    info = {}
    last = {}

    def __init__(self, out_ids):
        self.out_ids = out_ids

    def generate(self, ids, max_new, sampling, cancel):
        for x in self.out_ids:
            yield x


class BudgetMockEng:
    """Two-phase mock engine: yields long thinking tokens until the server closes with [/THINK]
    and restarts with [/THINK] at the end of `ids`, then yields `answer_ids` + EOS."""
    info = {}
    last = {}

    def __init__(self, think_ids, answer_ids, *, think_end_id, eos_id, max_context=32768):
        self.think_ids = list(think_ids)
        self.answer_ids = list(answer_ids)
        self.think_end_id = think_end_id
        self.eos_id = eos_id
        self.max_context = max_context
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel):
        self.calls.append((list(ids), max_new, dict(sampling or {})))
        stream = (self.answer_ids + [self.eos_id]) if (ids and ids[-1] == self.think_end_id) else (
            self.think_ids + [self.eos_id])
        for i, x in enumerate(stream):
            if i >= max_new:
                break
            yield x


class TimedBudgetMockEng(BudgetMockEng):
    """As in StrataEngine, closing the generator drains the current call's DONE."""

    def generate(self, ids, max_new, sampling, cancel):
        resumed = ids[-1] == self.think_end_id
        count = 0
        try:
            for token in super().generate(ids, max_new, sampling, cancel):
                count += 1
                yield token
        finally:
            self.last = dict(prompt_tokens=len(ids), generated=count,
                             reused=len(ids) - 1 if resumed else 13,
                             prompt_ms=254.8 if resumed else 127474.8,
                             decode_ms=81.0 if resumed else 1290.6)


class TestNemoChonkFrontend(unittest.TestCase):
    def setUp(self):
        self.tpl = ChatTemplate(TPL_PATH)
        self.tok = NemoTok()

    def test_forced_thinking(self):
        from serve.server import StrataEngine, EngineFault
        sp = self.tok.special_tokens
        eng = MockEng([])
        eng.info = {"think_open": 1, "starts_after": 1}
        svc = Service(eng, self.tok, self.tpl)
        svc.nc_tool_thinking = False
        svc.default_effort = "high"
        req = {"messages": [{"role": "user", "content": "use weather"}],
               "tools": [{"name": n, "parameters": {"type": "object"}} for n in ("ping", "ping2", "weather")],
               "tool_choice": {"type": "function", "function": {"name": "ping"}}}

        def prepare(limit=256, **overrides):
            body = svc.with_shared({**req, **overrides}, "openai")
            m, t, kw = openai_to_messages(body, nemochonk=True)
            ids, thinking, n = svc.prepare(m, t, kw, limit)
            return ids, thinking, t, n, kw

        self.assertFalse(prepare()[1])
        svc.nc_tool_thinking = True
        ids, thinking, tools, n, kw = prepare()
        self.assertTrue(thinking)
        self.assertEqual(ids[-1], sp["[/INST]"])
        self.assertEqual(kw["_starts"], [[sp["[THINK]"]]])
        opening = [sp["[TOOL_CALLS]"], *self.tok.encode("ping"), sp["[ARGS]"]]
        self.assertEqual(kw["_starts_after"], [opening])
        self.assertIn(" starts_after=", StrataEngine.sampling_keys(kw))
        partial = {**kw, "_think_open": sp["[THINK]"], "_think_end": sp["[/THINK]"], "_think_budget": 20}
        plan = [sp["[THINK]"], 42]
        inside = svc._resumed_sampling(partial, plan)
        self.assertIsNone(inside["_starts"])
        self.assertEqual(inside["_starts_after"], [opening])
        resumed = svc._resumed_sampling(partial, plan + [sp["[/THINK]"], *opening[:2]])
        self.assertIsNone(resumed["_starts_after"])
        self.assertEqual(resumed["_starts"], [opening[2:]])
        self.assertEqual(len(prepare(tool_choice="required")[-1]["_starts_after"]), 3)
        with self.assertRaises(ValueError):
            prepare(tool_choice={"type": "function", "function": {"name": "unknown"}})

        def answer(tail, end=True):
            eng.out_ids = [sp["[THINK]"], *self.tok.encode("plan [/THINK]"), sp["[/THINK]"], *tail]
            if end:
                eng.out_ids.append(sp["</s>"])
            return list(svc.run(ids, thinking, tools, len(eng.out_ids), kw, threading.Event()))

        good = opening + self.tok.encode('{"x": 7}')
        events = [v for k, v in answer(good) if k == "event"]
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan [/THINK]")
        self.assertEqual([(e.call.name, e.call.arguments) for e in events if e.kind != "reasoning"],
                         [("ping", {"x": 7})])
        for bad in ([], self.tok.encode("text"), good[:-1], good + self.tok.encode('[TOOL_CALLS]weather[ARGS]{}')):
            with self.assertRaises(EngineFault):
                answer(bad)
        self.assertEqual(answer(good[:-1], False)[-1][1]["finish"], "length")
        second = opening + self.tok.encode('{"x": 8}')
        calls = [e.call.arguments for k, e in answer(good + second) if k == "event" and e.kind == "tool_call"]
        self.assertEqual(calls, [{"x": 7}, {"x": 8}])
        parser = OutputParser(thinking=False, nemochonk=True, nc_names=["ping"], single_tool=True)
        self.assertEqual(parser.feed('[TOOL_CALLS]ping[ARGS]{"x": {"y": 7}'), [])
        first, = parser.feed('}[TOOL_CALLS]ping[ARGS]{"x": 8}')
        self.assertEqual(first.call.arguments, {"x": {"y": 7}})
        self.assertEqual(parser.finish(), [])
        for options in ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}},
                        {"limit": 4}, {"tool_choice": "auto", "reasoning_effort": False},
                        {"tools": [], "reasoning": {"summary": "auto"}}):
            with self.subTest(options=options):
                svc.shared = {"reasoning_effort": "low"}
                svc.nc_tool_thinking = False
                baseline = prepare(**options)
                svc.nc_tool_thinking = True
                self.assertEqual(prepare(**options), baseline)
        svc.shared = {}
        svc.default_effort = "none"
        self.assertFalse(prepare()[1])
        svc.shared = {"reasoning_effort": "low"}
        self.assertIn('"reasoning_effort": "max"', self.tok.decode(prepare(reasoning_effort="max")[0]))
        self.assertIn('"reasoning_effort": "high"', self.tok.decode(prepare(reasoning={"effort": "high"})[0]))
        self.assertFalse(prepare(reasoning_effort=False, reasoning={"effort": "high"})[1])
        with self.assertRaises(ValueError):
            prepare(reasoning_effort="bogus")
        eng.info = {"think_open": 1}
        ids, thinking, tools, n, kw = prepare()
        self.assertFalse(thinking)
        self.assertIn("weather", self.tok.decode(ids))
        self.assertEqual(kw["_prefill"], "[TOOL_CALLS]ping[ARGS]")
        eng.out_ids = self.tok.encode('{"x": 7}') + [sp["</s>"]]
        events = [e.kind for k, e in svc.run(ids, thinking, tools, n, kw, threading.Event()) if k == "event"]
        self.assertIn("tool_args", events)

    def test_forced_thinking_http(self):
        import urllib.request
        from serve.server import serve, anthropic_collect, openai_collect
        sp = self.tok.special_tokens
        generated = [sp["[THINK]"], *self.tok.encode("plan"), sp["[/THINK]"], sp["[TOOL_CALLS]"],
                     *self.tok.encode("ping"), sp["[ARGS]"], *self.tok.encode('{"x": 7}'), sp["</s>"]]
        eng = BudgetMockEng(generated[:-1], [], think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        eng.info = {"think_open": 1, "starts_after": 1}
        svc = Service(eng, self.tok, self.tpl)
        svc.nc_tool_thinking = True
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_port}/v1/"
        for api in ("chat/completions", "messages"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream):
                    body = {"messages": [{"role": "user", "content": "ping"}], "stream": stream,
                            "max_tokens": 256, "_starts_after": [[1]], "_think_end_also": 42}
                    if api == "messages":
                        body.update(tools=[{"name": "ping", "input_schema": {"type": "object"}}],
                                    tool_choice={"type": "tool", "name": "ping"}, output_config={"effort": "high"})
                    else:
                        body.update(tools=[{"type": "function", "function": {"name": "ping"}}],
                                    tool_choice="required", reasoning_effort="high")
                    eng.calls.clear()
                    req = urllib.request.Request(base + api, json.dumps(body).encode(), {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=10) as r:
                        if stream:
                            events = [json.loads(line[6:]) for line in r if line.startswith(b"data: ") and b"[DONE]" not in line]
                            reply = anthropic_collect((e["type"], e) for e in events) if api == "messages" else openai_collect(events)
                        else:
                            reply = json.load(r)
                    self.assertEqual(len(eng.calls), 1)
                    sampling = eng.calls[0][2]
                    self.assertEqual(sampling["_starts_after"][0][0], sp["[TOOL_CALLS]"])
                    self.assertNotIn("_think_end_also", sampling)
                    if api == "messages":
                        self.assertEqual(reply["stop_reason"], "tool_use")
                        plan, tool = reply["content"]
                        self.assertEqual((plan["thinking"], tool["name"], tool["input"]), ("plan", "ping", {"x": 7}))
                        self.assertTrue(tool["id"])
                        self.assertEqual(reply["usage"]["output_tokens"], len(generated))
                    else:
                        choice, = reply["choices"]
                        self.assertEqual(choice["finish_reason"], "tool_calls")
                        self.assertEqual(choice["message"]["reasoning_content"], "plan")
                        tool, = choice["message"]["tool_calls"]
                        self.assertTrue(tool["id"])
                        self.assertEqual(tool["function"]["name"], "ping")
                        self.assertEqual(json.loads(tool["function"]["arguments"]), {"x": 7})
                        self.assertEqual(reply["usage"]["completion_tokens"], len(generated))

    def test_template_flags_and_levels(self):
        self.assertTrue(self.tpl.nemochonk)
        self.assertTrue(self.tpl.keeps_thinking)
        self.assertEqual(self.tpl.thinking_levels(), ["low", "high", "max"])
        self.assertEqual(self.tpl.effort_shown("low"), "low")
        self.assertEqual(self.tpl.effort_shown("medium"), "high")
        self.assertEqual(self.tpl.effort_shown("high"), "high")
        self.assertEqual(self.tpl.effort_shown("xhigh"), "max")
        self.assertEqual(self.tpl.effort_shown("max"), "max")
        self.assertEqual(self.tpl.effort_shown("auto"), "high")
        self.assertEqual(self.tpl.effort_shown("none"), "low")

    def test_openai_render_tools_reasoning_and_response_format(self):
        req = {
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "reasoning_content": "Need weather tool.",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                    }],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "22C sunny"},
                {"role": "user", "content": "Summarize"},
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }],
            "reasoning_effort": "low",
            "response_format": {"type": "json_object"},
        }
        msgs, tools, kw = openai_to_messages(req, nemochonk=True)
        out = self.tpl.render(msgs, tools=tools, **kw)
        self.assertTrue(out.startswith("<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"))
        self.assertIn(
            '[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, '
            '"reasoning_effort": "low"}[/MODEL_SETTINGS]',
            out,
        )
        self.assertIn(
            '[THINK]Need weather tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}</s>',
            out,
        )
        self.assertIn("[TOOL_RESULTS]22C sunny[/TOOL_RESULTS][INST]Summarize[/INST]", out)

    def test_anthropic_render_efforts(self):
        for eff, exp in (("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "max"), ("max", "max"),
                         ("auto", "high")):
            with self.subTest(effort=eff):
                req = {
                    "system": "Sys",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "hmm"},
                                {"type": "tool_use", "id": "tu_1", "name": "ping", "input": {"x": 1}},
                            ],
                        },
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "pong"}]},
                    ],
                    "tools": [{"name": "ping", "description": "Ping", "input_schema": {"type": "object"}}],
                    "output_config": {"effort": eff},
                }
                msgs, tools, kw = anthropic_to_messages(req, nemochonk=True)
                out = self.tpl.render(msgs, tools=tools, **kw)
                self.assertIn(f'"reasoning_effort": "{exp}"', out)
                self.assertIn('[THINK]hmm[/THINK][TOOL_CALLS]ping[ARGS]{"x": 1}</s>[TOOL_RESULTS]pong[/TOOL_RESULTS]', out)

    def test_parser_streaming_chunks(self):
        stream = (
            '[THINK]plan <tag>[/THINK]Result: '
            '[TOOL_CALLS]write_file[ARGS]{"path": "/tmp/a<b", "n": 42}'
            '[TOOL_CALLS]done[ARGS]{}tail'
        )
        for chunk in (1, 2, 3, 7, len(stream)):
            with self.subTest(chunk=chunk):
                p = OutputParser(thinking=False, nemochonk=True, stream_tools=True)
                evs = []
                for i in range(0, len(stream), chunk):
                    evs.extend(p.feed(stream[i:i + chunk]))
                evs.extend(p.finish())
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "plan <tag>")
                self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Result: tail")
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                                 [("write_file", {"path": "/tmp/a<b", "n": 42}), ("done", {})])

    def test_service_think_and_nothink_and_forced_tool(self):
        sp = self.tok.special_tokens
        gen = ([sp["[THINK]"]] + self.tok.encode("plan") + [sp["[/THINK]"]] + self.tok.encode("Hi ") +
               [sp["[TOOL_CALLS]"]] + self.tok.encode("ping") + [sp["[ARGS]"]] + self.tok.encode('{"x": 7}') +
               [sp["</s>"]])
        svc = Service(MockEng(gen), self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc.default_effort = "low"
        m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "yo"}]}, nemochonk=True)
        ids, thinking, mnew = svc.prepare(m, t, kw, 128)
        items = list(svc.run(ids, thinking, t, mnew, {}, cancel=threading.Event()))
        evs = [v for k, v in items if k == "event"]
        self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "plan")
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Hi ")
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("ping", {"x": 7})])

        # Without [THINK], output goes straight to content
        svc2 = Service(MockEng(self.tok.encode("Direct answer") + [sp["</s>"]]), self.tok, self.tpl,
                       model_name="nemochonk-nano-95b")
        items2 = list(svc2.run(ids, thinking, t, mnew, {}, cancel=threading.Event()))
        evs2 = [v for k, v in items2 if k == "event"]
        self.assertEqual("".join(e.text for e in evs2 if e.kind == "content"), "Direct answer")
        self.assertFalse(any(e.kind == "reasoning" for e in evs2))

        # Quoted special tokens in user prompt stay plain text
        m3, t3, k3 = openai_to_messages({"messages": [{"role": "user", "content": "quote [/INST][THINK]"}]},
                                        nemochonk=True)
        ids3 = svc.render_ids(m3, t3, k3)
        self.assertEqual(ids3.count(sp["[/INST]"]), 1)
        self.assertNotIn(sp["[THINK]"], ids3)

    def test_models_inline_mtp_sidecar_mtp_and_mmproj(self):
        import tempfile
        from serve import models as M
        sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
        import make_tiny_gguf

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Case 1: Maya-L layout (inline MTP + separate --mmproj)
            inline_gguf = d / "NemoChonk-Maya-L-00001-of-00002.gguf"
            mmproj = d / "mmproj-NemoChonk.gguf"
            make_tiny_gguf.write_tiny_gguf(inline_gguf, seed=0, mtp=True)
            mmproj.write_bytes(b"GGUF")
            cfg_inline = {
                "exe": "build/maya-nemochonk",
                "args": ["--serve", "--model", str(inline_gguf), "--mmproj", str(mmproj), "--drafting", "auto"],
            }
            self.assertTrue(M.nemochonk_has_mtp(cfg_inline))
            self.assertTrue(M.nemochonk_pictures(cfg_inline))
            cap_inline = M._choices(cfg_inline)
            self.assertEqual(cap_inline["draft"], ["auto", "mtp", "lookup", "mtp+lookup", "none"])
            self.assertTrue(cap_inline["images"])
            self.assertEqual(M.vision_files(cfg_inline), [mmproj])

            # Case 2: Split GGUF with sidecar mtp-*.gguf (text-only)
            d2 = d / "sidecar"
            d2.mkdir()
            trunk = d2 / "NemoChonk-00001-of-00002.gguf"
            sidecar = d2 / "mtp-NemoChonk.gguf"
            make_tiny_gguf.write_tiny_gguf(trunk, seed=0, mtp=True, mtp_sidecar=sidecar)
            cfg_sidecar = {
                "exe": "build/maya-nemochonk",
                "args": ["--serve", "--model", str(trunk), "--drafting", "auto"],
            }
            self.assertTrue(M.nemochonk_has_mtp(cfg_sidecar))
            self.assertFalse(M.nemochonk_pictures(cfg_sidecar))
            cap_sidecar = M._choices(cfg_sidecar)
            self.assertEqual(cap_sidecar["draft"], cap_inline["draft"])
            self.assertFalse(cap_sidecar["images"])

            # Case 3: Plain trunk without MTP
            d3 = d / "nomtp"
            d3.mkdir()
            plain = d3 / "NemoChonk-plain.gguf"
            make_tiny_gguf.write_tiny_gguf(plain, seed=0, mtp=False)
            cfg_plain = {"exe": "build/maya-nemochonk", "args": ["--serve", "--model", str(plain)]}
            self.assertFalse(M.nemochonk_has_mtp(cfg_plain))
            cfg_plain["installer"] = {"family": "nemochonk", "mtp": "builtin"}
            self.assertFalse(M.nemochonk_has_mtp(cfg_plain))
            self.assertEqual(M._choices(cfg_plain)["draft"], ["auto", "lookup", "none"])
            for mode in ("mtp", "mtp+lookup"):
                with self.assertRaisesRegex(ValueError, "no MTP drafter"):
                    M.apply(cfg_plain, {"draft": mode, "parallel": 2})

    def test_template_direct_render_levels(self):
        msgs = [{"role": "user", "content": "hi"}]
        for given, expected in (
            (None, "high"), ("low", "low"), ("high", "high"), ("max", "max"),
            ("medium", "high"), ("xhigh", "max"), ("auto", "high"), ("none", "low"), ("off", "low"),
        ):
            with self.subTest(given=given):
                kw = {} if given is None else {"reasoning_effort": given}
                out = self.tpl.render(msgs, **kw)
                self.assertIn(f'"reasoning_effort": "{expected}"', out)
        # enable_thinking=False maps to official lowest level "low"
        self.assertIn('"reasoning_effort": "low"', self.tpl.render(msgs, enable_thinking=False))

    def test_think_budget_closes_at_sentence_end_when_max_tokens_small(self):
        sp = self.tok.special_tokens
        # ~5200 tokens of non-repeating [THINK] reasoning (never closes on its own)
        long_think = [sp["[THINK]"]] + self.tok.encode(
            "".join(f"Step {i}: checking component {i * 7 + 3} layout. " for i in range(160))
        )
        answer = self.tok.encode("Here is the three.js scene.")
        for cfg_budget in (32768, 0):
            for cap in (2048, 4096):
                with self.subTest(cfg_budget=cfg_budget, cap=cap):
                    eng = BudgetMockEng(long_think, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
                    svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
                    svc.think_budget = cfg_budget
                    m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "three.js demo"}]},
                                                  nemochonk=True)
                    ids, thinking, mnew = svc.prepare(m, t, kw, cap)
                    items = list(svc.run(ids, thinking, t, mnew, {"max_tokens": cap}, cancel=threading.Event()))
                    evs = [v for k, v in items if k == "event"]
                    done = [v for k, v in items if k == "done"][-1]
                    reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
                    content = "".join(e.text for e in evs if e.kind == "content")
                    self.assertEqual(content, "Here is the three.js scene.")
                    # Closed cleanly at a sentence end (period, not mid-word)
                    self.assertTrue(reasoning.rstrip().endswith("."), f"tail={reasoning[-40:]!r}")
                    # Two engine calls: first stopped at sentence boundary, second resumed with [/THINK]
                    self.assertEqual(len(eng.calls), 2)
                    self.assertEqual(eng.calls[1][0][-1], sp["[/THINK]"])
                    self.assertLessEqual(done["completion_tokens"], cap)
                    self.assertEqual(done["finish"], "stop")

    def test_think_budget_usage_at_eos(self):
        # With no loop guard, run() closes _sliced right at EOS. The continuation's
        # cache includes the reasoning and cannot describe the original prompt.
        sp = self.tok.special_tokens
        eng = TimedBudgetMockEng([sp["[THINK]"]] + self.tok.encode("x" * 256), self.tok.encode("answer"),
                                 think_end_id=sp["[/THINK]"], eos_id=sp["</s>"], max_context=262144)
        svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc.think_budget = 32768

        def run(size):
            items = list(svc.run([1] * size, True, [], 256, {"max_tokens": 256, "loop_guard": False},
                                 cancel=threading.Event()))
            self.assertEqual("".join(v.text for k, v in items if k == "event" and v.kind == "content"), "answer")
            return next(v for k, v in items if k == "done")

        done = run(261119)
        self.assertEqual(len(eng.calls), 2)
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(done["reused"], 13)
        self.assertEqual(done["timings"]["prompt_n"], 261106)
        self.assertEqual(done["timings"]["prompt_ms"], 127474.8)
        self.assertEqual(done["timings"]["predicted_ms"], 1371.6)

        # A direct answer on the same engine must count only its own DONE.
        eng.think_ids = eng.answer_ids
        direct = run(32)
        self.assertEqual(len(eng.calls), 3)
        self.assertEqual(direct["timings"]["prompt_n"], 19)
        self.assertEqual(direct["timings"]["predicted_ms"], 1290.6)

    def test_think_budget_usage_on_disconnect_and_exhaustion(self):
        sp = self.tok.special_tokens
        op, end, eos = sp["[THINK]"], sp["[/THINK]"], sp["</s>"]
        sampling = {"_think_nc": {"open": op, "end": end, "soft": None, "hard": 2}}
        for disconnect in (True, False):
            with self.subTest(disconnect=disconnect):
                eng = TimedBudgetMockEng([op, 1, 2, 3], [4, 5], think_end_id=end, eos_id=eos)
                svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
                stream = svc._sliced([1] * 32, 16, sampling, threading.Event(), None, [True, True], {})
                tokens = []
                for token in stream:
                    tokens.append(token)
                    if disconnect and token == 4:
                        break
                stream.close()
                self.assertEqual(tokens, [op, 1, 2, end, 4] + ([] if disconnect else [5, eos]))
                self.assertEqual(eng.last["prompt_tokens"], 32)
                self.assertEqual(eng.last["reused"], 13)
                self.assertEqual(eng.last["generated"], 4 if disconnect else 6)
                self.assertAlmostEqual(eng.last["decode_ms"], 1371.6)

    def test_think_budget_tiny_and_hard_close_no_boundary(self):
        sp = self.tok.special_tokens
        # No sentence boundary at all (non-repeating tokens without . ! ? \n) -> must hard-close inside max_tokens
        no_punct = [sp["[THINK]"]] + self.tok.encode(" ".join(f"tok{i}" for i in range(600)))
        answer = self.tok.encode("Short answer.")
        for cap in (512, 2048):
            with self.subTest(cap=cap):
                eng = BudgetMockEng(no_punct, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
                svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
                svc.think_budget = 32768
                m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "title"}]}, nemochonk=True)
                ids, thinking, mnew = svc.prepare(m, t, kw, cap)
                items = list(svc.run(ids, thinking, t, mnew, {"max_tokens": cap}, cancel=threading.Event()))
                evs = [v for k, v in items if k == "event"]
                content = "".join(e.text for e in evs if e.kind == "content")
                self.assertEqual(content, "Short answer.")
                self.assertEqual(len(eng.calls), 2)

    def test_think_budget_uncapped_unchanged(self):
        sp = self.tok.special_tokens
        # ~5500 tokens of non-repeating thinking then natural [/THINK] and answer: no client cap -> single call, identical
        thought_txt = "".join(f"Reasoning step {i} with detail {i * 13}. " for i in range(160))
        full = [sp["[THINK]"]] + self.tok.encode(thought_txt) + [sp["[/THINK]"]] + self.tok.encode("Final code.")
        for cfg_budget in (32768, 0):
            with self.subTest(cfg_budget=cfg_budget):
                eng = BudgetMockEng(full, self.tok.encode("WRONG"), think_end_id=sp["[/THINK]"],
                                    eos_id=sp["</s>"], max_context=16384)
                svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
                svc.think_budget = cfg_budget
                m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "three.js demo"}]},
                                              nemochonk=True)
                ids, thinking, mnew = svc.prepare(m, t, kw, None)
                items = list(svc.run(ids, thinking, t, mnew, {}, cancel=threading.Event()))
                evs = [v for k, v in items if k == "event"]
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), thought_txt)
                self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Final code.")
                self.assertEqual(len(eng.calls), 1)
        # Even at a small max_context (4096), uncapped requests (no client max_tokens) stay untouched
        short_thought = "".join(f"Thought step {i} val {i * 7}. " for i in range(95))
        full_small_ctx = [sp["[THINK]"]] + self.tok.encode(short_thought) + [sp["[/THINK]"]] + self.tok.encode("Ok.")
        eng2 = BudgetMockEng(full_small_ctx, self.tok.encode("WRONG"), think_end_id=sp["[/THINK]"],
                             eos_id=sp["</s>"], max_context=4096)
        svc2 = Service(eng2, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc2.think_budget = 32768
        m2, t2, kw2 = openai_to_messages({"messages": [{"role": "user", "content": "small ctx"}]}, nemochonk=True)
        ids2, thinking2, mnew2 = svc2.prepare(m2, t2, kw2, None)
        items2 = list(svc2.run(ids2, thinking2, t2, mnew2, {}, cancel=threading.Event()))
        evs2 = [v for k, v in items2 if k == "event"]
        self.assertEqual("".join(e.text for e in evs2 if e.kind == "content"), "Ok.")
        self.assertEqual(len(eng2.calls), 1)

    def test_think_budget_direct_answer_never_injects_close(self):
        sp = self.tok.special_tokens
        # Direct answer (no [THINK] token) longer than soft budget must NEVER get a bogus [/THINK]
        direct = self.tok.encode("".join(f"Direct line {i} value {i * 11}. " for i in range(85)))
        eng = BudgetMockEng(direct, self.tok.encode("WRONG"), think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc.think_budget = 32768
        m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "say a lot"}]}, nemochonk=True)
        ids, thinking, mnew = svc.prepare(m, t, kw, 2048)
        items = list(svc.run(ids, thinking, t, mnew, {"max_tokens": 2048}, cancel=threading.Event()))
        evs = [v for k, v in items if k == "event"]
        self.assertFalse(any(e.kind == "reasoning" for e in evs))
        self.assertTrue("".join(e.text for e in evs if e.kind == "content").startswith("Direct line 0 value 0. "))
        self.assertEqual(len(eng.calls), 1)

    def test_think_budget_close_into_tool_call_and_effort_none(self):
        sp = self.tok.special_tokens
        # 1. Forced close followed by a [TOOL_CALLS]name[ARGS]{...} streams cleanly through NemoChonkRewriter
        long_think = [sp["[THINK]"]] + self.tok.encode("".join(f"Tool plan step {i} ok. " for i in range(110)))
        tool_ans = [sp["[TOOL_CALLS]"]] + self.tok.encode("run_cmd") + [sp["[ARGS]"]] + self.tok.encode('{"k": 1}')
        eng = BudgetMockEng(long_think, tool_ans, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc.think_budget = 32768
        m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "do it"}]}, nemochonk=True)
        ids, thinking, mnew = svc.prepare(m, t, kw, 2048)
        items = list(svc.run(ids, thinking, t, mnew, {"max_tokens": 2048}, cancel=threading.Event()))
        evs = [v for k, v in items if k == "event"]
        self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                         [("run_cmd", {"k": 1})])

        # 2. reasoning_effort="none" (enable_thinking=False -> mapped to "low") still parses [THINK]...[/THINK]Answer
        low_gen = [sp["[THINK]"]] + self.tok.encode("brief") + [sp["[/THINK]"]] + self.tok.encode("Hello!") + [sp["</s>"]]
        svc2 = Service(MockEng(low_gen), self.tok, self.tpl, model_name="nemochonk-nano-95b")
        m2, t2, kw2 = openai_to_messages({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"},
                                         nemochonk=True)
        ids2, thinking2, mnew2 = svc2.prepare(m2, t2, kw2, 128)
        items2 = list(svc2.run(ids2, thinking2, t2, mnew2, {}, cancel=threading.Event()))
        evs2 = [v for k, v in items2 if k == "event"]
        self.assertEqual("".join(e.text for e in evs2 if e.kind == "reasoning"), "brief")
        self.assertEqual("".join(e.text for e in evs2 if e.kind == "content"), "Hello!")

    def test_service_nothink_closes_think_block_for_answer_and_tools(self):
        # Even when a client passes enable_thinking=False / reasoning_effort="none" / Anthropic thinking.type="disabled",
        # NemoChonk's template still runs at reasoning_effort="low" and emits [THINK]...[/THINK] before the answer.
        # [/THINK] must close reasoning so content and [TOOL_CALLS] are not trapped in reasoning_content.
        sp = self.tok.special_tokens
        gen = ([sp["[THINK]"]] + self.tok.encode("brief") + [sp["[/THINK]"]] + self.tok.encode("42 ") +
               [sp["[TOOL_CALLS]"]] + self.tok.encode("ping") + [sp["[ARGS]"]] + self.tok.encode('{"x": 1}') +
               [sp["</s>"]])
        svc = Service(MockEng(gen), self.tok, self.tpl, model_name="nemochonk-nano-95b")
        for req_kind, req in (
            ("openai_enable_false", {"messages": [{"role": "user", "content": "hi"}],
                                     "chat_template_kwargs": {"enable_thinking": False}}),
            ("openai_effort_none", {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}),
            ("anthropic_disabled", {"messages": [{"role": "user", "content": "hi"}],
                                    "thinking": {"type": "disabled"}}),
        ):
            with self.subTest(case=req_kind):
                if req_kind.startswith("anthropic"):
                    m, t, kw = anthropic_to_messages(req, nemochonk=True)
                else:
                    m, t, kw = openai_to_messages(req, nemochonk=True)
                ids, thinking, mnew = svc.prepare(m, t, kw, 128)
                self.assertFalse(thinking)
                items = list(svc.run(ids, thinking, t, mnew, {}, cancel=threading.Event()))
                evs = [v for k, v in items if k == "event"]
                self.assertEqual("".join(e.text for e in evs if e.kind == "reasoning"), "brief")
                self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "42 ")
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                                 [("ping", {"x": 1})])

    def test_anthropic_tool_result_with_image_preserved(self):
        req = {
            "messages": [
                {"role": "user", "content": "check image"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "snap", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "ok"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "text", "text": "what is in it?"},
                ]},
            ],
        }
        msgs, _, _ = anthropic_to_messages(req, nemochonk=True)
        # Tool result stays a tool message, and the trailing user message keeps both image and text
        self.assertEqual(msgs[-2]["role"], "tool")
        self.assertEqual(msgs[-1]["role"], "user")
        kinds = [p["type"] for p in msgs[-1]["content"]]
        self.assertIn("image", kinds)
        self.assertIn("text", kinds)

    def test_rewriter_malformed_json_recovers_to_text(self):
        stream = '[TOOL_CALLS]broken_fn[ARGS]{not valid json} trailing text'
        p = OutputParser(thinking=False, nemochonk=True, stream_tools=True)
        evs = list(p.feed(stream)) + list(p.finish())
        content = "".join(e.text for e in evs if e.kind == "content")
        self.assertIn("trailing text", content)
        self.assertFalse(any(e.kind == "tool_call" for e in evs))

    def test_video_rejected_cleanly_before_template_render(self):
        import tempfile
        from serve import nemochonk_vision as NV
        with tempfile.TemporaryDirectory() as td:
            vis = NV.Vision(NV.Geometry(14, 2, 1540, 10, 12, 13), Path(td), lambda s: b"")
            for v in (vis, None):
                with self.subTest(vision=bool(v)):
                    svc = Service(MockEng([]), self.tok, self.tpl, model_name="nemochonk-nano-95b", vision=v)
                    req = {"messages": [{"role": "user", "content": [
                        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
                        {"type": "text", "text": "describe"},
                    ]}]}
                    m, t, kw = openai_to_messages(req, nemochonk=True)
                    with self.assertRaises(ValueError) as ctx:
                        svc.prepare(m, t, kw, 128)
                    self.assertIn("NemoChonk reads pictures, not videos", str(ctx.exception))

    def test_models_trained_context_folder_size_images_toggle_and_speculation(self):
        import tempfile
        from serve import models as M
        from serve.server import speculation_modes
        sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
        import make_tiny_gguf

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mdir = d / "Maya-L"
            vdir = d / "vision"
            mdir.mkdir()
            vdir.mkdir()
            s1 = mdir / "NemoChonk-Maya-L-00001-of-00002.gguf"
            s2 = mdir / "NemoChonk-Maya-L-00002-of-00002.gguf"
            mm = vdir / "mmproj-NemoChonk.gguf"
            make_tiny_gguf.write_tiny_gguf(s1, seed=0, mtp=True)
            s2.write_bytes(b"GGUF" + b"\x00" * 1000)
            mm.write_bytes(b"GGUF" + b"\x00" * 2000)
            cfg = {
                "exe": "build/maya-nemochonk",
                "backend": "cpu",
                "args": ["--serve", "--backend", "cpu", "--model", str(s1), "--mmproj", str(mm),
                         "--max-context", "16384", "--drafting", "auto"],
                "installer": {"family": "nemochonk", "nemochonk_quant": "maya-l"},
            }
            # Trained context read from GGUF header (1M in tiny gguf, not None)
            self.assertEqual(M.trained_context_of(cfg), 1048576)
            # Folder size sums all shards + mmproj
            want_bytes = s1.stat().st_size + s2.stat().st_size + mm.stat().st_size
            self.assertEqual(M.folder_size(None, cfg), want_bytes)
            # Toggle images off -> stashes mmproj_off, drops --mmproj; toggle back on -> restores --mmproj
            off_cfg = M.apply(cfg, {"images": False})
            self.assertNotIn("--mmproj", off_cfg["args"])
            self.assertEqual(off_cfg["mmproj_off"], str(mm))
            self.assertTrue(M.nemochonk_has_mmproj(off_cfg))
            self.assertTrue(M.choices(off_cfg)["images"])
            on_cfg = M.apply(off_cfg, {"images": True})
            self.assertEqual(on_cfg["args"][on_cfg["args"].index("--mmproj") + 1], str(mm))
            self.assertNotIn("mmproj_off", on_cfg)
            # Speculation modes respects INFO spec=none on nemochonk even with lookup=True
            self.assertEqual(speculation_modes({"engine_kind": "nemochonk", "spec": "none"}, lookup=True), [])
            self.assertEqual(speculation_modes({"engine_kind": "nemochonk", "spec": "mtp+lookup"}, lookup=True),
                             ["MTP", "Lookup"])

    def test_native_think_open_wiring_and_fallback(self):
        from serve.server import StrataEngine
        sp = self.tok.special_tokens
        gen = ([sp["[THINK]"]] + self.tok.encode("step one.") + [sp["[/THINK]"]] +
               self.tok.encode("Final answer.") + [sp["</s>"]])

        class CapturingEng(MockEng):
            def __init__(self, ids, info):
                super().__init__(ids)
                self.info = info
                self.calls = []

            def generate(self, ids, max_new, sampling, cancel):
                self.calls.append(dict(sampling or {}))
                yield from super().generate(ids, max_new, sampling, cancel)

        # Engine advertising think_open=1 (int, matching StrataEngine's INFO parser) receives native keys in one call.
        eng = CapturingEng(gen, {"engine_kind": "nemochonk", "think_open": 1, "think_soft": 1})
        svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc.think_budget = 16
        m, t, kw = openai_to_messages({"messages": [{"role": "user", "content": "hi"}]}, nemochonk=True)
        ids, thinking, mnew = svc.prepare(m, t, kw, 128)
        items = list(svc.run(ids, thinking, t, mnew, {}, cancel=threading.Event()))
        self.assertEqual(len(eng.calls), 1)
        call = eng.calls[0]
        self.assertNotIn("_think_nc", call)
        self.assertEqual(call.get("_think_open"), sp["[THINK]"])
        self.assertEqual(call.get("_think_end"), sp["[/THINK]"])
        self.assertGreater(call.get("_think_budget", 0), 0)
        keys = StrataEngine.sampling_keys(call)
        self.assertIn(f"think_open={sp['[THINK]']}", keys)
        self.assertIn(f"think_end={sp['[/THINK]']}", keys)
        evs = [v for k, v in items if k == "event"]
        self.assertEqual("".join(e.text for e in evs if e.kind == "content"), "Final answer.")

        # Older engine without think_open=1 falls back to _think_nc.
        eng_old = CapturingEng(gen, {"engine_kind": "nemochonk"})
        svc_old = Service(eng_old, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc_old.think_budget = 16
        list(svc_old.run(ids, thinking, t, mnew, {}, cancel=threading.Event()))
        self.assertIn("_think_nc", eng_old.calls[0])
        self.assertNotIn("_think_open", eng_old.calls[0])

        # _resumed_sampling adjusts _think_open cleanly across slice/resume boundaries.
        base = {"_think_budget": 10, "_think_soft": 6, "_think_open": sp["[THINK]"], "_think_end": sp["[/THINK]"],
                "_think_stops": [1, 2], "_engine_nc_soft": True}
        r_before = Service._resumed_sampling(base, [1, 2])
        self.assertEqual(r_before["_think_open"], sp["[THINK]"])
        self.assertEqual(r_before["_think_budget"], 10)
        self.assertTrue(r_before.get("_engine_nc_soft"))
        r_inside = Service._resumed_sampling(base, [1, sp["[THINK]"], 4, 5, 6])
        self.assertNotIn("_think_open", r_inside)
        self.assertEqual(r_inside["_think_budget"], 7)
        self.assertEqual(r_inside["_think_soft"], 3)
        self.assertTrue(r_inside.get("_engine_nc_soft"))
        r_closed = Service._resumed_sampling(base, [sp["[THINK]"], 4, sp["[/THINK]"], 9])
        self.assertNotIn("_think_open", r_closed)
        self.assertNotIn("_think_budget", r_closed)
        self.assertNotIn("_engine_nc_soft", r_closed)

        # Prompt already ending in [THINK] omits _think_open so the engine tracks think_budget immediately.
        eng_open = CapturingEng(gen[1:], {"engine_kind": "nemochonk", "think_open": 1, "think_soft": 1})
        svc_open = Service(eng_open, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc_open.think_budget = 16
        list(svc_open.run(ids + [sp["[THINK]"]], thinking, t, mnew, {}, cancel=threading.Event()))
        self.assertEqual(len(eng_open.calls), 1)
        self.assertNotIn("_think_open", eng_open.calls[0])
        self.assertEqual(eng_open.calls[0].get("_think_end"), sp["[/THINK]"])
        self.assertGreater(eng_open.calls[0].get("_think_budget", 0), 0)

    def test_per_request_thinking_budget_and_reasoning_budget(self):
        # Regression for #2109: per-request thinking_budget / reasoning_budget override the server budget
        # without mutating svc.think_budget, across both _think_nc and native think_open=1 paths.
        from serve.server import StrataEngine
        sp = self.tok.special_tokens
        long_think = [sp["[THINK]"]] + self.tok.encode(
            "".join(f"Step {i}: checking cache lock {i * 7 + 3} layout. " for i in range(120))
        )
        answer = self.tok.encode("Final implementation.")

        for field in ("thinking_budget", "reasoning_budget"):
            with self.subTest(path="server_nc", field=field):
                eng = BudgetMockEng(long_think, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
                svc = Service(eng, self.tok, self.tpl, model_name="nemochonk-nano-95b")
                svc.think_budget = 32768
                req = {"messages": [{"role": "user", "content": "LRU cache"}],
                       "reasoning_effort": "max", field: 256, "max_tokens": 3072}
                svc.check_request(req)
                m, t, kw = openai_to_messages(req, nemochonk=True)
                ids, thinking, mnew = svc.prepare(m, t, kw, 3072)
                items = list(svc.run(ids, thinking, t, mnew, req, cancel=threading.Event()))
                evs = [v for k, v in items if k == "event"]
                reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
                content = "".join(e.text for e in evs if e.kind == "content")
                self.assertEqual(content, "Final implementation.")
                self.assertTrue(reasoning.rstrip().endswith("."))
                # Soft budget was 256 (not 2303): reasoning closes near 256 tokens, well below 2303.
                self.assertGreaterEqual(len(self.tok.encode(reasoning)), 256)
                self.assertLess(len(self.tok.encode(reasoning)), 400)
                self.assertEqual(len(eng.calls), 2)
                self.assertEqual(eng.calls[0][2]["_think_nc"]["soft"], 256)
                self.assertEqual(eng.calls[0][2]["_think_nc"]["hard"], 768)
                self.assertEqual(svc.think_budget, 32768)

        # Native think_open=1 engine receives think_soft=256 think_budget=768 (not 2303)
        class CapturingEng(MockEng):
            def __init__(self, ids):
                super().__init__(ids)
                self.info = {"engine_kind": "nemochonk", "think_open": 1, "think_soft": 1}
                self.calls = []

            def generate(self, ids, max_new, sampling, cancel):
                self.calls.append(dict(sampling or {}))
                yield from super().generate(ids, max_new, sampling, cancel)

        class TokWithVocab(NemoTok):
            tokens = [bytes([i]).decode("latin-1") for i in range(256)] + list(NemoTok.SPECIALS)

        tok_vocab = TokWithVocab()
        for field in ("thinking_budget", "reasoning_budget"):
            with self.subTest(path="native_think_open", field=field):
                eng = CapturingEng([sp["[THINK]"]] + tok_vocab.encode("ok.") + [sp["[/THINK]"]] + answer + [sp["</s>"]])
                svc = Service(eng, tok_vocab, self.tpl, model_name="nemochonk-nano-95b")
                svc.think_budget = 32768
                req = {"messages": [{"role": "user", "content": "LRU cache"}],
                       "reasoning_effort": "max", field: 256, "max_tokens": 3072}
                svc.check_request(req)
                m, t, kw = openai_to_messages(req, nemochonk=True)
                ids, thinking, mnew = svc.prepare(m, t, kw, 3072)
                list(svc.run(ids, thinking, t, mnew, req, cancel=threading.Event()))
                self.assertEqual(eng.calls[0]["_think_soft"], 256)
                self.assertEqual(eng.calls[0]["_think_budget"], 768)
                keys = StrataEngine.sampling_keys(eng.calls[0])
                self.assertIn("think_soft=256", keys)
                self.assertIn("think_budget=768", keys)
                self.assertEqual(svc.think_budget, 32768)

    def test_per_request_budget_uncapped_zero_and_answer_reserve(self):
        sp = self.tok.special_tokens
        long_think = [sp["[THINK]"]] + self.tok.encode(
            "".join(f"Step {i}: checking component {i * 7 + 3} layout. " for i in range(120))
        )
        answer = self.tok.encode("Done.")

        # 1. Explicit per-request thinking_budget applies even when max_tokens is omitted (uncapped request)
        eng1 = BudgetMockEng(long_think, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc1 = Service(eng1, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc1.think_budget = 32768
        req1 = {"messages": [{"role": "user", "content": "hi"}], "thinking_budget": 256}
        svc1.check_request(req1)
        m, t, kw = openai_to_messages(req1, nemochonk=True)
        ids, thinking, mnew = svc1.prepare(m, t, kw, None)
        items1 = list(svc1.run(ids, thinking, t, mnew, req1, cancel=threading.Event()))
        self.assertEqual(len(eng1.calls), 2)
        self.assertEqual(eng1.calls[0][2]["_think_nc"]["soft"], 256)
        self.assertEqual("".join(v.text for k, v in items1 if k == "event" and v.kind == "content"), "Done.")

        # 2. Explicit thinking_budget=0 disables the budget for that request even when capped and server budget > 0
        full = long_think[:120] + [sp["[/THINK]"]] + answer
        eng2 = BudgetMockEng(full, self.tok.encode("WRONG"), think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc2 = Service(eng2, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc2.think_budget = 32768
        req2 = {"messages": [{"role": "user", "content": "hi"}], "thinking_budget": 0, "max_tokens": 3072}
        svc2.check_request(req2)
        ids2, thinking2, mnew2 = svc2.prepare(m, t, kw, 3072)
        items2 = list(svc2.run(ids2, thinking2, t, mnew2, req2, cancel=threading.Event()))
        self.assertEqual(len(eng2.calls), 1)
        self.assertNotIn("_think_nc", eng2.calls[0][2])
        self.assertEqual("".join(v.text for k, v in items2 if k == "event" and v.kind == "content"), "Done.")

        # 3. Explicit answer_reserve controls the reserved tail within max_tokens
        eng3 = BudgetMockEng(long_think, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc3 = Service(eng3, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc3.think_budget = 32768
        req3 = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3072, "answer_reserve": 1024}
        svc3.check_request(req3)
        list(svc3.run(ids2, thinking2, t, mnew2, req3, cancel=threading.Event()))
        self.assertEqual(eng3.calls[0][2]["_think_nc"]["soft"], 2047)
        self.assertEqual(eng3.calls[0][2]["_think_nc"]["hard"], 2559)

        # 4. answer_reserve works even when server think_budget is 0
        eng4 = BudgetMockEng(long_think, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc4 = Service(eng4, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc4.think_budget = 0
        req4 = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8192, "answer_reserve": 2048}
        svc4.check_request(req4)
        ids4, thinking4, mnew4 = svc4.prepare(m, t, kw, 8192)
        list(svc4.run(ids4, thinking4, t, mnew4, req4, cancel=threading.Event()))
        self.assertEqual(eng4.calls[0][2]["_think_nc"]["soft"], 6143)

        # 5. answer_reserve=0 lets explicit thinking_budget exceed the default 1/4 reserve cap
        eng5 = BudgetMockEng(long_think, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc5 = Service(eng5, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc5.think_budget = 32768
        req5 = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3072,
                "thinking_budget": 2500, "answer_reserve": 0}
        svc5.check_request(req5)
        list(svc5.run(ids2, thinking2, t, mnew2, req5, cancel=threading.Event()))
        self.assertEqual(eng5.calls[0][2]["_think_nc"]["soft"], 2500)

        # 6. GLM-5.3 think_budget_max must not raise an explicit per-request thinking_budget
        eng6 = BudgetMockEng(long_think, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc6 = Service(eng6, self.tok, self.tpl, model_name="nemochonk-nano-95b")
        svc6.think_budget = 32768
        svc6.think_budget_max = 65536
        req6 = {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "max",
                "thinking_budget": 256, "max_tokens": 3072}
        svc6.check_request(req6)
        list(svc6.run(ids2, thinking2, t, mnew2, req6, cancel=threading.Event()))
        self.assertEqual(eng6.calls[0][2]["_think_nc"]["soft"], 256)

    def test_per_request_budget_http_chat_and_responses(self):
        # End-to-end HTTP test mirroring #2109: control gets 2303, thinking_budget/reasoning_budget=256 get 256,
        # server /api/thinking-budget stays 32768, invalid budget returns HTTP 400.
        import urllib.error
        import urllib.request
        from serve.server import serve
        sp = self.tok.special_tokens
        long_think = [sp["[THINK]"]] + self.tok.encode(
            "".join(f"Step {i}: checking cache lock {i * 7 + 3} layout. " for i in range(120))
        )
        answer = self.tok.encode("LRU answer.")
        eng = BudgetMockEng(long_think, answer, think_end_id=sp["[/THINK]"], eos_id=sp["</s>"])
        svc = Service(eng, self.tok, self.tpl, model_name="mistral-5-nano-maya-l-128k")
        svc.think_budget = 32768
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def req_json(path, payload=None):
            data = None if payload is None else json.dumps(payload).encode("utf-8")
            r = urllib.request.Request(
                base + path, data=data,
                headers={"Content-Type": "application/json"} if data is not None else {},
            )
            try:
                with urllib.request.urlopen(r, timeout=15) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read().decode("utf-8"))

        try:
            code, tb0 = req_json("/api/thinking-budget")
            self.assertEqual(code, 200)
            self.assertEqual(tb0["budget"], 32768)

            base_body = {
                "model": "mistral-5-nano-maya-l-128k",
                "messages": [{"role": "user", "content": "Design an LRU cache."}],
                "reasoning_effort": "max",
                "max_tokens": 3072,
                "stream": False,
            }
            for extra, expected_soft in (
                ({}, 2303),
                ({"thinking_budget": 256}, 256),
                ({"reasoning_budget": 256}, 256),
                ({"answer_reserve": 1024}, 2047),
            ):
                eng.calls.clear()
                code, body = req_json("/v1/chat/completions", {**base_body, **extra})
                self.assertEqual(code, 200, body)
                self.assertEqual(body["choices"][0]["message"]["content"], "LRU answer.")
                self.assertEqual(eng.calls[0][2]["_think_nc"]["soft"], expected_soft)

            # /v1/responses also honors per-request thinking_budget
            eng.calls.clear()
            code, rbody = req_json("/v1/responses", {
                "model": "mistral-5-nano-maya-l-128k",
                "input": "Design an LRU cache.",
                "max_output_tokens": 3072,
                "thinking_budget": 256,
            })
            self.assertEqual(code, 200, rbody)
            self.assertEqual(eng.calls[0][2]["_think_nc"]["soft"], 256)

            # Invalid value fails fast with HTTP 400
            code, err = req_json("/v1/chat/completions", {**base_body, "thinking_budget": -10})
            self.assertEqual(code, 400, err)

            # Server-wide budget remains untouched
            code, tb1 = req_json("/api/thinking-budget")
            self.assertEqual(code, 200)
            self.assertEqual(tb1["budget"], 32768)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_per_request_budget_validation_and_responses_passthrough(self):
        from serve.responses import normalize_request
        svc = Service(MockEng([]), self.tok, self.tpl, model_name="nemochonk-nano-95b")
        # Matching aliases and integral floats are accepted and normalized to int
        ok = {"thinking_budget": 256.0, "reasoning_budget": 256, "answer_reserve": 512.0}
        svc.check_request(ok)
        self.assertEqual(ok["thinking_budget"], 256)
        self.assertEqual(ok["reasoning_budget"], 256)
        self.assertEqual(ok["answer_reserve"], 512)
        # Invalid types, ranges, or conflicting aliases raise ValueError (HTTP 400)
        for bad in (
            {"thinking_budget": True},
            {"thinking_budget": -1},
            {"thinking_budget": 12.5},
            {"thinking_budget": "256"},
            {"thinking_budget": float("nan")},
            {"thinking_budget": float("inf")},
            {"thinking_budget": 300000},
            {"reasoning_budget": -5},
            {"answer_reserve": True},
            {"answer_reserve": -1},
            {"answer_reserve": 300000},
            {"thinking_budget": 256, "reasoning_budget": 512},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    svc.check_request(dict(bad))
        # Responses API accepts and forwards per-request budget and reserve fields
        norm = normalize_request({"input": "hi", "max_output_tokens": 3072,
                                  "thinking_budget": 256, "answer_reserve": 512})
        self.assertEqual(norm["thinking_budget"], 256)
        self.assertEqual(norm["answer_reserve"], 512)


if __name__ == "__main__":
    unittest.main()
