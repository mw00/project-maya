"""serve/test_nemochonk_frontend.py - NemoChonk chat template (tools/nemochonk/chat_template.jinja),
thinking levels, tool call parsing ([TOOL_CALLS]name[ARGS]{...}), [THINK]/[/THINK] handling,
response_format in [MODEL_SETTINGS], and Service integration.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, OutputParser, _strip_nemochonk_thinking, anthropic_to_messages, openai_to_messages  # noqa: E402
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

    def test_issue_2235_array_args_missing_brace_control_chars_and_multi_calls(self):
        # Issue #2235: non-string values (arrays/objects/primitives) must not silently collapse to {}
        # when the closing brace is missing at EOS, before a second [TOOL_CALLS], or when a command
        # string inside an array contains literal control characters like newline or tab.
        cases = [
            (
                "missing_closing_brace_array",
                'I will inspect the workspace.[TOOL_CALLS]run_commands[ARGS]{"commands": ["pwd && ls -la"]\n',
                "I will inspect the workspace.",
                [("run_commands", {"commands": ["pwd && ls -la"]})],
            ),
            (
                "literal_newline_and_tab_in_array_string",
                'Running script.[TOOL_CALLS]run_commands[ARGS]{"commands": ["printf a\n\tprintf b"]}',
                "Running script.",
                [("run_commands", {"commands": ["printf a\n\tprintf b"]})],
            ),
            (
                "two_calls_second_missing_brace",
                'Checking both.[TOOL_CALLS]run_commands[ARGS]{"commands": ["pwd"]}'
                '[TOOL_CALLS]run_commands[ARGS]{"commands": ["git status"]',
                "Checking both.",
                [("run_commands", {"commands": ["pwd"]}), ("run_commands", {"commands": ["git status"]})],
            ),
            (
                "two_calls_first_missing_brace_before_second",
                'Checking both.[TOOL_CALLS]run_commands[ARGS]{"commands": ["pwd"]'
                '[TOOL_CALLS]run_commands[ARGS]{"commands": ["git status"]}',
                "Checking both.",
                [("run_commands", {"commands": ["pwd"]}), ("run_commands", {"commands": ["git status"]})],
            ),
            (
                "primitive_missing_closing_brace_at_eof",
                'Counting.[TOOL_CALLS]step[ARGS]{"n": 42',
                "Counting.",
                [("step", {"n": 42})],
            ),
            (
                "legitimate_empty_args_call",
                'Done.[TOOL_CALLS]submit_and_exit[ARGS]{}',
                "Done.",
                [("submit_and_exit", {})],
            ),
        ]
        for label, stream, exp_content, exp_calls in cases:
            for chunk in (1, 3, 11, len(stream)):
                with self.subTest(case=label, chunk=chunk):
                    p = OutputParser(thinking=False, nemochonk=True, stream_tools=True)
                    evs = []
                    for i in range(0, len(stream), chunk):
                        evs.extend(p.feed(stream[i:i + chunk]))
                    evs.extend(p.finish())
                    self.assertEqual("".join(e.text for e in evs if e.kind == "content"), exp_content)
                    self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], exp_calls)

    def test_issue_2235_broken_call_never_fabricates_empty_arguments(self):
        # A truncated or syntactically broken call before any value parses must fall back to text,
        # never emit a silent ToolCall with arguments={}.
        for bad in (
            'Let me run it.[TOOL_CALLS]run_commands[ARGS]{"commands": ["unterminated',
            'Let me run it.[TOOL_CALLS]run_commands[ARGS]{"commands" ["pwd"]}',
        ):
            for chunk in (1, 5, len(bad)):
                with self.subTest(bad=bad, chunk=chunk):
                    p = OutputParser(thinking=False, nemochonk=True, stream_tools=True)
                    evs = []
                    for i in range(0, len(bad), chunk):
                        evs.extend(p.feed(bad[i:i + chunk]))
                    evs.extend(p.finish())
                    self.assertEqual([e for e in evs if e.kind == "tool_call"], [])
                    self.assertIn("run_commands", "".join(e.text for e in evs if e.kind == "content"))

    def test_issue_2235_openai_and_anthropic_streams_preserve_arguments(self):
        from serve.server import anthropic_events, openai_chunks
        sp = self.tok.special_tokens
        gen = (
            [sp["[THINK]"]] + self.tok.encode("Plan: run pwd and echo") + [sp["[/THINK]"]] +
            self.tok.encode("Running commands now.") +
            [sp["[TOOL_CALLS]"]] + self.tok.encode("run_commands") + [sp["[ARGS]"]] +
            self.tok.encode('{"commands": ["pwd\nls"]') +
            [sp["</s>"]]
        )
        svc = Service(MockEng(gen), self.tok, self.tpl, model_name="nemochonk-nano-95b")
        req = {
            "messages": [{"role": "user", "content": "check"}],
            "tools": [{"type": "function", "function": {
                "name": "run_commands",
                "parameters": {"type": "object", "properties": {"commands": {"type": "array", "items": {"type": "string"}}}},
            }}],
            "stream": True,
        }
        m, t, kw = openai_to_messages(req, nemochonk=True)
        ids, thinking, mnew = svc.prepare(m, t, kw, 256)

        # OpenAI /v1/chat/completions stream
        chunks = [c for c in openai_chunks(svc, req, ids, thinking, t, mnew, threading.Event()) if c is not None]
        arg_parts = []
        names = []
        for c in chunks:
            for tc in (c["choices"][0]["delta"].get("tool_calls") or []):
                fn = tc.get("function") or {}
                if fn.get("name"):
                    names.append(fn["name"])
                if "arguments" in fn:
                    arg_parts.append(fn["arguments"])
        self.assertEqual(names, ["run_commands"])
        self.assertEqual(json.loads("".join(arg_parts)), {"commands": ["pwd\nls"]})

        # Anthropic /v1/messages stream
        evs = [e for e in anthropic_events(svc, {"model": "nemochonk-nano-95b"}, ids, thinking, t, mnew, threading.Event())
               if e is not None]
        json_parts = [e[1]["delta"]["partial_json"] for e in evs
                      if e[0] == "content_block_delta" and e[1]["delta"].get("type") == "input_json_delta"]
        tool_starts = [e[1]["content_block"]["name"] for e in evs
                       if e[0] == "content_block_start" and e[1]["content_block"].get("type") == "tool_use"]
        self.assertEqual(tool_starts, ["run_commands"])
        self.assertEqual(json.loads("".join(json_parts)), {"commands": ["pwd\nls"]})

    def test_issue_2290_malformed_call_preserves_sibling_valid_calls(self):
        # Issue #2290: a malformed JSON argument (e.g. a stray key inside an array) in one [TOOL_CALLS]
        # must not swallow subsequent valid [TOOL_CALLS] in the same turn.
        stream = (
            "I will inspect the parser."
            '[TOOL_CALLS]run_commands[ARGS]{"commands": ["pwd", "description": "Inspect layout"]}'
            '[TOOL_CALLS]read_files[ARGS]{"files": [{"path": "src/a.py"}, {"path": "src/b.py"}]}'
            '[TOOL_CALLS]run_commands[ARGS]{"commands": ["git status"]}'
        )
        expected_calls = [
            ("read_files", {"files": [{"path": "src/a.py"}, {"path": "src/b.py"}]}),
            ("run_commands", {"commands": ["git status"]}),
        ]
        for chunk in (1, 3, 17, len(stream)):
            with self.subTest(chunk=chunk):
                p = OutputParser(thinking=False, nemochonk=True, stream_tools=True)
                evs = []
                for i in range(0, len(stream), chunk):
                    evs.extend(p.feed(stream[i:i + chunk]))
                evs.extend(p.finish())
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                                 expected_calls)
                content = "".join(e.text for e in evs if e.kind == "content")
                self.assertIn("I will inspect the parser.", content)
                self.assertIn("run_commands", content)
                self.assertNotIn("read_files", content)

        # Truncated string inside a broken call before a valid sibling (missing closing brace at EOF)
        # still recovers the valid sibling at finish(), while a valid array string containing literal
        # "[TOOL_CALLS]" stays intact across single-char streaming.
        trunc = (
            '[TOOL_CALLS]run_commands[ARGS]{"commands": ["unterminated'
            '[TOOL_CALLS]read_files[ARGS]{"files": [{"path": "src/a.py"}]'
        )
        for chunk in (1, 7, len(trunc)):
            with self.subTest(case="trunc", chunk=chunk):
                p = OutputParser(thinking=False, nemochonk=True, stream_tools=True)
                evs = []
                for i in range(0, len(trunc), chunk):
                    evs.extend(p.feed(trunc[i:i + chunk]))
                evs.extend(p.finish())
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                                 [("read_files", {"files": [{"path": "src/a.py"}]})])

        quoted = '[TOOL_CALLS]run_commands[ARGS]{"commands": ["echo [TOOL_CALLS]"]}'
        for chunk in (1, 5, len(quoted)):
            with self.subTest(case="quoted", chunk=chunk):
                p = OutputParser(thinking=False, nemochonk=True, stream_tools=True)
                evs = []
                for i in range(0, len(quoted), chunk):
                    evs.extend(p.feed(quoted[i:i + chunk]))
                evs.extend(p.finish())
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                                 [("run_commands", {"commands": ["echo [TOOL_CALLS]"]})])


class NemochonkThinkStripLinear(unittest.TestCase):
    """Strip [THINK]...[/THINK] (+ trailing whitespace) exactly as the old regex did, in linear time (an unclosed
    run of [THINK] tags was quadratic in the request path)."""

    def test_same_result_as_the_regex(self):
        strip = _strip_nemochonk_thinking
        self.assertEqual(strip("[THINK]plan[/THINK]Answer"), "Answer")
        self.assertEqual(strip("a[THINK]x[/THINK] \n\tb"), "ab")
        self.assertEqual(strip("[THINK]a[THINK]b[/THINK]c"), "c")
        self.assertEqual(strip("[THINK]a[/THINK] [THINK]b[/THINK]"), "")
        self.assertEqual(strip("x[/THINK]y[THINK]z[/THINK]w"), "x[/THINK]yw")
        self.assertEqual(strip("[THINK]no close"), "[THINK]no close")
        self.assertEqual(strip("[/THINK] stray"), "[/THINK] stray")
        parts = strip([{"type": "text", "text": "[THINK]t[/THINK]hi"}, {"type": "image", "url": "x"},
                       {"type": "text", "text": "[THINK]t[/THINK]"}])
        self.assertEqual(parts, [{"type": "text", "text": "hi"}, {"type": "image", "url": "x"}])

    def test_unclosed_run_is_linear(self):
        big = "[THINK]" * 8000                       # 56 KB; the old regex took ~1.5 s
        t0 = time.perf_counter()
        self.assertEqual(_strip_nemochonk_thinking(big), big)
        self.assertLess(time.perf_counter() - t0, 0.5)


if __name__ == "__main__":
    unittest.main()
