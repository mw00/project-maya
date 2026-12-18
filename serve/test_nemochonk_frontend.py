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
            self.assertEqual(cap_inline["draft"], ["auto", "mtp", "none"])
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
            self.assertEqual(cap_sidecar["draft"], ["auto", "mtp", "none"])
            self.assertFalse(cap_sidecar["images"])

            # Case 3: Plain trunk without MTP
            d3 = d / "nomtp"
            d3.mkdir()
            plain = d3 / "NemoChonk-plain.gguf"
            make_tiny_gguf.write_tiny_gguf(plain, seed=0, mtp=False)
            cfg_plain = {"exe": "build/maya-nemochonk", "args": ["--serve", "--model", str(plain)]}
            self.assertFalse(M.nemochonk_has_mtp(cfg_plain))
            self.assertEqual(M._choices(cfg_plain)["draft"], ["none"])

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


if __name__ == "__main__":
    unittest.main()
