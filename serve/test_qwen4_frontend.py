"""serve/test_qwen4_frontend.py - Qwen4-35B-A3B's chat template (its GGUF's, tools/qwen4/chat_template.jinja): the
renders of the engine's own server (tools/qwen4_mtp/chat_golden.json), its four effort levels in the server's
words and a request's, and the thinking of earlier turns.
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, TemplateError, effort_kwargs, openai_to_messages  # noqa: E402

TPL = ROOT / "tools" / "qwen4" / "chat_template.jinja"
GOLDEN = json.loads((ROOT / "tools" / "qwen4_mtp" / "chat_golden.json").read_text(encoding="utf-8"))
HI = [{"role": "user", "content": "Hi"}]


def engine_client():
    """The server's engine client - the class that writes the GEN line and the control lines - found by what it does."""
    from serve import server
    found = [c for c in vars(server).values()
             if isinstance(c, type) and "sampling_keys" in vars(c) and callable(getattr(c, "command", None))]
    if len(found) != 1:
        raise RuntimeError(f"serve/server.py: {len(found)} classes write GEN lines, not one")
    return found[0]


class Qwen4Template(unittest.TestCase):
    def setUp(self):
        self.tpl = ChatTemplate(TPL)

    def test_known(self):
        self.assertEqual((self.tpl.qwen4, self.tpl.qwen, self.tpl.keeps_thinking), (True, False, True))

    def test_own_server_renders(self):
        """Each client effort word, a history with reasoning, tool calls and a result: the golden bytes."""
        self.assertEqual(len(GOLDEN), 12)
        for c in GOLDEN:
            with self.subTest(case=c["name"]):
                got = self.tpl.render([dict(m) for m in c["messages"]], tools=c.get("tools"),
                                      **effort_kwargs(c["effort"]))
                self.assertEqual(got, c["rendered"])

    def test_levels(self):
        """The server's levels in the template's words; auto is the template's own default, high."""
        for word, level in (("none", "off"), ("low", "low"), ("medium", "high"), ("high", "high"), ("max", "xhigh"),
                            ("xhigh", "xhigh"), ("auto", "high"), (None, "high")):
            with self.subTest(word=word):
                out = self.tpl.render(HI, **effort_kwargs(word))
                self.assertTrue(out.startswith(f"<|im_start|>system\nReasoning effort is set to {level}.<|im_end|>"))
                self.assertTrue(out.endswith("<|im_start|>assistant\n<think>" + ("</think>" if level == "off" else "")))
                self.assertEqual(self.tpl.opens_thinking(out), level != "off")

    def test_a_requests_template_kwargs(self):
        """chat_template_kwargs in the template's own words: off, medium (its high), xhigh; thinking off with an
        effort is the template's error."""
        for ctk, level in (({"reasoning_effort": "off"}, "off"), ({"reasoning_effort": "medium"}, "high"),
                           ({"reasoning_effort": "xhigh"}, "xhigh")):
            with self.subTest(ctk=ctk):
                msgs, tools, kw = openai_to_messages({"messages": HI, "chat_template_kwargs": ctk}, qwen4=True)
                self.assertIn(f"Reasoning effort is set to {level}.", self.tpl.render(msgs, tools=tools, **kw))
        msgs, tools, kw = openai_to_messages({"messages": HI, "chat_template_kwargs": {
            "enable_thinking": False, "reasoning_effort": "high"}}, qwen4=True)
        with self.assertRaisesRegex(TemplateError, "Conflicting thinking settings"):
            self.tpl.render(msgs, tools=tools, **kw)

    def test_earlier_thinking_kept(self):
        msgs = [{"role": "user", "content": "1+1?"}, {"role": "assistant", "reasoning_content": "Add.", "content": "2"},
                {"role": "user", "content": "2+2?"}]
        self.assertIn("<|im_start|>assistant\n<think>Add.</think>2<|im_end|>", self.tpl.render(msgs))

    def test_generation_blocks(self):
        """A template's {% generation %} block renders its body (transformers' assistant-mask tag)."""
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "chat_template.jinja"
            p.write_text("{% for m in messages %}{% generation %}[{{ m.content }}]{% endgeneration %}{% endfor %}",
                         encoding="utf-8")
            self.assertEqual(ChatTemplate(p).render(HI, add_generation_prompt=False), "[Hi]")


class Qwen4Loop(unittest.TestCase):
    """With its Loop loaded (the engine's INFO loop_passes of 2 or more), a Qwen4 request without thinking runs the
    stock single pass, as the engine's own server runs it (loop_direct_t1): its GEN line says loop_passes=1."""

    def run_one(self, req, info, template=TPL):
        from serve.server import MockEngine, Service
        from serve.test_prompt_memo import MODELS, make_tokenizer
        _, pre, control, user = MODELS["qwen"]
        tok = make_tokenizer(pre, control, user)

        class Seen(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.seen = dict(sampling or {})
                yield from super().generate(ids, max_new, sampling, cancel, embeddings)

        eng = Seen(tok, "ok")
        eng.info.update(info)
        svc = Service(eng, tok, ChatTemplate(template))
        msgs, tools, kw = openai_to_messages({"messages": HI, **req})
        ids, thinking, max_new = svc.prepare(msgs, tools, kw, 64)
        for _ in svc.run(ids, thinking, tools, max_new, {}, threading.Event()):
            pass
        return eng.seen

    def test_a_request_without_thinking_runs_one_pass(self):
        client = engine_client()
        for req in ({"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}):
            with self.subTest(req=req):
                seen = self.run_one(req, {"loop_passes": 2})
                self.assertEqual(seen.get("_loop_passes"), 1)
                self.assertIn(" loop_passes=1", client.sampling_keys(seen))
                self.assertIn(" loop_passes=1", client.sampling_keys({**seen, "temperature": 0}))

    def test_thinking_no_loop_or_another_model_runs_as_loaded(self):
        client = engine_client()
        qwen38 = ROOT / "serve" / "chat_template.jinja"
        for req, info, tpl in (({}, {"loop_passes": 3}, TPL), ({"reasoning_effort": "high"}, {"loop_passes": 2}, TPL),
                               ({"reasoning_effort": "none"}, {}, TPL),
                               ({"reasoning_effort": "none"}, {"loop_passes": 2}, qwen38)):
            with self.subTest(req=req, info=info, tpl=tpl.name):
                seen = self.run_one(req, info, tpl)
                self.assertNotIn("_loop_passes", seen)
                self.assertNotIn("loop_passes", client.sampling_keys(seen))

    def test_the_engine_reads_the_key(self):
        src = (ROOT / "src" / "qwen" / "program" / "generate.cpp").read_text(encoding="utf-8", errors="replace")
        self.assertIn('else if (key == "loop_passes")', src)
        self.assertIn('" loop_passes=%d loop_cd_omega=%g loop_cd_thinking=%d"', src)      # (its INFO line)


if __name__ == "__main__":
    unittest.main()
