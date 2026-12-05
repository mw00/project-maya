"""serve/test_qwen4_frontend.py - Qwen4-35B-A3B's chat template (its GGUF's, tools/qwen4/chat_template.jinja): the
renders of Strata v0.2.26's server (tools/qwen4_strata/chat_golden.json), its four effort levels in the server's
words and a request's, and the thinking of earlier turns.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from serve.frontend import ChatTemplate, TemplateError, effort_kwargs, openai_to_messages  # noqa: E402

TPL = ROOT / "tools" / "qwen4" / "chat_template.jinja"
GOLDEN = json.loads((ROOT / "tools" / "qwen4_strata" / "chat_golden.json").read_text(encoding="utf-8"))
HI = [{"role": "user", "content": "Hi"}]


class Qwen4Template(unittest.TestCase):
    def setUp(self):
        self.tpl = ChatTemplate(TPL)

    def test_known(self):
        self.assertEqual((self.tpl.qwen4, self.tpl.qwen, self.tpl.keeps_thinking), (True, False, True))

    def test_strata_renders(self):
        """Each client effort word, a history with reasoning, tool calls and a result: Strata's bytes."""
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


if __name__ == "__main__":
    unittest.main()
