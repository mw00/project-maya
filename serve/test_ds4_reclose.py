"""DeepSeek closes its thinking twice (#1392): the text between the two closes is reasoning, not the answer.

No model or GPU: the engine emits fixed token sequences through DeepSeek's real template.
Run with python -m unittest serve.test_ds4_reclose -v.
"""
from __future__ import annotations

import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import server as S
from serve.frontend import ChatTemplate, Event, openai_to_messages
from serve.server import Service
from serve.test_deepseek_tool_block import DsmlEngine, call
from serve.test_loop_guard import DeepTok, DS_EOS

ROOT = Path(__file__).resolve().parents[1]
TOOLS = [{"type": "function", "function": {"name": "bash", "description": "run a command", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]


def run(script, thinking=True, hold=None, tools=False):
    tok = DeepTok()
    eng = DsmlEngine(tok, [tok.encode(script + DS_EOS, parse_special=True)])
    svc = Service(eng, tok, ChatTemplate(ROOT / "tools/ds4/chat_template.jinja"))
    req = {"messages": [{"role": "user", "content": "hi"}]}
    if tools:
        req["tools"] = TOOLS
    messages, tls, kwargs = openai_to_messages(req)
    kwargs.update(reasoning_effort="medium" if thinking else "none", enable_thinking=thinking)
    ids, actual, max_new = svc.prepare(messages, tls, kwargs, 3000)
    assert bool(actual) == thinking
    with mock.patch.object(S, "THINK_RECLOSE_HOLD", S.THINK_RECLOSE_HOLD if hold is None else hold):
        items = list(svc.run(ids, actual, tls, max_new, {}, threading.Event()))
    assert not [k for k, _ in items if k not in ("event", "done", "ping")], items
    evs = [v for k, v in items if k == "event"]
    done = [v for k, v in items if k == "done"][-1]
    text = lambda kind: "".join(e.text or "" for e in evs if e.kind == kind)
    return text("reasoning"), text("content"), [e.kind for e in evs if e.kind.startswith("tool")], done


class Reclose(unittest.TestCase):
    def test_one_close_is_unchanged(self):
        # the usual turn: the same reasoning, answer and figures with the hold as without it
        script = "Let me think about it.</think>The answer is 4. It follows from 2 + 2."
        on, off = run(script), run(script, hold=0)
        self.assertEqual(on, off)
        self.assertEqual(on[:2], ("Let me think about it.", "The answer is 4. It follows from 2 + 2."))

    def test_second_close_moves_the_text_between_to_the_reasoning(self):
        script = "First thoughts.</think>Wait, check the edge case too.</think>The answer is 4."
        r, c, _, done = run(script)
        self.assertEqual(r, "First thoughts.Wait, check the edge case too.")
        self.assertEqual(c, "The answer is 4.")
        r0, c0, _, done0 = run(script, hold=0)      # without the hold: the old output (the leak, no tag)
        self.assertEqual((r0, c0), ("First thoughts.", "Wait, check the edge case too.The answer is 4."))
        self.assertEqual(done["completion_tokens"], done0["completion_tokens"])
        self.assertGreater(done["reasoning_tokens"], done0["reasoning_tokens"])
        self.assertLessEqual(done["reasoning_tokens"], done["completion_tokens"])

    def test_three_closes(self):
        r, c, _, _ = run("A.</think>B.</think>C.</think>Answer.")
        self.assertEqual((r, c), ("A.B.C.", "Answer."))

    def test_a_leak_longer_than_the_hold_stays_the_answer(self):
        leak = "x" * 50
        r, c, _, _ = run(f"A.</think>{leak}</think>Answer.", hold=20)
        self.assertEqual((r, c), ("A.", leak + "Answer."))

    def test_a_call_after_the_close_releases_the_text(self):
        script = "Plan.</think>Running it." + call("ls")
        on, off = run(script, tools=True), run(script, tools=True, hold=0)
        self.assertEqual(on, off)
        self.assertIn("tool_call", on[2])
        self.assertEqual(on[1], "Running it.")

    def test_thinking_off_is_unchanged(self):
        script = "Answer one.</think>Answer two."
        self.assertEqual(run(script, thinking=False), run(script, thinking=False, hold=0))


class Wrapper(unittest.TestCase):
    """reclose_as_reasoning on its own items."""

    def items(self, *xs, limit=100):
        def gen():
            yield from xs
        return list(S.reclose_as_reasoning(gen(), limit))

    def test_markers_never_leave_and_done_flushes(self):
        out = self.items((S.THINK_CLOSED, 3), ("event", Event("content", "abc")), ("done", {"reasoning_tokens": 3,
                                                                                            "completion_tokens": 9}))
        self.assertEqual([k for k, _ in out], ["event", "done"])
        self.assertEqual(out[0][1].kind, "content")
        self.assertEqual(out[1][1]["reasoning_tokens"], 3)

    def test_pings_pass_while_held(self):
        out = self.items((S.THINK_CLOSED, 1), ("event", Event("content", "a")), ("ping", {}),
                         (S.THINK_CLOSED, 4), ("event", Event("content", "b")),
                         ("done", {"reasoning_tokens": 1, "completion_tokens": 6}))
        self.assertEqual([(k, getattr(v, "kind", None)) for k, v in out],
                         [("ping", None), ("event", "reasoning"), ("event", "content"), ("done", None)])
        self.assertEqual(out[-1][1]["reasoning_tokens"], 4)

    def test_new_thinking_releases_and_rearms(self):
        out = self.items((S.THINK_CLOSED, 1), ("event", Event("content", "a")), ("event", Event("reasoning", "r")),
                         (S.THINK_CLOSED, 5), ("event", Event("content", "b")), (S.THINK_CLOSED, 7),
                         ("event", Event("content", "c")))
        self.assertEqual([(v.kind, v.text) for _, v in out],
                         [("content", "a"), ("reasoning", "r"), ("reasoning", "b"), ("content", "c")])


if __name__ == "__main__":
    unittest.main()
