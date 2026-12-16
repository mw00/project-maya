# Project Maya - qwen4moe
"""serve/test_qwen4moe_shared.py - the restore points the server asks maya-qwen4moe to keep for a Qwen4 prompt (GEN
marks, tail and shared: docs/qwen4moe/PROTOCOL.md 7.4; docs/QWEN4MOE_PLAN.md 3A, "Conversation checkpoints"), which
serve/qwen4moe_chat.py's Turns reads off the prompt's ids:

  * each position lands on a turn boundary in token space - a turn's <|im_start|>, right after the <|im_end|> and the
    newline that end the turn before: "shared" where the system turns end (the effort line, the tools, a system
    prompt), the mark at the last user turn; "tail" is `tail` tokens before the end, or the start of a picture it would
    cut;
  * on conversations the server renders (Service.prepare): tools and tool results, the thinking kept and dropped
    (preserve_thinking), pictures and a video (their spans as the vision path writes them);
  * the next turn's prompt holds the prompt up to its last mark, an edited last message up to the mark too, and
    another conversation with the same system prompt and tools up to "shared";
  * the GEN line carries them (restore_keys); MAYA_DS4_RESTORE_POINTS=0 sends none, and short prompts get none.

    python -m pytest -q serve/test_qwen4moe_shared.py

The tokenizer is the server's Qwen4 tokenizer: the tiny vocabulary of tests/qwen4moe/tokenizer/goldens.json read by
load_tokenizer, and the real vocabulary too when MAYA_TEST_Q4_VOCAB, or bench/qwen4moe/real-vocab.gguf, names one.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve import qwen4moe_chat, server
from serve.frontend import ChatTemplate, openai_to_messages
from serve.qwen4_tokenizer import Qwen4Tokenizer, load_tokenizer, write_pack_dir
from serve.server import RESTORE_LEAST, MockEngine, Service, openai_chunks, openai_collect
import maya_names  # noqa: E402  (tools/, on the path server.py set)

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "tests" / "qwen4moe" / "tokenizer" / "goldens.json"
REAL_VOCAB = Path(os.environ.get("MAYA_TEST_Q4_VOCAB") or ROOT / "bench" / "qwen4moe" / "real-vocab.gguf")
ON = maya_names.read_as("MAYA_DS4_RESTORE_POINTS")
TAIL = maya_names.read_as("MAYA_DS4_RESTORE_TAIL")
CLIENT = next(c for c in vars(server).values() if isinstance(c, type) and "restore_keys" in vars(c))

SYSTEM = ("You are a careful assistant; answer from the documents you are given and say where each figure comes "
          "from. ") * 60
TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "Looks a figure up in the reports.",
                                           "parameters": {"type": "object", "properties": {"q": {"type": "string"}},
                                                          "required": ["q"]}}},
         {"type": "function", "function": {"name": "chart", "description": "Draws a chart of some figures.",
                                           "parameters": {"type": "object", "properties": {
                                               "region": {"type": "integer"}, "title": {"type": "string"}}}}}]
DOC = "".join(f"Line {i}: the quarterly figures for region {i % 7} rose by {i % 13} percent.\n" for i in range(260))
PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
VIDEO = {"type": "video_url", "video_url": {"url": "file:///clip.mp4"}}
_VOCABS: dict = {}


def tokenizers():
    """[(name, tokenizer)]: the tiny vocabulary through load_tokenizer, and the real one when it is here."""
    if not _VOCABS:
        v = json.loads(TINY.read_text(encoding="utf-8"))["vocabularies"]["qwen4"]
        with tempfile.TemporaryDirectory() as d:
            _VOCABS["tiny"] = load_tokenizer(write_pack_dir(Qwen4Tokenizer(v["tokens"], v["token_type"], v["merges"],
                                                                           v["pre"], v["meta"]), Path(d) / "tok"))
        real = load_tokenizer(REAL_VOCAB) if REAL_VOCAB.exists() else None
        if real is not None:
            _VOCABS["real"] = real
    return list(_VOCABS.items())


def lcp(a, b) -> int:
    """How many ids two prompts share from their start."""
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def conversation(preserve=None, last="user"):
    """A request: a system prompt and two tools, a question answered after a lookup (its reasoning, its call, the
    tool's result), and a second question - or (`last` "tool") the second lookup's result, the agent's turn going on."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Which region rose the most last quarter?"},
                {"role": "assistant", "reasoning_content": "The reports will say. I look the figures up.",
                 "content": "", "tool_calls": [call("c1", "lookup", {"q": "quarterly figures"})]},
                {"role": "tool", "tool_call_id": "c1", "content": DOC[:1200]},
                {"role": "assistant", "reasoning_content": "Region 5 has 12 percent, the most.",
                 "content": "Region 5 rose the most: 12 percent."},
                {"role": "user", "content": "Draw it, and compare it with region 3."}]
    if last == "tool":
        messages += [{"role": "assistant", "reasoning_content": "The chart, then region 3.", "content": "",
                      "tool_calls": [call("c2", "chart", {"region": 5}), call("c3", "lookup", {"q": "region 3"})]},
                     {"role": "tool", "tool_call_id": "c2", "content": "chart.png written"},
                     {"role": "tool", "tool_call_id": "c3", "content": DOC[1200:]}]
    body = {"messages": messages, "tools": copy.deepcopy(TOOLS), "max_tokens": 64}
    if preserve is not None:
        body["chat_template_kwargs"] = {"preserve_thinking": preserve}
    return body


def followed(body, answer="Region 3 rose by 3 percent; the chart shows both.", question="Thanks. And region 6?"):
    """The next turn's request: the answer (with its reasoning) and a new question added."""
    body = copy.deepcopy(body)
    body["messages"] += [{"role": "assistant", "reasoning_content": "Both figures are in.", "content": answer},
                         {"role": "user", "content": question}]
    return body


class Recording(MockEngine):
    """The scripted engine, keeping what the server asked of its last call (`last_sampling`: the GEN line's keys)."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_sampling = dict(sampling or {})
        return super().generate(ids, max_new, sampling, cancel, embeddings)


class Q4Prompt:
    """A Qwen4 service on one vocabulary, and its prompts' ids."""

    def __init__(self, tok):
        self.tok = tok
        self.svc = Service(Recording(tok, "Fine.</think>Done.", max_context=1 << 20), tok,
                           ChatTemplate(qwen4moe_chat.TEMPLATE_FILE))
        self.turns = self.svc.q4_turns
        self.one = lambda s: tok.encode(s, parse_special=True)[0]

    def ids(self, body):
        """The prompt's ids as the server sends them (Service.prepare)."""
        messages, tools, kw = openai_to_messages(body, qwen4=True)
        return self.svc.prepare(messages, tools, kw, body.get("max_tokens"))[0]

    def with_pictures(self, body, sizes):
        """A prompt with pictures, as the vision path makes it: the template's text, each picture's placeholder made
        its span of `sizes[k]` image tokens (a video: `sizes[k]` a list, one span a frame inside the video's own)."""
        messages, tools, kw = openai_to_messages(body, qwen4=True)
        ids = self.svc.render_ids(messages, tools, kw)
        start, end, pad, vpad = (self.one(s) for s in ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
                                                       "<|video_pad|>"))
        out, k = [], 0
        for j, t in enumerate(ids):
            if t in (pad, vpad) and j and ids[j - 1] == start:
                n = sizes[k]
                out += [pad] * n if t == pad else [x for f in n for x in [start] + [pad] * f + [end]]
                k += 1
            else:
                out.append(t)
        if k != len(sizes):
            raise AssertionError(f"{k} pictures in the prompt, {len(sizes)} sizes")
        return out

    def points(self, ids, tail=512):
        return self.turns.restore_points(ids, tail, RESTORE_LEAST)


class RestorePoints(unittest.TestCase):

    def each(self):
        for name, tok in tokenizers():
            with self.subTest(vocabulary=name):
                yield Q4Prompt(tok)

    def at_boundary(self, q, ids, pos, role):
        """`pos` is where a `role` turn starts: its <|im_start|> and role in token space, the turn before ended by
        <|im_end|> and a newline - and the same read as text."""
        im_start, im_end, nl = q.one("<|im_start|>"), q.one("<|im_end|>"), q.tok.encode("\n")
        self.assertEqual(ids[pos], im_start)
        self.assertEqual(ids[pos - 1 - len(nl):pos], [im_end] + nl)
        role_ids = q.tok.encode(role)
        self.assertEqual(ids[pos + 1:pos + 1 + len(role_ids)], role_ids)
        self.assertTrue(q.tok.decode(ids[:pos]).endswith("<|im_end|>\n"))
        self.assertTrue(q.tok.decode(ids[pos:]).startswith(f"<|im_start|>{role}\n"))

    def roles_before(self, q, ids, pos):
        return [role for at, role in q.turns.turns(ids) if at < pos]

    def test_turns_in_token_space(self):
        for q in self.each():
            ids = q.ids(conversation())
            turns = q.turns.turns(ids)
            self.assertEqual([r for _, r in turns],
                             ["system", "system", "user", "assistant", "tool", "assistant", "user", "assistant"])
            for at, role in turns:
                if at:
                    self.at_boundary(q, ids, at, role)
            self.assertEqual(q.tok.decode(ids[turns[-1][0]:]), "<|im_start|>assistant\n<think>")

    def test_shared_and_the_last_user_turn(self):
        for q in self.each():
            for preserve in (None, True, False):
                ids = q.ids(conversation(preserve))
                pts = q.points(ids)
                self.assertEqual(sorted(pts), ["marks", "shared"])            # (the last turn is short: no tail)
                self.at_boundary(q, ids, pts["shared"], "user")
                self.assertEqual(self.roles_before(q, ids, pts["shared"]), ["system", "system"])
                (mark,) = pts["marks"]
                self.at_boundary(q, ids, mark, "user")
                self.assertEqual([r for at, r in q.turns.turns(ids) if at > mark], ["assistant"])

    def test_the_next_turn_holds_the_prompt_up_to_its_last_mark(self):
        """Thinking kept or dropped (the template drops the reasoning before the last user turn): the next turn's
        prompt is this one up to its mark, and past it; an edited last question goes back to the mark."""
        for q in self.each():
            for preserve in (None, True, False):
                for last in ("user", "tool"):
                    body = conversation(preserve, last)
                    ids = q.ids(body)
                    pts = q.points(ids)
                    nxt = q.ids(followed(body))
                    self.assertGreaterEqual(lcp(ids, nxt), max(pts.get("marks", []) + [pts["shared"]]),
                                            (preserve, last))
                    if last == "user":
                        edited = copy.deepcopy(body)
                        edited["messages"][-1]["content"] = "Draw it, and compare it with region 4 instead."
                        self.assertGreaterEqual(lcp(ids, q.ids(edited)), pts["marks"][0])
                        self.assertLess(lcp(ids, q.ids(edited)), len(ids))
                    # the points of the next prompt: its mark at its own last user turn, past this prompt's
                    pts2 = q.points(nxt)
                    self.at_boundary(q, nxt, pts2["marks"][0], "user")
                    self.assertGreater(pts2["marks"][0], max(pts.get("marks", []) + [pts["shared"]]))
                    self.assertEqual(pts2["shared"], pts["shared"])

    def test_another_conversation_shares_the_system_turns(self):
        for q in self.each():
            ids = q.ids(conversation())
            other = q.ids({"messages": [{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": "Summarise the reports."}],
                           "tools": copy.deepcopy(TOOLS), "max_tokens": 64})
            shared = q.points(ids)["shared"]
            n = lcp(ids, other)                                                # (they part inside the first question)
            self.assertGreater(n, shared)
            self.assertLess(n, [at for at, _ in q.turns.turns(ids)][3])
            self.assertEqual(q.points(other), {"shared": shared})              # (one user turn: no mark of its own)

    def test_tool_results_last(self):
        """An agent's turn going on after its tool results: the last user turn is still the mark; the tail sits
        inside the long result, the last turn of input - and none when that turn is shorter than the tail."""
        for q in self.each():
            ids = q.ids(conversation(last="tool"))
            pts = q.points(ids)
            self.at_boundary(q, ids, pts["marks"][0], "user")
            turns = q.turns.turns(ids)
            tools = [at for at, r in turns if r == "tool"]
            self.assertEqual(len(tools), 3)
            for at in tools:
                self.at_boundary(q, ids, at, "tool")
            self.assertEqual(pts["tail"], len(ids) - 512)
            self.assertGreater(pts["tail"], tools[-1])
            self.assertNotIn("tail", q.points(ids, tail=len(ids) - tools[-1]))

    def test_a_long_last_message_gets_a_tail(self):
        for q in self.each():
            body = {"messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": "Hello."},
                                 {"role": "assistant", "content": "Hello! What can I do?"},
                                 {"role": "user", "content": DOC + "\nWhich region rose the most?"}],
                    "max_tokens": 64}
            ids = q.ids(body)
            pts = q.points(ids)
            mark = pts["marks"][0]
            self.at_boundary(q, ids, mark, "user")
            self.assertEqual(pts["tail"], len(ids) - 512)
            asked_again = copy.deepcopy(body)
            asked_again["messages"][-1]["content"] = DOC + "\nWhich region rose the least?"
            self.assertGreaterEqual(lcp(ids, q.ids(asked_again)), pts["tail"])
            self.assertEqual(q.points(ids, tail=0).get("tail"), None)

    def test_pictures(self):
        """A tail that would cut a picture is its <|vision_start|>; a video's frames are spans inside the video's
        own, and the tail goes to the video's start."""
        for q in self.each():
            start = q.one("<|vision_start|>")
            body = {"messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": ["What is in this picture?", PICTURE]},
                                 {"role": "assistant", "content": "A chart of the quarterly figures."},
                                 {"role": "user", "content": [DOC[:3000], PICTURE, "And in this one?"]}],
                    "max_tokens": 64}
            for n, inside in ((900, True), (40, False)):
                ids = q.with_pictures(body, [700, n])
                pts = q.points(ids)
                self.at_boundary(q, ids, pts["shared"], "user")
                self.at_boundary(q, ids, pts["marks"][0], "user")
                pic = len(ids) - 1 - ids[::-1].index(start)                   # (the last picture's start)
                if inside:
                    self.assertEqual(pts["tail"], pic)
                else:
                    self.assertEqual(pts["tail"], len(ids) - 512)
                    self.assertLess(pts["tail"], pic)
                self.assertGreater(pts["tail"], pts["marks"][0])
            video = copy.deepcopy(body)
            video["messages"][-1]["content"] = [DOC[:3000], VIDEO, "What happens here?"]
            ids = q.with_pictures(video, [700, [300, 300, 300]])
            vstart = ids.index(start, q.turns.turns(ids)[-2][0])             # (the last user turn's video)
            self.assertEqual(ids[vstart:vstart + 2], [start, start])          # (the video's span, its first frame's)
            self.assertEqual(q.points(ids)["tail"], vstart)

    def test_outside_pictures(self):
        q = Q4Prompt(tokenizers()[0][1])
        s, e = q.turns.picture
        ids = [1, 2, s, 9, 9, e, 3, s, s, 9, e, s, 9, e, e, 4, s, 9, e, s, 9, e, 5]
        want = {3: 2, 5: 2, 6: 6, 7: 7, 8: 7, 10: 7, 11: 7, 13: 7, 14: 7, 15: 15, 17: 16, 19: 19, 20: 19, 22: 22}
        for pos, at in want.items():
            self.assertEqual(q.turns.outside_pictures(ids, pos), at, pos)
        self.assertEqual(q.turns.outside_pictures(ids, 10, lo=6), 7)

    def test_short_prompts_get_none(self):
        for q in self.each():
            ids = q.ids({"messages": [{"role": "user", "content": "Hi."}], "max_tokens": 64})
            self.assertEqual(q.points(ids), {})
            body = conversation()
            ids = q.ids(body)
            self.assertEqual(q.turns.restore_points(ids, 512, len(ids)), {})

    def test_the_engine_line(self):
        for q in self.each():
            body = conversation()
            with mock.patch.dict(os.environ, {ON: "4", TAIL: "512"}):
                messages, tools, kw = openai_to_messages(body, qwen4=True)
                ids, thinking, max_new = q.svc.prepare(messages, tools, kw, 64)
                openai_collect(openai_chunks(q.svc, body, ids, thinking, tools, max_new, threading.Event()))
            pts = q.points(ids)
            self.assertEqual(q.svc.engine.last_sampling["_restore"], pts)
            self.assertEqual(CLIENT.restore_keys(q.svc.engine.last_sampling),
                             f" marks={pts['marks'][0]} shared={pts['shared']}")
            self.assertIn(f" marks={pts['marks'][0]} shared={pts['shared']}",
                          CLIENT.sampling_keys(q.svc.engine.last_sampling))
            with mock.patch.dict(os.environ, {ON: "0"}):
                openai_collect(openai_chunks(q.svc, body, ids, thinking, tools, max_new, threading.Event()))
            self.assertNotIn("_restore", q.svc.engine.last_sampling)

    def test_a_clients_own_restore_is_never_sent(self):
        q = Q4Prompt(tokenizers()[0][1])
        body = {"messages": [{"role": "user", "content": "Hi."}], "max_tokens": 64}
        messages, tools, kw = openai_to_messages(body, qwen4=True)
        ids, thinking, max_new = q.svc.prepare(messages, tools, kw, 64)
        with mock.patch.dict(os.environ, {ON: "4"}):
            openai_collect(openai_chunks(q.svc, {**body, "_restore": {"marks": [5]}}, ids, thinking, tools, max_new,
                                         threading.Event()))
        self.assertNotIn("_restore", q.svc.engine.last_sampling)

    def test_other_templates_get_no_qwen4_points(self):
        tok = tokenizers()[0][1]
        svc = Service(Recording(tok, "Fine.", max_context=1 << 20), tok,
                      ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self.assertIsNone(svc.q4_turns)
        body = conversation()
        messages, tools, kw = openai_to_messages(body)
        ids, thinking, max_new = svc.prepare(messages, tools, kw, 64)
        with mock.patch.dict(os.environ, {ON: "4"}):
            openai_collect(openai_chunks(svc, body, ids, thinking, tools, max_new, threading.Event()))
        self.assertNotIn("_restore", svc.engine.last_sampling)


if __name__ == "__main__":
    unittest.main()
