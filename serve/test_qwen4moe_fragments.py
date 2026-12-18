"""serve/test_qwen4moe_fragments.py - Project Maya: the qwen4moe guards for an answer that comes apart.

At temperature 1.0 a Qwen4 thinking can fall into a fragment storm - one short word written again and again in a
tight window ("or or or", "the. the. the") - which has no exact token-level period for LoopDetector to see, and its
answer can then fill with literal `</think>`, `<think>` and `<|im_start|>` markers (serve/loop_guard.py's
StormDetector, serve/server.py's answer_salad).  Clean technical, CJK and code text must never fire either one.

    python -m pytest serve/test_qwen4moe_fragments.py -q
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import loop_guard as LG  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (IM_END, LOOP_STOP_NOTE, ByteTokenizer, Service, answer_salad)  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def storm_of(text: str, at: int = 1) -> LG.Storm | None:
    """The storm a whole text completes when it is written word by word (each word at token `at`)."""
    det = LG.StormDetector()
    hit = None
    for word in text.split():
        hit = det.feed(" " + word, at) or hit
    return det.flush() or hit


class StormDetector(unittest.TestCase):
    def test_a_storm_fires(self):
        for text in ("or or or or", "the. the. the. the.", "the the the the", "the. the. the. the cat",
                     "Let let LET let", "and, and. and! and?"):
            hit = storm_of(text)
            self.assertIsNotNone(hit, text)
            self.assertGreaterEqual(hit.times, 4)

    def test_three_times_is_not_a_storm(self):
        self.assertIsNone(storm_of("or or or"))
        self.assertIsNone(storm_of("a a a a a a"))                 # (one letter: not a word here)
        # (4 in all, but never 4 among the last 12 word tokens)
        self.assertIsNone(storm_of("or one two three four five six seven eight nine ten or or or"))

    def test_not_adjacent_is_not_a_storm(self):
        self.assertIsNone(storm_of("the cat sat the mat the end the top"))
        self.assertIsNone(storm_of("token is a token and a token; a token"))

    def test_dense_technical_text_does_not_fire(self):
        for text in (
            "The price of token0 in token1 is token1; token0 holds it.",
            "for i in range(n): x[i] = a[i] * w[i % 4] + b[i]",
            "call the tool with token_id 0 and token_id 1, token_0, token_1",
            "Set x_1 = 0, x_2 = 1, y_1 = 2, y_2 = 3, z_1 = 4 and z_2 = 5.",
            "| id | name | score |\n|---|---|---|\n| 1 | a | 9 |\n| 2 | b | 8 |",
        ):
            self.assertIsNone(storm_of(text), text)

    def test_the_tokenizer_cuts_before_the_digits(self):
        """The engine's own pieces of " token0": " token" then "0" (SPEC.md 10, a number is one code point).  The
        brief's must-not-fire sample, three times over, completes no storm from them."""
        pieces = ["The", " price", " of", " token", "0", " in", " token", "1", " is", " token", "1", ";",
                  " token", "0", " holds", " it", "."]
        det = LG.StormDetector()
        hits = [det.feed(p) for p in pieces * 3]
        self.assertEqual([h for h in hits if h is not None], [])
        self.assertIsNone(det.flush())
        # ... and a word split into pieces is still one word: "or" served as "o" then "r"
        det = LG.StormDetector()
        hits = [det.feed(p) for p in [" o", "r"] * 4] + [det.flush()]
        self.assertTrue(any(h is not None for h in hits))

    def test_cjk_punctuation_and_numbers_never_count(self):
        self.assertIsNone(storm_of("的 的 的 的 的 的"))
        self.assertIsNone(storm_of("模型 模型 模型 模型 模型"))
        self.assertIsNone(storm_of("0 0 0 0 0 0 0 0"))
        self.assertIsNone(storm_of("12 12 12 12 12 12"))
        self.assertIsNone(storm_of("... ... ... ... ... ..."))
        self.assertIsNone(storm_of("!! !! !! !! !!"))

    def test_one_storm_per_run_of_the_same_word(self):
        det = LG.StormDetector()
        hits = [det.feed(" or", i) for i in range(24)] + [det.flush()]
        self.assertEqual(sum(h is not None for h in hits), 6)       # (every 4: the window starts over)
        self.assertEqual(len(det.words), 0)                         # (a storm counted once: cleared)

    def test_the_storm_count_closes_the_thinking(self):
        det = LG.StormDetector()
        flags = []
        at = 0
        for _ in range(3):                                          # (each storm: 4 words, 4 tokens)
            for _ in range(4):
                hit = det.feed(" or", at)
                at += 1
                if hit is not None:
                    flags.append(hit.close)
            hit = det.flush()                                       # (the group ends: its last word is a word)
            if hit is not None:
                flags.append(hit.close)
        self.assertEqual(flags, [False, False, True])

    def test_storms_far_apart_do_not_accumulate(self):
        det = LG.StormDetector(span=64)
        closes = []
        for k in range(3):
            for _ in range(4):
                hit = det.feed(" or", k * 200)
                if hit is not None:
                    closes.append(hit.close)
            hit = det.flush()
            if hit is not None:
                closes.append(hit.close)
        self.assertEqual(closes, [False, False, False])             # (200 tokens apart: each its own storm)


class GuardPolicy(unittest.TestCase):
    """ToolSafeGuard with the storm detector: what it does to the thinking, and only there."""

    THINK_END = 1000

    def guard(self, storms=True, thinking=True, think_end=THINK_END):
        ids = {}

        def piece(t):
            return ids.get(t, "")

        return LG.ToolSafeGuard(think_end, thinking, piece=piece, storms=storms), ids

    def push_all(self, words, **kw):
        guard, ids = self.guard(**kw)
        produced, acts = [], []
        for i, w in enumerate(words):
            ids[i] = w
            produced.append(i)
            act = guard.push(i, len(produced))
            if act is not None:
                acts.append(act)
                if act.kind == LG.CLOSE_THINKING:
                    produced.append(self.THINK_END)
                guard.resume(produced, act)
        if guard.in_think:                                          # (the thinking ends: its last word is a word)
            produced.append(self.THINK_END)
            act = guard.push(self.THINK_END, len(produced))
            if act is not None:
                acts.append(act)
        return acts

    def test_one_storm_penalises_and_three_close(self):
        acts = self.push_all(["Let me think. "] + [" or"] * 12)
        self.assertEqual([a.kind for a in acts], [LG.PENALTY, LG.PENALTY, LG.CLOSE_THINKING])
        self.assertTrue(all(a.storm and a.where == "thinking" for a in acts))
        self.assertTrue(all(a.drop == 0 for a in acts))             # (a storm drops nothing: the penalty only)
        self.assertIn("word storm", acts[0].describe())

    def test_the_engine_s_own_pieces_do_not_storm(self):
        pieces = ["The", " price", " of", " token", "0", " in", " token", "1", " is", " token", "1", ";",
                  " token", "0", " holds", " it", "."]
        self.assertEqual(self.push_all(pieces * 3), [])

    def test_a_loop_s_dropped_copies_do_not_move_the_storm_clock(self):
        """A storm, then a thinking loop of 200-token blocks whose 600 copies of repeats are dropped (the loop
        detector counts on from what is kept), then two storms: they are 800 tokens apart, so none of them is the
        third within STORM_SPAN."""
        guard, ids = self.guard()
        kept, acts = [], []

        def push(t, w=""):
            ids[t] = w
            kept.append(t)
            act = guard.push(t, len(kept))
            if act is not None:
                acts.append(act)
                if act.kind == LG.CLOSE_THINKING:
                    kept.append(self.THINK_END)
                del kept[len(kept) - act.drop:]                     # (the repeats not sent: dropped)
                guard.resume(kept, act)
            return act

        def storm(t0):
            return [a for a in (push(t0 + i, " or") for i in range(5)) if a is not None]

        self.assertEqual([a.kind for a in storm(0)], [LG.PENALTY])
        for i in range(800):                                        # (a block of 200 ids, 4 copies; 600 dropped)
            push(10_000 + i % 200)
        self.assertLess(guard.det.n, 300)                           # (the loop's clock is what is kept)
        self.assertEqual([a.kind for a in storm(20_000)], [LG.PENALTY])
        self.assertEqual([a.kind for a in storm(30_000)], [LG.PENALTY])
        self.assertEqual([a.kind for a in acts if a.storm], [LG.PENALTY] * 3)

    def test_no_storm_in_the_answer(self):
        acts = self.push_all([" or"] * 12, thinking=False)
        self.assertEqual(acts, [])

    def test_off_for_other_engines(self):
        acts = self.push_all([" or"] * 12, storms=False)
        self.assertEqual(acts, [])

    def test_cjk_and_technical_thinking_is_left_alone(self):
        acts = self.push_all([" 模型 分词 正常 "] * 8 + [" the price of token0 in token1 "] * 4)
        self.assertEqual(acts, [])

    def test_a_storm_inside_a_tool_call_is_left_alone(self):
        words = ["<tool_call>"] + [" or"] * 8 + ["</tool_call>"] + [" now"]
        self.assertEqual(self.push_all(words), [])


class Salad(unittest.TestCase):
    def test_salad_samples_fire(self):
        for text in (
            "</think> the. the. </think><think>| | |</think><|im_start|> ||||",
            "<|im_start|>or or</think>||||<think>||||</think><|im_start|>||||",
            ("</think>" * 3) + " . . . | | |",
        ):
            self.assertTrue(answer_salad(text), text)

    def test_two_markers_are_not_a_salad(self):
        self.assertFalse(answer_salad("</think><think>| | | |||||||||"))

    def test_clean_samples_do_not_fire(self):
        for text in (
            "The price of token0 in token1 is 3.14, and token1 stays flat.",
            "def area(r):\n    return 3.14159 * r * r\n",
            "这段中文是正常的说明，分词和标点都没有问题。",
            # an answer ABOUT the markers: three of them, mostly letters
            "The markers are <think>, </think> and <|im_start|>, and the server writes them itself.",
            "| id | name | score |\n|---|---|---|\n| 1 | a | 9 |\n| 2 | b | 8 |",
        ):
            self.assertFalse(answer_salad(text), text)


# ------------------------------------------------------------------ the server, with a Qwen4 engine
class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class ScriptEngine:
    """A Qwen4 answer written from a fixed script, continued from wherever the prompt says it got to: `head` as
    bytes of text, then `mid` tokens (a special end-of-thinking), then `tail` bytes, and the end of the turn."""

    def __init__(self, tok, head="", mid=(), tail="", kind="qwen4moe"):
        self.tok, self.max_context = tok, 1 << 20
        self.info = {"engine_kind": kind, "engine": "test"}
        self.end = tok.encode(IM_END, parse_special=True)
        self.script = list(tok.encode(head)) + list(mid) + list(tok.encode(tail))
        self.base, self.made = None, 0
        self.calls = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append((list(ids), max_new, dict(sampling or {})))
        if self.base is None:
            self.base = list(ids)
        out = self.script[len(ids) - len(self.base):] + self.end
        for i, t in enumerate(out):
            if i >= max_new or cancel.is_set():
                return
            self.made += 1
            yield t


def stream(svc, thinking=False, max_new=600):
    """(reasoning text, answer text, done) from Service.run."""
    ids = svc.tok.encode("go")
    reasoning, content, done = "", "", None
    for kind, val in svc.run(ids, thinking, None, max_new, {}, threading.Event()):
        if kind == "event" and val.kind == "reasoning":
            reasoning += val.text
        elif kind == "event" and val.kind == "content":
            content += val.text
        elif kind == "done":
            done = val
    return reasoning, content, done


class Server(unittest.TestCase):
    def service(self, engine):
        return Service(engine, engine.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))

    def test_a_storm_in_the_thinking_is_broken_and_then_closed(self):
        tok = Tok()
        think_end = tok.encode("</think>", parse_special=True)[0]
        eng = ScriptEngine(tok, head="Let me think about it.", mid=[], tail="")
        # the thinking's fragments as tokens, then its end, then the answer
        eng.script = list(tok.encode("Let me think about it. ")) + list(tok.encode(" or" * 12)) + [think_end] \
            + list(tok.encode("\n\nThe price of token0 in token1 is 3.14."))
        svc = self.service(eng)
        self.assertEqual(svc.think_end_id, think_end)
        reasoning, content, done = stream(svc, thinking=True)
        self.assertIn("The price of token0 in token1 is 3.14.", content)
        self.assertEqual(svc.loop_guard_counts["thinking_closed"], 1)
        self.assertEqual(svc.loop_guard_storms, 3)
        self.assertIn("maya:loop_guard_storms_total 3", svc.prometheus())
        self.assertEqual(done["finish"], "stop")

    def test_a_salad_answer_ends_the_turn_with_the_note(self):
        tok = Tok()
        salad = "</think> the. the. </think><think>|<|im_start|>|||</think>||||<|im_start|>||||"
        eng = ScriptEngine(tok, head=salad + " ", kind="qwen4moe")
        svc = self.service(eng)
        _, content, done = stream(svc)
        self.assertTrue(content.endswith(LOOP_STOP_NOTE), content)
        self.assertEqual(done["finish"], "stop")

    def test_the_same_answer_is_left_alone_on_another_engine(self):
        tok = Tok()
        salad = "</think> the. the. </think><think>|<|im_start|>|||</think>||||<|im_start|>||||"
        eng = ScriptEngine(tok, head=salad + " Done.", kind="qwen")
        svc = self.service(eng)
        _, content, done = stream(svc)
        self.assertNotIn(LOOP_STOP_NOTE, content)
        self.assertIn("<|im_start|>", content)
        self.assertEqual(done["finish"], "stop")
