# Project Maya - qwen4moe
"""serve/test_qwen4moe_think_budget.py - where a Qwen4 answer ends and how its thinking budget is closed, as the server
asks maya-qwen4moe for them (docs/qwen4moe/PROTOCOL.md 4.4 and 6; docs/QWEN4MOE_PLAN.md 5.1c and 3A):

  * stop ids: the engine's end set is eos_ids - INFO eos (llama.cpp's eos / eot / eom, <|im_end|>, <|endoftext|> and
    the FIM pad, repo and file-separator ids, or the engine's --eos) - and every one of it is a stop id, so the finish
    reason, ignore_eos and an end inside the reasoning agree with the engine.  The ids are llama.cpp's: the tiny
    vocabulary's from tests/qwen4moe/oracle/tokenize.json, the real one's from tests/qwen4moe/real_oracle/eog.json
    (when it is there);
  * the thinking budget: the GEN line the server writes for a Qwen4 request at each effort level (think_budget,
    think_end - a bare </think> - and think_soft with the stop tables), the tables' token ids for the vocabulary
    (against llama.cpp's own pieces of every id), and the server's own close (stop the engine, append </think>, call
    it again) left out once the engine closes the thinking itself.

    python -m pytest -q serve/test_qwen4moe_think_budget.py

The tokenizer is the server's Qwen4 tokenizer: the tiny vocabulary of tests/qwen4moe/tokenizer/goldens.json read by
load_tokenizer (as a pack's tokenizer/ directory), and the real vocabulary when MAYA_TEST_Q4_VOCAB, or
bench/qwen4moe/real-vocab.gguf, names one load_tokenizer reads (a GGUF - its header is enough - a pack's tokenizer/ or
a Hugging Face tokenizer directory).  The engines are scripted stand-ins that read the GEN line the server writes.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

from serve import qwen4moe_chat, server
from serve.frontend import ChatTemplate, openai_to_messages
from serve.qwen4_tokenizer import Qwen4Tokenizer, load_tokenizer, write_pack_dir
from serve.server import MockEngine, Service, openai_chunks, openai_collect, think_boundary, think_stop_tables

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "tests" / "qwen4moe" / "tokenizer" / "goldens.json"       # the tiny vocabulary, and llama.cpp's pieces
TINY_ORACLE = ROOT / "tests" / "qwen4moe" / "oracle" / "tokenize.json"  # llama.cpp's end set and special ids for it
REAL_ORACLE = ROOT / "tests" / "qwen4moe" / "real_oracle" / "eog.json"  # the same for the real vocabulary
REAL_VOCAB = Path(os.environ.get("MAYA_TEST_Q4_VOCAB") or ROOT / "bench" / "qwen4moe" / "real-vocab.gguf")
# the engine client, the class that writes the GEN line (found by what it does)
CLIENT = next(c for c in vars(server).values() if isinstance(c, type) and "sampling_keys" in vars(c))
SOFT = 200                                  # the soft budget the tests set (the hard one is THINK_GRACE later)
REASONING = "".join(f"Roof {i:02d} at its ridge is 3.5 wide, so the eave sits above it. " for i in range(120))
_VOCABS: dict = {}


def tiny_tokenizer():
    """The tiny vocabulary as the server loads it: written as a pack's tokenizer/ directory, read by load_tokenizer."""
    if "tiny" not in _VOCABS:
        v = json.loads(TINY.read_text(encoding="utf-8"))["vocabularies"]["qwen4"]
        with tempfile.TemporaryDirectory() as d:
            _VOCABS["tiny"] = load_tokenizer(write_pack_dir(Qwen4Tokenizer(v["tokens"], v["token_type"], v["merges"],
                                                                           v["pre"], v["meta"]), Path(d) / "tok"))
    return _VOCABS["tiny"]


def real_tokenizer():
    """The real vocabulary (MAYA_TEST_Q4_VOCAB or bench/qwen4moe/real-vocab.gguf), None when there is none."""
    if "real" not in _VOCABS:
        _VOCABS["real"] = load_tokenizer(REAL_VOCAB) if REAL_VOCAB.exists() else None
    return _VOCABS["real"]


def facts(path) -> dict:
    """What llama.cpp says about a vocabulary: its end set ("eog"), its special tokens by text ("ids"), "n_vocab",
    and the newline's id ("nl")."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    eog = d["eog_ids"] if "eog_ids" in d else d["eog"]
    nl = d["nl"] if "nl" in d else d["llama_ids"]["nl"]
    return {"eog": sorted(eog), "ids": {s["text"]: s["id"] for s in d["special_tokens"]}, "n_vocab": d["n_vocab"],
            "nl": nl}


class Specials:
    """A stand-in tokenizer that knows a vocabulary's special tokens alone, at llama.cpp's ids: enough for the server's
    end and stop sets (the real vocabulary's, from its oracle, when the vocabulary itself is not here)."""

    def __init__(self, f):
        self.special_tokens, self.n_vocab = dict(f["ids"]), f["n_vocab"]

    def encode(self, text, parse_special=False, plain=()):
        if parse_special and text in self.special_tokens:
            return [self.special_tokens[text]]
        return list(text.encode("utf-8"))


def vocabularies():
    """[(name, tokenizer, llama.cpp's facts)]: the tiny vocabulary always; the real one when its oracle is here (its
    tokenizer when that is here too, else the stand-in)."""
    out = [("tiny", tiny_tokenizer(), facts(TINY_ORACLE))]
    if REAL_ORACLE.exists():
        f = facts(REAL_ORACLE)
        out.append(("real", real_tokenizer() or Specials(f), f))
    return out


def info_value(ids):
    """An id list as the server reads it from the engine's INFO line (`eos=558` a number, `eos=556,558` text)."""
    text = ",".join(str(i) for i in ids)
    return int(text) if text.isdigit() else text


def qwen4():
    return ChatTemplate(qwen4moe_chat.TEMPLATE_FILE)


class EndingEngine(MockEngine):
    """The engine's end rule (PROTOCOL.md 4.4): each call writes its script (then <|im_end|>) and ends right after the
    first id of its end set; INFO eos says that set, as the engine's INFO line does (None: no eos key)."""

    def __init__(self, tok, scripts, ends=None):
        super().__init__(tok, scripts)
        self.ends = set(ends or ())
        if ends is not None:
            self.info = {**self.info, "eos": info_value(sorted(ends))}
        self.calls = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls += 1
        for t in super().generate(ids, max_new, sampling, cancel, embeddings):
            yield t
            if t in self.ends:
                return


class SoftCloseEngine(MockEngine):
    """maya-qwen4moe's thinking budget as PROTOCOL.md 6.2 and 6.4 give it, read from the GEN line the server writes for
    each call: the reasoning is written until think_soft tokens, then closed after the next token in think_stop, or in
    think_weak when the token before it is not in think_dig; think_budget forces think_end as token N + 1.  A prompt
    that ends with </think> (the server closed the thinking) gets the answer only.  `soft=True`: an engine that says
    so (INFO think_soft=1, as maya-qwen4moe does); `soft=False`: an engine that does not, which the server closes
    itself."""

    def __init__(self, tok, reasoning, answer, soft=True):
        super().__init__(tok, answer)
        self.close = tok.encode("</think>", parse_special=True)[0]
        self.reasoning = tok.encode(reasoning)
        self.answer = tok.encode(answer) + tok.encode("<|im_end|>", parse_special=True)
        self.soft, self.lines, self.prompts = soft, [], []
        if soft:
            self.info = {**self.info, "think_soft": 1}
        self.thought = None                         # reasoning tokens written before the last close

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        line = f"GEN {int(max_new)}{CLIENT.sampling_keys(sampling or {})}"
        self.lines.append(line)
        self.prompts.append(list(ids))
        keys = dict(kv.split("=", 1) for kv in line.split()[2:])
        for i, t in enumerate(self._written(ids, keys)):
            if i >= max_new or cancel.is_set():
                return
            yield t

    def _written(self, ids, keys):
        if ids and ids[-1] == self.close:
            yield from self.answer
            return
        end = int(keys.get("think_end", self.close))
        budget = int(keys.get("think_budget", 0))
        soft = int(keys.get("think_soft", 0)) if self.soft else 0
        stop, weak, dig = ({int(x) for x in keys[k].split(",")} if keys.get(k) else set()
                           for k in ("think_stop", "think_weak", "think_dig"))
        prev, n = None, 0
        for n, t in enumerate(self.reasoning, 1):
            yield t
            if (budget and n >= budget) or (soft and n >= soft and (t in stop or (t in weak and prev not in dig))):
                break
            prev = t
        self.thought = n
        yield end
        yield from self.answer


class BudgetedScriptEngine(MockEngine):
    """The engine's thinking budget as q4_serve.cpp has it (GEN think_budget, think_end, think_end_also: PROTOCOL.md
    6.2): each call writes on in its script from where the prompt got to (the first call's prompt is the start) and
    forces think_end as the token after `think_budget` of its own, unless think_end or think_end_also came first."""

    def __init__(self, tok, script):
        super().__init__(tok, "")
        self.script, self.lines, self.prompts, self.start = list(script), [], [], None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        line = f"GEN {int(max_new)}{CLIENT.sampling_keys(sampling or {})}"
        self.lines.append(line)
        self.prompts.append(list(ids))
        keys = dict(kv.split("=", 1) for kv in line.split()[2:])
        self.start = len(ids) if self.start is None else self.start
        budget = int(keys["think_budget"]) if "think_budget" in keys else None
        ends = {int(keys[k]) for k in ("think_end", "think_end_also") if k in keys}
        for n, t in enumerate(self.script[len(ids) - self.start:]):
            if n >= max_new or cancel.is_set():
                return
            if budget is not None and n >= budget:
                yield int(keys["think_end"])
                return
            if t in ends:
                budget = None                       # (the reasoning ended: no budget after it)
            yield t


def ask(svc, body):
    """A Chat Completions request through the server's answer path: (the client's message, its finish_reason, the
    prompt's ids)."""
    messages, tools, kw = openai_to_messages(body, qwen4=True)
    ids, thinking, max_new = svc.prepare(messages, tools, kw, body.get("max_tokens"))
    req = {**body, **{k: kw.get(k) for k in ("_blocked", "_think_resume", "_think_max", "_think_after")}}
    choice = openai_collect(openai_chunks(svc, req, ids, thinking, tools, max_new, threading.Event()))["choices"][0]
    return choice["message"], choice["finish_reason"], ids


def question(level=None, max_tokens=8192, **extra):
    body = {"messages": [{"role": "user", "content": "Plan the roofs."}], "max_tokens": max_tokens, **extra}
    if level is not None:
        body["reasoning_effort"] = level
    return body


# ------------------------------------------------------------------------------------------------ stop ids
class StopIds(unittest.TestCase):
    """The server's stop ids and eos_ids for a Qwen4 model are the engine's end set (5.1c)."""

    def test_info_ids(self):
        self.assertEqual(qwen4moe_chat.info_ids(558), [558])
        self.assertEqual(qwen4moe_chat.info_ids("577,556,558,556"), [556, 558, 577])
        for bad in (None, True, "", "none", "556,", "556,x", -1, "-1", 3.0, [558]):
            self.assertIsNone(qwen4moe_chat.info_ids(bad), bad)
        self.assertIsNone(qwen4moe_chat.info_ids("556,640", n_vocab=640))
        self.assertEqual(qwen4moe_chat.info_ids("556,639", n_vocab=640), [556, 639])

    def test_the_engines_end_set_is_eos_ids_and_stop_ids(self):
        for name, tok, f in vocabularies():
            with self.subTest(vocabulary=name):
                svc = Service(EndingEngine(tok, "Hi.", f["eog"]), tok, qwen4())
                self.assertEqual(svc.eos_ids, set(f["eog"]))
                self.assertEqual(svc.stop_ids, set(f["eog"]))
                # each of llama.cpp's end texts, at its id: the turn end and the FIM pad, repo and file separator
                self.assertEqual({f["ids"][t] for t in qwen4moe_chat.END_TEXTS}, set(f["eog"]))
                self.assertNotIn(f["ids"]["<|im_start|>"], svc.stop_ids)
                self.assertNotIn(f["ids"]["</think>"], svc.stop_ids)

    def test_without_info_eos_the_tokenizers_end_set(self):
        for name, tok, f in vocabularies():
            if isinstance(tok, Specials):
                continue                            # (a stand-in has no end set of its own)
            with self.subTest(vocabulary=name):
                self.assertEqual(sorted(tok.eog_ids), f["eog"])     # (the loader's set is llama.cpp's)
                svc = Service(MockEngine(tok, "Hi."), tok, qwen4())
                self.assertEqual((svc.eos_ids, svc.stop_ids), (set(f["eog"]), set(f["eog"])))

    def test_an_eos_the_server_cannot_use_is_left_aside(self):
        tok, f = tiny_tokenizer(), facts(TINY_ORACLE)
        for value in ("", "none", "556,x", str(f["n_vocab"]), "-1"):
            with self.subTest(eos=value):
                engine = MockEngine(tok, "Hi.")
                engine.info = {**engine.info, "eos": value}
                svc = Service(engine, tok, qwen4())
                self.assertEqual((svc.eos_ids, svc.stop_ids), (set(f["eog"]), set(f["eog"])))

    def test_a_narrower_eos(self):
        """--eos <|im_end|>: the engine ends there only.  <|endoftext|> stays the server's stop id (the engine goes on
        at it), and the FIM ids are tokens like any other."""
        for name, tok, f in vocabularies():
            with self.subTest(vocabulary=name):
                im_end, eot = f["ids"]["<|im_end|>"], f["ids"]["<|endoftext|>"]
                svc = Service(EndingEngine(tok, "Hi.", [im_end]), tok, qwen4())
                self.assertEqual(svc.engine.info["eos"], im_end)       # (one id: the INFO line's number)
                self.assertEqual(svc.eos_ids, {im_end})
                self.assertEqual(svc.stop_ids, {im_end, eot})

    def test_ignore_eos_bans_the_end_set(self):
        for name, tok, f in vocabularies():
            with self.subTest(vocabulary=name):
                svc = Service(EndingEngine(tok, "Hi.", f["eog"]), tok, qwen4())
                req = {"max_tokens": 16, "ignore_eos": True}
                svc.check_request(req)
                self.assertEqual(req["logit_bias"], {i: -100.0 for i in f["eog"]})

    def test_other_templates_keep_their_stop_ids(self):
        """A Qwen3.x template on the same vocabulary keeps the server's usual sets: the FIM ids are no stop ids there,
        and its tokenizer's ids (named by GGUF keys) make eos_ids the stop ids."""
        tok, f = tiny_tokenizer(), facts(TINY_ORACLE)
        svc = Service(EndingEngine(tok, "Hi.", f["eog"]), tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        usual = {f["ids"]["<|im_end|>"], f["ids"]["<|endoftext|>"]}
        self.assertEqual((svc.stop_ids, svc.eos_ids), (usual, usual))
        self.assertIsNone(svc.q4_turns)


class Finish(unittest.TestCase):
    """The finish reason, ignore_eos and an end inside the reasoning agree with the engine."""

    def setUp(self):
        self.tok, self.f = tiny_tokenizer(), facts(TINY_ORACLE)

    def test_every_end_id_ends_the_answer_with_stop(self):
        for text in qwen4moe_chat.END_TEXTS:
            with self.subTest(end=text):
                engine = EndingEngine(self.tok, f"Fine.</think>The answer.{text} and on", self.f["eog"])
                msg, finish, _ = ask(Service(engine, self.tok, qwen4()), question(max_tokens=64))
                self.assertEqual((msg["reasoning_content"], msg["content"], finish), ("Fine.", "The answer.", "stop"))

    def test_an_end_inside_the_reasoning_is_the_engines_end(self):
        """The engine ends at its FIM pad inside the reasoning: the request does not run on as if nothing ended (no
        "length", no marker text); the server goes on from it as it does for every end the engine makes there."""
        engine = EndingEngine(self.tok, ["Let me see<|fim_pad|> more", "So it is.</think>Done."], self.f["eog"])
        msg, finish, _ = ask(Service(engine, self.tok, qwen4()), question(max_tokens=64))
        self.assertEqual(finish, "stop")
        self.assertNotIn("<|fim_pad|>", (msg.get("reasoning_content") or "") + (msg.get("content") or ""))
        self.assertTrue((msg.get("reasoning_content") or "").startswith("Let me see"))

    def test_a_narrower_eos_inside_and_after_the_reasoning(self):
        im_end = self.f["ids"]["<|im_end|>"]
        # inside the reasoning the engine goes on at <|endoftext|>: the server skips it, in one call
        engine = EndingEngine(self.tok, "Let me see<|endoftext|> more.</think>Done.", [im_end])
        msg, finish, _ = ask(Service(engine, self.tok, qwen4()), question(max_tokens=64))
        self.assertEqual((msg["reasoning_content"], msg["content"], finish, engine.calls),
                         ("Let me see more.", "Done.", "stop", 1))
        # after it, <|endoftext|> ends the answer: the server's own stop
        engine = EndingEngine(self.tok, "Fine.</think>The answer.<|endoftext|> and on", [im_end])
        msg, finish, _ = ask(Service(engine, self.tok, qwen4()), question(max_tokens=64))
        self.assertEqual((msg["content"], finish), ("The answer.", "stop"))

    def test_ignore_eos_runs_to_max_tokens(self):
        engine = EndingEngine(self.tok, "Fine.</think>" + "abc " * 40, self.f["eog"])
        svc = Service(engine, self.tok, qwen4())
        body = question(max_tokens=12, ignore_eos=True)
        svc.check_request(body)
        msg, finish, _ = ask(svc, body)
        self.assertEqual(finish, "length")
        self.assertEqual(body["logit_bias"], {i: -100.0 for i in self.f["eog"]})


# ------------------------------------------------------------------------------------------------ thinking budget
def tables(keys: str) -> dict:
    """" think_stop=1,2 think_weak=3 think_dig=4" -> {"think_stop": {1, 2}, ...}."""
    out = {}
    for kv in keys.split():
        k, _, v = kv.partition("=")
        out[k] = {int(x) for x in v.split(",") if x}
    return out


class ThinkingBudget(unittest.TestCase):
    """The engine closes Qwen4's thinking itself (GEN think_budget, think_end, think_soft and the stop tables)."""

    def setUp(self):
        self.tok, self.f = tiny_tokenizer(), facts(TINY_ORACLE)
        self.end = self.f["ids"]["</think>"]
        self.call = self.tok.encode("<tool_call>", parse_special=True)[0]

    def service(self, engine):
        svc = Service(engine, self.tok, qwen4())
        svc.think_budget = SOFT
        return svc

    def test_the_gen_line_at_each_effort_level(self):
        keys = think_stop_tables(self.tok)
        hard = SOFT + server.THINK_GRACE
        for level, effort in (("low", "low"), ("high", "high"), ("max", "xhigh"), ("auto", "high"), ("none", "off"),
                              (None, "high")):
            with self.subTest(level=level):
                engine = SoftCloseEngine(self.tok, REASONING, "Done.")
                msg, finish, ids = ask(self.service(engine), question(level))
                prompt = self.tok.decode(ids)
                self.assertIn(f"Reasoning effort is set to {effort}.", prompt)
                self.assertEqual(len(engine.lines), 1)                 # (one call: no close of the server's)
                if effort == "off":
                    self.assertTrue(prompt.endswith("<think></think>"))
                    self.assertEqual(engine.lines[0], "GEN 8192")          # (no thinking: no budget)
                    self.assertEqual((msg["content"], finish), ("Done.", "stop"))
                    continue
                self.assertEqual(engine.lines[0],
                                 f"GEN 8192 think_budget={hard} think_end={self.end} think_end_also={self.call} "
                                 f"think_soft={SOFT}{keys}")
                self.assertEqual((msg["content"], finish), ("Done.", "stop"))

    def test_the_stop_tables_ids_for_the_vocabulary(self):
        """The tables from the server's tokenizer equal the ones llama.cpp's own piece of every id gives."""
        pieces = json.loads(TINY.read_text(encoding="utf-8"))["llama_vocab"]["qwen4"]["piece"]
        self.assertEqual(len(pieces), self.tok.n_vocab)
        want = {"think_stop": set(), "think_weak": set(), "think_dig": set()}
        for i, h in enumerate(pieces):
            text = bytes.fromhex(h).decode("utf-8", errors="replace")
            if not text:
                continue
            if text[-1].isdigit() or text[-1] == ".":
                want["think_dig"].add(i)
            if server._WEAK_BOUNDARY.fullmatch(text):
                want["think_weak"].add(i)
            elif think_boundary(text):
                want["think_stop"].add(i)
        got = tables(think_stop_tables(self.tok))
        self.assertEqual(got, want)
        self.check_tables(got, self.tok, self.f)

    def check_tables(self, got, tok, f):
        dot, three = tok.encode("."), tok.encode("3")
        self.assertIn(f["nl"], got["think_stop"])                    # (a line's end)
        self.assertTrue(len(dot) == 1 and dot[0] in got["think_weak"] and dot[0] in got["think_dig"])
        self.assertTrue(len(three) == 1 and three[0] in got["think_dig"] and three[0] not in got["think_weak"])
        specials = set(f["ids"].values())                            # (</think>, the end set, <|im_start|>, ...)
        self.assertFalse(specials & (got["think_stop"] | got["think_weak"] | got["think_dig"]))

    def test_the_stop_tables_for_the_real_vocabulary(self):
        tok = real_tokenizer()
        if tok is None or not REAL_ORACLE.exists():
            self.skipTest("the real vocabulary (MAYA_TEST_Q4_VOCAB or bench/qwen4moe/real-vocab.gguf) and its oracle "
                          "(tests/qwen4moe/real_oracle/eog.json) are needed")
        keys = think_stop_tables(tok)
        self.check_tables(tables(keys), tok, facts(REAL_ORACLE))
        self.assertLess(len(keys), 64 << 10)                         # (it rides every budgeted GEN line)

    def test_the_engine_closes_at_a_sentence_end_in_one_call(self):
        engine = SoftCloseEngine(self.tok, REASONING, "Done.")
        msg, finish, ids = ask(self.service(engine), question("high"))
        self.assertEqual(len(engine.lines), 1)                       # (the server never stopped it)
        k = engine.thought
        self.assertGreaterEqual(k, SOFT)
        self.assertLess(k, SOFT + server.THINK_GRACE)
        self.assertEqual(msg["reasoning_content"], self.tok.decode(engine.reasoning[:k]))
        self.assertTrue(msg["reasoning_content"].endswith("above it."), msg["reasoning_content"][-40:])
        self.assertEqual((msg["content"], finish), ("Done.", "stop"))

    def test_an_engine_without_the_soft_close_gets_the_servers(self):
        """An engine that does not say INFO think_soft=1: no stop tables for it, and the server closes the thinking
        itself at the first sentence end past the soft budget - never the hard budget's cut in mid-sentence."""
        engine = SoftCloseEngine(self.tok, REASONING, "Done.", soft=False)
        msg, finish, ids = ask(self.service(engine), question("high"))
        self.assertEqual(engine.lines[0], f"GEN 8192 think_budget={SOFT + server.THINK_GRACE} think_end={self.end} "
                                                 f"think_end_also={self.call}")
        self.assertEqual(len(engine.lines), 2)                       # (the server stopped it, and went on)
        self.assertEqual(engine.prompts[1][-1], self.end)
        k = len(engine.prompts[1]) - len(ids) - 1                    # the reasoning tokens before the close
        self.assertGreaterEqual(k, SOFT)
        self.assertLess(k, SOFT + server.THINK_GRACE)
        self.assertTrue(msg["reasoning_content"].endswith("above it."), msg["reasoning_content"][-40:])
        self.assertEqual((msg["content"], finish), ("Done.", "stop"))

    def test_a_tool_call_ends_the_thinking_budget(self):
        """llama.cpp ends Qwen4's reasoning at <tool_call> too and its budget stops counting there: the GEN line says
        think_end_also=<tool_call>, so the engine never forces </think> into the call - one call, the script whole."""
        call = self.call
        engine = BudgetedScriptEngine(self.tok, self.tok.encode("Look it up first. ") + [call] +
                                      self.tok.encode("\n<function=f>\n" + "x" * 80 + "\n</function>\n") +
                                      self.tok.encode("</tool_call>", parse_special=True) +
                                      self.tok.encode("<|im_end|>", parse_special=True))
        svc = self.service(engine)
        svc.think_budget = 20                                        # (max_tokens 200: the budget stays 20)
        msg, finish, _ = ask(svc, question("high", max_tokens=200))
        self.assertEqual(engine.lines, [f"GEN 200 think_budget=20 think_end={self.end} think_end_also={call}"])
        self.assertLess(engine.script.index(call), 20)              # (the call starts inside the budget)
        self.assertGreater(len(engine.script) - engine.script.index(call), 20)   # (the call runs past the budget)
        self.assertNotIn("</think>", json.dumps(msg))                # (nothing forced into the call)
        self.assertEqual(msg["reasoning_content"].strip(), "Look it up first.")

    def test_without_the_tables_the_server_closes(self):
        """A vocabulary that gives no stop tables (no token list): no think_soft for the engine, and the server's own
        close at the sentence end past the soft budget - its next call's prompt ends with a bare </think>."""
        engine = SoftCloseEngine(self.tok, REASONING, "Done.", soft=False)
        svc = self.service(engine)
        svc._think_stops = ""
        msg, finish, ids = ask(svc, question("high"))
        self.assertNotIn("think_soft", engine.lines[0])
        self.assertEqual(len(engine.lines), 2)
        self.assertEqual(engine.prompts[1][-1], self.end)
        self.assertEqual(engine.prompts[1][:len(ids)], ids)
        self.assertTrue(msg["reasoning_content"].endswith("above it."), msg["reasoning_content"][-40:])
        self.assertEqual((msg["content"], finish), ("Done.", "stop"))

    def test_a_small_max_tokens_keeps_the_answers_reserve(self):
        """max_tokens at THINK_TINY_LIMIT or less lowers the budget to leave the answer its reserve
        (lowered_think_budget: MAYA_GLM_THINK_RESERVE, 1024); the reasoning then closes at that hard budget, so no
        think_soft and no tables go with it."""
        engine = SoftCloseEngine(self.tok, REASONING, "Done.")
        svc = self.service(engine)
        msg, finish, _ = ask(svc, question("high", max_tokens=64))
        reserve = max(64 // 4, min(1024, 64 // 2))
        self.assertEqual(engine.lines[0], f"GEN 64 think_budget={64 - reserve - 1} think_end={self.end} "
                                         f"think_end_also={self.call}")
        self.assertNotIn("think_soft", engine.lines[0])
        self.assertEqual((msg["content"], finish), ("Done.", "stop"))

    def test_only_qwen4_with_the_tables_and_an_engine_that_says_so(self):
        stops, says = {"_think_stops": " think_stop=1 think_weak=2 think_dig=3"}, {"think_soft": 1}
        self.assertTrue(qwen4moe_chat.engine_closes_thinking(qwen4(), stops, says))
        self.assertFalse(qwen4moe_chat.engine_closes_thinking(qwen4(), stops))         # (an engine that does not say so)
        self.assertFalse(qwen4moe_chat.engine_closes_thinking(qwen4(), stops, {"think_soft": 0}))
        self.assertFalse(qwen4moe_chat.engine_closes_thinking(qwen4(), {"_think_stops": ""}, says))
        self.assertFalse(qwen4moe_chat.engine_closes_thinking(qwen4(), None, says))
        for other in ("tools/ds4/chat_template.jinja", "serve/chat_template.jinja"):
            self.assertFalse(qwen4moe_chat.engine_closes_thinking(ChatTemplate(ROOT / other), stops, says), other)

    def test_budget_at_or_above_max_tokens_leaves_answer_room(self):
        """A Qwen4 request whose max_tokens is at or below the thinking budget (e.g. a client sending max_tokens=32768
        against the default 32768 thinking budget) lowers the thinking budget to keep a quarter of max_tokens
        (512..8192 tokens) for the answer, closes </think> inside max_tokens, and delivers non-empty content."""
        # Exact 32768 / 32768 case (harness maxTokens=32768 with default thinking_budget=32768)
        self.assertEqual(Service.lowered_think_budget(32768, 32768, reserve_answer=True), (24575 + 512, 24575))
        self.assertEqual(Service.lowered_think_budget(32768, 16384, reserve_answer=True), (12287 + 512, 12287))
        self.assertEqual(Service.lowered_think_budget(32768, 4096, reserve_answer=True), (3071 + 512, 3071))
        # Explicit smaller budget and larger max_tokens stay untouched
        self.assertEqual(Service.lowered_think_budget(16384, 32768, reserve_answer=True), (16384 + 512, 16384))
        self.assertEqual(Service.lowered_think_budget(32768, 65536, reserve_answer=True), (32768 + 512, 32768))
        # Other models (default reserve_answer=False) are unchanged
        self.assertEqual(Service.lowered_think_budget(32768, 32768), (32768, None))

        # End-to-end with SoftCloseEngine: reasoning longer than max_tokens=2048 still closes and returns the answer
        long_reasoning = REASONING * 4
        engine = SoftCloseEngine(self.tok, long_reasoning, "Done.")
        engine.max_context = 131072
        self.assertGreater(len(engine.reasoning), 2048)
        svc = self.service(engine)
        svc.think_budget = 2048
        msg, finish, _ = ask(svc, question("max", max_tokens=2048))
        self.assertEqual(len(engine.lines), 1)
        self.assertIn("think_budget=1791", engine.lines[0])
        self.assertIn("think_soft=1535", engine.lines[0])
        self.assertEqual((msg["content"], finish), ("Done.", "stop"))
        self.assertTrue(msg["reasoning_content"])
        self.assertLess(engine.thought, 2048)

        # Same with default 32768 budget and max_tokens=32768: GEN carries lowered soft/hard budgets
        engine2 = SoftCloseEngine(self.tok, REASONING, "Done.")
        engine2.max_context = 131072
        svc2 = self.service(engine2)
        svc2.think_budget = 32768
        msg2, finish2, _ = ask(svc2, question("max", max_tokens=32768))
        self.assertIn("GEN 32768 think_budget=25087 ", engine2.lines[0])
        self.assertIn(" think_soft=24575 ", engine2.lines[0])
        self.assertEqual((msg2["content"], finish2), ("Done.", "stop"))


if __name__ == "__main__":
    unittest.main()
