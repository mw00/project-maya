# Project Maya - qwen4moe
"""serve/test_qwen4moe_api_engine.py - Qwen4 through Maya's APIs with the real engine: the HTTP server (serve.server's
serve()), its engine client, and maya-qwen4moe itself on a tiny Qwen4 GGUF (tools/qwen4/make_tiny_gguf.py), whose
tokenizer load_tokenizer reads.  Opt-in, as serve/test_qwen4moe_contract.py:

    MAYA_TEST_Q4_ENGINE=build-q4/maya-qwen4moe MAYA_TEST_Q4_GGUF=bench/qwen4moe/q4tiny-full.gguf \\
        python -m pytest -q serve/test_qwen4moe_api_engine.py

Optional: MAYA_TEST_CONTEXT (default: the GGUF's context_length, at most 4096), MAYA_TEST_READY_S (how long the
start may take, default 300).  Without MAYA_TEST_Q4_ENGINE and MAYA_TEST_Q4_GGUF every test is skipped.

The tiny model's weights are random, so its words mean nothing; what is checked is what the server and the engine
agree on, greedy (temperature 0) so that every answer can be asked for again:

  Chat Completions  whole and streamed (the stream joins to the whole answer); thinking on (the reasoning closed at
                    the budget by the engine itself), off, reasoning_effort none, a small max_tokens that lowers the
                    budget; tools and a tool's result in the prompt (the chat goldens); stop strings, whole and
                    streamed; stop ids (every id of the engine's end set ends the answer, ignore_eos bans them all,
                    one inside the reasoning makes the server go on)
  Anthropic         thinking by default, by budget_tokens, disabled; streamed events; tools; stop_sequences
  Responses         a reasoning item and a message item

Each test reads what the engine was given and what it wrote: the engine client's generate() is wrapped (the prompt
ids, max_new, the GEN keys, every token id the engine wrote) and its stdin is teed (the control lines, STOP).  The
loop guard is off (a random model repeats itself; serve/test_qwen4moe_api.py tests the guard), and the tests whose
subject is the thinking budget ask for ignore_eos, so that the model cannot end inside its reasoning first.
"""
from __future__ import annotations

import codecs
import copy
import json
import os
import re
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

ENGINE = os.environ.get("MAYA_TEST_Q4_ENGINE", "")
GGUF = os.environ.get("MAYA_TEST_Q4_GGUF", "")
READY_S = float(os.environ.get("MAYA_TEST_READY_S", "300"))

CHAT = ROOT / "tests" / "qwen4moe" / "chat"
RENDER = json.loads((CHAT / "render_cases.json").read_text(encoding="utf-8"))
GOLDENS = json.loads((CHAT / "render_goldens.json").read_text(encoding="utf-8"))
CASES = {c["id"]: c for c in RENDER["cases"]}

MODEL = "qwen4moe-tiny"
BUDGET = 64                              # the config's thinking budget (Service.think_budget)
OFF = {"enable_thinking": False}
WEATHER_FN = CASES["tools-one"]["tools"][0]["function"]
ANTHROPIC_TOOLS = [{"name": WEATHER_FN["name"], "description": WEATHER_FN["description"],
                    "input_schema": WEATHER_FN["parameters"]}]
W = None                                 # the module's engine and server (setUpModule)


def sse_events(text: str) -> list:
    """Server-sent events as (event name, data) pairs, in order: the data is JSON, or the string "[DONE]". Comment
    lines (": keep-alive") and blocks without data are no events."""
    events = []
    for chunk in text.replace("\r\n", "\n").split("\n\n"):
        fields = {}
        for row in chunk.splitlines():
            key, sep, value = row.partition(": ")
            if sep and key in ("event", "data"):
                fields[key] = value
        if "data" in fields:
            payload = fields["data"]
            events.append((fields.get("event", ""), payload if payload == "[DONE]" else json.loads(payload)))
    return events


def engine_client():
    """The server's engine client - the class that writes the GEN line and the control lines - found by what it does."""
    from serve import server
    found = [c for c in vars(server).values()
             if isinstance(c, type) and "sampling_keys" in vars(c) and callable(getattr(c, "command", None))]
    if len(found) != 1:
        raise RuntimeError(f"serve/server.py: {len(found)} classes write GEN lines, not one")
    return found[0]


class Tee:
    """The engine's stdin, with every line written to it kept (the control lines)."""

    def __init__(self, f, lines: list):
        self.f, self.lines = f, lines

    def write(self, s):
        self.lines.append(s)
        return self.f.write(s)

    def __getattr__(self, k):
        return getattr(self.f, k)


class World:
    """The real engine behind the server's engine client, and the server on a free port.  close() undoes each part in
    reverse order; a start that fails half-way undoes what it made."""

    def __init__(self):
        self.undo = []
        try:
            self.start()
        except BaseException:
            self.close()
            raise

    def start(self):
        from serve import qwen4moe_chat, server
        from serve.frontend import ChatTemplate
        from serve.qwen4_tokenizer import load_tokenizer
        patch = mock.patch.dict(os.environ, {"MAYA_GPU_RELEASE_S": "0"})
        patch.start()
        self.undo.append(patch.stop)
        tmp = tempfile.TemporaryDirectory(prefix="q4apie-", ignore_cleanup_errors=True)
        self.undo.append(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.tok = load_tokenizer(GGUF)
        ctx = os.environ.get("MAYA_TEST_CONTEXT")
        train = getattr(self.tok, "ctx_train", None)
        context = int(ctx) if ctx else min(4096, int(train or 4096))
        self.args = ["--model", str(Path(GGUF).resolve()), "--max-context", str(context)]
        self.log = self.dir / "engine.log"
        t0 = time.monotonic()
        self.engine = engine_client()(str(Path(ENGINE).resolve()), self.args, cwd=str(self.dir), log=str(self.log))
        self.undo.append(self.engine.log.close)          # (after the engine has ended)
        self.undo.append(self.engine.close)
        if time.monotonic() - t0 > READY_S:
            raise RuntimeError(f"maya-qwen4moe took more than {READY_S} s to start")
        self.context = self.engine.max_context
        self.sent: list[str] = []
        self.engine.proc.stdin = Tee(self.engine.proc.stdin, self.sent)
        self.calls: list[dict] = []
        self.wrap_generate()
        self.think_end = self.tok.encode("</think>", parse_special=True)
        assert len(self.think_end) == 1, self.think_end
        self.think_end = self.think_end[0]
        self.call_open = self.tok.encode("<tool_call>", parse_special=True)
        assert len(self.call_open) == 1, self.call_open
        self.call_open = self.call_open[0]
        self.template = ChatTemplate(qwen4moe_chat.TEMPLATE_FILE)
        self.svc = server.Service(self.engine, self.tok, self.template, model_name=MODEL)
        self.svc.think_budget = BUDGET
        # the loop guard off: a random model repeats itself, and the guard's penalised second call would split an
        # answer in two (serve/test_qwen4moe_api.py tests the guard with scripted answers)
        self.svc.loop_guard = False
        self.httpd = server.serve(self.svc, port=0)
        self.undo.append(self.httpd.server_close)
        self.undo.append(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def wrap_generate(self):
        """engine.generate, recording each call: its prompt, max_new, GEN keys and the ids the engine wrote."""
        eng = self.engine
        inner_generate = eng.generate
        calls = self.calls

        def generate(ids, max_new, sampling, cancel, embeddings=None):
            rec = {"ids": [int(t) for t in ids], "max_new": int(max_new),
                   "keys": eng.sampling_keys(sampling or {}), "tokens": [], "done": False, "closed": False}
            calls.append(rec)
            inner = inner_generate(ids, max_new, sampling, cancel, embeddings)
            try:
                for t in inner:
                    if t is not None:
                        rec["tokens"].append(int(t))
                    yield t
                rec["done"] = True
            finally:
                inner.close()
                rec["closed"] = True
        eng.generate = generate

    def close(self):
        while self.undo:
            step = self.undo.pop()
            try:
                step()
            except Exception as e:                       # (the rest is undone all the same)
                print(f"test_qwen4moe_api_engine: cleanup: {e!r}", file=sys.stderr)


def setUpModule():
    global W
    if not (ENGINE and GGUF):
        raise unittest.SkipTest("set MAYA_TEST_Q4_ENGINE and MAYA_TEST_Q4_GGUF to run the API tests on maya-qwen4moe")
    try:
        import regex  # noqa: F401  (serve/qwen4_tokenizer.py)
    except ImportError:
        raise unittest.SkipTest("the regex module is not installed: serve/qwen4_tokenizer.py needs it") from None
    W = World()


def tearDownModule():
    if W is not None:
        W.close()


def case_request(case_id: str, **extra) -> dict:
    """A render case as a Chat Completions request (its messages, tools and keyword arguments), greedy, then `extra`."""
    case = CASES[case_id]
    req = {"messages": copy.deepcopy(case["messages"]), "temperature": 0}
    if "tools" in case:
        req["tools"] = copy.deepcopy(case["tools"])
    if case.get("kwargs"):
        req["chat_template_kwargs"] = dict(case["kwargs"])
    return {**req, **extra}


class _Api(unittest.TestCase):
    maxDiff = None

    # ---- the engine's side
    def calls_since(self, start: int, n: int | None = 1) -> list[dict]:
        """The engine calls since `start`: `n` of them (None: one or more), each one ended."""
        end = time.monotonic() + 10
        while time.monotonic() < end and not (len(W.calls) >= start + (n or 1) and
                                              all(c["closed"] for c in W.calls[start:])):
            time.sleep(0.01)
        recs = W.calls[start:]
        if n is None:
            self.assertGreaterEqual(len(recs), 1)
        else:
            self.assertEqual(len(recs), n, [(r["max_new"], r["keys"]) for r in recs])
        return recs

    def ids(self, text: str) -> list[int]:
        return W.tok.encode(text, parse_special=True)

    def text(self, ids) -> str:
        return W.tok.decode(list(ids))

    def said(self, ids, final: bool = False) -> str:
        """The text of the engine's tokens as a reply carries it: the server trims a part's ends; a character the
        last tokens left unfinished is held back at the answer's end (however it ended), and written as U+FFFD at the
        reasoning's (final: closed by </think>)."""
        raw = b"".join(W.tok.token_bytes(t) for t in ids)
        return codecs.getincrementaldecoder("utf-8")("replace").decode(raw, final=final).strip()

    def ends(self) -> set:
        return set(W.svc.stop_ids)

    def split(self, rec: dict, thinking: bool):
        """The engine's tokens as (reasoning, answer, ended): the reasoning up to </think> (thinking), the answer up
        to the first stop id, and whether one came."""
        toks = rec["tokens"]
        cut = next((i for i, t in enumerate(toks) if t in self.ends()), None)
        body = toks if cut is None else toks[:cut]
        if not thinking:
            return None, body, cut is not None
        if W.think_end in body:
            i = body.index(W.think_end)
            return body[:i], body[i + 1:], cut is not None
        return body, [], cut is not None

    def think_keys(self, budget: int = BUDGET) -> str:
        return f" think_budget={budget} think_end={W.think_end} think_end_also={W.call_open}"

    def check_think_keys(self, rec: dict, budget: int = BUDGET):
        """The GEN keys of a greedy request with thinking and ignore_eos: the budget, then every end id banned."""
        self.assertTrue(rec["keys"].startswith(" temperature=0" + self.think_keys(budget) + " logit_bias="),
                        rec["keys"])
        for e in sorted(self.ends()):
            self.assertRegex(rec["keys"], rf"logit_bias=(\S*,)?{e}:-100\b")

    def check_prompt(self, rec: dict, golden: str):
        """The engine's prompt is the golden's text, as the GGUF's tokenizer writes it."""
        self.assertEqual(rec["ids"], W.tok.encode(GOLDENS[golden], parse_special=True))

    # ---- HTTP
    def call(self, path: str, body: dict):
        req = urllib.request.Request(W.base + path, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, r.headers.get_content_type(), r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers.get_content_type(), e.read()

    def post(self, path: str, body: dict, n: int = 1):
        """POST -> (its JSON reply, the engine calls it made)."""
        start = len(W.calls)
        code, kind, raw = self.call(path, body)
        self.assertEqual((code, kind), (200, "application/json"), raw[:500])
        return json.loads(raw), self.calls_since(start, n)

    def events(self, path: str, body: dict, n: int = 1):
        """A streamed answer -> ([(event name, data)], the engine calls it made); OpenAI's data lines have no name,
        its final [DONE] is the string."""
        start = len(W.calls)
        code, kind, raw = self.call(path, {**body, "stream": True})
        self.assertEqual((code, kind), (200, "text/event-stream"), raw[:500])
        out = sse_events(raw.decode("utf-8"))
        return out, self.calls_since(start, n)

    def chat(self, body: dict, n: int = 1):
        out, recs = self.post("/v1/chat/completions", body, n)
        return out, (recs[0] if n == 1 else recs)

    @staticmethod
    def joined(events) -> dict:
        """OpenAI chunks joined: {"role", "content", "reasoning_content", "finish", "usage"}."""
        got = {"role": None, "content": "", "reasoning_content": "", "finish": None, "usage": None}
        for _, c in events:
            if c == "[DONE]":
                continue
            if c.get("usage"):
                got["usage"] = c["usage"]
            for ch in c.get("choices", []):
                d = ch.get("delta") or {}
                got["role"] = got["role"] or d.get("role")
                got["content"] += d.get("content") or ""
                got["reasoning_content"] += d.get("reasoning_content") or ""
                got["finish"] = ch.get("finish_reason") or got["finish"]
        return got

    def stop_piece(self, text: str, tokens: list, start: int = 3) -> tuple[str, int]:
        """A stop string from `text` (the answer the engine's `tokens` gave, trimmed) that spans two engine tokens -
        what the streaming hold-back has to handle: (the piece, j) where the text of tokens[:j] ends strictly inside
        the piece's first occurrence, so the server can see it only once token j came.  Printable, with room before
        it."""
        raw = [W.tok.token_bytes(t) for t in tokens]
        full = b"".join(raw).decode("utf-8", errors="replace")
        lead = len(full) - len(full.lstrip())
        self.assertEqual(full.strip(), text)
        for j in range(1, len(tokens)):
            left, right = b"".join(raw[:j]), b"".join(raw[j:])
            head = left.decode("utf-8", errors="replace")
            if head + right.decode("utf-8", errors="replace") != full:
                continue                                    # (the boundary splits a character)
            b = len(head) - lead                            # the token boundary, in `text`
            for before, after in ((1, 1), (1, 2), (2, 1)):
                i = b - before
                piece = text[i:b + after]
                if i < start or len(piece) != before + after:
                    continue
                if piece.isprintable() and "\ufffd" not in piece and piece.strip() == piece \
                        and "<" not in piece and ">" not in piece and text.index(piece) == i:
                    self.assertTrue(i < b < i + len(piece))      # (it spans tokens j - 1 and j)
                    return piece, j
        self.skipTest(f"no stop string across a token boundary in the tiny model's answer {text!r}")


# ------------------------------------------------------------------------------------------------ Chat Completions
class ChatCompletions(_Api):
    def test_whole_thinking_off(self):
        """thinking-off: its golden prompt, no thinking keys; the answer is the engine's tokens up to a stop id (or
        max_tokens); usage counts the engine's prompt and tokens."""
        out, rec = self.chat(case_request("thinking-off", max_tokens=24))
        self.check_prompt(rec, "thinking-off")
        self.assertEqual((rec["max_new"], rec["keys"]), (24, " temperature=0"))
        _, body, ended = self.split(rec, False)
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "stop" if ended else "length")
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertEqual(choice["message"]["content"], self.said(body))
        self.assertNotIn("reasoning_content", choice["message"])
        self.assertEqual(out["usage"]["prompt_tokens"], len(rec["ids"]))
        self.assertEqual(out["usage"]["completion_tokens"], len(rec["tokens"]))
        if not ended:
            self.assertEqual(len(rec["tokens"]), 24)

    def test_whole_thinking_on(self):
        """basic-user (thinking by default): the budget on the GEN line, and the engine closes the reasoning there
        itself (</think> at the budget: ignore_eos keeps the random model from ending first); reasoning_content and
        content split there, the answer runs to max_tokens."""
        out, rec = self.chat(case_request("basic-user", max_tokens=200, ignore_eos=True))
        self.check_prompt(rec, "basic-user")
        self.assertEqual(rec["max_new"], 200)
        self.check_think_keys(rec)
        reasoning, answer, ended = self.split(rec, True)
        toks = rec["tokens"]
        self.assertEqual(toks.index(W.think_end), BUDGET, "the engine did not close the reasoning at its budget")
        self.assertEqual((len(toks), ended, out["choices"][0]["finish_reason"]), (200, False, "length"))
        msg = out["choices"][0]["message"]
        self.assertEqual(msg.get("reasoning_content", ""), self.said(reasoning, True))
        self.assertEqual(msg["content"], self.said(answer))

    def test_small_max_tokens_lowers_the_budget(self):
        """max_tokens 40: the budget is lowered under it (a reserve for the answer), and the engine closes there."""
        out, rec = self.chat(case_request("basic-user", max_tokens=40, ignore_eos=True))
        m = re.match(rf" temperature=0 think_budget=(\d+) think_end={W.think_end} think_end_also={W.call_open} ", rec["keys"])
        self.assertIsNotNone(m, rec["keys"])
        budget = int(m.group(1))
        self.assertLess(budget, 40)
        self.check_think_keys(rec, budget)
        toks = rec["tokens"]
        self.assertEqual(toks.index(W.think_end), budget)
        self.assertEqual((len(toks), out["choices"][0]["finish_reason"]), (40, "length"))
        self.assertTrue(out["choices"][0]["message"]["content"])

    def test_large_max_tokens_closes_at_a_sentence_end(self):
        """max_tokens 1500 (over THINK_TINY_LIMIT: a soft budget of 64, the hard one THINK_GRACE later).  The engine
        says INFO think_soft=1, so it gets the stop tables with GEN think_soft and closes the reasoning itself at its
        first sentence or line end past 64 tokens: one call, never the hard budget's cut in mid-sentence."""
        from serve.server import THINK_GRACE, think_boundary
        self.assertIn("think_soft", W.engine.info)
        out, recs = self.chat(case_request("basic-user", max_tokens=1500, ignore_eos=True), n=None)
        hard = BUDGET + THINK_GRACE
        self.assertEqual(len(recs), 1, "the server stopped the engine (the engine closes the reasoning itself)")
        self.assertTrue(recs[0]["keys"].startswith(
            f" temperature=0 think_budget={hard} think_end={W.think_end} think_end_also={W.call_open} "
            f"think_soft={BUDGET} think_stop="), recs[0]["keys"])
        self.assertIn(" think_weak=", recs[0]["keys"])
        self.assertIn(" think_dig=", recs[0]["keys"])
        toks = recs[0]["tokens"]
        self.assertIn(W.think_end, toks, "the engine did not close the reasoning")
        k = toks.index(W.think_end)                                  # (where </think> was written: token k + 1)
        reasoning = toks[:k]
        self.assertTrue(BUDGET <= k < hard, k)
        self.assertTrue(think_boundary(self.text(reasoning)[-16:]), self.text(reasoning)[-40:])
        for j in range(BUDGET, k):                                   # (the first sentence end past the soft budget)
            self.assertFalse(think_boundary(self.text(reasoning[:j])[-16:]), (j, self.text(reasoning[:j])[-40:]))
        self.assertEqual(out["choices"][0]["message"].get("reasoning_content", ""), self.said(reasoning, True))

    def test_a_tool_call_ends_the_budget(self):
        """llama.cpp ends Qwen4's reasoning at <tool_call> too, and its budget with it: GEN think_end_also=<tool_call>
        (PROTOCOL.md 6.2), and the engine forces no </think> after one in the reasoning (logit_bias makes the model
        write it first; without the key the engine forced </think> at the budget, inside the call)."""
        bias = {str(W.call_open): 100}
        out, rec = self.chat(case_request("basic-user", max_tokens=120, ignore_eos=True, logit_bias=bias))
        m = re.match(rf" temperature=0 think_budget=(\d+) think_end={W.think_end} think_end_also={W.call_open} ",
                     rec["keys"])
        self.assertIsNotNone(m, rec["keys"])
        self.assertEqual(rec["tokens"][0], W.call_open)
        self.assertGreater(len(rec["tokens"]), int(m.group(1)) + 1)  # (it ran past where the budget fell)
        self.assertNotIn(W.think_end, rec["tokens"])

    def test_reasoning_effort_none(self):
        """reasoning_effort none: no thinking keys, no reasoning."""
        out, rec = self.chat(case_request("basic-user", max_tokens=16, reasoning_effort="none"))
        self.assertEqual(rec["keys"], " temperature=0")
        self.assertNotIn("reasoning_content", out["choices"][0]["message"])
        self.assertEqual(out["choices"][0]["message"]["content"], self.said(self.split(rec, False)[1]))

    def test_stream_is_the_whole_answer(self):
        """The same greedy request whole and streamed: one engine call each, the same tokens, the stream's deltas
        join to the whole answer, the same finish; the role first, [DONE] last."""
        for case, kw in (("basic-user", {"ignore_eos": True}), ("thinking-off", {})):
            with self.subTest(case):
                body = case_request(case, max_tokens=120, **kw)
                whole, rec1 = self.chat(body)
                events, (rec2,) = self.events("/v1/chat/completions", body)
                self.assertEqual(rec2["tokens"], rec1["tokens"])
                self.assertEqual(rec2["keys"], rec1["keys"])
                self.assertEqual(events[-1], ("", "[DONE]"))
                first = events[0][1]["choices"][0]["delta"]
                self.assertEqual(first.get("role"), "assistant")
                got = self.joined(events)
                msg = whole["choices"][0]
                self.assertEqual(got["content"], msg["message"]["content"])
                self.assertEqual(got["reasoning_content"], msg["message"].get("reasoning_content", ""))
                self.assertEqual(got["finish"], msg["finish_reason"])
                if got["usage"] is not None:
                    self.assertEqual(got["usage"]["completion_tokens"], whole["usage"]["completion_tokens"])

    def test_same_request_again(self):
        """Greedy: the same request again gets the same tokens, and the engine reuses the prompt it has."""
        body = case_request("thinking-off", max_tokens=12)
        a, rec1 = self.chat(body)
        b, rec2 = self.chat(body)
        self.assertEqual(rec2["tokens"], rec1["tokens"])
        self.assertEqual(b["choices"][0]["message"]["content"], a["choices"][0]["message"]["content"])
        self.assertGreater(b["usage"]["prompt_tokens_details"]["cached_tokens"], 0)

    def test_tools_and_a_tool_result(self):
        """tools-one and tool-result-one: the tools and the tool's turn reach the engine as the goldens have them."""
        for case in ("tools-one", "tools-thinking-off", "tool-result-one", "tool-results-several"):
            with self.subTest(case):
                out, rec = self.chat(case_request(case, max_tokens=16))
                self.check_prompt(rec, case)
                choice = out["choices"][0]
                self.assertIn(choice["finish_reason"], ("stop", "length", "tool_calls"))
                self.assertEqual(out["usage"]["prompt_tokens"], len(rec["ids"]))

    def test_stop_strings(self):
        """A stop string from the greedy answer: the answer ends before it, finish stop, the engine STOPped (or it
        ended there itself); streamed alike."""
        body = case_request("thinking-off", max_tokens=48)
        whole, rec = self.chat(body)
        text = whole["choices"][0]["message"]["content"]
        _, answer, _ = self.split(rec, False)
        piece, j = self.stop_piece(text, answer)
        want = text[:text.index(piece)]
        sent0 = len(W.sent)
        out, rec2 = self.chat({**body, "stop": [piece]})
        self.assertEqual(out["choices"][0]["message"]["content"], want)
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")
        self.assertEqual(rec2["tokens"], rec["tokens"][:len(rec2["tokens"])])
        self.assertGreater(len(rec2["tokens"]), j)                   # (it needed the token after the boundary)
        self.assertLess(len(rec2["tokens"]), len(rec["tokens"]))
        self.assertIn("STOP\n", W.sent[sent0:])
        events, (rec3,) = self.events("/v1/chat/completions", {**body, "stop": piece})
        got = self.joined(events)
        self.assertEqual((got["content"], got["finish"]), (want, "stop"))
        self.assertGreater(len(rec3["tokens"]), j)                   # (streamed: held back across the boundary)

    def test_stop_ids_are_the_engines_end_set(self):
        """The server's stop and end ids are the engine's own end set (INFO eos); each one the engine writes ends
        the answer: finish stop, nothing said (logit_bias makes the model write it first)."""
        eos = {int(x) for x in str(W.engine.info.get("eos", "")).split(",") if x}
        self.assertTrue(eos)
        self.assertEqual(set(W.svc.eos_ids), eos)
        self.assertLessEqual(eos, self.ends())
        for e in sorted(self.ends()):
            with self.subTest(id=e, text=self.text([e])):
                out, rec = self.chat(case_request("thinking-off", max_tokens=8, logit_bias={str(e): 100}))
                self.assertIn(f"logit_bias={e}:100", rec["keys"])
                self.assertEqual(rec["tokens"][:1], [e])
                self.assertEqual(out["choices"][0]["finish_reason"], "stop")
                self.assertIsNone(out["choices"][0]["message"]["content"])

    def test_an_end_id_inside_the_reasoning(self):
        """An end id written inside the reasoning is no answer: the server goes on with the thinking (a second call,
        its prompt the first one's and more), then asks for the answer with the thinking closed (a third call, no
        thinking keys); a model that still ends at once gets finish stop and the server's note, not an empty
        answer.  (logit_bias makes the model write the end id first, every time.)"""
        for e in sorted({min(self.ends()), max(self.ends())}):
            with self.subTest(id=e, text=self.text([e])):
                out, recs = self.chat(case_request("basic-user", max_tokens=64, logit_bias={str(e): 100}), 3)
                self.assertEqual([r["tokens"] for r in recs], [[e]] * 3)
                self.assertIn(" think_budget=", recs[0]["keys"])
                self.assertEqual(recs[1]["keys"], recs[0]["keys"])
                self.assertEqual(recs[1]["ids"][:len(recs[0]["ids"])], recs[0]["ids"])
                self.assertEqual(recs[2]["ids"][:len(recs[0]["ids"])], recs[0]["ids"])
                self.assertNotIn("think_", recs[2]["keys"])
                self.assertEqual(recs[2]["ids"][-2:], self.ids("<think></think>"))
                self.assertEqual(out["choices"][0]["finish_reason"], "stop")
                self.assertTrue(out["choices"][0]["message"]["content"])
                self.assertNotIn("reasoning_content", out["choices"][0]["message"])

    def test_ignore_eos(self):
        """ignore_eos: every end id banned on the GEN line; the answer runs to max_tokens."""
        out, rec = self.chat(case_request("thinking-off", max_tokens=16, ignore_eos=True))
        for e in sorted(self.ends()):
            self.assertRegex(rec["keys"], rf"logit_bias=(\S*,)?{e}:-100\b")
        self.assertEqual(len(rec["tokens"]), 16)
        self.assertFalse(set(rec["tokens"]) & self.ends())
        self.assertEqual(out["choices"][0]["finish_reason"], "length")


# ------------------------------------------------------------------------------------------------ Anthropic
class AnthropicMessages(_Api):
    def messages(self, body: dict):
        out, (rec,) = self.post("/v1/messages", {"temperature": 0, **body})
        return out, rec

    def blocks(self, rec: dict, thinking: bool) -> list:
        reasoning, answer, ended = self.split(rec, thinking)
        out = []
        if thinking and self.said(reasoning, True):
            out.append({"type": "thinking", "thinking": self.said(reasoning, True), "signature": ""})
        if self.said(answer):
            out.append({"type": "text", "text": self.said(answer)})
        return out

    def test_thinking_default_budget_tokens_and_disabled(self):
        """No thinking field and budget_tokens: the engine gets the budget and closes the reasoning; disabled: no
        thinking keys, no thinking block.  The blocks are the engine's tokens split at </think>."""
        ask = CASES["basic-user"]["messages"]
        for thinking in (None, {"type": "enabled", "budget_tokens": 1024}, {"type": "disabled"}):
            with self.subTest(thinking):
                body = {"max_tokens": 200, "messages": ask, "ignore_eos": True}
                if thinking:
                    body["thinking"] = thinking
                on = thinking is None or thinking["type"] == "enabled"
                out, rec = self.messages(body)
                if on:
                    self.check_think_keys(rec)
                    self.assertEqual(rec["tokens"].index(W.think_end), BUDGET)
                else:
                    self.assertTrue(rec["keys"].startswith(" temperature=0 logit_bias="), rec["keys"])
                self.assertEqual(out["content"], self.blocks(rec, on))
                _, _, ended = self.split(rec, on)
                self.assertEqual(out["stop_reason"], "end_turn" if ended else "max_tokens")
                self.assertEqual(out["usage"]["output_tokens"], len(rec["tokens"]))

    def test_stream(self):
        """Streamed: message_start first, message_stop last; the deltas join to the whole reply's blocks."""
        body = {"max_tokens": 120, "messages": CASES["basic-user"]["messages"], "ignore_eos": True}
        whole, rec1 = self.messages(body)
        events, (rec2,) = self.events("/v1/messages", {"temperature": 0, **body})
        self.assertEqual(rec2["tokens"], rec1["tokens"])
        names = [n for n, _ in events]
        self.assertEqual((names[0], names[-1]), ("message_start", "message_stop"))
        blocks = {}
        for name, data in events:
            if name == "content_block_start":
                blocks[data["index"]] = dict(data["content_block"])
            elif name == "content_block_delta":
                d = data["delta"]
                b = blocks[data["index"]]
                if d["type"] == "thinking_delta":
                    b["thinking"] = b.get("thinking", "") + d["thinking"]
                elif d["type"] == "text_delta":
                    b["text"] = b.get("text", "") + d["text"]
                elif d["type"] == "signature_delta":
                    b["signature"] = b.get("signature", "") + d["signature"]
        got = [blocks[i] for i in sorted(blocks)]
        self.assertEqual([b["type"] for b in got], [b["type"] for b in whole["content"]])
        for g, w in zip(got, whole["content"]):
            key = "thinking" if w["type"] == "thinking" else "text"
            self.assertEqual(g.get(key, "").strip(), w[key])
        delta = [d for n, d in events if n == "message_delta"]
        self.assertEqual(delta[-1]["delta"]["stop_reason"], whole["stop_reason"])

    def test_tools(self):
        """Anthropic's tools reach the engine as the golden's (OpenAI form).  (The random model may write an end id
        inside its reasoning: the server then goes on with more calls - the first one's prompt is the golden.)"""
        ask = [{"role": "user", "content": CASES["tools-one"]["messages"][0]["content"]}]
        out, recs = self.post("/v1/messages", {"temperature": 0, "max_tokens": 200, "tools": ANTHROPIC_TOOLS,
                                               "messages": ask}, None)
        self.check_prompt(recs[0], "tools-one")
        self.assertIn(out["stop_reason"], ("end_turn", "max_tokens", "tool_use"))

    def test_stop_sequences(self):
        """stop_sequences: the text ends before it, stop_reason stop_sequence, the sequence named."""
        body = {"max_tokens": 48, "messages": CASES["basic-user"]["messages"], "thinking": {"type": "disabled"}}
        whole, rec = self.messages(body)
        text = "".join(b.get("text", "") for b in whole["content"])
        _, answer, _ = self.split(rec, False)
        piece, _ = self.stop_piece(text, answer)
        out, _ = self.messages({**body, "stop_sequences": [piece]})
        self.assertEqual((out["stop_reason"], out["stop_sequence"]), ("stop_sequence", piece))
        self.assertEqual("".join(b.get("text", "") for b in out["content"]), text[:text.index(piece)])


# ------------------------------------------------------------------------------------------------ Responses
class Responses(_Api):
    def test_reasoning_and_message_items(self):
        """A reasoning item (the engine's reasoning) and a message item (its answer).  (Responses takes no
        ignore_eos: when the random model writes an end id inside its reasoning, the server goes on with more calls,
        and only the items' kinds are checked.)"""
        out, recs = self.post("/v1/responses", {"input": "Hello! Who are you?", "max_output_tokens": 200,
                                                "temperature": 0}, None)
        self.assertEqual(recs[0]["keys"], " temperature=0" + self.think_keys())
        kinds = [o["type"] for o in out["output"]]
        self.assertEqual(kinds[-1:], ["message"])
        if len(recs) > 1:
            return
        reasoning, answer, _ = self.split(recs[0], True)
        if self.said(reasoning, True):
            self.assertEqual(kinds[0], "reasoning")
            self.assertEqual(out["output"][0]["content"][0]["text"], self.said(reasoning, True))
        self.assertEqual(out["output"][-1]["content"][0]["text"], self.said(answer))


if __name__ == "__main__":
    unittest.main()
