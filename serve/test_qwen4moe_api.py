# Project Maya - qwen4moe
"""serve/test_qwen4moe_api.py - Qwen4 through every API Maya serves, end to end: the real HTTP server (serve.server's
serve()), its engine client and serve/qwen4moe_fake_engine.py, a maya-qwen4moe stand-in that speaks
docs/qwen4moe/PROTOCOL.md over the pipes, with the tiny Qwen4 GGUF's tokenizer (tools/qwen4/make_tiny_gguf.py, read
by load_tokenizer) and tools/qwen4/chat_template.jinja.  No model, no GPU:

  Chat Completions  plain and streamed; Qwen3-Coder XML tool calls (one, two in parallel, after reasoning and text)
                    and a tool's result back in; stop strings (the engine is STOPped); max_tokens, and the thinking
                    budget a small one lowers (the engine closes the thinking); logprobs from the engine's LP lines;
                    reasoning_effort none / minimal / low / medium / high / max / xhigh / auto; the template's own
                    conflicts as a 400; the sampling keys of the GEN line
  Anthropic         thinking blocks (by default, by budget_tokens, disabled), tool_use / tool_result, stream events
  Responses         reasoning items, function_call / function_call_output, stream events
  Maya's model API  /api/version, /api/tags, /api/ps, /api/show, /api/chat (whole, streamed, think false, tools),
                    /api/generate
  The loop guard    a loop in the answer: the engine STOPped, the repeats dropped, the answer goes on with a penalty
                    (its GEN keys); a second loop ends it
  The fake itself   its INFO, its end set against llama.cpp's, its echo mode, and the contract test
                    (serve/test_qwen4moe_contract.py) run against it

Each test checks what the engine was given - its GEN line (max_new, the keys) and the prompt, against the chat goldens
of tests/qwen4moe/chat/ where one applies - and the exact reply: the JSON, or every event of the stream (the deltas of
a tool call's arguments, whose split follows the parser, joined).  Ids and times are masked; usage and timings come
from the engine's own DONE line (the fake's modelled clock: 20,000 prompt and 1,000 written tokens a second).  One
engine and one server for the module; each test scripts the answers it needs (MAYA_Q4_FAKE_SCRIPT) and reads what the
engine got (MAYA_Q4_FAKE_RECORD).  Three tests are expected failures, each a gap of the server's shared code that a
Qwen4 client sees (its docstring says which).

    python -m pytest -q serve/test_qwen4moe_api.py
"""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve import frontend, loop_guard, qwen4moe_chat, server  # noqa: E402
from serve import qwen4moe_fake_engine as fake  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.qwen4_tokenizer import load_tokenizer  # noqa: E402

CHAT = ROOT / "tests" / "qwen4moe" / "chat"
RENDER = json.loads((CHAT / "render_cases.json").read_text(encoding="utf-8"))
GOLDENS = json.loads((CHAT / "render_goldens.json").read_text(encoding="utf-8"))
PARSE = json.loads((CHAT / "parse_cases.json").read_text(encoding="utf-8"))
CASES = {c["id"]: c for c in RENDER["cases"]}
PARSED = {c["id"]: c for c in PARSE["cases"]}
ORACLE = ROOT / "tests" / "qwen4moe" / "oracle" / "tokenize.json"     # llama.cpp's ids for the tiny vocabulary
EOG_GOLDENS = ROOT / "tests" / "qwen4moe" / "eog_goldens.json"         # llama.cpp's end sets of vocabulary variants

MODEL = "qwen4moe-tiny"                 # the server's model name (its replies' "model")
CONFIG = "maya-qwen4moe-tiny"           # its config's name: the model API's
CONTEXT = 8192                          # --max-context: READY's context
SLACK = 8                               # the server's room: len(prompt) + max_new + 8 <= context (PROTOCOL.md 1.4)
BUDGET = 32768                          # the thinking budget main() gives a config that sets none
END = "<|im_end|>"
CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
WEATHER = CASES["tools-one"]["tools"]                                    # get_weather, OpenAI's form
WEATHER_FN = WEATHER[0]["function"]
ANTHROPIC_TOOLS = [{"name": WEATHER_FN["name"], "description": WEATHER_FN["description"],
                    "input_schema": WEATHER_FN["parameters"]}]
RESPONSES_TOOLS = [{"type": "function", **WEATHER_FN}]
ID = re.compile(r"(chatcmpl|resp|msg|rs|fc|call|toolu)[-_][0-9a-f]{16,}")
W = None                                # the module's engine and server (setUpModule)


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
    found = [c for c in vars(server).values()
             if isinstance(c, type) and "sampling_keys" in vars(c) and callable(getattr(c, "command", None))]
    if len(found) != 1:
        raise RuntimeError(f"serve/server.py: {len(found)} classes write GEN lines, not one")
    return found[0]


class World:
    """The tiny GGUF, the fake engine behind the server's engine client, and the server on a free port.  Each part is
    undone in reverse order by close(); a start that fails half-way undoes what it made."""

    def __init__(self):
        self.undo = []
        try:
            self.start()
        except BaseException:
            self.close()
            raise

    def start(self):
        patch = mock.patch.dict(os.environ, {"MAYA_GPU_RELEASE_S": "0"})
        patch.start()
        self.undo.append(patch.stop)
        tmp = tempfile.TemporaryDirectory(prefix="q4api-", ignore_cleanup_errors=True)
        self.undo.append(tmp.cleanup)
        d = self.dir = Path(tmp.name)
        made = subprocess.run([sys.executable, str(ROOT / "tools" / "qwen4" / "make_tiny_gguf.py"), "--out",
                               str(d / "tiny"), "--variant", "q4tiny-full"], capture_output=True, text=True,
                              timeout=300)
        if made.returncode:
            raise RuntimeError(f"tools/qwen4/make_tiny_gguf.py failed: {made.stdout}{made.stderr}")
        self.gguf = d / "tiny" / "q4tiny-full.gguf"
        self.md, _ = fake.read_gguf(self.gguf)
        names = self.md["tokenizer.ggml.tokens"]
        self.think_end, self.im_end = names.index("</think>"), names.index(END)
        self.call_open = names.index("<tool_call>")
        self.exe = fake.write_wrapper(d / "bin")
        self.script, self.record = d / "script.json", d / "record.jsonl"
        self.script.write_text("[]", encoding="utf-8")
        self.nonce = 0
        env = dict(os.environ, MAYA_Q4_FAKE_SCRIPT=str(self.script), MAYA_Q4_FAKE_RECORD=str(self.record),
                   MAYA_Q4_FAKE_ECHO="0")
        self.args = ["--model", str(self.gguf), "--max-context", str(CONTEXT)]
        self.engine = engine_client()(self.exe, self.args, env=env, log=str(d / "engine.log"))
        self.undo.append(self.engine.log.close)          # (after the engine has ended)
        self.undo.append(self.engine.close)
        self.tok = load_tokenizer(str(self.gguf))
        self.template = ChatTemplate(qwen4moe_chat.TEMPLATE_FILE)
        self.svc = server.Service(self.engine, self.tok, self.template, model_name=MODEL)
        self.svc.think_budget = BUDGET
        self.config = d / f"{CONFIG}.json"
        self.config.write_text(json.dumps({"model_name": MODEL, "exe": self.exe, "args": self.args}),
                               encoding="utf-8")
        self.svc.config_path = str(self.config)
        self.svc.model_management = True
        self.httpd = server.serve(self.svc, port=0)
        self.undo.append(self.httpd.server_close)
        self.undo.append(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        while self.undo:
            step = self.undo.pop()
            try:
                step()
            except Exception as e:                       # (the rest is undone all the same)
                print(f"test_qwen4moe_api: cleanup: {e!r}", file=sys.stderr)


def setUpModule():
    global W
    try:
        import numpy  # noqa: F401  (tools/qwen4/make_tiny_gguf.py writes the tiny GGUF with it)
    except ImportError:
        raise unittest.SkipTest("numpy is not installed: tools/qwen4/make_tiny_gguf.py needs it") from None
    W = World()


def tearDownModule():
    if W is not None:
        W.close()


# ------------------------------------------------------------------------------------------------ requests
def case_request(case_id: str, kwargs: bool = True, **extra) -> dict:
    """A render case as a Chat Completions request: its messages, its tools, its keyword arguments as
    chat_template_kwargs (kwargs=False: left out), then `extra`."""
    case = CASES[case_id]
    req = {"messages": copy.deepcopy(case["messages"])}
    if "tools" in case:
        req["tools"] = copy.deepcopy(case["tools"])
    if kwargs and case.get("kwargs"):
        req["chat_template_kwargs"] = dict(case["kwargs"])
    return {**req, **extra}


def parse_request(case: dict) -> dict:
    """The request a parse case stands for: its messages (by default one user turn, "Hey there!"), its thinking
    switch and its tools by name, with room for 4096 new tokens."""
    opts = case["options"]
    turns = opts.get("messages") or [{"role": "user", "content": "Hey there!"}]
    req = dict(messages=copy.deepcopy(turns), max_tokens=4096,
               chat_template_kwargs=dict(enable_thinking=opts.get("enable_thinking", True)))
    names = opts.get("tools") or ()
    if names:
        req.update(tools=[copy.deepcopy(PARSE["tools"][name]) for name in names],
                   tool_choice=opts.get("tool_choice", "auto"),
                   parallel_tool_calls=bool(opts.get("parallel_tool_calls")))
    return req


def rendered(req: dict) -> str:
    """The template's own prompt for a request of parse_request (no golden is written for it)."""
    return W.template.render(req["messages"], tools=req.get("tools"), add_generation_prompt=True,
                             **req.get("chat_template_kwargs", {}))


def conversation(prompt: str) -> str:
    """A prompt without its first system turn (the effort line and the tools)."""
    head = "<|im_end|>\n"
    return prompt[prompt.index(head) + len(head):]


# ------------------------------------------------------------------------------------------------ what came back
def is_time(v) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return abs(time.time() - v) < 86400
    if isinstance(v, str):
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
            return True
        except ValueError:
            return False
    return False


def masked(obj):
    """`obj` with the server's random ids as <kind#n> (the n-th distinct one of its kind, in order) and its clock's
    values as <time> (created, created_at, completed_at, modified_at) and <ns> (the model API's durations)."""
    seen: dict = {}

    def walk(x, key=None):
        if isinstance(x, dict):
            return {k: walk(v, k) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(walk(v) for v in x)
        if key in ("created", "created_at", "completed_at", "modified_at") and is_time(x):
            return "<time>"
        if isinstance(key, str) and key.endswith("_duration") and isinstance(x, int) and x >= 0:
            return "<ns>"
        if isinstance(x, str) and ID.fullmatch(x):
            kind = ID.fullmatch(x).group(1)
            mine = seen.setdefault(kind, {})
            return f"<{kind}#{mine.setdefault(x, len(mine) + 1)}>"
        return x
    return walk(obj)


def done_of(rec: dict) -> dict:
    """A record's DONE line: generated, prompt_tokens, prompt_ms, decode_ms, finish, reused."""
    f = rec["out"][-1].split()
    assert f[0] == "DONE", rec["out"][-1]
    return {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
            "decode_ms": float(f[4]), "finish": f[5], "reused": int(f[8])}


def written(rec: dict) -> list[int]:
    return [int(x.split()[1]) for x in rec["out"] if x.startswith("T ")]


def timings(rec: dict, predicted_n: int) -> dict:
    """llama.cpp's timings of a request from its engine call's DONE (cache_n: what the engine reused)."""
    d = done_of(rec)
    cache_n = d["reused"]
    prompt_n, pm, dm, g = d["prompt_tokens"] - cache_n, d["prompt_ms"], d["decode_ms"], d["generated"]
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(pm, 1),
            "prompt_per_token_ms": round(pm / prompt_n, 3), "prompt_per_second": round(prompt_n / (pm / 1000), 1),
            "predicted_n": predicted_n, "predicted_ms": round(dm, 1), "predicted_per_token_ms": round(dm / g, 3),
            "predicted_per_second": round(g / (dm / 1000), 1), "draft_n": 0, "draft_n_accepted": 0}


def openai_usage(rec: dict, completion: int) -> dict:
    n = len(rec["ids"])
    return {"prompt_tokens": n, "completion_tokens": completion, "total_tokens": n + completion,
            "prompt_tokens_details": {"cached_tokens": rec["reused"]}}


def openai_reply(rec: dict, message: dict, finish: str, completion: int | None = None, logprobs=None) -> dict:
    """A chat.completion as the server writes it for one engine call (`completion`: the tokens the answer counts,
    by default all the engine wrote)."""
    g = done_of(rec)["generated"] if completion is None else completion
    choice = {"index": 0, "message": message, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {"id": "<chatcmpl#1>", "object": "chat.completion", "created": "<time>", "model": MODEL,
            "choices": [choice], "usage": openai_usage(rec, g), "timings": timings(rec, g)}


def chunk(delta: dict, finish=None, **extra) -> dict:
    c = {"id": "<chatcmpl#1>", "object": "chat.completion.chunk", "created": "<time>", "model": MODEL,
         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    c.update(extra)
    return c


def last_chunk(rec: dict, finish: str, completion: int | None = None) -> dict:
    g = done_of(rec)["generated"] if completion is None else completion
    return chunk({}, finish, usage=openai_usage(rec, g), timings=timings(rec, g))


def joined_chunks(chunks: list) -> list:
    """OpenAI chunks with a row of text deltas of one kind joined into one chunk, and a tool call's argument deltas
    joined into the chunk that opened the call (their split follows the tokens and the parser's hold-back)."""
    out = []
    for c in chunks:
        if out and isinstance(c, dict) and isinstance(out[-1], dict):
            a, b = out[-1]["choices"][0], c["choices"][0]
            if a["finish_reason"] is None and b["finish_reason"] is None and "logprobs" not in b:
                da, db = a["delta"], b["delta"]
                if len(db) == 1 and da.keys() == db.keys() and next(iter(db)) in ("content", "reasoning_content"):
                    key = next(iter(db))
                    da[key] += db[key]
                    continue
                ta, tb = da.get("tool_calls"), db.get("tool_calls")
                if ta and tb and len(db) == 1 and len(tb) == 1 and set(tb[0]) == {"index", "function"} and \
                        set(tb[0]["function"]) == {"arguments"} and ta[-1]["index"] == tb[0]["index"]:
                    ta[-1]["function"]["arguments"] += tb[0]["function"]["arguments"]
                    continue
        out.append(c)
    return out


def joined_blocks(events: list) -> list:
    """Anthropic's events with a block's deltas in a row (thinking, text or a tool's JSON) joined into one."""
    out = []
    for name, data in events:
        if out and name == "content_block_delta" and out[-1][0] == name and \
                out[-1][1]["index"] == data["index"] and out[-1][1]["delta"]["type"] == data["delta"]["type"]:
            field = next(k for k in data["delta"] if k != "type")
            out[-1][1]["delta"][field] += data["delta"][field]
            continue
        out.append((name, data))
    return out


def anthropic_reply(rec: dict, content: list, stop_reason: str) -> dict:
    n, reused = len(rec["ids"]), rec["reused"]
    return {"id": "<msg#1>", "type": "message", "role": "assistant", "model": MODEL, "content": content,
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": n - reused, "output_tokens": done_of(rec)["generated"],
                      "cache_read_input_tokens": reused}}


def response_object(status: str, output: list, usage, tools=(), effort=None) -> dict:
    """A Responses API response object as the server writes it (no instructions, no limit, the default text format)."""
    obj = {"id": "<resp#1>", "object": "response", "created_at": "<time>", "status": status, "error": None,
           "incomplete_details": None, "model": MODEL, "output": output, "instructions": None,
           "max_output_tokens": None, "tools": list(tools), "tool_choice": "auto", "parallel_tool_calls": True,
           "reasoning": {"effort": effort, "summary": None}, "text": {"format": {"type": "text"}},
           "temperature": None, "top_p": None, "metadata": {}, "store": False, "background": False,
           "previous_response_id": None, "truncation": "disabled", "usage": usage}
    if status == "completed":
        obj["completed_at"] = "<time>"
    return obj


def responses_usage(rec: dict, reasoning: int) -> dict:
    n, g = len(rec["ids"]), done_of(rec)["generated"]
    return {"input_tokens": n, "output_tokens": g, "total_tokens": n + g,
            "input_tokens_details": {"cached_tokens": rec["reused"], "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": reasoning}}


def reasoning_item(n: int, text: str) -> dict:
    return {"id": f"<rs#{n}>", "type": "reasoning", "status": "completed", "summary": [],
            "content": [{"type": "reasoning_text", "text": text}]}


def message_item(n: int, text: str) -> dict:
    return {"id": f"<msg#{n}>", "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]}


# ------------------------------------------------------------------------------------------------ the tests' base
class _Api(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        frontend._TOOL_ORDERS.clear()      # (stable_tool_order keeps a tool set's first order for the process)

    # ---- the engine's side
    def ids(self, text: str) -> list[int]:
        return W.tok.encode(text, parse_special=True)

    def pieces(self, text: str) -> list[str]:
        """The text each token of `text` stands for (one stream delta a token, for plain ASCII text)."""
        return [W.tok.token_bytes(t).decode("utf-8") for t in self.ids(text)]

    def answer(self, *texts: str):
        """The engine's next answers, one a GEN (the last repeats): each text's ids as the model writes them."""
        W.nonce += 1
        W.script.write_text(json.dumps({"answers": [self.ids(t) for t in texts], "n": W.nonce}), encoding="utf-8")

    @staticmethod
    def records() -> list[dict]:
        try:
            text = W.record.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def new_records(self, start: int, n: int = 1) -> list[dict]:
        """The `n` engine calls since `start` records (a STOPped call's record comes when the STOP has landed)."""
        end = time.monotonic() + 10
        while len(self.records()) < start + n and time.monotonic() < end:
            time.sleep(0.01)
        recs = self.records()[start:]
        self.assertEqual(len(recs), n, [r["line"].rsplit(" ", 1)[0] for r in recs])
        return recs

    def check_gen(self, rec: dict, keys: str = "", max_new: int | None = None, golden: str | None = None,
                  prompt: str | None = None):
        """The GEN line: `GEN <max_new><keys> <ids>` (max_new by default all the room the context leaves), its prompt
        the golden's (its ids those of the golden's text) or `prompt`."""
        ids = rec["ids"]
        if golden is not None:
            prompt = GOLDENS[golden]
            self.assertIsInstance(prompt, str, golden)
        if prompt is not None:
            self.assertEqual(W.tok.decode(ids), prompt)
            self.assertEqual(ids, self.ids(prompt))
        want = CONTEXT - SLACK - len(ids) if max_new is None else max_new
        if self._THINK_AUTO in keys:
            keys = keys.replace(self._THINK_AUTO, self.thinking(max_new=want))
        self.assertEqual(rec["line"], f"GEN {want}{keys} {','.join(map(str, ids))}")

    _THINK_AUTO = "\x00THINK\x00"

    @classmethod
    def thinking(cls, budget: int | None = None, *, max_new: int | None = None, rec: dict | None = None) -> str:
        if budget is not None:
            return f" think_budget={budget} think_end={W.think_end} think_end_also={W.call_open}"
        if max_new is None and rec is None:
            return cls._THINK_AUTO
        want = max_new if max_new is not None else CONTEXT - SLACK - len(rec["ids"])
        hard, soft = server.Service.lowered_think_budget(BUDGET, want, reserve_answer=True)
        out = f" think_budget={hard} think_end={W.think_end} think_end_also={W.call_open}"
        if soft is not None:
            out += f" think_soft={soft}{server.think_stop_tables(W.tok)}"
        return out

    # ---- HTTP
    def call(self, method: str, path: str, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(W.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.headers.get_content_type(), r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers.get_content_type(), e.read()

    def post(self, path: str, body: dict):
        code, kind, raw = self.call("POST", path, body)
        self.assertEqual(kind, "application/json", raw[:300])
        return code, json.loads(raw)

    def get(self, path: str):
        code, kind, raw = self.call("GET", path)
        self.assertEqual((code, kind), (200, "application/json"), raw[:300])
        return json.loads(raw)

    def events(self, path: str, body: dict) -> list[tuple[str, object]]:
        """A streamed answer as (event name, data): Anthropic's and Responses' named events, OpenAI's unnamed data
        lines ("" as the name; its final [DONE] as the string).  SSE comments (: keep-alive) are no events."""
        code, kind, raw = self.call("POST", path, {**body, "stream": True})
        self.assertEqual((code, kind), (200, "text/event-stream"), raw[:300])
        out = sse_events(raw.decode("utf-8"))
        return out

    def ndjson(self, path: str, body: dict) -> list[dict]:
        code, kind, raw = self.call("POST", path, body)
        self.assertEqual((code, kind), (200, "application/x-ndjson"), raw[:300])
        return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]

    def chat(self, body: dict, n: int = 1):
        """POST /v1/chat/completions -> (its reply, the engine calls it made)."""
        start = len(self.records())
        code, out = self.post("/v1/chat/completions", body)
        self.assertEqual(code, 200, out)
        recs = self.new_records(start, n)
        return out, (recs[0] if n == 1 else recs)


# ------------------------------------------------------------------------------------------------ Chat Completions
class ChatCompletions(_Api):
    def test_plain(self):
        """basic-user: the golden prompt and the thinking budget on the GEN line; the answer of parse case
        qwen4-thinking split as its golden says."""
        case = PARSED["qwen4-thinking"]
        self.answer(case["output"] + END)
        out, rec = self.chat(case_request("basic-user"))
        self.check_gen(rec, self.thinking(), golden="basic-user")
        want = case["expect"]
        self.assertEqual(masked(out), openai_reply(rec, {"role": "assistant", "content": want["content"],
                                                         "reasoning_content": want["reasoning_content"]}, "stop"))
        self.assertEqual(rec["finish"], "stop")

    def test_stream(self):
        """Every chunk: the role, a delta a token (reasoning, then content), the finish with usage and timings."""
        self.answer("Hi</think>Yes." + END)
        start = len(self.records())
        events = self.events("/v1/chat/completions", case_request("basic-user"))
        rec, = self.new_records(start)
        self.check_gen(rec, self.thinking(), golden="basic-user")
        self.assertEqual({name for name, _ in events}, {""})
        want = ([chunk({"role": "assistant", "content": ""})] +
                [chunk({"reasoning_content": p}) for p in self.pieces("Hi")] +
                [chunk({"content": p}) for p in self.pieces("Yes.")] + [last_chunk(rec, "stop"), "[DONE]"])
        self.assertEqual(masked([data for _, data in events]), want)

    def test_stream_of_a_parse_golden(self):
        case = PARSED["qwen4-thinking"]
        self.answer(case["output"] + END)
        start = len(self.records())
        events = self.events("/v1/chat/completions", case_request("basic-user"))
        rec, = self.new_records(start)
        want = [chunk({"role": "assistant", "content": ""}),
                chunk({"reasoning_content": case["expect"]["reasoning_content"]}),
                chunk({"content": case["expect"]["content"]}), last_chunk(rec, "stop"), "[DONE]"]
        self.assertEqual(joined_chunks(masked([data for _, data in events])), want)

    def test_tool_call_and_its_result(self):
        """tools-one, then tool-result-one: the call as OpenAI's tool_calls, and back in as a client sends it (the
        arguments as JSON text) - both prompts the goldens."""
        self.answer(CALL + END)
        out, rec = self.chat(case_request("tools-one"))
        self.check_gen(rec, self.thinking(), golden="tools-one")
        msg = {"role": "assistant", "content": None,
               "tool_calls": [{"id": "<call#1>", "type": "function",
                               "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]}
        self.assertEqual(masked(out), openai_reply(rec, msg, "tool_calls"))
        call = out["choices"][0]["message"]["tool_calls"][0]
        case = CASES["tool-result-one"]
        self.answer("It is cloudy.</think>18 °C and cloudy in Paris." + END)
        turns = [case["messages"][0], {"role": "assistant", "content": None, "tool_calls": [call]},
                 {"role": "tool", "tool_call_id": call["id"], "content": case["messages"][2]["content"]}]
        out, rec = self.chat({"messages": turns, "tools": case["tools"]})
        self.check_gen(rec, self.thinking(), golden="tool-result-one")
        self.assertEqual(masked(out), openai_reply(rec, {"role": "assistant", "content": "18 °C and cloudy in Paris.",
                                                         "reasoning_content": "It is cloudy."}, "stop"))

    def test_parallel_tool_calls(self):
        """Parse case qwen4-parallel-tool-calls (thinking off): two calls back to back, whole and streamed."""
        case = PARSED["qwen4-parallel-tool-calls"]
        body = parse_request(case)
        self.answer(case["output"] + END)
        out, rec = self.chat(body)
        self.check_gen(rec, "", max_new=4096, prompt=rendered(body))
        self.assertTrue(W.tok.decode(rec["ids"]).endswith(case["generation_prompt"]))
        calls = [{"id": f"<call#{i}>", "type": "function",
                  "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], separators=(",", ":"))}}
                 for i, c in enumerate(case["expect"]["tool_calls"], 1)]
        self.assertEqual(masked(out), openai_reply(rec, {"role": "assistant", "content": None, "tool_calls": calls},
                                                   "tool_calls"))
        start = len(self.records())
        events = self.events("/v1/chat/completions", body)
        rec, = self.new_records(start)
        want = ([chunk({"role": "assistant", "content": ""})] +
                [chunk({"tool_calls": [{"index": i, **c}]}) for i, c in enumerate(calls)] +
                [last_chunk(rec, "tool_calls"), "[DONE]"])
        self.assertEqual(joined_chunks(masked([data for _, data in events])), want)

    def test_reasoning_and_text_before_a_call(self):
        """Parse cases qwen4-thinking-tool-call and coder-reasoning-content-tool-call: reasoning, text and the call."""
        for case_id in ("qwen4-thinking-tool-call", "coder-reasoning-content-tool-call"):
            with self.subTest(case_id):
                case = PARSED[case_id]
                body = parse_request(case)
                self.answer(case["output"] + END)
                out, rec = self.chat(body)
                self.check_gen(rec, self.thinking(), max_new=4096, prompt=rendered(body))
                want = case["expect"]
                calls = [{"id": f"<call#{i}>", "type": "function",
                          "function": {"name": c["name"],
                                       "arguments": json.dumps(c["arguments"], separators=(",", ":"))}}
                         for i, c in enumerate(want["tool_calls"], 1)]
                msg = {"role": "assistant", "content": want["content"] or None,
                       "reasoning_content": want["reasoning_content"], "tool_calls": calls}
                self.assertEqual(masked(out), openai_reply(rec, msg, "tool_calls"))

    def test_stop_strings(self):
        """A stop string in the answer: the text before it, finish stop - and the engine PAUSEd with keep (a long tail was still
        to come), its call ending as cancel."""
        before, tail = "Hello, world! ", " ".join(["more"] * 300)
        script = self.ids("Hi</think>" + before + "STOP-HERE " + tail + END)
        self.answer("Hi</think>" + before + "STOP-HERE " + tail + END)
        out, rec = self.chat(case_request("basic-user", stop=["STOP-HERE"]))
        self.check_gen(rec, self.thinking(), golden="basic-user")
        self.assertEqual((rec["finish"], rec["controls"]), ("cancel", ["PAUSE keep"]))
        # (the answer counts the tokens up to the one that completed the stop string)
        counted = next(k for k in range(len(script)) if "STOP-HERE" in W.tok.decode(script[:k]))
        self.assertEqual(written(rec)[:counted], script[:counted])
        self.assertEqual(masked(out), openai_reply(rec, {"role": "assistant", "content": before,
                                                         "reasoning_content": "Hi"}, "stop", completion=counted))

    @unittest.expectedFailure
    def test_stop_string_at_the_answers_start(self):
        """A stop string that matches where the answer starts, after reasoning: the answer is empty (as OpenAI and
        llama.cpp have it; the server's own comment at THINK_STOP_NOTE: "a client's stop sequence on an empty answer
        keeps its old meaning: an empty answer, not this note").  Expected failure: the server writes the note
        "(The answer was stopped: the model's thinking ended the turn without an answer.)" as the content - its
        reason_said gate counts the reasoning, not who ended the answer (shared code, any thinking model)."""
        self.answer("Hi</think>Yes." + END)
        out, rec = self.chat(case_request("basic-user", stop=["Ye"]))
        self.assertEqual(out["choices"][0]["message"], {"role": "assistant", "content": "", "reasoning_content": "Hi"})

    def test_max_tokens(self):
        """Thinking off and max_tokens 5: GEN 5 with no thinking keys; the first five tokens, finish length."""
        text = "It is sunny in Paris today."
        self.answer(text + END)
        out, rec = self.chat(case_request("effort-off", kwargs=False, reasoning_effort="none", max_tokens=5))
        self.check_gen(rec, "", max_new=5, golden="effort-off")
        self.assertEqual(rec["finish"], "length")
        self.assertEqual(masked(out), openai_reply(rec, {"role": "assistant",
                                                         "content": W.tok.decode(self.ids(text)[:5])}, "length"))

    def test_max_tokens_lowers_the_thinking_budget(self):
        """max_tokens 8 (THINK_TINY_LIMIT or less) keeps a reserve for the answer: think_budget 3 (8 - 4 - 1: the
        reserve is half the limit here); the engine closes the thinking there with a bare </think> and the answer
        goes on after the model's own </think>."""
        reasoning = "Let me think about the weather in Paris"
        thought = self.ids(reasoning)
        self.assertGreater(len(thought), 3)
        self.answer(reasoning + "</think>Yes." + END)
        out, rec = self.chat(case_request("basic-user", max_tokens=8))
        self.check_gen(rec, self.thinking(3), max_new=8, golden="basic-user")
        self.assertEqual(written(rec), thought[:3] + [W.think_end] + self.ids("Yes.") + [W.im_end])
        self.assertEqual(masked(out), openai_reply(rec, {"role": "assistant", "content": "Yes.",
                                                         "reasoning_content": W.tok.decode(thought[:3])}, "stop"))

    def test_logprobs(self):
        """logprobs / top_logprobs 2: GEN logprobs=2; each token's entry from its LP line - the reasoning's under
        reasoning_content, the answer's under content, </think> and <|im_end|> in neither - whole and streamed."""
        self.answer("Hi</think>Yes." + END)
        body = case_request("basic-user", logprobs=True, top_logprobs=2)
        out, rec = self.chat(body)
        self.check_gen(rec, self.thinking() + " logprobs=2", golden="basic-user")
        entries = self.lp_entries(rec, 2)
        self.assertEqual([e[0] for e in entries], self.ids("Hi</think>Yes." + END))
        lp = {"content": [e[1] for e in entries[3:6]], "refusal": None,
              "reasoning_content": [e[1] for e in entries[:2]]}
        self.assertEqual(masked(out), openai_reply(rec, {"role": "assistant", "content": "Yes.",
                                                         "reasoning_content": "Hi"}, "stop", logprobs=lp))
        start = len(self.records())
        events = self.events("/v1/chat/completions", body)
        rec, = self.new_records(start)
        entries = self.lp_entries(rec, 2)
        want = ([chunk({"role": "assistant", "content": ""})] +
                [{**chunk({"reasoning_content": p}), "choices": [
                    {"index": 0, "delta": {"reasoning_content": p}, "finish_reason": None,
                     "logprobs": {"content": [], "refusal": None, "reasoning_content": [e[1]]}}]}
                 for p, e in zip(self.pieces("Hi"), entries[:2], strict=True)] +
                [{**chunk({"content": p}), "choices": [
                    {"index": 0, "delta": {"content": p}, "finish_reason": None,
                     "logprobs": {"content": [e[1]], "refusal": None}}]}
                 for p, e in zip(self.pieces("Yes."), entries[3:6], strict=True)] + [last_chunk(rec, "stop"), "[DONE]"])
        self.assertEqual(masked([data for _, data in events]), want)

    def lp_entries(self, rec: dict, n_top: int) -> list[tuple[int, dict]]:
        """(token, OpenAI's entry) for each T line, from the LP line after it."""
        def piece(i, v):
            b = W.tok.token_bytes(i)
            return {"token": b.decode("utf-8", "replace"), "logprob": v, "bytes": list(b)}
        out, lines = [], rec["out"]
        for k, line in enumerate(lines):
            if not line.startswith("T "):
                continue
            f = lines[k + 1].split()
            self.assertEqual(f[:2], ["LP", line.split()[1]])
            t = int(f[1])
            alts = [(int(a), float(b)) for a, b in (x.split(":") for x in f[3:])]
            self.assertEqual(alts[0][0], t)                 # (a scripted token is the row's top)
            out.append((t, {**piece(t, float(f[2])), "top_logprobs": [piece(i, v) for i, v in alts[:n_top]]}))
        return out

    def test_reasoning_effort(self):
        """Every effort word the server reads, as the template's level (the golden of that level): none and minimal
        are off (<think></think>, no thinking keys), medium and auto high, max xhigh; none given: high."""
        words = {"none": "effort-off", "minimal": "effort-off", "low": "effort-low", "medium": "effort-high",
                 "high": "effort-high", "auto": "effort-high", "max": "effort-xhigh", "xhigh": "effort-xhigh",
                 None: "effort-absent"}
        for word, golden in words.items():
            with self.subTest(word):
                off = golden == "effort-off"
                self.answer(("" if off else "Hi</think>") + "Sunny." + END)
                extra = {} if word is None else {"reasoning_effort": word}
                out, rec = self.chat(case_request(golden, kwargs=False, **extra))
                self.check_gen(rec, "" if off else self.thinking(), golden=golden)
                msg = {"role": "assistant", "content": "Sunny.", **({} if off else {"reasoning_content": "Hi"})}
                self.assertEqual(masked(out), openai_reply(rec, msg, "stop"))

    def test_template_conflicts_are_400(self):
        """enable_thinking against reasoning_effort: the template raises, the request is a 400 with its message word
        for word, and the engine is not called."""
        for case_id in ("thinking-on-effort-off", "thinking-off-effort-high"):
            with self.subTest(case_id):
                start = len(self.records())
                code, out = self.post("/v1/chat/completions", case_request(case_id))
                self.assertEqual((code, out), (400, {"error": {
                    "type": "invalid_request_error", "message": f"malformed request ({GOLDENS[case_id]['error']})"}}))
                time.sleep(0.05)
                self.assertEqual(len(self.records()), start)

    def test_sampling_keys(self):
        """The request's samplers reach the engine as GEN keys, in the protocol's order, and the engine reads every
        one; logit_bias -100 bans a token (the script's "!" is left out)."""
        bang = self.ids("!")
        self.assertEqual(len(bang), 1)
        self.assertIn(bang[0], self.ids("Yes!"))
        self.answer("Hi</think>Yes!" + END)
        out, rec = self.chat(case_request("basic-user", temperature=0.7, top_p=0.9, top_k=20, min_p=0.05, seed=7,
                                          presence_penalty=0.5, frequency_penalty=0.25, repetition_penalty=1.1,
                                          logit_bias={str(bang[0]): -100}))
        keys = (" temperature=0.7 top_p=0.9 top_k=20 min_p=0.05 penalty_repeat=1.1 penalty_freq=0.25 "
                "penalty_present=0.5 penalty_last_n=64 seed=7" + self.thinking(rec=rec) + f" logit_bias={bang[0]}:-100")
        self.check_gen(rec, keys, golden="basic-user")
        self.assertEqual(rec["keys"], dict(k.split("=", 1) for k in keys.split()))
        self.assertNotIn(bang[0], written(rec))
        self.assertEqual(masked(out), openai_reply(rec, {"role": "assistant", "content": "Yes",
                                                         "reasoning_content": "Hi"}, "stop"))


# ------------------------------------------------------------------------------------------------ Anthropic
class AnthropicMessages(_Api):
    def messages(self, body: dict, n: int = 1):
        start = len(self.records())
        code, out = self.post("/v1/messages", {"model": MODEL, **body})
        self.assertEqual(code, 200, out)
        recs = self.new_records(start, n)
        return out, (recs[0] if n == 1 else recs)

    def test_thinking_by_default(self):
        """No thinking field: high; max_tokens 1000 lowers the budget (499: a reserve of 500 and the </think>)."""
        self.answer("Hi</think>Yes." + END)
        out, rec = self.messages({"max_tokens": 1000, "messages": CASES["basic-user"]["messages"]})
        self.check_gen(rec, self.thinking(499), max_new=1000, golden="basic-user")
        blocks = [{"type": "thinking", "thinking": "Hi", "signature": ""}, {"type": "text", "text": "Yes."}]
        self.assertEqual(masked(out), anthropic_reply(rec, blocks, "end_turn"))

    def test_budget_tokens_and_disabled(self):
        """budget_tokens picks the level (under 2048 low, under 8192 high, else max: xhigh), disabled is off."""
        for thinking, golden in (({"type": "enabled", "budget_tokens": 1024}, "effort-low"),
                                 ({"type": "enabled", "budget_tokens": 4096}, "effort-high"),
                                 ({"type": "enabled", "budget_tokens": 8192}, "effort-xhigh"),
                                 ({"type": "disabled"}, "effort-off")):
            with self.subTest(thinking):
                off = golden == "effort-off"
                self.answer(("" if off else "Hi</think>") + "Sunny." + END)
                out, rec = self.messages({"max_tokens": 8000, "thinking": thinking,
                                          "messages": CASES[golden]["messages"]})
                self.check_gen(rec, "" if off else self.thinking(), max_new=8000, golden=golden)
                content = ([] if off else [{"type": "thinking", "thinking": "Hi", "signature": ""}]) + \
                    [{"type": "text", "text": "Sunny."}]
                self.assertEqual(masked(out), anthropic_reply(rec, content, "end_turn"))

    def test_tool_use_and_tool_result(self):
        """tools-one, then tool-result-one: Anthropic's tools render as the goldens' (OpenAI form), the call as a
        tool_use block, its tool_result as the tool turn."""
        self.answer(CALL + END)
        ask = [{"role": "user", "content": CASES["tools-one"]["messages"][0]["content"]}]
        out, rec = self.messages({"max_tokens": 1000, "tools": ANTHROPIC_TOOLS, "messages": ask})
        self.check_gen(rec, self.thinking(499), max_new=1000, golden="tools-one")
        block = {"type": "tool_use", "id": "<call#1>", "name": "get_weather", "input": {"city": "Paris"}}
        self.assertEqual(masked(out), anthropic_reply(rec, [block], "tool_use"))
        use = out["content"][0]
        self.answer("It is cloudy.</think>18 °C and cloudy in Paris." + END)
        result = CASES["tool-result-one"]["messages"][2]["content"]
        out, rec = self.messages({"max_tokens": 1000, "tools": ANTHROPIC_TOOLS, "messages": ask + [
            {"role": "assistant", "content": [use]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": result}]}]})
        self.check_gen(rec, self.thinking(499), max_new=1000, golden="tool-result-one")
        self.assertEqual(masked(out), anthropic_reply(rec, [{"type": "thinking", "thinking": "It is cloudy.",
                                                             "signature": ""},
                                                            {"type": "text", "text": "18 °C and cloudy in Paris."}],
                                                      "end_turn"))

    def stream_tail(self, rec: dict, stop_reason: str) -> list:
        n, reused = len(rec["ids"]), rec["reused"]
        return [("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason,
                                                                      "stop_sequence": None},
                                   "usage": {"input_tokens": n - reused, "cache_read_input_tokens": reused,
                                             "output_tokens": done_of(rec)["generated"]}}),
                ("message_stop", {"type": "message_stop"})]

    def stream_head(self, rec: dict) -> list:
        """message_start (its input_tokens the whole prompt: the cache is not known yet)."""
        return [("message_start", {"type": "message_start", "message": {
            "id": "<msg#1>", "type": "message", "role": "assistant", "model": MODEL, "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(rec["ids"]),
                                                                  "output_tokens": 0}}})]

    def test_stream(self):
        """Every event: message_start, the thinking block and the text block with a delta a token, message_delta with
        the usage, message_stop."""
        self.answer("Hi</think>Yes." + END)
        start = len(self.records())
        events = self.events("/v1/messages", {"model": MODEL, "max_tokens": 1000,
                                              "messages": CASES["basic-user"]["messages"]})
        rec, = self.new_records(start)
        self.check_gen(rec, self.thinking(499), max_new=1000, golden="basic-user")

        def block(index, kind, field, delta, text):
            return ([("content_block_start", {"type": "content_block_start", "index": index,
                                              "content_block": {"type": kind, field: "", **(
                                                  {"signature": ""} if kind == "thinking" else {})}})] +
                    [("content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": delta, field: p}}) for p in self.pieces(text)] +
                    [("content_block_stop", {"type": "content_block_stop", "index": index})])
        want = (self.stream_head(rec) + block(0, "thinking", "thinking", "thinking_delta", "Hi") +
                block(1, "text", "text", "text_delta", "Yes.") + self.stream_tail(rec, "end_turn"))
        self.assertEqual(masked(events), [(name, data) for name, data in want])

    def test_stream_tool_use(self):
        self.answer(CALL + END)
        start = len(self.records())
        events = self.events("/v1/messages", {"model": MODEL, "max_tokens": 1000, "tools": ANTHROPIC_TOOLS,
                                              "messages": CASES["tools-one"]["messages"]})
        rec, = self.new_records(start)
        self.check_gen(rec, self.thinking(499), max_new=1000, golden="tools-one")
        want = (self.stream_head(rec) +
                [("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {
                    "type": "tool_use", "id": "<call#1>", "name": "get_weather", "input": {}}}),
                 ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                          "delta": {"type": "input_json_delta", "partial_json": '{"city":"Paris"}'}}),
                 ("content_block_stop", {"type": "content_block_stop", "index": 0})] +
                self.stream_tail(rec, "tool_use"))
        self.assertEqual(joined_blocks(masked(events)), want)


# ------------------------------------------------------------------------------------------------ Responses
class Responses(_Api):
    def respond(self, body: dict):
        start = len(self.records())
        code, out = self.post("/v1/responses", body)
        self.assertEqual(code, 200, out)
        rec, = self.new_records(start)
        return out, rec

    def test_reasoning_item(self):
        """A reasoning item, then the message; reasoning_tokens the reasoning's and its </think>."""
        self.answer("Hi</think>Yes." + END)
        out, rec = self.respond({"input": CASES["basic-user"]["messages"][0]["content"],
                                 "reasoning": {"effort": "high"}})
        self.check_gen(rec, self.thinking(), golden="basic-user")
        self.assertEqual(masked(out), response_object("completed", [reasoning_item(1, "Hi"), message_item(1, "Yes.")],
                                                      responses_usage(rec, 3), effort="high"))

    def test_function_call_and_output(self):
        """A function_call item after the reasoning, then function_call_output back in: the conversation of the
        prompts is the goldens' (tools-one, tool-result-one; the tools block: test_tools_block_is_the_goldens)."""
        thought = "I will look it up."
        self.answer(thought + "</think>" + CALL + END)
        ask = CASES["tools-one"]["messages"][0]["content"]
        out, rec = self.respond({"input": ask, "tools": RESPONSES_TOOLS})
        self.assertEqual(conversation(W.tok.decode(rec["ids"])), conversation(GOLDENS["tools-one"]))
        self.check_gen(rec, self.thinking(), prompt=W.tok.decode(rec["ids"]))
        call = {"id": "<fc#1>", "type": "function_call", "status": "completed", "call_id": "<call#1>",
                "name": "get_weather", "arguments": '{"city":"Paris"}'}
        self.assertEqual(masked(out), response_object("completed", [reasoning_item(1, thought), call],
                                                      responses_usage(rec, len(self.ids(thought)) + 1),
                                                      tools=RESPONSES_TOOLS))
        fc = next(item for item in out["output"] if item["type"] == "function_call")
        self.answer("It is cloudy.</think>18 °C and cloudy in Paris." + END)
        result = CASES["tool-result-one"]["messages"][2]["content"]
        out, rec = self.respond({"input": [{"role": "user", "content": ask}, fc,
                                           {"type": "function_call_output", "call_id": fc["call_id"],
                                            "output": result}], "tools": RESPONSES_TOOLS})
        self.assertEqual(conversation(W.tok.decode(rec["ids"])), conversation(GOLDENS["tool-result-one"]))
        self.check_gen(rec, self.thinking(), prompt=W.tok.decode(rec["ids"]))
        self.assertEqual(masked(out), response_object(
            "completed", [reasoning_item(1, "It is cloudy."), message_item(1, "18 °C and cloudy in Paris.")],
            responses_usage(rec, len(self.ids("It is cloudy.")) + 1), tools=RESPONSES_TOOLS))

    def test_tools_block_is_the_goldens(self):
        """The Responses API's tools render as Chat Completions' do (golden tools-one): its flat tools keep "type"
        (serve/responses.py flat_tools) and Qwen4's template wraps a flat tool whole, so qwen4moe_chat.template_tools
        drops that key - never {"type": "function", "function": {"type": "function", "name": ...}}."""
        self.answer(CALL + END)
        out, rec = self.respond({"input": CASES["tools-one"]["messages"][0]["content"], "tools": RESPONSES_TOOLS})
        self.assertEqual(W.tok.decode(rec["ids"]), GOLDENS["tools-one"])

    def test_stream(self):
        """Every event of a reasoning item and a message, numbered from 0."""
        self.answer("Hi</think>Yes." + END)
        start = len(self.records())
        events = self.events("/v1/responses", {"input": CASES["basic-user"]["messages"][0]["content"]})
        rec, = self.new_records(start)
        self.check_gen(rec, self.thinking(), golden="basic-user")
        self.assertEqual([name for name, _ in events], [data["type"] for _, data in events])
        reasoning, message = reasoning_item(1, "Hi"), message_item(1, "Yes.")
        part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
        want = [{"type": "response.created", "response": response_object("in_progress", [], None)},
                {"type": "response.in_progress", "response": response_object("in_progress", [], None)},
                {"type": "response.output_item.added", "output_index": 0,
                 "item": {**reasoning, "status": "in_progress", "content": []}}]
        want += [{"type": "response.reasoning_text.delta", "item_id": "<rs#1>", "output_index": 0, "content_index": 0,
                  "delta": p} for p in self.pieces("Hi")]
        want += [{"type": "response.reasoning_text.done", "item_id": "<rs#1>", "output_index": 0, "content_index": 0,
                  "text": "Hi"},
                 {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
                 {"type": "response.output_item.added", "output_index": 1,
                  "item": {**message, "status": "in_progress", "content": []}},
                 {"type": "response.content_part.added", "item_id": "<msg#1>", "output_index": 1, "content_index": 0,
                  "part": part}]
        want += [{"type": "response.output_text.delta", "item_id": "<msg#1>", "output_index": 1, "content_index": 0,
                  "delta": p, "logprobs": []} for p in self.pieces("Yes.")]
        want += [{"type": "response.output_text.done", "item_id": "<msg#1>", "output_index": 1, "content_index": 0,
                  "text": "Yes.", "logprobs": []},
                 {"type": "response.content_part.done", "item_id": "<msg#1>", "output_index": 1, "content_index": 0,
                  "part": {**part, "text": "Yes."}},
                 {"type": "response.output_item.done", "output_index": 1, "item": message},
                 {"type": "response.completed",
                  "response": response_object("completed", [reasoning, message], responses_usage(rec, 3))}]
        want = [{"type": e["type"], "sequence_number": k, **e} for k, e in enumerate(want)]
        self.assertEqual(masked([data for _, data in events]), want)


# ------------------------------------------------------------------------------------------------ Maya's model API
class ModelApi(_Api):
    NAME = CONFIG + ":latest"

    def ollama(self, path: str, body: dict, n: int = 1):
        start = len(self.records())
        code, out = self.post(path, {"model": CONFIG, **body})
        self.assertEqual(code, 200, out)
        recs = self.new_records(start, n)
        return out, recs[0]

    def final(self, rec: dict, **extra) -> dict:
        return {"model": self.NAME, "created_at": "<time>", **extra, "done": True, "done_reason": "stop",
                "total_duration": "<ns>", "load_duration": "<ns>", "prompt_eval_count": len(rec["ids"]),
                "prompt_eval_duration": "<ns>", "eval_count": done_of(rec)["generated"], "eval_duration": "<ns>"}

    def test_version_tags_ps_show(self):
        """The installed model's entries (its config's name; the fields Maya fills in for any model - the family is
        models.py's, not yet Qwen4's: left out here)."""
        self.assertEqual(self.get("/api/version"), {"version": "0.0.0-maya"})
        details = {"format": "gguf", "parameter_size": "", "quantization_level": CONFIG.removeprefix("maya-")}

        def own(entry):
            return {k: v for k, v in entry["details"].items() if k not in ("family", "families")}
        tags = self.get("/api/tags")["models"]
        self.assertEqual([(t["name"], t["model"], t["size"], t["digest"], own(t), t["maya"]["title"],
                           t["maya"]["running"]) for t in masked(tags)],
                         [(self.NAME, self.NAME, 0, "", details, MODEL, True)])
        ps = self.get("/api/ps")["models"]
        self.assertEqual([(p["name"], p["model"], p["size"], p["digest"], own(p), p["expires_at"], p["size_vram"])
                          for p in ps], [(self.NAME, self.NAME, 0, "", details, "0001-01-01T00:00:00Z", 0)])
        code, show = self.post("/api/show", {"model": CONFIG})
        self.assertEqual(code, 200, show)
        self.assertEqual((show["modelfile"], show["parameters"], show["template"], own(show),
                          show["model_info"]["general.name"], show["model_info"]["context_length"],
                          show["capabilities"], show["maya"]["file"], show["maya"]["command"]["args"]),
                         ("", f"context {CONTEXT}", "", details, MODEL, CONTEXT, ["completion", "tools"],
                          CONFIG + ".json", W.args))

    def test_chat(self):
        """/api/chat: the golden prompt; the reasoning as message.thinking."""
        self.answer("Hi</think>Yes." + END)
        out, rec = self.ollama("/api/chat", {"stream": False, "messages": CASES["basic-user"]["messages"]})
        self.check_gen(rec, self.thinking(), golden="basic-user")
        self.assertEqual(masked(out), self.final(rec, message={"role": "assistant", "content": "Yes.",
                                                               "thinking": "Hi"}))

    def test_chat_think_false(self):
        """think false: golden thinking-off (<think></think>, no thinking keys)."""
        self.answer("Sunny." + END)
        out, rec = self.ollama("/api/chat", {"stream": False, "think": False,
                                             "messages": CASES["thinking-off"]["messages"]})
        self.check_gen(rec, "", golden="thinking-off")
        self.assertEqual(masked(out), self.final(rec, message={"role": "assistant", "content": "Sunny."}))

    def test_chat_streamed(self):
        """Streamed (the default): a line a token, thinking then content, then the totals."""
        self.answer("Hi</think>Yes." + END)
        start = len(self.records())
        lines = self.ndjson("/api/chat", {"model": CONFIG, "messages": CASES["basic-user"]["messages"]})
        rec, = self.new_records(start)
        self.check_gen(rec, self.thinking(), golden="basic-user")

        def line(**message):
            return {"model": self.NAME, "created_at": "<time>", "message": {"role": "assistant", **message},
                    "done": False}
        want = ([line(content="", thinking=p) for p in self.pieces("Hi")] +
                [line(content=p) for p in self.pieces("Yes.")] +
                [self.final(rec, message={"role": "assistant", "content": ""})])
        self.assertEqual(masked(lines), want)

    def test_chat_tools(self):
        """Tools: golden tools-one; the call with its arguments as an object."""
        self.answer(CALL + END)
        out, rec = self.ollama("/api/chat", {"stream": False, "tools": WEATHER,
                                             "messages": CASES["tools-one"]["messages"]})
        self.check_gen(rec, self.thinking(), golden="tools-one")
        self.assertEqual(masked(out), self.final(rec, message={
            "role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather",
                                                                             "arguments": {"city": "Paris"}}}]}))

    def test_generate(self):
        """/api/generate: the prompt as the user's message (golden basic-user); the answer without its reasoning."""
        self.answer("Hi</think>Yes." + END)
        out, rec = self.ollama("/api/generate", {"stream": False,
                                                 "prompt": CASES["basic-user"]["messages"][0]["content"]})
        self.check_gen(rec, self.thinking(), golden="basic-user")
        self.assertEqual(masked(out), self.final(rec, response="Yes."))


# ------------------------------------------------------------------------------------------------ the loop guard
class LoopGuard(_Api):
    """A block repeated in the answer (thinking off): the server PAUSEs the engine with keep, drops the repeats it held back and
    calls the engine again from what it kept, with a repetition penalty for a while; a second loop ends the answer."""
    BLOCK = "The cat sat on the mat. "

    def setUp(self):
        super().setUp()
        self.loop = "Start: " + self.BLOCK * 30          # (found after ~100 tokens: the rest is the STOP's time)
        # the loop's period in tokens, from the middle of the text (a block in the running text is not its own
        # tokens: " The" starts it, and the text's last space is a token of its own)
        mid = self.ids(self.loop)[40:-40]
        self.period = next(p for p in range(loop_guard.P_MIN, 64)
                           if all(mid[i] == mid[i + p] for i in range(len(mid) - p)))
        self.script = self.ids(self.loop + END)

    def kept(self, first: dict, second: dict) -> list[int]:
        """What the server kept of the first call: the second call's prompt is the first's and it, a start of the
        script."""
        self.assertEqual(second["ids"][:len(first["ids"])], first["ids"])
        kept = second["ids"][len(first["ids"]):]
        self.assertTrue(kept)
        self.assertEqual(kept, self.script[:len(kept)])
        self.assertLess(len(kept), len(written(first)))
        return kept

    def check_penalised(self, first: dict, second: dict):
        self.check_gen(first, "", golden="effort-off")
        self.assertEqual((first["finish"], first["controls"]), ("cancel", ["PAUSE keep"]))
        keys = f" penalty_repeat={loop_guard.LOOP_PENALTY!r} penalty_last_n={loop_guard.penalty_window(self.period)}"
        self.check_gen(second, keys, max_new=2 * self.period + loop_guard.PENALTY_EXTRA)

    def ask(self):
        return self.chat(case_request("effort-off", kwargs=False, reasoning_effort="none"), n=2)

    def test_a_loop_is_penalised(self):
        counts = dict(W.svc.loop_guard_counts)
        self.answer(self.loop + END, "Done." + END)
        out, (first, second) = self.ask()
        self.check_penalised(first, second)
        kept = self.kept(first, second)
        self.assertEqual(second["finish"], "stop")
        self.assertEqual(written(second), self.ids("Done." + END))
        self.assertEqual(W.svc.loop_guard_counts["detected"] - counts["detected"], 1)
        self.assertEqual(W.svc.loop_guard_counts["penalised"] - counts["penalised"], 1)
        n, completion = len(first["ids"]), len(kept) + len(written(second))
        reply = masked(out)
        self.assertEqual(reply["choices"], [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": W.tok.decode(kept) + "Done."}}])
        self.assertEqual((reply["usage"]["prompt_tokens"], reply["usage"]["completion_tokens"],
                          reply["usage"]["total_tokens"]), (n, completion, n + completion))
        self.assertEqual(reply["timings"]["cache_n"] + reply["timings"]["prompt_n"], n)
        self.assertEqual(reply["timings"]["predicted_n"], completion)

    def test_a_second_loop_ends_the_answer(self):
        counts = dict(W.svc.loop_guard_counts)
        self.answer(self.loop + END)
        out, (first, second) = self.ask()
        self.check_penalised(first, second)
        kept = self.kept(first, second)
        # (PAUSEd with keep at its loop - or, on a slow machine, at its max_new before the pause landed)
        self.assertIn((second["finish"], second["controls"]), (("cancel", ["PAUSE keep"]), ("length", [])))
        for key, more in (("detected", 2), ("penalised", 1), ("stopped", 1)):
            self.assertEqual(W.svc.loop_guard_counts[key] - counts[key], more, key)
        # the second call's text up to its own loop: the server sent what it had not held back
        content = out["choices"][0]["message"]["content"]
        head = W.tok.decode(kept)
        self.assertTrue(content.startswith(head), content)
        more = next(k for k in range(1, len(self.script)) if W.tok.decode(self.script[:k]) == content[len(head):])
        self.assertLess(more, len(written(second)))
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")
        self.assertEqual(out["usage"]["completion_tokens"], len(kept) + more)

    @unittest.expectedFailure
    def test_the_figures_after_a_loop_are_the_requests(self):
        """The usage and timings of a request the loop guard called the engine twice for: its prompt as the first
        call read it (cached_tokens: that call's reused) and the decode time of both calls.  Expected failure: the
        answer ends at its <|im_end|> before the server merges its calls' DONE lines, and own_prompt_figures takes
        the second call's reused less the kept tokens - right for an engine that keeps what it wrote, but a
        recurrent one (Qwen4) went back to its restore point at the first prompt's end: 12 cached tokens of a
        49-token prompt read from 0, and predicted_ms only the last call's (shared code: Service._sliced)."""
        self.answer(self.loop + END, "Done." + END)
        out, (first, second) = self.ask()
        self.assertEqual(out["usage"]["prompt_tokens_details"]["cached_tokens"], first["reused"])
        self.assertEqual(out["timings"]["predicted_ms"],
                         round(done_of(first)["decode_ms"] + done_of(second)["decode_ms"], 1))


# ------------------------------------------------------------------------------------------------ the fake itself
class FakeEngine(unittest.TestCase):
    def test_info_and_ready(self):
        """What the server's engine client read from the fake's start: INFO's facts and READY's context and
        controls."""
        info = W.engine.info
        want = {"engine_kind": "qwen4moe", "arch": "qwen4exp", "context": CONTEXT, "logprobs": fake.LOGPROBS_MAX,
                "logit_bias": 1, "eos": "556,558,575,576,577", "spec": "off", "mtp": 0, "vision": "none"}
        self.assertEqual({k: info.get(k) for k in want}, want)
        self.assertEqual((W.engine.max_context, W.engine.can_stop, W.engine.can_pause), (CONTEXT, True, True))
        # (the server's stop ids: its own <|im_end|> and <|endoftext|> at least)
        self.assertLessEqual({556, 558}, set(W.svc.stop_ids))

    def test_end_set_is_llama_cpps(self):
        """The fake's end set (INFO eos) is llama.cpp's end-of-generation set: the tiny GGUF's (the tokenizer oracle)
        and, where tests/qwen4moe/eog_goldens.json is, every variant of its vocabulary there."""
        oracle = json.loads(ORACLE.read_text(encoding="utf-8"))
        ids, notes = fake.end_set(W.md)
        self.assertEqual(ids, oracle["eog_ids"])
        self.assertEqual(notes, [])
        if not EOG_GOLDENS.is_file():
            return
        cases = [c for c in json.loads(EOG_GOLDENS.read_text(encoding="utf-8"))["cases"]
                 if Path(c["file"]).name == W.gguf.name]
        self.assertGreater(len(cases), 10)
        for case in cases:
            with self.subTest(case["name"]):
                md = dict(W.md)
                for key in case.get("remove", []):
                    md.pop(key, None)
                md.update(case.get("set_u32", {}))
                md.update(case.get("set_str", {}))
                if case.get("texts"):
                    tokens = list(md["tokenizer.ggml.tokens"])
                    for i, text in case["texts"]:
                        tokens[i] = text
                    md["tokenizer.ggml.tokens"] = tokens
                self.assertEqual(fake.end_set(md)[0], case["eog"])

    def test_echo_mode(self):
        """MAYA_Q4_FAKE_ECHO=1, the protocol by hand: the prompt's last user turn comes back after a </think> (the
        prompt ends inside the reasoning), then <|im_end|>; PP, T and DONE as the protocol has them; QUIT ends it."""
        tok = W.tok
        prompt = tok.encode(GOLDENS["basic-user"], parse_special=True)
        body = tok.encode("Hello! Who are you?")
        env = {k: v for k, v in os.environ.items() if not k.startswith("MAYA_Q4_FAKE")}
        proc = subprocess.Popen([W.exe, "--serve", *W.args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                                env={**env, "MAYA_Q4_FAKE_ECHO": "1"})
        try:
            lines = []
            for line in proc.stdout:
                lines.append(line.rstrip("\n"))
                if line.startswith("READY"):
                    break
            self.assertEqual(lines[-1], f"READY {CONTEXT} stop pause")
            self.assertTrue(lines[-2].startswith("INFO engine="), lines[-2])
            proc.stdin.write(f"GEN 64 think_budget=100 think_end={W.think_end} {','.join(map(str, prompt))}\n")
            proc.stdin.flush()
            out = []
            for line in proc.stdout:
                out.append(line.rstrip("\n"))
                if line.startswith("DONE"):
                    break
            want = [W.think_end] + body + [W.im_end]
            self.assertEqual(out[0], f"PP {len(prompt)} {len(prompt)} {len(prompt) * 0.05:.3f} 20000.0 0")
            self.assertEqual([int(x[2:]) for x in out if x.startswith("T ")], want)
            self.assertEqual(out[-1], f"DONE {len(want)} {len(prompt)} {len(prompt) * 0.05:.3f} {len(want):.3f} stop "
                                      "0 0 0 0 0")
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            self.assertEqual(proc.wait(timeout=30), 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdin.close()
            proc.stdout.close()


class ContractOnTheFake(unittest.TestCase):
    def test_the_contract_test_passes_on_the_fake(self):
        """serve/test_qwen4moe_contract.py against the fake (MAYA_TEST_Q4_ENGINE: the wrapper this module wrote, the
        tiny GGUF): every test passes - the contract checks itself in CPU CI.  The fake has no vision tower, so the
        pictures' tests (they need --mmproj and compare with libmtmd's own tokens) are skipped there."""
        env = {**os.environ, "MAYA_TEST_Q4_ENGINE": W.exe, "MAYA_TEST_Q4_GGUF": str(W.gguf)}
        env = {k: v for k, v in env.items() if not k.startswith("MAYA_Q4_FAKE")}
        run = subprocess.run([sys.executable, "-m", "unittest", "serve.test_qwen4moe_contract"], cwd=str(ROOT),
                             env=env, capture_output=True, text=True, timeout=300)
        tail = run.stderr[-3000:]
        self.assertEqual(run.returncode, 0, tail)
        ran = re.search(r"^Ran (\d+) tests? in ", run.stderr, re.M)
        self.assertIsNotNone(ran, tail)
        self.assertGreaterEqual(int(ran.group(1)), 20, tail)
        self.assertRegex(run.stderr, r"\nOK( \(skipped=\d+\))?\s*$", tail)


if __name__ == "__main__":
    unittest.main()
