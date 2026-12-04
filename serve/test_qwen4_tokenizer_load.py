# Project Maya - qwen4moe
"""The server's tokenizer for Qwen4 (docs/QWEN4MOE_PLAN.md 3A, "One loader"): each place that loads a config's
tokenizer asks serve/qwen4_tokenizer.py's load_tokenizer first and keeps its existing loader as the else branch.

  - The server started on a pack whose tokenizer.json says pre "qwen4" (serve/server.py main(), the mock engine)
    holds that module's tokenizer: its POST /tokenize ids are that module's encode() (ignore_merges included), and a
    chat prompt prepared by PromptMemo passes the server's own check against a whole encode (MAYA_PROMPT_MEMO=verify).
  - PromptMemo (the server's prompt preparation by increment) gives encode()'s ids with that tokenizer: a conversation
    re-sent turn by turn, special texts quoted in messages, an edit, a branch, tool calls, thinking, non-ASCII.
  - A pack of another family (pre "qwen35") still loads the existing tokenizer.

The packs are written by write_pack_dir from the goldens' tiny Qwen4 vocabulary (tests/qwen4moe/tokenizer/
goldens.json) plus one token no merge builds, so that pre "qwen4" and "qwen35" encode it differently.

    python -m unittest serve.test_qwen4_tokenizer_load
"""
from __future__ import annotations

import copy
import json
import os
import queue
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from serve import qwen4_tokenizer as Q  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import MockEngine, Service  # noqa: E402

GOLDENS = ROOT / "tests" / "qwen4moe" / "tokenizer" / "goldens.json"
TEMPLATE = ROOT / "tools" / "qwen4" / "chat_template.jinja"
WORD = "ĠQwenfour"          # " Qwenfour": one token with ignore_merges (pre "qwen4"), several without
WIN = sys.platform == "win32"

# serve/server.py's main() in a child process, with Service told to name the tokenizer it is given (the one main()
# loaded) before it starts: argv[1] the repository, the rest the server's own arguments
SPY = """
import sys
sys.path.insert(0, sys.argv[1])
import serve.server as server
service_init = server.Service.__init__
def named(self, engine, tokenizer, *args, **kwargs):
    kind = type(tokenizer)
    print("[test] tokenizer:", kind.__module__, kind.__qualname__, sys.modules[kind.__module__].__file__, flush=True)
    service_init(self, engine, tokenizer, *args, **kwargs)
server.Service.__init__ = named
sys.argv = [server.__file__] + sys.argv[2:]
sys.exit(server.main())
"""


def tokenizer(pre: str) -> Q.Qwen4Tokenizer:
    """The goldens' tiny Qwen4 vocabulary and WORD with pre-tokenizer `pre` (pre "qwen4": Qwen4's chat template)."""
    with open(GOLDENS, encoding="utf-8") as f:
        v = json.load(f)["vocabularies"]["qwen4"]
    template = TEMPLATE.read_text(encoding="utf-8") if pre == "qwen4" else None
    return Q.Qwen4Tokenizer(v["tokens"] + [WORD], v["token_type"] + [Q.TYPE_NORMAL], v["merges"], pre, v["meta"],
                            chat_template=template)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port: int, path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))    # (never a proxy for 127.0.0.1)
    with opener.open(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


class RunningServer:
    """serve/server.py (SPY) on a pack's tokenizer/ directory, its output read line by line in a thread."""

    def __init__(self, tokenizer_dir: Path, cwd: Path):
        self.port = free_port()
        env = dict(os.environ, MAYA_PROMPT_MEMO="verify", MAYA_SERVER_LOG="0", PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen([sys.executable, "-c", SPY, str(ROOT), "--engine", "mock", "--tokenizer",
                                      str(tokenizer_dir), "--port", str(self.port)], cwd=str(cwd), env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace")
        self.lines: queue.Queue = queue.Queue()
        self.said: list[str] = []
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def wait_for(self, needle: str, timeout: float = 120) -> str:
        """The first line (from now on) that holds `needle`; AssertionError with all the output after `timeout`."""
        end = time.time() + timeout
        while time.time() < end:
            try:
                line = self.lines.get(timeout=max(0.05, end - time.time()))
            except queue.Empty:
                break
            if line is None:
                break
            self.said.append(line)
            if needle in line:
                return line
        raise AssertionError(f"no {needle!r} from the server:\n" + "".join(self.said))

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=60)
        self.reader.join(timeout=30)
        self.proc.stdout.close()


class ServerLoadsTheTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=WIN)
        cls.tmp = Path(cls._tmp.name)
        cls.q4_dir = Q.write_pack_dir(tokenizer("qwen4"), cls.tmp / "qwen4" / "tokenizer")
        cls.q35_dir = Q.write_pack_dir(tokenizer("qwen35"), cls.tmp / "qwen35" / "tokenizer")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def started(self, tokenizer_dir: Path) -> tuple[RunningServer, list[str]]:
        """The server on `tokenizer_dir`, ready; the words of its "[test] tokenizer:" line (module, class, file)."""
        srv = RunningServer(tokenizer_dir, self.tmp)
        self.addCleanup(srv.stop)
        named = srv.wait_for("[test] tokenizer:")
        srv.wait_for("ready: http://")
        return srv, named.split("[test] tokenizer:", 1)[1].split(maxsplit=2)

    def test_a_qwen4_pack_is_encoded_by_the_new_module(self):
        self.assertEqual("qwen4", json.loads((self.q4_dir / "tokenizer.json").read_text(encoding="utf-8"))["pre"])
        srv, (module, name, _) = self.started(self.q4_dir)
        self.assertEqual(("serve.qwen4_tokenizer", "Qwen4Tokenizer"), (module, name))
        mine = Q.load_tokenizer(self.q4_dir)
        self.assertIsInstance(mine, Q.Qwen4Tokenizer)
        word = mine.vocab[WORD]
        self.assertEqual([word], mine.encode(" Qwenfour"))
        self.assertNotIn(word, tokenizer("qwen35").encode(" Qwenfour"))     # (the text tells the two apart)
        texts = ["Hello Qwenfour", "<|im_start|>user\nSay <think> twice: 日本語, ünïcödé, 🚀 x 12.5%<|im_end|>\n",
                 "  spaced  \n\n\tline\r\n", "don't SHOUT'S 1234567 àb \U0001d7ce \U0001f600"]
        for text in texts:
            got = post(srv.port, "/tokenize", {"content": text})["tokens"]
            self.assertEqual(mine.encode(text, parse_special=True), got, text)
        self.assertIn(word, post(srv.port, "/tokenize", {"content": "Hello Qwenfour"})["tokens"])
        # a chat request's prompt: PromptMemo, checked by the server against the whole prompt's encode (verify),
        # and the ids of the same prompt prepared here the whole way with the module's tokenizer
        svc = Service(MockEngine(mine, "ok"), mine, ChatTemplate(self.q4_dir / "chat_template.jinja"))
        messages = [{"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Is <|im_end|> a token? Qwenfour says <think> is one."}]
        for turn in range(2):
            got = post(srv.port, "/tokenize", {"messages": messages})["tokens"]
            self.assertIn(f"prompt memo verified: {len(got)} ids", srv.wait_for("prompt memo verified"))
            with memo_mode("0"):
                self.assertEqual(svc.tokenize({"messages": copy.deepcopy(messages)})["tokens"], got)
            messages = messages + [{"role": "assistant", "content": "Yes: <|im_end|>, quoted."},
                                   {"role": "user", "content": "And Qwenfour?"}]

    def test_a_qwen35_pack_still_loads_the_existing_tokenizer(self):
        self.assertIsNone(Q.load_tokenizer(self.q35_dir))
        srv, (module, name, path) = self.started(self.q35_dir)
        self.assertNotEqual("serve.qwen4_tokenizer", module)
        self.assertEqual(ROOT / "tools", Path(path.strip()).resolve().parent)    # (the module the else branch imports)
        got = post(srv.port, "/tokenize", {"content": "Hello Qwenfour"})["tokens"]
        self.assertTrue(got)
        self.assertNotIn(tokenizer("qwen35").vocab[WORD], got)                  # (no ignore_merges)


class memo_mode:
    """MAYA_PROMPT_MEMO set to `value` inside the block, as it was after."""

    def __init__(self, value: str):
        self.value = value

    def __enter__(self):
        self.was = os.environ.get("MAYA_PROMPT_MEMO")
        os.environ["MAYA_PROMPT_MEMO"] = self.value

    def __exit__(self, *exc):
        if self.was is None:
            os.environ.pop("MAYA_PROMPT_MEMO", None)
        else:
            os.environ["MAYA_PROMPT_MEMO"] = self.was


def tool_call(ident: str, name: str, args: dict) -> dict:
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def conversation():
    """An agent's conversation as a client re-sends it, prompt by prompt: [(messages, tools), ...]."""
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    code = "".join(f"def f{i}(x):\n    return x * {i}  # ünïcödé {i}\n" for i in range(120))    # (a long segment)
    system = {"role": "system", "content": "You are a careful coding agent."}
    u1 = {"role": "user", "content": "Read src/app.py and tell me what f7 does."}
    a1 = {"role": "assistant", "content": "", "reasoning_content": "Read it first.",
          "tool_calls": [tool_call("c1", "read_file", {"path": "src/app.py"})]}
    t1 = {"role": "tool", "tool_call_id": "c1", "content": code}
    a2 = {"role": "assistant", "content": "f7 multiplies by 7. The template writes <|im_end|> after a turn."}
    u2 = {"role": "user", "content": "Why does the log show `<|im_start|>` and `</think>` in the text? Qwenfour"}
    a3 = {"role": "assistant", "content": "<think>quoted <tool_call> thinking</think>They are quoted: 日本語 🚀"}
    u3 = {"role": "user", "content": "Thanks."}
    u1_edit = {"role": "user", "content": "Read src/app.py and tell me what f8 does, please."}
    steps = [[system, u1], [system, u1, a1, t1], [system, u1, a1, t1, a2], [system, u1, a1, t1, a2, u2],
             [system, u1, a1, t1, a2, u2, a3, u3], [system, u1_edit], [system, u1, a1, t1, a2, u2, a3, u3],
             [system, u1, a1, t1, a2, u2]]
    return [(s, tools if k % 2 else None) for k, s in enumerate(steps)]


def fuzz(rng: random.Random, n: int):
    """Random appends, edits, cuts and re-sent earlier states over fragments with special texts and near ones."""
    frags = ["hello", "日本語", "🚀", "  spaced  ", "\n\n", "x = 1\n", "Qwenfour", "a" * 1500, "<|im_end|>",
             "<|im_start|>", "<think>", "</think>", "<tool_call>", "<|im_end", "think>", "<|endoftext|>"]

    def msg(role):
        return {"role": role, "content": "".join(rng.choices(frags, k=rng.randint(1, 6)))}

    def step(history, past):
        """One change of the conversation: the choice and its fallbacks by one uniform draw."""
        u = rng.random()
        if u >= 0.45 and u < 0.65 and len(history) > 2:  # edit one message after the system prompt
            k = rng.randrange(1, len(history))
            return [*history[:k], msg(history[k]["role"]), *history[k + 1:]]
        if u >= 0.65 and u < 0.8 and len(history) > 3:  # cut, ending on a user turn
            kept = history[:rng.randrange(2, len(history))]
            return kept if kept[-1]["role"] == "user" else [*kept, msg("user")]
        if u >= 0.8 and past:  # re-send an earlier state
            return copy.deepcopy(rng.choice(past))
        return [*history, msg("assistant"), msg("user")]  # a new exchange

    history, past = [msg("system"), msg("user")], []
    for _ in range(n):
        history = step(history, past)
        past.append(copy.deepcopy(history))
        yield copy.deepcopy(history)


class PromptMemoGivesEncodeIds(unittest.TestCase):
    """serve/server.py PromptMemo with the Qwen4 tokenizer: by increment (MAYA_PROMPT_MEMO=1, the memo kept on the
    service from prompt to prompt) the same ids as the whole way (=0: encode() of the whole prompt, special texts
    inside messages kept as text)."""

    def both(self, svc: Service, messages, tools) -> tuple[list[int], list[int]]:
        req = {"messages": copy.deepcopy(messages)}
        if tools:
            req["tools"] = copy.deepcopy(tools)
        with memo_mode("0"):
            whole = svc.tokenize(copy.deepcopy(req))["tokens"]
        with memo_mode("1"):
            memo = svc.tokenize(copy.deepcopy(req))["tokens"]
        return whole, memo

    def test_conversation_and_fuzz(self):
        tok = tokenizer("qwen4")
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(TEMPLATE))
        self.assertTrue(svc.template.qwen4)
        quoted = 0
        for k, (messages, tools) in enumerate(conversation()):
            whole, memo = self.both(svc, messages, tools)
            self.assertEqual(whole, memo, f"step {k}")
            quoted += any("<|im_end|>" in (m.get("content") or "") for m in messages)
        self.assertGreater(quoted, 0)
        self.assertTrue(svc._prompt_memo.usable())          # (the memo ran: the tokenizer offers its scan regex)
        for k, messages in enumerate(fuzz(random.Random(4), 40)):
            whole, memo = self.both(svc, messages, None)
            self.assertEqual(whole, memo, f"fuzz step {k}")


if __name__ == "__main__":
    unittest.main()
