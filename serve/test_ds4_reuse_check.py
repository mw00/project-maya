"""MAYA_REUSE_CHECK=1: the server names the turn of the rendered DeepSeek conversation that the engine's reuse-check
line (maya-ds4's DS4_REUSE_CHECK=1) points at - its place, its role, how deep into it - with no text.  No GPU, no
engine: the mock engine, and a scripted one that writes the engine's line.

    python -m unittest serve.test_ds4_reuse_check -v
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import (Service, StrataEngine, openai_chunks, openai_collect, reuse_check_text,  # noqa: E402
                          turn_at)
from serve.test_ds4_restore_points import SYSTEM, TOOL, Recording, Tok, lcp  # noqa: E402
from serve.test_multi import script_exe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ON = "MAYA_REUSE_CHECK"
CALL = {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": '{"q": "x"}'}}
RESULT = "Line 1: the figures.\n" * 40


def chat(result=RESULT, reasoning="I should look it up first, then answer."):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Look the thing up."},
            {"role": "assistant", "content": "", "reasoning_content": reasoning, "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "a", "content": result},
            {"role": "user", "content": "Thanks - and the rest?"}]


# the engine's line, written by a stand-in: its first_diff and reused come from the command line
ENGINE = r'''#!/usr/bin/env python3
import sys

args = sys.argv[1:]
multi = "multi" in args
first_diff, reused = int(args[-2]), int(args[-1])


def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


out("READY 4096 stop" + (" multi=2" if multi else ""))
for line in sys.stdin:
    f = line.split()
    if not f or f[0] == "QUIT":
        break
    if f[0] != "GEN":
        continue
    keys = dict(x.split("=", 1) for x in f[2:-1] if "=" in x)
    n = len(f[-1].split(","))
    rid = keys.get("rid", "-1")
    tag = " " + rid if multi else ""
    out("NOTE reuse-check rid=%s prompt=%d reused=%d from=restore best_match=%d first_diff=%d cand_len=%d cand=state "
        "cands=3 scan_ms=0.01" % (rid, n, reused, reused, first_diff, n + 300))
    out("T%s 65" % tag)
    out("DONE%s 1 %d 1.0 1.0 stop 0 0 %d 0 0" % (tag, n, reused))
'''


class ReuseCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = Tok()
        cls.engine = Recording(cls.tok, "Fine.", max_context=1 << 20)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "tools/ds4/chat_template.jinja"))

    def ids(self, messages, tools=(TOOL,)):
        request = {"messages": messages, "tools": list(tools)} if tools else {"messages": messages}
        msgs, schemas, kw = openai_to_messages(request, deepseek=True)
        return self.svc.prepare(msgs, schemas, kw, 100)[0]

    def test_the_turns_as_rendered(self):
        ids = self.ids(chat())
        m = self.svc.reuse_turns(ids)
        self.assertEqual(m["n"], len(ids))
        # the system prompt with its tools; the user; the answer that called the tool; the tool's result with the
        # user's next message (one user turn, as DeepSeek renders them); the open answer
        self.assertEqual([r for _, r, _ in m["turns"]], ["system", "user", "assistant", "tool", "assistant"])
        starts = [s for s, _, _ in m["turns"]]
        self.assertEqual([ids[s] for s in starts[1:4]],
                         [self.svc.ds_user_id, self.tok.special_tokens["<｜Assistant｜>"], self.svc.ds_user_id])
        self.assertEqual(starts[1], ids.index(self.svc.ds_user_id))   # (the shared start: the system part's end)
        te = m["turns"][2][2]
        self.assertEqual(ids[te], self.svc.think_end_id)   # (the earlier answer's </think>: its reasoning kept)
        self.assertEqual(m["turns"][4][2], -1)   # (the open answer: none yet)
        t = m["turns"]
        self.assertEqual(turn_at(t, 0), (0, "start", 0, ""))
        self.assertEqual(turn_at(t, starts[3]), (4, "tool", 0, ""))
        self.assertEqual(turn_at(t, starts[3] + 7), (4, "tool", 7, ""))
        self.assertEqual(turn_at(t, starts[2] + 3), (3, "assistant", 3, "reasoning"))
        self.assertEqual(turn_at(t, te), (3, "assistant", te - starts[2], "reasoning"))
        self.assertEqual(turn_at(t, te + 1), (3, "assistant", te + 1 - starts[2], "answer"))
        self.assertEqual(turn_at(t, len(ids) - 1), (5, "assistant", len(ids) - 1 - starts[4], ""))
        line = reuse_check_text(t, len(ids), starts[3] + 7, 12, starts[1])
        self.assertEqual(line, f"[maya] reuse-check: first_diff token {starts[3] + 7} = message #4 of 5 (role tool, 7 "
                               f"tokens into that message); reused {starts[1]} = message #2 (role user, 0 tokens into "
                               f"that message); rid 12")
        self.assertEqual(reuse_check_text(t, len(ids), len(ids), -1, 0),
                         f"[maya] reuse-check: first_diff token {len(ids)} = the end of the {len(ids)}-token prompt or "
                         f"past it (no difference inside it); reused 0 = none")

    def test_where_a_changed_history_differs(self):
        """The case it is for: the client sends the conversation again with a change deep in its history.  The
        engine's first difference (here the common prefix, as the engine counts it) lands in the turn that changed."""
        old = self.ids(chat())
        # one character of an earlier tool result
        new = self.ids(chat(result=RESULT[:200] + "X" + RESULT[201:]))
        c = lcp(old, new)
        k, role, into, part = turn_at(self.svc.reuse_turns(new)["turns"], c)
        self.assertEqual((k, role, part), (4, "tool", ""))
        self.assertGreater(into, 150)
        # an earlier answer's reasoning dropped (a client that does not send reasoning_content back)
        new = self.ids(chat(reasoning=""))
        c = lcp(old, new)
        k, role, into, part = turn_at(self.svc.reuse_turns(new)["turns"], c)
        self.assertEqual((k, role, into, part), (3, "assistant", 2, "reasoning"))   # (right after <｜Assistant｜><think>)
        # the system prompt rebuilt: the first difference sits in it, before the shared start
        new = self.ids([{**chat()[0], "content": SYSTEM + " Today is Wednesday."}] + chat()[1:])
        k, role, _, _ = turn_at(self.svc.reuse_turns(new)["turns"], lcp(old, new))
        self.assertEqual((k, role), (1, "system"))

    def run_request(self, env, **extra):
        request = {"messages": chat(), "tools": [TOOL], **extra}
        msgs, schemas, kw = openai_to_messages(request, deepseek=True)
        ids, thinking, max_new = self.svc.prepare(msgs, schemas, kw, 50)
        with unittest.mock.patch.dict(os.environ, env):
            if ON not in env:
                os.environ.pop(ON, None)
            openai_collect(openai_chunks(self.svc, request, ids, thinking, schemas, max_new, threading.Event()))
        return ids, self.engine.last_sampling

    def test_the_turns_go_with_the_request_only_when_on(self):
        ids, sampling = self.run_request({ON: "1"})
        self.assertEqual(sampling["_turns"], self.svc.reuse_turns(ids))
        _, sampling = self.run_request({})
        self.assertNotIn("_turns", sampling)
        _, sampling = self.run_request({ON: "0"})
        self.assertNotIn("_turns", sampling)
        # never a client's own, and no key of the engine's line changes with it
        _, forged = self.run_request({}, _turns={"n": 3, "turns": []})
        self.assertNotIn("_turns", forged)
        ids, forged = self.run_request({ON: "1"}, _turns={"n": 3, "turns": []})
        self.assertEqual(forged["_turns"], self.svc.reuse_turns(ids))
        self.assertEqual(StrataEngine.sampling_keys(forged),
                         StrataEngine.sampling_keys({k: v for k, v in forged.items() if k != "_turns"}))


class TheEnginesLine(unittest.TestCase):
    """End to end: a scripted engine writes the reuse-check NOTE as maya-ds4 does; the server echoes it and, with
    MAYA_REUSE_CHECK=1, adds the line that names the turn - one conversation, and --parallel (by its rid)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = Tok()
        cls.svc = Service(Recording(cls.tok, "Fine.", max_context=1 << 20), cls.tok,
                          ChatTemplate(ROOT / "tools/ds4/chat_template.jinja"))
        request = {"messages": chat(), "tools": [TOOL]}
        msgs, schemas, kw = openai_to_messages(request, deepseek=True)
        cls.ids = cls.svc.prepare(msgs, schemas, kw, 50)[0]
        cls.turns = cls.svc.reuse_turns(cls.ids)
        cls.dir = Path(tempfile.mkdtemp())
        cls.path = cls.dir / "reuse-engine.py"
        cls.path.write_text(ENGINE)
        cls.path.chmod(0o755)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def run_engine(self, multi, env):
        starts = [s for s, _, _ in self.turns["turns"]]
        fd, reused = starts[3] + 5, starts[1]
        engine = StrataEngine(script_exe(self.path), (["multi"] if multi else []) + [str(fd), str(reused)])
        buf = io.StringIO()
        try:
            with unittest.mock.patch.dict(os.environ, env), contextlib.redirect_stdout(buf):
                if ON not in env:
                    os.environ.pop(ON, None)
                got = [t for t in engine.generate(self.ids, 4, {"_turns": self.turns}, threading.Event())
                       if t is not None]
        finally:
            engine.close()
        self.assertEqual(got, [65])
        return buf.getvalue().splitlines(), fd, reused

    def check(self, multi):
        lines, fd, reused = self.run_engine(multi, {ON: "1"})
        rid = "1" if multi else "-1"
        echo = [ln for ln in lines if ln.startswith(f"[maya] reuse-check rid={rid} ")]
        self.assertEqual(len(echo), 1, lines)
        mapped = [ln for ln in lines if ln.startswith("[maya] reuse-check: ")]
        self.assertEqual(mapped, [f"[maya] reuse-check: first_diff token {fd} = message #4 of 5 (role tool, 5 tokens "
                                  f"into that message); reused {reused} = message #2 (role user, 0 tokens into that "
                                  f"message)" + ("; rid 1" if multi else "")], lines)
        lines, _, _ = self.run_engine(multi, {})                # off: the engine's line is echoed, nothing added
        self.assertEqual(len([ln for ln in lines if ln.startswith("[maya] reuse-check rid=")]), 1, lines)
        self.assertEqual([ln for ln in lines if ln.startswith("[maya] reuse-check: ")], [], lines)

    def test_one_conversation(self):
        self.check(False)

    def test_parallel(self):
        self.check(True)


if __name__ == "__main__":
    unittest.main()
