# Project Maya - qwen4moe
"""serve/test_qwen4moe_multi.py - maya-qwen4moe with several conversations at once (--parallel): the protocol of
docs/qwen4moe/PROTOCOL.md 3.4 - READY's multi=<n>, GEN rid=<id>, every line of a request tagged with its rid (STAT and
NOTE not), STOP <rid> / PAUSE <rid> ending that request alone, a GEN when every conversation is busy.  Opt-in, as the
day-one contract is (it needs the engine and a Qwen4 MoE GGUF; a tiny one from tools/qwen4/make_tiny_gguf.py is
enough):

    MAYA_TEST_Q4_ENGINE=build/maya-qwen4moe MAYA_TEST_Q4_GGUF=/path/to/q4tiny-full.gguf \\
        python -m unittest serve.test_qwen4moe_multi -v

The point of the mode is that a conversation's tokens are the ones it writes alone, so every check compares a multi
run with the same request on an engine started without --parallel (greedy, the end ids banned).  These checks live
apart from the day-one contract because serve/qwen4moe_fake_engine.py - what that contract is checked against in CPU
CI - runs one conversation.
"""
from __future__ import annotations

import os
import queue
import select
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.test_qwen4moe_contract import ENGINE, GGUF, LINE_S, QUIT_S, READY_S, Vocab, kv  # noqa: E402

# ------------------------------------------------------------------ several conversations (--parallel)
def _pump(proc, lines: "queue.Queue") -> None:
    for line in proc.stdout:
        lines.put((time.monotonic(), line.rstrip("\r\n")))
    lines.put(None)


@unittest.skipUnless(ENGINE and GGUF, "set MAYA_TEST_Q4_ENGINE and MAYA_TEST_Q4_GGUF to run the maya-qwen4moe "
                                      "--parallel test (docs/qwen4moe/PROTOCOL.md 3.4)")
class Qwen4moeParallel(unittest.TestCase):
    """PROTOCOL.md 3.4 (--parallel): READY's multi=<n>, GEN rid=<id>, every line of a request tagged with its rid
    (STAT / NOTE not), STOP <rid> and PAUSE <rid> ending that request alone, a GEN when every conversation is busy.

    The point of the mode is that a conversation's tokens are the ones it writes alone: every check here compares a
    multi run against the same request on an engine started without --parallel (greedy, the end ids banned)."""

    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.v = Vocab(GGUF)
        ctx = os.environ.get("MAYA_TEST_CONTEXT")
        cls.context = int(ctx) if ctx else min(4096, int(cls.v.ctx_train or 4096))
        cls.end = set(cls.v.end)
        cls.prompts = [cls.v.run_of(20, 0), cls.v.run_of(24, 101), cls.v.run_of(18, 211), cls.v.run_of(22, 307),
                       cls.v.run_of(19, 401)]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.engines: dict = {}          # parallel (0: alone) -> {"proc", "lines", "ready", "info", "log"}
        cls.started = []

    @classmethod
    def tearDownClass(cls):
        for proc, log in cls.started:                    # (engines a test started and left running)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            log.close()
        for e in cls.engines.values():
            proc = e["proc"]
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                except (OSError, ValueError):
                    pass
                try:
                    proc.wait(timeout=QUIT_S + 10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            e["log"].close()
        cls.tmp.cleanup()

    @classmethod
    def wait_ready(cls, proc, lines, name: str):
        ready, before, info = None, [], {}
        end = time.monotonic() + READY_S
        while time.monotonic() < end:
            try:
                item = lines.get(timeout=1)
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if item is None:
                break
            line = item[1]
            if line.startswith("READY"):
                ready = line
                break
            before.append(line)
            if line.startswith("INFO "):
                info.update(kv(line))
        if ready is None:
            raise AssertionError(f"{name}: no READY within {READY_S:.0f} s (exit code {proc.poll()}): {before[-5:]}")
        return ready, before, info

    @classmethod
    def engine(cls, parallel: int):
        """An engine started with --parallel <parallel> (0: without it), its READY read."""
        if parallel in cls.engines:
            return cls.engines[parallel]
        name = f"par{parallel}" if parallel else "alone"
        args = [ENGINE, "--serve", "--model", GGUF, "--max-context", str(cls.context)]
        if parallel:
            args += ["--parallel", str(parallel)]
        log = open(Path(cls.tmp.name) / f"{name}.log", "a", encoding="utf-8")
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                encoding="utf-8", bufsize=1, cwd=cls.tmp.name)
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=_pump, args=(proc, lines), daemon=True).start()
        ready, before, info = cls.wait_ready(proc, lines, name)
        if "eos" in info:                                # (the engine's own end set: 4.4)
            try:
                cls.end = {int(x) for x in str(info["eos"]).split(",") if x != ""}
            except ValueError:
                pass
        e = {"proc": proc, "lines": lines, "ready": ready, "info": info, "log": log, "before": before}
        cls.engines[parallel] = e
        return e

    def setUp(self):
        if not ENGINE or not GGUF:
            self.skipTest("no engine or GGUF")
        self.alone = self.engine(0)

    def send(self, e, text: str) -> None:
        try:
            e["proc"].stdin.write(text + "\n")
            e["proc"].stdin.flush()
        except OSError as ex:
            self.fail(f"the engine's stdin is closed ({ex}); exit code {e['proc'].poll()}")

    def read(self, e, timeout: float = LINE_S):
        try:
            item = e["lines"].get(timeout=timeout)
        except queue.Empty:
            self.fail(f"the engine said nothing for {timeout:.0f} s")
        if item is None:
            self.fail(f"the engine ended (exit code {e['proc'].poll()})")
        return item

    def keys(self, noend: bool = True, more=()) -> str:
        """logit_bias as the server writes it (the end ids banned, so an answer runs to max_new), then `more`."""
        b = {i: -100.0 for i in (self.end if noend else ())}
        head = (["logit_bias=" + ",".join(f"{i}:{x:g}" for i, x in sorted(b.items()))] if b else [])
        return " ".join(head + [m for m in more if m])

    def alone_answer(self, ids, max_new: int) -> list:
        """The same request on the engine without --parallel: the tokens it writes alone."""
        e = self.alone
        self.send(e, f"GEN {max_new} {self.keys()} {','.join(map(str, ids))}")
        T, done = [], None
        while done is None:
            _, line = self.read(e)
            f = line.split()
            if f[0] == "T":
                self.assertEqual(len(f), 2, f"a T line of one conversation with {len(f) - 1} fields: {line!r}")
                T.append(int(f[1]))
            elif f[0] == "ERR":
                self.fail("ERR from the alone engine: " + line)
            elif f[0] == "DONE":
                done = f[1:]
        self.assertEqual(len(done), 10, done)
        self.assertEqual(int(done[0]), len(T), "the alone answer's DONE is not its T lines")
        return T

    def collect(self, e, want: int, timeout: float = LINE_S, after=None) -> dict:
        """The lines of `want` tagged requests, by rid, read until their DONEs. after(rid, head, reply) runs after
        each one (a control line sent there still comes after the lines before it)."""
        got: dict = {}
        self.last_order = []                     # (rid, keyword) as they came
        dones = 0
        deadline = time.monotonic() + timeout
        while dones < want:
            if time.monotonic() > deadline:
                self.fail(f"{dones} of {want} requests answered within {timeout:.0f} s: {got}")
            _, line = self.read(e, max(1.0, deadline - time.monotonic()))
            f = line.split()
            if not f:
                continue
            head = f[0]
            if head in ("STAT", "NOTE"):
                self.assertFalse(any(x.startswith("rid=") for x in f), f"{head} is tagged: {line!r}")
                continue
            self.assertIn(head, ("T", "LP", "PP", "DONE", "ERR"), f"an odd line in the multi stream: {line!r}")
            self.assertGreaterEqual(len(f), 3, f"{head} without a rid: {line!r}")
            self.assertTrue(f[1].isdigit(), f"{head} without a rid: {line!r}")
            rid = int(f[1])
            r = got.setdefault(rid, {"T": [], "PP": [], "LP": [], "ERR": [], "order": [], "DONE": None})
            r["order"].append(head)
            self.last_order.append((rid, head))
            if head == "T":
                self.assertEqual(len(f), 3, f"a T line with other than its rid and one id: {line!r}")
                r["T"].append(int(f[2]))
            elif head == "PP":
                self.assertEqual(len(f), 7, f"PP with {len(f) - 1} values after PP: {line!r}")
                r["PP"].append(line)
            elif head == "LP":
                r["LP"].append(line)
            elif head == "ERR":
                r["ERR"].append(line)
            else:
                r["DONE"] = f[2:]
                self.assertEqual(len(r["DONE"]), 10, f"DONE with {len(r['DONE'])} fields: {line!r}")
                dones += 1
            if after:
                after(rid, head, r, got)
        return got

    def check(self, r: dict, ids, max_new: int) -> None:
        """PROTOCOL.md 4.1-4.8 for one conversation of a multi run."""
        d = r["DONE"]
        self.assertIsNotNone(d, f"no DONE: {r}")
        self.assertEqual(int(d[0]), len(r["T"]), "DONE's generated is not the number of T lines")
        self.assertEqual(int(d[1]), len(ids), "DONE's prompt_tokens is not len(ids)")
        self.assertIn(d[4], ("stop", "length", "cancel"))
        self.assertFalse(r["ERR"], r["ERR"])
        if d[4] == "length":
            self.assertEqual(len(r["T"]), max_new, "length before max_new tokens")
        if r["T"]:
            self.assertTrue(r["PP"], "no PP line before the tokens")
            last = r["PP"][-1].split()
            self.assertEqual(int(last[2]), len(ids), f"the last PP has read < total: {r['PP'][-1]!r}")
            self.assertEqual(int(last[6]), int(d[7]), "PP's reuse is not DONE's reused")
        for line in r["PP"]:
            self.assertEqual(int(line.split()[3]), len(ids), f"PP's total is not len(ids): {line!r}")

    # ------------------------------------------------------------------ the tests
    def test_01_ready(self):
        """READY multi=<n> with --parallel and only stop / pause without it; INFO unchanged."""
        alone = self.engine(0)
        self.assertEqual([x for x in alone["ready"].split()[2:] if x.startswith("multi=")], [],
                         f"a one-conversation engine says multi=: {alone['ready']!r}")
        for n in (2, 4):
            e = self.engine(n)
            f = e["ready"].split()
            self.assertEqual(int(f[1]), self.context, e["ready"])
            self.assertIn("stop", f[2:])
            self.assertIn("pause", f[2:])
            self.assertEqual([x for x in f[2:] if x not in ("stop", "pause", f"multi={n}")], [],
                             f"READY flags besides stop / pause / multi={n}: {e['ready']!r}")
            self.assertEqual(e["info"].get("engine_kind"), "qwen4moe")
            self.assertEqual(e["info"].get("spec"), "none")
            self.assertEqual(e["info"].get("mtp"), "0")
            self.assertEqual(e["info"].get("lookup"), "0")

    def test_02_one_two_four(self):
        """1, 2 and 4 conversations at once: each writes the tokens it writes alone; the lines carry their rid."""
        solo = [self.alone_answer(p, 24) for p in self.prompts[:4]]
        # one conversation on a multi engine (its batch is one entry)
        e = self.engine(2)
        self.send(e, f"GEN 24 {self.keys()} rid=0 {','.join(map(str, self.prompts[0]))}")   # (tools/maya_bench.py: rid=0)
        one = self.collect(e, 1)
        self.check(one[0], self.prompts[0], 24)
        self.assertEqual(one[0]["T"], solo[0], "one conversation on a multi engine is not its alone answer")
        for n in (2, 4):
            e = self.engine(n)
            for i in range(n):
                self.send(e, f"GEN 24 {self.keys()} rid={i + 1} {','.join(map(str, self.prompts[i]))}")
            got = self.collect(e, n)
            self.assertEqual(sorted(got), list(range(1, n + 1)), got.keys())
            for i in range(n):
                r = got[i + 1]
                self.check(r, self.prompts[i], 24)
                self.assertEqual(r["T"], solo[i], f"{n} at once: conversation {i + 1}: {r['T']} vs alone {solo[i]}")
                self.assertTrue(r["PP"][0].startswith(f"PP {i + 1} "), r["PP"][0])
        # two long answers at once take turns, conversation by conversation (a round gives each one token; the
        # second request is dispatched well before the first of 100 tokens ends)
        e = self.engine(2)
        p1, p2 = self.prompts[0], self.prompts[1]
        for i, p in enumerate((p1, p2), 1):
            self.send(e, f"GEN 100 {self.keys()} rid={i} {','.join(map(str, p))}")
        got = self.collect(e, 2)
        self.assertEqual(got[1]["T"], self.alone_answer(p1, 100))
        self.assertEqual(got[2]["T"], self.alone_answer(p2, 100))
        turns = [rid for rid, head in self.last_order if head == "T"]
        runs = []                                    # (rid, how many of its tokens came in a row)
        for rid in turns:
            if runs and runs[-1][0] == rid:
                runs[-1][1] += 1
            else:
                runs.append([rid, 1])
        self.assertEqual(len(turns), 200, turns[:10])
        self.assertGreater(len(runs), 20, f"the two conversations did not take turns: {runs[:8]}")
        self.assertTrue(all(n == 1 for _, n in runs[1:-1]), f"one conversation ran on: {runs}")

    def test_03_stop(self):
        """STOP <rid> ends that request; the other goes on; the stopped one resumes as it writes alone."""
        p1, p2 = self.prompts[0], self.prompts[1]
        e = self.engine(2)
        self.send(e, f"GEN 2000 {self.keys()} rid=1 {','.join(map(str, p1))}")
        self.send(e, f"GEN 100 {self.keys()} rid=2 {','.join(map(str, p2))}")

        def stop_it(rid, head, r, g):
            if rid == 1 and head == "T" and len(r["T"]) == 2:  # (a couple of tokens in)
                self.send(e, "STOP 1")

        got = self.collect(e, 2, after=stop_it)
        r1, r2 = got[1], got[2]
        self.assertEqual(r1["DONE"][4], "cancel", f"STOP did not end it: {r1['DONE']}")
        self.assertEqual(r2["DONE"][4], "length", f"the other request was cut: {r2['DONE']}")
        if r1["T"]:
            self.assertEqual(r1["T"], self.alone_answer(p1, len(r1["T"])),
                             "the stopped conversation wrote other tokens than alone")
        self.assertEqual(r2["T"], self.alone_answer(p2, 100), "STOP <rid> changed the other conversation")
        # it goes on from what was written: the prompt + those tokens, read back, continue as alone
        follow = list(p1) + r1["T"]
        self.send(e, f"GEN 32 {self.keys()} rid=3 {','.join(map(str, follow))}")
        r3 = self.collect(e, 1)[3]
        self.check(r3, follow, 32)
        self.assertGreater(int(r3["DONE"][7]), 0, "the stopped conversation's state was not reused")
        self.assertEqual(r3["T"], self.alone_answer(follow, 32), "the resumed conversation went on differently")

    def test_04_pause_keep(self):
        """PAUSE <rid> keep: its state stays for its next turn while the other conversation answers."""
        p1, p2 = self.prompts[2], self.prompts[3]
        e = self.engine(2)
        self.send(e, f"GEN 2000 {self.keys()} rid=1 {','.join(map(str, p1))}")
        self.send(e, f"GEN 100 {self.keys()} rid=2 {','.join(map(str, p2))}")

        def pause_it(rid, head, r, g):
            if rid == 1 and head == "T" and len(r["T"]) == 2:
                self.send(e, "PAUSE 1 keep")

        got = self.collect(e, 2, after=pause_it)
        self.assertEqual(got[1]["DONE"][4], "cancel", got[1]["DONE"])
        self.assertEqual(got[2]["T"], self.alone_answer(p2, 100))
        follow = list(p1) + got[1]["T"]
        self.send(e, f"GEN 32 {self.keys()} rid=3 {','.join(map(str, follow))}")
        r3 = self.collect(e, 1)[3]
        self.assertEqual(int(r3["DONE"][7]), len(follow) - 1, f"the kept conversation reused {r3['DONE'][7]}")
        self.assertEqual(r3["T"], self.alone_answer(follow, 32))

    def test_05_busy_and_no_rid(self):
        """A GEN with no rid gets an untagged ERR; every conversation busy gets ERR <rid> all <n> ... are busy and the
        DONE of a refusal (4.1: ERR + DONE, the same rule in both modes)."""
        p1, p2, p3 = self.prompts[0], self.prompts[1], self.prompts[4]
        e = self.engine(2)
        self.send(e, f"GEN 8 {self.keys()} {','.join(map(str, p3))}")   # (no rid)
        _, line = self.read(e)
        self.assertEqual(line, "ERR this engine runs several conversations: GEN needs rid=<id>",
                         "a GEN with no rid was not refused as an engine-wide line")
        self.send(e, f"GEN 4000 {self.keys()} rid=1 {','.join(map(str, p1))}")
        self.send(e, f"GEN 4000 {self.keys()} rid=2 {','.join(map(str, p2))}")
        state = {"asked": False, "stopped": False}

        def fill_and_stop(rid, head, r, g):
            two = len(g.get(1, {}).get("T", ())) >= 1 and len(g.get(2, {}).get("T", ())) >= 1
            if head == "T" and not state["asked"] and two:
                # both conversations are decoding: a third request has no state to take
                self.send(e, f"GEN 8 {self.keys()} rid=3 {','.join(map(str, p3))}")
                state["asked"] = True
            elif rid == 3 and head == "ERR" and not state["stopped"]:
                self.send(e, "STOP 1")
                self.send(e, "STOP 2")
                state["stopped"] = True

        got = self.collect(e, 3, after=fill_and_stop)
        self.assertTrue(got[3]["ERR"], "no ERR for the request of a full engine")
        self.assertEqual(got[3]["ERR"][0], "ERR 3 all 2 conversation states are busy", got[3]["ERR"])
        d = got[3]["DONE"]
        self.assertIsNotNone(d, "the refused request got no DONE (4.1: a refusal is ERR + DONE)")
        self.assertEqual(d, ["0", str(len(p3)), "0.0", "0.0", "cancel", "0", "0", "0", "0", "0"],
                         f"the busy refusal's DONE is not 0 tokens, cancel, all zero: {d}")
        for rid, p in ((1, p1), (2, p2)):
            r = got[rid]
            self.assertEqual(r["DONE"][4], "cancel", r["DONE"])
            if r["T"]:
                self.assertEqual(r["T"], self.alone_answer(p, len(r["T"])),
                                 f"rid {rid}'s tokens are not the ones it writes alone")

    def test_06_quit_in_flight(self):
        """QUIT with several requests in flight: each DONE cancel, exit code 0."""
        e = self.engine(2)                               # (a fresh engine: the others' state is not reused here)
        p1, p2 = self.prompts[1], self.prompts[2]
        self.send(e, f"GEN 2000 {self.keys()} rid=7 {','.join(map(str, p1))}")
        self.send(e, f"GEN 2000 {self.keys()} rid=8 {','.join(map(str, p2))}")
        state = {"quit": False}

        def quit_in_flight(rid, head, r, g):
            if head == "T" and not state["quit"]:
                self.send(e, "QUIT")
                state["quit"] = True

        got = self.collect(e, 2, after=quit_in_flight)
        self.assertEqual(got[7]["DONE"][4], "cancel", got[7]["DONE"])
        self.assertEqual(got[8]["DONE"][4], "cancel", got[8]["DONE"])
        try:
            rc = e["proc"].wait(timeout=QUIT_S + 10)
        except subprocess.TimeoutExpired:
            self.fail(f"QUIT did not end the engine within {QUIT_S + 10:.0f} s")
        self.assertEqual(rc, 0)

    def test_07_closed_stdout(self):
        """The server gone (stdout closed) with several conversations under way: the engine's next write fails and it
        ends with exit code 1 (1.6) instead of waiting for input."""
        if os.name != "posix":
            self.skipTest("SIGPIPE is POSIX's")
        args = [ENGINE, "--serve", "--model", GGUF, "--max-context", str(self.context), "--parallel", "2"]
        log_path = Path(self.tmp.name) / "engine-par-closed.log"
        log = open(log_path, "a", encoding="utf-8")
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, cwd=self.tmp.name)
        type(self).started.append((proc, log))
        out, end = b"", time.monotonic() + READY_S
        while b"READY" not in out and time.monotonic() < end and proc.poll() is None:
            if select.select([proc.stdout], [], [], 1.0)[0]:
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                out += chunk
        self.assertIn(b"READY", out, f"no READY (exit code {proc.poll()}); log {log_path}")
        proc.stdout.close()                              # (no reader left: the engine's next write gets EPIPE)
        for i, p in enumerate(self.prompts[:2], 1):
            proc.stdin.write(f"GEN 2000 {self.keys()} rid={i} {','.join(map(str, p))}\n".encode())
        proc.stdin.flush()
        try:
            rc = proc.wait(timeout=LINE_S)
        except subprocess.TimeoutExpired:
            self.fail("the engine went on with nobody reading its stdout")
        self.assertEqual(rc, 1, f"exit code {rc} with stdout closed (-13: killed by SIGPIPE)")
        log.flush()
        self.assertIn("the protocol output closed", log_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
