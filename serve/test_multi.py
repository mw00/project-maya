"""serve/test_multi.py - several conversations at once (READY ... multi=<n>): StrataEngine's per-request routing over a
scripted engine (serve/fake_multi_engine.py), and the service's FIFO with n places.

    python -m unittest serve.test_multi -v
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import FairLock, StrataEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "serve/fake_multi_engine.py"
_BATS: list = []


def script_exe(script: Path) -> str:
    """A Python script as an engine exe, started as StrataEngine starts a real engine: the script itself (its #! line)
    on POSIX; Windows runs no script by its #! line, so there a .bat starts it with this Python (as serve/test_stop.py
    and serve/test_glm_dsa_serve.py do)."""
    if os.name != "nt":
        return str(script)
    if not _BATS:
        _BATS.append(tempfile.TemporaryDirectory(prefix="maya-test-engines-"))
    bat = Path(_BATS[0].name) / (Path(script).stem + ".bat")
    bat.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    return str(bat)


class Engine(unittest.TestCase):
    def setUp(self):
        self.engine = StrataEngine(script_exe(FAKE), ["3"])

    def tearDown(self):
        self.engine.close()

    def test_ready_says_how_many(self):
        self.assertEqual(self.engine.multi, 3)

    def test_concurrent_requests_each_get_their_own_tokens(self):
        out = {}

        def one(k):
            ids = list(range(k * 100, k * 100 + 40))
            toks = [t for t in self.engine.generate(ids, 40, {}, threading.Event()) if t is not None]
            out[k] = (ids, toks)

        ths = [threading.Thread(target=one, args=(k,)) for k in range(3)]
        [t.start() for t in ths]
        [t.join(30) for t in ths]
        for k, (ids, toks) in out.items():
            self.assertEqual(toks, [i + 1000 for i in ids], k)
        self.assertEqual(len(out), 3)

    def test_each_request_reads_its_own_done_figures(self):   # (#310: one shared `last` mixed them up)
        out = {}

        def one(k):
            ids = list(range(k * 100, k * 100 + 20 + 7 * k))
            for _ in self.engine.generate(ids, 20, {}, threading.Event()):
                pass
            time.sleep(0.2)                            # (the others' DONE lines land meanwhile)
            out[k] = (len(ids), self.engine.last.get("prompt_tokens"))

        ths = [threading.Thread(target=one, args=(k,)) for k in range(3)]
        [t.start() for t in ths]
        [t.join(30) for t in ths]
        self.assertEqual(len(out), 3)
        for k, (n, got) in out.items():
            self.assertEqual(got, n, k)

    def test_each_request_reads_its_own_progress(self):
        """A request waiting for the engine behind another's prompt read gets heartbeats (None) while it waits, and the
        server's prompt_progress for it is own_progress() at each: it carried the engine's latest PP line, the other
        request's read (a 17K prompt showed a 600K read as its own, and its own count once that one was cancelled).
        The long read is held open (FAKE_MULTI_GATE) until the short request's wait heartbeat came, then let end: a
        read sized in sleeps ended before that heartbeat on a fast PC, or outlasted the short one's quiet limit (10 s,
        it was stopped) on a slow one."""
        import serve.server as srv
        tmp = tempfile.mkdtemp(prefix="maya-test-gate-")
        gate = Path(tmp) / "go"
        os.environ["FAKE_MULTI_INTERLEAVE"] = "20"        # one prompt read at a time, 20 ids a PP line
        os.environ["FAKE_MULTI_GATE"] = str(gate)         # each read held one piece before its end until `gate` exists
        quiet0, srv.REQUEST_QUIET_S = srv.REQUEST_QUIET_S, 10.0   # a heartbeat after 5 s of quiet (not 10)
        try:
            engine = StrataEngine(script_exe(FAKE), ["2"])
        finally:
            del os.environ["FAKE_MULTI_GATE"]
        try:
            seen: dict[str, list] = {}

            def one(name, n, delay):
                time.sleep(delay)
                got = seen.setdefault(name, [])
                for t in engine.generate(list(range(n)), 3, {}, threading.Event()):
                    if t is None:
                        got.append(engine.own_progress())
                        if name == "short" and not gate.exists():
                            gate.touch()                  # its wait's heartbeat came: the long read may end

            ths = [threading.Thread(target=one, args=("long", 34000, 0.0)),
                   threading.Thread(target=one, args=("short", 800, 0.3))]
            [t.start() for t in ths]
            [t.join(60) for t in ths]
        finally:
            engine.close()
            srv.REQUEST_QUIET_S = quiet0
            del os.environ["FAKE_MULTI_INTERLEAVE"]
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual({p[1] for p in seen["long"] if p}, {34000})
        self.assertEqual({p[1] for p in seen["short"] if p}, {800})
        self.assertIsNone(seen["short"][0])               # its wait's heartbeat: no read of its own yet

    def test_id_slot_goes_to_the_engine_as_slot(self):
        """A request's llama.cpp-style `id_slot` pins it to one conversation: the GEN line carries slot=<n>. A request
        without one, a negative one or a boolean sends no slot= (the engine picks the conversation as before)."""
        tmp = tempfile.mkdtemp(prefix="maya-test-slot-")
        keys = Path(tmp) / "keys"
        os.environ["FAKE_MULTI_KEYS"] = str(keys)
        try:
            engine = StrataEngine(script_exe(FAKE), ["2"])
        finally:
            del os.environ["FAKE_MULTI_KEYS"]
        try:
            for smp in ({"id_slot": 1}, {"id_slot": 0}, {}, {"id_slot": -1}, {"id_slot": True}, {"id_slot": "1"}):
                list(engine.generate([1, 2, 3], 3, smp, threading.Event()))
            lines = keys.read_text().splitlines()
        finally:
            engine.close()
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(len(lines), 6)
        self.assertEqual([("slot=1" in l.split(), "slot=0" in l.split()) for l in lines[:2]], [(True, False), (False, True)])
        for l in lines[2:]:
            self.assertFalse(any(w.startswith("slot=") for w in l.split()), l)

    def test_a_restart_does_not_hand_out_a_number_a_request_already_has(self):
        """restart() rebuilt the rid counter (from 1) and the routing table while the old engine's requests were still
        unwinding: a request that came in then took an old rid, the engine's lines for it went into THAT request's
        queue, and it waited for its own for ever - holding its place in the FIFO (the queue filled up behind it and
        nothing ran any more: silent, no log, no expiry)."""
        first = next(self.engine._rids)
        self.engine.restart()
        self.assertEqual(self.engine.multi, 3)                     # the new process is up and routing
        self.assertGreater(next(self.engine._rids), first)          # its numbers go on, they are not handed out again
        toks = [t for t in self.engine.generate(list(range(5)), 5, {}, threading.Event()) if t is not None]
        self.assertEqual(toks, [1000 + i for i in range(5)])

    def test_a_consumer_that_stops_ends_only_its_request(self):
        out = {}

        def long_one():
            ids = list(range(500, 600))
            out["long"] = [t for t in self.engine.generate(ids, 100, {}, threading.Event()) if t is not None]

        th = threading.Thread(target=long_one)
        th.start()
        gen = self.engine.generate(list(range(10)), 50, {}, threading.Event())
        got = []
        for t in gen:
            if t is not None:
                got.append(t)
            if len(got) == 5:
                break
        gen.close()                                   # STOP <rid>, drained to its DONE
        self.assertEqual(self.engine.last.get("finish"), "cancel")
        th.join(30)
        self.assertEqual(out["long"], [i + 1000 for i in range(500, 600)])
        self.assertEqual(got, [1000, 1001, 1002, 1003, 1004])
        self.assertEqual(self.engine._routes, {})

    def test_an_engine_error_reaches_its_request(self):
        # a fourth request on a 3-state engine is refused for that request alone
        evs = [threading.Event() for _ in range(3)]
        gens = [self.engine.generate(list(range(200)), 200, {}, evs[i]) for i in range(3)]
        for g in gens:
            next(g)                                   # their GEN lines are out
        with self.assertRaises(ValueError) as cm:
            list(self.engine.generate([1, 2], 2, {}, threading.Event()))
        self.assertIn("busy", str(cm.exception))
        for g in gens:
            g.close()


class Interleaved(unittest.TestCase):
    """MAYA_GLM_PREFILL_INTERLEAVE's lines: a new prompt's PP lines come between the running requests' T lines."""

    def setUp(self):
        import os
        os.environ["FAKE_MULTI_INTERLEAVE"] = "20"
        try:
            self.engine = StrataEngine(script_exe(FAKE), ["3"])
        finally:
            del os.environ["FAKE_MULTI_INTERLEAVE"]

    def tearDown(self):
        self.engine.close()

    def test_running_requests_decode_while_a_prompt_is_read(self):
        times, out = [], {}

        def long_one():
            ids = list(range(500, 700))
            toks = []
            for t in self.engine.generate(ids, 200, {}, threading.Event()):
                if t is not None:
                    toks.append(t)
                    times.append(time.monotonic())
            out["long"] = toks

        th = threading.Thread(target=long_one)
        th.start()
        while len(times) < 3:
            time.sleep(0.001)
        sent = time.monotonic()
        first = None
        got = []
        for t in self.engine.generate(list(range(300)), 5, {}, threading.Event()):   # 15 pieces of 20
            if t is not None:
                first = first or time.monotonic()
                got.append(t)
        th.join(30)
        self.assertEqual(got, [1000, 1001, 1002, 1003, 1004])
        self.assertEqual(out["long"], [i + 1000 for i in range(500, 700)])
        during = [x for x in times if sent < x < first]
        self.assertGreaterEqual(len(during), 10)      # a token of the running one between the pieces
        self.assertEqual(self.engine._routes, {})

    def test_a_stop_during_its_read_ends_that_request_alone(self):
        out = {}

        def long_one():
            out["long"] = [t for t in self.engine.generate(list(range(500, 600)), 100, {}, threading.Event())
                           if t is not None]

        th = threading.Thread(target=long_one)
        th.start()
        time.sleep(0.05)
        gen = self.engine.generate(list(range(2000)), 5, {}, threading.Event())     # 100 pieces
        for _ in range(3):
            next(gen)                                 # its GEN line is out, its read has begun
        gen.close()                                   # STOP <rid> mid-read: drained to its DONE
        self.assertEqual(self.engine.last.get("finish"), "cancel")
        self.assertEqual(self.engine.last.get("generated", 0), 0)
        th.join(30)
        self.assertEqual(out["long"], [i + 1000 for i in range(500, 600)])
        self.assertEqual(self.engine._routes, {})

    def test_a_stop_during_its_read_keeps_what_was_read(self):
        # nothing yielded yet: the client went away while the prompt was being read.  The server asks the engine to
        # PAUSE <rid> keep (the engine keeps the read so far with the conversation) instead of STOP (which drops it):
        # the next request of that conversation goes on from where the read got to, not from token 0 again
        d = tempfile.mkdtemp(prefix="maya-ctrl-")
        ctrl = os.path.join(d, "ctrl.txt")
        os.environ["FAKE_MULTI_INTERLEAVE"] = "20"
        os.environ["FAKE_MULTI_CTRL"] = ctrl
        try:
            engine = StrataEngine(script_exe(FAKE), ["3"])
        finally:
            del os.environ["FAKE_MULTI_INTERLEAVE"]
            os.environ.pop("FAKE_MULTI_CTRL", None)
        try:
            gen = engine.generate(list(range(3000)), 5, {}, threading.Event())   # 150 pieces of 20
            for _ in range(3):
                next(gen)                              # its GEN line is out, its read has begun
            gen.close()                                # the client goes away mid-read
            with open(ctrl, encoding="utf-8") as f:
                sent = f.read().splitlines()
            self.assertEqual(len(sent), 1, sent)
            self.assertRegex(sent[0], r"^PAUSE \d+ keep$")
            self.assertEqual(engine.last.get("finish"), "cancel")
            self.assertEqual(engine.last.get("generated", 0), 0)
            self.assertEqual(engine._routes, {})
        finally:
            engine.close()

    def test_prompts_arriving_during_a_read_queue_behind_it(self):
        out = {}

        def one(k, n_ids):
            ids = list(range(k * 1000, k * 1000 + n_ids))
            out[k] = [t for t in self.engine.generate(ids, 4, {}, threading.Event()) if t is not None]

        ths = [threading.Thread(target=one, args=(k, 200 if k == 0 else 40)) for k in range(3)]
        for t in ths:
            t.start()
            time.sleep(0.005)
        [t.join(30) for t in ths]
        for k in range(3):
            self.assertEqual(out[k], [k * 1000 + 1000 + i for i in range(4)], k)


class Places(unittest.TestCase):
    def test_n_requests_hold_n_places_and_a_whole_waits_for_all(self):
        lock = FairLock(3)
        for _ in range(3):
            self.assertTrue(lock.acquire(units=1, timeout=1))
        self.assertFalse(lock.acquire(units=1, blocking=False))
        got = []
        th = threading.Thread(target=lambda: (lock.acquire(), got.append("all"), lock.release()))
        th.start()
        while lock.waiting() < 1:
            time.sleep(0.001)
        lock.release(units=1)
        time.sleep(0.05)
        self.assertEqual(got, [])                     # the exclusive waiter needs every place
        lock.release(units=1)
        lock.release(units=1)
        th.join(5)
        self.assertEqual(got, ["all"])
        self.assertFalse(lock.locked())

    def test_a_waiter_for_all_holds_back_later_ones(self):
        lock = FairLock(2)
        lock.acquire(units=1)
        order = []
        a = threading.Thread(target=lambda: (lock.acquire(), order.append("all"), lock.release()))
        a.start()
        while lock.waiting() < 1:
            time.sleep(0.001)
        b = threading.Thread(target=lambda: (lock.acquire(units=1), order.append("one"), lock.release(units=1)))
        b.start()
        while lock.waiting() < 2:
            time.sleep(0.001)
        time.sleep(0.05)
        self.assertEqual(order, [])                   # a free place, but the first in line wants both
        lock.release(units=1)
        a.join(5)
        b.join(5)
        self.assertEqual(order, ["all", "one"])


# An engine that reads a request's prompt and then says nothing more about it (no T, no DONE): its request waited for
# a line that never came - holding its place in the FIFO - while nothing said anything (four of those under --parallel
# and no request started any more, the queue filling with requests nothing ever took).  Written as a script here so
# StrataEngine starts it as it starts a real engine.
SILENT_ENGINE = '''\
#!/usr/bin/env python3
import sys, threading, time
quit_ = threading.Event()

def out(s):
    sys.stdout.write(s + "\\n")
    sys.stdout.flush()

def reader():
    for line in sys.stdin:
        f = line.split()
        if f and f[0] == "QUIT":
            break
        if f and f[0] == "GEN":
            keys = dict(x.split("=", 1) for x in f[2:-1] if "=" in x)
            out("PP %s 1 1 1.0 1000.0" % keys.get("rid", "0"))   # the prompt read; then nothing, ever
    quit_.set()

threading.Thread(target=reader, daemon=True).start()
out("READY 4096 stop multi=2")
while not quit_.wait(0.05):
    pass
'''


class AWedgedRequest(unittest.TestCase):
    """A request the engine never finishes ends (with an error) instead of waiting for its place for ever, and a
    cancelled one is drained for DRAIN_S at most: the two waits that held a FIFO place and jammed every request
    behind it."""

    def setUp(self):
        import serve.server as srv
        self.srv = srv
        self.old = (srv.REQUEST_QUIET_S, srv.DRAIN_S)
        self.path = Path(tempfile.mkdtemp()) / "silent-engine.py"
        self.path.write_text(SILENT_ENGINE)
        self.path.chmod(0o755)
        self.engine = StrataEngine(script_exe(self.path), [])

    def tearDown(self):
        self.srv.REQUEST_QUIET_S, self.srv.DRAIN_S = self.old
        self.engine.close()
        shutil.rmtree(self.path.parent, ignore_errors=True)

    def test_a_request_the_engine_never_answers_ends(self):
        self.srv.REQUEST_QUIET_S = 0.4
        started = time.monotonic()
        with self.assertRaises(ValueError) as cm:
            list(self.engine.generate(list(range(10)), 10, {}, threading.Event()))
        self.assertIn("never answered", str(cm.exception))
        self.assertLess(time.monotonic() - started, 5.0)          # not the old wait-for-ever
        self.assertEqual(self.engine._routes, {})                  # its queue is gone: the place went back

    def test_a_cancelled_request_is_drained_for_a_bounded_time(self):
        self.srv.REQUEST_QUIET_S = 0
        self.srv.DRAIN_S = 0.3
        gen = self.engine.generate(list(range(10)), 10, {}, threading.Event())
        next(gen)                                                  # its PP line: it is running
        started = time.monotonic()
        gen.close()                                                # the client went away: STOP, then drain to DONE
        self.assertLess(time.monotonic() - started, 5.0)           # DRAIN_S, not forever
        self.assertEqual(self.engine._routes, {})


# --parallel, a long prompt read in one piece: no line of the request until the read ends - here never - but its STOP
# ends it at once (DONE ... cancel), as the DeepSeek engine's read stops at its next chunk (#1057)
QUIET_READ_ENGINE = '''\
#!/usr/bin/env python3
import sys, threading, time
quit_ = threading.Event()

def out(s):
    sys.stdout.write(s + "\\n")
    sys.stdout.flush()

def reader():
    for line in sys.stdin:
        f = line.split()
        if f and f[0] == "QUIT":
            break
        if f and f[0] == "GEN":
            keys = dict(x.split("=", 1) for x in f[2:-1] if "=" in x)
            out("PP %s 1 100000 1.0 1000.0" % keys.get("rid", "0"))   # the read begun; then quiet until its STOP
        if f and f[0] == "STOP" and len(f) > 1:
            out("DONE %s 0 100000 1.0 0.0 cancel 0 0 0" % f[1])
    quit_.set()

threading.Thread(target=reader, daemon=True).start()
out("READY 4096 stop multi=2")
while not quit_.wait(0.05):
    pass
'''


class ACancelDuringAQuietRead(unittest.TestCase):
    """#1057: a client gone away during a long one-piece prompt read - no line of its request comes until the read
    ends - sends its STOP at once, not at the next 10 s wait's end; meanwhile the next request (the same conversation
    sent again) was placed beside it and read its prompt from the shared start."""

    def setUp(self):
        import serve.server as srv
        self.srv = srv
        self.old = srv.REQUEST_QUIET_S
        srv.REQUEST_QUIET_S = 0                                    # (the 10 s wait, as a server runs by default)
        self.path = Path(tempfile.mkdtemp()) / "quiet-read-engine.py"
        self.path.write_text(QUIET_READ_ENGINE)
        self.path.chmod(0o755)
        self.engine = StrataEngine(script_exe(self.path), [])

    def tearDown(self):
        self.srv.REQUEST_QUIET_S = self.old
        self.engine.close()
        shutil.rmtree(self.path.parent, ignore_errors=True)

    def test_the_stop_goes_out_as_the_client_goes_away(self):
        cancel = threading.Event()
        gen = self.engine.generate(list(range(10)), 10, {}, cancel)
        self.assertIsNone(next(gen))                               # its PP line: the read is running
        threading.Timer(0.2, cancel.set).start()                   # the client goes away during the read
        started = time.monotonic()
        rest = list(gen)                                           # (the request's end: STOP, its DONE drained)
        self.assertLess(time.monotonic() - started, 3.0)           # not the 10 s wait
        self.assertEqual(rest, [])
        self.assertEqual(self.engine.last.get("finish"), "cancel")  # the engine got the STOP and ended it
        self.assertEqual(self.engine._routes, {})


# One conversation, and STOP is looked at only after a slow "prompt chunk" (1.5 s): the stopped request's tokens and
# DONE come long after the drain started.
SLOW_STOP_ENGINE = r'''#!/usr/bin/env python3
import os, sys, threading, time
lock = threading.Lock()
def out(s):
    with lock:
        sys.stdout.write(s + "\n"); sys.stdout.flush()
stop = threading.Event()
work = []
def reader():
    for line in sys.stdin:
        if line.strip() == "STOP":
            stop.set()
        elif line.startswith("GEN"):
            work.append(line.split()[-1].split(","))
        elif line.startswith("QUIT"):
            os._exit(0)                              # (the whole engine: sys.exit in this thread ended only it)
threading.Thread(target=reader, daemon=True).start()
out("READY 4096 stop")
while True:
    if not work:
        time.sleep(0.01); continue
    ids = work.pop(0)
    stop.clear()
    out("PP 1 %d" % len(ids))
    time.sleep(1.5)                                  # the chunk: STOP is not looked at until it is read
    for i in range(3):
        if stop.is_set():
            break
        out("T %d" % (int(ids[0]) * 100 + i))
    out("DONE 3 %d 1 1 %s" % (len(ids), "cancel" if stop.is_set() else "length"))
'''


class AStoppedLongPrompt(unittest.TestCase):
    """2026-10-28: a request cancelled during a long prompt read; the drain gave up after DRAIN_S while the engine was
    still reading the chunk, and from then on every request got the one before's answer.  The drain now waits for
    the stopped request's DONE, so the next request reads its own tokens."""

    def setUp(self):
        import serve.server as srv
        self.srv = srv
        self.old = srv.DRAIN_S
        self.path = Path(tempfile.mkdtemp()) / "slow-stop-engine.py"
        self.path.write_text(SLOW_STOP_ENGINE)
        self.path.chmod(0o755)
        self.engine = StrataEngine(script_exe(self.path), [])

    def tearDown(self):
        self.srv.DRAIN_S = self.old
        self.engine.close()
        shutil.rmtree(self.path.parent, ignore_errors=True)

    def test_the_next_request_gets_its_own_tokens(self):
        self.srv.DRAIN_S = 0.3                                     # well under the 1.5 s chunk
        gen = self.engine.generate([7, 8, 9], 3, {}, threading.Event())
        next(gen)                                                  # its PP line: reading the prompt
        gen.close()                                                # the client went away mid-read
        got = [t for t in self.engine.generate([5, 6], 3, {}, threading.Event()) if t is not None]
        self.assertEqual(got, [500, 501, 502])                     # not the stopped one's 7xx

    def test_it_says_it_waits_while_progress_lines_go_on(self):
        # the chunk's progress lines (PP every 0.1 s) keep the line queue busy: the wait is said all the same, and
        # the next request still gets its own tokens
        import contextlib
        import io
        self.engine.close()
        self.path.write_text(SLOW_STOP_ENGINE.replace(
            "time.sleep(1.5)", "for _ in range(15):\n        out('PP 1 %d' % len(ids)); time.sleep(0.1)"))
        self.engine = StrataEngine(script_exe(self.path), [])
        self.srv.DRAIN_S = 0.3
        said = io.StringIO()
        gen = self.engine.generate([7, 8, 9], 3, {}, threading.Event())
        next(gen)
        with contextlib.redirect_stdout(said):
            gen.close()
        self.assertIn("it is still working on it", said.getvalue())
        self.assertIn("the stopped request ended after", said.getvalue())
        got = [t for t in self.engine.generate([5, 6], 3, {}, threading.Event()) if t is not None]
        self.assertEqual(got, [500, 501, 502])


class EchoTok:
    """A tokenizer for fake_multi_engine's answers: a prompt id k comes back as k + 1000, which decodes to a letter."""
    SPECIALS: list = []

    def encode(self, text, parse_special=False, plain=()):
        return [ord(c) - 97 for c in text if "a" <= c <= "z"]

    def decode(self, ids, errors="replace"):
        return "".join(chr(97 + (int(t) % 26)) for t in ids)


class LiveRequests(unittest.TestCase):
    """Every engine that answers several conversations at once (READY multi=<n>) speaks the one tagged protocol:
    T / PP / DONE <rid> ... (GLM, DeepSeek, MiniMax, Inkling 2, Qwen4, NemoChonk - docs/qwen4moe/PROTOCOL.md 3.4,
    serve/test_qwen4moe_multi.py).  Served through Service, /metrics' live.requests lists one entry per request: its
    own state, its own prompt progress (its own PP lines, own_progress) and its own tokens - the Monitor draws a bar
    each, where the single live fields switch between the requests when several answer at once (--parallel)."""

    def test_one_row_per_request_through_the_multi_engine(self):
        from serve.frontend import ChatTemplate
        from serve.server import Service
        os.environ["FAKE_MULTI_INTERLEAVE"] = "20"     # prompts read a piece at a time, a PP line each
        try:
            engine = StrataEngine(script_exe(FAKE), ["2"])
        finally:
            del os.environ["FAKE_MULTI_INTERLEAVE"]
        tok = EchoTok()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.fifo.set_capacity(engine.multi)
        snaps, out = [], {}

        def one(name, n):
            out[name] = sum(1 for kind, _x in svc.run(list(range(n)), False, None, 300, {}, threading.Event())
                            if kind == "done")

        def watch(stop):
            while not stop.is_set():
                live = svc.metrics()["live"]
                snaps.append((live, live.get("requests") or []))
                time.sleep(0.005)

        stop = threading.Event()
        watcher = threading.Thread(target=watch, args=(stop,))
        threads = [threading.Thread(target=one, args=item) for item in (("a", 1250), ("b", 3200))]
        watcher.start()
        [t.start() for t in threads]
        [t.join(60) for t in threads]
        stop.set()
        watcher.join(5)
        engine.close()
        self.assertEqual(out, {"a": 1, "b": 1})
        rows = [r for _l, rs in snaps for r in rs]
        two = next(((l, rs) for l, rs in snaps if len(rs) >= 2), None)
        self.assertIsNotNone(two, "never saw two requests in live.requests at once")
        _l, rs = two
        self.assertEqual({r["prompt_tokens"] for r in rs}, {1250, 3200})    # (each its own prompt)
        self.assertEqual(len({r["id"] for r in rs}), 2)                    # (each its own key)
        self.assertTrue({"reading", "generating"} <= {r["state"] for r in rows},
                        {r["state"] for r in rows})
        gen = [r for r in rows if r["state"] == "generating"]
        self.assertTrue(gen, "no generating row was seen")
        self.assertTrue(any(r["generated"] > 0 and r["tok_s"] is not None for r in gen))
        for r in gen:
            self.assertEqual(r["max_tokens"], 300)
            self.assertGreaterEqual(r["generated"], 1)
        reading = [r for r in rows if r["state"] == "reading" and r["prompt_read"] is not None]
        self.assertTrue(reading, "no per-request prompt progress (own PP lines) reached live.requests")
        for r in reading:                                                    # its own read, never the other's
            self.assertEqual(r["prompt_total"], r["prompt_tokens"], r)
            self.assertLessEqual(r["prompt_read"], r["prompt_total"])
        for r in rows:                                                       # a reading one not read yet: no figures
            if r["state"] == "reading" and r["prompt_read"] is None:
                self.assertIsNone(r["prompt_total"], r)
        self.assertTrue(any(l["state"] == "reading" for l, _rs in snaps))     # the single status: reading, generating
        self.assertTrue(any(l["state"] == "generating" for l, _rs in snaps))
        after = svc.metrics()["live"]
        self.assertEqual(after["requests"], [])
        self.assertEqual((after["state"], svc.live_requests), ("idle", []))


if __name__ == "__main__":
    unittest.main()
