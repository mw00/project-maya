"""maya-hy4 --serve --parallel N: the server loop (src/hy4/hy4_serve_chats.inc) around a made-up engine, no GPU, no model.

Every answer given beside another one has to be the answer the same request gets alone.  tests/hy4_serve_chats_fake.cpp says
what the engine does and which settings (FAKE_...) break it on purpose.  MAYA_TEST_CXXFLAGS adds flags to the build, for
example -fsanitize=thread or -fsanitize=address,undefined.
"""
import os
from pathlib import Path
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
# what the loop uses of hy4_main.cpp, taken word for word: a first line, and the line that ends it
PARTS = [(r"std::vector<int> parse_ids\(", "}"), (r"bool parse_gen\(", "}"), (r"size_t shared_start\(", "}"),
         (r"struct SlotTurn \{", "};"), (r"struct Slots : SlotTurn \{", "};"), (r"bool last_alone\(", "}"),
         (r"int serve_settings\(", "}")]
CUDA = "#pragma once\ntypedef struct CUevent_st* cudaEvent_t;\ntypedef struct CUstream_st* cudaStream_t;\n"
KEPT = {"MAYA_HY4_SLOT_KEEP": "1", "MAYA_HY4_SLOT_DIR": "none", "MAYA_HY4_SLOT_CAP": "8", "MAYA_HY4_SLOT_FREE_GB": "0"}
WAIT = 60


def main_parts():
    lines = (ROOT / "src/hy4/hy4_main.cpp").read_text(encoding="utf-8").split("\n")
    out = ["using mm3::sample::Req;"]
    for first, last in PARTS:
        at = [i for i, line in enumerate(lines) if re.match(first, line)]
        if len(at) != 1:
            raise AssertionError(f"src/hy4/hy4_main.cpp: {len(at)} lines begin with {first}, one is needed")
        out += lines[at[0]:lines.index(last, at[0]) + 1]
    return "\n".join(out) + "\n"


class Engine:
    """One start of the loop, its protocol spoken over stdin and stdout."""

    def __init__(self, exe, env=None):
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("HY4_", "MAYA_HY4_", "FAKE_"))}
        # (HY4_HOT_INSIDE the same in every run: its points cut the windows of drafts, so a sampled answer draws otherwise)
        clean.update({"HY4_HOT_INSIDE": "+16", "MAYA_HY4_SLOT_KEEP": "0", **(env or {})})
        self.p = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  bufsize=1, env=clean)
        self.n = int((env or {}).get("FAKE_CHATS", 2))
        self.lines, self.waits, self.strange, self.err, self.gone = {}, {}, [], [], False
        self.sent = set()                 # (the requests whose line is written, for a test that needs them in their order)
        self.wrote, self.order = {}, []   # (each answer's tokens so far; the first tokens and the ends as they came)
        self.ends, self.read_in = {}, {}  # (how often each was told its end; the requests ended before its prompt was read)
        self.events = []                  # (T <rid>, PP <rid>, DONE <rid> and the moves, as they came)
        self.read_to = {}                 # (each request's PP lines with numbers: how far, of how many, reused)
        self.lock, self.ready = threading.Lock(), threading.Event()
        self.readers = [threading.Thread(target=f, daemon=True) for f in (self._out, self._err)]
        for t in self.readers:
            t.start()
        if not self.ready.wait(WAIT):
            raise AssertionError("no READY")

    def _out(self):
        for line in self.p.stdout:
            f = line.split()
            if f[0] in ("T", "PP", "DONE") and f[2] != "waits" or line == "NOTE moved\n":
                self.events.append(" ".join(f[:2]))
            if f[0] == "READY" and f[-1] == f"multi={self.n}":
                self.ready.set()
            elif f[0] in ("T", "PP", "DONE", "ERR") and len(f) > 1 and f[1].isdigit() and int(f[1]) in self.lines:
                if f"DONE {f[1]}" in self.order:
                    self.strange.append("after its end: " + line)
                if f[0] == "T":
                    self.wrote[int(f[1])] = self.wrote.get(int(f[1]), 0) + 1
                if f[0] == "DONE":
                    self.ends[int(f[1])] = self.ends.get(int(f[1]), 0) + 1
                if f[0] == "PP" and f[2] != "waits":
                    self.read_in[int(f[1])] = set(self.ends)   # (its last line counts)
                if f[0] in ("DONE", "ERR") or (f[0] == "T" and self.wrote[int(f[1])] == 1):
                    self.order.append(f"{f[0]} {f[1]}")
                if f[0] == "PP" and f[2] != "waits":
                    self.read_to.setdefault(int(f[1]), []).append((int(f[2]), int(f[3]), int(f[6])))
                self.lines[int(f[1])].put(f)
            elif f[0] not in ("STAT", "NOTE", "END"):
                self.strange.append(line)
        with self.lock:
            self.gone = True
            for q in self.lines.values():
                q.put(None)

    def _err(self):
        for line in self.p.stderr:
            self.err.append(line)

    def say(self, line):
        with self.lock:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()

    def ask(self, rid, ids, n, keys, stop_after=None, picture=False):
        """(its tokens, why it ended, its error): stop_after tokens a STOP is sent."""
        q = queue.Queue()
        with self.lock:
            if self.gone:
                return [], "GONE", None
            self.lines[rid] = q
        what = f"GENI {n} {keys} rid={rid} /x" if picture else f"GEN {n} {keys} rid={rid}"
        self.say(f"{what} {','.join(map(str, ids))}")
        if stop_after == 0:
            self.say(f"STOP {rid}")
        self.sent.add(rid)
        out, error, self.waits[rid] = [], None, 0
        while True:
            f = q.get(timeout=WAIT)
            if f is None:
                return out, "GONE", error
            if f[0] == "T":
                out.append(int(f[2]))
                if len(out) == stop_after:
                    self.say(f"STOP {rid}")
            elif f[0] == "PP" and f[2] == "waits":
                if out or len(f) != 3:
                    raise AssertionError(f"a request that writes is said to wait: {f}")
                self.waits[rid] += 1
            elif f[0] == "ERR":
                error = " ".join(f[2:])
            elif f[0] == "DONE":
                if int(f[2]) != len(out):
                    raise AssertionError(f"DONE says {f[2]} tokens, {len(out)} came")
                return out, f[6], error

    def quit(self):
        self.say("QUIT")
        rc = self.p.wait(WAIT)
        for t in self.readers:
            t.join(WAIT)
        self.close()
        return rc

    def close(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        for t in self.readers:
            t.join(WAIT)
        for f in (self.p.stdin, self.p.stdout, self.p.stderr):
            f.close()

    def count(self, text):
        return sum(text in line for line in self.err)

    def read(self):
        """What each answer had to read of its prompt, the rest was there."""
        return [int(x) for line in self.err for x in re.findall(r"reused \+ (\d+) read", line)]


def side_by_side(work, clients):
    """Every item of work (a list of functions) once, by so many clients.  What they raised."""
    todo, lock, raised = iter(work), threading.Lock(), []

    def client():
        while True:
            with lock:
                f = next(todo, None)
            if f is None:
                return
            try:
                f()
            except Exception as e:   # (a client that died must not look like an answer that was right)
                raised.append(repr(e))

    threads = [threading.Thread(target=client) for _ in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return raised


@unittest.skipUnless(sys.platform == "linux" and shutil.which("c++"), "Linux C++ compiler required")
class ServeChats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        d = Path(cls.dir.name)
        (d / "main_parts.inc").write_text(main_parts(), encoding="utf-8")
        (d / "cuda_runtime.h").write_text(CUDA, encoding="utf-8")
        cls.exe = str(d / "fake")
        subprocess.run(["c++", "-std=c++20", "-O1", "-g", "-Wall", "-Wno-unused-function", "-pthread", "-D_GLIBCXX_ASSERTIONS",
                        *os.environ.get("MAYA_TEST_CXXFLAGS", "").split(), f"-I{d}", *(f"-I{ROOT / i}" for i in
                        ("include", "src/hy4", "src/mm3")), str(ROOT / "tests/hy4_serve_chats_fake.cpp"),
                        str(ROOT / "src/spec/suffix_drafter.cpp"), "-o", cls.exe],
                       check=True, timeout=300)
        rnd = random.Random(21)
        cls.chats = [cls.made_up(rnd, i) for i in range(50)]
        cls.stops = {i: rnd.choice([0, 1, 2, 5, 17]) for i in range(50) if rnd.random() < .4}
        cls.alone, e, raised = cls.run_chats(1)
        rc = e.quit()
        if rc or raised or e.strange or any(a[2] or a[1] == "GONE" for a in cls.alone.values()):
            raise AssertionError(f"one at a time: rc {rc}, {raised[:3]}, {e.strange[:3]}")

    @staticmethod
    def made_up(rnd, i):
        keys = rnd.choice(["temperature=0", "temperature=0.9", "temperature=0.8 top_k=20", "temperature=1 top_p=0.9",
                           "temperature=0.7 penalty_last_n=20 penalty_repeat=1.2"])
        if rnd.random() < .4:
            keys += f" think_budget={rnd.randrange(1, 60)} think_end=9"
        return {"ids": [rnd.randrange(8, 300) for _ in range(rnd.choice([2, 3, 30, 64, 65, 200, 900, 5000]))],
                "n": rnd.choice([1, 2, 20, 100, 300]), "keys": f"{keys} seed={i + 1}", "picture": rnd.random() < .06,
                "turns": rnd.randrange(1, 4)}

    @classmethod
    def run_chats(cls, clients, env=None, stops=None, said=0):
        """Every chat with its turns: {(chat, turn): answer}, the engine (still up), what went wrong on this side.
        said: so many more tokens in each later turn (a tool's result in an agent's loop)."""
        e, out, stops = Engine(cls.exe, env), {}, stops or {}

        def chat(i):
            c = cls.chats[i]
            ids = c["ids"]
            for t in range(c["turns"]):
                a = e.ask(i * 10 + t, ids, c["n"], c["keys"], stops.get(i) if t == 0 else None, c["picture"])
                out[i, t] = a
                if a[1] == "GONE" or (t == 0 and i in stops):
                    return
                ids = ids + a[0] + [11, 12, 13 + t] + [20 + (7 * i + 3 * t + k) % 250 for k in range(said)]

        raised = side_by_side([lambda i=i: chat(i) for i in range(len(cls.chats))], clients)
        return out, e, raised

    def wrong(self, got, stops=None, alone=None):
        """The answers that are not those alone (a stopped one: not the beginning of it)."""
        stops, alone = stops or {}, alone or self.alone
        return [k for k, a in got.items()
                if (a[0] != alone[k][0][:len(a[0])] if k[0] in stops and k[1] == 0 else a != alone[k])]

    def ends_well(self, e, raised=()):
        rc = e.quit()
        self.assertEqual((rc, list(raised), e.strange), (0, [], []), "".join(e.err[-5:]))

    def test_two_at_once_answer_as_alone(self):
        got, e, raised = self.run_chats(2)
        self.ends_well(e, raised)
        self.assertEqual(self.wrong(got), [])
        self.assertEqual(got.keys(), self.alone.keys())
        self.assertGreater(e.count(", 2 at once"), 10)
        self.assertGreater(e.count("waits"), 0)   # (a request with a picture waits until it is alone)

    def test_four_and_eight_at_once_answer_as_alone(self):
        for n in (4, 8):
            with self.subTest(n):
                got, e, raised = self.run_chats(n, {"FAKE_CHATS": str(n)})
                self.ends_well(e, raised)
                self.assertEqual(self.wrong(got), [])
                self.assertEqual(got.keys(), self.alone.keys())
                # (all of them together for sure: each stands after a window for each line, until the last one's is there)
                asks = [(i, [20 + i] * 50, 200, "temperature=0") for i in range(1, n + 1)]
                e = Engine(self.exe, {"FAKE_CHATS": str(n), "FAKE_NOEND": "1", "FAKE_HOLD": "1", "FAKE_LINES": str(n)})
                out = {}
                raised = side_by_side([lambda a=a: out.update({a[0]: e.ask(*a)}) for a in asks], n)
                self.ends_well(e, raised)
                self.assertEqual(out, {a[0]: self.fresh(*a[1:], env={"FAKE_NOEND": "1"}) for a in asks})
                self.assertGreater(e.count(f", {n} at once"), 0)

    @staticmethod
    def places(e):
        """{request: (its conversation, tokens reused, tokens read)}, from the engine's log."""
        return {int(r): (int(c), int(a), int(b)) for r, c, a, b in re.findall(
            r"request (\d+) \(conversation (\d+)\): prompt \d+ tokens = (\d+) reused \+ (\d+) read", "".join(e.err))}

    def next_turns(self, clients, env):
        """So many chats of 12 turns each, side by side or one after the other (clients=1), each in a conversation of its own:
        {(chat, turn): (its tokens, why it ended, tokens reused, tokens read)}, and the engine's log."""
        n, rnd = int(env["FAKE_CHATS"]), random.Random(5)
        first = [[20 + i] + [rnd.randrange(8, 300) for _ in range(rnd.choice([5, 40, 200, 700]))] for i in range(n)]
        most = [[90] + [rnd.choice([1, 2, 7, 30, 31, 90, 250, 400]) for _ in range(11)] for _ in range(n)]
        said = [[[rnd.randrange(8, 300) for _ in range(rnd.choice([1, 4, 17, 70, 150]))] for _ in range(12)] for _ in range(n)]
        e, got, begun = Engine(self.exe, env), {}, threading.Barrier(clients)

        def chat(i):
            ids = first[i]
            for t in range(12):
                a = e.ask(i * 100 + t, ids, most[i][t], "temperature=0", None)
                self.assertIsNone(a[2])
                got[i, t] = a[:2]
                ids = ids + a[0] + said[i][t]
                if t == 0:
                    begun.wait(WAIT)   # (every chat has its conversation before one comes back: none takes another's)

        raised = side_by_side([lambda i=i: chat(i) for i in range(n)], clients)
        self.ends_well(e, raised)
        log = "".join(e.err)
        rows = {divmod(rid, 100): row[1:] for rid, row in self.places(e).items()}
        self.assertEqual(rows.keys(), got.keys())
        return {k: (*got[k], *rows[k]) for k in got}, log

    def test_a_next_turn_goes_on_at_the_same_place_whoever_wrote_beside_it(self):
        # (what a turn reads again decides how its rows are cut into chunks, and with that how they round: it may not depend
        #  on the drafts the last window of the answer before it had, which the others' number decides)
        for how, env in (("stands", {}), ("woven", {"FAKE_WEAVE": "1"}), ("one GPU", {"FAKE_WEAVE": "1", "FAKE_ONE": "1"})):
            for n in (2, 4, 8):
                with self.subTest(how, chats=n):
                    env = {**env, "FAKE_CHATS": str(n), "FAKE_DRAFTS": "7", "FAKE_SHARE": "1", "FAKE_SURE": "1"}
                    alone, _ = self.next_turns(1, env)
                    # (the first answers write on only when all the first requests are there: so many write at once for sure)
                    beside, log = self.next_turns(n, {**env, "FAKE_HOLD": "1", "FAKE_LINES": str(n)})
                    if n > 2:   # (two wanting 8 rows each have them: 16)
                        self.assertGreater(int(re.search(r"windows with fewer drafts: (\d+)", log)[1]), 20)
                    self.assertEqual({k: a[:2] for k, a in alone.items()}, {k: a[:2] for k, a in beside.items()})
                    before = {alone[i, t - 1][1] for i, t in alone if t}
                    self.assertEqual(before, {"length", "stop"})   # (turns behind both kinds of ends)
                    wrong = [f"chat {i} turn {t} behind an end by {alone[i, t - 1][1]}: {alone[i, t][2]} reused + {alone[i, t][3]} "
                             f"read alone, {beside[i, t][2]} + {beside[i, t][3]} beside others"
                             for i, t in sorted(alone) if alone[i, t][2:] != beside[i, t][2:]]
                    self.assertEqual(wrong, [], f"{len(wrong)} of {len(alone) - n} next turns")

    def test_a_next_turn_goes_on_at_the_same_place_behind_a_stop(self):
        """An answer stopped in a window of its own, in one beside another answer, and while it stands because a prompt is read:
        of what it wrote, the next turn reads the same number of tokens again."""
        first, other = [20 + 7 * k % 250 for k in range(300)], [31] * 10000
        refused = {"FAKE_WEAVE": "4"}
        for how, env in (("stands", {}), ("read refused", refused), ("read refused, one GPU", {**refused, "FAKE_ONE": "1"})):
            with self.subTest(how):
                again = {}
                for case in ("alone", "beside", "parked"):
                    # (the 4 lines of "beside" and "parked": nothing goes on past the next one of them, see FAKE_HOLD)
                    late = {} if case == "alone" else {"FAKE_HOLD": "45", "FAKE_LINES": "4"}
                    e = Engine(self.exe, {"FAKE_NOEND": "1", "FAKE_ALONE_MS": "2", "HY4_CHATS_MOVE": "0", **late, **env})
                    out, end = {}, time.monotonic() + WAIT

                    def until(there):
                        while not there():
                            self.assertLess(time.monotonic(), end)
                            time.sleep(.0005)

                    def ask(*a):
                        th = threading.Thread(target=lambda: out.update({a[0]: e.ask(*a)}))
                        th.start()
                        return th

                    if case == "parked":
                        th = [ask(1, first, 9000, "temperature=0")]
                        until(lambda: e.wrote.get(1, 0) > 40)
                        th.append(ask(2, other, 20, "temperature=0"))
                        until(lambda: 2 in e.read_to)
                        e.say("STOP 1")
                        until(lambda: e.read_to[2][-1][0] == 64 * 45 * 3)   # (it stands there, in the middle: the STOP came in it)
                        e.say(self.GO_ON)
                    else:
                        th = [ask(2, [32] * 40, 9000, "temperature=0")] if case == "beside" else []
                        until(lambda: not th or e.wrote.get(2))
                        th.append(ask(1, first, 9000, "temperature=0", 40))
                        th.pop().join(WAIT)
                        if th:
                            self.assertNotIn(2, e.ends)   # (the other one still writes)
                            e.say("STOP 2")
                    for x in th:
                        x.join(WAIT)
                    wrote = out[1][0]
                    self.assertEqual((out[1][1:], len(wrote) >= 40), (("cancel", None), True))
                    if case == "parked":
                        self.assertNotIn("T 1", e.events[e.events.index("PP 2"):])
                    e.ask(3, first + wrote + [11, 12], 5, "temperature=0")
                    self.ends_well(e)
                    self.assertEqual(self.places(e)[3][0], self.places(e)[1][0])
                    again[case] = len(first) + len(wrote) - self.places(e)[3][1]
                self.assertEqual(len(set(again.values())), 1, f"written tokens the next turn reads again: {again}")

    def test_a_turn_without_the_long_thinking_before_it(self):
        """As it is, not as it has to be: a turn that leaves out more than 2,048 tokens of the old text (a long thinking that is
        not sent back) goes on behind what is left in the first conversation, and is read from its start in a later one,
        whose rings are shorter (Model::chat_back).  The answer is the same."""
        first = [20 + 7 * k % 250 for k in range(3000)]   # (long enough to be worth more than an empty conversation)
        for left_out, later in ((2000, 3000), (2100, 0)):
            got = {}
            for place in (0, 1, 7):
                with self.subTest(left_out=left_out, conversation=place):
                    e = Engine(self.exe, {"FAKE_CHATS": "8", "FAKE_NOEND": "1"})
                    for c in range(place):   # (the conversations before it are taken)
                        e.ask(10 + c, [100 + c] * 30, 1, "temperature=0")
                    thought = e.ask(1, first, left_out, "temperature=0")
                    got[place] = e.ask(2, first + [11, 12, 13], 30, "temperature=0")
                    self.ends_well(e)
                    self.assertEqual((len(thought[0]), self.places(e)[1][0]), (left_out, place))
                    reused = later if place else 3000
                    self.assertEqual(self.places(e)[2][1:], (reused, 3003 - reused))
            self.assertEqual(set(map(str, got.values())), {str(got[0])})

    def test_an_engine_that_mixes_them_up_is_found(self):
        got, e, _ = self.run_chats(2, {"FAKE_MIXED": "1"})
        e.close()
        self.assertGreater(len(self.wrong(got)), 5)

    def test_stops(self):
        got, e, raised = self.run_chats(2, stops=self.stops)
        self.ends_well(e, raised)
        self.assertEqual(self.wrong(got, self.stops), [])
        self.assertGreater(sum(a[1] == "cancel" for a in got.values()), 5)

    def test_a_stopped_answer_ends_at_the_same_place_wherever_the_stop_finds_it(self):
        # (inside a window its last token is read, parked - for a line, for experts that move - it is not: the next turn may
        #  not see which.  Every turn here goes on behind all that was written)
        for how, env in (("stands", {}), ("woven", {"FAKE_WEAVE": "1"}), ("one GPU", {"FAKE_WEAVE": "1", "FAKE_ONE": "1"})):
            for n in (2, 4):
                with self.subTest(how, chats=n):
                    e, begun, rnd = Engine(self.exe, {**env, "FAKE_CHATS": str(n)}), threading.Barrier(n), random.Random(n)
                    after = [[rnd.randrange(1, 60) for _ in range(40)] for _ in range(n)]
                    want, ends = {}, []

                    def chat(i):
                        ids = [20 + i] + [30 + i] * 40
                        for t in range(40):
                            out, why, error = e.ask(i * 100 + t, ids, 400, "temperature=0", after[i][t])
                            self.assertIsNone(error)
                            self.assertGreater(len(out), 0)
                            ends.append(why)
                            want[i * 100 + t + 1] = len(ids) + len(out) - 1
                            ids = ids + out + [9 + i, 10 + t]
                            if t == 0:
                                begun.wait(WAIT)   # (each has a conversation of its own before one comes back)

                    raised = side_by_side([lambda i=i: chat(i) for i in range(n)], n)
                    self.ends_well(e, raised)
                    had = {int(r): int(a) for r, a in
                           re.findall(r"request (\d+) \(conversation \d+\): prompt \d+ tokens = (\d+) reused", "".join(e.err))}
                    self.assertGreater(ends.count("cancel"), 20)
                    off = [had[r] - w for r, w in sorted(want.items()) if r in had and had[r] != w]
                    self.assertEqual(off, [], f"{len(off)} of {sum(r in had for r in want)} next turns")

    def test_requests_read_while_others_write(self):
        """FAKE_WEAVE: a request that comes while others write is read between their windows (HY4_ROWS)."""
        def woven(e):
            return [int(x) for line in e.err for x in re.findall(r"(\d+) read between answers", line)]

        def followed(e):   # (follow-up turns read at the conversation of an answer that ended in the same run)
            return [int(x) for line in e.err for x in re.findall(r"\((\d+) where one ended", line)]

        def ones(e):       # (runs through one GPU's loop)
            return [int(x) for line in e.err for x in re.findall(r"(\d+) runs on one thread\)", line)]

        def tails(e):      # (woven reads of a later turn that went on from what its conversation held)
            return [m for line in e.err for m in re.findall(r"request (\d+) read between answers' windows \(conversation \d+, (\d+) reused", line)
                    if int(m[0]) % 10 > 0 and int(m[1]) > 0]
        # (later turns of 3 more tokens are too short to go between the windows: they park the others, as before.  An
        #  agent's next turn with a tool's result of 24 tokens goes on at its conversation while the others write)
        alone24, e, raised = self.run_chats(1, said=24)
        own, kept = 0, {0: 0, 1: 0}
        self.assertEqual((e.quit(), raised, e.strange), (0, [], []))
        for n, stops, said, one in ((2, None, 0, 0), (4, None, 0, 0), (2, self.stops, 0, 0), (8, self.stops, 0, 0),
                                    (2, None, 24, 0), (4, None, 24, 0), (8, self.stops, 24, 0),
                                    # (one GPU: the answers' rounds and the read's chunks on one thread, rd1_turn)
                                    (2, None, 0, 1), (4, self.stops, 0, 1), (2, None, 24, 1), (4, None, 24, 1),
                                    (8, self.stops, 24, 1)):
            with self.subTest(n=n, stops=bool(stops), said=said, one_gpu=bool(one)):
                got, e, raised = self.run_chats(n, {"FAKE_CHATS": str(n), "FAKE_WEAVE": "1", "FAKE_ONE": str(one)}, stops, said)
                self.ends_well(e, raised)
                ref = alone24 if said else self.alone
                self.assertEqual(self.wrong(got, stops, ref), [])
                if stops:   # (a stopped chat has no later turns)
                    self.assertGreater(sum(a[1] == "cancel" for a in got.values()), 5)
                else:
                    self.assertEqual(got.keys(), ref.keys())
                self.assertGreater(e.count("answers' windows"), 3)
                self.assertGreater(woven(e)[-1], 3)
                self.assertTrue(ones(e)[-1] > 3 if one else ones(e)[-1] == 0, ones(e))   # (the way under test ran)
                if said:   # (an agent's next turn, the agent_bench case: at its own conversation, only the new part read)
                    if not stops:   # (how many: the timing's - more at once, more in a new run.  Stopped chats leave few)
                        kept[one] += followed(e)[-1]
                    own += len(tails(e))
        for one, n in kept.items():   # (over the rows without stops: on a busy PC a single row may have none)
            with self.subTest("a next turn where an answer of the same run ended", one_gpu=bool(one)):
                self.assertGreater(n, 0)
        self.assertGreater(own, 40)   # (two GPUs: seen 86 to 113 of 149 later turns over its three rows)
        with self.subTest("HY4_READ_ORDER=arrival"):
            got, e, raised = self.run_chats(2, {"FAKE_WEAVE": "1", "HY4_READ_ORDER": "arrival"})
            self.ends_well(e, raised)
            self.assertEqual(self.wrong(got), [])
            self.assertEqual((e.count("answers' windows"), woven(e)[-1]), (0, 0))
        for one in ("0", "1"):
            with self.subTest("a read that leaves out a token is found", one_gpu=one):
                got, e, raised = self.run_chats(2, {"FAKE_WEAVE": "2", "FAKE_ONE": one})
                rc = e.quit() if e.p.poll() is None else e.p.returncode
                e.close()
                self.assertTrue(rc or raised or e.strange or self.wrong(got), "a read that left out a token went unseen")

    def test_faults_reach_the_chats_they_hit_and_no_other(self):
        for env in ({"FAKE_FAIL": "1"}, {"FAKE_FAIL": "2"}, {"FAKE_EARLY": "1"}, {"FAKE_EARLY": "3"}):
            with self.subTest(env):
                got, e, raised = self.run_chats(2, env)
                self.ends_well(e, raised)
                hit = {k[0] for k, a in got.items() if a[2]}
                self.assertGreater(len(hit), 0)
                self.assertLessEqual(len(hit), 2 * int(env.get("FAKE_EARLY", 1)))
                self.assertEqual([k for k in self.wrong(got) if k[0] not in hit], [])

    def test_no_memory_for_two_is_said_once_and_nobody_gets_an_error(self):
        for stops in (None, self.stops):
            with self.subTest(stops=bool(stops)):
                got, e, raised = self.run_chats(2, {"FAKE_NOPIN": "1"}, stops)
                self.ends_well(e, raised)
                self.assertEqual(self.wrong(got, stops), [])
                self.assertEqual([k for k, a in got.items() if a[2]], [])
                self.assertEqual(e.count("one request at a time from now on"), 1)
                self.assertEqual(e.count(", 2 at once"), 0)

    def test_no_memory_for_any_one_buffer_leaves_the_answer_that_is_written_whole(self):
        """The second request comes while the first answer is written, and from the n-th buffer on there is no memory, for every
        n (the windows', then the Rows' own): the first one goes on to its end, the second waits for it, both get theirs."""
        work = ([20] * 70, 400, "temperature=0.9 seed=3"), ([30, 31, 32], 20, "temperature=0")

        def two(env):
            # (the first answer writes at most 150 tokens before the second request is there)
            e, out = Engine(self.exe, {"FAKE_NOEND": "1", "FAKE_HOLD": "50", "FAKE_LINES": "2", **env}), {}

            def ask(rid):
                out[rid] = e.ask(rid, *work[rid - 1])
            first = threading.Thread(target=ask, args=(1,))
            first.start()
            while not e.wrote.get(1) and first.is_alive():
                time.sleep(.0005)
            began = e.wrote.get(1, 0)
            ask(2)
            first.join(WAIT)
            self.assertTrue(0 < began < 300, f"the second request came at token {began} of 400")
            rc = e.quit()
            return out, rc, e

        for rows, gpus in (("0", "2"), ("1", "2"), ("1", "1")):
            want, rc, e = two({"FAKE_ROWS": rows, "FAKE_GPUS": gpus})
            self.assertEqual((rc, e.count(", 2 at once") > 0), (0, True))
            asked = [int(x) for line in e.err for x in re.findall(r"buffers: (\d+) asked for", line)][0]
            self.assertEqual(asked, 20 if rows == "1" else 14)   # (2 windows of 3 and their 2 of the Engram, 2 Rows' 2, 2 Rows of 3)
            for n in range(1, asked + 1):
                with self.subTest(rows=rows, gpus=gpus, no_memory_from=n):
                    got, rc, e = two({"FAKE_ROWS": rows, "FAKE_GPUS": gpus, "FAKE_NOPIN": str(n)})
                    self.assertEqual((rc, e.strange, got), (0, [], want))
                    self.assertEqual([a[2] for a in got.values()], [None, None])
                    self.assertEqual(e.order, ["T 1", "DONE 1", "T 2", "DONE 2"])
                    self.assertEqual(e.count("one request at a time from now on"), 1)
                    self.assertEqual(e.count(", 2 at once"), 0)

    def test_a_request_that_waits_is_heard_of(self):
        e, out = Engine(self.exe, {"FAKE_NOEND": "1", "FAKE_HOLD": "50", "FAKE_LINES": "2"}), {}
        first = threading.Thread(target=lambda: out.update(a=e.ask(1, [20] * 5000, 3000, "temperature=0.9 seed=3")))
        first.start()
        while not e.wrote.get(1) and first.is_alive():
            time.sleep(.001)
        e.ask(2, [20, 21, 22], 20, "temperature=0", picture=True)   # (it waits until it is alone)
        first.join(WAIT)
        self.ends_well(e)
        self.assertGreater(e.waits[2], 1)
        self.assertEqual(e.waits[1], 0)

    GO_ON = "STOP 0"   # (a line that means nothing to the loop, no request has this number: FAKE_HOLD counts it)

    def beside_long_answers(self, one, asks, env=None, pictures=(), before=()):
        """Four conversations, two answers that write for long, one of them in the first conversation (a prompt only that one
        has the room for), no experts moved.  Then asks: (rid, ids, n, stop_after, what stderr says before it is sent).
        before: the requests that have to end before the long answers do, which stand until then (FAKE_HOLD)."""
        lines = 2 + len(asks) + sum(a[3] == 0 for a in asks) + 1
        e = Engine(self.exe, {"FAKE_CHATS": "4", "FAKE_WEAVE": "1", "FAKE_ONE": one, "FAKE_NOEND": "1", "HY4_CHATS_MOVE": "0",
                              "FAKE_HOLD": "40", "FAKE_LINES": str(lines), **(env or {})})
        out, threads = {}, []

        def until(there):
            end = time.monotonic() + WAIT
            while not there():
                self.assertLess(time.monotonic(), end)
                time.sleep(.0005)

        def ask(rid, ids, n, stop_after=None):
            threads.append(threading.Thread(target=lambda: out.update({rid: e.ask(rid, ids, n, "temperature=0", stop_after, rid in pictures)})))
            threads[-1].start()
            until(lambda: rid in e.sent)

        for rid, ids, n in ((1, self.LONG, 12000), (2, [30] * 40, 8000)):
            ask(rid, ids, n)
            until(lambda: e.wrote.get(rid))
        for rid, ids, n, stop_after, said in asks:
            until(lambda: not said or e.count(said))
            ask(rid, ids, n, stop_after)
        until(lambda: all(rid in e.ends for rid in before))
        e.say(self.GO_ON)
        for t in threads:
            t.join(WAIT)
        self.ends_well(e)
        self.assertEqual(e.ends, {rid: 1 for rid in out})   # (nobody is told twice)
        self.assertEqual({a[1:] for rid, a in out.items() if rid < 3}, {("length", None)})
        return e, out

    LONG = [20 + 7 * k % 250 for k in range(20000)]

    def test_a_stop_reaches_a_request_anywhere_in_the_line(self):
        """Two that only the first conversation has the room for wait for it: the second one's STOP is answered while the others
        write, the first one is read after them."""
        for one in "01":
            with self.subTest(one=one):
                e, out = self.beside_long_answers(one, ((3, [31] * 20000, 10, None, ""), (4, [32] * 20000, 10, 0, "")), before=(4,))
                self.assertEqual((out[4], len(out[3][0]), out[3][1:]), (([], "cancel", None), 10, ("length", None)))
                self.assertLess(e.order.index("DONE 4"), e.order.index("DONE 1"))

    def test_a_stop_is_answered_while_another_prompt_is_read(self):
        for one in "01":
            with self.subTest(one=one):
                e, out = self.beside_long_answers(one, ((3, [31] * 11900, 10, None, ""), (4, [32] * 40, 10, 0, "request 3 read between")),
                                                  before=(4,))
                self.assertEqual((out[4], len(out[3][0])), (([], "cancel", None), 10))
                self.assertIn(4, e.read_in[3])   # (before the end of that read)

    def test_one_behind_takes_what_those_ahead_cannot_use(self):
        """A short request behind one that waits for the first conversation: read and written while the others write, the tokens
        those it gets alone, and the one ahead has the first conversation as soon as that is free."""
        short = [33] * 40
        alone = self.fresh(short, env={"FAKE_NOEND": "1"})
        for one in "01":
            with self.subTest(one=one):
                e, out = self.beside_long_answers(one, ((3, [31] * 20000, 10, None, ""), (4, short, 30, None, "")), before=(4,))
                self.assertEqual((out[4], out[3][1:]), (alone, ("length", None)))
                self.assertLess(e.order.index("DONE 4"), e.order.index("DONE 1"))
                self.assertLess(e.order.index("DONE 1"), e.order.index("T 3"))
                self.assertEqual(e.count("request 3 (conversation 0)"), 1)
                # (its read refused: it stands behind the first one again, and is read with the others parked)
                e, out = self.beside_long_answers(one, ((3, [31] * 20000, 10, None, ""), (4, short, 30, None, "")), {"FAKE_WEAVE": "4"},
                                                  before=(4,))
                self.assertEqual((out[4], out[3][1:]), (alone, ("length", None)))
                self.assertLess(e.order.index("DONE 4"), e.order.index("DONE 1"))

    def runs(self, e):
        return int(re.search(r"^runs: (\d+)$", "".join(e.err), re.M)[1])

    def test_a_picture_that_waits_does_not_stop_the_others_at_every_line(self):
        """A request with a picture waits until nobody writes, those behind it wait for it: lines that come meanwhile leave the
        answers writing."""
        for one in "01":
            with self.subTest(one=one):
                more = [(4 + k, [40 + k] * 40, 5, None, "") for k in range(12)]
                e, out = self.beside_long_answers(one, [(3, [31] * 40, 10, None, ""), *more], pictures=(3,))
                self.assertEqual({a[1:] for a in out.values()}, {("length", None)})
                self.assertLess(e.order.index("DONE 3"), e.order.index("T 4"))
                self.assertLessEqual(self.runs(e), 4)   # (the two long ones, one alone at their start, those behind the picture)

    def test_one_behind_is_read_between_also_where_the_others_stood(self):
        """Experts move every 16 tokens, so the answers stand often.  One that only the first conversation has the room for waits,
        those behind it are read between the windows all the same."""
        for one in "01":
            with self.subTest(one=one):
                more = [(4 + k, [40 + k] * 3000, 5, None, "") for k in range(12)]
                e, out = self.beside_long_answers(one, [(3, [31] * 20000, 10, None, ""), *more], {"HY4_CHATS_MOVE": "1"},
                                                  before=range(4, 16))
                self.assertEqual({a[1:] for a in out.values()}, {("length", None)})
                between = [rid for rid in range(4, 16) if e.count(f"request {rid} read between")]
                self.assertEqual(between, list(range(4, 16)))

    def test_a_read_between_answers_says_how_far_it_is(self):
        """A line after each chunk, once each, up to the prompt but its last token; none after a STOP's end, none of a read
        that is refused (that one is read as before, with the lines of that)."""
        e = Engine(self.exe)
        e.ask(2, [21] * 641, 5, "temperature=0")
        self.ends_well(e)
        alone = e.read_to[2]
        for one in ("0", "1"):
            for weave, stop in (("1", False), ("1", True), ("4", False)):
                with self.subTest(one_gpu=one, weave=weave, stop=stop):
                    # (two requests, the STOP, GO_ON: 3 chunks of the 10 for each line, so the STOP comes in the read)
                    hold = {"FAKE_HOLD": "3", "FAKE_LINES": "4"} if stop else {"FAKE_HOLD": "50", "FAKE_LINES": "3"}
                    e = Engine(self.exe, {"FAKE_WEAVE": weave, "FAKE_ONE": one, "FAKE_READ_MS": "20", "FAKE_NOEND": "1",
                                          "HY4_CHATS_MOVE": "0", **hold})
                    first = threading.Thread(target=e.ask, args=(1, [20] * 50, 4000, "temperature=0"))
                    first.start()
                    while not e.wrote.get(1):
                        time.sleep(.001)
                    def stop_it():
                        while not e.read_to.get(2) and first.is_alive():
                            time.sleep(.001)
                        e.say("STOP 2")

                    if stop:
                        threading.Thread(target=stop_it, daemon=True).start()
                    out, why, error = e.ask(2, [21] * 641, 5, "temperature=0")
                    e.say(self.GO_ON)
                    first.join(WAIT)
                    self.ends_well(e)
                    got = e.read_to.get(2, [])
                    if stop:
                        self.assertEqual((out, why), ([], "cancel"))
                        self.assertTrue(0 < len(got) < 10, got)
                        self.assertEqual(got, [(64 * (k + 1), 641, 0) for k in range(len(got))])
                    elif weave == "1":
                        self.assertEqual((len(out), got), (5, [(64 * (k + 1), 641, 0) for k in range(10)]))
                    else:
                        self.assertEqual((len(out), got), (5, alone))

    def test_experts_move_after_a_read_not_in_it(self):
        """Experts that move inside answers, as by default: a point that falls into a read between the answers' windows parks
        nobody, the move comes after that read and before the next one.  Four long prompts in a row, 150 chunks each.  Also
        with a STOP in the first read, and with reads the engine refuses."""
        for one in "01":
            for weave, stop in (("1", False), ("1", True), ("4", False)):
                with self.subTest(one_gpu=one, weave=weave, stop=stop):
                    e = Engine(self.exe, {"FAKE_CHATS": "5", "FAKE_WEAVE": weave, "FAKE_ONE": one, "FAKE_NOEND": "1", "FAKE_READ_MS": "1",
                                          "FAKE_SAY_MOVES": "1",
                                          # (90,000 tokens are 30,000 windows or more: the first answer is there until its STOP)
                                          "FAKE_HOLD": "4000" if not stop else "2500", "FAKE_LINES": "10" if stop else "6"})
                    out = {}
                    ask = [threading.Thread(target=lambda a=a: out.update({a[0]: e.ask(*a, "temperature=0")[1:]}))
                           for a in [(1, [20] * 50, 90000)] + [(r, [19 + r] * 9601, 400) for r in range(2, 6)]]
                    ask[0].start()
                    while not e.wrote.get(1):
                        time.sleep(.0005)
                    for t in ask[1:]:
                        t.start()
                    if stop:
                        while sum(len(e.read_to.get(r, [])) for r in range(2, 6)) < 100:
                            time.sleep(.0005)
                        for r in range(2, 6):
                            e.say(f"STOP {r}")
                    for t in ask[1:]:
                        t.join(WAIT)
                    end = time.monotonic() + 10   # (the first answer writes on until the point put off is taken)
                    while time.monotonic() < end:
                        last = max((i for i, x in enumerate(list(e.events)) if x[:3] == "PP " and x != "PP 1"), default=0)
                        if "NOTE moved" in e.events[last:]:
                            break
                        time.sleep(.001)
                    e.say("STOP 1")
                    ask[0].join(WAIT)
                    self.ends_well(e)
                    self.assertEqual(out, {1: ("cancel", None), **{r: ("cancel" if stop else "length", None) for r in range(2, 6)}})
                    self.assertGreater(e.events.count("NOTE moved"), 0)
                    if weave == "4":
                        # (a point may fall between a read's line and its refusal: it is taken then, and moves go on)
                        self.assertIn("NOTE moved", e.events[last:])
                        continue
                    # (the reads in their order; after a STOP only the first one had begun)
                    reads = list(dict.fromkeys(x for x in e.events if x[:3] == "PP " and x != "PP 1"))
                    self.assertTrue(len(reads) == 4 or stop and reads, reads)
                    at = [[i for i, x in enumerate(e.events) if x == r] for r in reads]
                    for k, (r, i) in enumerate(zip(reads, at)):
                        read = e.events[i[0]:i[-1] + 1]
                        self.assertNotIn("NOTE moved", read)
                        stood = max((len(x.split()) for x in " ".join("P" if x == r else "t" for x in read).split("t")), default=0)
                        self.assertLess(stood, 20 if one == "0" else 3, "so many chunks in a row without a token")
                        self.assertIn("NOTE moved", e.events[i[-1]:at[k + 1][0] if k + 1 < len(at) else None])
                    self.assertEqual(sum(", 0 points put off by a read" in x for x in e.err), 0)
                    self.assertEqual(e.count(" points put off by a read"), 1)

    def test_the_server_does_not_give_up_a_long_read_between_answers(self):
        """serve/server.py ends a request it has heard nothing of for MAYA_REQUEST_QUIET_S.  A read of 3 s between the
        answers' windows with a limit of 1 s, and a request that waits behind it when no answer is written any more.
        The server's clock is the test's: 0.3 s for each chunk, and the next one only when both have heard of this one."""
        sys.path.insert(0, str(ROOT))
        import serve.server as srv

        class Clock:
            now, seen = 0.0, {}

            def __getattr__(self, name):
                return getattr(time, name)

            def monotonic(self):
                self.seen[threading.current_thread().name] = now = self.now
                return now

        clean = {k: v for k, v in os.environ.items() if not k.startswith(("HY4_", "MAYA_HY4_", "FAKE_"))}
        self.addCleanup(setattr, srv, "REQUEST_QUIET_S", srv.REQUEST_QUIET_S)
        self.addCleanup(setattr, srv, "time", time)
        srv.REQUEST_QUIET_S = 1.0
        for one in ("0", "1"):
            with self.subTest(one_gpu=one), tempfile.TemporaryDirectory() as d:
                log = Path(d) / "log"
                # (the answer stands until the three requests are there, the k-th chunk until k lines more have come)
                engine = srv.StrataEngine(self.exe, [], log=str(log), env={**clean, "FAKE_WEAVE": "1", "FAKE_ONE": one,
                                                                          "FAKE_READ_MS": "3", "FAKE_NOEND": "1",
                                                                          "FAKE_HOLD": "50", "FAKE_LINES": "3",
                                                                          "FAKE_STEP": "4", "HY4_CHATS_MOVE": "0"})
                got, far, began, heard, clock = {}, [], threading.Event(), {}, Clock()
                clock.seen = {}

                def ask(name, ids, n):
                    toks = []
                    try:
                        for t in engine.generate(ids, n, {"temperature": 0}, threading.Event()):
                            if t is None and name == "read" and engine.own_progress():
                                far.append(engine.own_progress()[:2])
                            if t is None:
                                heard[name] = clock.seen.get(name)   # (the time at which its last line came)
                            else:
                                toks.append(t)
                                began.set()
                        got[name] = len(toks)
                    except Exception as e:   # noqa: BLE001 - what the request ended with is the test's question
                        got[name] = repr(e)

                def until(state):
                    end = time.monotonic() + WAIT
                    while not state() and time.monotonic() < end:
                        time.sleep(.001)
                    return state()

                asked = [threading.Thread(target=ask, args=a, name=a[0]) for a in (
                    ("writes", [20] * 50, 2000), ("read", [21] * 641, 5), ("waits", [22] * 50, 5))]
                try:
                    srv.time = clock
                    asked[0].start()
                    self.assertTrue(began.wait(WAIT))
                    asked[1].start()
                    self.assertTrue(until(lambda: "read between answers' windows" in log.read_text(encoding="utf-8")))
                    asked[2].start()
                    self.assertTrue(until(lambda: "writes" in got))
                    for k in range(1, 11):
                        clock.now = now = .3 * k
                        engine.proc.stdin.write(self.GO_ON + "\n")
                        engine.proc.stdin.flush()
                        if k < 10:   # (with the tenth the read is through, and the one behind it has its turn)
                            self.assertTrue(until(lambda: heard.get("read") == now and heard.get("waits") == now),
                                            (k, heard, got))
                    for t in asked:
                        t.join(WAIT)
                finally:
                    srv.time = time
                    engine.close()
                    engine.log.close()
                self.assertEqual(got, {"writes": 2000, "read": 5, "waits": 5})
                self.assertEqual(sorted(set(far)), [(64 * (k + 1), 641) for k in range(10)])

    def test_an_answer_gets_the_room_it_asks_for(self):
        """The second conversation has 12,000 tokens: 2,000 and an answer of up to 11,000 go into the first one, if that is free
        and its chat is kept.  A client without a limit of its own (the context less the prompt and 8) goes where it fits."""
        some = random.Random(10)
        a, b = ([some.randrange(8, 300) for _ in range(n)] for n in (3000, 2000))
        for env, n, at in ((KEPT, 11000, 0), (KEPT, 9000, 1), (KEPT, 100000 - 8 - 2000, 1), ({}, 11000, 1)):
            with self.subTest(kept=bool(env), n=n):
                e = Engine(self.exe, env)
                e.ask(1, a, 5, "temperature=0")
                e.ask(2, b, n, "temperature=0", stop_after=3)
                self.ends_well(e)
                self.assertEqual(e.count(f"request 2 (conversation {at})"), 1)

    def test_experts_move_while_two_write(self):
        """At a point of either answer both stop, the experts move, both go on.  This engine's rows do not
        depend on where an expert is, so every answer is still the one alone.  HY4_CHATS_MOVE=0 or no points: none moves while two write."""
        moves = r"(\d+) moves at (\d+) points while two wrote"
        for env, stops in (({}, None), ({"HY4_CHATS_MOVE": "1"}, self.stops), ({"HY4_CHATS_MOVE": "0"}, None), ({"HY4_HOT_INSIDE": "0"}, None)):
            with self.subTest(env, stops=bool(stops)):
                got, e, raised = self.run_chats(2, env, stops)
                self.ends_well(e, raised)
                if "HY4_HOT_INSIDE" in env:   # (other points cut other windows: held against one at a time with the same ones)
                    alone, e1, raised = self.run_chats(1, env)
                    self.ends_well(e1, raised)
                    self.assertEqual([k for k in got if got[k] != alone[k]], [])
                else:
                    self.assertEqual(self.wrong(got, stops), [])
                said = re.findall(moves, "".join(e.err))
                on = "0" not in env.values()
                self.assertEqual(len(said), int(on))
                if on:
                    self.assertGreater(int(said[0][1]), 10)
                    self.assertGreaterEqual(int(said[0][0]), int(said[0][1]))

    # ---- kept conversations

    def fresh(self, ids, n=30, keys="temperature=0", env=None):
        e = Engine(self.exe, env)
        try:
            return e.ask(1, ids, n, keys)
        finally:
            e.close()

    def test_kept_conversations(self):
        """7 chats of 3 turns for room for two: every answer as from an engine that has read nothing before."""
        rnd = random.Random(4)
        some = lambda n: [rnd.randrange(8, 300) for _ in range(n)]
        start, turns, want = some(700), {}, {}
        for c in range(7):
            ids, keys = start + some(rnd.choice([600, 1500, 3000, 5000, 8000, 10500])), rnd.choice(["0", "0.9"])
            cut = rnd.random() < .3   # (a client that leaves most of the answer out when it comes back)
            for t in range(3):
                ids = ids + some(rnd.choice([5, 60, 400]))
                turns[c, t] = (ids, rnd.choice([3, 40, 120]), f"temperature={keys} seed={c * 100 + t + 1}")
                want[c, t] = self.fresh(*turns[c, t])
                ids = ids + (want[c, t][0][-2:] if cut else want[c, t][0])
        order = [(c, t) for t in range(3) for c in range(7)]

        def run(env, clients, stops=0.0):
            e, pick = Engine(self.exe, env), random.Random(5)
            stop = {k: pick.choice([0, 1, 2, 9]) for k in order if pick.random() < stops}
            done, wrong = {k: threading.Event() for k in order}, []

            def turn(i, k):
                try:
                    if k[1]:
                        done[k[0], k[1] - 1].wait(WAIT)
                    a = e.ask(1000 + i, *turns[k], stop_after=stop.get(k))
                    if (a[0] != want[k][0][:len(a[0])]) if k in stop else a != want[k]:
                        wrong.append((k, a[1:], len(a[0]), len(want[k][0])))
                finally:
                    done[k].set()

            if "FAKE_WEAVE" in env:   # (one read beside an answer for sure, that one stands until the request is there)
                first = threading.Thread(target=e.ask, args=(1, long, 200, "temperature=0"))
                first.start()
                while not e.wrote.get(1) and first.is_alive():
                    time.sleep(.001)
                e.ask(2, [21] * 50, 5, "temperature=0")
                first.join(WAIT)
            raised = side_by_side([lambda i=i, k=k: turn(i, k) for i, k in enumerate(order)], clients)
            self.ends_well(e, raised)
            self.assertEqual(wrong, [])
            return sum(e.read()), e

        long = next(x for x in ([i] * 50 for i in range(20, 60)) if len(self.fresh(x, 200, "temperature=0")[0]) == 200)
        unkept, _ = run({}, 1)
        kept, e = run(KEPT, 1)
        self.assertLess(kept, unkept * 2 // 3)
        more = [("three clients", {}, 0), ("stops", {}, .4), ("stops while it saves", {"FAKE_SAVE_US": "20000"}, .5),
                ("every third load stops half way", {"FAKE_LOADFAIL": "3"}, 0), ("room for 2", {"MAYA_HY4_SLOT_CAP": "2"}, 0)]
        # (HY4_READ_ORDER=woven: a turn that goes on in its conversation is read between the others' windows, one that needs
        #  a conversation copied parks them - the fake ends at a copy while two write)
        for one in ("0", "1"):
            w = {"FAKE_WEAVE": "1", "FAKE_ONE": one, "FAKE_HOLD": "50", "FAKE_LINES": "2"}
            more += [(f"woven, one GPU {one}", w, 0), (f"woven, 4 at once, one GPU {one}", {**w, "FAKE_CHATS": "4"}, 0),
                     (f"woven, stops, one GPU {one}", w, .4), (f"refused, one GPU {one}", {**w, "FAKE_WEAVE": "4"}, 0)]
        for name, env, stops in more:
            with self.subTest(name):
                _, e = run({**KEPT, **env}, int(env.get("FAKE_CHATS", 3)), stops)
                between = e.count("read between answers' windows")
                self.assertTrue(between > 0 if "FAKE_WEAVE" in env else between == 0, between)
                if "FAKE_LOADFAIL" in env:
                    self.assertEqual(e.count(" 0 failed"), 0)
        with self.subTest("a folder, and a new start that takes them back"), tempfile.TemporaryDirectory() as d:
            run({**KEPT, "MAYA_HY4_SLOT_DIR": d, "MAYA_HY4_SLOT_CAP": "2"}, 3)
            self.assertGreater(len(os.listdir(d)), 0)
            run({**KEPT, "MAYA_HY4_SLOT_DIR": d}, 3)

    def test_kept_conversations_while_another_writes(self):
        """HY4_READ_ORDER=woven with kept conversations, one turn at a time beside a long answer in the other conversation: a
        turn that continues what its conversation holds, but a kept one has more of it, parks (the kept one taken back), the
        turns after it go on in place, with and without the answer before.  Refused reads (FAKE_WEAVE=4) leave the books as
        they were: the same turns are read behind the same tokens, and nothing more is set aside."""
        rnd = random.Random(31)
        some = lambda n: [rnd.randrange(8, 300) for _ in range(n)]
        whole = {"FAKE_NOEND": "1"}                                    # (answers of all the tokens asked for)
        alone = lambda ids, n=30: self.fresh(ids, n, env=whole)
        p, x, greedy = some(1500), some(2000), "temperature=0"
        s = p + alone(p)[0] + some(600)
        w = x + alone(x)[0] + some(40)
        rs, rw = alone(s), alone(w, 8000)
        turns = [(s + rs[0] + some(40), len(s + rs[0]) - 1)]          # (its tokens, those that are there already)
        for part in (None, 2, None):                                  # (2: the client sends two tokens of the answer back)
            ids = turns[-1][0]
            got = alone(ids)[0]
            there = len(ids) + (2 if part else len(got) - 1)
            turns.append((ids + got[:part] + some(40), there))
        # (an answer's last token was not read, so it is not there, but where it was a draft that was kept)
        want = [alone(t) for t, _ in turns]
        for weave, one in (("1", "0"), ("1", "1"), ("4", "0"), ("4", "1")):
            with self.subTest(refused=weave == "4", one_gpu=one):
                # (10 lines up to its STOP, of 100 windows each: 8,000 tokens need 2,667)
                e, out = Engine(self.exe, {**KEPT, **whole, "FAKE_WEAVE": weave, "FAKE_ONE": one, "FAKE_HOLD": "100",
                                           "FAKE_LINES": "10"}), {}
                e.ask(1, p, 30, greedy)
                e.ask(2, s, 30, greedy)
                e.ask(3, x, 30, greedy)
                e.ask(4, p[:1400], 1, greedy)                         # (s set aside, its conversation holds these 1,400)
                long = threading.Thread(target=lambda: out.update(w=e.ask(5, w, 8000, greedy)))
                long.start()
                while 5 not in e.waits:                               # (sent: the loop takes it before the turns)
                    time.sleep(.001)
                got = [e.ask(10 + i, t, 30, greedy) for i, (t, _) in enumerate(turns)]
                self.assertTrue(long.is_alive(), "the long answer ended before the turns")
                e.say("STOP 5")
                long.join(WAIT)
                self.ends_well(e)
                self.assertEqual(got, want)
                self.assertEqual(out["w"][0], rw[0][:len(out["w"][0])])
                # (the log is whole only now.  Only s was set aside, for request 4, and taken back, by turn 10)
                at = [[i for i, line in enumerate(e.err) if text in line] for text in
                      ("hy4 slots: saved", "request 4 (conversation 0)", "took back", "request 10 (conversation 0)")]
                self.assertEqual([len(x) for x in at], [1, 1, 1, 1], at)
                self.assertEqual(at, sorted(at))
                asked = [e.count(f"request {10 + i} read between answers' windows") for i in range(4)]
                self.assertEqual(asked, [0, 1, 1, 1])
                self.assertEqual(e.count("not read between the answers' windows"), 3 if weave == "4" else 0)
                for i, (t, there) in enumerate(turns):
                    line = [x for x in e.err if f"request {10 + i} (conversation 0): prompt {len(t)} tokens = " in x]
                    self.assertEqual(len(line), 1)
                    self.assertIn(int(line[0].split(" = ")[1].split()[0]), (there,) if i == 2 else (there, there + 1), line)

    def test_a_request_of_no_chat_takes_the_older_place(self):
        """A short request that shares its first 100 tokens with a chat: they count as none, so it takes the conversation that
        ran longest ago, the one of that chat or the other one, however long the chat is."""
        some = random.Random(12)
        long, b, c = ([some.randrange(8, 300) for _ in range(n)] for n in (2900, 30, 50))
        for env, n, at in ((KEPT, 900, 0), (KEPT, 2900, 0), ({}, 2900, 0), (KEPT, 900, 1), (KEPT, 2900, 1), ({}, 2900, 1)):
            with self.subTest(kept=bool(env), n=n, at=at):
                a = long[:n]
                e = Engine(self.exe, env)
                ra = e.ask(1, a, 5, "temperature=0")
                e.ask(2, b, 5, "temperature=0")
                if at:   # (its next turn: now the other one is the older)
                    e.ask(4, a + ra[0] + [11, 12], 5, "temperature=0")
                e.ask(3, a[:100] + c, 5, "temperature=0")
                self.ends_well(e)
                self.assertEqual(e.count("request 1 (conversation 0)"), 1)
                self.assertEqual(e.count("request 2 (conversation 1)"), 1)
                self.assertEqual(e.count(f"request 3 (conversation {at})"), 1)

    def test_a_read_that_was_stopped_counts_as_a_turn(self):
        """A chat ends, another one is stopped while its prompt is read in the next place: a third one takes the place of the
        first chat, the one stopped was used last.  Read with the engine to itself, and between the windows of an answer."""
        a, b, c, w = [20] * 900, [21] * 6401, [22] * 50, [23] * 50
        for one, beside in (("0", False), ("0", True), ("1", True)):
            with self.subTest(one_gpu=one, beside=beside):
                e = Engine(self.exe, {"FAKE_CHATS": "3" if beside else "2", "FAKE_WEAVE": "1", "FAKE_ONE": one, "FAKE_READ_MS": "20",
                                      "FAKE_ALONE_MS": "20", "FAKE_NOEND": "1", "HY4_CHATS_MOVE": "0",
                                      # (the writer is there until its STOP, the read of 101 chunks stands at 40 or 60 until its own)
                                      "FAKE_HOLD": "20", "FAKE_LINES": "5"})
                e.ask(1, a, 5, "temperature=0")
                writer = threading.Thread(target=e.ask, args=(4, w, 11000, "temperature=0"))
                if beside:
                    writer.start()
                    while not e.wrote.get(4):
                        time.sleep(.001)
                got = {}
                reader = threading.Thread(target=lambda: got.update(b=e.ask(2, b, 5, "temperature=0")))
                reader.start()
                while not e.read_to.get(2):
                    time.sleep(.001)
                e.say("STOP 2")
                reader.join(WAIT)
                if beside:
                    e.say("STOP 4")
                    writer.join(WAIT)
                e.ask(3, c, 5, "temperature=0")
                self.ends_well(e)
                self.assertEqual(got["b"][:2], ([], "cancel"))
                self.assertLess(e.read_to[2][-1][0], 6400)
                self.assertEqual(e.count("request 2 read between answers' windows (conversation 2"), beside)
                self.assertEqual(e.count("request 3 (conversation 0)"), 1)

    def test_a_stopped_read_with_pictures_counts_as_a_turn(self):
        """Of two chats the older one's place is taken for a prompt with pictures, stopped while it is read: the next request
        takes the place of the other chat."""
        e = Engine(self.exe, {"FAKE_ALONE_MS": "20", "FAKE_NOEND": "1"})
        e.ask(1, [20] * 900, 5, "temperature=0")
        e.ask(2, [21] * 900, 5, "temperature=0")
        got = {}
        reader = threading.Thread(target=lambda: got.update(p=e.ask(3, [22] * 6401, 5, "temperature=0", picture=True)))
        reader.start()
        while not e.read_to.get(3):
            time.sleep(.001)
        e.say("STOP 3")
        reader.join(WAIT)
        e.ask(4, [23] * 50, 5, "temperature=0")
        self.ends_well(e)
        self.assertEqual(got["p"][:2], ([], "cancel"))
        self.assertLess(e.read_to[3][-1][0], 6400)
        for rid, place in ((1, 0), (2, 1), (4, 1)):   # (pictures: always the first place, a read that is stopped says none)
            self.assertEqual(e.count(f"request {rid} (conversation {place})"), 1)

    def test_a_read_refused_is_no_turn(self):
        """Of two chats the older one's place is taken for a read between the windows, and the engine refuses that read: the
        request takes the same place again, not that of the newer chat."""
        for one in "01":
            with self.subTest(one_gpu=one):
                e = Engine(self.exe, {"FAKE_CHATS": "3", "FAKE_WEAVE": "4", "FAKE_ONE": one, "FAKE_NOEND": "1", "HY4_CHATS_MOVE": "0",
                                      "FAKE_HOLD": "50", "FAKE_LINES": "5"})   # (the writer is there until its STOP)
                e.ask(1, [20] * 900, 5, "temperature=0")
                e.ask(2, [21] * 900, 5, "temperature=0")
                writer = threading.Thread(target=e.ask, args=(4, [23] * 50, 11000, "temperature=0"))
                writer.start()
                while not e.wrote.get(4):
                    time.sleep(.001)
                e.ask(3, [22] * 641, 5, "temperature=0")
                e.say("STOP 4")
                writer.join(WAIT)
                self.ends_well(e)
                self.assertEqual(e.count("request 3: not read between the answers' windows"), 1)
                self.assertEqual(e.count("request 3 (conversation 0)"), 1)

    def test_a_chat_that_fits_into_the_first_place_only_is_given_up_last(self):
        """The second conversation has 12,000 tokens, the chat 13,000: what shares 2,000 of it or nothing takes the other one,
        though that ran later.  What the second has no room for takes the first, and the chat's own next turn goes on there."""
        some = random.Random(14)
        a, b, c = ([some.randrange(8, 300) for _ in range(n)] for n in (13000, 30, 12500))
        for env in ({}, KEPT):
            for what, ids, at, there in (("another chat", c[:50], 1, 0), ("the same start", a[:2000] + c[:50], 1, 0),
                                         ("a long one", c, 0, 0), ("its next turn", None, 0, 13000)):
                with self.subTest(what, kept=bool(env)):
                    e = Engine(self.exe, {"FAKE_NOEND": "1", **env})
                    ra = e.ask(1, a, 5, "temperature=0")
                    e.ask(2, b, 5, "temperature=0")
                    e.ask(3, ids or a + ra[0] + [11, 12], 5, "temperature=0")
                    self.ends_well(e)
                    for rid, place in ((1, 0), (2, 1), (3, at)):
                        self.assertEqual(e.count(f"request {rid} (conversation {place})"), 1)
                    reused = e.read_to[3][-1][2]
                    self.assertTrue(reused >= there if there else reused == 0, reused)
        # its next turn counts: 12,000 less a quarter, so from 9,000 on, and in the first place alone
        for n, first, at in ((8900, True, 0), (9100, True, 1), (9100, False, 1)):
            with self.subTest(n=n, first=first):
                e = Engine(self.exe, {"FAKE_NOEND": "1"})
                one, two = (a[:n], b) if first else (b, a[:n])
                r1 = e.ask(1, one, 5, "temperature=0")
                e.ask(2, two, 5, "temperature=0")
                if not first:   # (the later place is the older one then)
                    e.ask(4, one + r1[0] + [11, 12], 5, "temperature=0")
                e.ask(3, c[:50], 5, "temperature=0")
                self.ends_well(e)
                self.assertEqual(e.count("request 1 (conversation 0)"), 1)
                self.assertEqual(e.count("request 2 (conversation 1)"), 1)
                self.assertEqual(e.count(f"request 3 (conversation {at})"), 1)

    def test_no_chat_is_large_where_all_places_are_equal(self):
        """Later conversations as long as the first one: its chat goes by age like the others, however long it is."""
        for later, at in ((100000, 0), (99999, 1)):
            with self.subTest(later=later):
                e = Engine(self.exe, {"FAKE_NOEND": "1", "FAKE_LATER": str(later)})
                e.ask(1, [20] * 92500, 5, "temperature=0")
                e.ask(2, [21] * 50, 5, "temperature=0")
                e.ask(3, [22] * 50, 5, "temperature=0")
                self.ends_well(e)
                for rid, place in ((1, 0), (2, 1), (3, at)):
                    self.assertEqual(e.count(f"request {rid} (conversation {place})"), 1)

    def test_a_chat_outgrows_the_second_conversation(self):
        """It changes over to the first one and reads its new tokens only, with half of its last answer sent back too."""
        rnd = random.Random(8)
        some = lambda n: [rnd.randrange(8, 300) for _ in range(n)]
        for part in (1, 2):
            with self.subTest(part=part):
                e = Engine(self.exe, {**KEPT, "FAKE_SAVE_US": "1000"})
                a, b = some(11000), some(9000)
                ra, rb = e.ask(1, a, 30, "temperature=0"), e.ask(2, b, 30, "temperature=0")
                b2 = b + rb[0][:len(rb[0]) // part] + some(3500)
                rb2 = e.ask(3, b2, 30, "temperature=0")
                a2 = a + ra[0] + some(50)
                ra2 = e.ask(4, a2, 30, "temperature=0")
                self.ends_well(e)
                self.assertEqual([ra, rb, rb2, ra2], [self.fresh(x) for x in (a, b, b2, a2)])
                self.assertLess(max(e.read()[2:]), 3600)
                self.assertEqual(e.count("for the other conversation"), 1)

    def test_a_chat_comes_back_while_it_is_set_aside(self):
        rnd = random.Random(9)
        some = lambda n: [rnd.randrange(8, 300) for _ in range(n)]
        for stop in (None, 0):   # (0: the third chat's STOP falls into that save)
            with self.subTest(stop=stop):
                e, out = Engine(self.exe, {**KEPT, "FAKE_SAVE_US": "300000"}), {}
                a, b, c = some(3000), some(3000), some(3000)
                ra, rb = e.ask(1, a, 30, "temperature=0"), e.ask(2, b, 30, "temperature=0")
                a2, b2 = a + ra[0] + some(40), b + rb[0] + some(40)
                third = threading.Thread(target=lambda: out.update(c=e.ask(3, c, 30, "temperature=0", stop)))
                third.start()
                third.join(.1)
                ra2 = e.ask(4, a2, 30, "temperature=0")
                third.join(WAIT)
                rb2 = e.ask(5, b2, 30, "temperature=0")
                self.ends_well(e)
                self.assertEqual([ra2, rb2], [self.fresh(a2), self.fresh(b2)])
                rc = self.fresh(c)
                self.assertEqual(out["c"] if stop is None else out["c"][0], rc if stop is None else rc[0][:len(out["c"][0])])
                self.assertLess(sorted(e.read()[2:])[-2], 80)


class Switches(unittest.TestCase):
    def test_the_tests_switches_are_read_behind_their_argument_only(self):
        for name in ("HY4_CHATS_BREAK", "HY4_CHATS_HASH"):
            for f in sorted((ROOT / "src/hy4").iterdir()):
                if f.name == "hy4_chats_test.inc":   # (--chats-test's own driver)
                    continue
                text = f.read_text(encoding="utf-8")
                reads = re.findall(r'(\S+ ?\S*)getenv\("' + name + '"', text)
                behind = re.findall(r'chats_test_env\((?:o\.chats_tests|true), std::getenv\("' + name + '"', text)
                self.assertEqual(len(reads), len(behind), f"{f.name} reads {name} in any start")
        main = (ROOT / "src/hy4/hy4_main.cpp").read_text(encoding="utf-8")
        # (and nothing but these two arguments asks for them)
        self.assertEqual(re.findall(r'a == "([^"]+)"\)[^;]*chats_tests = true', main), ["--chats-test", "--chats-fault"])


if __name__ == "__main__":
    unittest.main()
