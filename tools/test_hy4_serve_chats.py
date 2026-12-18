"""maya-hy4 --serve --parallel 2: the server loop (src/hy4/hy4_serve_chats.inc) around a made-up engine, no GPU, no model.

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
        self.lock, self.ready = threading.Lock(), threading.Event()
        self.readers = [threading.Thread(target=f, daemon=True) for f in (self._out, self._err)]
        for t in self.readers:
            t.start()
        if not self.ready.wait(WAIT):
            raise AssertionError("no READY")

    def _out(self):
        for line in self.p.stdout:
            f = line.split()
            if f[0] == "READY" and f[-1] == f"multi={self.n}":
                self.ready.set()
            elif f[0] in ("T", "PP", "DONE", "ERR") and len(f) > 1 and f[1].isdigit() and int(f[1]) in self.lines:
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
        subprocess.run(["c++", "-std=c++20", "-O1", "-g", "-Wall", "-Wno-unused-function", "-pthread",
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
    def run_chats(cls, clients, env=None, stops=None):
        """Every chat with its turns: {(chat, turn): answer}, the engine (still up), what went wrong on this side."""
        e, out, stops = Engine(cls.exe, env), {}, stops or {}

        def chat(i):
            c = cls.chats[i]
            ids = c["ids"]
            for t in range(c["turns"]):
                a = e.ask(i * 10 + t, ids, c["n"], c["keys"], stops.get(i) if t == 0 else None, c["picture"])
                out[i, t] = a
                if a[1] == "GONE" or (t == 0 and i in stops):
                    return
                ids = ids + a[0] + [11, 12, 13 + t]

        raised = side_by_side([lambda i=i: chat(i) for i in range(len(cls.chats))], clients)
        return out, e, raised

    def wrong(self, got, stops=None):
        """The answers that are not those alone (a stopped one: not the beginning of it)."""
        stops = stops or {}
        return [k for k, a in got.items()
                if (a[0] != self.alone[k][0][:len(a[0])] if k[0] in stops and k[1] == 0 else a != self.alone[k])]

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
                self.assertGreater(e.count(f", {n} at once"), 0)   # (all of them did write together)

    def test_an_engine_that_mixes_them_up_is_found(self):
        got, e, _ = self.run_chats(2, {"FAKE_MIXED": "1"})
        e.close()
        self.assertGreater(len(self.wrong(got)), 5)

    def test_stops(self):
        got, e, raised = self.run_chats(2, stops=self.stops)
        self.ends_well(e, raised)
        self.assertEqual(self.wrong(got, self.stops), [])
        self.assertGreater(sum(a[1] == "cancel" for a in got.values()), 5)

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

    def test_a_request_that_waits_is_heard_of(self):
        e, out = Engine(self.exe), {}
        first = threading.Thread(target=lambda: out.update(a=e.ask(1, [20] * 5000, 3000, "temperature=0.9 seed=3")))
        first.start()
        while not e.lines.get(1):
            time.sleep(.001)
        e.ask(2, [20, 21, 22], 20, "temperature=0", picture=True)   # (it waits until it is alone)
        first.join(WAIT)
        self.ends_well(e)
        self.assertGreater(e.waits[2], 1)
        self.assertEqual(e.waits[1], 0)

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

    def fresh(self, ids, n=30, keys="temperature=0"):
        e = Engine(self.exe)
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

            raised = side_by_side([lambda i=i, k=k: turn(i, k) for i, k in enumerate(order)], clients)
            self.ends_well(e, raised)
            self.assertEqual(wrong, [])
            return sum(e.read()), e

        unkept, _ = run({}, 1)
        kept, e = run(KEPT, 1)
        self.assertLess(kept, unkept * 2 // 3)
        more = [("three clients", {}, 0), ("stops", {}, .4), ("stops while it saves", {"FAKE_SAVE_US": "20000"}, .5),
                ("every third load stops half way", {"FAKE_LOADFAIL": "3"}, 0), ("room for 2", {"MAYA_HY4_SLOT_CAP": "2"}, 0)]
        for name, env, stops in more:
            with self.subTest(name):
                _, e = run({**KEPT, **env}, 3, stops)
                if "FAKE_LOADFAIL" in env:
                    self.assertEqual(e.count(" 0 failed"), 0)
        with self.subTest("a folder, and a new start that takes them back"), tempfile.TemporaryDirectory() as d:
            run({**KEPT, "MAYA_HY4_SLOT_DIR": d, "MAYA_HY4_SLOT_CAP": "2"}, 3)
            self.assertGreater(len(os.listdir(d)), 0)
            run({**KEPT, "MAYA_HY4_SLOT_DIR": d}, 3)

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
