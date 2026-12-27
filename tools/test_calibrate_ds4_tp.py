"""Tests for tools/calibrate_ds4_tp.py without a GPU: stand-in engines whose decode and prompt speeds are functions of the
--tp and --cpu-threads they were started with (each setting an engine start of its own, as strata-ds4's are).

    python -m unittest tools.test_calibrate_ds4_tp
"""
from __future__ import annotations

import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import calibrate_ds4_tp as C4  # noqa: E402

C4.usable_cpus = lambda: 88   # (a host with more CPUs than the 44 threads below: the lane leaves some free)

NINE = [24.0] + [16.0] * 8               # a 24 GB GPU and eight 16 GB ones, in the engine's order


class LayoutTests(unittest.TestCase):
    def test_layout_caches_are_copied_not_shared(self):
        with tempfile.TemporaryDirectory() as td:
            pack = Path(td)
            for key, filename in (("MAYA_DS4_LATE_FILE", "vram-late.txt"), ("DS4_LANE_CAL", "lane-times.txt"),
                                  ("MAYA_DS4_LT_STORE", "lt-picks.txt")):
                (pack / filename).write_text("old")
                with tempfile.TemporaryDirectory() as dst:
                    env = C4.layout_env({}, ["--pack", str(pack)], Path(dst))
                    self.assertEqual(Path(env[key]).read_text(), "old")
                    Path(env[key]).write_text("new")
                    self.assertEqual((pack / filename).read_text(), "old")
            off = {"DS4_LANE_CAL": "none", "MAYA_DS4_LT_STORE": "", "MAYA_DS4_LATE_FILE": "none"}
            env = C4.layout_env(off, [], pack)
            self.assertTrue(off.items() <= env.items())

    def test_layout_timings(self):
        lines = [
            "ds4 layout link 1: 6.200 GB/s H2D, 12345 bytes each way in 36.00 us",
            "GPU per window (DS4_PROF): 55.50 ms (5.23 rows: 10.62 ms a row) - between layers 0.38, "
            "attention 22.10, routing + shared expert 7.15, experts gate/up 0.10, "
            "waiting for the CPU lane 0.01, down + post 25.87; 31 windows, 5.23 rows a window"]
        diag = C4.layout_timings(lines)
        self.assertEqual(diag["experts_wait_post_ms"], 25.98)
        self.assertEqual(diag["attention_ms"], 22.1)
        self.assertEqual(diag["routing_shared_ms"], 7.15)
        self.assertEqual(diag["links"], [dict(visible=1, h2d_gbs=6.2, row_bytes=12345, row_rtt_us=36.0)])
        self.assertEqual(C4.layout_timings([]), {})

    def test_no_pair_no_benchmark(self):
        for apu, cards in [(None, [0, 1]), (2, [])]:
            self.assertEqual(C4.layout_search(apu, cards, self.fail), (None, []))

    def test_measured_helper_uses_visible_order_and_measured_split(self):
        def measure(ids, env):
            if "DS4_HELPER_RATES" in env:
                self.assertEqual(ids, [7, 3, 5])
                self.assertEqual(env["DS4_HELPER_RATES"], "80.0,60.0")
                return (90, 550, 840)
            if "DS4_HELPER" in env:
                self.assertEqual(ids[-1], 5)
                self.assertEqual(int(env["DS4_HELPER"]), len(ids) - 1)
                self.assertEqual(env["DS4_HELPER_GB"], "auto")
                return (80 if ids[0] == 7 else 60, 500, 810)
            return (40, 300, 550)
        winner, rows = C4.layout_search(5, [3, 7], measure, say=lambda _: None)
        self.assertEqual(winner["gpu"], [7, 3, 5])
        self.assertEqual(rows[-1], winner)
        self.assertEqual(rows[-2], rows[0])
        self.assertTrue(any(x["kind"] == "split" for x in rows))

    def test_unconfirmed_slow_link_missing_rates_and_oom_keep_baseline(self):
        for second in [(0, 500, 800), (45, 298, 800), (39, 500, 800), (41, 310, 555), (52, 390)]:
            h = iter([(70, 430, 560), second])

            def measure(ids, env):
                if "DS4_HELPER" in env:
                    return next(h)
                if len(ids) == 2:
                    raise RuntimeError("out of room")
                return (40, 300, 550)
            best, _ = C4.layout_search(2, [0], measure, say=lambda _: None)
            self.assertEqual(best["gpu"], [2])
            self.assertEqual(best["env"], {})

    def test_split_or_discrete_can_win(self):
        for chosen in ([1], [1, 4]):
            def measure(ids, env):
                if not env and ids == chosen:
                    return (50, 340, 570)
                return (40, 300, 550)
            best, _ = C4.layout_search(4, [1], measure, say=lambda _: None)
            self.assertEqual(best["gpu"], chosen)
            self.assertEqual(best["env"], {})


class FakeEngine:
    """Started with cfg["args"]: decode tok/s = speed(tp, threads), a long prompt's read tok/s = read(tp)."""

    def __init__(self, cfg, speed, read, cpu_experts=100, threads=44, vram=NINE):
        a = cfg["args"]
        self.tp = int(C4.arg(a, "--tp") or 2)   # (the engine's default)
        w = C4.arg(a, "--cpu-threads")
        self.threads = int(w) if w else threads
        self.args = list(a)
        self.speed, self.read = speed, read
        self.info = {"cpu_threads": self.threads, "cpu_experts": cpu_experts}
        # Model the existing VRAM protocol too: requested TP is not engine telemetry.
        self.vram = []
        i = 0
        while i < len(vram):
            j = i + 1
            while j < len(vram) and j - i < self.tp and (self.tp == len(vram) or vram[j] == vram[i]):
                j += 1
            width = self.tp if j - i == self.tp else 1
            self.vram.extend({"dev": dev, "tp_n": width} for dev in range(i, j))
            i = j
        self.last = {}

    def generate(self, ids, max_new, sampling, cancel):
        if max_new == 1:                              # (the long prompt: its reading)
            self.last = {"prompt_tokens": len(ids), "prompt_ms": len(ids) / self.read(self.tp) * 1000.0, "reused": 0,
                         "decode_ms": 0.0}
        else:
            self.last = {"prompt_tokens": len(ids), "prompt_ms": 1.0, "reused": 0,
                         "decode_ms": max_new / self.speed(self.tp, self.threads) * 1000.0}
        for i in range(max_new):
            yield i


class Run:
    """measure() over FakeEngines: the starts it made, and its result."""

    def __init__(self, speed, read=lambda tp: 900.0, vram=NINE, args=None, fail=lambda tp, n: False, **kw):
        self.starts = []

        def start(cfg):
            tp = int(C4.arg(cfg["args"], "--tp") or 2)
            if fail(tp, sum(s[0] == tp for s in self.starts)):    # (n: that --tp's starts so far)
                raise RuntimeError("the engine exited before it was ready")
            e = FakeEngine(cfg, speed, read, vram=vram, **kw)
            self.starts.append((e.tp, C4.arg(cfg["args"], "--cpu-threads")))
            return e
        cfg = {"args": args or ["--pack", "/m/maya-ds4", "--max-context", "65536", "--tp", "2"]}
        self.res = C4.measure(cfg, vram, [[1, 2, 3]] * 12, [0] * 16000, start, say=lambda *a: None)


# decode as measured on 9 GPUs at 2.9 bits (36c7c091), and the long prompt's reading
DECODE = {1: 80.0, 2: 103.0, 4: 139.0, 8: 151.0, 9: 120.0}
READ = {1: 950.0, 2: 908.0, 4: 760.0, 8: 607.0, 9: 500.0}


class Candidates(unittest.TestCase):
    def test_tp(self):
        self.assertEqual(C4.tp_candidates(NINE), [2, 4, 8, 9])
        self.assertEqual(C4.tp_candidates([16.0, 16.0]), [2, 1])   # (#502: the layer split measured too, last)
        self.assertEqual(C4.tp_candidates([24.0]), [])
        self.assertEqual(C4.tp_candidates([24.0, 16.0]), [1, 2])   # (no two alike: each alone, or one group)
        self.assertEqual(C4.tp_candidates([16.0] * 3), [2, 3, 1])
        self.assertEqual(C4.tp_candidates([24.0] * 4), [2, 4, 1])
        self.assertEqual(C4.tp_candidates([16.0] * 6), [2, 4, 6])
        self.assertEqual(C4.tp_candidates([24.0, 24.0] + [16.0] * 4), [2, 4, 6])

    def test_threads(self):
        self.assertEqual(C4.thread_candidates(44), [33, 22])
        self.assertEqual(C4.thread_candidates(3), [2])
        self.assertEqual(C4.thread_candidates(2), [])
        # a lane that takes every CPU (#433): 2 and 4 fewer first
        self.assertEqual(C4.thread_candidates(32, every_cpu=True), [30, 28, 24, 16])
        self.assertEqual(C4.thread_candidates(4, every_cpu=True), [3, 2])

    def test_apply(self):
        a = ["--pack", "/p", "--tp", "2"]
        self.assertEqual(C4.apply(a, {"--tp": 8, "--cpu-threads": None}), ["--pack", "/p", "--tp", "8"])
        self.assertEqual(C4.apply(a, {"--tp": 8, "--cpu-threads": 33}), ["--pack", "/p", "--tp", "8", "--cpu-threads",
                                                                          "33"])
        b = ["--pack", "/p", "--tp", "4", "--cpu-threads", "20"]
        self.assertEqual(C4.apply(b, {"--tp": 8, "--cpu-threads": None}), ["--pack", "/p", "--tp", "8"])
        self.assertEqual(C4.apply(b, {"--tp": 8, "--cpu-threads": None}, keep=("--tp",)),
                         ["--pack", "/p", "--tp", "4"])
        self.assertEqual(a, ["--pack", "/p", "--tp", "2"])   # (a copy)


class Measure(unittest.TestCase):
    def test_fastest_decode_whose_prompts_still_read(self):
        r = Run(lambda tp, w: DECODE[tp], lambda tp: READ[tp])
        self.assertEqual(r.res["args"], {"--tp": 8, "--cpu-threads": None})
        self.assertEqual([s[0] for s in r.starts[:4]], [2, 4, 8, 9])   # (the config's own first)
        self.assertEqual(r.starts[4:], [(8, "33")])   # (33 threads no faster: a half is not tried)
        rep = r.res["report"]
        self.assertEqual((rep["tok_s"], rep["own_tok_s"], rep["prompt_tok_s"]), (151.0, 103.0, 607))

    def test_too_slow_a_prompt_is_not_taken(self):
        read = {**READ, 8: 500.0}                      # (below 60% of --tp 2's 908)
        r = Run(lambda tp, w: DECODE[tp], lambda tp: read[tp])
        self.assertEqual(r.res["args"]["--tp"], 4)

    def test_a_small_gain_is_not_kept(self):
        r = Run(lambda tp, w: 103.0 * (1.03 if tp == 4 else 1.0))
        self.assertEqual(r.res["args"]["--tp"], 2)
        self.assertEqual(r.res["report"]["confirm"], {})

    def test_a_gain_under_confirm_below_is_started_again(self):
        r = Run(lambda tp, w: 103.0 * (1.10 if tp == 4 else 1.0))
        self.assertEqual(r.res["args"]["--tp"], 4)
        self.assertEqual([s[0] for s in r.starts[:6]], [2, 4, 8, 9, 2, 4])
        self.assertEqual(set(r.res["report"]["confirm"]), {"2", "4"})

    def test_fewer_threads_kept_while_they_help(self):
        r = Run(lambda tp, w: DECODE[tp] * (1.10 if w == 33 else 1.0))
        self.assertEqual(r.res["args"], {"--tp": 8, "--cpu-threads": 33})
        self.assertEqual(r.starts[4:], [(8, "33"), (8, "22")])

    def test_no_cpu_lane_reported_threads_still_tested(self):
        # (#433: a reported 0 skipped the test on a PC whose lane took ~60% of the experts - now one start says)
        r = Run(lambda tp, w: DECODE[tp], cpu_experts=0)
        self.assertEqual(r.starts[4:], [(8, "33")])
        self.assertEqual(r.res["args"]["--cpu-threads"], None)

    def test_a_lane_on_every_cpu_tries_two_fewer_first(self):
        saved = C4.usable_cpus
        C4.usable_cpus = lambda: 44
        try:
            r = Run(lambda tp, w: DECODE[tp] * (1.9 if w == 42 else 1.0))
        finally:
            C4.usable_cpus = saved
        self.assertEqual(r.res["args"], {"--tp": 8, "--cpu-threads": 42})
        self.assertEqual(r.starts[4:6], [(8, "42"), (8, "40")])

    def test_one_gpu_only_threads(self):
        r = Run(lambda tp, w: 5.0 * (1.2 if w == 33 else 1.0), vram=[24.0], args=["--pack", "/p", "--tp", "2"])
        self.assertEqual([s[0] for s in r.starts], [2, 2, 2])
        self.assertEqual(r.res["args"], {"--tp": 2, "--cpu-threads": 33})

    def test_a_setting_that_does_not_start_is_left_out(self):
        r = Run(lambda tp, w: {2: 103.0, 4: 139.0, 7: 200.0}[tp], vram=[24.0] * 7, fail=lambda tp, n: tp == 7)
        self.assertEqual([s[0] for s in r.starts[:2]], [2, 4])
        self.assertEqual(r.res["args"]["--tp"], 4)
        self.assertEqual(set(r.res["report"]["tp_sweep"]), {"2", "4"})
        self.assertIn("--tp 7", r.res["report"]["failed"])

    def test_a_config_without_tp_is_the_engines_default(self):
        # (no --tp: the engine's 2 is the baseline - not a --tp 1 start, which reads prompts in windows of 16)
        r = Run(lambda tp, w: DECODE[tp], cpu_experts=0, args=["--pack", "/p"])
        self.assertEqual([s[0] for s in r.starts[:4]], [2, 4, 8, 9])
        self.assertEqual(r.res["report"]["own"]["--tp"], 2)

    def test_the_baseline_must_start(self):
        with self.assertRaises(RuntimeError):
            Run(lambda tp, w: DECODE[tp], fail=lambda tp, n: tp == 2)

    def test_a_winner_that_does_not_start_again_is_not_kept(self):
        r = Run(lambda tp, w: 103.0 * (1.10 if tp == 4 else 1.0), fail=lambda tp, n: tp == 4 and n == 1)
        self.assertEqual(r.res["args"]["--tp"], 2)
        self.assertIn("--tp 4 again", r.res["report"]["failed"])

    def test_threads_that_do_not_start_stop_the_sweep(self):
        r = Run(lambda tp, w: DECODE[tp] * (1.10 if w == 33 else 1.0), fail=lambda tp, n: tp == 8 and n == 1)
        self.assertEqual(r.res["args"], {"--tp": 8, "--cpu-threads": None})
        self.assertIn("33 CPU threads", r.res["report"]["failed"])

    def test_the_configs_own_threads_are_the_baseline(self):
        r = Run(lambda tp, w: DECODE[tp], args=["--pack", "/p", "--tp", "2", "--cpu-threads", "40"])
        self.assertTrue(all(s[1] == "40" for s in r.starts[:4]))
        self.assertEqual(r.starts[4:], [(8, "30")])
        self.assertEqual(r.res["args"], {"--tp": 8, "--cpu-threads": 40})


class ReadRate(unittest.TestCase):
    """#1203: a long prompt taken back from a kept conversation (MAYA_DS4_SLOT_KEEP) is not a reading of the prompt."""

    class Eng:
        def __init__(self, last):
            self.last = last

        def generate(self, ids, max_new, sampling, cancel):
            yield 0

    def test_a_fresh_read_is_n_over_ms(self):
        e = self.Eng({"prompt_tokens": 16000, "prompt_ms": 20000.0, "reused": 0})
        self.assertAlmostEqual(C4.read_rate(e, [0] * 16000), 800.0)

    def test_a_read_taken_back_is_not_measured(self):
        e = self.Eng({"prompt_tokens": 16000, "prompt_ms": 60.0, "reused": 15999})   # (1 new token in 60 ms: not 17 tok/s)
        self.assertEqual(C4.read_rate(e, [0] * 16000), 0.0)

    def test_a_little_reuse_still_counts(self):
        e = self.Eng({"prompt_tokens": 16000, "prompt_ms": 19000.0, "reused": 500})
        self.assertAlmostEqual(C4.read_rate(e, [0] * 16000), 15500 / 19.0)

    def test_the_calibration_starts_without_kept_conversations(self):
        seen = []

        def start(c):
            seen.append(c.get("env") or {})
            raise RuntimeError("stop here")
        patch = unittest.mock.patch.object(C4, "prompt_ids", lambda cfg: ([[1]] * 12, [0] * 16))
        patch.start()
        self.addCleanup(patch.stop)
        with self.assertRaises(Exception):
            C4.run({"args": ["--pack", "/m", "--tp", "2"], "env": {"X": "1"}}, NINE, say=lambda *a: None, start_engine=start)
        self.assertTrue(seen)
        self.assertEqual(seen[0]["MAYA_DS4_SLOT_KEEP"], "0")
        self.assertIn("MAYA_DS4_SLOT_DIR", seen[0])
        self.assertEqual(seen[0]["X"], "1")


class Profile(unittest.TestCase):
    def test_every_start_a_fresh_copy(self):
        with tempfile.TemporaryDirectory() as d:
            pack, tmp = Path(d) / "maya-ds4", Path(d) / "tmp"
            pack.mkdir()
            tmp.mkdir()
            (pack / "expert-profile.bin").write_bytes(b"own")
            fresh = C4.profile_copy(["--pack", str(pack), "--tp", "2"], tmp)
            a = fresh(["--pack", str(pack), "--tp", "4"])
            self.assertEqual(a, ["--pack", str(pack), "--tp", "4", "--expert-profile", str(tmp / "expert-profile.bin")])
            (tmp / "expert-profile.bin").write_bytes(b"the tuning's answers")   # (the engine saved its own)
            fresh(a)
            self.assertEqual((tmp / "expert-profile.bin").read_bytes(), b"own")
            self.assertEqual((pack / "expert-profile.bin").read_bytes(), b"own")

    def test_a_named_profile_and_none(self):
        with tempfile.TemporaryDirectory() as d:
            own, tmp = Path(d) / "prof.bin", Path(d)
            fresh = C4.profile_copy(["--pack", "/p", "--expert-profile", str(own)], tmp / "t")
            (tmp / "t").mkdir()
            a = fresh(["--pack", "/p", "--expert-profile", str(own), "--tp", "8"])
            self.assertEqual(a, ["--pack", "/p", "--tp", "8", "--expert-profile", str(tmp / "t" / "expert-profile.bin")])
            self.assertFalse((tmp / "t" / "expert-profile.bin").exists())   # (none yet: the engine starts without)
            same = ["--pack", "/p", "--expert-profile", "none"]
            self.assertEqual(C4.profile_copy(same, tmp)(same), same)


if __name__ == "__main__":
    unittest.main()
