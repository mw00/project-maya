# Project Maya - qwen4moe
"""tools/test_calibrate_qwen4moe.py - the calibration store and tools/calibrate_qwen4moe.py (plan 3A; PROTOCOL.md 8).

Three layers, no network, no GPU:
  - the store (tools/qwen4moe_cal.py, src/qwen4moe/q4_cal.h's text): the PC's key, the model file's, a record's
    round trip, a record for another PC/engine/model/backend read as absent, the atomic write, damaged lines;
  - the setup reading it (tools/qwen4moe_setup.py): engine_version, cal_tuning, engine_args adding --cpu-threads and
    --prefill-chunk from a record that matches, nothing from a stale one, the learned expert profile beside the store;
  - the tool with a fake engine (the waits, the choice of the faster candidate, the store it writes), and, when
    MAYA_TEST_Q4_ENGINE and MAYA_TEST_Q4_GGUF name a built engine and the tiny model, the real engine: its --info's
    cal_host is this PC's key, and its start uses what the store holds (and not with --ignore-cal).

    python -m unittest tools.test_calibrate_qwen4moe -v
"""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import calibrate_qwen4moe as CT  # noqa: E402
import qwen4moe_cal as cal  # noqa: E402
import qwen4moe_setup as Q4S  # noqa: E402

ENGINE = os.environ.get("MAYA_TEST_Q4_ENGINE", "")
GGUF = os.environ.get("MAYA_TEST_Q4_GGUF", "")

FAKE_ENGINE = r'''#!{python}
# Project Maya - qwen4moe: a fake engine for the calibration tool's tests. Fast numbers that depend on the flags the
# tool passes: decode tok/s = --cpu-threads, prompt tok/s = 100 + --prefill-chunk / 10.
import os, sys
HOST = os.environ.get("Q4FAKE_HOST", "0" * 16)
args = sys.argv[1:]


def val(flag, default=0):
    return int(args[args.index(flag) + 1]) if flag in args and args.index(flag) + 1 < len(args) else default


if "--version" in args:
    print("maya-qwen4moe 9.9.9")
    sys.exit(0)
if "--info" in args:
    print("maya-qwen4moe 9.9.9")
    print("file m.gguf: 1 part(s), 0.001 GiB, GGUF v3, 1 tensors")
    print("mtp usable")
    print("cal_host %s (cpu=fake ram=1GiB gpu=none driver=none)" % HOST)
    print("cpu_threads_default %d" % int(os.environ.get("Q4FAKE_DEFAULT", "6")))
    sys.exit(0)
if "--serve" in args:
    model = args[args.index("--model") + 1]
    store = args[args.index("--cal-file") + 1]
    key = os.path.basename(model).replace(" ", "_").replace("=", "_") + ":" + str(os.path.getsize(model))
    with open(store, "a", encoding="utf-8") as f:
        f.write("drafting model=%s backend=cpu engine=9.9.9 host=%s choice=lookup spec_min_p=0.500 tok_s=20.00 "
                "off_tok_s=15.00\n" % (key, HOST))
    print("INFO engine=9.9.9 engine_kind=qwen4moe cpu_threads=%d" % val("--cpu-threads", 6), flush=True)
    print("READY 1024 stop pause", flush=True)
    for line in sys.stdin:
        if line.strip() == "QUIT":
            break
    sys.exit(0)
if "--tokens" in args:
    ids = open(args[args.index("--tokens") + 1], encoding="utf-8").read().strip().split(",")
    ids = [i for i in ids if i]
    n, t, c = val("-n", 16), val("--cpu-threads", 6), val("--prefill-chunk", 512)
    print("ids " + ",".join(ids[-n:]) if n else "ids ")
    sys.stderr.write("maya-qwen4moe: --tokens: prompt %d tokens in %.1f ms; %d tokens written in %.1f ms (-n reached)\n"
                     % (len(ids), len(ids) * 1000.0 / (100.0 + c / 10.0), n, n * 1000.0 / t))
    sys.exit(0)
sys.exit(2)
'''


class TempDir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


def model_file(folder: Path, name="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", size=4096) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(b"\0" * size)
    return p


def fake_engine(folder: Path, host: str | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "maya-qwen4moe"
    p.write_text(FAKE_ENGINE.format(python=sys.executable), encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    os.environ["Q4FAKE_HOST"] = host if host is not None else cal.host_key()
    return p


def said(fn, *a, **kw):
    out = io.StringIO()
    with redirect_stdout(out):
        got = fn(*a, **kw)
    return got, out.getvalue()


# ----------------------------------------------------------------------------------------------- the store
class Store(TempDir):
    def test_the_pc_key(self):
        k = cal.host_key()
        self.assertRegex(k, r"^[0-9a-f]{16}$")
        self.assertEqual(k, cal.host_key())                       # (the same PC: the same key)
        self.assertEqual(k, cal.host_key("none", "none"))
        self.assertNotEqual(cal.host_key("RTX 4090", "595.58"), cal.host_key("RTX 4090", "600.01"))
        self.assertNotEqual(cal.host_key("RTX 4090", "595.58"), cal.host_key("RTX 5090", "595.58"))
        text = cal.host_text()
        self.assertTrue(text.startswith("cpu="))
        self.assertIn("gpu=none driver=none", text)
        self.assertIn("gpu=RTX_4090", cal.host_text("RTX 4090", "595.58"))
        self.assertEqual(cal.host_text(), f"cpu={cal.slug(cal.cpu_name())} ram={cal.ram_gib()}GiB gpu=none "
                                          "driver=none")
        # the Windows parts are read only on Windows: here they are "unknown", not an invented number
        self.assertEqual(cal.windows_cpu_name(), "unknown")
        self.assertEqual(cal.windows_ram_gib(), "unknown")

    def test_the_model_key(self):
        p = model_file(self.root / "m", name="my model=1.gguf", size=1234)
        self.assertEqual(cal.model_key(p), "my_model_1.gguf:1234")
        self.assertEqual(cal.model_key(self.root / "nothere.gguf"), "nothere.gguf:0")
        exl3 = self.root / "EXL3-4.0bpw"                 # (an EXL3 model's folder: no size, as file_size reports it)
        exl3.mkdir()
        self.assertEqual(cal.model_key(exl3), "EXL3-4.0bpw:0")

    def test_round_trip(self):
        store = self.root / "maya-qwen4moe" / "qwen4moe-calibration.txt"
        self.assertIsNone(cal.find(store, "run", "a.gguf:10", "cpu", "v1"))
        cal.put(store, "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1", "quant": "UD-Q4_K_XL",
                               "cpu_threads": 8, "prefill_chunk": 512, "decode_tok_s": "12.5"})
        rec = cal.find(store, "run", "a.gguf:10", "cpu", "v1")
        self.assertEqual(rec["cpu_threads"], "8")
        self.assertEqual(rec["quant"], "UD-Q4_K_XL")
        text = store.read_text(encoding="utf-8")
        self.assertIn(f"run model=a.gguf:10 backend=cpu engine=v1 host={cal.host_key()}", text)
        self.assertIsNone(cal.find(store, "run", "b.gguf:10", "cpu", "v1"))
        self.assertIsNone(cal.find(store, "run", "a.gguf:10", "cuda", "v1"))
        self.assertIsNone(cal.find(store, "run", "a.gguf:10", "cpu", "v2"))

    def test_another_pc_is_stale(self):
        store = self.root / "q.txt"
        other = "f" * 16
        store.write_text("# a comment\nother kind of line\n"
                         "run model=a.gguf:10 backend=cpu engine=v1 host=0123456789abcdef cpu_threads=99\n"
                         f"run model=a.gguf:10 backend=cpu engine=v1 host={other} cpu_threads=4\n", encoding="utf-8")
        rec = cal.find(store, "run", "a.gguf:10", "cpu", "v1")
        self.assertIsNone(rec)                                    # (neither is this PC's)
        cal.put(store, "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1", "cpu_threads": 6})
        rec = cal.find(store, "run", "a.gguf:10", "cpu", "v1")
        self.assertEqual(rec["cpu_threads"], "6")
        lines = cal.lines(store)
        self.assertEqual(lines[:2], ["# a comment", "other kind of line"])
        self.assertEqual(sum("model=a.gguf:10" in l for l in lines), 3)   # (a record for another PC is kept too)

    def test_replace_keeps_the_rest(self):
        store = self.root / "q.txt"
        cal.put(store, "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1", "cpu_threads": 8})
        cal.put(store, "drafting", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1", "choice": "lookup"})
        cal.put(store, "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1", "cpu_threads": 4})
        text = store.read_text(encoding="utf-8")
        self.assertEqual(text.count("run model=a.gguf:10"), 1)
        self.assertEqual(text.count("drafting model=a.gguf:10"), 1)
        self.assertIn("cpu_threads=4", text)
        self.assertNotIn("cpu_threads=8", text)
        self.assertEqual(cal.find(store, "drafting", "a.gguf:10", "cpu", "v1")["choice"], "lookup")
        # a damaged record of the store's kind is skipped; the rest is still read
        store.write_text("run this is not a record\n"
                         f"run model=a.gguf:10 backend=cpu engine=v1 host={cal.host_key()} cpu_threads=2\n",
                         encoding="utf-8")
        self.assertEqual(cal.find(store, "run", "a.gguf:10", "cpu", "v1")["cpu_threads"], "2")

    def test_atomic(self):
        store = self.root / "q.txt"
        cal.put(store, "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1"})
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["q.txt"])     # (no temporary left)
        afile = self.root / "afile"
        afile.write_text("x", encoding="utf-8")
        with self.assertRaises(OSError):
            cal.put(afile / "q.txt", "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1"})
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["afile", "q.txt"])
        with self.assertRaises(ValueError):
            cal.put(self.root / "never.txt", "run", {"cpu_threads": 8})

    def test_paths(self):
        p = cal.store_path(self.root / "Qwen4-35B-A3B", "ud-q4_k_xl")
        self.assertEqual(p, self.root / "Qwen4-35B-A3B" / "maya-qwen4moe" / "qwen4moe-calibration-ud-q4_k_xl.txt")
        self.assertTrue(cal.store_path(self.root / "m").name.endswith("qwen4moe-calibration.txt"))
        # one profile a store: a folder of several quants does not let one quant's profile stand in for another's
        self.assertEqual(cal.profile_path(p).name, "expert-profile-ud-q4_k_xl.bin")
        self.assertEqual(cal.profile_path(cal.store_path(self.root / "m")).name, cal.PROFILE_NAME)
        self.assertEqual(cal.profile_path(p).parent, p.parent)
        self.assertEqual(Q4S.cal_path(self.root / "m", "UD-Q4_K_XL"), cal.store_path(self.root / "m", "UD-Q4_K_XL"))
        self.assertEqual(Q4S.cal_path(self.root / "Qwen4-35B-A3B", "ud-q4_k_xl"), p)
        self.assertTrue(cal.clear(p) is False)                    # (nothing there)
        cal.put(p, "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1"})
        self.assertTrue(cal.clear(p))
        self.assertFalse(p.exists())
        # a calibration that is removed takes what was learned for it, and leaves another quant's profile alone
        other = cal.store_path(self.root / "Qwen4-35B-A3B", "q8_0")
        cal.put(p, "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1"})
        cal.put(other, "run", {"model": "a.gguf:10", "backend": "cpu", "engine": "v1"})
        for q in (p, other):
            cal.profile_path(q).write_bytes(b"learned")
        self.assertTrue(cal.clear(p))
        self.assertFalse(cal.profile_path(p).exists())
        self.assertTrue(cal.profile_path(other).exists())         # (the other quant's store and profile stay)


# ----------------------------------------------------------------------------------------------- the choice
class Choice(unittest.TestCase):
    """best_of (the engine's default stays unless a candidate beats it by MIN_GAIN) and keep_prompted (the same thread
    count reads the prompt chunks): the tool's central rules, without an engine."""

    def test_the_default_stays_unless_beaten(self):
        self.assertEqual(CT.best_of({4: 100.0, 8: 101.0}, 4)[0], 4)          # 1% over: not enough
        self.assertEqual(CT.best_of({4: 100.0, 8: 105.0}, 4)[0], 8)          # 5% over: the candidate wins
        self.assertEqual(CT.best_of({4: 100.0, 8: 100.0}, 4)[0], 4)          # the same rate: the default
        self.assertEqual(CT.best_of({4: 100.0, 12: 110.0}, 4), (12, 110.0, 100.0))

    def test_a_default_that_was_not_measured(self):
        self.assertEqual(CT.best_of({8: 50.0, 12: 60.0}, 6), (12, 60.0, 0.0))  # (no base: the fastest measured)
        self.assertEqual(CT.best_of({}, 6), (None, 0.0, 0.0))                 # (nothing measured)
        self.assertEqual(CT.best_of({4: 0.0, 8: 0.0}, 4)[0], None)            # (a rate of 0 is no rate)

    def test_a_candidate_must_keep_the_prompt_rate(self):
        keep, lost = CT.keep_prompted({6: 105.0, 12: 100.0}, {6: 80.0, 12: 100.0})
        self.assertEqual(keep, {12: 100.0})
        self.assertEqual(lost, {6: 80.0})
        keep, lost = CT.keep_prompted({6: 105.0, 12: 100.0}, {6: 97.0, 12: 100.0})   # 3% below: within the rule
        self.assertEqual(sorted(keep), [6, 12])
        self.assertEqual(lost, {})
        self.assertEqual(CT.keep_prompted({4: 9.0}, {}), ({4: 9.0}, {}))      # (no prompt rate: nothing to drop)


# ----------------------------------------------------------------------------------------------- the setup reading it
class Setup(TempDir):
    def args(self, store=None, exe=None):
        d = self.root / "models" / "Qwen4-35B-A3B"
        first = model_file(d / "UD-Q4_K_XL")
        tok = d / "maya-qwen4moe" / "tokenizer"
        tok.mkdir(parents=True, exist_ok=True)
        cal_file = store or Q4S.cal_path(d, "ud-q4_k_xl")
        return d, first, tok, cal_file, exe

    def test_engine_version(self):
        d, first, tok, cal_file, _ = self.args()
        exe = fake_engine(self.root / "build")
        self.assertEqual(Q4S.engine_version(exe), "9.9.9")
        self.assertIsNone(Q4S.engine_version(self.root / "build" / "nothere"))
        p = self.root / "build" / "noexec"
        p.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
        p.chmod(0o755)
        self.assertIsNone(Q4S.engine_version(p))

    def test_the_setup_reports_what_this_pc_measured(self):
        d, first, tok, cal_file, _ = self.args()
        exe = fake_engine(self.root / "build")
        self.assertIn("nothing measured", Q4S.cal_summary(cal_file, first, exe))
        self.assertIn("not built", Q4S.cal_summary(cal_file, first, self.root / "build" / "nothere"))
        cal.put(cal_file, "run", {"model": cal.model_key(first), "backend": "cpu", "engine": "9.9.9",
                                  "cpu_threads": 7, "prefill_chunk": 256, "when": "2026-12-04T10:00:00Z"})
        got = Q4S.cal_summary(cal_file, first, exe)
        self.assertEqual(got, "7 cpu threads, prompt chunks of 256 (measured 2026-12-04T10:00:00Z)")
        self.assertEqual(Q4S.cal_tuning(cal_file, first, "9.9.9")["when"], "2026-12-04T10:00:00Z")
        # a stale record: another engine build, another model file, another PC
        self.assertEqual(Q4S.cal_tuning(cal_file, first, "1.0.0"), {})
        self.assertEqual(Q4S.cal_tuning(cal_file, model_file(d / "UD-Q4_K_XL", size=10**6), "9.9.9"), {})
        cal.put(cal_file, "run", {"model": cal.model_key(first), "backend": "cpu", "engine": "9.9.9",
                                  "cpu_threads": 7}, host="0" * 16)
        self.assertEqual(Q4S.cal_tuning(cal_file, first, "9.9.9"), {})
        self.assertIn("nothing measured", Q4S.cal_summary(cal_file, first, exe))
        # a value that is not a number is left out, not used
        cal.put(cal_file, "run", {"model": cal.model_key(first), "backend": "cpu", "engine": "9.9.9",
                                  "cpu_threads": "many", "prefill_chunk": 0})
        self.assertEqual(Q4S.cal_tuning(cal_file, first, "9.9.9"), {})

    def test_the_config_pins_nothing_and_the_profile_beside(self):
        d, first, tok, cal_file, _ = self.args()
        exe = fake_engine(self.root / "build")
        plain = Q4S.engine_args(first, 32768, "f16", 1, "auto", cal_file)
        cal.put(cal_file, "run", {"model": cal.model_key(first), "backend": "cpu", "engine": "9.9.9",
                                  "cpu_threads": 7, "prefill_chunk": 256})
        self.assertEqual(Q4S.engine_args(first, 32768, "f16", 1, "auto", cal_file), plain)  # (the store is the engine's)
        # the expert profile a backend learned beside the store is what the config names
        prof = cal.profile_path(cal_file)
        prof.write_bytes(b"profile")
        self.assertEqual(Q4S.profile_beside(cal_file), prof)
        got = Q4S.engine_args(first, 32768, "f16", 1, "auto", cal_file)
        self.assertEqual(got[got.index("--profile") + 1], str(prof))
        self.assertTrue(exe.is_file())


# ----------------------------------------------------------------------------------------------- the tool
class Tool(TempDir):
    def model(self):
        return model_file(self.root / "models" / "Qwen4-35B-A3B" / "UD-Q4_K_XL")

    def run_tool(self, *extra, model=None, exe=None):
        model = model or self.model()
        exe = exe or fake_engine(self.root / "build", host=cal.host_key())
        store = cal.store_path(model.parent.parent, "ud-q4_k_xl")
        return said(CT.main, ["--engine", str(exe), "--model", str(model), "--cal-file", str(store),
                              "--prompt-tokens", "256", "--decode-tokens", "16", "--threads", "6,12",
                              "--chunks", "128,256", *extra]), store

    def test_a_run(self):
        (got, out), store = self.run_tool()
        self.assertEqual(got, 0, out)
        self.assertIn("12 threads kept", out)
        self.assertIn("chunks of 256 kept", out)
        rec = cal.find(store, "run", cal.model_key(self.model()), "cpu", "9.9.9")
        self.assertIsNotNone(rec, store.read_text(encoding="utf-8") if store.exists() else "no store")
        self.assertEqual((rec["cpu_threads"], rec["prefill_chunk"], rec["backend"]), ("12", "256", "cpu"))
        self.assertEqual(rec["quant"], "UD-Q4_K_XL")
        self.assertEqual(rec["drafting"], "lookup")               # (the fake engine's measurement)
        self.assertIn('"decode_tok_s"', rec["measurements"])
        # again: it reads the store for the values it does not measure, and replaces its record
        self.assertTrue(store.read_text(encoding="utf-8").count("model=") >= 2)
        (got, out), _ = self.run_tool("--no-threads", "--no-chunk", "--no-drafting")
        self.assertEqual(got, 0, out)
        rec = cal.find(store, "run", cal.model_key(self.model()), "cpu", "9.9.9")
        self.assertEqual((rec["cpu_threads"], rec["prefill_chunk"], rec["drafting"]), ("12", "256", "lookup"))

    def test_the_engines_default_is_the_one_to_beat(self):
        """The tool asks the engine for its default (12 here) instead of guessing: a candidate that ties it stays, and
        is reported as the default rather than as "the fastest measured"."""
        model = self.model()
        exe = fake_engine(self.root / "build", host=cal.host_key())
        store = cal.store_path(model.parent.parent, "ud-q4_k_xl")
        with mock.patch.dict(os.environ, {"Q4FAKE_DEFAULT": "12"}):
            got, out = said(CT.main, ["--engine", str(exe), "--model", str(model), "--cal-file", str(store),
                                      "--prompt-tokens", "256", "--decode-tokens", "16", "--threads", "12",
                                      "--no-chunk", "--no-drafting"])
        self.assertEqual(got, 0, out)
        self.assertIn("12 threads kept", out)
        self.assertIn("the default", out)
        rec = cal.find(store, "run", cal.model_key(model), "cpu", "9.9.9")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["cpu_threads"], "12")

    def test_a_decode_win_that_loses_the_prompt_is_not_kept(self):
        """6 threads decode 5% faster but read the prompt 20% slower, and the engine reads the prompt chunks with the
        same count: the engine's default (12) stays."""
        model = self.model()
        exe = fake_engine(self.root / "build", host=cal.host_key())
        store = cal.store_path(model.parent.parent, "ud-q4_k_xl")

        def rates(exe_, model_, ids, tokens, threads, chunk, ctx):
            return {"prompt_tokens": 256, "prompt_ms": 256 * 1000.0 / (80.0 if threads == 6 else 100.0),
                    "tokens": tokens, "decode_ms": tokens * 1000.0 / (105.0 if threads == 6 else 100.0)}

        with mock.patch.dict(os.environ, {"Q4FAKE_DEFAULT": "12"}), \
                mock.patch.object(CT, "ids_run", side_effect=rates):
            got, out = said(CT.main, ["--engine", str(exe), "--model", str(model), "--cal-file", str(store),
                                      "--prompt-tokens", "256", "--decode-tokens", "16", "--threads", "6,12",
                                      "--no-chunk", "--no-drafting"])
        self.assertEqual(got, 0, out)
        self.assertIn("not kept", out)
        self.assertIn("12 threads kept", out)
        rec = cal.find(store, "run", cal.model_key(model), "cpu", "9.9.9")
        self.assertIsNotNone(rec)
        self.assertEqual(rec["cpu_threads"], "12")

    def test_a_dry_run_and_an_older_engine(self):
        model = self.model()
        exe = fake_engine(self.root / "build")
        store = cal.store_path(model.parent.parent, "ud-q4_k_xl")
        got, out = said(CT.main, ["--engine", str(exe), "--model", str(model), "--cal-file", str(store),
                                  "--dry-run"])
        self.assertEqual(got, 0)
        self.assertIn("would measure", out)
        self.assertFalse(store.exists())
        # the tool refuses when its key is not the engine's: it would write records the engine never reads
        old = self.root / "build" / "old"
        old.write_text(FAKE_ENGINE.format(python=sys.executable).replace("cal_host %s", "host %s"), encoding="utf-8")
        old.chmod(0o755)
        got, out = said(CT.main, ["--engine", str(old), "--model", str(model), "--cal-file", str(store)])
        self.assertEqual(got, 1)
        self.assertIn("cal_host", out)
        self.assertFalse(store.exists())
        got, out = said(CT.main, ["--engine", str(self.root / "nothere"), "--model", str(model)])
        self.assertEqual(got, 2)
        got, out = said(CT.main, ["--engine", str(exe), "--model", str(self.root / "nothere.gguf")])
        self.assertEqual(got, 2)


# ----------------------------------------------------------------------------------------------- the real engine
@unittest.skipUnless(ENGINE and GGUF, "set MAYA_TEST_Q4_ENGINE and MAYA_TEST_Q4_GGUF to run the engine end to end")
class Engine(TempDir):
    """The built engine with the tiny model: the key the tool computes is the one the engine prints, and a start
    uses the store (and not with --ignore-cal)."""

    def setUp(self):
        super().setUp()
        self.store = self.root / "cal.txt"

    def info(self) -> dict:
        r = subprocess.run([ENGINE, "--info", "--model", GGUF], capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        out = {}
        for line in r.stdout.splitlines():
            words = line.split()
            if len(words) == 2 and words[0].startswith("maya-qwen4moe"):
                out["version"] = words[1]
            elif words[:1] in (["cal_host"], ["mtp"]) and len(words) > 1:
                out[words[0]] = words[1]
        return out

    def start(self, *extra) -> tuple:
        """(the INFO keys, stderr) of one start that reads READY and quits."""
        args = [ENGINE, "--serve", "--model", GGUF, "--max-context", "512", *extra]
        if "--cal-file" not in args:
            args += ["--cal-file", str(self.store)]
        p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        out, err = p.communicate("QUIT\n", timeout=600)
        info = {}
        for line in out.splitlines():
            if line.startswith("INFO "):
                for w in line.split()[1:]:
                    if "=" in w:
                        k, v = w.split("=", 1)
                        info[k] = v
        return info, err

    def test_the_engines_key_is_the_tools(self):
        self.assertEqual(self.info().get("cal_host"), cal.host_key(), cal.host_text())

    def test_a_start_uses_the_store(self):
        key = cal.model_key(GGUF)
        rec = cal.find(self.store, "run", key, "cpu", "")
        self.assertIsNone(rec)                                     # (empty engine: nothing)
        r = subprocess.run([ENGINE, "--version"], capture_output=True, text=True, timeout=60)
        version = r.stdout.strip().split()[1]
        cal.put(self.store, "run", {"model": key, "backend": "cpu", "engine": version, "cpu_threads": 3,
                                    "prefill_chunk": 128, "when": "2026-12-04T12:00:00Z"})
        info, err = self.start()
        self.assertEqual(info.get("cpu_threads"), "3")
        self.assertIn("calibration", err)
        self.assertIn("3 cpu threads", err)
        self.assertIn("prompt chunks of 128 tokens", err)
        # --ignore-cal: the store is not read (the same start as without it)
        plain, perr = self.start("--ignore-cal")
        self.assertNotIn("calibration", perr)
        self.assertEqual(plain.get("cpu_threads"), self.start("--cal-file", str(self.root / "none.txt"))[0]
                         .get("cpu_threads"))
        self.assertNotEqual(plain.get("cpu_threads"), "3")
        # a record for another PC is stale: the engine says nothing and uses the default (a fresh store: the record
        # this PC's would still be there)
        cal.clear(self.store)
        cal.put(self.store, "run", {"model": key, "backend": "cpu", "engine": version, "cpu_threads": 2},
                host="0" * 16)
        info, err = self.start()
        self.assertNotIn("calibration", err)
        self.assertNotEqual(info.get("cpu_threads"), "2")

    def test_the_tool_end_to_end(self):
        """The real measurement on the tiny model: the store it writes is the one the engine reads."""
        exe = Path(ENGINE)
        args = ["--engine", str(exe), "--model", GGUF, "--cal-file", str(self.store),
                "--prompt-tokens", "128", "--decode-tokens", "16", "--threads", "2,4", "--chunks", "64,128",
                "--repeat", "1"]
        got, out = said(CT.main, args)
        self.assertEqual(got, 0, out)
        rec = cal.find(self.store, "run", cal.model_key(GGUF), "cpu", self.info()["version"])
        self.assertIsNotNone(rec, out)
        self.assertIn("cpu_threads", rec)
        self.assertIn("prefill_chunk", rec)
        info, err = self.start()
        self.assertEqual(info.get("cpu_threads"), rec["cpu_threads"])
