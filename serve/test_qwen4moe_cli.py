# Project Maya - qwen4moe
"""serve/test_qwen4moe_cli.py - the engine's command line and the protocol rows that are not a request's answer:
standalone-run, version-help, model-info, ik2-path-info, kv-usage and the watchdog (docs/qwen4moe/PARITY.md
section 3).  Every test runs the built engine, not a stand-in:

    MAYA_TEST_Q4_ENGINE=build/maya-qwen4moe MAYA_TEST_Q4_GGUF=/path/to/q4tiny-full.gguf \\
        python -m unittest serve.test_qwen4moe_cli -v

A tiny GGUF from tools/qwen4/make_tiny_gguf.py is enough (the CPU path).  The version and help rows need only the
engine; the rest are skipped without both variables.  Nothing is tokenized here: the prompt ids come from the
engine's own `--info` (vocab=), and the end ids from `--info` (end ids) or from INFO eos=.

Optional: MAYA_TEST_READY_S (how long a start may take, default 300), MAYA_TEST_WATCHDOG_FIRE_S (how long the
watchdog test waits for the engine to end, default 180).
"""
from __future__ import annotations

import os
import queue
import re
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

try:                                     # (POSIX: sizing the engine's pipe in the watchdog's write test)
    import fcntl
except ImportError:                      # Windows
    fcntl = None

def _abs_path(name: str) -> str:
    """A variable's value, made absolute: the engine runs with its log's directory as the child's cwd, so the
    documented relative forms (build/maya-qwen4moe, bench/qwen4moe/q4tiny-full.gguf) would be resolved there."""
    return os.path.abspath(os.environ[name]) if os.environ.get(name) else ""


ENGINE = _abs_path("MAYA_TEST_Q4_ENGINE")
GGUF = _abs_path("MAYA_TEST_Q4_GGUF")
READY_S = float(os.environ.get("MAYA_TEST_READY_S", "300"))
FIRE_S = float(os.environ.get("MAYA_TEST_WATCHDOG_FIRE_S", "180"))
QUIT_S = float(os.environ.get("MAYA_ENGINE_QUIT_S", "50") or 50)


def run(args, timeout: float = 300, stdin_text: str | None = None):
    """(return code, stdout, stderr) of the engine, run to its end."""
    p = subprocess.run([ENGINE, *args], input=stdin_text, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def run_bytes(args, timeout: float = 300):
    """(return code, stdout, stderr) with the streams as bytes: a test that compares the engine's bytes exactly."""
    p = subprocess.run([ENGINE, *args], capture_output=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def keys_of(line: str) -> dict:
    return dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)


class Engine:
    """An engine started as the server starts it: its stdout read line by line, its log a file."""

    def __init__(self, args, log_dir: str, env=None):
        self.log_path = Path(log_dir) / f"engine-{time.monotonic_ns()}.log"
        self.log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen([ENGINE, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, text=True, encoding="utf-8", bufsize=1, cwd=log_dir,
                                     env=env)
        self.lines: queue.Queue = queue.Queue()

        def pump():
            for line in self.proc.stdout:
                self.lines.put((time.monotonic(), line.rstrip("\r\n")))
            self.lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        self.info, self.info_lines, self.before = {}, [], []
        self.ready = self._wait_ready()

    def _wait_ready(self):
        end = time.monotonic() + READY_S
        while time.monotonic() < end:
            item = self.next(1.0, fail=False)
            if item is None:
                continue
            if item.startswith("READY"):
                return item
            self.before.append(item)
            if item.startswith("INFO "):
                self.info_lines.append(item)
                self.info.update(keys_of(item))
        return None

    def next(self, timeout: float = 180.0, fail: bool = True):
        """The next stdout line (None on a timeout when fail is False; a failure otherwise)."""
        try:
            item = self.lines.get(timeout=timeout)
        except queue.Empty:
            if fail:
                raise AssertionError(f"the engine said nothing for {timeout:.0f} s; log {self.log_path}")
            return None
        if item is None:
            if fail:
                raise AssertionError(f"the engine ended; log {self.log_path}")
            return None
        return item[1]

    def send(self, text: str):
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def ask(self, line: str, timeout: float = 300.0) -> dict:
        """One request -> {"T": ids, "PP"/"STAT": lines, "DONE": fields}."""
        got = {"T": [], "PP": [], "STAT": [], "ERR": [], "DONE": []}
        self.send(line)
        while True:
            text = self.next(timeout)
            head = text.split(" ", 1)[0]
            if head == "T":
                got["T"].append(int(text.split()[1]))
            elif head in ("PP", "STAT", "ERR"):
                got[head].append(text)
            elif head == "DONE":
                got["DONE"] = text.split()[1:]
                return got

    def quit(self):
        if self.proc.poll() is None:
            try:
                self.send("QUIT")
                self.proc.wait(timeout=QUIT_S + 10)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
        self.log.close()

    def log_text(self) -> str:
        self.log.flush()
        return self.log_path.read_text(encoding="utf-8", errors="replace")


class NoModel(unittest.TestCase):
    """version-help: --version and --help, and a flag that is neither."""

    def setUp(self):
        if not ENGINE:
            self.skipTest("MAYA_TEST_Q4_ENGINE is not set")

    def test_10_version(self):
        rc, out, err = run(["--version"])
        self.assertEqual(rc, 0, f"--version exit code {rc}: {err}")
        lines = [x for x in out.splitlines() if x.strip()]
        self.assertEqual(len(lines), 2, f"--version printed {len(lines)} lines: {out!r}")
        name, _, version = lines[0].partition(" ")
        self.assertEqual(name, "maya-qwen4moe")
        self.assertTrue(version.strip(), f"--version has no version: {lines[0]!r}")
        self.assertIsNone(re.fullmatch(r"-?\d+", version.strip()), "an all-digits version is read as an int")
        self.assertEqual(lines[1], "Qwen4 engine by Peasant Smith / Project Maya - "
                                   "https://github.com/mw00/project-maya",
                         f"--version: no Attribution Notice on the second line: {out!r}")

    def test_11_help(self):
        rc, out, err = run(["--help"])
        self.assertEqual(rc, 0, f"--help exit code {rc}: {err}")
        text = out
        for flag in ("--serve", "--info", "--ids", "--prompt-ids", "--tokens", "-n", "--n-predict", "--dump-logits",
                     "--model", "--max-context", "--version", "--help", "--licence", "--license"):
            self.assertIn(flag, text, f"--help does not name {flag}")
        self.assertIn("usage:", text, f"--help has no usage line: {text[:200]!r}")
        notice = "Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya"
        self.assertIn(notice, text.splitlines(), f"--help is missing the Attribution Notice line: {text[-200:]!r}")
        rc2, out2, _ = run(["-h"])
        self.assertEqual((rc2, out2), (rc, text), "-h is not --help")

    def test_12_unknown_flag(self):
        rc, out, err = run(["--no-such-flag"])
        self.assertEqual(rc, 2, f"a bad command line must exit 2, not {rc}: {err}")
        self.assertIn("--no-such-flag", err, f"the error does not name the flag: {err!r}")
        self.assertIn("--help", err, f"the error does not point at --help: {err!r}")
        self.assertEqual(out, "", "a start that fails writes nothing on stdout")


class TheModel(unittest.TestCase):
    """model-info, standalone-run: describe the model, then run it without the server."""

    @classmethod
    def setUpClass(cls):
        if not (ENGINE and GGUF):
            raise unittest.SkipTest("MAYA_TEST_Q4_ENGINE / MAYA_TEST_Q4_GGUF are not set")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.rc, cls.out, cls.err = run(["--info", "--model", GGUF])
        m = re.search(r"^vocab=(\d+) ctx_train=(\d+)", cls.out, re.M)
        cls.facts = (int(m.group(1)), int(m.group(2))) if m else None

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_20_info(self):
        self.assertEqual(self.rc, 0, f"--info exit code {self.rc}: {self.err[-800:]}")
        self.assertNotIn("READY", self.out, "--info started the server")
        lines = self.out.splitlines()
        self.assertTrue(lines[0].startswith("maya-qwen4moe "), f"--info's first line: {lines[0]!r}")
        self.assertRegex(self.out, r"(?m)^file .*: \d+ part\(s\), [\d.]+ GiB, GGUF v\d+, \d+ tensors$")
        self.assertIn(Path(GGUF).name, self.out, "--info does not name the file it described")
        for k in ("family=", "layers=", "n_embd=", "experts=", "vocab=", "types ", "mtp ", "end ids "):
            self.assertIn(k, self.out, f"--info does not describe {k.strip()}: {self.out[:600]!r}")
        self.assertIsNotNone(self.facts, f"--info gives no vocab= / ctx_train=: {self.out[:600]!r}")
        self.assertGreater(self.facts[0], 1)
        self.assertGreater(self.facts[1], 0)
        # a file that is not a model: refused, nothing on stdout, the reason in the log
        p = Path(self.tmp.name) / "not-a-model.gguf"
        p.write_bytes(b"not a gguf file at all\n")
        rc, out, err = run(["--info", "--model", str(p)])
        self.assertIn(rc, (1, 2), f"a non-model file was not refused: exit code {rc}, {out[:200]!r}")
        self.assertEqual(out, "", f"a refusal wrote on stdout: {out[:200]!r}")
        self.assertIn("maya-qwen4moe: error: ", err, f"the refusal does not say why: {err[-400:]!r}")

    def prompt(self, n: int) -> list[int]:
        vocab = self.facts[0]
        return [1 + (i % (vocab - 2)) for i in range(n)]

    def test_30_ids(self):
        ids = self.prompt(12)
        rc, out, err = run(["--model", GGUF, "--ids", ",".join(map(str, ids)), "-n", "16"])
        self.assertEqual(rc, 0, f"--ids exit code {rc}: {err[-800:]}")
        got = self.ids_of(out)
        self.assertRegex(err, r"prompt 12 tokens in [\d.]+ ms; \d+ tokens written in [\d.]+ ms")
        self.assertLessEqual(len(got), 16)
        self.assertTrue(got, "no token written")
        self.assertTrue(all(0 <= t < self.facts[0] for t in got), got)
        if "-n reached" in err:
            self.assertEqual(len(got), 16, f"-n reached with {len(got)} tokens: {err[-300:]!r}")
        else:
            self.assertIn("ended at an end id", err, f"neither -n reached nor an end id: {err[-300:]!r}")
        # the same bits every run
        rc2, out2, _ = run(["--model", GGUF, "--ids", ",".join(map(str, ids)), "-n", "16"])
        self.assertEqual((rc2, out2), (rc, out), "the same run gave different tokens")

    def test_31_tokens_file(self):
        ids = self.prompt(9)
        f = Path(self.tmp.name) / "prompt.txt"
        f.write_text("\n".join(map(str, ids)) + "\n", encoding="utf-8")     # ids may be separated by white space
        rc, out, err = run(["--model", GGUF, "--tokens", str(f), "--n-predict", "4"])
        self.assertEqual(rc, 0, f"--tokens exit code {rc}: {err[-800:]}")
        self.assertRegex(err, r"prompt 9 tokens in ")
        self.assertLessEqual(len(self.ids_of(out)), 4)
        # and the file it cannot read
        rc, out, err = run(["--model", GGUF, "--tokens", str(Path(self.tmp.name) / "nope.txt"), "-n", "2"])
        self.assertEqual(rc, 2, f"an unreadable --tokens file must exit 2: {rc}")
        self.assertIn("cannot be opened", err, err[-300:])
        # -n 0: the prompt read, nothing written
        rc, out, err = run(["--model", GGUF, "--tokens", str(f), "-n", "0"])
        self.assertEqual(rc, 0, f"-n 0 exit code {rc}: {err[-400:]}")
        self.assertEqual(self.ids_of(out), [], f"-n 0 wrote tokens: {out!r}")
        self.assertIn("prompt 9 tokens", err)

    def ids_of(self, out: str) -> list[int]:
        line = out.splitlines()[0] if out.splitlines() else ""
        self.assertTrue(line.startswith("ids"), f"stdout does not start with 'ids': {out[:200]!r}")
        rest = line[len("ids"):].strip()
        return [int(x) for x in rest.split(",")] if rest else []

    def test_32_sampler(self):
        """standalone-run: --temperature samples, the same --seed gives the same tokens, --greedy and --top-k 1 are
        the greedy run, and a run without a seed reports the one it drew."""
        ids = self.prompt(12)
        base = ["--model", GGUF, "--ids", ",".join(map(str, ids)), "-n", "12"]
        rc, gout, gerr = run(base)
        self.assertEqual(rc, 0, f"the greedy run: exit code {rc}: {gerr[-600:]}")
        greedy = self.ids_of(gout)
        rc, out, err = run([*base, "--temperature", "0.8", "--seed", "424242"])
        self.assertEqual(rc, 0, f"--temperature exit code {rc}: {err[-600:]}")
        sampled = self.ids_of(out)
        self.assertEqual(len(sampled), 12, f"a sampled run wrote {len(sampled)} of 12: {err[-300:]!r}")
        self.assertIn("temperature 0.8, seed 424242", err, err[-400:])
        rc, out2, _ = run([*base, "--temperature", "0.8", "--seed", "424242"])
        self.assertEqual(out2, out, "the same seed and prompt gave different tokens")
        # the greedy ways out: --greedy (whatever the temperature) and --top-k 1 (one token to draw from)
        rc, out, err = run([*base, "--temperature", "0.8", "--seed", "424242", "--greedy"])
        self.assertEqual((rc, self.ids_of(out)), (0, greedy), f"--greedy is not the greedy run: {err[-300:]!r}")
        rc, out, err = run([*base, "--temperature", "0.8", "--seed", "7", "--top-k", "1"])
        self.assertEqual((rc, self.ids_of(out)), (0, greedy), f"--top-k 1 is not the greedy run: {err[-300:]!r}")
        # no --seed: one is drawn and reported, and it repeats the run
        rc, out, err = run([*base, "--temperature", "0.8"])
        self.assertEqual(rc, 0, err[-600:])
        m = re.search(r"; temperature 0\.8, seed (\d+)", err)
        if m is None:
            self.fail(f"a sampled run without --seed reports no seed: {err[-400:]!r}")
        rc, out2, _ = run([*base, "--temperature", "0.8", "--seed", m.group(1)])
        self.assertEqual((rc, out2), (0, out), "the reported seed does not repeat the run")
        # a seed of any length is taken modulo 2^64, as GEN's seed= is (never saturated at the largest value)
        rc, out, err = run([*base, "--temperature", "0.8", "--seed", "123456789012345678901234567890"])
        self.assertEqual(rc, 0, f"a long --seed exit code {rc}: {err[-300:]!r}")
        self.assertIn("seed 14083847773837265618", err, err[-400:])
        rc, out2, _ = run([*base, "--temperature", "0.8", "--seed", "14083847773837265618"])
        self.assertEqual((rc, out2), (0, out), "the seed is not taken modulo 2^64")
        # --repeatable promises the same bits on every run: a sampled run that would draw its seed is refused
        rc, out, err = run([*base, "--temperature", "0.8", "--repeatable"])
        self.assertEqual((rc, out), (2, ""), f"--repeatable with a drawn seed must exit 2: {rc} {err[-200:]!r}")
        self.assertIn("needs --seed", err, err[-300:])
        rc, out, err = run([*base, "--temperature", "0.8", "--seed", "11", "--repeatable"])
        self.assertEqual(rc, 0, f"--repeatable with --seed: exit code {rc}: {err[-300:]!r}")
        # a key the sampler refuses, and a flag that belongs to a run: exit 2 or 1, nothing on stdout
        rc, out, err = run([*base, "--seed", "-1"])
        self.assertEqual((rc, out), (2, ""), f"a signed --seed must exit 2: {rc} {err[-200:]!r}")
        # the sampler flags belong to --ids / --tokens, not to --serve
        rc, out, err = run(["--serve", "--model", GGUF, "--temperature", "0.8"], stdin_text="QUIT\n")
        self.assertEqual((rc, out), (2, ""), f"--temperature with --serve must exit 2: {rc} {err[-200:]!r}")

    def test_33_print_text(self):
        """standalone-run: --print-text writes the text on stdout and the ids on stderr, the bytes being the pieces
        serve/qwen4_tokenizer.py gives for the same ids; --no-stop does not end at an end id."""
        from serve.qwen4_tokenizer import load_tokenizer

        ids = self.prompt(12)
        base = ["--model", GGUF, "--ids", ",".join(map(str, ids)), "-n", "8"]
        # the streams as bytes: a decode with errors="replace" would turn a wrong byte in an invalid-UTF-8 position
        # into U+FFFD on both sides and hide it
        rc, out, errb = run_bytes([*base, "--temperature", "0.7", "--seed", "99", "--print-text"])
        err = errb.decode("utf-8", "replace")
        self.assertEqual(rc, 0, f"--print-text exit code {rc}: {err[-600:]}")
        self.assertFalse(out.startswith(b"ids "), "stdout is still the line of ids")
        lines = [x for x in err.splitlines() if x.startswith("ids ")]
        self.assertEqual(len(lines), 1, f"stderr has no line of ids: {err[-400:]!r}")
        got = [int(x) for x in lines[0][len("ids "):].split(",")]
        tok = load_tokenizer(GGUF)
        if tok is None:
            self.fail(f"serve/qwen4_tokenizer.py does not load {GGUF}")
        want = b"".join(tok.piece(t, True) for t in got)
        if tok.add_space_prefix and want.startswith(b" "):
            want = want[1:]
        self.assertEqual(out, want + b"\n", f"the text is not the bytes of the pieces of {got}: {out!r} vs {want!r}")
        # --no-stop: an end id that the run would stop at is written over instead
        rc, out, err = run(base)
        first = self.ids_of(out)[0]
        stopped = run(["--model", GGUF, "--ids", ",".join(map(str, ids)), "-n", "8", "--eos", str(first)])
        self.assertEqual(stopped[0], 0, stopped[2][-400:])
        self.assertEqual(self.ids_of(stopped[1]), [first], f"an end id did not end the run: {stopped[2][-300:]!r}")
        self.assertIn("ended at an end id", stopped[2])
        nostop = run(["--model", GGUF, "--ids", ",".join(map(str, ids)), "-n", "8", "--eos", str(first), "--no-stop"])
        self.assertEqual(nostop[0], 0, nostop[2][-400:])
        self.assertEqual(self.ids_of(nostop[1]), self.ids_of(out), "--no-stop changed the tokens")
        self.assertEqual(len(self.ids_of(nostop[1])), 8, "--no-stop stopped early")
        self.assertIn("-n reached (--no-stop)", nostop[2])

    def test_34_parts_check(self):
        """check-modes: --parts-check reads the prompt in one step and again in parts; the last row and the tokens
        after it are the same bit for bit, and a part size the prompt cannot be cut into is refused."""
        ids = self.prompt(40)
        base = ["--model", GGUF, "--ids", ",".join(map(str, ids)), "-n", "4"]
        rc, out, err = run([*base, "--parts-check"])
        self.assertEqual(rc, 0, f"--parts-check exit code {rc}: {err[-600:]}")
        self.assertRegex(out, r"^parts-check: 40 prompt tokens read in 1 step and in 8 parts of 5: the last row is "
                              r"the same bit for bit \(largest difference 0\), the 4 tokens after it the same: ")
        # the tokens it reports are the ones a plain run writes
        rc2, plain, err2 = run(base)
        self.assertEqual(rc2, 0, f"the plain run: {err2[-400:]}")
        self.assertEqual([int(x) for x in out.rstrip().rsplit(": ", 1)[1].split(",")], self.ids_of(plain))
        rc, out, err = run([*base, "--parts-check", "--parts", "3"])
        self.assertEqual(rc, 0, f"--parts 3 exit code {rc}: {err[-400:]}")
        self.assertIn("in 14 parts of 3", out, out[:200])
        # a part of the whole prompt: refused (the check needs two reads)
        rc, out, err = run([*base, "--parts-check", "--parts", "40"])
        self.assertEqual((rc, out), (1, ""), f"--parts 40 must be refused: {rc} {err[-300:]!r}")
        self.assertIn("outside 1..39", err, err[-300:])
        # --parts alone, and --parts-check with a sampler flag: a command line of their own
        rc, out, err = run([*base, "--parts", "4"])
        self.assertEqual((rc, out), (2, ""), f"--parts alone must exit 2: {rc} {err[-200:]!r}")
        rc, out, err = run([*base, "--parts-check", "--temperature", "0.5"])
        self.assertEqual((rc, out), (2, ""), f"--parts-check with --temperature must exit 2: {rc} {err[-200:]!r}")


class Served(unittest.TestCase):
    """ik2-path-info, kv-usage, watchdog: the keys on a start and on a request, the watchdog's two sides."""

    @classmethod
    def setUpClass(cls):
        if not (ENGINE and GGUF):
            raise unittest.SkipTest("MAYA_TEST_Q4_ENGINE / MAYA_TEST_Q4_GGUF are not set")
        cls.tmp = tempfile.TemporaryDirectory()
        rc, out, err = run(["--info", "--model", GGUF])
        if rc != 0:
            raise unittest.SkipTest(f"no tiny model to serve: {err[-300:]}")
        m = re.search(r"^vocab=(\d+) ctx_train=(\d+)", out, re.M)
        cls.vocab, cls.ctx_train = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        if cls.vocab <= 2 or cls.ctx_train < 512:
            raise unittest.SkipTest(f"the GGUF is too small for these tests (vocab {cls.vocab}, ctx {cls.ctx_train})")
        cls.ctx = min(4096, cls.ctx_train)
        cls.args = ["--serve", "--serve", "--model", GGUF, "--max-context", str(cls.ctx)]
        cls.e = cls.start("plain")
        cls.prompt = [1 + (i % (cls.vocab - 2)) for i in range(12)]

    @classmethod
    def start(cls, name: str, more=(), env=None, ctx: int | None = None) -> Engine:
        """One more engine beside the plain one: `ctx` replaces the class's --max-context.  An engine that never
        says READY is taken down here: it is not in cls.e / slow / hang, so tearDownClass would never reach it."""
        args = [*cls.args, *more] if ctx is None else ["--serve", "--serve", "--model", GGUF, "--max-context", str(ctx),
                                                      *more]
        e = Engine(args, cls.tmp.name, env=env)
        if e.ready is None:
            log = e.log_text()
            try:
                e.proc.kill()
                e.proc.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                pass
            e.log.close()
            raise AssertionError(f"{name}: no READY within {READY_S:.0f} s (exit code {e.proc.poll()}); log "
                                 f"{e.log_path}: {log[-800:]}")
        return e

    @classmethod
    def tearDownClass(cls):
        for e in (getattr(cls, "e", None), getattr(cls, "slow", None), getattr(cls, "hang", None)):
            if e is not None:
                e.quit()
        cls.tmp.cleanup()

    def test_01_ready(self):
        self.assertIn("stop", self.e.ready.split()[2:])
        self.assertIn("pause", self.e.ready.split()[2:])

    def test_40_info_path(self):
        """ik2-path-info: INFO path= names where the weights are read from."""
        self.assertIn("path", self.e.info, f"INFO has no path=: {self.e.info}")
        self.assertEqual(self.e.info["path"], "map", f"path={self.e.info['path']}")
        for line in self.e.info_lines:
            self.assertFalse([x for x in line.split()[1:] if "=" not in x or x.startswith("=")],
                             f"INFO tokens that are not key=value: {line!r}")
        # the server keeps every INFO key in /metrics' engine object (PROTOCOL.md 2): none of its own names
        for reserved in ("model", "model_label", "max_context", "images", "version"):
            self.assertNotIn(reserved, self.e.info, f"INFO sends the server's own key {reserved}")

    def test_41_kv_usage(self):
        """kv-usage: STAT's kv_used and kv_cap per request, kv_cap the same as INFO's."""
        self.assertIn("kv_cap", self.e.info, f"INFO has no kv_cap=: {self.e.info}")
        cap = float(self.e.info["kv_cap"])
        self.assertGreater(cap, 0.0)
        ends = [int(x) for x in str(self.e.info.get("eos", "")).split(",") if x.isdigit()]
        bias = "logit_bias=" + ",".join(f"{i}:-100" for i in ends) if ends else ""
        got = self.e.ask(f"GEN 16 {bias} {','.join(map(str, self.prompt))}".strip())
        self.assertEqual(len(got["DONE"]), 10, got["DONE"])
        self.assertEqual(len(got["T"]), 16, f"{len(got['T'])} T lines for max_new 16")
        self.assertTrue(got["STAT"], "no STAT line in 16 tokens")
        used = []
        for st in got["STAT"]:
            k = keys_of(st)
            for key in ("tok_s", "ms_tok", "kv_used", "kv_cap"):
                self.assertIn(key, k, f"STAT without {key}: {st!r}")
                float(k[key])
            self.assertAlmostEqual(float(k["kv_cap"]), cap, places=3, msg=f"STAT kv_cap is not INFO's: {st!r}")
            used.append(float(k["kv_used"]))
            self.assertGreater(used[-1], 0.0, f"STAT kv_used={k['kv_used']} with a live sequence")
        # the state grows with the sequence: the last STAT of the request holds more than its first
        self.assertGreaterEqual(len(used), 2, f"one STAT for 16 tokens ({got['STAT']})")
        self.assertGreater(used[-1], used[0], f"kv_used did not rise over the answer: {used}")
        # the last STAT is after the 16th token, before the DONE
        self.assertLessEqual(len(got["STAT"]), 2)
        # and a longer prompt holds more: 200 tokens against this request's 12, at the same point in the answer
        longer = [1 + (i % (self.vocab - 2)) for i in range(200)]
        got = self.e.ask(f"GEN 8 {bias} {','.join(map(str, longer))}".strip())
        self.assertTrue(got["STAT"], "no STAT line in 8 tokens after a 200-token prompt")
        self.assertGreater(float(keys_of(got["STAT"][0])["kv_used"]), used[0],
                           f"a 200-token prompt's stats are not above a 12-token prompt's: {got['STAT'][0]!r}")

    def test_50_watchdog_info(self):
        """watchdog: INFO watchdog_s, 1800 by default, and the value the environment asks for."""
        self.assertEqual(self.e.info.get("watchdog_s"), "1800", f"watchdog_s={self.e.info.get('watchdog_s')}")
        # a request longer than the 1 s limit needs a context for its ~4096 prompt tokens and its 600 written ones
        gen = 600
        if self.ctx_train < 4096 + gen + 8:
            self.skipTest(f"the GGUF's {self.ctx_train} positions have no room for a request this long")
        type(self).slow = e = self.start("watchdog", ["--cpu-threads", "1", "--prefill-chunk", "64"],
                                        env={**os.environ, "MAYA_Q4_WATCHDOG_S": "1"},
                                        ctx=min(8192, self.ctx_train))
        self.assertEqual(e.info.get("watchdog_s"), "1", f"watchdog_s={e.info.get('watchdog_s')}")
        # a healthy request slower than the limit, writing a PP line every prefill step and a T per token: no
        # watchdog.  Its whole time passes the limit while every step - one 64-token chunk of prefill, one token of
        # decode - stays well below it: that is what tells a slow request from a hung one.
        ids = [1 + (i % (self.vocab - 2)) for i in range(4096)]
        ends = [int(x) for x in str(e.info.get("eos", "")).split(",") if x.isdigit()]
        bias = "logit_bias=" + ",".join(f"{i}:-100" for i in ends) if ends else ""
        got = e.ask(f"GEN {gen} {bias} {','.join(map(str, ids))}".strip())
        self.assertEqual(len(got["DONE"]), 10, got["DONE"])
        self.assertEqual(len(got["T"]), gen, f"{len(got['T'])} T lines for max_new {gen}")
        # the request outlasted the 1 s limit as a whole ...
        total = float(got["DONE"][2]) + float(got["DONE"][3])
        self.assertGreater(total, 1000.0, f"the request took {total:.0f} ms, not more than the 1 s limit: a watchdog "
                                          "that fires on any request longer than the limit would pass this")
        # ... while no single step came near it
        clock = [float(x.split()[3]) for x in got["PP"]]
        self.assertGreaterEqual(len(clock), 2, f"no two PP lines to time the prefill's steps: {got['PP'][:3]}")
        step = max(b - a for a, b in zip(clock, clock[1:]))
        self.assertLess(step, 500.0, f"a prefill step took {step:.0f} ms of the limit's 1000")
        self.assertLess(float(got["DONE"][3]) / gen, 500.0,
                        f"a decode step took {float(got['DONE'][3]) / gen:.0f} ms of the limit's 1000")
        self.assertIsNone(e.proc.poll(), "the watchdog ended a healthy request")
        self.assertFalse([x for x in e.log_text().splitlines() if x.startswith("maya-qwen4moe: the watchdog:")],
                         e.log_text()[-400:])

    @unittest.skipUnless(hasattr(signal, "SIGSTOP"), "stopping a process needs signal.SIGSTOP (POSIX)")
    def test_51_watchdog_fires(self):
        """watchdog: a request that makes no progress for the limit ends the engine (exit 4, issue #29).

        The engine is stopped (SIGSTOP) with a request in flight, mid-step: its clock runs on, its step does not,
        which is what a hung step looks like from inside.  Stopping the process, not slowing it, keeps the test
        independent of how fast this machine prefills.  The prompt is prefilled in 128-token steps and the signal
        goes out on the first PP line, so seconds of a step are still to come when it lands: the answer cannot
        finish first and leave nothing to stop."""
        type(self).hang = e = self.start("hang", ["--cpu-threads", "1", "--prefill-chunk", "128"],
                                        env={**os.environ, "MAYA_Q4_WATCHDOG_S": "1"})
        ids = [1 + (i % (self.vocab - 2)) for i in range(self.ctx - 300)]
        e.send(f"GEN 8 {','.join(map(str, ids))}")
        # the prompt's first PP line: the engine is inside the next prefill step
        first = e.next(60)
        self.assertTrue(first.startswith("PP "), f"the request's first line is not a PP: {first!r}")
        os.kill(e.proc.pid, signal.SIGSTOP)
        try:
            time.sleep(2.5)
        finally:
            os.kill(e.proc.pid, signal.SIGCONT)
        end = time.monotonic() + FIRE_S
        while e.proc.poll() is None and time.monotonic() < end:
            time.sleep(0.2)
        if e.proc.poll() is None:
            e.proc.kill()
            e.proc.wait(timeout=30)
            self.fail(f"the watchdog did not fire within {FIRE_S:.0f} s after the step stood still for 2.5 s")
        self.assertEqual(e.proc.poll(), 4, f"the watchdog's exit code is {e.proc.poll()}, not 4")
        log = e.log_text()
        self.assertRegex(log, r"maya-qwen4moe: the watchdog: request 1 made no progress for [\d.]+ s")
        self.assertIn("issue #29", log)
        self.assertIn("exit 4", log)
        # nothing more on stdout: no PP line for the step it was in, no T, no DONE (PROTOCOL.md 1.6).  The pump
        # thread ends the queue with None once its read of the pipe sees the end: wait for it, or lines still in
        # the pipe when the engine exits would be enqueued after this loop and pass unseen.
        after = []
        while True:
            try:
                item = e.lines.get(timeout=60)
            except queue.Empty:
                self.fail("the engine's stdout was not closed 60 s after it ended")
            if item is None:
                break
            after.append(item[1])
        self.assertFalse([x for x in after if x.split(" ", 1)[0] in ("PP", "T", "DONE", "ERR")],
                         f"the engine wrote after the watchdog's line: {after[:5]}")

    @unittest.skipUnless(fcntl is not None and hasattr(fcntl, "F_SETPIPE_SZ"),
                         "sizing a pipe needs fcntl.F_SETPIPE_SZ (Linux)")
    def test_52_write_held_up(self):
        """watchdog: the time a write to stdout is held up is not a hang (PROTOCOL.md 1.6).

        The engine's pipe is cut to 4 KiB and left unread: after some 680 T lines the engine waits inside its write,
        so its clock runs past the 1 s limit while its step makes no progress - and it must not end.  Then the pipe
        is drained and the answer must finish normally, with no watchdog line."""
        assert fcntl is not None  # (the decorator skips the platforms that have no F_SETPIPE_SZ)
        log = Path(self.tmp.name) / "engine-held.log"
        lf = open(log, "w", encoding="utf-8")
        p = subprocess.Popen([ENGINE, *self.args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf,
                             text=True, encoding="utf-8", bufsize=1, cwd=self.tmp.name,
                             env={**os.environ, "MAYA_Q4_WATCHDOG_S": "1"})
        try:
            ready, info = None, {}
            for _ in range(1000):
                line = p.stdout.readline()
                if not line or line.startswith("READY"):
                    ready = line
                    break
                if line.startswith("INFO "):
                    info.update(keys_of(line))
            self.assertTrue(ready and ready.startswith("READY"), f"no READY: {log.read_text()[-600:]}")
            fcntl.fcntl(p.stdout.fileno(), fcntl.F_SETPIPE_SZ, 4096)
            ends = [int(x) for x in str(info.get("eos", "")).split(",") if x.isdigit()]
            bias = "logit_bias=" + ",".join(f"{i}:-100" for i in ends) if ends else ""
            p.stdin.write(f"GEN 800 {bias} {','.join(map(str, self.prompt))}".strip() + "\n")
            p.stdin.flush()
            # nobody reads stdout: the 4 KiB pipe fills and the engine waits inside write
            wchan = Path(f"/proc/{p.pid}/wchan")
            first, end = None, time.monotonic() + 20.0
            while time.monotonic() < end:
                time.sleep(0.25)
                try:
                    w = wchan.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    w = ""
                if "pipe_write" in w:
                    first = first or time.monotonic()
                    if time.monotonic() - first > 2.5:   # (the limit is 1 s of no progress)
                        break
            if Path("/proc/self/wchan").exists():
                self.assertIsNotNone(first, "the engine's write never blocked (4 KiB and 800 T lines should not "
                                            "fit): the held-up path was not exercised")
            self.assertIsNone(p.poll(), "the watchdog ended the engine while its stdout was held up")
            self.assertNotIn("maya-qwen4moe: the watchdog:", log.read_text(encoding="utf-8", errors="replace"))
            lines: queue.Queue = queue.Queue()

            def pump():
                for line in p.stdout:
                    lines.put(line.rstrip("\r\n"))
                lines.put(None)
            threading.Thread(target=pump, daemon=True).start()
            tokens, done, end = 0, None, time.monotonic() + 600
            while time.monotonic() < end:
                try:
                    line = lines.get(timeout=60)
                except queue.Empty:
                    self.fail(f"the engine said nothing for 60 s; log {log}")
                if line is None:
                    break
                head = line.split(" ", 1)[0]
                if head == "T":
                    tokens += 1
                elif head == "DONE":
                    done = line.split()[1:]
                    break
            self.assertIsNotNone(done, f"no DONE (exit code {p.poll()}); log {log.read_text()[-500:]}")
            self.assertEqual(len(done), 10, done)
            self.assertEqual(int(done[0]), tokens, "DONE's generated is not the number of T lines")
            self.assertEqual(int(done[0]), 800, f"the answer was cut at {done[0]} tokens ({done[4]})")
            self.assertNotIn("maya-qwen4moe: the watchdog:", log.read_text(encoding="utf-8", errors="replace"))
        finally:
            try:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
            except OSError:
                pass
            try:
                p.wait(timeout=QUIT_S + 10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=30)
            lf.close()


if __name__ == "__main__":
    unittest.main()
