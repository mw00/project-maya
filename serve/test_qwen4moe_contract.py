# Project Maya - qwen4moe
"""serve/test_qwen4moe_contract.py - the serve contract of maya-qwen4moe: the day-one subset of
docs/qwen4moe/PROTOCOL.md (its section 10.2, D1-D12), item by item as its section 11 lists them.  Opt-in: it needs
the engine and a Qwen4 MoE GGUF (a tiny one from tools/qwen4/make_tiny_gguf.py is enough - the CPU path):

    MAYA_TEST_Q4_ENGINE=build/maya-qwen4moe MAYA_TEST_Q4_GGUF=/path/to/q4tiny-full.gguf \\
        python -m unittest serve.test_qwen4moe_contract -v

Optional: MAYA_TEST_CONTEXT (default: the GGUF's context_length, at most 4096), MAYA_TEST_READY_S (how long a start
may take, default 300), MAYA_TEST_ARGS (more engine arguments), MAYA_TEST_LOG (keep the engine log there; it is
opened for append, as the server opens a config's log), MAYA_ENGINE_QUIT_S (50, as the server),
MAYA_TEST_Q4_EOF=0 (leave out the second start, whose stdin ends during a request),
MAYA_TEST_Q4_BACKEND=cuda (the same contract on another backend: cpu, cuda, hip or sycl - the engine's --backend).

Without MAYA_TEST_Q4_ENGINE and MAYA_TEST_Q4_GGUF every test is skipped.  The engine never tokenizes, and neither
does this test: its prompts are ids picked from the GGUF's own vocabulary, and the end ids, </think> and the
vocabulary size come from the GGUF's header, read by the small reader below (the key/value section only).
The engine is started as the server starts it (`--serve` twice: the server's and the config's), in a scratch
folder, so whatever it writes stays out of the repository.  A few tests start more engines on the same GGUF (another
prompt step, a non-ASCII model path, no restore points, GLM's flags, a closed stdout, reuse off, the kept
conversations' file) and on header-only GGUFs written here (Qwen3.8 refused, Qwen4's signals); each has its own log
in the scratch folder.
"""
from __future__ import annotations

import array
import filecmp
import json
import os
import queue
import re
import select
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

ENGINE = os.environ.get("MAYA_TEST_Q4_ENGINE", "")
GGUF = os.environ.get("MAYA_TEST_Q4_GGUF", "")
READY_S = float(os.environ.get("MAYA_TEST_READY_S", "300"))
QUIT_S = float(os.environ.get("MAYA_ENGINE_QUIT_S", "50") or 50)
LINE_S = 180.0              # the longest silence a request may have here (the server's watchdog allows 90 s of it)
# STOP / PAUSE / WRAP / QUIT act "at the next step" (PROTOCOL.md 5.1): a token or two already under way may still come.
# Counted in time, not tokens, so a tiny model's thousands of tokens a second and a big one's few both fit: at most
# LATE_N T lines may come later than LATE_S after the line was sent, and the DONE within REACT_S
LATE_S = float(os.environ.get("MAYA_TEST_LATE_S", "1.0"))
LATE_N = 2
REACT_S = float(os.environ.get("MAYA_TEST_REACT_S", "10"))
ERR_DONE_S = 0.5            # the server's wait for the DONE after an ERR (PROTOCOL.md 4.9)
CTX_SLACK = 8               # the server's room check: len(ids) + max_new + 8 <= context (PROTOCOL.md 1.4)
REF_N = 32                  # the reference answer's length (greedy, end ids banned)

# PROTOCOL.md 2 and 10.2 (D2): the keys qwen4moe sends from day one, and the names the server keeps for itself
DAY_ONE_INFO = ("engine", "engine_kind", "arch", "context", "kv", "experts", "expert_slots", "ram_slots", "vision",
                "spec", "mtp", "cpu_threads", "backend", "logit_bias", "logprobs", "eos")
RESERVED_INFO = ("model", "model_label", "max_context", "images", "maya_version", "trained_context", "dspark",
                 "speculation", "version")
SPEC_CHOICES = ("off", "mtp", "lookup", "mtp+lookup")
TEXT_ONLY_VISION = ("none", "0", "off")
# PROTOCOL.md 9.2 / 9.4: the prefixes --report has to keep for qwen4moe
REPORT_Q4 = re.compile(r"^maya-qwen4moe:|^qwen4moe ")
SERVE_LINE = re.compile(r"^qwen4moe serve: prompt \d+ tokens", re.M)
QWEN4_LINE = re.compile(r"^maya-qwen4moe: .* is Qwen4, decided by ", re.M)   # plan 2.3: the deciding signal
EOG_GOLDENS = ROOT / "tests" / "qwen4moe" / "eog_goldens.json"   # llama.cpp's end sets for the tiny GGUFs
VISION_DIR = ROOT / "tests" / "qwen4moe" / "vision"             # the tiny tower and libmtmd's own dumps (plan 1.2b)
MMPROJ_TINY = VISION_DIR / "mmproj-q4vis-tiny-f32.gguf"   # patch 4, merge 2, rows 64 wide (q4tiny-full's n_embd)
# GLM's flags, as the Models page writes them into a config it takes for GLM's (serve/models.py): PROTOCOL.md 1.1
GLM_FLAGS = (("--vram-reserve-mib", "512"), ("--expert-cache", "auto"), ("--kv-streaming", "off"),
             ("--kv-resident", "2"), ("--dflash", "draft.gguf"))
try:                                                   # tools/maya_bench.py: --bench reads the drafting choice so
    from maya_bench import DRAFT_LINE
except Exception:  # noqa: BLE001 - the same pattern, should the tool not import here
    DRAFT_LINE = re.compile(r"^(?:INFO )?drafting: (.+?)(?: - |, \d|$)")


def kv(line: str) -> dict:
    return dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)


# ------------------------------------------------------------------ the Q4O1 dumps of the vision fixtures
def q4o_read(path) -> dict:
    """The named arrays of a Q4O1 file (tests/qwen4moe/q4o.h): name -> (dtype, dims, values)."""
    data = Path(path).read_bytes()
    if data[:4] != b"Q4O1":
        raise ValueError(f"{path} is not a Q4O1 dump")
    count, = struct.unpack_from("<I", data, 4)
    at = 8
    out = {}
    for _ in range(count):
        name_len, = struct.unpack_from("<I", data, at)
        at += 4
        name = data[at:at + name_len].decode()
        at += name_len
        dtype, ndim = struct.unpack_from("<II", data, at)
        at += 8
        dims = struct.unpack_from(f"<{ndim}Q", data, at) if ndim else ()
        at += 8 * ndim
        n = 1
        for d in dims:
            n *= d
        elem = {0: 4, 1: 4, 2: 8}[dtype]
        raw = data[at:at + n * elem]
        at += n * elem
        out[name] = (dtype, dims, struct.unpack(f"<{n}{'f' if dtype == 0 else 'i' if dtype == 1 else 'q'}", raw)
                     if n else ())
    return out


# ------------------------------------------------------------------ the GGUF header (key/value section only)
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9


class _Header:
    """Reads a little-endian GGUF file's key/value section (versions 2 and 3); the tensor data is never read."""

    def __init__(self, f):
        self.f = f

    def take(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("the GGUF header ends early")
        return b

    def num(self, code: str):
        return struct.unpack("<" + code, self.take(struct.calcsize("<" + code)))[0]

    def text(self) -> str:
        return self.take(self.num("Q")).decode("utf-8", "replace")

    def value(self, vtype: int):
        if vtype in _SCALAR:
            return self.num(_SCALAR[vtype])
        if vtype == _STRING:
            return self.text()
        if vtype == _ARRAY:
            etype, n = self.num("I"), self.num("Q")
            if etype in _SCALAR:
                code = _SCALAR[etype]
                return list(struct.unpack("<%d%s" % (n, code), self.take(n * struct.calcsize("<" + code))))
            return [self.value(etype) for _ in range(n)]
        raise ValueError(f"GGUF value type {vtype} is not one this reader knows")


def gguf_metadata(path) -> dict:
    """The GGUF's key/value pairs: {key: int | float | bool | str | list}."""
    with open(path, "rb") as f:
        h = _Header(f)
        if h.take(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = h.num("I")
        if version not in (2, 3):
            raise ValueError(f"{path}: GGUF version {version} (this reader knows 2 and 3, little-endian)")
        h.num("Q")                                     # (the tensor count)
        md = {}
        for _ in range(h.num("Q")):
            key = h.text()
            md[key] = h.value(h.num("I"))
        return md


def write_gguf_header(path, kvs) -> None:
    """A GGUF v3 file of key/value pairs and no tensor: kvs [(key, str | int)], an int written as uint32."""
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, 0, len(kvs))
    for key, value in kvs:
        k = key.encode("utf-8")
        out += struct.pack("<Q", len(k)) + k
        if isinstance(value, str):
            b = value.encode("utf-8")
            out += struct.pack("<IQ", _STRING, len(b)) + b
        else:
            out += struct.pack("<II", 4, value)
    out += bytes(-len(out) % 32)                       # (the data section's alignment: none follows)
    Path(path).write_bytes(bytes(out))


def write_controlvector(path, n_embd: int, layers, direction=None) -> None:
    """A control vector GGUF (llama.cpp's format: general.architecture controlvector, direction.<l> of F32 [n_embd]),
    one tensor per layer, all holding `direction`."""
    direction = direction or [0.5 * ((j % 5) - 2) for j in range(n_embd)]
    kvs = (("general.architecture", "controlvector"), ("general.name", "contract direction"))
    out = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(layers), len(kvs))
    for key, value in kvs:
        k, b = key.encode("utf-8"), value.encode("utf-8")
        out += struct.pack("<Q", len(k)) + k + struct.pack("<IQ", _STRING, len(b)) + b
    stride = 4 * n_embd + (-4 * n_embd) % 32                 # every tensor starts on the data section's alignment
    off = 0
    for layer in layers:
        name = f"direction.{layer}".encode("utf-8")
        out += struct.pack("<Q", len(name)) + name + struct.pack("<IQ", 1, n_embd)
        out += struct.pack("<IQ", 0, off)                    # F32; the tensor's offset in the data section
        off += stride
    out += bytes(-len(out) % 32)
    for _ in layers:
        out += struct.pack("<%df" % n_embd, *direction) + bytes((-4 * n_embd) % 32)
    Path(path).write_bytes(bytes(out))


def golden_end_set(path):
    """llama.cpp's end set for this GGUF when tests/qwen4moe/eog_goldens.json has the file as it is (sorted ids), or
    None."""
    try:
        cases = json.loads(EOG_GOLDENS.read_text(encoding="utf-8"))["cases"]
    except (OSError, ValueError, KeyError):
        return None
    for c in cases:
        if any(k in c for k in ("remove", "set_u32", "set_str", "texts")):
            continue
        f = ROOT / c["file"]
        try:
            same = os.path.samefile(f, path) or (f.stat().st_size == Path(path).stat().st_size and
                                                 filecmp.cmp(f, path, shallow=False))
        except OSError:
            continue
        if same:
            return sorted(c["eog"])
    return None


class Vocab:
    """What the test needs from the GGUF: the architecture, the expert count, the trained context, the vocabulary
    size, the end ids (PROTOCOL.md 4.4: llama.cpp's end-of-generation set; the test takes the engine's INFO eos=, and
    without it eos / eot / eom and the ids of <|im_end|>, <|endoftext|> and the FIM texts), </think>, and ordinary
    ids to build prompts from."""

    END_TEXTS = ("<|im_end|>", "<|endoftext|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>")
    NAMES = ("<|im_start|>", "<think>", "</think>") + END_TEXTS

    def __init__(self, path):
        md = gguf_metadata(path)
        self.arch = str(md.get("general.architecture", ""))
        self.n_expert = md.get(f"{self.arch}.expert_count")
        self.ctx_train = md.get(f"{self.arch}.context_length")
        tokens = md.get("tokenizer.ggml.tokens") or []
        self.n_vocab = len(tokens)
        self.ids: dict[str, int] = {}
        for i, s in enumerate(tokens):
            if s in self.NAMES and s not in self.ids:
                self.ids[s] = i
        self.eos = md.get("tokenizer.ggml.eos_token_id")
        named = [md.get(f"tokenizer.ggml.{k}_token_id") for k in ("eos", "eot", "eom")]
        self.end = {i for i in named if isinstance(i, int) and 0 <= i < self.n_vocab} | \
                   {self.ids[s] for s in self.END_TEXTS if s in self.ids}
        self.split = int(md.get("split.count", 1) or 1)
        self.think_end = self.ids.get("</think>")
        types = md.get("tokenizer.ggml.token_type") or []
        special = set(self.ids.values()) | self.end
        normal = [i for i in range(self.n_vocab)
                  if (not types or (i < len(types) and types[i] == 1)) and i not in special]
        self.words = normal[32:] if len(normal) > 64 else normal   # (past the first byte pieces)
        if not self.words:
            raise ValueError(f"{path}: no ordinary token in its vocabulary to build prompts from")

    def run_of(self, n: int, start: int) -> list[int]:
        """n ordinary ids, a fixed walk through the vocabulary from `start`."""
        w = self.words
        return [w[(start + 7 * k) % len(w)] for k in range(n)]

    def chat_prompt(self) -> list[int]:
        """A chat turn's shape in ids: <|im_start|> text <|im_end|> <|im_start|> text <think> (the prompt ends inside
        the reasoning, as the server's do with thinking on); the specials the vocabulary lacks are left out."""
        s, e, t = (self.ids.get(x) for x in ("<|im_start|>", "<|im_end|>", "<think>"))
        head = [s] if s is not None else []
        return head + self.run_of(24, 0) + ([e] if e is not None else []) + head + self.run_of(3, 101) + \
            ([t] if t is not None else [])


# ------------------------------------------------------------------ the contract
@unittest.skipUnless(ENGINE and GGUF, "set MAYA_TEST_Q4_ENGINE and MAYA_TEST_Q4_GGUF to run the maya-qwen4moe "
                                      "contract test (docs/qwen4moe/PROTOCOL.md section 11)")
class Qwen4moeContract(unittest.TestCase):
    """One engine for the class, started as the server starts it; the tests run in name order and share its state
    (PROTOCOL.md 11: each test names the day-one items of 10.2 it checks)."""

    @classmethod
    def setUpClass(cls):
        cls.v = Vocab(GGUF)
        ctx = os.environ.get("MAYA_TEST_CONTEXT")
        cls.context = int(ctx) if ctx else min(4096, int(cls.v.ctx_train or 4096))
        cls.prompt = cls.v.chat_prompt()
        cls.other = cls.v.run_of(16, 257)              # shares nothing with the prompt (its first id differs)
        if cls.other[0] == cls.prompt[0]:
            cls.other = cls.other[1:] + cls.other[:1]
        cls.ref = None
        cls.tmp = tempfile.TemporaryDirectory()
        cls.log_path = Path(os.environ.get("MAYA_TEST_LOG") or Path(cls.tmp.name) / "engine.log")
        cls.args = [ENGINE, "--serve", "--serve", "--model", GGUF, "--max-context", str(cls.context)]
        backend = os.environ.get("MAYA_TEST_Q4_BACKEND")  # the same contract on a GPU backend (cuda, hip, sycl)
        if backend:
            cls.args += ["--backend", backend]
        cls.args += shlex.split(os.environ.get("MAYA_TEST_ARGS", ""))
        cls.extra = []                                 # (the other engines started: [(process, log file)])
        cls.proc, cls.lines, cls.log, cls.log_start = cls.start()
        cls.ready, cls.before, cls.info, cls.info_lines = cls.wait_ready(cls.lines)
        cls.end = set(cls.v.end)
        if "eos" in cls.info:                          # (the engine's own end set, when it says it: 4.4)
            try:
                cls.end = {int(x) for x in str(cls.info["eos"]).split(",") if x != ""}
            except ValueError:
                pass

    @classmethod
    def start(cls):
        log = open(cls.log_path, "a", encoding="utf-8")
        log_start = cls.log_path.stat().st_size
        proc = subprocess.Popen(cls.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                encoding="utf-8", bufsize=1, cwd=cls.tmp.name)
        lines: queue.Queue = queue.Queue()

        def pump():
            for line in proc.stdout:
                lines.put((time.monotonic(), line.rstrip("\r\n")))
            lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        return proc, lines, log, log_start

    @staticmethod
    def wait_ready(lines):
        """(the READY line or None, the stdout lines before it, the INFO keys, the INFO lines)."""
        ready, before, info, info_lines = None, [], {}, []
        end = time.monotonic() + READY_S
        while time.monotonic() < end:
            try:
                item = lines.get(timeout=1)
            except queue.Empty:
                continue
            if item is None:
                break
            line = item[1]
            if line.startswith("READY"):
                ready = line
                break
            before.append(line)
            if line.startswith("INFO "):
                info_lines.append(line)
                info.update(kv(line))
        return ready, before, info, info_lines

    @classmethod
    def tearDownClass(cls):
        for p in (cls.proc, getattr(cls, "proc2", None), *(x[0] for x in cls.extra)):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait(timeout=30)
        for p, _ in cls.extra:
            try:
                if p.stdin is not None:
                    p.stdin.close()
            except (OSError, ValueError):
                pass
        cls.log.close()
        if getattr(cls, "log2", None):
            cls.log2.close()
        for _, log in cls.extra:
            log.close()
        cls.tmp.cleanup()

    def spawn(self, name: str, args, env=None):
        """Another engine (args as given, its own log in the scratch folder): (process, its stdout lines, log path).
        Ended in tearDownClass when a test leaves it running."""
        log_path = Path(self.tmp.name) / f"engine-{name}.log"
        log = open(log_path, "a", encoding="utf-8")
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                                encoding="utf-8", bufsize=1, cwd=self.tmp.name, env=env)
        type(self).extra.append((proc, log))
        lines: queue.Queue = queue.Queue()

        def pump():
            for line in proc.stdout:
                lines.put((time.monotonic(), line.rstrip("\r\n")))
            lines.put(None)
        threading.Thread(target=pump, daemon=True).start()
        return proc, lines, log_path

    def spawn_ready(self, name: str, args, env=None):
        """spawn(), then its READY (the test fails without one): (process, lines, log path)."""
        proc, lines, log_path = self.spawn(name, args, env)
        ready, before, _, _ = self.wait_ready(lines)
        if ready is None:
            self.fail(f"{name}: no READY within {READY_S:.0f} s (exit code {proc.poll()}); stdout {before[-5:]}; log "
                      f"{log_path}: {log_path.read_text(encoding='utf-8', errors='replace')[-800:]}")
        return proc, lines, log_path

    def quit(self, proc, what: str):
        """QUIT to another engine between requests: exit code 0."""
        self.send("QUIT", proc)
        try:
            rc = proc.wait(timeout=QUIT_S + 10)
        except subprocess.TimeoutExpired:
            self.fail(f"{what}: QUIT did not end the engine within {QUIT_S + 10:.0f} s")
        self.assertEqual(rc, 0, f"{what}: exit code {rc} after QUIT")

    # ---------------------------------------------------------------- helpers
    def setUp(self):
        if self.ready is None:
            self.fail(f"no READY within {READY_S:.0f} s; stdout {self.before[-5:]}; log {self.log_path}")

    def send(self, text: str, proc=None):
        proc = proc or self.proc
        try:
            proc.stdin.write(text + "\n")
            proc.stdin.flush()
        except OSError as e:
            self.fail(f"the engine's stdin is closed ({e}); exit code {proc.poll()}, log {self.log_path}")

    def read(self, timeout: float = LINE_S, lines=None):
        """(time, line) of the next stdout line."""
        try:
            item = (lines or self.lines).get(timeout=timeout)
        except queue.Empty:
            self.fail(f"the engine said nothing for {timeout:.0f} s")
        if item is None:
            self.fail(f"the engine ended (exit code {self.proc.poll()}); log: {self.log_path}")
        return item

    def quiet(self, s: float = 0.5) -> list:
        """The lines that come in the next s seconds (none, for an engine that ignores what it was sent)."""
        time.sleep(s)
        got = []
        while True:
            try:
                item = self.lines.get_nowait()
            except queue.Empty:
                return got
            if item is None:
                self.fail(f"the engine ended (exit code {self.proc.poll()}); log: {self.log_path}")
            got.append(item[1])

    def keys(self, *more: str, ban=(), noend: bool = True, bias=None) -> str:
        """A request's keys: logit_bias as the server writes it (ids sorted, %g; the end ids banned unless noend is
        False, so an answer runs to max_new) and the rest as given."""
        b = {i: -100.0 for i in (self.end if noend else ())}
        b.update({i: -100.0 for i in ban})
        b.update(bias or {})
        head = ["logit_bias=" + ",".join(f"{i}:{x:g}" for i, x in sorted(b.items()))] if b else []
        return " ".join(head + [m for m in more if m])

    def gen(self, max_new: int, keys: str = "", ids=None, on_token=None, allow_err: bool = False, raw=None,
            then=None, lines=None, proc=None, on_line=None) -> dict:
        """One request -> {"T": ids, "PP"/"STAT"/"NOTE"/"LP"/"other": lines, "ERR": [(time, line)], "order": the
        line types in order, "DONE": its fields, "done_t", "sent_t"}.  raw: the request line as given; then: lines
        sent in the same write after it; on_token(n, tokens) after the n-th T; on_line(type, line) after every line;
        proc / lines: another engine's (spawn())."""
        ids = self.prompt if ids is None else ids
        line = raw if raw is not None else \
            f"GEN {max_new}{(' ' + keys) if keys else ''} {','.join(map(str, ids))}"
        got = {"T": [], "T_t": [], "PP": [], "STAT": [], "NOTE": [], "LP": [], "ERR": [], "other": [], "order": [],
               "sent_t": time.monotonic()}
        self.send("\n".join([line, *(then or [])]), proc)
        while True:
            t, line = self.read(lines=lines)
            head = line.split(" ", 1)[0]
            got["order"].append(head)
            if on_line:
                on_line(head, line)
            if head == "T":
                f = line.split()
                self.assertEqual(len(f), 2, f"a T line with other than one id (one conversation): {line!r}")
                got["T"].append(int(f[1]))
                got["T_t"].append(t)
                if on_token:
                    on_token(len(got["T"]), got["T"])
            elif head in ("PP", "STAT", "NOTE", "LP"):
                got[head].append(line)
            elif head == "ERR":
                got["ERR"].append((t, line))
                if not allow_err:
                    self.fail("ERR from the engine: " + line)
            elif head == "DONE":
                got["DONE"], got["done_t"] = line.split()[1:], t
                return got
            else:
                got["other"].append(line)

    def check(self, got: dict, ids, max_new: int) -> dict:
        """PROTOCOL.md 4.1-4.8 for an answered request: its PP lines, T lines, STAT and the 10-field DONE."""
        d = got["DONE"]
        self.assertEqual(len(d), 10, f"DONE has {len(d)} fields: {d}")
        generated, prompt, finish = int(d[0]), int(d[1]), d[4]
        prompt_ms, decode_ms = float(d[2]), float(d[3])
        acc, off, reused, hits, lookups = map(int, d[5:])
        self.assertIn(finish, ("stop", "length", "cancel"))
        self.assertEqual(generated, len(got["T"]), "DONE's generated is not the number of T lines")
        self.assertEqual(prompt, len(ids), "DONE's prompt_tokens is not len(ids)")
        self.assertGreaterEqual(prompt_ms, 0.0)
        self.assertGreaterEqual(decode_ms, 0.0)
        self.assertLessEqual(acc, off)
        self.assertLessEqual(hits, lookups)
        self.assertTrue(0 <= reused <= prompt, f"reused {reused} of a {prompt}-token prompt")
        self.assertTrue(all(0 <= t < self.v.n_vocab for t in got["T"]), got["T"])
        self.assertFalse(got["ERR"], got["ERR"])
        if finish == "length":
            self.assertEqual(generated, max_new, "finish length before max_new tokens")
        else:
            self.assertLessEqual(generated, max_new)
        ends = [i for i, t in enumerate(got["T"]) if t in self.end]
        if finish == "stop":
            self.assertEqual(ends, [generated - 1],
                             f"finish stop: the last T (only) must be an end id {sorted(self.end)}")
        else:
            self.assertEqual(ends, [], f"an end id was written and the request went on ({finish})")
        order = got["order"]
        if got["T"]:
            self.assertTrue(got["PP"], "no PP line before the tokens")
            last_pp = max(i for i, h in enumerate(order) if h == "PP")
            self.assertLess(last_pp, order.index("T"), "a PP line after the first T")
        for line in got["PP"]:
            f = line.split()
            self.assertEqual(len(f), 6, f"PP with {len(f) - 1} values (read total ms tok_s reuse): {line}")
            int(f[1]), int(f[2]), float(f[3]), float(f[4]), int(f[5])
            self.assertEqual(int(f[2]), len(ids), f"PP's total is not len(ids): {line}")
        if got["T"]:
            f = got["PP"][-1].split()
            self.assertEqual(int(f[1]), len(ids), f"the last PP before the tokens has read < total: {f}")
            self.assertEqual(int(f[5]), reused, "PP's reuse is not DONE's reused")
        if generated >= 8:
            stats = [kv(s) for s in got["STAT"]]
            self.assertTrue(stats, "no STAT line in 8 or more tokens")
            for k in ("tok_s", "ms_tok"):
                self.assertIn(k, stats[-1], got["STAT"][-1])
                float(stats[-1][k])
        return {"generated": generated, "finish": finish, "reused": reused}

    def refused(self, got: dict, n_ids=None, what: str = ""):
        """PROTOCOL.md 4.9: ERR, then (only STAT / NOTE between) a DONE ... cancel within ERR_DONE_S; nothing read."""
        self.assertTrue(got["ERR"], f"{what}: no ERR")
        self.assertFalse(got["T"], f"{what}: tokens after a refusal")
        self.assertFalse(got["PP"], f"{what}: a PP line (the prompt was read) before the refusal")
        order = [h for h in got["order"] if h not in ("STAT", "NOTE")]
        self.assertEqual(order[-2:], ["ERR", "DONE"], f"{what}: the DONE must follow its ERR: {got['order']}")
        self.assertLess(got["done_t"] - got["ERR"][-1][0], ERR_DONE_S, f"{what}: the DONE came too late after ERR")
        d = got["DONE"]
        self.assertEqual(len(d), 10, f"{what}: DONE has {len(d)} fields: {d}")
        self.assertEqual(d[4], "cancel", f"{what}: {d}")
        self.assertEqual(int(d[0]), 0, f"{what}: {d}")
        if n_ids is not None:
            self.assertIn(int(d[1]), (n_ids, 0), f"{what}: DONE's prompt_tokens {d[1]}")

    def after(self, n: int, line: str, sent: dict, more=None):
        """on_token for gen(): send `line` after the n-th T (once), keeping when in sent["t"]; more(k, tokens) on
        every T."""
        def on_token(k, toks):
            if k == n and "t" not in sent:
                sent["t"] = time.monotonic()
                self.send(line)
            if more:
                more(k, toks)
        return on_token

    def prompt_end(self, got: dict, sent: dict, what: str):
        """The request ended soon after the control line: at most LATE_N tokens later than LATE_S, DONE within
        REACT_S (PROTOCOL.md 5.1, 5.3)."""
        self.assertIn("t", sent, f"{what}: the line was never sent (the request ended first)")
        late = sum(1 for t in got["T_t"] if t - sent["t"] > LATE_S)
        self.assertLessEqual(late, LATE_N, f"{what}: {late} tokens came later than {LATE_S} s after it")
        self.assertLess(got["done_t"] - sent["t"], REACT_S, f"{what}: the DONE came {got['done_t'] - sent['t']:.1f} s "
                                                             "after it")

    def reference(self) -> list[int]:
        """The prompt's greedy answer with the end ids banned (REF_N tokens): what the checks compare with."""
        if self.ref is None:
            got = self.gen(REF_N, self.keys())
            self.check(got, self.prompt, REF_N)
            type(self).ref = got["T"]
        return self.ref

    def log_text(self) -> str:
        self.log.flush()
        with open(self.log_path, "rb") as f:
            f.seek(self.log_start)
            return f.read().decode("utf-8", "replace")

    # ---------------------------------------------------------------- start (D1-D3)
    def test_01_ready(self):
        """11.1 [D1, D2] READY <N> stop pause, nothing else; before it only NOTE / INFO / VRAM lines."""
        f = self.ready.split()
        self.assertEqual(int(f[1]), self.context, "READY's context is not --max-context")
        self.assertIn("stop", f[2:])
        self.assertIn("pause", f[2:])
        self.assertEqual([x for x in f[2:] if x not in ("stop", "pause")], [],
                         "READY flags other than stop / pause (multi= needs --parallel, later)")
        odd = [x for x in self.before if not x.startswith(("NOTE ", "INFO ", "VRAM "))]
        self.assertFalse(odd, f"stdout lines before READY that are not NOTE / INFO / VRAM: {odd[:5]}")

    def test_02_info(self):
        """11.2 [D2] the day-one INFO keys and their values."""
        missing = [k for k in DAY_ONE_INFO if k not in self.info]
        self.assertFalse(missing, f"INFO lacks {missing}: {self.info}")
        for line in self.info_lines:
            bad = [x for x in line.split()[1:] if "=" not in x or x.startswith("=")]
            self.assertFalse(bad, f"INFO tokens that are not key=value: {bad} in {line!r}")
        reserved = [k for k in RESERVED_INFO if k in self.info]
        self.assertFalse(reserved, f"INFO sends names the server keeps for itself: {reserved}")
        i = self.info
        self.assertEqual(i["engine_kind"], "qwen4moe")
        self.assertFalse(re.fullmatch(r"-?\d+", i["engine"]), "engine= all digits is read as an int")
        self.assertEqual(i["arch"], self.v.arch, "arch is not the GGUF's general.architecture")
        self.assertEqual(int(i["context"]), self.context)
        self.assertIn(i["kv"], ("f16", "q8"))
        # (the backend this start runs on: the server's qwen4moeOnCpu reads it for the Monitor's and the Settings'
        #  cache and expert figures - the CPU of this test build, which carries no GPU backend)
        self.assertEqual(i["backend"], "cpu")
        for k in ("experts", "expert_slots", "ram_slots", "cpu_threads", "mtp", "logit_bias"):
            self.assertRegex(i[k], r"^\d+$", k)
        experts = int(i["experts"])
        self.assertGreater(experts, 0)
        if isinstance(self.v.n_expert, int) and self.v.n_expert > 0:
            self.assertEqual(experts % self.v.n_expert, 0, f"experts {experts} is not layers x {self.v.n_expert}")
        self.assertLessEqual(int(i["expert_slots"]) + int(i["ram_slots"]), experts)
        if int(i["expert_slots"]) == 0:                # (the CPU path: every expert in RAM, none read from the SSD)
            self.assertEqual(int(i["ram_slots"]), experts)
        self.assertGreater(int(i["cpu_threads"]), 0)
        self.assertEqual(i["logit_bias"], "1")
        self.assertIn(i["vision"], TEXT_ONLY_VISION + ("qwen4moe",))
        self.assertIn(i["spec"], SPEC_CHOICES)
        self.assertIn(i["mtp"], ("0", "1"))
        self.assertRegex(i["logprobs"], r"^\d+$")
        self.assertGreaterEqual(int(i["logprobs"]), 1, "INFO logprobs=0: no LP lines (day one: 20)")
        ids = [x for x in str(i["eos"]).split(",") if x != ""]
        self.assertTrue(ids and all(re.fullmatch(r"\d+", x) for x in ids), f"eos={i['eos']}")
        self.assertTrue(all(int(x) < self.v.n_vocab for x in ids), f"eos={i['eos']}")
        if "--eos" not in self.args:                   # (PROTOCOL.md 4.4: llama.cpp's end set)
            got = sorted(int(x) for x in ids)
            if isinstance(self.v.eos, int):
                self.assertIn(self.v.eos, got, "INFO eos= lacks the GGUF's eos_token_id")
            texts = {s: self.v.ids[s] for s in Vocab.END_TEXTS if s in self.v.ids}
            self.assertFalse({s: t for s, t in texts.items() if t not in got},
                             f"INFO eos={i['eos']} lacks ids of llama.cpp's end set")
            golden = golden_end_set(GGUF)
            if golden is not None:
                self.assertEqual(got, golden, "INFO eos= is not llama.cpp's end set for this GGUF "
                                              "(tests/qwen4moe/eog_goldens.json)")

    def test_02b_steering(self):
        """PARITY.md rows control-vectors and ablation (PROTOCOL.md 2, 3.2): with a direction loaded, INFO says
        cvec=1 / ablate=1 ablate_default=0, the request keys cvec=0|1 and ablate=0|1 are taken, and a cvec=2 is
        refused."""
        n_embd = int(gguf_metadata(GGUF)["qwen4exp.embedding_length"])
        cv = Path(self.tmp.name) / "refusal-direction.gguf"
        write_controlvector(cv, n_embd, [1])                 # one direction: --ablate takes it without --ablate-layer
        proc, lines, log_path = self.spawn("steering", [
            ENGINE, "--serve", "--serve", "--model", GGUF, "--max-context", str(self.context),
            "--control-vector-scaled", f"{cv}:1", "--cvec-mode", "project",
            "--ablate", str(cv), "--ablate-default", "off"])
        ready, before, info, _ = type(self).wait_ready(lines)
        self.assertIsNotNone(ready, f"the steering engine: no READY; stdout {before[-5:]}; log {log_path}")
        self.assertEqual(info.get("cvec"), "1", f"INFO cvec: {info.get('cvec')!r}")
        self.assertEqual((info.get("ablate"), info.get("ablate_default")), ("1", "0"), info)
        for keys in ("cvec=1", "cvec=0", "ablate=1", "ablate=0", "cvec=0 ablate=0", "cvec=1 ablate=1"):
            got = self.gen(1, self.keys(keys), proc=proc, lines=lines)
            self.assertEqual(len(got["T"]), 1, f"{keys}: {got['order']}")
        bad = self.gen(1, self.keys("cvec=2"), proc=proc, lines=lines, allow_err=True)
        self.assertTrue(bad["ERR"] and "cvec=2" in bad["ERR"][0][1], f"cvec=2 was not refused: {bad['ERR']}")
        after = self.gen(1, self.keys("cvec=1"), proc=proc, lines=lines)   # (a refusal leaves the engine as it was)
        self.assertEqual(len(after["T"]), 1, f"after cvec=2 was refused: {after['order']}")
        self.quit(proc, "the steering engine")

    def test_03_start_log(self):
        """11.3 [D3] the start's log: the first line, the drafting line, `session is up`; the report's prefix."""
        text = self.log_text()
        lines = [x for x in text.splitlines() if x.strip()]
        self.assertTrue(lines, f"nothing in the log since this start ({self.log_path})")
        self.assertTrue(lines[0].startswith("maya-qwen4moe: "), f"the start's first log line: {lines[0]!r}")
        drafting = [m.group(1) for m in map(DRAFT_LINE.match, lines) if m]
        self.assertTrue(drafting, "no 'drafting: <choice> - <why>' line (tools/maya_bench.py reads it)")
        if self.info.get("spec") == "off":
            self.assertEqual(drafting[-1], "off", f"INFO spec=off but the log says drafting: {drafting[-1]}")
        self.assertTrue(any("session is up" in x for x in lines), "no 'session is up' line before READY")
        self.assertRegex(text, QWEN4_LINE, "no 'maya-qwen4moe: <file> is Qwen4, decided by ...' line (plan 2.3)")
        self.assertRegex(text, r"MAYA_Q4_SNAPSHOT_MIB=\d+", "the restore points' byte budget is not in the log")
        self.assertTrue(any(REPORT_Q4.search(x) for x in lines), "no line --report would keep for qwen4moe")
        for where in ("maya", "serve.server"):             # (once REPORT_LINES knows qwen4moe's prefix: Step 7)
            try:
                rl = __import__(where, fromlist=["REPORT_LINES"]).REPORT_LINES
            except Exception:  # noqa: BLE001 - not importable here: nothing to compare with
                continue
            if rl.search("maya-qwen4moe: probe"):
                self.assertTrue(any(rl.search(x) for x in lines), f"nothing {where}'s REPORT_LINES would keep")

    # ---------------------------------------------------------------- requests (D4-D8)
    def test_04_greedy_gen(self):
        """11.4 [D4, D5, D7] greedy by default: PP, T, STAT, the 10-field DONE; max_new 1; the per-request log line."""
        got = self.gen(REF_N)
        self.check(got, self.prompt, REF_N)
        self.assertIn(got["DONE"][4], ("stop", "length"))
        self.assertRegex(self.log_text(), SERVE_LINE, "no 'qwen4moe serve: prompt ...' line for the request")
        one = self.gen(1)
        r = self.check(one, self.prompt, 1)
        self.assertEqual(r["generated"], 1)
        self.assertIn(r["finish"], ("stop", "length"))
        self.assertEqual(one["T"], got["T"][:1], "max_new 1 wrote another first token")

    def test_05_same_prompt_again(self):
        """11.5 [D6, D8] the same prompt again: the same tokens, 0 < reused <= len(ids); banned end ids: length."""
        type(self).ref = None
        ref = self.reference()
        self.assertEqual(len(ref), REF_N)
        again = self.gen(REF_N, self.keys())
        r = self.check(again, self.prompt, REF_N)
        self.assertEqual(again["T"], ref, "the same prompt again wrote other tokens")
        self.assertGreater(r["reused"], 0, "the same prompt again reused nothing (DONE field 8)")

    def test_06_prompt_and_written(self):
        """11.6 [D8] the prompt + all an answer wrote: reused == len(follow) - 1, and it goes on as one answer."""
        ref = self.reference()
        first = self.gen(8, self.keys())
        self.check(first, self.prompt, 8)
        self.assertEqual(first["T"], ref[:8])
        follow = self.prompt + first["T"]
        rest = self.gen(8, self.keys(), ids=follow)
        r = self.check(rest, follow, 8)
        self.assertEqual(r["reused"], len(follow) - 1, "the follow-up did not go on from the answer's state")
        self.assertEqual(rest["T"], ref[8:16], "the follow-up wrote other tokens than one answer would")

    def test_07_rewritten_tail_and_unrelated(self):
        """11.7 [D8] the prompt + a rewritten tail reuses the prompt; a prompt that shares nothing reuses nothing;
        what a request writes does not depend on what was reused."""
        ref = self.reference()
        self.gen(16, self.keys())                          # (the state: this prompt and an answer to it)
        tail = ref[:4] + [w for w in self.v.run_of(8, 401) if w != ref[4]][:1]
        follow = self.prompt + tail
        x = self.gen(8, self.keys(), ids=follow)
        r = self.check(x, follow, 8)
        self.assertGreaterEqual(r["reused"], len(self.prompt) - 1, "the rewritten tail did not reuse the prompt")
        self.assertLessEqual(r["reused"], len(follow) - 1)
        o = self.gen(8, self.keys(), ids=self.other)
        self.assertEqual(self.check(o, self.other, 8)["reused"], 0, "a prompt that shares nothing reused tokens")
        y = self.gen(8, self.keys(), ids=follow)
        self.check(y, follow, 8)
        self.assertEqual(y["T"], x["T"], "the same prompt wrote other tokens after another reuse")
        p = self.gen(16, self.keys())
        self.check(p, self.prompt, 16)
        self.assertEqual(p["T"], ref[:16], "the first prompt read again wrote other tokens")

    def test_08_sampling(self):
        """11.8 [D6] a seeded request writes the same tokens twice (another between); temperature=0 is greedy
        whatever else the line says."""
        ref = self.reference()
        keys = self.keys("temperature=0.8 top_k=40 top_p=0.95 min_p=0.05 seed=7")
        a = self.gen(16, keys)
        self.check(a, self.prompt, 16)
        self.check(self.gen(4, self.keys(), ids=self.other), self.other, 4)
        b = self.gen(16, keys)
        self.check(b, self.prompt, 16)
        self.assertEqual(a["T"], b["T"], "the same seed wrote other tokens")
        g = self.gen(16, self.keys("temperature=0 top_k=40 top_p=0.9 min_p=0.1 seed=3"))
        self.check(g, self.prompt, 16)
        self.assertEqual(g["T"], ref[:16], "temperature=0 with sampler keys is not greedy")

    def test_09_unknown_keys(self):
        """11.9 [D4] keys the engine does not know (later ones, other engines') are ignored."""
        ref = self.reference()
        got = self.gen(16, self.keys("zz_later=1 zz_list=1,2;3:4 spec=1 pcie_frac=0.5 read_chunks=2 marks=8,16 "
                                     "tail=24 shared=4 cvec=1"))
        self.check(got, self.prompt, 16)
        self.assertEqual(got["T"], ref[:16], "unknown keys changed the greedy tokens")

    def test_10_penalties(self):
        """11.10 [D6] neutral penalties change nothing; a large presence penalty over the window keeps every token of
        the prompt's end and the answer from coming again."""
        ref = self.reference()
        got = self.gen(16, self.keys("penalty_repeat=1 penalty_freq=0 penalty_present=0 penalty_last_n=64"))
        self.check(got, self.prompt, 16)
        self.assertEqual(got["T"], ref[:16], "neutral penalties changed the greedy tokens")
        got = self.gen(16, self.keys("penalty_present=100 penalty_last_n=4096"))
        self.check(got, self.prompt, 16)
        self.assertEqual(len(set(got["T"])), len(got["T"]),
                         f"a token came twice under the presence penalty: {got['T']}")
        self.assertFalse(set(got["T"]) & set(self.prompt), "a prompt token came again under the presence penalty")
        got = self.gen(16, self.keys("penalty_repeat=1.3 penalty_freq=0.5 penalty_last_n=4096"))
        self.check(got, self.prompt, 16)               # (the server's widest window: its -1 goes as 4096)

    def test_11_logit_bias(self):
        """11.11 [D6] logit_bias: +100 forces a token every time, -100 bans the greedy first one."""
        ref = self.reference()
        x = next(w for w in self.v.words[5:] if w not in self.end and w != self.v.think_end and w != ref[0])
        got = self.gen(8, self.keys(noend=False, bias={x: 100.0}))
        self.check(got, self.prompt, 8)
        self.assertEqual(got["T"], [x] * 8, f"logit_bias={x}:100 did not force {x}")
        got = self.gen(8, self.keys(ban=(ref[0],)))
        self.check(got, self.prompt, 8)
        self.assertNotEqual(got["T"][0], ref[0], "logit_bias=<id>:-100 did not ban the greedy first token")

    # ---------------------------------------------------------------- control lines (D9, D10)
    def max_room(self, ids) -> int:
        return min(4096, self.context - CTX_SLACK - len(ids))

    def test_12_stop(self):
        """11.12 [D9] STOP after the third token: cancel, at the next step."""
        sent: dict = {}
        n = self.max_room(self.prompt)
        got = self.gen(n, self.keys(), on_token=self.after(3, "STOP", sent))
        r = self.check(got, self.prompt, n)
        self.assertEqual(r["finish"], "cancel")
        self.prompt_end(got, sent, "STOP")

    def test_13_stop_in_the_same_write(self):
        """11.13 [D9] GEN and STOP in one write (the prompt longer than one chunk): the STOP is that request's."""
        long = self.v.run_of(max(16, min(600, (self.context - 64 - CTX_SLACK) // 2)), 3)
        got = self.gen(64, self.keys(), ids=long, then=["STOP"])
        r = self.check(got, long, 64)
        self.assertEqual(r["finish"], "cancel", "a STOP right after its GEN was not applied to it")
        self.assertLessEqual(r["generated"], 2)

    def test_14_strays_ignored(self):
        """11.14 [D9] STOP / PAUSE / PAUSE keep / WRAP / an empty line while idle: no reply, the next GEN as without."""
        ref = self.reference()
        for line in ("STOP", "PAUSE", "PAUSE keep", "WRAP", ""):
            self.send(line)
        self.assertEqual(self.quiet(0.5), [], "an answer to a control line sent between requests")
        got = self.gen(16, self.keys())
        r = self.check(got, self.prompt, 16)
        self.assertEqual(r["finish"], "length", "a stray control line cut the next request")
        self.assertEqual(got["T"], ref[:16])

    def test_15_pause_and_follow_up(self):
        """11.15 [D8, D9] PAUSE (and PAUSE keep) after 6 tokens: cancel at the next step; prompt + written goes on
        from len - 1 with the tokens one uninterrupted answer writes."""
        n = self.max_room(self.prompt)
        for word in ("PAUSE", "PAUSE keep"):
            sent: dict = {}
            got = self.gen(n, self.keys(), on_token=self.after(6, word, sent))
            r = self.check(got, self.prompt, n)
            self.assertEqual(r["finish"], "cancel", word)
            self.prompt_end(got, sent, word)
            part = got["T"]
            follow = self.prompt + part
            rest = self.gen(8, self.keys(), ids=follow)
            r = self.check(rest, follow, 8)
            self.assertEqual(r["reused"], len(follow) - 1, f"{word}: the follow-up reused {r['reused']} of "
                                                           f"{len(follow) - 1}")
            whole = self.gen(len(part) + 8, self.keys())
            self.check(whole, self.prompt, len(part) + 8)
            self.assertEqual(part + rest["T"], whole["T"], f"{word}: the paused answer and its follow-up wrote other "
                                                           "tokens than one answer")

    def test_16_think_budget(self):
        """11.16 [D10] think_budget=4: think_end among the first 5 tokens, and the answer goes on."""
        e = self.v.think_end
        if e is None:
            self.skipTest("the vocabulary has no </think>")
        got = self.gen(16, self.keys(f"think_budget=4 think_end={e}"))
        r = self.check(got, self.prompt, 16)
        self.assertIn(e, got["T"][:5], f"think_budget=4 did not force {e}: {got['T']}")
        self.assertEqual(r["finish"], "length", "the forced think_end ended the request")

    def test_16b_think_soft(self):
        """11.16b [D10] INFO think_soft=1, and GEN think_soft with think_stop: </think> is the token after the first
        boundary written past the soft budget, and the answer goes on."""
        e = self.v.think_end
        self.assertEqual(self.info.get("think_soft"), "1", f"INFO does not say think_soft=1: {self.info}")
        if e is None:
            self.skipTest("the vocabulary has no </think>")
        ref = self.reference()
        if e in ref[:6]:
            self.skipTest("the model writes </think> itself among its first tokens")
        k = 4
        if k >= len(ref) or ref[k] in self.v.end or ref[k] == e:
            self.skipTest("the reference answer has no ordinary 5th token")
        t = ref[k]
        n = len(ref) + 2
        got = self.gen(n, self.keys(f"think_budget=100000 think_end={e} think_soft={k + 1} think_stop={t}"))
        r = self.check(got, self.prompt, n)
        toks = got["T"]
        self.assertEqual(toks[:k + 1], ref[:k + 1], "the tokens before the boundary are not the model's own")
        self.assertEqual(toks[k + 1], e, f"think_soft={k + 1} with think_stop={t} did not close after it: "
                                          f"{toks[k:k + 4]}")
        self.assertEqual(r["finish"], "length", "the soft close ended the request")

    def test_17_wrap(self):
        """11.17 [D10, D9] WRAP after the second token: think_end at the next step, and the answer runs on (STOPped
        here 3 tokens past it); without think_end WRAP changes nothing."""
        ref = self.reference()
        e = self.v.think_end
        if e is None:
            self.skipTest("the vocabulary has no </think>")
        if e in ref[:2]:
            self.skipTest("the model writes </think> itself in its first two tokens")
        n = self.max_room(self.prompt)
        sent: dict = {}
        stop: dict = {}

        def stop_past_e(k, toks):
            if e in toks and k >= toks.index(e) + 4 and "t" not in stop:
                stop["t"] = time.monotonic()
                self.send("STOP")
        got = self.gen(n, self.keys(f"think_budget=100000 think_end={e}"),
                       on_token=self.after(2, "WRAP", sent, stop_past_e))
        r = self.check(got, self.prompt, n)
        toks = got["T"]
        self.assertIn(e, toks, f"WRAP did not close the thinking: {toks[:16]}")
        k = toks.index(e)
        m = min(k, len(ref))
        self.assertEqual(toks[:m], ref[:m], "the tokens before think_end are not the model's own")
        late = sum(1 for t in got["T_t"][:k] if t - sent["t"] > LATE_S)
        self.assertLessEqual(late, LATE_N, f"think_end came {late} tokens later than {LATE_S} s after WRAP")
        self.assertIn("t", stop, f"the answer did not run on after think_end ({r['finish']} at {len(toks)} tokens, "
                                 f"think_end at {k + 1})")
        self.assertEqual(r["finish"], "cancel")
        got = self.gen(16, self.keys(), on_token=self.after(2, "WRAP", {}))
        self.check(got, self.prompt, 16)
        self.assertEqual(got["T"], ref[:16], "WRAP without think_end changed the tokens")

    # ---------------------------------------------------------------- refusals (D11)
    def test_18_bad_requests(self):
        """11.18 [D11] bad ids and malformed lines: ERR, then DONE ... cancel at once; the engine answers on."""
        ref = self.reference()
        w = self.v.words[0]
        cases = [(f"GEN 4 -1,{w}", 2, "id -1"), (f"GEN 4 {self.v.n_vocab},{w}", 2, "id = the vocabulary size"),
                 (f"GEN 4 {w},x,{w}", None, "an id that is no number"), ("GEN 4", 0, "no ids"),
                 (f"GEN x {w},{w}", None, "max_new no number"),
                 (f"GEN 4 temperature=abc {w},{w}", None, "a known key's value that does not parse"),
                 (f"GEN 4 temperature=inf {w},{w}", None, "temperature=inf (PROTOCOL.md 3.2: not finite)"),
                 (f"GEN 4 top_p=1e39 {w},{w}", None, "top_p=1e39 (infinite as a float)"),
                 (f"GEN 4 penalty_repeat=0 {w},{w}", None, "penalty_repeat=0"),
                 (f"GEN 4 seed=-1 {w},{w}", None, "seed=-1 (digits only)"),
                 (f"GEN 4 seed=1x {w},{w}", None, "seed=1x")]
        for line, n, what in cases:
            self.refused(self.gen(0, raw=line, allow_err=True), n, what)
        got = self.gen(8, self.keys())
        self.check(got, self.prompt, 8)
        self.assertEqual(got["T"], ref[:8], "after the refusals the engine wrote other tokens")

    def test_19_room(self):
        """11.19 [D11] len(ids) + max_new + 8 > context: refused before reading; at the limit: accepted."""
        w = self.v.words[0]
        too_long = [w] * (self.context + 1)
        got = self.gen(1, ids=too_long, allow_err=True)
        self.refused(got, len(too_long), "a prompt longer than the context")
        self.assertLess(got["done_t"] - got["sent_t"], 5.0, "the refusal took long: was the prompt read?")
        self.refused(self.gen(self.context, allow_err=True), len(self.prompt), "max_new = context")
        for huge in ("9223372036854775807", "99999999999999999999999999"):
            self.refused(self.gen(0, raw=f"GEN {huge} {','.join(map(str, self.prompt))}", allow_err=True),
                         len(self.prompt), f"max_new {huge}")
        n = self.context - CTX_SLACK - len(self.prompt)
        got = self.gen(n, self.keys(), on_token=self.after(1, "STOP", {}))
        self.check(got, self.prompt, n)                 # (exactly at the limit: no ERR)

    def test_20_geni_text_only(self):
        """11.20 [D11] GENI on a text-only engine: ERR + DONE cancel."""
        if self.info.get("vision") not in TEXT_ONLY_VISION:
            self.skipTest(f"INFO vision={self.info.get('vision')}: an engine with a vision tower")
        path = Path(self.tmp.name) / "pictures.sve"
        n_tok, n_embd = 2, 8                           # (SVE1: int32 magic, n_tokens, nx, ny, n_embd; float32 rows)
        path.write_bytes(struct.pack("<5i", 0x31455653, n_tok, 1, 1, n_embd) + bytes(4 * n_tok * n_embd))
        line = f"GENI 4 {self.keys()} {path} {','.join(map(str, self.prompt))}".replace("  ", " ")
        self.refused(self.gen(4, raw=line, allow_err=True), len(self.prompt), "GENI")

    def test_21_commands(self):
        """11.21 [D11] VLEND, VRECLAIM and an unknown command between requests: ERR alone; the engine answers on."""
        ref = self.reference()
        for cmd, never in (("VLEND", "VLENT"), ("VRECLAIM", "VRECLAIMED"), ("ZZTOP 1", None)):
            self.send(cmd)
            _, line = self.read(60)
            self.assertTrue(line.startswith("ERR"), f"{cmd}: {line!r}")
            if never:
                self.assertNotIn(never, line)
            self.assertEqual(self.quiet(0.3), [], f"{cmd}: more than one line in answer")
        got = self.gen(8, self.keys())
        self.check(got, self.prompt, 8)
        self.assertEqual(got["T"], ref[:8])

    # ---------------------------------------------------------------- LP lines (D4)
    def test_22_logprobs(self):
        """11.23 [D4] logprobs=3 temperature=0: after every T an LP line for its id - its logprob, then at most 3
        alternatives <id>:<logprob>, each <= 0, most likely first; greedy, so the chosen id is the first of them."""
        ref = self.reference()
        n = min(3, int(self.info.get("logprobs", "0") or 0))
        if n < 1:
            self.skipTest("INFO logprobs=0: this engine writes no LP lines")
        got = self.gen(16, self.keys(f"logprobs={n} temperature=0"))
        self.check(got, self.prompt, 16)
        self.assertEqual(got["T"], ref[:16], "logprobs= changed the greedy tokens")
        order = got["order"]
        self.assertEqual(len(got["LP"]), len(got["T"]), "not one LP line per T")
        for k, h in enumerate(order):
            if h == "T":
                self.assertEqual(order[k + 1:k + 2], ["LP"], f"T {order[:k + 1].count('T')} without its LP right after")
        for tok, line in zip(got["T"], got["LP"]):
            f = line.split()
            self.assertGreaterEqual(len(f), 3, line)
            self.assertEqual(int(f[1]), tok, f"an LP line for another id than its T: {line}")
            lp = float(f[2])
            self.assertLessEqual(lp, 0.0, line)
            alts = []
            for x in f[3:]:
                i, sep, v = x.partition(":")
                self.assertTrue(sep and re.fullmatch(r"\d+", i), f"an alternative that is not <id>:<logprob>: {line}")
                alts.append((int(i), float(v)))
            self.assertTrue(1 <= len(alts) <= n, f"{len(alts)} alternatives for logprobs={n}: {line}")
            self.assertTrue(all(v <= 0.0 for _, v in alts), line)
            values = [v for _, v in alts]
            self.assertEqual(values, sorted(values, reverse=True), f"not most likely first: {line}")
            self.assertEqual(alts[0][0], tok, f"greedy: the chosen id is not the most likely: {line}")
            self.assertAlmostEqual(alts[0][1], lp, places=5, msg=line)
            self.assertTrue(all(0 <= i < self.v.n_vocab for i, _ in alts), line)
        plain = self.gen(8, self.keys())
        self.check(plain, self.prompt, 8)
        self.assertFalse(plain["LP"], "LP lines for a request without logprobs=")

    # ---------------------------------------------------------------- more starts
    def test_23_stop_in_a_chunked_prompt(self):
        """11.24 [D9, D8] --prefill-chunk 16 and a 700-token prompt, STOP at its first PP line: DONE 0 ... cancel at
        the next step; the same prompt again goes on from what was read (reused > 0) and writes the tokens of a
        whole read (this engine's main one, 512-token steps)."""
        n_new = 16
        long = self.v.run_of(min(700, self.context - CTX_SLACK - n_new), 11)
        want = self.gen(n_new, self.keys(), ids=long)
        self.check(want, long, n_new)
        proc, lines, log_path = self.spawn_ready("chunk16", [*self.args, "--prefill-chunk", "16"])
        sent: dict = {}

        def stop_at_first_pp(head, _line):
            if head == "PP" and "t" not in sent:
                sent["t"] = time.monotonic()
                self.send("STOP", proc)
        got = self.gen(n_new, self.keys(), ids=long, proc=proc, lines=lines, on_line=stop_at_first_pp)
        r = self.check(got, long, n_new)
        self.assertEqual((r["generated"], r["finish"]), (0, "cancel"), f"STOP during the prompt: DONE {got['DONE']}")
        self.assertIn("t", sent)
        reads = [int(x.split()[1]) for x in got["PP"]]
        self.assertTrue(reads and reads[0] == 16 and reads[-1] < len(long), f"PP reads {reads[:3]} .. {reads[-1:]}")
        self.assertTrue(all(b - a == 16 for a, b in zip(reads, reads[1:])), f"steps other than 16: {reads}")
        again = self.gen(n_new, self.keys(), ids=long, proc=proc, lines=lines)
        r = self.check(again, long, n_new)
        self.assertGreater(r["reused"], 0, "the prompt again did not go on from what the stopped request read")
        self.assertEqual(r["reused"], reads[-1], "the prompt again did not go on from exactly what was read")
        self.assertEqual(again["T"], want["T"], "the prompt read in two requests wrote other tokens than one read")
        self.quit(proc, "--prefill-chunk 16")

    def test_24_non_ascii_model_path(self):
        """11.25 [1.1] a model path with non-ASCII characters and a space (a Windows user's folder may have them; the
        engine there reads its arguments as UTF-8): the engine opens it and answers."""
        if self.v.split > 1:
            self.skipTest("a split GGUF (every part would need copying)")
        d = Path(self.tmp.name) / "модель-ü-日本"
        d.mkdir(exist_ok=True)
        model = d / "q4 tiny é.gguf"
        shutil.copyfile(GGUF, model)
        args = [str(model) if a == GGUF else a for a in self.args]
        proc, lines, log_path = self.spawn_ready("non-ascii", args)
        got = self.gen(8, self.keys(), proc=proc, lines=lines)
        self.check(got, self.prompt, 8)
        self.assertEqual(got["T"], self.reference()[:8], "the copy wrote other tokens")
        self.quit(proc, "a non-ASCII path")
        self.assertIn(str(model), log_path.read_text(encoding="utf-8"), "the log does not name the path as given")

    def test_25_no_restore_points(self):
        """11.26 [D8, 7] MAYA_Q4_SNAPSHOT_MIB=0 keeps no restore point: the same prompt again is read from 0 (with the
        same tokens); the prompt + what was written still goes on from the live state."""
        env = dict(os.environ, MAYA_Q4_SNAPSHOT_MIB="0")
        proc, lines, log_path = self.spawn_ready("mib0", self.args, env)
        a = self.gen(8, self.keys(), proc=proc, lines=lines)
        self.check(a, self.prompt, 8)
        b = self.gen(8, self.keys(), proc=proc, lines=lines)
        self.assertEqual(self.check(b, self.prompt, 8)["reused"], 0, "a restore point was kept with a budget of 0")
        self.assertEqual(b["T"], a["T"])
        follow = self.prompt + b["T"]
        c = self.gen(4, self.keys(), ids=follow, proc=proc, lines=lines)
        self.assertEqual(self.check(c, follow, 4)["reused"], len(follow) - 1)
        self.quit(proc, "MAYA_Q4_SNAPSHOT_MIB=0")
        self.assertIn("MAYA_Q4_SNAPSHOT_MIB=0", log_path.read_text(encoding="utf-8"))

    def test_25b_cold(self):
        """3.2 `cold` (the prefix-reuse row): the same prompt read from token 0 - DONE's reused is 0 - writes what
        the cached read wrote, and the request after it reuses again; a value that is not 0 or 1 is refused."""
        ref = self.reference()
        self.check(self.gen(REF_N, self.keys()), self.prompt, REF_N)   # (the state: this prompt and an answer)
        warm = self.gen(REF_N, self.keys())
        self.assertGreater(self.check(warm, self.prompt, REF_N)["reused"], 0, "the same prompt reused nothing")
        self.assertEqual(warm["T"], ref)
        cold = self.gen(REF_N, self.keys("cold=1"))
        self.assertEqual(self.check(cold, self.prompt, REF_N)["reused"], 0, "cold=1 reused the cache")
        self.assertEqual(cold["T"], ref, "a cold read wrote other tokens")
        self.assertGreater(self.check(self.gen(REF_N, self.keys()), self.prompt, REF_N)["reused"], 0,
                           "the request after a cold one reused nothing")
        self.assertTrue(self.gen(2, self.keys("cold=2"), allow_err=True)["ERR"], "cold=2 was not refused")

    def test_26_glm_flags(self):
        """11.27 [1.1] a config the Models page wrote for GLM's engine (its fallback for an engine it does not know):
        GLM's flags are taken with their value and ignored, one log line each; --prefill auto is 512-token steps."""
        flags = [x for pair in GLM_FLAGS for x in pair]
        proc, lines, log_path = self.spawn_ready("glm", [*self.args, *flags, "--prefill", "auto"])
        got = self.gen(8, self.keys(), proc=proc, lines=lines)
        self.check(got, self.prompt, 8)
        self.assertEqual(got["T"], self.reference()[:8])
        self.quit(proc, "GLM's flags")
        log = log_path.read_text(encoding="utf-8").splitlines()
        for flag, value in GLM_FLAGS:
            said = [x for x in log if x.startswith(f"maya-qwen4moe: {flag} {value}: ") and x.endswith("ignored")]
            self.assertEqual(len(said), 1, f"{flag} {value}: {len(said)} log lines saying it is ignored")

    def test_27_closed_stdout(self):
        """11.28 [D12, 1.6] the server gone (its end of stdout closed) with a request under way: the engine's next
        write fails and it ends with exit code 1 - SIGPIPE is ignored, so no signal kills it."""
        if os.name != "posix":
            self.skipTest("SIGPIPE is POSIX's")
        log_path = Path(self.tmp.name) / "engine-closed.log"
        log = open(log_path, "a", encoding="utf-8")
        proc = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                cwd=self.tmp.name)
        type(self).extra.append((proc, log))
        out, end = b"", time.monotonic() + READY_S
        while b"READY" not in out and time.monotonic() < end and proc.poll() is None:
            if select.select([proc.stdout], [], [], 1.0)[0]:
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                out += chunk
        self.assertIn(b"READY", out, f"no READY (exit code {proc.poll()}); log {log_path}")
        proc.stdout.close()                            # (no reader left: the engine's next write gets EPIPE)
        proc.stdin.write(f"GEN {self.max_room(self.prompt)} {self.keys()} {','.join(map(str, self.prompt))}\n"
                         .encode())
        proc.stdin.flush()
        try:
            rc = proc.wait(timeout=LINE_S)
        except subprocess.TimeoutExpired:
            self.fail("the engine went on with nobody reading its stdout")
        self.assertEqual(rc, 1, f"exit code {rc} with stdout closed (-13: killed by SIGPIPE)")
        log.flush()
        self.assertIn("the protocol output closed", log_path.read_text(encoding="utf-8"))

    def test_28_qwen38_refused(self):
        """11.29 [1.2, plan 2.3] a qwen4exp MoE file with no Qwen4 signal (tokenizer.ggml.pre "qwen35", Qwen3.8's
        chat template, 48 trunk layers) is Qwen3.8-Flash-Next: exit code 2 and a last log line that says so.  One
        signal each makes it Qwen4 (the log names it); these header-only files then fail to load (exit code 1)."""
        q38 = (ROOT / "serve" / "chat_template.jinja").read_text(encoding="utf-8")
        q4 = (ROOT / "tools" / "qwen4" / "chat_template.jinja").read_text(encoding="utf-8")
        base = {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 8, "qwen4exp.block_count": 49,
                "qwen4exp.nextn_predict_layers": 1, "tokenizer.ggml.pre": "qwen35", "tokenizer.chat_template": q38}
        variants = [("qwen38", {}, 2, "Qwen3.8-Flash-Next"),
                    ("pre", {"tokenizer.ggml.pre": "qwen4"}, 1, 'decided by tokenizer.ggml.pre "qwen4"'),
                    ("template", {"tokenizer.chat_template": q4}, 1, "decided by the chat template's text"),
                    ("tool", {"tokenizer.chat_template": q38 + "{{- '<|im_start|>tool\\n' }}"}, 1,
                     "decided by the chat template (it has the <|im_start|>tool turn)"),
                    ("trunk", {"qwen4exp.block_count": 41}, 1, "decided by the trunk layers (40;")]
        for name, change, code, said in variants:
            path = Path(self.tmp.name) / f"header-{name}.gguf"
            write_gguf_header(path, list({**base, **change}.items()))
            r = subprocess.run([ENGINE, "--serve", "--serve", "--model", str(path)], stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, encoding="utf-8", timeout=120, cwd=self.tmp.name)
            log = [x for x in r.stderr.splitlines() if x.strip()]
            self.assertEqual(r.returncode, code, f"{name}: exit code {r.returncode}: {log[-2:]}")
            self.assertFalse(r.stdout.strip(), f"{name}: stdout {r.stdout[:200]!r}")
            self.assertTrue(any(said in x for x in log), f"{name}: no {said!r} in the log: {log[-3:]}")
            if code == 2:
                self.assertIn("not Qwen4", log[-1], f"{name}: the last log line does not say why: {log[-1]!r}")

    def test_29_version_and_help(self):
        """11.30 [1.1, plan 5.1] the two flags that end the engine by themselves: `--version` prints exactly
        `maya-qwen4moe <version>` (not a digits-only version: the server reads that as an int), then the engine's
        Attribution Notice as its second line, and `--help` (and `-h`) the usage, how the engine is run and its
        flags; each exits 0 and writes nothing to stderr, with no model and no --serve."""
        out = {}
        for flag in ("--version", "--help", "-h"):
            r = subprocess.run([ENGINE, flag], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               encoding="utf-8", timeout=120, cwd=self.tmp.name)
            self.assertEqual(r.returncode, 0, f"{flag}: exit code {r.returncode}: {r.stderr[-400:]}")
            self.assertFalse(r.stderr.strip(), f"{flag}: stderr {r.stderr[:300]!r}")
            out[flag] = r.stdout
        lines = out["--version"].splitlines()
        self.assertEqual(len(lines), 2, f"--version: stdout {out['--version'][:200]!r}")
        m = re.fullmatch(r"maya-qwen4moe (\S+)", lines[0])
        if m is None:
            self.fail(f"--version: stdout {out['--version'][:200]!r}")
        self.assertFalse(m.group(1).isdigit(), f"--version: a digits-only version {m.group(1)!r}")
        self.assertEqual(lines[1], "Qwen4 engine by Peasant Smith / Project Maya - "
                                   "https://github.com/mw00/project-maya",
                         f"--version: the Attribution Notice is not the second line: {out['--version'][:300]!r}")
        self.assertEqual(out["-h"], out["--help"], "-h is not --help's text")
        usage = out["--help"]
        self.assertIn("usage: maya-qwen4moe --serve --model", usage, "--help: not the usage")
        for flag in ("--max-context", "--prefill-chunk", "--version, --help", "--licence", "--license"):
            self.assertIn(flag, usage, f"--help: {flag} is not listed")
        notice = "Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya"
        self.assertIn(notice, usage.splitlines(), f"--help: missing Attribution Notice line: {usage[-200:]!r}")

    def test_30_licence(self):
        """11.30a [licence] `--licence` (and its American spelling `--license`) prints the engine's licence in full -
        the Project Maya Attribution License 1.0, byte for byte the text of src/qwen4moe/LICENSE - exits 0, writes
        nothing to stderr, and needs no model."""
        want = (ROOT / "src" / "qwen4moe" / "LICENSE").read_bytes()
        self.assertTrue(want, "src/qwen4moe/LICENSE is empty")
        for flag in ("--licence", "--license"):
            r = subprocess.run([ENGINE, flag], stdin=subprocess.DEVNULL, capture_output=True, timeout=120,
                               cwd=self.tmp.name)
            self.assertEqual(r.returncode, 0, f"{flag}: exit code {r.returncode}: {r.stderr[-400:]!r}")
            self.assertFalse(r.stderr.strip(), f"{flag}: stderr {r.stderr[:300]!r}")
            self.assertEqual(r.stdout, want, f"{flag}: stdout is not src/qwen4moe/LICENSE byte for byte "
                                             f"({len(r.stdout)} bytes, the file has {len(want)})")

    # ---------------------------------------------------------------- the end (D12)
    def test_31_cold(self):
        """11.31 [7.2, check-modes] reuse off: cold=1 on a request reads its prompt from 0 (reused 0) and writes the
        same tokens; the points it took still serve the next warm request; MAYA_Q4_NO_REUSE=1 does it for every
        request of a start, which says so on its log line - with MAYA_Q4_SLOT_KEEP=1 too: a conversation set aside is
        not taken back, while the same requests with reuse on do take it back."""
        ref = self.reference()
        warm = self.gen(16, self.keys())
        self.check(warm, self.prompt, 16)
        cold = self.gen(16, self.keys("cold=1"))
        self.assertEqual(self.check(cold, self.prompt, 16)["reused"], 0, "cold=1 reused the prompt")
        self.assertEqual(cold["T"], warm["T"], "cold=1 wrote other tokens than the warm request")
        again = self.gen(16, self.keys())
        self.assertEqual(self.check(again, self.prompt, 16)["reused"], len(self.prompt) - 1,
                         "the cold request's points did not serve the next one")
        self.assertEqual(again["T"], warm["T"])
        plain = self.gen(16, self.keys("cold=0"))
        self.assertEqual(self.check(plain, self.prompt, 16)["reused"], len(self.prompt) - 1, "cold=0 turned reuse off")
        self.refused(self.gen(4, self.keys("cold=2"), allow_err=True), what="cold=2")
        env = dict(os.environ, MAYA_Q4_NO_REUSE="1")
        proc, lines, log_path = self.spawn_ready("no-reuse", self.args, env)
        got = []
        for _ in range(2):
            r = self.gen(16, self.keys(), proc=proc, lines=lines)
            self.assertEqual(self.check(r, self.prompt, 16)["reused"], 0, "MAYA_Q4_NO_REUSE=1 reused the prompt")
            got.append(r["T"])
        self.assertEqual(got[0], ref[:16])
        self.assertEqual(got[1], got[0], "the second cold request wrote other tokens")
        self.quit(proc, "MAYA_Q4_NO_REUSE=1")
        self.assertIn("env MAYA_Q4_NO_REUSE=1", log_path.read_text(encoding="utf-8"))
        # and with kept conversations: a cold start must not take one back either, while the same requests with
        # reuse on do (so a prompt that goes on from a conversation set aside is what is being read from 0)
        def kept_reuse(env, name):
            proc, lines, _ = self.spawn_ready(name, self.args, env)
            parent = self.gen(8, self.keys(), proc=proc, lines=lines)
            self.check(parent, self.prompt, 8)
            self.gen(8, self.keys(), ids=self.other, proc=proc, lines=lines)  # (sets the parent aside)
            nxt = self.prompt + parent["T"][:7] + self.v.run_of(3, 402)
            r = self.check(self.gen(4, self.keys(), ids=nxt, proc=proc, lines=lines), nxt, 4)
            self.quit(proc, name)
            return r["reused"]
        cold_slots = dict(os.environ, MAYA_Q4_SLOT_KEEP="1", MAYA_Q4_SLOT_MIN="1", MAYA_Q4_SLOT_CAP="4",
                          MAYA_Q4_SLOT_FILE=str(Path(self.tmp.name) / "no-reuse-slots.q4slots"))
        self.assertEqual(kept_reuse(dict(cold_slots, MAYA_Q4_NO_REUSE="1"), "no-reuse-slots"), 0,
                         "MAYA_Q4_NO_REUSE=1 took a kept conversation back")
        warm_slots = dict(cold_slots, MAYA_Q4_SLOT_FILE=str(Path(self.tmp.name) / "warm-slots.q4slots"))
        self.assertGreater(kept_reuse(warm_slots, "slots-control"), 0,
                           "the kept conversation was not reused with reuse on (the cold case proves nothing)")

    def test_32_kept_conversations(self):
        """11.32 [7.3] the kept conversations' file through the real engine: an agent's parent is set aside when a
        worker behind the same system prompt takes over, written at QUIT, read before the next READY, and its next
        turn reuses its prompt's end with the same tokens."""
        path = Path(self.tmp.name) / "slots.q4slots"
        env = dict(os.environ, MAYA_Q4_SLOT_KEEP="1", MAYA_Q4_SLOT_MIN="1", MAYA_Q4_SLOT_CAP="4",
                   MAYA_Q4_SLOT_FILE=str(path))
        ref = self.reference()
        proc, lines, log_path = self.spawn_ready("slots-1", self.args, env)
        parent = self.gen(8, self.keys(), proc=proc, lines=lines)
        self.check(parent, self.prompt, 8)
        worker = self.gen(8, self.keys(), ids=self.other, proc=proc, lines=lines)
        self.check(worker, self.other, 8)
        self.quit(proc, "the first slots engine")
        log = log_path.read_text(encoding="utf-8")
        self.assertRegex(log, r"slots: set aside a conversation of \d+ tokens")
        self.assertRegex(log, r"slots: wrote \d+ conversations? \(")
        self.assertTrue(path.exists(), f"no kept conversations' file at {path}")
        proc2, lines2, log2_path = self.spawn_ready("slots-2", self.args, env)
        self.assertRegex(log2_path.read_text(encoding="utf-8"), r"slots: read 2 conversations from ")
        back = self.gen(8, self.keys(), proc=proc2, lines=lines2)
        r = self.check(back, self.prompt, 8)
        self.assertEqual(r["reused"], len(self.prompt) - 1, "the kept parent's next turn did not reuse its end")
        self.assertEqual(back["T"], parent["T"], "the kept conversation wrote other tokens")
        self.assertEqual(back["T"], ref[:8])
        self.quit(proc2, "the second slots engine")

    def test_33_tail_position(self):
        """11.33 [7.4] the server's tail=<pos> is a position of the prompt, as marks= and shared= are (server.py:
        deepseek_restore_points sends len(ids) - tail): a later prompt that leaves this one at that position goes on
        from exactly there, while without the key it goes back to the prompt's own point (its last turn)."""
        p = self.prompt
        pos = len(p) - 8
        if pos < 4:
            self.skipTest("the prompt is too short")
        other = next(t for t in self.v.run_of(8, 400) if t != p[pos])
        rewrite = p[:pos] + [other] + self.v.run_of(5, 401)
        proc, lines, _ = self.spawn_ready("tail", self.args)
        a = self.gen(4, self.keys(f"tail={pos}"), proc=proc, lines=lines)
        self.check(a, p, 4)
        b = self.gen(4, self.keys(), ids=rewrite, proc=proc, lines=lines)
        r = self.check(b, rewrite, 4)
        self.assertEqual(r["reused"], pos, f"tail={pos} did not keep a point at that position")
        self.quit(proc, "the tail engine")
        proc2, lines2, _ = self.spawn_ready("no-tail", self.args)
        c = self.gen(4, self.keys(), proc=proc2, lines=lines2)
        self.check(c, p, 4)
        d = self.gen(4, self.keys(), ids=rewrite, proc=proc2, lines=lines2)
        r2 = self.check(d, rewrite, 4)
        self.assertLess(r2["reused"], pos, f"a point at the position without tail= ({r2['reused']} of {pos})")
        self.quit(proc2, "the no-tail engine")

    # ---------------------------------------------------------------- pictures in a chat (11.20b, GENI)
    _help = None

    def needs_the_vision_tower(self):
        """The pictures' tests compare with libmtmd's own tokens and need --mmproj: a stand-in engine (the serve suite
        runs this file against serve/qwen4moe_fake_engine.py) has neither, and they are then skipped."""
        if not MMPROJ_TINY.is_file():
            self.skipTest(f"the tiny vision fixtures are not there ({VISION_DIR})")
        if type(self)._help is None:
            r = subprocess.run([ENGINE, "--help"], capture_output=True, text=True, timeout=120)
            type(self)._help = (r.stdout or "") + (r.stderr or "")
        if "--mmproj" not in type(self)._help:
            self.skipTest("this engine takes no --mmproj (a stand-in): the pictures' tests need maya-qwen4moe")

    def pictures_engine(self):
        """An engine started with --mmproj (the tiny Qwen3-VL tower): (process, lines, its INFO keys)."""
        self.needs_the_vision_tower()
        proc, lines, _ = self.spawn("pictures", self.args + ["--mmproj", str(MMPROJ_TINY)])
        ready, _, info, _ = self.wait_ready(lines)
        if ready is None:
            self.fail(f"the engine with --mmproj gave no READY (exit code {proc.poll()})")
        self.assertEqual(info.get("vision"), "qwen4moe", f"the engine took --mmproj but reads no pictures: {info}")
        return proc, lines, info

    def image_token_id(self) -> int:
        """The vocabulary's <|image_pad|> (what the tiny model's template writes between its vision tokens)."""
        tokens = gguf_metadata(GGUF).get("tokenizer.ggml.tokens") or []
        return tokens.index("<|image_pad|>")

    def picture_chat(self, info=None) -> tuple[list[int], Path]:
        """The golden chat of e2e.q4o (text, the nonsquare picture, text) as ids, and its picture as an MMI1 file."""
        pad = int(info["image_token"]) if info else self.image_token_id()
        n_rows = self.e2e["image_n_tokens"][2][0]
        ids = [*self.e2e["tokens0"][2], *([pad] * n_rows), *self.e2e["tokens2"][2]]
        width, height = self.nonsquare["chunk0.size"][2]          # (96, 48): the size libmtmd resized it to
        rgb = (VISION_DIR / "nonsquare.rgb").read_bytes()
        self.assertEqual(len(rgb), width * height * 3)
        path = Path(self.tmp.name) / "picture.mmi1"               # MMI1: magic, count, start, size, the pixels
        path.write_bytes(struct.pack("<4si", b"MMI1", 1) +
                         struct.pack("<qii", self.e2e["image_pos0"][2][0], width, height) + rgb)
        return ids, path

    def test_34_a_chat_with_a_picture(self):
        """11.20b [D11] GENI: the engine reads the picture with its own tower on the CPU, at the image tokens'
        positions, and writes libmtmd's own tokens for that chat (tests/qwen4moe/vision/e2e.q4o)."""
        self.needs_the_vision_tower()
        self.e2e = q4o_read(VISION_DIR / "e2e.q4o")
        self.nonsquare = q4o_read(VISION_DIR / "nonsquare.q4o")
        proc, lines, info = self.pictures_engine()
        self.assertEqual(info.get("vision"), "qwen4moe", info)
        self.assertEqual(int(info["vision_patch"]), 4, info)      # (the tiny mmproj: patch 4, merge 2, factor 8)
        self.assertEqual(int(info["vision_merge"]), 2, info)
        self.assertEqual(int(info["vision_min_pixels"]), 8 * 64, info)
        self.assertEqual(int(info["vision_max_pixels"]), 4096 * 64, info)
        ids, geni = self.picture_chat(info)
        line = f"GENI 8 {self.keys()} {geni} {','.join(map(str, ids))}"
        got = self.gen(8, ids=ids, raw=line, proc=proc, lines=lines)
        r = self.check(got, ids, 8)
        self.assertEqual(r["finish"], "length", got["DONE"])
        self.assertEqual(got["T"], list(self.e2e["gen_tokens"][2]),
                         f"the tokens after the picture are not libmtmd's for this chat: {got['T']}")
        notes = [n for n in got["NOTE"] if "vision tower reads" in n]
        self.assertEqual(len(notes), 1, f"the picture was read {len(notes)} times: {got['NOTE']}")
        self.assertIn(f"at position {self.e2e['image_pos0'][2][0]}", notes[0])
        self.quit(proc, "the pictures' engine")

    def test_35_encode_image_writes_those_rows(self):
        """11.20b [D11] --encode-image on the same GENI file writes the rows the golden holds: the one-off path and the
        served one are one tower, one prepare and one encode."""
        self.needs_the_vision_tower()
        self.e2e = q4o_read(VISION_DIR / "e2e.q4o")
        self.nonsquare = q4o_read(VISION_DIR / "nonsquare.q4o")
        _, geni = self.picture_chat()
        out = Path(self.tmp.name) / "rows.f32"
        p = subprocess.run([ENGINE, "--mmproj", str(MMPROJ_TINY), "--encode-image", str(geni),
                            "--dump-image", str(out), "--cpu-threads", "2"],
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(p.returncode, 0, f"--encode-image failed: {p.stderr[-800:]}")
        rows = array.array("f")
        rows.frombytes(out.read_bytes())
        ref = self.e2e["image_embd"][2]
        self.assertEqual(len(rows), len(ref), f"{len(rows)} values written, the golden holds {len(ref)}")
        worst = max(abs(a - b) for a, b in zip(rows, ref)) / max(abs(x) for x in ref)
        self.assertLessEqual(worst, 1e-3, f"the rows differ from libmtmd's by {worst:.2e} (relative)")
        said = p.stdout + p.stderr
        self.assertIn(f"text position {self.e2e['image_pos0'][2][0]}", said)
        self.assertIn(f"continues at {self.e2e['image_pos0'][2][0] + self.e2e['image_n_pos'][2][0]}", said)

    def test_36_kept_conversation_with_a_picture(self):
        """11.20b [D11, 7.3] PAUSE keep with a picture, then the next turn sends the picture again: the rows are kept
        (the tower does not run again), the prompt goes on from the kept state, and the answer is one run's."""
        self.needs_the_vision_tower()
        self.e2e = q4o_read(VISION_DIR / "e2e.q4o")
        self.nonsquare = q4o_read(VISION_DIR / "nonsquare.q4o")
        proc, lines, info = self.pictures_engine()
        ids, geni = self.picture_chat(info)

        def line(max_new, prompt_ids):
            return f"GENI {max_new} {self.keys()} {geni} {','.join(map(str, prompt_ids))}"

        sent: dict = {}

        def pause_after(k, toks):                 # (this engine's stdin, not the class's)
            if k == 4 and "t" not in sent:
                sent["t"] = time.monotonic()
                self.send("PAUSE keep", proc)

        n = self.max_room(ids)                    # (a long answer: PAUSE lands before the end)
        got = self.gen(n, ids=ids, raw=line(n, ids), proc=proc, lines=lines, on_token=pause_after)
        first = self.check(got, ids, n)
        self.assertEqual(first["finish"], "cancel", got["DONE"])
        self.prompt_end(got, sent, "PAUSE keep with a picture")
        part = got["T"]
        follow = ids + part
        again = self.gen(8, ids=follow, raw=line(8, follow), proc=proc, lines=lines)
        second = self.check(again, follow, 8)
        self.assertEqual(second["finish"], "length", again["DONE"])
        self.assertGreaterEqual(second["reused"], len(ids) - 1,
                                f"the follow-up reused {second['reused']} of the {len(ids)} prompt tokens")
        self.assertEqual([n for n in again["NOTE"] if "vision tower reads" in n], [],
                         f"the kept conversation read the picture again: {again['NOTE']}")
        whole = self.gen(len(part) + 8, ids=ids, raw=line(len(part) + 8, ids), proc=proc, lines=lines)
        self.check(whole, ids, len(part) + 8)
        self.assertEqual(part + again["T"], whole["T"], "the kept answer and its follow-up wrote other tokens than "
                                                       "one run")
        self.quit(proc, "the pictures' engine")

    def test_37_pictures_without_mmproj(self):
        """11.20b [D11] a GENI to an engine started without --mmproj: one ERR naming the flag, DONE cancel, nothing
        read."""
        self.needs_the_vision_tower()
        self.e2e = q4o_read(VISION_DIR / "e2e.q4o")
        self.nonsquare = q4o_read(VISION_DIR / "nonsquare.q4o")
        proc, lines, _ = self.spawn_ready("no-mmproj", self.args)
        ids, geni = self.picture_chat()
        got = self.gen(4, ids=ids, proc=proc, lines=lines, allow_err=True,
                       raw=f"GENI 4 {self.keys()} {geni} {','.join(map(str, ids))}")
        self.refused(got, len(ids), "GENI without --mmproj")
        self.assertIn("--mmproj", got["ERR"][-1][1], got["ERR"])
        self.assertIn("GENI", got["ERR"][-1][1], got["ERR"])
        self.quit(proc, "an engine without --mmproj")

    def test_38_a_broken_picture_file(self):
        """11.20b [3.3, 4.9] a truncated MMI1 file, and a picture placed past the prompt's ids: ERR naming it."""
        self.needs_the_vision_tower()
        self.e2e = q4o_read(VISION_DIR / "e2e.q4o")
        self.nonsquare = q4o_read(VISION_DIR / "nonsquare.q4o")
        proc, lines, info = self.pictures_engine()
        ids, geni = self.picture_chat(info)
        bad = Path(self.tmp.name) / "bad.mmi1"
        bad.write_bytes(b"MMI1" + struct.pack("<i", 3) + bytes(8))       # (says 3 pictures, holds none)
        got = self.gen(4, ids=ids, proc=proc, lines=lines, allow_err=True,
                       raw=f"GENI 4 {self.keys()} {bad} {','.join(map(str, ids))}")
        self.refused(got, len(ids), "a truncated MMI1 file")
        self.assertIn("truncated", got["ERR"][-1][1])
        width, height = self.nonsquare["chunk0.size"][2]
        short = Path(self.tmp.name) / "short.mmi1"                        # (placed at the prompt's last id)
        short.write_bytes(struct.pack("<4si", b"MMI1", 1) + struct.pack("<qii", len(ids) - 1, width, height) +
                          (VISION_DIR / "nonsquare.rgb").read_bytes())
        got = self.gen(4, ids=ids, proc=proc, lines=lines, allow_err=True,
                       raw=f"GENI 4 {self.keys()} {short} {','.join(map(str, ids))}")
        self.refused(got, len(ids), "a picture past the prompt's ids")
        self.assertIn("image tokens", got["ERR"][-1][1])
        self.quit(proc, "the pictures' engine")

    def test_39_the_answer_after_a_picture_sits_where_the_text_goes_on(self):
        """11.20b [3.3, D11] a GENI whose prompt ends at its last image token: the answer's first token takes the
        position the text after the picture continues at (p0 + max(nx, ny)), so the tokens after it are the ones the
        same prompt with that first token in it gives.  --prompt-cache 0: both are read with the same chunking."""
        self.needs_the_vision_tower()
        self.e2e = q4o_read(VISION_DIR / "e2e.q4o")
        self.nonsquare = q4o_read(VISION_DIR / "nonsquare.q4o")
        proc, lines, _ = self.spawn_ready("after-a-picture", self.args + ["--mmproj", str(MMPROJ_TINY),
                                                                         "--prompt-cache", "0"])
        ids, geni = self.picture_chat()
        ids = ids[:self.e2e["image_pos0"][2][0] + self.e2e["image_n_tokens"][2][0]]   # (stops at the picture's last row)

        def line(max_new, prompt):
            return f"GENI {max_new} {self.keys()} {geni} {','.join(map(str, prompt))}"

        first = self.gen(3, ids=ids, raw=line(3, ids), proc=proc, lines=lines)
        self.check(first, ids, 3)
        follow = ids + first["T"][:1]
        again = self.gen(3, ids=follow, raw=line(3, follow), proc=proc, lines=lines)
        self.check(again, follow, 3)
        self.assertEqual(first["T"][1:], again["T"][:2],
                         f"a prompt that ends at its picture, then the same tokens in the prompt: {first['T']} and "
                         f"{again['T']} (the answer's position after the picture is not mtmd's)")
        self.quit(proc, "the engine after a picture")

    def test_90_quit_mid_request(self):
        """11.22 [D12] QUIT during a request: its DONE ... cancel, then only NOTE lines, exit code 0 in time."""
        sent: dict = {}
        n = self.max_room(self.prompt)
        got = self.gen(n, self.keys(), on_token=self.after(2, "QUIT", sent))
        r = self.check(got, self.prompt, n)
        self.assertEqual(r["finish"], "cancel")
        self.prompt_end(got, sent, "QUIT")
        after = []
        end = time.monotonic() + QUIT_S + 10
        while time.monotonic() < end:
            try:
                item = self.lines.get(timeout=max(0.1, end - time.monotonic()))
            except queue.Empty:
                break
            if item is None:
                break
            after.append(item[1])
        self.assertFalse([x for x in after if not x.startswith("NOTE ")], f"stdout after QUIT: {after[:5]}")
        try:
            rc = self.proc.wait(timeout=max(1.0, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            self.fail(f"QUIT did not end the engine within {QUIT_S + 10:.0f} s")
        self.assertEqual(rc, 0)

    def test_99_end_of_input(self):
        """11.22 [D12] a second start: the end of stdin during a request ends it (DONE cancel) and the engine
        (exit code 0)."""
        if os.environ.get("MAYA_TEST_Q4_EOF", "1") == "0":
            self.skipTest("MAYA_TEST_Q4_EOF=0")
        cls = type(self)
        log_start = self.log_path.stat().st_size
        cls.proc2, lines, cls.log2, _ = cls.start()
        ready, before, _, _ = self.wait_ready(lines)
        self.assertIsNotNone(ready, f"the second start: no READY; stdout {before[-5:]}")
        self.assertTrue(self.log_path.stat().st_size > log_start, "the second start wrote no log")
        n = self.max_room(self.prompt)
        ids = ",".join(map(str, self.prompt))
        cls.proc2.stdin.write(f"GEN {n} {self.keys()} {ids}\n")
        cls.proc2.stdin.flush()
        done, closed = None, False
        end = time.monotonic() + LINE_S
        while done is None and time.monotonic() < end:
            try:
                item = lines.get(timeout=max(0.1, end - time.monotonic()))
            except queue.Empty:
                break
            if item is None:
                break
            line = item[1]
            if line.startswith("T ") and not closed:
                closed = True
                cls.proc2.stdin.close()
            elif line.startswith("DONE"):
                done = line.split()[1:]
        self.assertTrue(closed, "no token before the end of input")
        self.assertIsNotNone(done, "no DONE after the end of input")
        self.assertEqual(done[4], "cancel", done)
        try:
            rc = cls.proc2.wait(timeout=QUIT_S + 10)
        except subprocess.TimeoutExpired:
            self.fail(f"the end of stdin did not end the engine within {QUIT_S + 10:.0f} s")
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
