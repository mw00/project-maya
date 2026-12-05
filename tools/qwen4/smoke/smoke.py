#!/usr/bin/env python3
# Project Maya - qwen4moe
"""The morning release check of maya-qwen4moe (src/qwen4moe): one run of the engine on a quant, the three answers
every release must give, and the speed standard of tools/maya_bench.py.

run.sh MODEL_DIR BACKEND calls this file; run.ps1 is the Windows twin and calls it too, so the two platforms check the
same things in the same order.

  1. the model folder: the quant's parts (unsloth's layout: the first part is what --model names), the n-gram table
     (engram/*.gguf_file, --ple), the MTP drafter (the block inside the model file: a separate MTP/*.gguf is kept for
     an engine whose --help lists --mtp, and this one does not) and the vision projector (mmproj-*.gguf, beside the
     model or in the folder) are found as tools/qwen4moe_setup.py arranges them; a tokenizer is written from the
     model's own GGUF into the run folder when the setup has not written one beside the model;
  2. serve/server.py starts on that config and three fixed requests are asked through its OpenAI API: a chat answer
     (prose), a code answer (Python) and a tool call; each must come back non-empty, in one piece, and without the
     loop guard seeing a loop. The picture question: this engine refuses GENI (no vision tower in --serve yet, INFO
     vision=none), so with --mmproj the vision tower alone is checked on a fixed picture instead, and the picture
     request is reported as not servable;
  3. the numbers: maya.py --bench (tools/maya_bench.py) on the same config - one engine session, the quiet-machine
     check, prompt and decode tokens/s and what drafting chose. The bench starts its own engine, so the server is
     stopped first (the bench refuses a machine another server holds);
  4. one summary line on stdout; everything else goes to the run folder's smoke.log.

Flags the engine does not have are not invented here: what is missing is said in the summary line (and in the
release's note), never worked around silently.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

# the three requests (fixed: the same words every morning, so two days' answers can be compared)
CHAT_Q = ("In two sentences, explain why the sky looks blue during the day and red at sunset.")
CODE_Q = ("Write a Python function fib(n) that returns the n-th Fibonacci number, with a docstring. "
          "Answer with the code only.")
TOOL_Q = "What is the weather in Lisbon right now? Use the tool for the city."
TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "The current weather in a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city's name"}},
                   "required": ["city"]}}}
MAX_TOKENS = 128          # a short answer each; the point is that it comes back whole, not that it is long
MIN_CHARS = 8             # fewer characters than this from a 35B model is not an answer
LOOP_BLOCK = 24           # a stretch of this many characters that comes back three times is a loop
# the words an answer to CHAT_Q must hold (a model that writes text of the right length about something else has not
# answered the question, and a release line that says PASS must not carry it)
TOPICAL = ("blue", "sunset", "rayleigh", "scatter", "wavelength")
SERVER_START_S = 900      # a first start pins and plans; the CPU case on a 35B quant is minutes, not seconds
DEVICES = {"cpu": "cpu", "cuda": "cuda", "hip": "hip", "sycl": "sycl"}


def now() -> str:
    return time.strftime("%H:%M:%S")


class Fail(Exception):
    """A check that did not pass, with the reason the summary line names."""


class Log:
    """The run's log: every line to the file, the same lines to the terminal when --verbose."""

    def __init__(self, path: Path, verbose: bool):
        self.path, self.verbose, self.f = path, verbose, open(path, "a", encoding="utf-8")

    def __call__(self, text: str) -> None:
        line = f"{now()} {text}"
        self.f.write(line + "\n")
        self.f.flush()
        if self.verbose:
            print(line, flush=True)


# ----------------------------------------------------------------------------------------------- the model folder
def side_files(model_dir: Path) -> dict:
    """The option files in the model folder, as the setup lays them out: {"table", "mtp", "mmproj"} (None: absent)."""
    import qwen4moe_setup as Q4S

    def first(*patterns):
        for pat in patterns:
            for p in sorted(model_dir.glob(pat)) + sorted(model_dir.parent.glob(pat)):
                if p.is_file():
                    return p
        return None

    return {"table": first("engram/*.gguf_file", "engram/*.gguf", "*engram*.gguf_file", "*engram*.gguf"),
            "mtp": first("MTP/*.gguf", "*mtp*.gguf"),
            "mmproj": Q4S.mmproj_beside(model_dir) or first("mmproj-*.gguf", "mmproj*.gguf")}


def tokenizer_dir(model_dir: Path, first: Path, run_dir: Path, log: Log) -> Path:
    """The tokenizer the server reads: the setup's beside the model when it is there, else one written from the GGUF."""
    made = model_dir / "maya-qwen4moe" / "tokenizer"
    if (made / "vocab.json").is_file():
        return made
    from serve.qwen4_tokenizer import Qwen4Tokenizer, write_pack_dir
    out = run_dir / "tokenizer"
    write_pack_dir(Qwen4Tokenizer.from_gguf(first), out)
    log(f"tokenizer written from {first.name} into {out}")
    return out


def quant_name(model_dir: Path, first: Path) -> str:
    """'UD-IQ1_S' from the first part's name (unsloth's layout), else the folder's name."""
    m = re.search(r"(UD-[A-Za-z0-9_]+)|(-Q[0-9][A-Za-z0-9_]*)", first.name)
    if m:
        return m.group(0).lstrip("-")
    m = re.search(r"([A-Za-z0-9_]+?)-0000[0-9]-of-", first.name)
    return m.group(1) if m else model_dir.name


# ------------------------------------------------------------------------------------------------ the bench's line
def bench_lines(verbose_log: Path) -> dict:
    """What maya.py --bench wrote: decode / prompt medians, drafting, GPUs, the layout (its own file, maya-bench.txt)."""
    text = ""
    for p in (verbose_log, ROOT / "maya-bench.txt"):   # (this run's own log first: maya-bench.txt is the folder's last)
        if p.is_file() and p.stat().st_size:
            text = p.read_text(encoding="utf-8", errors="replace")
            break
    out = {"decode": None, "prompt": [], "drafting": "", "gpus": "", "layout": ""}
    m = re.search(r"^\s*decode .*?median ([\d.]+)", text, re.M)
    if m:
        out["decode"] = float(m.group(1))
    for m in re.finditer(r"^\s*prompt reading: (\d+)K tokens, median ([\d.]+)(?:\s*\([^)]*\))? tokens/s", text, re.M):
        out["prompt"].append((int(m.group(1)), float(m.group(2))))
    m = re.search(r"^\s*setup: .*?drafting: (.+)$", text, re.M)
    if m:
        out["drafting"] = m.group(1).strip()
    m = re.search(r"^\s*GPUs: (.+?);", text, re.M)
    if m:
        out["gpus"] = m.group(1).strip()
    m = re.search(r"^\s*layout: (.+)$", text, re.M)
    if m:
        out["layout"] = m.group(1).strip()
    return out


def missing_modules() -> list:
    """What serve/frontend.py imports when the server starts, and what setup.py installs into Maya's .venv: a Python
    without it ends the server at that import, before any line of its own - so "the server ended during the start"
    would not name the cause, and this says it instead."""
    gone = []
    try:
        import jinja2  # noqa: F401  (only its presence is checked: the server runs on this same interpreter)
    except Exception:            # (ModuleNotFoundError, or an install that raises on import)
        gone.append("jinja2")
    return gone


def tiers(engine: dict) -> str:
    """Where the experts live, from the engine's own INFO (experts, expert_slots = VRAM, ram_slots): every expert is in
    one of VRAM, RAM and the mapped file (the drive tier), so the last is the rest.  A start that leaves ram_slots out
    has none in RAM (every expert in VRAM, or the drive tier with the RAM count capped at 0)."""
    def num(k):
        parts = str(engine.get(k) or "").split()
        try:
            return int(parts[0]) if parts else None
        except (TypeError, ValueError):
            return None
    total, vram = num("experts"), num("expert_slots") or 0
    if total is None:
        return ""
    ram = num("ram_slots") or 0
    file = max(0, total - vram - ram)
    return f"{vram} VRAM / {ram} RAM / {file} drive (of {total})"


# --------------------------------------------------------------------------------------------------------- HTTP
def post(port: int, path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.load(f)


def get(port: int, path: str, timeout: float = 30) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as f:
        return json.load(f)


def last_error(*paths: Path) -> str:
    """The engine's or the server's last plain error line in these logs, the first log that has one ('' when none):
    what a failed start says. The engine's own log is read first: its stderr goes there, the server's lines to its own."""
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        except OSError:
            continue
        for x in reversed(lines):
            x = x.strip()
            if "error:" in x.lower() or x.startswith("[maya] WARNING"):
                return x[:200]
    return ""


def wait_health(port: int, proc, limit_s: float, log: Log, engine_log: Path) -> dict:
    """The server's /health, once it answers: the engine is loaded by then (READY) or the start failed."""
    t0, said = time.time(), 0
    while time.time() - t0 < limit_s:
        if proc.poll() is not None:
            why = last_error(engine_log, log.path)
            raise Fail(f"the server ended during the start (exit {proc.returncode})" + (f": {why}" if why else "")
                       + f"; the logs are in {log.path.parent}")
        try:
            h = get(port, "/health", timeout=5)
            return h
        except (urllib.error.URLError, OSError, ValueError):
            pass
        if time.time() - t0 > said + 60:
            said = int(time.time() - t0)
            log(f"  still starting: {said} s")
        time.sleep(2)
    raise Fail(f"the server did not answer on port {port} within {int(limit_s)} s; the logs are in {log.path.parent}")


def repeated(text: str) -> str:
    """A block of LOOP_BLOCK characters or more that comes back three times (the shape of an answer stuck in a loop);
    '' when there is none."""
    for size in (LOOP_BLOCK, 2 * LOOP_BLOCK, 4 * LOOP_BLOCK):
        for i in range(0, max(0, len(text) - 3 * size), size):
            block = text[i:i + size].strip()
            if len(block) >= LOOP_BLOCK and text.count(block) >= 3:
                return block[:60]
    return ""


def answer_ok(what: str, msg: dict, guard: dict) -> list:
    """What is wrong with one answer ('' = it is an answer): not empty, long enough, in one piece, no loop."""
    text = (msg.get("content") or "")
    if isinstance(text, list):                      # (a content array: the text parts)
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    text = text.strip()
    bad = []
    if not text and not msg.get("tool_calls"):
        bad.append(f"{what}: empty answer")
    elif text and len(text) < MIN_CHARS:
        bad.append(f"{what}: {len(text)} characters only ({text[:20]!r})")
    if text:
        block = repeated(text)
        if block:
            bad.append(f"{what}: loops ({block!r} again and again)")
    if guard.get("detected") or guard.get("stopped") or guard.get("collapsed"):
        bad.append(f"{what}: the loop guard fired (detected {guard.get('detected')}, stopped {guard.get('stopped')})")
    return bad


def guard_now(port: int) -> dict:
    try:
        return get(port, "/metrics", timeout=30).get("loop_guard") or {}
    except (urllib.error.URLError, OSError, ValueError):
        return {}


def ask(port: int, body: dict, timeout: float) -> dict:
    r = post(port, "/v1/chat/completions", body, timeout)
    return (r.get("choices") or [{}])[0]


# ---------------------------------------------------------------------------------------------------- the picture
def picture_check(engine: Path, mmproj: Path, run_dir: Path, log: Log) -> str:
    """The vision tower alone on a fixed 32x32 picture (this engine reads no pictures in --serve yet, so this is what a
    release can check): the rows it writes must be numbers and not all the same.  'ok', or why not."""
    pic, out = run_dir / "picture.rgb", run_dir / "picture.rows"
    w = h = 32
    pic.write_bytes(bytes(((x * 8) % 256, (y * 8) % 256, ((x + y) * 4) % 256)[c]
                          for y in range(h) for x in range(w) for c in range(3)))
    cmd = [str(engine), "--mmproj", str(mmproj), "--encode-image", str(pic), "--dump-image", str(out),
           "--size", f"{w}x{h}"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, cwd=str(ROOT))
    except (OSError, subprocess.SubprocessError) as e:
        return f"the tower did not run ({e})"
    tail = ((r.stderr or "") + (r.stdout or "")).strip().splitlines()[-1:]
    log(f"  tower: exit {r.returncode}" + (f" - {tail[0]}" if tail else ""))
    if r.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        return f"the tower failed (exit {r.returncode})"
    import array
    a = array.array("f")
    a.frombytes(out.read_bytes()[: (out.stat().st_size // 4) * 4])
    if not a:
        return "the tower wrote no rows"
    finite = [x for x in a if x == x and abs(x) != float("inf")]
    if len(finite) < len(a):
        return "the tower's rows hold NaN or inf"
    if max(a) == min(a):
        return "the tower's rows are all the same number"
    return "ok"


# -------------------------------------------------------------------------------------------------------- the run
def engine_flags(engine: Path, log: Log) -> frozenset:
    """The flags the built engine lists in --help, read as tools/qwen4moe_setup.py reads them: an option file's flag is
    passed only where the engine takes it - the start of one that does not is 'error: unknown argument', and the run
    then dies before its first answer.  Empty when the engine does not answer --help (then no option file is passed)."""
    import qwen4moe_setup as Q4S
    try:
        r = subprocess.run([str(engine), "--help"], capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    return Q4S.flags_in_help((r.stdout or "") + (r.stderr or ""))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description="The morning release check of maya-qwen4moe.")
    ap.add_argument("model_dir", type=Path, help="the model folder (unsloth's layout) or a GGUF of it")
    ap.add_argument("backend", choices=list(DEVICES), help="the backend the engine was built for")
    ap.add_argument("--build", type=Path, help="the build folder (default: build-q4-<backend>, else build-q4)")
    ap.add_argument("--engine", type=Path, help="the engine binary (default: <build>/maya-qwen4moe)")
    ap.add_argument("--mmproj", type=Path, help="the vision projector (default: beside the model)")
    ap.add_argument("--ple", type=Path, help="the n-gram table file (default: engram/ in the model folder)")
    ap.add_argument("--mtp", type=Path, help="the drafter file (default: MTP/ in the model folder); passed only when the "
                                             "engine's --help lists --mtp - this engine drafts from the model's own block")
    ap.add_argument("--vram-cap", type=int, metavar="MIB", help="MAYA_Q4_GPU_VRAM_MIB: the device memory the engine may use")
    ap.add_argument("--drive", nargs="?", type=int, const=0, metavar="PCT",
                    help="MAYA_Q4_GPU_EXPERTS_RAM: the most percent of the experts in RAM, the rest on the drive "
                         "(no value: 0, every expert above VRAM on the drive)")
    ap.add_argument("--devices", metavar="0,1", help="the GPUs the engine uses (CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES)")
    ap.add_argument("--port", type=int, default=18096, help="the server's port (default 18096)")
    ap.add_argument("--ctx", type=int, default=16384, help="--max-context (default 16384: the bench's 8K prompt fits)")
    ap.add_argument("--kv", choices=["f16", "q8"], default="f16", help="the KV cache's format (default f16)")
    ap.add_argument("--drafting", default="auto", help="--drafting (default auto: what this PC measured)")
    ap.add_argument("--bench-wait", type=float, default=10.0, help="minutes to wait for a quiet machine (default 10)")
    ap.add_argument("--answer-timeout", type=float, default=1800.0, help="seconds one answer may take (default 1800)")
    ap.add_argument("--start-timeout", type=float, default=SERVER_START_S,
                    help=f"seconds the engine may take to load (default {SERVER_START_S})")
    ap.add_argument("--no-bench", action="store_true", help="the answers only: no speed figures, no PASS with them")
    ap.add_argument("--work", type=Path, help="the run folder (default: a new one under the system's temp)")
    ap.add_argument("--keep", action="store_true", help="keep the run folder on a pass (a failure keeps it always)")
    ap.add_argument("--verbose", action="store_true", help="the whole log on the terminal too")
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:            # (everything after the separator is the engine's, not this parser's: so an option may
        i = argv.index("--")    #  come before it - MODEL_DIR BACKEND --no-bench -- --seed 1)
        argv, extra = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    a.extra = extra

    model_dir = a.model_dir if a.model_dir.is_dir() else a.model_dir.parent
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = a.work or Path(os.environ.get("TMPDIR") or os.environ.get("TEMP") or "/tmp") / \
        f"qwen4-smoke-{a.backend}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / "smoke.log", a.verbose)
    t0 = time.time()
    log(f"qwen4moe smoke: {model_dir} on {a.backend}, run folder {run_dir}")

    build = a.build or (ROOT / f"build-q4-{a.backend}" if (ROOT / f"build-q4-{a.backend}").is_dir() else ROOT / "build-q4")
    engine = a.engine or build / ("maya-qwen4moe.exe" if os.name == "nt" else "maya-qwen4moe")

    def done(ok: bool, why: str = "", figures=None) -> int:
        """The one line: platform, backend, devices, quant, where the experts live, the speeds, PASS / FAIL."""
        f = figures or {}
        dev = f.get("gpus") or (f"CPU ({os.cpu_count()} threads)" if a.backend == "cpu" else a.devices or "?")
        prompt = ", ".join(f"{k}K {v}" for k, v in f.get("prompt") or []) or "-"
        decode = f"{f['decode']:.1f}" if f.get("decode") else "-"
        experts = f.get("tiers") or "-"
        drafting = f.get("drafting") or a.drafting
        verdict = "PASS" if ok else "FAIL" + (f" ({why})" if why else "")
        print(f"qwen4moe smoke: {platform.system().lower()}-{platform.machine()} | backend {a.backend} | "
              f"devices {dev} | quant {f.get('quant') or model_dir.name} | experts {experts} | "
              f"prompt {prompt} tok/s | decode {decode} tok/s | drafting {drafting} | {verdict}", flush=True)
        log(f"summary: {verdict} in {time.time() - t0:.0f} s; log {log.path}")
        if ok and not a.keep:
            shutil.rmtree(run_dir, ignore_errors=True)
        return 0 if ok else 1

    if not engine.is_file():
        return done(False, f"the engine is not built ({engine}) - run build.sh {a.backend}")
    miss = missing_modules()
    if miss:
        return done(False, f"this Python has no {', '.join(miss)} for the server - set Q4_PYTHON to Maya's .venv "
                           f"python ({ROOT / '.venv'}), or make it: python maya.py --setup")
    import qwen4moe_setup as Q4S
    first = Q4S.own_model(a.model_dir) if a.model_dir.is_file() else Q4S.own_model(model_dir)
    if first is None:
        return done(False, f"no Qwen4 MoE GGUF in {a.model_dir}")
    sides = side_files(model_dir)
    mmproj = a.mmproj or sides["mmproj"]
    log(f"  model {first.name}; table {sides['table']}; drafter {sides['mtp']}; vision {mmproj}")
    flags = engine_flags(engine, log)
    log(f"  engine --help: {len(flags)} flags listed" if flags else "  engine --help: no answer (no option file is passed)")

    tok_dir = tokenizer_dir(model_dir, first, run_dir, log)
    engine_log = run_dir / "engine.log"      # (the engine's own stderr: the server writes it here, its lines beside)
    env = dict(os.environ)
    if a.vram_cap is not None:
        env["MAYA_Q4_GPU_VRAM_MIB"] = str(a.vram_cap)
    if a.drive is not None:
        env["MAYA_Q4_GPU_EXPERTS_RAM"] = str(a.drive)
    cfg_env = {k: v for k, v in env.items() if k.startswith("MAYA_Q4_GPU_") or k == "MAYA_Q4_EXPERT_PROFILE"}
    args = ["--serve", "--model", str(first), "--max-context", str(a.ctx), "--kv", a.kv, "--drafting", a.drafting]
    if a.backend != "cpu":
        args += ["--backend", a.backend]
    if a.devices and "," in a.devices:
        args += ["--gpus", a.devices]
    for flag, f in (("--ple", a.ple or sides["table"]), ("--mtp", a.mtp or sides["mtp"])):
        if f is None:
            continue
        if flag not in flags:       # (the engine would refuse the start: 'error: unknown argument')
            log(f"  {flag} not passed: the engine's --help does not list it; the file is found but unused ({f})")
            continue
        args += [flag, str(f)]
    args += ["--cal-file", str(run_dir / "calibration.txt")]
    args += a.extra
    cfg = {"exe": str(engine), "args": args, "cwd": str(ROOT), "tokenizer": str(tok_dir), "backend": a.backend,
           "port": a.port, "model_name": model_dir.name, "env": cfg_env, "log": str(engine_log),
           "installer": {"family": "qwen4moe", "quant": quant_name(model_dir, first)}}
    if a.devices:
        cfg["gpu"] = [int(x) for x in a.devices.split(",") if x.strip().isdigit()]
    cfg_path = run_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    log(f"  engine {engine} {a.backend}: {' '.join(args)}")

    # ---- 1. the answers, through the server's API
    srv_log = open(run_dir / "server.log", "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "maya",
                             "--config", str(cfg_path), "--port", str(a.port)],
                            cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=srv_log, stderr=subprocess.STDOUT, env=env)
    bad, engine_info, picture = [], {}, "not asked"
    try:
        health = wait_health(a.port, proc, a.start_timeout, log, engine_log)
        log(f"  server ready: {health.get('model')}, context {health.get('max_context')}, images {health.get('images')}")
        engine_info = (get(a.port, "/metrics", timeout=60).get("engine") or {})
        requests = [
            ("chat", {"messages": [{"role": "user", "content": CHAT_Q}], "max_tokens": MAX_TOKENS}),
            ("code", {"messages": [{"role": "user", "content": CODE_Q}], "max_tokens": MAX_TOKENS}),
            ("tool", {"messages": [{"role": "user", "content": TOOL_Q}], "max_tokens": MAX_TOKENS, "tools": [TOOL]}),
        ]
        for what, body in requests:
            body.update({"model": "qwen4moe", "temperature": 0, "reasoning_effort": "none"})
            before = guard_now(a.port)
            t = time.time()
            try:
                ch = ask(a.port, body, a.answer_timeout)
            except (urllib.error.URLError, OSError, ValueError) as e:
                bad.append(f"{what}: the request failed ({e})")
                log(f"  {what}: FAILED {e}")
                continue
            msg = ch.get("message") or {}
            after = guard_now(a.port)
            delta = {k: (after.get(k, 0) or 0) - (before.get(k, 0) or 0) for k in set(before) | set(after)}
            bad += answer_ok(what, msg, delta)
            text = (msg.get("content") or "").strip()
            log(f"  {what}: {ch.get('finish_reason')} in {time.time() - t:.1f} s, {len(text)} characters"
                + (f", tool calls {len(msg.get('tool_calls') or [])}" if msg.get("tool_calls") else ""))
            log(f"    {text[:300]!r}")
            if what == "code" and text and not re.search(r"\bdef\s+fib\b", text):
                bad.append("code: the answer holds no Python function fib()")
            if what == "chat" and text and not re.search(r"\b(" + "|".join(TOPICAL) + r")", text, re.I):
                bad.append("chat: the answer says nothing about the sky's colour (none of "
                           + ", ".join(TOPICAL) + ")")
            if what == "tool":
                calls = msg.get("tool_calls") or []
                ok_call = False
                for c in calls:
                    fn = c.get("function") or {}
                    try:
                        argv = json.loads(fn.get("arguments") or "")
                    except ValueError:
                        argv = None
                    if fn.get("name") == TOOL["function"]["name"] and isinstance(argv, dict):
                        ok_call = True
                        log(f"    tool call: {fn.get('name')} {argv}")
                if not ok_call:
                    bad.append("tool: no usable tool call in the answer")
        # a picture request is refused by this engine (no vision tower in --serve): said, not asked
        if mmproj is not None:
            picture = picture_check(engine, mmproj, run_dir, log)
            if picture != "ok":
                bad.append(f"vision: {picture}")
            picture = f"tower {picture}, no picture request (the engine refuses GENI)"
        else:
            picture = "no projector"
        log(f"  picture: {picture}")
    except Fail as e:
        bad.append(str(e))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()
        for _ in range(60):                           # (the port must be free before the bench starts)
            try:
                get(a.port, "/health", timeout=2)
                time.sleep(0.5)
            except (urllib.error.URLError, OSError, ValueError):
                break
        log(f"  server stopped (exit {proc.returncode})")

    if bad:
        log("answers: " + "; ".join(bad))

    # ---- 2. the numbers, from maya.py's bench
    figures = {"tiers": tiers(engine_info)}
    if a.no_bench:
        log("bench: not asked (--no-bench)")
    elif bad:
        log("bench: not run (the answers did not pass; the speed standard runs on a build that answers)")
    else:
        cmd = [sys.executable, str(ROOT / "maya.py"), "--bench", "--config", str(cfg_path),
               "--bench-wait", str(a.bench_wait)]
        log("bench: " + " ".join(cmd))
        b = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=dict(env, MAYA_SH="1"))
        (run_dir / "bench.log").write_text((b.stdout or "") + (b.stderr or ""), encoding="utf-8")
        log(f"  bench exit {b.returncode}: " + " ".join((b.stdout or "").strip().splitlines()[-1:]))
        if b.returncode != 0:
            why = next((x.strip() for x in (b.stdout or "").splitlines() if x.strip().startswith("[X]")), "")
            why = re.sub(r"^\[[X!]\]\s*", "", why)
            bad.append(f"bench: {why or 'it did not run'}")
        figures.update(bench_lines(run_dir / "bench.log"))
        if not figures.get("decode"):
            bad.append("bench: no decode figure written")

    figs = {"quant": quant_name(model_dir, first), "gpus": figures.get("gpus"), "prompt": figures.get("prompt"),
            "decode": figures.get("decode"), "drafting": figures.get("drafting"), "tiers": tiers(engine_info)}
    return done(not bad, "; ".join(bad), figs)


if __name__ == "__main__":
    sys.exit(main())
