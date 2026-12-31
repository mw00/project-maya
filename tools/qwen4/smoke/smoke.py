#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/test-runner.md
"""Check a Qwen4 GGUF with the built engine and the v2 application server."""

from contextlib import ExitStack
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


def quant_name(model_dir: Path, first: Path) -> str:
    """'UD-IQ1_S' from the first part's name (unsloth's layout), else the folder's name."""
    m = re.search(r"(UD-[A-Za-z0-9_]+)|(-Q[0-9][A-Za-z0-9_]*)", first.name)
    if m:
        return m.group(0).lstrip("-")
    m = re.search(r"([A-Za-z0-9_]+?)-0000[0-9]-of-", first.name)
    return m.group(1) if m else model_dir.name


# ------------------------------------------------------------------------------------------------ the bench's line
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
    ap = argparse.ArgumentParser(add_help=True, description="The morning release check of maya-core.")
    ap.add_argument("model_dir", type=Path, help="the model folder (unsloth's layout) or a GGUF of it")
    ap.add_argument("backend", choices=list(DEVICES), help="the backend the engine was built for")
    ap.add_argument("--build", type=Path, help="the build folder (default: build-q4-<backend>, else build-q4)")
    ap.add_argument("--engine", type=Path, help="the engine binary (default: <build>/maya-core)")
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
    engine = a.engine or build / ("maya-core.exe" if os.name == "nt" else "maya-core")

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
    import qwen4moe_setup as Q4S
    first = Q4S.own_model(a.model_dir) if a.model_dir.is_file() else Q4S.own_model(model_dir)
    if first is None:
        return done(False, f"no Qwen4 MoE GGUF in {a.model_dir}")
    sides = side_files(model_dir)
    mmproj = a.mmproj or sides["mmproj"]
    log(f"  model {first.name}; table {sides['table']}; drafter {sides['mtp']}; vision {mmproj}")
    flags = engine_flags(engine, log)
    log(f"  engine --help: {len(flags)} flags listed" if flags else "  engine --help: no answer (no option file is passed)")

    tok_dir = first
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
    from maya_app.chat import get_dialect
    from maya_app.serve import EngineProcess, TokAdapter, create_server
    from maya_app.tok import load_tokenizer

    bad, engine_info, picture = [], {}, "not asked"
    resources = ExitStack()
    try:
        logger = resources.enter_context(engine_log.open("w", encoding="utf-8"))
        process = resources.enter_context(EngineProcess(
            [str(engine), *args], env=env, cwd=ROOT, ready_timeout=a.start_timeout,
            on_stderr_line=lambda line: print(line, file=logger, flush=True)))
        server = resources.enter_context(create_server(
            process, host="127.0.0.1", port=a.port, model_id="qwen4moe", data_dir=run_dir,
            tokenizer=TokAdapter(load_tokenizer(first)), dialect=get_dialect("qwen4moe"), enable_web_ui=False))
        _, a.port = server.start_background()
        if not get(a.port, "/health").get("running"):
            raise Fail("server did not reach READY")
        engine_info = dict(process.info)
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
        # Exercise the projector separately if present.
        if mmproj is not None:
            picture = picture_check(engine, mmproj, run_dir, log)
            if picture != "ok":
                bad.append(f"vision: {picture}")
            picture = f"tower {picture}"
        else:
            picture = "no projector"
        log(f"  picture: {picture}")
    except (Fail, RuntimeError, OSError, ValueError) as e:
        bad.append(str(e))
    finally:
        resources.close()

    if bad:
        log("answers: " + "; ".join(bad))

    figures = {"tiers": tiers(engine_info)}
    if not a.no_bench and not bad:
        result = run_dir / "timing.tsv"
        cmd = [sys.executable, str(ROOT / "tools" / "ci" / "t1.py"), "--tree", str(ROOT),
               "--engine", str(engine), "--config", str(cfg_path), "--gpus", a.devices or "0",
               "--ctx", str(a.ctx), "--results", str(result), "--logs", str(run_dir)]
        b = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
        (run_dir / "bench.log").write_text(b.stdout + b.stderr, encoding="utf-8")
        if b.returncode:
            bad.append("T1 failed, see bench.log")
        else:
            lines = result.read_text(encoding="utf-8").splitlines()
            timing = dict(zip(lines[0].split("\t"), lines[-1].split("\t")))
            figures["decode"] = float(timing["decode_tok_s(short/2K/code)"].split("/")[0])
            figures["prompt"] = [(2, timing["prompt2K_tok_s"])]

    figs = {"quant": quant_name(model_dir, first), "gpus": figures.get("gpus"), "prompt": figures.get("prompt"),
            "decode": figures.get("decode"), "drafting": figures.get("drafting"), "tiers": tiers(engine_info)}
    return done(not bad, "; ".join(bad), figs)


if __name__ == "__main__":
    sys.exit(main())
