#!/usr/bin/env python3
"""tools/ci/stall_probe.py - one long GLM request under a frozen-stream watcher (#1447, #1448).

Starts a build with a probe config, sends one GEN request (a prompt from a text file or an exact token-id file),
watches its engine log for `glm stream wait: ... stuck ...` (and for the older `no progress for ...` watchdog line),
and captures a bundle at the FIRST report, before the serve watchdog or a SIGINT ends the engine:

    capture/trigger.txt       the line that fired, with the site the engine waited on
    capture/engine-tail.log   the last 400 lines of the engine log
    capture/gdb.txt           gdb -p <pid> -batch -ex "thread apply all bt"
    capture/wchan.txt         every engine thread's /proc wchan
    capture/status.txt        /proc/<pid>/status (RSS, swap, major faults)
    capture/nvidia-smi.txt    per-GPU utilisation, power and memory at the moment of the report
    capture/dflash-{tl,stats}.txt  the round's phase and draft stats, if the env was set
    meta.json                 what fired, when, the request's tokens/s, and the recovery measurement

Nothing here changes the engine's defaults: the script only sets the knobs it was asked to test.  The engine's
answers and the load are those of the config.  Exit codes: 0 ran, 2 load/request failed, 3 timed out.

    python tools/ci/stall_probe.py --tree DIR --config FILE.json --gpus 0,1,2,3,4,5,6,7,8 \
        --prompt /path/prompt.txt --max-new 1200 --ctx 262144 --label 9gpu-baseline \
        [--env K=V ...] [--arg "--name value" ...] [--drop --name ...] [--fail] [--attach PID --log FILE]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WAIT_RE = re.compile(r"glm stream wait: (?P<site>.*?) stuck for (?P<s>\d+) s \(handle (?P<h>0x[0-9a-fA-F]+)\)")
OLD_RE = re.compile(r"no progress for (?P<s>\d+) s")
THINK_RE = re.compile(r"thinking: (?P<n>\d+) of max \d+, (?P<sp>[\d.]+) tok/s")
QUESTION = "Explain in three sentences why the sky is blue."


def tokenizer_module(cfg: dict, tree: Path, roots=()):
    """The bench tokenizer needs `regex`; the install's venv has it, the system python often does not."""
    try:
        import strata_tokenizer as ST          # noqa: PLC0415
        return ST
    except ModuleNotFoundError as e:
        if e.name != "regex":
            raise
        rels = (".venv/bin/python3", ".venv/bin/python", ".venv/Scripts/python.exe",
                "venv/bin/python3", "venv/Scripts/python.exe")
        roots = list(roots) + [Path(cfg.get("cwd") or tree), tree, Path.home() / "maya-ci" / "python"]
        for root in roots:
            if not root or not str(root):
                continue
            candidates = [root] if root.name.startswith("python") else [root / rel for rel in rels]
            for py in candidates:
                if py.is_file() and Path(sys.executable).resolve() != py.resolve():
                    print(f"STALL: system python lacks 'regex'; restarting under {py}", flush=True)
                    os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])
        raise SystemExit("STALL: the tokenizer needs the 'regex' module. Run this with the install's .venv python "
                         "(e.g. /media/alex/CUSU960/opt/maya/project-maya/.venv/bin/python3), pip install regex, "
                         "or pass --prompt-ids FILE to replay ids made elsewhere.")


def ask(prompt_file: str | None, ids_file: str | None) -> tuple[str | None, list[int] | None]:
    if ids_file:
        return None, json.loads(Path(ids_file).read_text())
    if prompt_file:
        return Path(prompt_file).read_text(encoding="utf-8"), None
    return QUESTION, None


def shell(cmd: list[str], timeout: float) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"[capture skipped: {e}]\n"


def capture(out: Path, pid: int | None, engine_log: Path, trigger: str, n: int, tl: Path, stats: Path) -> dict:
    """One bundle, taken while the engine is still alive and the request still stuck."""
    d = out / f"capture-{n}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "trigger.txt").write_text(trigger.rstrip() + "\n")
    try:
        lines = engine_log.read_text(encoding="utf-8", errors="replace").splitlines()
        (d / "engine-tail.log").write_text("\n".join(lines[-400:]) + "\n")
    except OSError as e:
        (d / "engine-tail.log").write_text(f"[no log: {e}]\n")
    if pid:
        gdb = shutil.which("gdb")
        (d / "gdb.txt").write_text(shell([gdb, "-p", str(pid), "-batch", "-ex", "thread apply all bt"], 90)
                                   if gdb else "[gdb not found]\n")
        wchan = []
        try:
            for t in Path(f"/proc/{pid}/task").iterdir():
                try:
                    wchan.append(f"{t.name} {(t / 'wchan').read_text().strip()}")
                except OSError:
                    pass
        except OSError as e:
            wchan.append(f"[no /proc: {e}]")
        (d / "wchan.txt").write_text("\n".join(wchan) + "\n")
        try:
            (d / "status.txt").write_text(Path(f"/proc/{pid}/status").read_text())
        except OSError as e:
            (d / "status.txt").write_text(f"[no /proc: {e}]\n")
    gpu = shutil.which("nvidia-smi")
    (d / "nvidia-smi.txt").write_text(
        shell([gpu, "--query-gpu=index,utilization.gpu,power.draw,memory.used", "--format=csv,noheader"], 30)
        if gpu else "[nvidia-smi not found]\n")
    for name, src in (("dflash-tl.txt", tl), ("dflash-stats.txt", stats)):
        try:
            lines = src.read_text(encoding="utf-8", errors="replace").splitlines()
            (d / name).write_text("\n".join(lines[-120:]) + "\n")
        except OSError:
            (d / name).write_text("[not written by the engine]\n")
    return {"dir": str(d), "at": time.time()}


def tail_think(path: Path) -> dict:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    for ln in reversed(lines):
        m = THINK_RE.search(ln)
        if m:
            return {"token": int(m["n"]), "tok_s": float(m["sp"]), "line": ln.strip()}
    return {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", required=True, help="the source/build tree with tools/maya_bench.py")
    ap.add_argument("--config", required=True, help="a maya-*.json config")
    ap.add_argument("--gpus", default="", help="GPU indices, comma separated (empty: as in the config)")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--prompt", help="a text file with the exact prompt to replay")
    ap.add_argument("--prompt-ids", help="a JSON file with the exact token ids to replay")
    ap.add_argument("--max-new", type=int, default=1200)
    ap.add_argument("--label", default="probe")
    ap.add_argument("--out", default="", help="report folder (default ~/maya-ci/stall/<stamp>-<label>)")
    ap.add_argument("--timeout", type=float, default=1800, help="wall seconds for the whole probe")
    ap.add_argument("--stall-s", type=int, default=20, help="MAYA_GLM_STREAM_WAIT_S for this run")
    ap.add_argument("--fail", action="store_true", help="MAYA_GLM_STREAM_WAIT_FAIL=1: end the request at the limit")
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--arg", action="append", default=[], metavar="'--name value'")
    ap.add_argument("--drop", action="append", default=[], metavar="--name")
    ap.add_argument("--attach", type=int, help="watch an already running engine instead of starting one")
    ap.add_argument("--log", help="the attached engine's log file (with --attach)")
    ap.add_argument("--recovery", action="store_true", help="after a failed request, start a fresh engine and ask a short question")
    a = ap.parse_args()

    tree = Path(a.tree).resolve()
    sys.path[:0] = [str(tree), str(tree / "tools"), str(HERE)]
    from t1 import retarget, set_arg, drop_arg, chat_format, family_of   # noqa: E402
    import maya_bench as MB                                             # noqa: E402

    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", a.label)
    out = Path(a.out) if a.out else Path.home() / "maya-ci" / "stall" / f"{stamp}-{label}"
    out.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads(Path(a.config).read_text())
    orig_cwd = Path(raw_cfg.get("cwd") or "")
    cfg = retarget(raw_cfg, tree)
    if a.gpus:
        cfg["gpu"] = [int(x) for x in a.gpus.split(",") if x.strip()]
    args = set_arg(cfg.get("args") or [], f"--max-context {a.ctx}")
    for spec in a.arg:
        args = set_arg(args, spec)
    for key in a.drop:
        args = drop_arg(args, key)
    cfg["args"] = args
    env = dict(cfg.get("env") or {})
    for e in a.env:
        k, v = e.split("=", 1)
        env[k] = v
    env["MAYA_GLM_STREAM_WAIT_S"] = str(a.stall_s)
    if a.fail:
        env["MAYA_GLM_STREAM_WAIT_FAIL"] = "1"
    tl, stats = out / "dflash-tl.txt", out / "dflash-stats.txt"
    env.setdefault("MAYA_GLM_DFLASH_TL", str(tl))
    env.setdefault("MAYA_GLM_DFLASH_STATS", str(stats))
    cfg["env"] = env
    cfg_file = out / "used-config.json"
    cfg_file.write_text(json.dumps(cfg, indent=1))

    prompt, ids_file = ask(a.prompt, a.prompt_ids)
    if ids_file is not None:
        ids = ids_file
    else:
        fmt = chat_format(family_of(cfg), tree, Path(cfg["tokenizer"]))
        tok = tokenizer_module(cfg, tree, [orig_cwd]).Tokenizer.from_dir(Path(cfg["tokenizer"]))
        ids = tok.encode(fmt(prompt), parse_special=True)
    print(f"STALL {label}: prompt {len(ids)} tokens, ctx {a.ctx}, max-new {a.max_new}, report in {out}", flush=True)

    engine_log = Path(a.log) if a.attach and a.log else out / "engine.log"
    result: dict = {"label": label, "out": str(out), "config": str(cfg_file), "prompt_tokens": len(ids),
                    "env": env, "site": "", "trigger": "", "capture": [], "status": "running"}

    def log_event(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(f"STALL {line}", flush=True)
        with (out / "probe.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    log_event(f"probe {label}: prompt {len(ids)} tokens, ctx {a.ctx}, max-new {a.max_new}, out {out}")
    stop = threading.Event()
    hits: list[tuple[float, str]] = []
    s = None
    pid = a.attach or None

    def follow() -> None:
        pos = 0
        try:
            while not stop.is_set():
                try:
                    with engine_log.open("r", encoding="utf-8", errors="replace") as f:
                        end = f.seek(0, os.SEEK_END)          # an int, not a tuple: seek() returns the new offset
                        if end < pos:                          # a restarted engine truncated the file
                            pos = 0
                        f.seek(pos)
                        new = f.read()
                        pos = f.tell()
                except OSError as e:
                    log_event(f"follow read: {e}")
                    new = ""
                for ln in new.splitlines():
                    if (WAIT_RE.search(ln) or OLD_RE.search(ln)) and not hits:
                        hits.append((time.time(), ln.strip()))
                        log_event(f"report caught: {ln.strip()}")
                stop.wait(0.25)
        except Exception as e:                                 # noqa: BLE001 - the watcher must never die silently
            log_event(f"WATCHER DIED: {e!r}")

    def heartbeat() -> None:
        """A line a half-minute: the last token count, so a stop is visible without the engine's own log."""
        while not stop.wait(30):
            th = tail_think(engine_log)
            state = f"token {th['token']}, {th['tok_s']} tok/s" if th else "no thinking line yet"
            log_event(f"heartbeat: {state}; engine_alive={None if pid is None else s is not None and s.p.poll() is None}")

    def request() -> None:
        try:
            t0 = time.time()
            result["request_start"] = t0
            d, toks = s.gen(ids, a.max_new)
            result.update(done=d, answer_tokens=len(toks), request_s=time.time() - t0)
        except Exception as e:                              # noqa: BLE001 - the engine's own errors are data
            result["request_error"] = str(e)[:300]

    watcher = threading.Thread(target=follow, daemon=True)
    heart = threading.Thread(target=heartbeat, daemon=True)
    telemetry = None
    try:
        if not a.attach:
            cmd, env_start = MB.start_command(tree, cfg, cfg_file)
            s = MB.Session(cmd, {**env_start, **env}, cfg.get("cwd") or str(tree), engine_log)
            pid = s.p.pid
            result["load_s"] = s.load_s
            log_event(f"engine ready in {s.load_s:.0f} s, pid {pid}")
        watcher.start()
        heart.start()
        log_event("watching the engine log for a stalled wait")
        gpu = shutil.which("nvidia-smi")
        if gpu:
            with (out / "gpu-telemetry.csv").open("w") as f:
                telemetry = subprocess.Popen([gpu, "--query-gpu=index,utilization.gpu,power.draw,memory.used",
                                              "--format=csv", "-l", "2"], stdout=f, stderr=subprocess.DEVNULL)
        worker = None
        if not a.attach:
            worker = threading.Thread(target=request, daemon=True)
            worker.start()
            log_event(f"GEN sent: {a.max_new} tokens requested")
        deadline = time.time() + a.timeout
        grabbed = 0
        while time.time() < deadline:
            if hits and grabbed == 0:
                t, line = hits[0]
                m = WAIT_RE.search(line)
                result["site"] = m.group("site") if m else "watchdog"
                result["trigger"] = line
                result["report_after_s"] = round(t - (result.get("request_start") or t), 1)
                result["think"] = tail_think(engine_log)
                result["capture"].append(capture(out, pid, engine_log, line, 1, tl, stats))
                log_event(f"captured site {result['site']!r} after {result['report_after_s']} s -> capture-1")
                grabbed = 1
                if not a.fail:
                    break      # the site is known; no reason to hold the cards for the 180 s watchdog
            if not watcher.is_alive() and not hits:
                result["status"] = "watcher-error"   # the probe itself failed: the run says nothing about a freeze
                log_event("watcher stopped without a report; see probe.log")
                break
            if worker is not None and not worker.is_alive():
                break
            if pid and not a.attach and s.p.poll() is not None:
                break
            time.sleep(0.5)
        else:
            result["status"] = "timeout"
        if grabbed:
            result["status"] = "stall" if "done" not in result else "stall-then-done"
        elif "done" in result:
            result["status"] = "ok"
        elif result.get("request_error"):
            result["status"] = "request-error"
        log_event(f"request finished: status {result['status']}"
                  + (f", {result['answer_tokens']} tokens in {result['request_s']:.1f} s"
                     if result.get("answer_tokens") else ""))
        if a.recovery and result.get("request_error") and not a.attach:
            # the failed request leaves the engine alive: end it, then time a fresh engine answering a short ask
            if s is not None and s.p.poll() is None:
                s.p.terminate()
                try:
                    s.p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    s.p.kill()
                    s.p.wait()
            try:
                t0 = time.time()
                tdir = Path(cfg["tokenizer"])
                ids_short = tokenizer_module(cfg, tree, [orig_cwd]).Tokenizer.from_dir(tdir).encode(
                    chat_format(family_of(cfg), tree, tdir)(QUESTION), parse_special=True)
                cmd, env_start = MB.start_command(tree, cfg, cfg_file)
                with_s = MB.Session(cmd, {**env_start, **env}, cfg.get("cwd") or str(tree), out / "recovery.log")
                d, _ = with_s.gen(ids_short, 64)
                result["recovery_s"] = round(time.time() - t0, 1)
                result["recovery_ok"] = True
                with_s.close()
            except Exception as e:                          # noqa: BLE001
                result["recovery_ok"] = False
                result["recovery_error"] = str(e)[:300]
            log_event(f"recovery: ok={result.get('recovery_ok')}, {result.get('recovery_s', '-')} s")
    finally:
        stop.set()
        if telemetry:
            telemetry.terminate()
            try:
                telemetry.wait(timeout=10)
            except subprocess.TimeoutExpired:
                telemetry.kill()
        if s is not None:
            if s.p.poll() is None:      # a frozen engine will not answer QUIT; end the watcher's own child
                s.p.terminate()
                try:
                    s.p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    s.p.kill()
                    s.p.wait()
            s.close()
        (out / "meta.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
        log_event(f"probe done: {result['status']}, report dir {out}")
    print(f"STALL {label}: {result['status']} site={result['site']!r} -> {out / 'meta.json'}", flush=True)
    return 0 if result["status"] in ("ok", "stall") else 2


if __name__ == "__main__":
    sys.exit(main())
