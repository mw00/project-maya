#!/usr/bin/env python3
"""Maya's server started cold on this port's engine, in a row, with the kernel log read around them.

    python3 sycl/tests/cold_starts.py --engine sycl=<config>.json --probe <build>/sycl_probe --out <dir>
        [--starts 2] [--port 8097] [--load-seconds 1500] [--free-gib 1.0] [--max-tokens 64]

A start is cold when no engine is running before it. Each one: the server from the config (as known_patterns.py
starts it), /health in service, one question answered over HTTP, then each card's free memory read with the probe's
`--free` (the cards' figures alone: nothing is allocated); then the server is stopped and its engine has ended before
the next start. The kernel log (journalctl -k) is read before the first start and after the last stop, as lines
without their stamps; the delta is what the second reading has beyond the first.

It passes when every start answered, each engine ended at its server's stop, after each answer every card has at
least --free-gib free, and no line of the delta has the graphics driver (xe) telling of a fault, an error, a reset
or a hang. <dir>/restart.log says each start and the verdict, <dir>/dmesg-delta.log holds the delta, and
<dir>/cold-starts.json the facts. Exit 0 when it passes, 1 when it does not, 2 when a server did not come up.
"""
import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys
import time
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from sycl.tests import known_patterns  # noqa: E402

Server, call, engine_gone = known_patterns.Server, known_patterns.call, known_patterns.engine_gone

QUESTION = "What is 17 multiplied by 23? Answer with the number alone."
STAMP = re.compile(r"\[\s*[\d.]+\] \S+ kernel: (.*)")
DRIVER_LINE = re.compile(r"xe \S+: (.*)")
DUMP_LINE = re.compile(r"\s{10,}(?:ASID|Faulted Address|FaultType|AccessType|FaultLevel|EngineClass|EngineInstance"
                       r"|ClientType|SourceType|Physical Address|Aux Data):")
TROUBLE = re.compile(r"Fault|ERROR|reset|hung|hang|wedged|timed?\s?out|CAT error", re.IGNORECASE)
FREE_LINE = re.compile(r"free=(-?[\d.]+)GiB .*pci=(\S+)")
ENGINE_EXIT, FAILED_EXIT = 2, 1


def kernel_log() -> list[str]:
    run = subprocess.run(["journalctl", "-k", "--no-pager", "-o", "short-monotonic"], capture_output=True,
                         text=True, timeout=120)
    return [m.group(1) for line in run.stdout.splitlines() if (m := STAMP.match(line))]


def delta(before: list[str], after: list[str]) -> list[str]:
    """What `after` has beyond `before`, a line kept as often as it occurs more there, in `after`'s order."""
    seen: collections.Counter[str] = collections.Counter(before)
    out: list[str] = []
    for line in after:
        if seen[line] > 0:
            seen[line] -= 1
        else:
            out.append(line)
    return out


def trouble(lines: list[str]) -> list[str]:
    """The lines in which the graphics driver (xe) tells of a fault, an error, a reset or a hang: its own lines with
    such a word, and the indented lines of its fault dumps, which carry no prefix of their own."""
    out: list[str] = []
    for line in lines:
        driver = DRIVER_LINE.search(line)
        if (driver and TROUBLE.search(driver.group(1))) or DUMP_LINE.match(line):
            out.append(line)
    return out


def free_memory(probe: pathlib.Path) -> dict[str, float]:
    run = subprocess.run([str(probe), "--free"], capture_output=True, text=True, timeout=300)
    return {pci: float(gib) for gib, pci in FREE_LINE.findall(run.stdout)}


def cold_start(config: pathlib.Path, exe: pathlib.Path, port: int, log: pathlib.Path, load_seconds: int,
               question: str, max_tokens: int, probe: pathlib.Path) -> dict[str, Any]:
    t0 = time.monotonic()
    with Server(config, port, log, load_seconds):
        body = {"messages": [{"role": "user", "content": question}], "max_tokens": max_tokens, "temperature": 0,
                "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        status, reply = call(port, "POST", "/v1/chat/completions", body, timeout=3600)
        choice = ((reply or {}).get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        free = free_memory(probe)
    return {"status": status, "text": text[:300], "free_gib": free, "seconds": round(time.monotonic() - t0),
            "engine_ended": engine_gone(exe)}


def judge(starts: list[dict[str, Any]], bad: list[str], free_gib: float) -> tuple[bool, list[str]]:
    why = [f"start {i + 1} answered nothing (HTTP {s['status']})" for i, s in enumerate(starts) if not s["text"].strip()]
    why += [f"start {i + 1}: its engine had not ended 180 s after the server's stop" for i, s in enumerate(starts)
            if not s["engine_ended"]]
    why += [f"start {i + 1}: {pci} has {gib:.2f} GiB free, under {free_gib:g}" for i, s in enumerate(starts)
            for pci, gib in s["free_gib"].items() if gib < free_gib]
    why += [f"the kernel log gained {len(bad)} line(s) of the driver: {bad[0][:160]}", *bad] if bad else []
    return bool(starts) and not why, why


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--engine", action="append", default=[], metavar="NAME=CONFIG",
                    help="the port's engine by the config maya's server starts it from (NAME=sycl)")
    ap.add_argument("--probe", type=pathlib.Path, required=True, help="the port's build's sycl_probe")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--starts", type=int, default=2)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--load-seconds", type=int, default=1500)
    ap.add_argument("--free-gib", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--question", default=QUESTION)
    args = ap.parse_args()
    engines = dict(e.split("=", 1) for e in args.engine)
    if list(engines) != ["sycl"]:
        print("cold starts: --engine sycl=<config> once", file=sys.stderr)
        return ENGINE_EXIT
    config = pathlib.Path(engines["sycl"])
    exe = pathlib.Path(json.loads(config.read_text(encoding="utf-8-sig"))["exe"])
    args.out.mkdir(parents=True, exist_ok=True)
    before = kernel_log()
    starts: list[dict[str, Any]] = []
    try:
        for i in range(args.starts):
            start = cold_start(config, exe, args.port, args.out / f"start-{i + 1}.server.log", args.load_seconds,
                               args.question, args.max_tokens, pathlib.Path(args.probe))
            starts.append(start)
            print(f"start {i + 1}: HTTP {start['status']}, {len(start['text'])} characters in {start['seconds']} s; "
                  f"free {start['free_gib']}; the engine ended: {start['engine_ended']}", flush=True)
    except RuntimeError as exc:
        args.out.joinpath("restart.log").write_text(f"a server did not come up: {exc}\n", encoding="utf-8")
        print(f"cold starts: a server did not come up: {exc}", file=sys.stderr)
        return ENGINE_EXIT
    gained = delta(before, kernel_log())
    bad = trouble(gained)
    passed, why = judge(starts, bad, args.free_gib)
    args.out.joinpath("dmesg-delta.log").write_text("".join(line + "\n" for line in gained), encoding="utf-8")
    args.out.joinpath("cold-starts.json").write_text(json.dumps(
        {"pass": passed, "starts": starts, "free_gib": args.free_gib, "driver_lines": bad, "why": why}, indent=1),
        encoding="utf-8")
    lines = [f"start {i + 1}: HTTP {s['status']}, answered {'yes' if s['text'].strip() else 'nothing'} in "
             f"{s['seconds']} s; free after the answer "
             + (", ".join(f"{pci} {gib:.2f} GiB" for pci, gib in s["free_gib"].items()) or "not read")
             + f"; the engine ended: {'yes' if s['engine_ended'] else 'NO'}; the answer: {s['text'][:120]!r}"
             for i, s in enumerate(starts)]
    lines.append(f"the kernel log gained {len(gained)} line(s); the driver's lines of fault, error, reset or hang: "
                 f"{len(bad)}")
    lines += [f"   {line}" for line in bad]
    lines.append("PASS" if passed else "FAIL: " + "; ".join(why))
    args.out.joinpath("restart.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if passed else FAILED_EXIT


if __name__ == "__main__":
    sys.exit(main())
