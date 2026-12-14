#!/usr/bin/env python3
"""Maya's server started cold on this port's engine, in a row, with the kernel log read around them.

    python3 sycl/tests/cold_starts.py --engine sycl=<config>.json --probe <build>/sycl_probe --out <dir>
        [--starts 2] [--port 8097] [--load-seconds 1500] [--free-gib 1.0] [--max-tokens 64] [--sleep-seconds 60]

A start is cold when no engine is running before it. Each one: the server from the config (as known_patterns.py
starts it), /health in service, one question answered over HTTP, then each card's free memory read with the probe's
`--free` (the cards' figures alone: nothing is allocated); then the server is stopped and its engine has ended before
the next start. What the engine itself says of its card's free memory (with everything loaded, and after the prompt)
is kept from the lines it wrote to its log during that start, and so is the order the engine says its tiers filled
in. After the last stop the harness waits up to
--sleep-seconds for each card to fall asleep on its own and, when one has, reads it again, which wakes it: a card
that does not come back fails the run, and one that stays awake (a desktop holds it) is said so. The kernel log
(journalctl -k) is read once before the first start (its last lines are kept in <dir>/dmesg-before.log), and what the
kernel said during the run is read by time after that last reading, as lines without their stamps: journalctl --since
the run's start. Not as the difference of two counts: a journal that keeps only its newest minutes (one that a dead
card's flood fills holds about twenty on this machine) has as many copies of a repeated line at the end of a run as at
its start, and a difference of counts shows none of them (2026-11-29).

It passes when every start answered, each engine ended at its server's stop, after each answer every card has at
least --free-gib free, every card that fell asleep came back, the engine filled its tiers in its expert profile's order
where it loaded one, and no line of the delta has the graphics driver (xe)
telling of a fault, an error, a reset, a hang or a card it could not wake, of a card the runtime listed in the run.
What the kernel says of a card the runtime did not list in the run (dead or gone before it began) is written with its
count and not counted: on 2026-11-29 the kernel reported a card whose wake-up had failed ten lines a second, whatever
ran. <dir>/restart.log says each start and the
verdict, <dir>/dmesg-delta.log holds the delta, and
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
NAMED = re.compile(r"xe ([0-9a-f:.]+): ")
DUMP_LINE = re.compile(r"\s{10,}(?:ASID|Faulted Address|FaultType|AccessType|FaultLevel|EngineClass|EngineInstance"
                       r"|ClientType|SourceType|Physical Address|Aux Data):")
TROUBLE = re.compile(r"Fault|ERROR|reset|hung|hang|wedged|timed?\s?out|CAT error|underflow|device inaccessible|giving up",
                     re.IGNORECASE)
FREE_LINE = re.compile(r"free=(-?[\d.]+)GiB .*pci=(\S+)")
LOADED = re.compile(r"(\d+) MiB of VRAM free with everything loaded")
PROMPT_READ = re.compile(r"VRAM free CUDA\d [\d.]+ of [\d.]+ GB before, ([\d.]+) after")
PROFILE_LOADED = re.compile(r"glm fast: the expert profile \S+ ranks (\d+) \(layer, expert\) pairs")
TIERS_FILL = re.compile(r"glm fast: CUDA\d the tiers fill in (.+)")
ENGINE_EXIT, FAILED_EXIT = 2, 1


def kernel_log(since: str | None = None) -> list[str]:
    """The kernel's own lines without their stamps and hosts: the whole boot's, or those since `since`, a wall-clock
    time as journalctl takes it. Read by time, not as the difference of two readings: a journal that keeps only its
    newest minutes has as many copies of a repeated line at the end of a run as at its start, and a difference of
    counts shows none of them (2026-11-29: a card the kernel reported ten times a second went unseen that way)."""
    command = ["journalctl", "-k", "--no-pager", "-o", "short-monotonic"] + ([] if since is None else ["--since", since])
    run = subprocess.run(command, capture_output=True, text=True, timeout=120)
    return [m.group(1) for line in run.stdout.splitlines() if (m := STAMP.match(line))]


def is_trouble(line: str) -> bool:
    driver = DRIVER_LINE.search(line)
    return bool(driver and TROUBLE.search(driver.group(1))) or bool(DUMP_LINE.match(line))


def trouble(lines: list[str]) -> list[str]:
    """The lines in which the graphics driver (xe) tells of a fault, an error, a reset or a hang: its own lines with
    such a word, and the indented lines of its fault dumps, which carry no prefix of their own."""
    return [line for line in lines if is_trouble(line)]


def attributed(lines: list[str], listed: set[str]) -> tuple[list[str], dict[str, list[str]]]:
    """The driver's lines of trouble (`trouble`) in two: those that fail the run, and by address those of a card the
    runtime did not list in it. A run is failed by what the driver says of a listed card, by a fault dump (which belongs
    to the card of the line before it) and by a line that names no card. What it says of a card that is not among
    `listed` is kept apart: that card was dead or gone before the run began, and the kernel keeps reporting it while
    nothing of the run can reach it. With no card listed nothing is known to be gone, and every line fails the run."""
    failing: list[str] = []
    gone: dict[str, list[str]] = {}
    owner = ""
    for line in lines:
        named = NAMED.match(line)
        if named:
            owner = named.group(1)
        if not is_trouble(line):
            continue
        if listed and owner and owner not in listed:
            gone.setdefault(owner, []).append(line)
        else:
            failing.append(line)
    return failing, gone


def free_memory(probe: pathlib.Path) -> dict[str, float]:
    run = subprocess.run([str(probe), "--free"], capture_output=True, text=True, timeout=300)
    return {pci: float(gib) for gib, pci in FREE_LINE.findall(run.stdout)}


def engine_report(text: str) -> dict[str, Any]:
    """What the engine says of its card's free memory in the lines it wrote during one start: what it had free with
    everything loaded (MiB), and what after the last prompt it read (GiB); and of its expert profile: how many pairs
    it loaded, and the order it says its tiers filled in. None for a figure the lines do not hold."""
    loaded, after = LOADED.findall(text), PROMPT_READ.findall(text)
    profile, filled = PROFILE_LOADED.findall(text), TIERS_FILL.findall(text)
    return {"loaded_free_mib": int(loaded[-1]) if loaded else None,
            "free_gib_after_the_prompt": float(after[-1]) if after else None,
            "expert_profile_pairs": int(profile[-1]) if profile else None,
            "tiers_fill_in": filled[-1] if filled else None}


def account(report: dict[str, Any] | None) -> str:
    """The engine's account for the report's line of a start: its card's free memory and the order its tiers filled
    in, each when it gave it; '' when it gave neither."""
    if not report:
        return ""
    said = ""
    if report["loaded_free_mib"] is not None:
        said = f"; the engine's own account: {report['loaded_free_mib']} MiB free with everything loaded"
        after = report["free_gib_after_the_prompt"]
        said += f", {after:.1f} GiB after the prompt" if after is not None else ""
    said += f"; the tiers fill in {report['tiers_fill_in']}" if report.get("tiers_fill_in") else ""
    return said


def wrong_order(report: dict[str, Any] | None) -> str:
    """'' when a start's engine account is right on the order its tiers filled in; else why not. An engine that loaded
    an expert profile fills its tiers in that profile's order - the most-routed experts in VRAM. 2026-12-06: the
    profile's pairs were dropped from the order in a move, and for a day every start with a profile warmed its tiers
    in identifier order, to no line's saying so."""
    if not report or not report.get("expert_profile_pairs"):
        return ""
    filled = report.get("tiers_fill_in")
    if filled is None:
        return "the engine loaded an expert profile and said nothing on the order its tiers filled in"
    if not filled.endswith("the expert profile's order"):
        return f"the engine loaded an expert profile and says the tiers fill in {filled}"
    return ""


def idle_and_wake(pci: str, probe: pathlib.Path, seconds: int,
                  status: pathlib.Path | None = None) -> dict[str, Any]:
    """After the last stop: whether the card at `pci` falls asleep on its own within `seconds` (its runtime status
    read each second), and, when it has, whether it answers the probe's reading again, which wakes it. A card that
    stays awake is held by something (a desktop): said so, and not counted against the run."""
    status = status or pathlib.Path("/sys/bus/pci/devices") / pci / "power/runtime_status"
    t0 = time.monotonic()
    state = status.read_text().strip() if status.is_file() else "absent"
    while state not in ("suspended", "absent") and time.monotonic() - t0 < seconds:
        time.sleep(1)
        state = status.read_text().strip()
    card: dict[str, Any] = {"pci": pci, "went_to_sleep": state == "suspended", "power_state": state,
                            "after": round(time.monotonic() - t0, 1)}
    if card["went_to_sleep"]:
        again = free_memory(probe)
        card.update(woke=pci in again, free_gib_after_wake=again.get(pci))
    return card


def after_the_last_stop(card: dict[str, Any]) -> str:
    """The report's line on a card after the last stop: whether it fell asleep, and came back."""
    if not card["went_to_sleep"]:
        return (f"did not fall asleep within {card['after']:.0f} s of the last stop (its power state: "
                f"{card['power_state']}); not read again")
    if not card["woke"]:
        return f"fell asleep {card['after']:.0f} s after the last stop and DID NOT come back when read"
    return (f"fell asleep {card['after']:.0f} s after the last stop and came back when read, with "
            f"{card['free_gib_after_wake']:.2f} GiB free")


def not_listed_lines(gone: dict[str, list[str]]) -> list[str]:
    """The report's lines on the cards the runtime did not list in the run: how many of the driver's lines of trouble
    name each, and what they say, each distinct line once with its count."""
    out: list[str] = []
    for pci, lines in sorted(gone.items()):
        out.append(f"the card at {pci}, which the runtime did not list in this run (dead or gone before it began): "
                   f"{len(lines)} of the driver's lines of trouble name it; not counted against the run:")
        out += [f"   {count} x {line}" for line, count in collections.Counter(lines).most_common(6)]
    return out


def cold_start(config: pathlib.Path, exe: pathlib.Path, port: int, log: pathlib.Path, load_seconds: int,
               question: str, max_tokens: int, probe: pathlib.Path,
               engine_log: pathlib.Path | None = None) -> dict[str, Any]:
    t0 = time.monotonic()
    mark = engine_log.stat().st_size if engine_log is not None and engine_log.is_file() else 0
    with Server(config, port, log, load_seconds):
        body = {"messages": [{"role": "user", "content": question}], "max_tokens": max_tokens, "temperature": 0,
                "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
        status, reply = call(port, "POST", "/v1/chat/completions", body, timeout=3600)
        choice = ((reply or {}).get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content")) or ""
        free = free_memory(probe)
    written = ""
    if engine_log is not None and engine_log.is_file():
        with engine_log.open("rb") as stream:
            stream.seek(mark)
            written = stream.read().decode("utf-8", "replace")
    return {"status": status, "text": text[:300], "free_gib": free, "seconds": round(time.monotonic() - t0),
            "engine_ended": engine_gone(exe), "engine_report": engine_report(written)}


def judge(starts: list[dict[str, Any]], bad: list[str], free_gib: float,
          idle: list[dict[str, Any]] | tuple[dict[str, Any], ...] = ()) -> tuple[bool, list[str]]:
    why = [f"start {i + 1} answered nothing (HTTP {s['status']})" for i, s in enumerate(starts) if not s["text"].strip()]
    why += [f"start {i + 1}: its engine had not ended 180 s after the server's stop" for i, s in enumerate(starts)
            if not s["engine_ended"]]
    why += [f"start {i + 1}: {wrong_order(s.get('engine_report'))}"
            for i, s in enumerate(starts) if wrong_order(s.get("engine_report"))]
    why += [f"start {i + 1}: {pci} has {gib:.2f} GiB free, under {free_gib:g}" for i, s in enumerate(starts)
            for pci, gib in s["free_gib"].items() if gib < free_gib]
    why += [f"the card at {card['pci']} fell asleep after the last stop and did not come back when read"
            for card in idle if card["went_to_sleep"] and not card["woke"]]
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
    ap.add_argument("--sleep-seconds", type=int, default=60,
                    help="how long to wait after the last stop for each card to fall asleep on its own")
    ap.add_argument("--question", default=QUESTION)
    args = ap.parse_args()
    engines = dict(e.split("=", 1) for e in args.engine)
    if list(engines) != ["sycl"]:
        print("cold starts: --engine sycl=<config> once", file=sys.stderr)
        return ENGINE_EXIT
    config = pathlib.Path(engines["sycl"])
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    exe, engine_log = pathlib.Path(cfg["exe"]), pathlib.Path(cfg["log"]) if cfg.get("log") else None
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    before = kernel_log()
    args.out.joinpath("dmesg-before.log").write_text(
        f"{len(before)} lines of the kernel's at the start; the last 200 of them, newest last:\n"
        + "".join(line + "\n" for line in before[-200:]), encoding="utf-8")
    starts: list[dict[str, Any]] = []
    try:
        for i in range(args.starts):
            start = cold_start(config, exe, args.port, args.out / f"start-{i + 1}.server.log", args.load_seconds,
                               args.question, args.max_tokens, pathlib.Path(args.probe), engine_log)
            starts.append(start)
            print(f"start {i + 1}: HTTP {start['status']}, {len(start['text'])} characters in {start['seconds']} s; "
                  f"free {start['free_gib']}; the engine ended: {start['engine_ended']}", flush=True)
    except RuntimeError as exc:
        args.out.joinpath("restart.log").write_text(f"a server did not come up: {exc}\n", encoding="utf-8")
        print(f"cold starts: a server did not come up: {exc}", file=sys.stderr)
        return ENGINE_EXIT
    listed = {pci for start in starts for pci in start["free_gib"]}
    idle = [idle_and_wake(pci, pathlib.Path(args.probe), args.sleep_seconds) for pci in sorted(listed)]
    gained = kernel_log(since=started)
    bad, gone = attributed(gained, listed)
    passed, why = judge(starts, bad, args.free_gib, idle)
    args.out.joinpath("dmesg-delta.log").write_text("".join(line + "\n" for line in gained), encoding="utf-8")
    args.out.joinpath("cold-starts.json").write_text(json.dumps(
        {"pass": passed, "starts": starts, "free_gib": args.free_gib, "idle": idle, "driver_lines": bad, "why": why,
         "not_listed": {pci: {"lines": len(lines), "said": dict(collections.Counter(lines))}
                        for pci, lines in gone.items()}},
        indent=1), encoding="utf-8")
    lines = [f"start {i + 1}: HTTP {s['status']}, answered {'yes' if s['text'].strip() else 'nothing'} in "
             f"{s['seconds']} s; free after the answer "
             + (", ".join(f"{pci} {gib:.2f} GiB" for pci, gib in s["free_gib"].items()) or "not read")
             + f"; the engine ended: {'yes' if s['engine_ended'] else 'NO'}; the answer: {s['text'][:120]!r}"
             + account(s.get("engine_report"))
             for i, s in enumerate(starts)]
    lines += [f"the card at {card['pci']}: {after_the_last_stop(card)}" for card in idle]
    lines.append(f"the kernel log gained {len(gained)} line(s); the driver's lines of fault, error, reset or hang: "
                 f"{len(bad)}")
    lines += [f"   {line}" for line in bad]
    lines += not_listed_lines(gone)
    lines.append("PASS" if passed else "FAIL: " + "; ".join(why))
    args.out.joinpath("restart.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if passed else FAILED_EXIT


if __name__ == "__main__":
    sys.exit(main())
