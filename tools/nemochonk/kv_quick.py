#!/usr/bin/env python3
"""Exploratory serving timings only. Use a fresh directory and explicitly
select candidates (e.g. --select k4v3-p0-i16). Plain Q8 runs first.
Each repeat uses a new prompt row per length, in file order.
"""
import argparse
import itertools
from pathlib import Path

import kv_matrix as kv
from kv_matrix import check


def profiles(names):
    check(names and len(names) == len(set(names)), "select distinct nonbaseline profiles")
    return [kv.Q8, *(kv.parse_profile(name) for name in names)]


def workload(rows, repeats, include_8k):
    lengths = (4096, 8192) if include_8k else (4096,)
    check(repeats >= 2 and repeats * len(lengths) <= len(rows), "need at least two distinct rows per length")
    requests = [(list(range(5000, 5512)), 32)]
    for row, length in zip(rows, lengths * repeats):
        check(len(row) >= length, "short prompt")
        requests.append((row[:length], length // 64))
    check(len({ids[0] for ids, _ in requests}) == len(requests), "cold prompts must start differently")
    return requests


def totals(answers):
    return dict(kv.rates(answers), repeats=len(answers),
                accepted=sum(d["d_acc"] for d in answers), offered=sum(d["d_off"] for d in answers))


def measure(a, flags, profile, requests, placement):
    work = a.out / profile.name
    work.mkdir()
    cmd = [a.engine, "--serve", *itertools.chain.from_iterable(flags.items()), *profile.flags()]
    result = kv.execute(cmd, work, requests, a.timeout)
    info = {}
    for line in (work / "stdout").read_text(errors="replace").splitlines():
        if line.startswith("INFO "):
            info.update(kv.fields(line))
    draft = flags["--drafting"] == "auto"
    expected = dict(kv=profile.identity, backend="cuda", mtp=str(int(draft)),
                    lookup=str(int(draft)), ablate_default="0")
    check(expected.items() <= info.items(), "unexpected serving configuration")
    result.update(kv.allocation((work / "stderr").read_text(errors="replace").splitlines(), 32768, draft))
    check(placement is None or result["placement"] == placement, "unmatched placement")
    answers = result["answers"]
    check(len(answers) == len(requests), "missing request")
    check(draft or all(d["d_off"] == 0 for d in answers), "unexpected drafting")
    result["warmup"] = answers.pop(0)
    result["timings"] = {str(n): totals([d for d in answers if d["prompt"] == n])
                         for n in sorted({d["prompt"] for d in answers})}
    kv.publish(work / "quick.json", result)
    return result


def run(a):
    selected = profiles(a.select)
    requests = workload(kv.tokens(a.prompts), a.repeats, a.include_8k)
    a.out.mkdir(parents=True, exist_ok=False)
    flags, models = kv.control_args(a.control)
    flags.update({"--prefill-chunk": "4096", "--kv-streaming": a.streaming, "--drafting": a.drafting})
    paths = [a.engine, a.prompts, a.control / "manifest.json", Path(__file__), Path(kv.__file__),
             Path(kv.maya_bench.__file__)]
    kv.publish(a.out / "quick-inputs.json", dict(serve=flags, models=models,
               free_mib_columns=["host", "gpu0", "gpu1"], profiles=[p.name for p in selected],
               requests=[[len(ids), output] for ids, output in requests],
               sha256={str(path.resolve()): kv.digest(path) for path in paths}))
    results = {}
    placement = None
    for profile in selected:
        row = measure(a, flags, profile, requests, placement)
        placement = row["placement"]
        results[profile.name] = row
        print(profile.name, row["timings"], "cache bytes", row["cache"], flush=True)
    kv.publish(a.out / "quick.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("control", "engine", "prompts", "out"):
        parser.add_argument("--" + flag, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--select", nargs="+", required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--include-8k", action="store_true")
    parser.add_argument("--drafting", choices=("off", "auto"), default="auto")
    parser.add_argument("--streaming", choices=("off", "auto"), default="off")
    parser.add_argument("--timeout", type=int, default=600)
    run(parser.parse_args())
