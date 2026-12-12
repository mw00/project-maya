#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash-1017 on the real pack: this port's engine against maya's HIP build, teacher-forced.

glm_agreement's four long requests (at least 512 tokens each) are rendered through the pack's chat template and
tokenized with maya's tokenizer, as the server does it. Each engine then reads each of them once:
  maya-ds4 --pack <model>/maya-ds4 --max-context N [--ids-arg ...] --ids @FILE --dump-logits FILE
- maya's own form of the oracle's check, with no engine switch: the engine feeds the ids and writes the logits after
every position (one row of n_vocab float32 per token; row i predicts token i + 1). The reference is maya's HIP build
on its device 0; when --reference names the port's own binary it is the port again, on the port's card, and the
comparison says whether the port repeats itself.
Per position the two builds' logits give what glm_agreement.compare_row measures: whether the argmax is the same
token, the mean over the vocabulary of |log softmax(port) - log softmax(reference)|, the same at the reference's
argmax, KL(reference || port), and each build's loss on the true next token.
The exit code follows the criterion: on every prompt the argmax is the same token at TOP1_MIN of its positions and
the mean of |log softmax(port) - log softmax(reference)| is at most DLOGPROB_MAX nats; the four prompts' positions
together are measured beside them and decide nothing by themselves. Every measure is written to compare.json whatever
the verdict says.

The reference, when it is maya's HIP build, runs with a small library loaded before it (hip_heap_align.c, built into
the output folder as glm_agreement builds it): ROCm 10.1's runtime stores into a stream's structure with 32-byte
aligned instructions although the C library may hand the structure out on a 16-byte boundary, and the engine then
dies at its first call into the runtime; --no-heap-align runs it without. --engine-arg gives both engines an argument
alike. Where rocBLAS ships no kernel for the HIP card (ROCm 10.1 for gfx906) maya's HIP prompt path in chunks has no
BLAS, and the comparison is made over prompts read without chunks on both sides:
    --engine-arg --prefill-chunk --engine-arg 0
the port's chunked prompt path is then not what it compares (as glm_agreement's --prefill 0).
"""
import argparse
import importlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

import glm_agreement as G

ROOT = G.ROOT
DLOGPROB_MAX = G.DLOGPROB_MAX
TOP1_MIN = 0.995
RUN_SECONDS = G.RUN_SECONDS


def tokenizer_and_template(pack: pathlib.Path) -> tuple[Any, Any]:
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
    strata_tokenizer: Any = importlib.import_module("strata_tokenizer")
    frontend: Any = importlib.import_module("serve.frontend")
    return (strata_tokenizer.Tokenizer.from_dir(pack / "tokenizer"),
            frontend.ChatTemplate(pack / "tokenizer" / "chat_template.jinja"))


def engine_environment(build: str, exe: pathlib.Path, port: pathlib.Path, device: int,
                      heap_align: pathlib.Path | None = None) -> dict[str, str]:
    """The engine's environment: the port's card as the SYCL runtime numbers it; maya's HIP build on its device 0, with
    `heap_align` loaded before it when it is given. A reference that names the port's own binary is the port again."""
    if build == "port" or exe.resolve() == port.resolve():
        return {"ONEAPI_DEVICE_SELECTOR": f"level_zero:{device}", "SYCL_CACHE_PERSISTENT": "0"}
    env = {"HIP_VISIBLE_DEVICES": "0"}
    if heap_align is not None:
        env["LD_PRELOAD"] = f"{heap_align} {os.environ.get('LD_PRELOAD', '')}".strip()
    return env


def read_dump(build: str, exe: pathlib.Path, pack: pathlib.Path, max_context: int, engine_args: list[str],
              env: dict[str, str], ids: list[int], ids_file: pathlib.Path, dump: pathlib.Path, log: pathlib.Path,
              seconds: int) -> tuple[list[Any], float]:
    if dump.exists():
        dump.unlink()
    ids_file.write_text(",".join(map(str, ids)))
    cmd = [str(exe), "--pack", str(pack), "--max-context", str(max_context), *engine_args,
           "--ids", f"@{ids_file}", "--dump-logits", str(dump)]
    t0 = time.monotonic()
    try:
        with open(log, "wb") as f:
            run = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, **env), timeout=seconds)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"ds4 agreement: {build}: the engine did not end within {seconds} s: {' '.join(cmd)}\n"
                         + log.read_text(errors="replace")[-2000:])
    if run.returncode != 0 or not dump.exists():
        raise SystemExit(f"ds4 agreement: {build}: the run failed with {run.returncode}: {' '.join(cmd)}\n"
                         + log.read_text(errors="replace")[-2000:])
    size = dump.stat().st_size
    if size % (4 * len(ids)):
        raise SystemExit(f"ds4 agreement: {build}: {dump.name} holds {size} bytes, not a row per one of {len(ids)} "
                         f"tokens\n" + log.read_text(errors="replace")[-2000:])
    vocab, rows = G.read_rows(dump, len(ids))
    dump.unlink()
    return rows, time.monotonic() - t0


def figures(measures: list[dict[str, Any]]) -> dict[str, Any]:
    """The two measures of one prompt (or of all of them together) and whether they are within the bounds."""
    n = len(measures)
    top1 = sum(m["same"] for m in measures) / n if n else 0.0
    mean_abs = math.fsum(m["mean_abs"] for m in measures) / n if n else float("inf")
    return {"positions": n, "top1_agree": top1, "mean_abs_dlogprob": mean_abs,
            "pass": n > 0 and top1 >= TOP1_MIN and mean_abs <= DLOGPROB_MAX}


def verdict(per_prompt: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The criterion's rule: on every prompt at least TOP1_MIN of the positions with the same first token and a mean
    absolute difference of the log-probabilities of at most DLOGPROB_MAX nats. The whole is measured beside the
    prompts and decides nothing by itself: the verdict passes when every prompt does."""
    prompts = {name: figures(measures) for name, measures in per_prompt.items()}
    return {"prompts": prompts, "overall": figures([m for measures in per_prompt.values() for m in measures]),
            "top1_min": TOP1_MIN, "dlogprob_max": DLOGPROB_MAX,
            "pass": bool(prompts) and all(p["pass"] for p in prompts.values())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--pack", type=pathlib.Path, required=True, help="the engine's pack: <model>/maya-ds4")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--port", type=pathlib.Path, default=ROOT / "build-sycl-aot" / "maya-ds4")
    ap.add_argument("--reference", type=pathlib.Path, default=ROOT / "build-hip" / "maya-ds4")
    ap.add_argument("--device", type=int, default=0, help="the port's card, as the SYCL runtime numbers them")
    ap.add_argument("--max-context", type=int, default=2048)
    ap.add_argument("--prompts", default="", help="the long prompts' names, comma-separated (default: every one)")
    ap.add_argument("--timeout", type=int, default=RUN_SECONDS, help="seconds one engine run may take")
    ap.add_argument("--engine-arg", action="append", default=[], metavar="ARG",
                    help="an argument both engines get (repeat it: --engine-arg --prefill-chunk --engine-arg 0)")
    ap.add_argument("--no-heap-align", action="store_true",
                    help="run maya's HIP build without hip_heap_align.c loaded before it (see the module's text)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    tok, chat = tokenizer_and_template(a.pack)
    wanted = [x for x in a.prompts.split(",") if x]
    prompts = [p for p in G.LONG_PROMPTS if not wanted or p["name"] in wanted]
    heap_align = None
    if not a.no_heap_align and a.reference.resolve() != a.port.resolve():
        heap_align = G.build_heap_align(a.out)
        if heap_align is None:
            print("ds4 agreement: hip_heap_align.c could not be built: the reference runs without it", flush=True)
    record: dict[str, Any] = {"pack": str(a.pack), "max_context": a.max_context, "engine_args": a.engine_arg,
                              "reference_heap_align": str(heap_align) if heap_align is not None else None,
                              "prompts": {}, "builds": {}}
    for build, exe in (("port", a.port), ("reference", a.reference)):
        version = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=120)
        record["builds"][build] = {"exe": str(exe), "version": version.stdout.strip()}
    per_prompt: dict[str, list[dict[str, Any]]] = {}
    for prompt in prompts:
        ids = G.encode_prompt(tok, chat, prompt["messages"])
        if len(ids) < G.MIN_PROMPT_TOKENS:
            raise SystemExit(f"ds4 agreement: the prompt {prompt['name']} has {len(ids)} tokens, fewer than "
                             f"{G.MIN_PROMPT_TOKENS}")
        rows: dict[str, list[Any]] = {}
        entry: dict[str, Any] = {"tokens": len(ids), "seconds": {}}
        for build, exe in (("port", a.port), ("reference", a.reference)):
            stem = f"{prompt['name']}-{build}"
            rows[build], seconds = read_dump(
                build, exe, a.pack, a.max_context, a.engine_arg,
                engine_environment(build, exe, a.port, a.device, heap_align), ids, a.out / f"{stem}.ids", a.out / f"{stem}.f32",
                a.out / f"{stem}.log", a.timeout)
            entry["seconds"][build] = round(seconds, 1)
            print(f"{stem}: {len(ids)} tokens in {seconds:.1f} s", flush=True)
        measures = [G.compare_row(p, r, ids[i + 1]) for i, (p, r) in enumerate(zip(rows["port"][:-1], rows["reference"][:-1]))]
        entry["port"] = G.summarize(measures)
        record["prompts"][prompt["name"]] = entry
        per_prompt[prompt["name"]] = measures
        print(f"{prompt['name']}: top-1 {entry['port']['top1_agree']:.5f}, "
              f"|dlogprob| {entry['port']['mean_abs_dlogprob']:.5f}, KL {entry['port']['mean_kl']:.6f}", flush=True)
    record["verdict"] = verdict(per_prompt)
    (a.out / "compare.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for name, each in record["verdict"]["prompts"].items():
        print(f"{name}: {'pass' if each['pass'] else 'FAIL'} - top-1 {each['top1_agree']:.5f} (at least {TOP1_MIN}), "
              f"mean |dlogprob| {each['mean_abs_dlogprob']:.5f} nats (at most {DLOGPROB_MAX})", flush=True)
    overall = record["verdict"]["overall"]
    print(f"over {overall['positions']} positions: top-1 agreement {overall['top1_agree']:.5f} (at least {TOP1_MIN}), "
          f"mean |dlogprob| {overall['mean_abs_dlogprob']:.5f} nats (at most {DLOGPROB_MAX}); the verdict is every "
          f"prompt's: {'pass' if record['verdict']['pass'] else 'FAIL'}")
    return 0 if record["verdict"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
