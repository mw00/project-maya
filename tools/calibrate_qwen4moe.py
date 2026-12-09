# Project Maya - qwen4moe
"""The calibration of one PC for one Qwen4 MoE model file: what tools/qwen4moe_setup.py and the engine read
(docs/QWEN4MOE_PLAN.md 3A "Calibration", checklist 9.4 and 9.5; the store: src/qwen4moe/q4_cal.h).

It measures what the CPU backend can measure today and keeps it in the store (<model folder>/maya-qwen4moe/
qwen4moe-calibration[-<quant>].txt), one `run` record keyed by this PC, the engine version, the model file and the
backend:

  - CPU threads: every candidate decodes the same prompt with `--cpu-threads N`, one engine start each; the fastest
    wins when it beats the engine's default (its `--info` line `cpu_threads_default`) by more than MIN_GAIN (runs of
    one build differ by a percent or two) and keeps the prompt rate within MAX_PROMPT_LOSS of the best candidate's:
    the engine reads the prompt chunks with the same thread count (q4_main.cpp), so a thread count that wins on
    decode and loses on prompt is not kept;
  - the prompt chunk: the same prompt is read at `--prefill-chunk 256|512|1024` (a larger chunk is fewer, larger
    forwards), the fastest kept under the same rule;
  - drafting on/off: the engine's own measurement (PROTOCOL.md 8: `--drafting auto` with requests to measure on)
    runs each choice - off, the MTP block, the prompt lookup, both - and writes its own `drafting` record; this tool
    asks for it again (`--recalibrate`) and reports the choice.

The GPU measurements (the PCIe/CPU split, the expert cache, the chunk under each memory tier) are the GPU backend's
(q4_cal.h says how a backend passes its devices, so the store's key covers them); this tool writes only the `run`
record the CPU backend reads now, and a GPU backend's records are kept as they are.

    python tools/calibrate_qwen4moe.py --engine build/maya-qwen4moe --model <part 1>.gguf
    python tools/calibrate_qwen4moe.py ... --cal-file <the config's installer.cal_file>   # where to keep it

Nothing is measured without the engine's own `--info`: its `cal_host` line is the key the store is written under, and
a tool whose key disagreed with the engine's would write records the engine never reads. Nothing here is
machine-specific: the numbers come from this run, the key from this PC (/proc), the model from --model.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import qwen4moe_cal as cal  # noqa: E402  (the store)
import qwen4moe_setup as Q4S  # noqa: E402  (the store's path in a model folder)

MIN_GAIN = 0.02          # the faster candidate must beat the default by this much (runs differ by a percent or two)
MAX_PROMPT_LOSS = 0.05   # a threads candidate keeps the prompt rate within this of the best one's (the same count
                         # drives the prompt chunks, where half the cores is far more than 2% slower)
DECODE_TOKENS = 64       # tokens each threads candidate writes
PROMPT_TOKENS = 1024     # tokens the chunk candidates read
CHUNKS = (256, 512, 1024)
DRAFT_REQUESTS = 3       # requests the drafting measurement runs each choice on
DRAFT_TOKENS = 48        # (the engine's own: rq.max_new)
TIMEOUT = 3600           # a single engine start (a big model on a slow disk); the whole run is the user's call

# The text the prompt and the drafting requests are made of: the model's own tokenizer turns it into ids (a measure
# of speed needs valid, varied tokens, not the model's answers; every request is greedy, so it is repeatable).
DOCUMENT = (
    "A hash table keeps its entries in an array of buckets, and a hash function turns a key into a bucket number. "
    "When two keys share a bucket the table stores a chain of entries there, and a lookup walks the chain until it "
    "finds the key or an empty slot. The load factor - entries over buckets - decides how long the chains grow, so "
    "most implementations resize the array when it passes about three quarters. Resizing allocates a new array and "
    "moves every entry, which is why the cost of an insert is said to be amortised constant time: a few inserts are "
    "expensive, but their work spreads over all the ones that did not resize. A good hash function spreads keys "
    "evenly: a poor one turns every key into the same bucket, and the table becomes a linked list. Python's dict, "
    "Java's HashMap and C++'s unordered_map all follow this plan, with open addressing replacing the chains in some "
    "of them. Open addressing keeps every entry in the array itself and probes forward on a collision; it saves the "
    "pointers the chains need, but it needs its array to stay under about two thirds full, and a deleted entry has "
    "to be marked rather than removed, or a later lookup would stop before it looked past it. "
    "Sorting is a different trade: a balanced tree keeps its keys in order at the cost of a little more work per "
    "insert, so an ordered range of keys is cheap to read; a hash table answers one key's question in constant time "
    "but says nothing about the ones near it. Choosing between them is choosing the questions the program will ask. "
)
QUESTIONS = (
    "Explain, in a short paragraph, how the text above says a hash table handles two keys in one bucket.",
    "Write a numbered list of the steps an insert into a hash table takes, using only the text above.",
    "Summarize the text above in about two hundred words, in plain prose.",
)


# ------------------------------------------------------------------------------------------------ the engine
def say(text: str = "") -> None:
    print(text, flush=True)


class Failed(Exception):
    pass


def run(cmd: list, timeout: int = TIMEOUT) -> subprocess.CompletedProcess:
    try:
        return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as e:
        raise Failed(f"{cmd[0]}: {e}") from None


def engine_info(exe, model: Path) -> dict:
    """The engine's own `--info`: its version, its host key (the store's), whether the file has an MTP block, and the
    CPU threads it would use with no store and no flag (the measurement's default)."""
    r = run([exe, "--info", "--model", model], timeout=600)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip().splitlines()
        raise Failed(f"{exe} --info failed ({r.returncode}): {tail[-1] if tail else 'no output'}")
    out = {"version": None, "host": None, "threads_default": None, "mtp": False}
    for line in (r.stdout or "").splitlines():
        words = line.split()
        if not words:
            continue
        if out["version"] is None and len(words) == 2 and words[0].startswith("maya-qwen4moe"):
            out["version"] = words[1]
        elif words[0] == "cal_host" and len(words) > 1:
            out["host"] = words[1]
        elif words[0] == "cpu_threads_default" and len(words) > 1:
            try:
                out["threads_default"] = int(words[1])
            except ValueError:
                raise Failed(f"{exe} --info printed cpu_threads_default {words[1]}: not a number") from None
        elif words[0] == "mtp" and len(words) > 1:
            out["mtp"] = words[1] == "usable"
    if not out["version"]:
        raise Failed(f"{exe} --info did not say its version (an engine older than the calibration store?)")
    if not out["host"]:
        raise Failed(f"{exe} --info did not print cal_host: this engine does not read the store (rebuild it)")
    if not out["threads_default"]:
        raise Failed(f"{exe} --info did not print cpu_threads_default: this engine is older than the tool (rebuild it)")
    return out


TIME_RX = re.compile(r"prompt (\d+) tokens in ([\d.]+) ms; (\d+) tokens written in ([\d.]+) ms")


def ids_run(exe, model: Path, ids: list, tokens: int, threads: int, chunk: int, ctx: int) -> dict:
    """One engine start: `--tokens` with `-n tokens`; the prompt and decode times from its stderr line."""
    fd, path = tempfile.mkstemp(prefix="q4cal-", suffix=".ids")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(",".join(str(i) for i in ids))
        cmd = [exe, "--model", model, "--tokens", path, "-n", tokens, "--max-context", ctx]
        if threads:
            cmd += ["--cpu-threads", threads]
        if chunk:
            cmd += ["--prefill-chunk", chunk]
        r = run(cmd)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if r.returncode != 0:
        tail = (r.stderr or "").strip().splitlines()
        raise Failed(f"the engine failed ({r.returncode}): {tail[-1] if tail else 'no output'}")
    m = TIME_RX.search(r.stderr or "")
    if not m:
        raise Failed("the engine's timing line was not found on stderr")
    return {"prompt_tokens": int(m.group(1)), "prompt_ms": float(m.group(2)), "tokens": int(m.group(3)),
            "decode_ms": float(m.group(4))}


def measure_drafting(exe, model: Path, store: Path, requests: list, threads: int, chunk: int, ctx: int) -> dict:
    """The engine's own drafting measurement (`--serve --recalibrate --drafting auto` on the requests), which writes
    the `drafting` record; the engine is ended with QUIT once it is ready. Returns the start's lines."""
    fd, path = tempfile.mkstemp(prefix="q4cal-", suffix=".ids")
    log_path = Path(store).with_suffix(".drafting.log")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for ids in requests:
                f.write(",".join(str(i) for i in ids) + "\n")
        cmd = [exe, "--serve", "--model", model, "--cal-file", store, "--recalibrate", "--drafting", "auto",
               "--draft-ids", path, "--max-context", ctx]
        if threads:
            cmd += ["--cpu-threads", threads]
        if chunk:
            cmd += ["--prefill-chunk", chunk]
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen([str(c) for c in cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                    stderr=log)
            try:
                ready = None
                for line in proc.stdout:
                    if line.startswith("READY"):
                        ready = line.strip()
                        break
                if ready is None:
                    proc.wait(timeout=60)
                    raise Failed(f"the engine ended before READY ({proc.returncode}); its log: {log_path}")
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.stdin.close()
                proc.wait(timeout=300)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=30)
                if proc.stdout is not None:
                    proc.stdout.close()
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    choice, measured = None, None
    for line in text.splitlines():
        m = re.search(r"measured this PC once in [\d.]+ s: drafting - (\S+) \((.*)\)", line)
        if m:
            choice, measured = m.group(1), m.group(2)
    return {"choice": choice, "measured": measured, "log": str(log_path)}


# ------------------------------------------------------------------------------------------------ the measurements
def thread_candidates(given: str | None, default: int) -> list:
    """The thread counts to try: the ones given, else half and all of this process's CPUs and the engine's own default
    (so the default is always measured: it is what a candidate has to beat, and what stays when none does)."""
    if given:
        return [int(x) for x in given.replace(" ", ",").split(",") if x]
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return sorted({max(1, default), max(1, n // 2), n})


def chunk_candidates(given: str | None, prompt: int, default: int = 512) -> list:
    if given:
        out = [int(x) for x in given.replace(" ", ",").split(",") if x]
    else:
        out = [c for c in CHUNKS if c <= prompt]
    out = sorted({c for c in out if c >= 1})
    if default not in out and prompt >= default:
        out = sorted(set(out) | {default})
    return out


def best_of(results: dict, default: int) -> tuple:
    """(the winner, its number, the default's) - the winner only when it beats the default by MIN_GAIN."""
    got = {k: v for k, v in results.items() if v and v > 0}
    if not got:
        return None, 0.0, 0.0
    win = max(got, key=got.get)
    base = got.get(default, 0.0)
    if win != default and base > 0 and got[win] < base * (1.0 + MIN_GAIN):
        win = default
    return win, got.get(win, 0.0), base


def keep_prompted(rates: dict, prates: dict) -> tuple:
    """(the decode rates that stay, {candidate: its prompt rate} that do not) - the engine reads the prompt chunks with
    the same thread count, so a candidate whose prompt rate is more than MAX_PROMPT_LOSS below the best one's is not
    kept: a decode win of a percent or two would cost several times that on a long prompt."""
    got = {t: v for t, v in prates.items() if v and v > 0}
    if not got:
        return dict(rates), {}
    floor = max(got.values()) * (1.0 - MAX_PROMPT_LOSS)
    dropped = {t: p for t, p in got.items() if t in rates and p < floor}
    return {t: v for t, v in rates.items() if t not in dropped}, dropped


def encode(model: Path, text: str, n: int) -> list:
    """`n` token ids for `text` from the model's own tokenizer (serve/qwen4_tokenizer.py, the clean set's). A file
    whose tokenizer cannot be read: a plain run of ids - the measurement is of the engine's speed, and the start that
    cannot read the file says so."""
    ids = []
    try:
        from serve.qwen4_tokenizer import Qwen4Tokenizer
        ids = Qwen4Tokenizer.from_gguf(model).encode(text, add_special=False) or []
    except Exception as e:                                  # (not a GGUF, no tokenizer in it, a damaged file)
        say(f"  the model's tokenizer cannot be read ({e}): a plain id sequence is measured")
    if not ids:
        return [(i % 1000) + 1 for i in range(n)]
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]


def prompt_ids(model: Path, n: int) -> list:
    """The document's first `n` token ids (the tokens a real request would hold)."""
    return encode(model, DOCUMENT, n)


def question_ids(model: Path, n_requests: int, n: int) -> list:
    """The drafting requests: the questions' ids, each `n` tokens of one (the measurement runs greedy, so a request
    is repeatable; it measures the drafting, not the template)."""
    out = []
    for k, q in enumerate(QUESTIONS[:n_requests]):
        ids = encode(model, q, n)
        if len(ids) >= 4:
            out.append(ids)
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Measure this PC for maya-qwen4moe and write its calibration store.")
    p.add_argument("--engine", required=True, help="the built engine (build/maya-qwen4moe)")
    p.add_argument("--model", required=True, help="the model: part 1 of its GGUF files")
    p.add_argument("--cal-file", help="the store (default: <model folder>/maya-qwen4moe/qwen4moe-calibration-<quant>.txt)")
    p.add_argument("--model-dir", help="the model's folder (default: --model's, two levels up from a quant folder)")
    p.add_argument("--quant", help="the quant's name in the store (default: --model's folder, e.g. UD-Q4_K_XL)")
    p.add_argument("--threads", help="the CPU threads to try, comma separated (default: half and all of this PC's)")
    p.add_argument("--chunks", help="the prompt chunks to try (default: 256, 512, 1024 up to --prompt-tokens)")
    p.add_argument("--prompt-tokens", type=int, default=PROMPT_TOKENS, help=f"tokens the chunk test reads ({PROMPT_TOKENS})")
    p.add_argument("--decode-tokens", type=int, default=DECODE_TOKENS, help=f"tokens each threads test writes ({DECODE_TOKENS})")
    p.add_argument("--repeat", type=int, default=1, help="runs of each candidate; the best one counts (1)")
    p.add_argument("--no-threads", action="store_true", help="keep the CPU threads the store or the engine's default")
    p.add_argument("--no-chunk", action="store_true", help="keep the prompt chunk")
    p.add_argument("--no-drafting", action="store_true", help="do not measure drafting")
    p.add_argument("--keep-threads", type=int, help="do not measure; keep this many threads")
    p.add_argument("--keep-chunk", type=int, help="do not measure; keep this prompt chunk")
    p.add_argument("--dry-run", action="store_true", help="say what would be measured and where it goes, then exit")
    args = p.parse_args(argv)

    exe, model = Path(args.engine), Path(args.model)
    if not exe.is_file():
        say(f"error: the engine {exe} is not there (build it: cmake --build build -j)")
        return 2
    if not model.is_file():
        say(f"error: the model {model} is not there")
        return 2
    # the setup's layout: <model folder>/<quant>/<parts>.gguf; a folder that is not a quant's is the model's own (the
    # flat GGUF a user has), and the store is the one file in its maya-qwen4moe/ folder
    known = {n.lower() for n in Q4S.QUANT_NAMES}
    is_quant = model.parent.name.lower() in known
    model_dir = Path(args.model_dir) if args.model_dir else (model.parent.parent if is_quant else model.parent)
    quant = args.quant or (model.parent.name if is_quant else None)
    store = Path(args.cal_file) if args.cal_file else Q4S.cal_path(model_dir, (quant or "").lower() or None)
    store.parent.mkdir(parents=True, exist_ok=True)          # (the engine writes its drafting record there too)

    try:
        info = engine_info(exe, model)
    except Failed as e:
        say(f"error: {e}")
        return 1
    mine = cal.host_key()
    if info["host"] != mine:
        say(f"error: this PC's key ({mine}, {cal.host_text()}) is not the engine's ({info['host']}): the store's")
        say("       records would never be read. Nothing was measured.")
        return 1
    threads_default = info["threads_default"]                 # (the engine's own: no store, no flag)

    say(f"calibration: {model.name} on this PC ({mine}: {cal.host_text()})")
    say(f"  engine  {exe} (maya-qwen4moe {info['version']}, MTP block: {'yes' if info['mtp'] else 'no'}, "
        f"{threads_default} threads by default)")
    say(f"  store   {store}")
    say(f"  model   {cal.model_key(model)}" + (f", quant {quant}" if quant else ""))
    if args.dry_run:
        say(f"  would measure: threads {thread_candidates(args.threads, threads_default)}, chunks "
            f"{chunk_candidates(args.chunks, args.prompt_tokens)}, drafting {'no' if args.no_drafting else 'yes'}")
        return 0

    ids = prompt_ids(model, max(args.prompt_tokens, args.decode_tokens))
    prompt = ids[:args.prompt_tokens]
    ctx = max(1024, args.prompt_tokens + args.decode_tokens + 32)

    # 1. CPU threads: the same prompt, one start each; the decode rate decides, but the prompt rate of the same start
    #    has a say - the engine reads the prompt chunks with the same count
    threads = args.keep_threads or 0
    rates, rate_prompts = {}, {}
    if not args.no_threads and not threads:
        say(f"threads: decode {args.decode_tokens} tokens after a {len(prompt)}-token prompt, {args.repeat} run(s) each")
        for t in thread_candidates(args.threads, threads_default):
            best, best_p = 0.0, 0.0
            for _ in range(max(1, args.repeat)):
                r = ids_run(exe, model, prompt, args.decode_tokens, t, args.keep_chunk or 512, ctx)
                if r["decode_ms"] > 0:
                    best = max(best, r["tokens"] / (r["decode_ms"] / 1000.0))
                if r["prompt_ms"] > 0:
                    best_p = max(best_p, r["prompt_tokens"] / (r["prompt_ms"] / 1000.0))
            rates[t], rate_prompts[t] = best, best_p
            say(f"  {t:>3} threads: {best:8.2f} tok/s decode, {best_p:8.2f} tok/s prompt")
        keep, lost = keep_prompted(rates, rate_prompts)
        best_p = max(rate_prompts.values()) if rate_prompts else 0.0
        for t, p in sorted(lost.items()):
            say(f"  {t:>3} threads: not kept - {p:.2f} tok/s prompt is {1.0 - p / best_p:.0%} below the best, and the"
                " engine reads the prompt chunks with the same count")
        win, rate, base = best_of(keep, threads_default)
        if win is None:
            say("  no decode rate was measured: the store's threads stay as they are")
            threads = 0
        else:
            threads = win
            why = ("the default" if win == threads_default else
                   f"{rate / base - 1:.0%} over {threads_default}" if base > 0 else "the fastest measured")
            say(f"  {win} threads kept ({rate:.2f} tok/s, {why})")

    if not threads:                                        # (nothing measured: what the store has, else the engine)
        rec = cal.find(store, cal.KIND_RUN, cal.model_key(model), "cpu", info["version"]) or {}
        try:
            threads = int(rec.get("cpu_threads", ""))
        except (TypeError, ValueError):
            threads = 0

    # 2. the prompt chunk, with the threads chosen: the prompt's rate decides
    chunk = args.keep_chunk or 0
    prates = {}
    if not args.no_chunk and not chunk:
        cands = chunk_candidates(args.chunks, len(prompt))
        say(f"chunks: reading a {len(prompt)}-token prompt, {args.repeat} run(s) each"
            + (f", {threads} threads" if threads else ""))
        for c in cands:
            best = 0.0
            for _ in range(max(1, args.repeat)):
                r = ids_run(exe, model, prompt, min(8, args.decode_tokens), threads or 0, c, ctx)
                if r["prompt_ms"] > 0:
                    best = max(best, r["prompt_tokens"] / (r["prompt_ms"] / 1000.0))
            prates[c] = best
            say(f"  {c:>4} tokens: {best:8.2f} tok/s prompt")
        win, rate, base = best_of(prates, 512)
        if win is None:
            say("  no prompt rate was measured: the store's chunk stays as it is")
            chunk = 0
        else:
            chunk = win
            why = ("the default" if win == 512 else
                   f"{rate / base - 1:.0%} over 512" if base > 0 else "the fastest measured")
            say(f"  chunks of {win} kept ({rate:.2f} tok/s prompt, {why})")

    drafted = {}
    if not args.no_drafting:
        say("drafting: the engine measures its own choices on "
            f"{DRAFT_REQUESTS} requests, {DRAFT_TOKENS} tokens each (a minute or two)")
        try:
            reqs = question_ids(model, DRAFT_REQUESTS, max(32, DRAFT_TOKENS))
            if not reqs:
                raise Failed("the model's tokenizer made no request")
            drafted = measure_drafting(exe, model, store, reqs, threads or 0, chunk or 512, ctx)
            if not drafted.get("choice"):                    # (the record it wrote is the truth; the log says it)
                wrote = cal.find(store, cal.KIND_DRAFTING, cal.model_key(model), "cpu", info["version"]) or {}
                drafted["choice"] = wrote.get("choice")
            if not drafted.get("choice"):
                raise Failed(f"the engine wrote no drafting record; its log: {drafted['log']}")
            say(f"  {drafted['choice']} ({drafted.get('measured') or 'no line'}); the log: {drafted['log']}")
        except Failed as e:
            say(f"  WARNING - drafting was not measured: {e}")
        except Exception as e:
            say(f"  WARNING - drafting was not measured: {e}")

    # 3. the store: one `run` record for this PC, engine version, model file and backend
    rec = cal.find(store, cal.KIND_RUN, cal.model_key(model), "cpu", info["version"]) or {}
    fields = {"model": cal.model_key(model), "backend": "cpu", "engine": info["version"]}
    if quant:
        fields["quant"] = quant
    for name, value in (("cpu_threads", threads), ("prefill_chunk", chunk)):
        if value:
            fields[name] = value
        elif rec.get(name):
            fields[name] = rec[name]                        # (kept: not measured this time)
    if rates:
        fields["measurements"] = json.dumps({"decode_tok_s": {str(k): round(v, 3) for k, v in rates.items()},
                                             "prompt_tok_s": {str(k): round(v, 3) for k, v in prates.items()},
                                             "prompt_tok_s_by_threads": {str(k): round(v, 3)
                                                                         for k, v in rate_prompts.items()}},
                                            separators=(",", ":"))
    if drafted.get("choice"):
        fields["drafting"] = drafted["choice"]
    elif rec.get("drafting"):
        fields["drafting"] = rec["drafting"]
    fields["when"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        cal.put(store, cal.KIND_RUN, fields)
    except (OSError, ValueError) as e:
        say(f"error: the store cannot be written: {e}")
        return 1
    say(f"store written: {store}")
    if threads or chunk:
        say(f"  the engine's next start uses: " + ", ".join(
            x for x in (f"{threads} cpu threads" if threads else "", f"prompt chunks of {chunk}" if chunk else "") if x))
    return 0


if __name__ == "__main__":
    sys.exit(main())
