#!/usr/bin/env python3
"""Measure long-context retrieval, exact repeats and suffix edits on a dedicated local Maya server.

Mistral 5 Nano engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

Use a fresh server for each run. Set MAYA_API_KEY if needed. Requires /slots and /tokenize.
    python tools/nano_long_bench.py --check-16k --rounds 9 > before.jsonl
    python tools/nano_long_bench.py --check-16k --rounds 9 --compare before.jsonl > after.jsonl

Each JSON line reports one burst. Times are seconds, from the first client's start to
the last client's finish (sec), or medians across clients (first includes reasoning,
text is the start of the answer, decode is tokens/s from first token to stream end).
Only hashes of model output are recorded. No client-side truncation or retries.
"""
import argparse
import hashlib
import http.client
import json
import os
import random
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

NAMES = ("青葉", "北斗", "白鳥")
ORDERS = [(2, 0, 1), (1, 2, 0), (2, 1, 0), (1, 0, 2), (0, 2, 1), (0, 1, 2)]
MAX_NEW = 256
WARM = ("識別番号310。番号は復唱せず、サーバーの保守担当者向けに、障害対応手順を日本語で30項目、"
        "各項目2文で詳しく書いてください。前置きなしで1番から始めてください。")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def question(order):
    query = "」「".join(NAMES[i] for i in order)
    return f"\n質問　特別照合票「{query}」の確認番号をこの順で、半角数字と半角カンマのみで1行で答えてください。"


def document(client, target, count):
    """Put distinct five-digit codes at 5%, 50% and 95% of a Japanese inspection ledger."""
    tag = f"同時{target}-{client}"
    rng = random.Random(tag)
    codes = [str(v) for v in rng.sample(range(10000, 100000), 3)]
    header = f"{tag}　設備点検記録。次の台帳の中から、特別照合票「青葉」「北斗」「白鳥」の確認番号だけを探してください。\n"
    items = ["換気", "電源", "床面", "温度", "湿度", "予備灯", "配線", "非常口", "作業台"]
    lines = []
    n = max(4, int((target - 150) / 27))
    for _ in range(6):
        while len(lines) < n:
            lines.append(f"{len(lines)+1:05d}号室　{rng.choice(items)}の点検は{rng.randrange(8,19):02d}時"
                         f"{rng.randrange(60):02d}分に完了。記録番号{rng.randrange(1000,10000)}。\n")
        cuts = [0, n // 20, n // 2, 19 * n // 20, n]
        parts = [header]
        for i in range(4):
            parts.extend(lines[cuts[i]:cuts[i+1]])
            if i < 3:
                parts.append(f"【特別照合票・{NAMES[i]}】確認番号は {codes[i]} です。\n")
        prefix = "".join(parts)
        size = count(prefix + question(range(3)))
        if abs(size - target) <= 32:
            break
        n = max(4, round(n * (target - 140) / max(size - 140, 1)))
    if abs(size - target) > 48:
        raise ValueError("could not size the synthetic document")
    return prefix, codes, size


def chat(prompt):
    return dict(messages=[dict(role="user", content=prompt)], reasoning_effort="low")


@contextmanager
def request(args, path, data=None):
    # Connect directly. Never forward the API key via redirects or an environment proxy.
    cls = http.client.HTTPSConnection if args.url.scheme == "https" else http.client.HTTPConnection
    conn = cls(args.url.hostname, args.url.port, timeout=2850 if path.startswith("/v1/") else 30)
    headers = {"Content-Type": "application/json"}
    key = os.getenv("MAYA_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        body = json.dumps(data, ensure_ascii=False).encode() if data is not None else None
        conn.request("GET" if body is None else "POST", path, body, headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"{path}: HTTP {response.status}")
            yield response
    finally:
        conn.close()


def stream(args, barrier, prompt, limit=MAX_NEW):
    data = dict(chat(prompt), model=args.model, temperature=0, stream=True,
                max_tokens=limit, stream_options={"include_usage": True})
    first = answer = finish = usage = None
    body = thought = ""
    barrier.wait(timeout=10)
    start = time.perf_counter()
    with request(args, "/v1/chat/completions", data) as response:
        for line in response:
            now = time.perf_counter()
            if not line.startswith(b"data:"):
                continue
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                break
            event = json.loads(chunk)
            if event.get("error"):
                raise RuntimeError("stream error")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                body += delta.get("content") or ""
                thought += delta.get("reasoning_content") or ""
                if thought or body:
                    first = first or now
                if body:
                    answer = answer or now
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("incomplete stream")
    end = time.perf_counter()
    if not first or not usage or not 0 < usage["completion_tokens"] <= limit:
        raise RuntimeError("missing token or invalid usage")
    tokens = usage["completion_tokens"]
    return dict(start=start, end=end, elapsed=round(end-start, 4), first=round(first-start, 4),
                text=round(answer-start, 4) if answer else None, decode=round((tokens-1)/max(.001, end-first), 3),
                prompt=usage["prompt_tokens"], cache=usage["prompt_tokens_details"]["cached_tokens"],
                tokens=tokens, finish=finish, response=body, prompt_hash=digest(prompt),
                body_hash=digest(body), sha256=digest(json.dumps([thought, body])))


def active(args):
    with request(args, "/slots") as response:
        slots = json.load(response)
    if len(slots) != args.clients or any(s["n_ctx"] != args.context for s in slots):
        raise RuntimeError("server slots/context differ from requested configuration")
    return sum(s["is_processing"] for s in slots)


def burst(args, rep, work, reference):
    codes = {code for _, expected, _ in work for code in expected}
    if len(codes) != 3 * args.clients:
        raise ValueError("duplicate synthetic codes, choose a different target length")
    barrier = threading.Barrier(args.clients)
    peak = 0
    with ThreadPoolExecutor(args.clients) as pool:
        tasks = [pool.submit(stream, args, barrier, prompt) for prompt, _, _ in work]
        while not all(task.done() for task in tasks):
            peak = max(peak, active(args))
            time.sleep(.25)
        rows = [task.result() for task in tasks]
    starts = [row.pop("start") for row in rows]
    sec = max(row.pop("end") for row in rows) - min(starts)
    for row, (_, expected, size) in zip(rows, work):
        reply = row.pop("response").strip()
        found = set(re.findall(r"(?<!\d)\d{5}(?!\d)", reply))
        row.update(exact=reply == ",".join(expected), foreign=bool(found & codes.difference(expected)), tokenized=size)
        if (abs(row["prompt"] - size) >= 32 or row["prompt"] + row["tokens"] > args.context
                or not 0 <= row["cache"] <= row["prompt"]):
            raise RuntimeError("inconsistent usage or truncated prompt")
    kind = {-2: "check", -1: "check_repeat", 0: "full", 1: "repeat"}.get(rep, "edit")
    report = dict(kind=kind, rep=rep, peak=peak, sec=round(sec, 4), skew=round(max(starts)-min(starts), 4),
                  requests=rows)
    for key in ("prompt", "cache", "tokens", "exact", "foreign"):
        report[key] = sum(row[key] for row in rows)
    for key in ("first", "text", "decode"):
        values = [row[key] for row in rows if row[key] is not None]
        report[key] = round(statistics.median(values), 3) if values else None
    if reference is not None:
        prior = reference[rep]
        if [r["prompt_hash"] for r in prior] != [r["prompt_hash"] for r in rows]:
            raise ValueError("different prompts in reference run")
        for key in ("body_hash", "sha256"):
            report[key + "_matches"] = sum(a[key] == b[key] for a, b in zip(prior, rows))
    print(json.dumps(report), flush=True)
    if peak != args.clients or active(args) or any(not r["exact"] or r["finish"] != "stop" for r in rows):
        raise RuntimeError(f"{kind}: check slot overlap, finish reasons and answers")


def run(args):
    def count(prompt):
        with request(args, "/tokenize", chat(prompt)) as response:
            return json.load(response)["count"]

    reference = None
    if args.compare:
        with args.compare.open(encoding="utf-8-sig") as f:
            reference = {r["rep"]: r["requests"] for r in map(json.loads, f)}
        if set(reference) != set(range(-2 if args.check_16k else 0, args.rounds)):
            raise ValueError("reference run must have the same rounds and 16K checks")
    if active(args):
        raise RuntimeError("server is busy")
    stream(args, threading.Barrier(1), WARM, 32)
    for target, reps in ([(16384, range(-2, 0))] if args.check_16k else []) + [(args.target, range(args.rounds))]:
        docs = [document(i, target, count) for i in range(args.clients)]
        for rep in reps:
            order = ORDERS[(rep - 2) % len(ORDERS)] if rep >= 2 else range(3)
            work = []
            for i in range(args.clients):
                prefix, codes, size = docs[(i + (rep if rep >= 2 else 0)) % args.clients]
                prompt = prefix + question(order)
                if rep >= 2:
                    size = count(prompt)
                if abs(size - target) > 48 or size + MAX_NEW >= args.context:
                    raise ValueError("prompt length outside tolerance")
                work.append((prompt, [codes[j] for j in order], size))
            burst(args, rep, work, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", type=urlsplit, default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="nemochonk-nano-95b")
    parser.add_argument("--context", type=int, default=262144, help="tokens per slot")
    parser.add_argument("--clients", type=int, default=8, help="must match server slots")
    parser.add_argument("--target", type=int, help="input tokens per client (default: context minus 384)")
    parser.add_argument("--rounds", type=int, default=9, help="initial burst, repeat, then rotated edits")
    parser.add_argument("--check-16k", action="store_true", help="prepend two 16K bursts")
    parser.add_argument("--compare", type=Path, help="previous JSONL run to compare output hashes against")
    args = parser.parse_args()
    url = args.url
    if (url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "::1", "localhost")
            or url.username is not None or url.path not in ("", "/", "/v1", "/v1/") or url.query or url.fragment):
        parser.error("expected a local HTTP(S) server URL without credentials")
    if args.target is None:
        args.target = args.context - 384
    if args.clients < 1 or args.rounds < 2 or not 1024 <= args.target < args.context - MAX_NEW - 48:
        parser.error("use positive clients, at least two rounds and a target leaving room for the answer")
    if args.check_16k and args.target <= 16384:
        parser.error("--check-16k requires a target above 16384")
    try:
        run(args)
    except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
        raise SystemExit(f"request or input failure ({type(exc).__name__})") from None


if __name__ == "__main__":
    main()
