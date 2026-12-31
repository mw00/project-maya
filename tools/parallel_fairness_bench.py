#!/usr/bin/env python3
"""tools/parallel_fairness_bench.py - --parallel scheduler & fairness microbench (Task #23).

Measures concurrent streaming HTTP client behaviour at 1, 2, 4, and 8 simultaneous
requests with mixed short + long prompts:
  - TTFT (Time To First Token): p50 / p95 / p99 (ms)
  - ITL (Inter-Token Latency): p50 / p95 (ms)
  - Aggregate decode throughput (tok/s)
  - Jain's fairness index + short-prompt starvation check
  - Head-to-head comparison (maya-core vs v1.2.38) outputting Markdown & JSON
    and flagging latency or throughput regressions with non-zero exit.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import sys
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_CONCURRENCIES: Tuple[int, ...] = (1, 2, 4, 8)


@dataclass
class RequestSample:
    client_id: int
    kind: str  # "short" | "long"
    ttft_ms: float
    total_ms: float
    tokens: int
    itl_ms: List[float] = field(default_factory=list)
    ok: bool = True
    error: str = ""


@dataclass
class ConcurrencySummary:
    concurrency: int
    requests: int
    failures: int
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    aggregate_decode_tps: float
    short_ttft_max_ms: float
    jain_fairness: float
    starved: bool


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return float(xs[lo])
    return float(xs[lo] + (xs[hi] - xs[lo]) * (k - lo))


def jain_fairness_index(rates: Sequence[float]) -> float:
    pos = [r for r in rates if r > 0.0]
    if not pos:
        return 0.0
    s = sum(pos)
    sq = sum(r * r for r in pos)
    return (s * s) / (len(pos) * sq) if sq > 0.0 else 0.0


def run_streaming_request(
    base_url: str,
    client_id: int,
    kind: str,
    prompt: str,
    max_tokens: int,
    model: str = "maya-core",
    timeout: float = 60.0,
) -> RequestSample:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }).encode("utf-8")

    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    prev_tok_t: Optional[float] = None
    itl: List[float] = []
    n_tok = 0

    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return RequestSample(client_id, kind, 0.0, (time.perf_counter() - t0) * 1000.0, 0, [], False, f"HTTP {resp.status}")
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            delta = obj.get("choices", [{}])[0].get("delta", {})
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                elif prev_tok_t is not None:
                    itl.append((now - prev_tok_t) * 1000.0)
                prev_tok_t = now
                n_tok += 1
        t_end = time.perf_counter()
        ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else ((t_end - t0) * 1000.0)
        return RequestSample(client_id, kind, ttft_ms, (t_end - t0) * 1000.0, n_tok, itl, True, "")
    except Exception as exc:
        return RequestSample(client_id, kind, 0.0, (time.perf_counter() - t0) * 1000.0, n_tok, itl, False, str(exc))
    finally:
        conn.close()


def summarize_wave(
    concurrency: int,
    samples: Sequence[RequestSample],
    wall_s: float,
    *,
    max_short_ttft_ms: float = 5000.0,
    min_jain_fairness: float = 0.65,
) -> ConcurrencySummary:
    ok = [s for s in samples if s.ok]
    ttfts = [s.ttft_ms for s in ok]
    all_itl = [x for s in ok for x in s.itl_ms]
    total_tokens = sum(s.tokens for s in ok)
    agg_tps = (total_tokens / wall_s) if wall_s > 0.0 else 0.0
    short_ttfts = [s.ttft_ms for s in ok if s.kind == "short"]
    short_max = max(short_ttfts) if short_ttfts else 0.0
    per_client_rates = [(s.tokens / (s.total_ms / 1000.0)) for s in ok if s.total_ms > 0.0 and s.tokens > 0]
    jain = jain_fairness_index(per_client_rates)
    starved = (short_max > max_short_ttft_ms) or (len(ok) >= 2 and jain < min_jain_fairness)
    return ConcurrencySummary(
        concurrency=concurrency,
        requests=len(samples),
        failures=len(samples) - len(ok),
        ttft_p50_ms=round(percentile(ttfts, 50.0), 2),
        ttft_p95_ms=round(percentile(ttfts, 95.0), 2),
        ttft_p99_ms=round(percentile(ttfts, 99.0), 2),
        itl_p50_ms=round(percentile(all_itl, 50.0), 2),
        itl_p95_ms=round(percentile(all_itl, 95.0), 2),
        aggregate_decode_tps=round(agg_tps, 2),
        short_ttft_max_ms=round(short_max, 2),
        jain_fairness=round(jain, 4),
        starved=starved,
    )


def benchmark_endpoint(
    base_url: str,
    concurrencies: Sequence[int] = DEFAULT_CONCURRENCIES,
    *,
    short_max_tokens: int = 24,
    long_max_tokens: int = 64,
    model: str = "maya-core",
    max_short_ttft_ms: float = 5000.0,
) -> List[ConcurrencySummary]:
    summaries: List[ConcurrencySummary] = []
    short_prompt = "Summarize 2+2 in one short sentence."
    long_prompt = " ".join(f"segment_{i} context analysis detail" for i in range(60))

    for c in concurrencies:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
            futs = []
            for idx in range(c):
                is_long = (c > 1 and idx % 2 == 1)
                futs.append(
                    pool.submit(
                        run_streaming_request,
                        base_url,
                        idx,
                        "long" if is_long else "short",
                        long_prompt if is_long else short_prompt,
                        long_max_tokens if is_long else short_max_tokens,
                        model,
                    )
                )
            samples = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        summaries.append(summarize_wave(c, samples, wall_s, max_short_ttft_ms=max_short_ttft_ms))
    return summaries


def compare_runs(
    core: Sequence[ConcurrencySummary],
    legacy: Optional[Sequence[ConcurrencySummary]] = None,
    *,
    max_ttft_regression_pct: float = 20.0,
    max_tps_regression_pct: float = 15.0,
) -> Tuple[List[Dict[str, Any]], bool]:
    leg_map = {s.concurrency: s for s in (legacy or ())}
    rows: List[Dict[str, Any]] = []
    all_ok = True
    for c in core:
        flags: List[str] = []
        if c.failures > 0:
            flags.append(f"{c.failures} failed requests")
        if c.starved:
            flags.append(f"starvation detected (short_ttft_max={c.short_ttft_max_ms}ms, jain={c.jain_fairness})")
        leg = leg_map.get(c.concurrency)
        tps_ratio: Optional[float] = None
        ttft_ratio: Optional[float] = None
        if leg is not None:
            if leg.aggregate_decode_tps > 0:
                tps_ratio = c.aggregate_decode_tps / leg.aggregate_decode_tps
                if tps_ratio < 1.0 - max_tps_regression_pct / 100.0:
                    flags.append(f"agg tok/s regression ({tps_ratio:.3f}x)")
            if leg.ttft_p95_ms > 0:
                ttft_ratio = c.ttft_p95_ms / leg.ttft_p95_ms
                if ttft_ratio > 1.0 + max_ttft_regression_pct / 100.0:
                    flags.append(f"TTFT p95 regression ({ttft_ratio:.3f}x)")
        passed = len(flags) == 0
        if not passed:
            all_ok = False
        rows.append({
            "concurrency": c.concurrency,
            "core": asdict(c),
            "legacy": asdict(leg) if leg else None,
            "tps_ratio": round(tps_ratio, 3) if tps_ratio is not None else None,
            "ttft_p95_ratio": round(ttft_ratio, 3) if ttft_ratio is not None else None,
            "passed": passed,
            "flags": flags,
        })
    return rows, all_ok


def format_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "| Clients | TTFT p50 (ms) | TTFT p95 (ms) | TTFT p99 (ms) | ITL p50 (ms) | ITL p95 (ms) | Agg Decode (tok/s) | vs v1.2.38 | Jain Fairness | Status |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        c = r["core"]
        vs = f"{r['tps_ratio']:.3f}x" if r["tps_ratio"] is not None else "n/a"
        st = "PASS" if r["passed"] else ("FAIL: " + "; ".join(r["flags"]))
        lines.append(
            f"| {c['concurrency']} | {c['ttft_p50_ms']:.2f} | {c['ttft_p95_ms']:.2f} | {c['ttft_p99_ms']:.2f} "
            f"| {c['itl_p50_ms']:.2f} | {c['itl_p95_ms']:.2f} | {c['aggregate_decode_tps']:.1f} | {vs} "
            f"| {c['jain_fairness']:.4f} | {st} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="--parallel scheduler & fairness microbench")
    ap.add_argument("--core-url", help="Live maya-core HTTP base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--legacy-url", help="Optional live v1.2.38 HTTP base URL")
    ap.add_argument("--core-json", help="Optional pre-recorded core summary JSON")
    ap.add_argument("--legacy-json", help="Optional pre-recorded legacy summary JSON")
    ap.add_argument("--concurrencies", default="1,2,4,8")
    ap.add_argument("--json-out")
    ap.add_argument("--md-out")
    args = ap.parse_args(argv)

    concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    if args.core_json:
        core_res = [ConcurrencySummary(**x) for x in json.loads(Path(args.core_json).read_text(encoding="utf-8"))]
    elif args.core_url:
        core_res = benchmark_endpoint(args.core_url, concs)
    else:
        sys.stderr.write("specify --core-url or --core-json\n")
        return 2

    leg_res: Optional[List[ConcurrencySummary]] = None
    if args.legacy_json:
        leg_res = [ConcurrencySummary(**x) for x in json.loads(Path(args.legacy_json).read_text(encoding="utf-8"))]
    elif args.legacy_url:
        leg_res = benchmark_endpoint(args.legacy_url, concs)

    rows, ok = compare_runs(core_res, leg_res)
    md = format_markdown(rows)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"passed": ok, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
