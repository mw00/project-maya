"""Measure the running dual-Blackwell Maya service without changing engine settings."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import math
from pathlib import Path
import secrets
import statistics
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


CONTEXT = 1_048_576
DEFAULT_URL = "http://127.0.0.1:18084"
OUTPUT_TOKENS = 256
NUMBER_TASK = "List consecutive integers starting at 1. Use comma-separated numbers only. Continue for at least 400 entries."
REVIEW_TASK = "Review the following Python functions.\n\n{code}\n\nReply only with OK."
DECODE_TASK = (
    "Read this Python sample.\n{code}\n"
    "List the positive integers starting at 1. Continue for at least 400 entries, "
    "using comma-separated numbers. Begin immediately."
)
METRICS = (
    "prompt_tokens", "cached_tokens", "output_tokens", "engine_prefill_ms", "engine_prefill_tps",
    "engine_decode_ms", "engine_decode_tps", "client_ttft_ms", "client_visible_span_ms",
    "client_content_events", "drafts_offered", "drafts_accepted",
)


class BenchError(RuntimeError):
    """A response could not be used as benchmark evidence."""


@dataclass(frozen=True)
class Case:
    name: str
    rows: int = 0
    target: int | None = None
    template: str = NUMBER_TASK
    output: int = OUTPUT_TOKENS
    draft: bool = False
    cache: str = "cold"


def code_rows(count: int) -> str:
    lines = (
        f"def sample_{i:04d}(x, y): return (x * {i % 89 + 1} + y) % {i % 97 + 113}  # compute the bounded integer result"
        for i in range(count)
    )
    return "```python\n" + "\n".join(lines) + "\n```"


def draft_cases() -> tuple[Case, ...]:
    cases = []
    source = {
        "code": "\n".join(f"values.append(transform({i}, scale={i % 7 + 1}))" for i in range(320)),
        "tool": "\n".join(
            json.dumps({"name": "lookup", "arguments": {"key": f"record_{i}", "mode": "exact"}})
            for i in range(240)
        ),
        "prose": " ".join(
            f"Passage {i} describes the river, the bridge, and the people walking home before nightfall."
            for i in range(300)
        ),
    }
    for kind, example in source.items():
        prompt = (
            "Repeat the following passage from the first character. "
            "Copy it verbatim without explanation or quotation marks, and continue for as long as possible.\n\n"
            + example
        )
        cases.extend((Case(f"lookup-{kind}-plain", template=prompt), Case(f"lookup-{kind}-enabled", template=prompt, draft=True)))
    return tuple(cases)


def cases_for(suite: str) -> tuple[Case, ...]:
    review = tuple(
        Case(f"prefill-{target}", rows, target, REVIEW_TASK, 12)
        for rows, target in ((80, 2516), (320, 9956), (800, 24836))
    )
    decode = (
        Case("decode-short"),
        Case("decode-2041", 64, 2041, DECODE_TASK),
        Case("decode-24857", 800, 24857, DECODE_TASK),
    )
    deep = Case("context-128k", 4220, 131072, DECODE_TASK)
    prefix = "Read this reference.\n\n{code}\n\nReply only with OK."
    reuse = (
        Case("prefix-prime", 64, template=prefix, output=12, cache="prime"),
        Case("prefix-reuse", 64, template=prefix, output=12, cache="reuse"),
    )
    if suite == "prefill":
        return review + (deep,)
    if suite == "decode":
        return decode + (deep,)
    if suite == "drafting":
        return draft_cases()
    return review + decode + (deep,) + reuse


def digest(data: str) -> str:
    return hashlib.sha256(data.encode()).hexdigest()


def request_body(case: Case, model: str, marker: str) -> dict:
    text = case.template.replace("{code}", code_rows(case.rows)) if case.rows else case.template
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"Run identifier {marker}. {text}"}],
        "reasoning_effort": "none",
        "temperature": 0,
        "max_tokens": case.output,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not case.draft:
        body["strata_tune"] = {"spec": 1}
    if case.cache == "reuse":
        body["messages"].extend((
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "Repeat OK using uppercase letters."},
        ))
    return body


def workloads(suite: str, repetitions: int, run_id: str, model: str, selected: tuple[str, ...] = ()):
    cases = cases_for(suite)
    for repetition in range(1, repetitions + 1):
        for index, case in enumerate(cases):
            if selected and case.name not in selected and not (case.cache == "prime" and "prefix-reuse" in selected):
                continue
            marker_index = index - 1 if case.cache == "reuse" else index
            marker = f"{run_id}{repetition:03d}{marker_index:03d}"
            yield repetition, case, request_body(case, model, marker)


class Maya:
    def __init__(self, url: str, timeout: float) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.text_prefill_count = None

    def request(self, path: str, body: dict | None = None):
        headers = {"Content-Type": "application/json"} if body is not None else {}
        data = json.dumps(body).encode() if body is not None else None
        request = Request(self.url + path, data, headers)
        try:
            return urlopen(request, timeout=self.timeout)
        except HTTPError as exc:
            raise BenchError(f"{path} returned HTTP {exc.code}") from exc
        except (URLError, OSError) as exc:
            raise BenchError(f"{path} could not be reached ({exc})") from exc

    def json(self, path: str, body: dict | None = None):
        with self.request(path, body) as response:
            return json.load(response)

    def model(self) -> str:
        self.idle()
        data = self.json("/v1/models")["data"]
        if len(data) != 1 or not data[0].get("id"):
            raise BenchError("Expected one loaded Maya model")
        return data[0]["id"]

    def idle(self) -> None:
        slots = self.json("/slots")
        if not isinstance(slots, list) or len(slots) != 1:
            raise BenchError("Expected a live Maya engine with one request slot")
        if slots[0].get("n_ctx") != CONTEXT:
            raise BenchError(f"Expected {CONTEXT} context tokens, found {slots[0].get('n_ctx')}")
        if slots[0].get("is_processing") is not False:
            raise BenchError("Maya is serving a request. Retry this benchmark when idle.")

    def prompt_count(self, body: dict) -> int:
        reply = self.json("/tokenize", body)
        count = reply.get("count")
        if type(count) is not int or count < 1 or reply.get("max_model_len") != CONTEXT:
            raise BenchError("Tokenize did not report a valid prompt length and the expected context")
        # Inkling's chat completion appends the text opening for reasoning_effort=none.
        # /tokenize renders the chat template without that suffix.
        if self.text_prefill_count is None:
            suffix = self.json("/tokenize", {"content": "<|message_model|><|content_text|>"})
            self.text_prefill_count = suffix.get("count")
            if self.text_prefill_count != 2:
                raise BenchError("Expected the Inkling text opening to use two special tokens")
        return count + self.text_prefill_count

    def complete(self, body: dict) -> dict:
        self.idle()
        start = time.monotonic()
        parts = []
        client_times = []
        usage = timing = None
        ended = False
        with self.request("/v1/chat/completions", body) as response:
            for line in response:
                observed = time.monotonic()
                if observed - start > self.timeout:
                    raise BenchError(f"Completion exceeded the {self.timeout:g}-second deadline")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    ended = True
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise BenchError(f"Completion failed ({chunk['error']})")
                usage = chunk.get("usage") or usage
                timing = chunk.get("timings") or timing
                for choice in chunk.get("choices", ()):
                    if piece := choice.get("delta", {}).get("content"):
                        parts.append(piece)
                        client_times.append(observed)
        if not ended or not parts or usage is None or timing is None:
            raise BenchError("Stream ended without a complete answer, token counts, and engine timing")
        return {
            "usage": usage, "timing": timing, "text": "".join(parts),
            "client_ttft_ms": (client_times[0] - start) * 1000,
            "client_visible_span_ms": (client_times[-1] - client_times[0]) * 1000,
            "client_content_events": len(parts),
        }


def validate_prompt(case: Case, count: int) -> None:
    if case.target and abs(count - case.target) > case.target * 0.05:
        raise BenchError(f"{case.name} tokenized to {count} tokens, outside the range for {case.target}")
    if count + case.output > CONTEXT:
        raise BenchError(f"{case.name} does not fit the {CONTEXT}-token context")


def measured(case: Case, result: dict, prompt_count: int, primed: int | None) -> dict:
    usage = result["usage"]
    timing = result["timing"]
    prompt = usage["prompt_tokens"]
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    output = usage["completion_tokens"]
    drafts = timing.get("draft_n")
    accepted = timing.get("draft_n_accepted")
    if prompt != prompt_count or timing.get("prompt_n") != prompt - (cached or 0):
        raise BenchError(f"{case.name} did not process the tokenized prompt ({prompt} instead of {prompt_count})")
    if type(cached) is not int or not 0 <= cached <= prompt or cached != timing.get("cache_n"):
        raise BenchError(f"{case.name} reported inconsistent cache counts")
    if case.cache != "reuse" and cached != 0:
        raise BenchError(f"{case.name} reused {cached} cached tokens in a cold run")
    if case.cache == "reuse" and (primed is None or cached < primed - 32):
        raise BenchError(f"{case.name} reused only {cached} tokens of the {primed}-token primed prefix")
    if type(output) is not int or output < 1 or output > case.output or timing.get("predicted_n") != output:
        raise BenchError(f"{case.name} reported inconsistent output counts")
    if case.output == OUTPUT_TOKENS and output != case.output:
        raise BenchError(f"{case.name} generated {output} instead of {case.output} tokens")
    if type(drafts) is not int or type(accepted) is not int or not 0 <= accepted <= drafts:
        raise BenchError(f"{case.name} did not report valid draft counters")
    if not case.draft and drafts != 0:
        raise BenchError(f"{case.name} offered {drafts} drafts despite the plain override")
    for key in ("prompt_ms", "prompt_per_second", "predicted_ms", "predicted_per_second"):
        value = timing[key]
        if value is None and key == "prompt_per_second" and prompt == cached:
            continue
        if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
            raise BenchError(f"{case.name} reported invalid engine timing for {key}")
    return {
        "prompt_tokens": prompt, "cached_tokens": cached, "output_tokens": output,
        "drafts_offered": drafts, "drafts_accepted": accepted,
        "engine_prefill_ms": timing["prompt_ms"], "engine_prefill_tps": timing["prompt_per_second"],
        "engine_decode_ms": timing["predicted_ms"], "engine_decode_tps": timing["predicted_per_second"],
        "client_ttft_ms": result["client_ttft_ms"], "client_visible_span_ms": result["client_visible_span_ms"],
        "client_content_events": result["client_content_events"], "output_sha256": digest(result["text"]),
    }


def summary(samples: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for sample in samples:
        grouped.setdefault(sample["case"], []).append(sample)
    return {
        case: {
            name: {"median": statistics.median(values), "min": min(values), "max": max(values)}
            for name in METRICS
            if (values := [sample[name] for sample in group if sample[name] is not None])
        }
        for case, group in grouped.items()
    }


def manifest(repetition: int, case: Case, body: dict) -> dict:
    messages = json.dumps(body["messages"], ensure_ascii=False, separators=(",", ":"))
    return {
        "case": case.name, "repetition": repetition, "target_prompt_tokens": case.target,
        "cache_expectation": case.cache, "requested_output_tokens": case.output,
        "draft_mode": "enabled-by-server" if case.draft else "plain",
        "prompt_bytes": len(messages.encode()), "prompt_sha256": digest(messages),
    }


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args, run_id: str) -> int:
    report = {
        "variant": args.variant, "suite": args.suite, "run_id": run_id, "expected_context": CONTEXT,
        "requested_repetitions": args.repetitions, "status": "incomplete", "samples": [],
    }
    maya = Maya(args.url, args.timeout)
    try:
        report["model"] = model = maya.model()
        primed = None
        prime_answer = None
        for repetition, case, body in workloads(args.suite, args.repetitions, run_id, model, getattr(args, "case", ())):
            if case.cache == "reuse":
                if prime_answer is None:
                    raise BenchError("The prefix continuation has no primed answer")
                body["messages"][1]["content"] = prime_answer
            count = maya.prompt_count(body)
            validate_prompt(case, count)
            result = maya.complete(body)
            sample = {
                **manifest(repetition, case, body),
                **measured(case, result, count, primed),
            }
            if case.cache == "prime":
                primed = sample["prompt_tokens"]
                prime_answer = result["text"]
            report["samples"].append(sample)
            print(json.dumps(sample), flush=True)
            report["summary"] = summary(report["samples"])
            write_report(args.out, report)
        if args.suite == "drafting":
            if not any(s["drafts_offered"] for s in report["samples"]):
                raise BenchError("Drafting comparison unavailable. The enabled cases offered no draft tokens.")
            outputs = {(s["case"], s["repetition"]): s["output_sha256"] for s in report["samples"]}
            report["draft_output_matches"] = [
                {"case": name.removesuffix("-enabled"), "repetition": repetition,
                 "text_hash_matches": value == outputs[(name.removesuffix("-enabled") + "-plain", repetition)]}
                for (name, repetition), value in outputs.items() if name.endswith("-enabled")
            ]
        report["status"] = "completed"
    except (BenchError, HTTPException, OSError, ValueError, KeyError, TypeError) as exc:
        report["error"] = str(exc)
        print(f"Benchmark incomplete. {exc}", file=sys.stderr)
    write_report(args.out, report)
    return int(report["status"] != "completed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--suite", choices=("prefill", "decode", "acceptance", "drafting"), default="acceptance")
    parser.add_argument("--case", action="append", default=[], help="Run only this case. Repeat for multiple cases.")
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timeout", type=float, default=900, help="Maximum seconds per completion")
    parser.add_argument("--run-id", help="Optional 12-digit prompt namespace. Use a fresh value for cold runs.")
    parser.add_argument("--dry-run", action="store_true", help="Print rendered request shapes and prompt hashes without connecting")
    args = parser.parse_args()
    known = {case.name for case in cases_for(args.suite)}
    if set(args.case) - known:
        parser.error("--case must name a case in the selected suite")
    if args.case and args.suite == "drafting":
        parser.error("run the whole drafting suite to preserve both comparison arms")
    if not 1 <= args.repetitions < 1000 or not 0 < args.timeout < float("inf"):
        parser.error("repetitions must be 1–999 and timeout must be positive and finite")
    if args.run_id is not None and (len(args.run_id) != 12 or not args.run_id.isascii() or not args.run_id.isdecimal()):
        parser.error("run-id must contain 12 ASCII digits")
    if args.dry_run:
        run_id = args.run_id or "000000000000"
        plan = {
            "suite": args.suite, "variant": args.variant, "run_id": run_id,
            "requests": [manifest(rep, case, body) for rep, case, body in
                         workloads(args.suite, args.repetitions, run_id, "<loaded model>", args.case)],
        }
        print(json.dumps(plan, indent=2))
        return 0
    if args.out is None:
        parser.error("live runs require --out")
    return run(args, args.run_id or f"{secrets.randbelow(10**12):012d}")


if __name__ == "__main__":
    sys.exit(main())
