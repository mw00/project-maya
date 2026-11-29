#!/usr/bin/env python3
"""Exercise Inkling 2's disk-backed session cache through the real --serve protocol.

The prompt files are UTF-8 text. They are tokenized with the tokenizer carried by
the model GGUF, then trimmed to --prompt-tokens. The fixture starts real engine
processes for an interleaved no-cache baseline, a candidate-disabled baseline
when a separate reference binary is supplied, an A/B/A disk-cache pass, and a
clean restart. It keeps engine logs and a JSON receipt in --out. No mock engine
or model is used. `--check-active-restart` adds an independent A-only clean-exit
case, proving an active session is saved without first parking it behind B.

Example:
    python tools/ik2/session_cache_e2e.py \\
      --binary build/bin/maya-ik2 --model models/Inkling-2-Small-00001-of-00003.gguf \\
      --prompt-a work/prompt-a.txt --prompt-b work/prompt-b.txt \\
      --followup-a work/followup-a.txt --out work/session-cache-e2e-20261128

For exact cold/cache prefill parity, keep the prompt length divisible by the
chunk size (4096 or 29696 with the default chunk 512). The fixture pads the
follow-up token IDs to align the next saved prefix; the receipt records that
padding. On Ubuntu, use Python with `python3-regex` installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
from typing import Any


MAX_PROMPT_LIMIT = 32767


class FixtureError(RuntimeError):
    pass


class ServeEngine:
    """Small synchronous client for maya-ik2's line-oriented --serve protocol."""

    def __init__(self, argv: list[str], env: dict[str, str], timeout: float, spec_window: int):
        self.argv = argv
        self.timeout = timeout
        self.spec_window = spec_window
        start = time.monotonic()
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        self.stdout_queue: queue.Queue[str | None] = queue.Queue()
        self.stdout_lines: list[str] = []
        self.stderr_lines: list[str] = []
        self.stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self.stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self.stdout_thread.start()
        self.stderr_thread.start()
        self.startup_lines: list[str] = []
        self.ready_line = ""
        self.closed = False
        try:
            self._read_until_ready()
            self.startup_seconds = time.monotonic() - start
        except Exception:
            self.terminate()
            raise

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.stdout_lines.append(line)
            self.stdout_queue.put(line)
        self.stdout_queue.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        self.stderr_lines.extend(self.proc.stderr)

    def _next_line(self, deadline: float, where: str) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise FixtureError(f"timed out waiting for {where}")
        try:
            line = self.stdout_queue.get(timeout=remaining)
        except queue.Empty as exc:
            raise FixtureError(f"timed out waiting for {where}") from exc
        if line is None:
            code = self.proc.poll()
            raise FixtureError(f"engine exited before {where} (exit code {code})")
        return line.rstrip("\r\n")

    def _read_until_ready(self) -> None:
        deadline = time.monotonic() + self.timeout
        while True:
            line = self._next_line(deadline, "READY")
            self.startup_lines.append(line)
            if line.startswith("READY "):
                self.ready_line = line
                return
            if line.startswith("ERR "):
                raise FixtureError(f"engine reported an error during startup: {line}")

    def request(self, prompt: list[int], max_new_tokens: int, label: str) -> dict[str, Any]:
        if self.closed or self.proc.poll() is not None:
            raise FixtureError(f"cannot send {label}: engine is not running")
        assert self.proc.stdin is not None
        start = time.monotonic()
        ids = ",".join(str(token) for token in prompt)
        self.proc.stdin.write(
            f"GEN {max_new_tokens} temperature=0 top_p=1 seed=1 "
            f"spec={self.spec_window} {ids}\n"
        )
        self.proc.stdin.flush()

        lines: list[str] = []
        tokens: list[int] = []
        pp_reused: list[int] = []
        first_token_seconds: float | None = None
        deadline = time.monotonic() + self.timeout
        while True:
            line = self._next_line(deadline, f"DONE for {label}")
            lines.append(line)
            if line.startswith("T "):
                fields = line.split()
                tokens.append(int(fields[-1]))  # single mode: T <id>; multi mode: T <rid> <id>
                if first_token_seconds is None:
                    first_token_seconds = time.monotonic() - start
            elif line.startswith("PP "):
                fields = line.split()
                pp_reused.append(int(fields[-1]))
            elif line.startswith("ERR "):
                raise FixtureError(f"{label}: engine reported {line}")
            elif line.startswith("DONE "):
                fields = line.split()
                if len(fields) < 11:
                    raise FixtureError(f"malformed DONE for {label}: {line}")
                # The --parallel form inserts a request id immediately after DONE.
                offset = 1 if len(fields) >= 12 else 0
                result = {
                    "label": label,
                    "prompt_tokens": int(fields[2 + offset]),
                    "generated_count": int(fields[1 + offset]),
                    "generated_tokens": tokens,
                    "prompt_ms": float(fields[3 + offset]),
                    "decode_ms": float(fields[4 + offset]),
                    "reason": fields[5 + offset],
                    "draft_kept": int(fields[6 + offset]),
                    "draft_offered": int(fields[7 + offset]),
                    "reused_prefix": int(fields[8 + offset]),
                    "pp_reused_prefixes": pp_reused,
                    # Wall time from before writing the full GEN line through receiving DONE.
                    "client_e2e_seconds": round(time.monotonic() - start, 3),
                    "ttft_seconds": round(first_token_seconds or time.monotonic() - start, 3),
                    "engine_startup_seconds": round(self.startup_seconds, 3),
                    "done_line": line,
                    "protocol_lines": lines,
                }
                if result["prompt_tokens"] != len(prompt):
                    raise FixtureError(
                        f"{label}: engine says prompt has {result['prompt_tokens']} tokens; "
                        f"sent {len(prompt)}"
                    )
                if result["generated_count"] != len(tokens):
                    raise FixtureError(
                        f"{label}: DONE says {result['generated_count']} generated tokens; "
                        f"observed {len(tokens)} T lines"
                    )
                if not any(line.startswith("T ") for line in lines):
                    # A zero-token response is useful only if the fixture explicitly asked for one, which it never does.
                    raise FixtureError(f"{label}: the engine generated no tokens")
                return result

    def finish(self, stdout_path: Path, stderr_path: Path) -> int:
        if self.closed:
            return int(self.proc.returncode or 0)
        if self.proc.poll() is None:
            assert self.proc.stdin is not None
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.stdin.close()
        try:
            code = self.proc.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired as exc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self._write_logs(stdout_path, stderr_path)
            raise FixtureError("engine did not exit after QUIT") from exc
        self.stdout_thread.join(timeout=10)
        self.stderr_thread.join(timeout=10)
        self._write_logs(stdout_path, stderr_path)
        self.closed = True
        return code

    def terminate(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.stdout_thread.join(timeout=2)
        self.stderr_thread.join(timeout=2)
        self.closed = True

    def _write_logs(self, stdout_path: Path, stderr_path: Path) -> None:
        stdout_path.write_text("".join(self.stdout_lines), encoding="utf-8")
        stderr_path.write_text("".join(self.stderr_lines), encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_prompt(path: Path, tokenizer: Any, target_tokens: int, name: str) -> list[int]:
    text = path.read_text(encoding="utf-8")
    ids = tokenizer.encode(text, parse_special=True)
    if len(ids) < target_tokens:
        raise FixtureError(
            f"{name} tokenizes to {len(ids)} tokens; need at least {target_tokens} "
            "for the requested A/B payload length"
        )
    return ids[:target_tokens]


def check_shared_rewind(
    engine: ServeEngine, shared: list[int], a_tail: list[int], b_tail: list[int],
    spacer: list[int], max_new_tokens: int,
) -> dict[str, Any]:
    a_prompt = shared + a_tail
    b_prompt = shared + b_tail
    if a_prompt == b_prompt:
        raise FixtureError("shared-rewind branches must have distinct suffixes")
    engine.request(shared, 1, "shared-rewind shared prefix")
    engine.request(spacer, 1, "shared-rewind park prefix")
    a = engine.request(a_prompt, max_new_tokens, "shared-rewind branch A")
    b = engine.request(b_prompt, max_new_tokens, "shared-rewind branch B")
    if a["reused_prefix"] != len(shared) or b["reused_prefix"] != len(shared):
        raise FixtureError("shared-rewind branches must both reuse the shorter prefix")
    engine.request(spacer, 1, "shared-rewind park branch B")
    expected = a["generated_tokens"][1:]
    if not expected:
        raise FixtureError("shared-rewind branch A needs at least two generated tokens")
    resumed = engine.request(a_prompt + a["generated_tokens"][:1], len(expected), "shared-rewind resume branch A")
    if resumed["reused_prefix"] != len(a_prompt):
        raise FixtureError(
            f"shared-rewind lost branch A: expected {len(a_prompt)} cached tokens, got {resumed['reused_prefix']}"
        )
    if resumed["generated_tokens"] != expected:
        raise FixtureError("shared-rewind continuation differs from the first branch A output")
    return {"shared_tokens": len(shared), "restored_tokens": len(a_prompt), "matched_tokens": len(expected)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="built maya-ik2 executable")
    parser.add_argument(
        "--baseline-binary",
        type=Path,
        help="optional unmodified/reference engine for the no-cache parity baseline",
    )
    parser.add_argument("--model", type=Path, required=True, help="first shard of the Inkling 2 GGUF")
    parser.add_argument("--draft", type=Path, help="optional Inkling 2 DSpark GGUF; enables drafting checks")
    parser.add_argument("--draft-window", type=int, default=8, help="DSpark request window (2..8; default: 8)")
    parser.add_argument("--prompt-a", type=Path, required=True, help="UTF-8 text for session A")
    parser.add_argument("--prompt-b", type=Path, required=True, help="UTF-8 text for session B")
    parser.add_argument(
        "--followup-a",
        type=Path,
        help="UTF-8 next-turn text appended after A's generated answer; defaults to A's final token",
    )
    parser.add_argument("--out", type=Path, required=True, help="new directory for logs and the JSON receipt")
    parser.add_argument("--prompt-tokens", type=int, default=4096, help="A/B prompt length (default: 4096)")
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=MAX_PROMPT_LIMIT,
        help="hard upper bound for every submitted prompt; must be below 32768",
    )
    parser.add_argument("--max-new-tokens", type=int, default=4, help="greedy tokens per request (default: 4)")
    parser.add_argument("--disk-gb", type=float, default=4.0, help="disk session-cache budget (default: 4 GiB)")
    parser.add_argument(
        "--ram-cache-gb",
        type=float,
        default=1.0,
        help="also enable the RAM budget to check that disk takes precedence (default: 1 GiB)",
    )
    parser.add_argument("--cache-min", type=int, default=1024, help="minimum session length to cache")
    parser.add_argument("--expert-cache-gb", type=float, default=60.0, help="GPU expert-cache budget")
    parser.add_argument("--context", type=int, default=262144, help="engine context limit")
    parser.add_argument("--chunk", type=int, default=512, help="engine prompt chunk size")
    parser.add_argument(
        "--no-align-replay",
        action="store_true",
        help="do not pad the A follow-up to align saved prefixes with --chunk (can expose chunk-boundary parity noise)",
    )
    parser.add_argument(
        "--check-active-restart",
        action="store_true",
        help="also test clean restart of a lone active A session, with no B request to park it",
    )
    parser.add_argument(
        "--check-shared-rewind",
        action="store_true",
        help="also test switching between branches that share a cached snapshot",
    )
    parser.add_argument("--threads", type=int, default=8, help="engine CPU thread count")
    parser.add_argument("--gpus", type=int, default=1, help="number of GPUs for the engine")
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds to wait per startup/request/exit")
    args = parser.parse_args()

    for name in ("binary", "model", "prompt_a", "prompt_b"):
        path = getattr(args, name)
        if not path.is_file():
            parser.error(f"{name.replace('_', '-')} is not a file: {path}")
    if args.followup_a and not args.followup_a.is_file():
        parser.error(f"followup-a is not a file: {args.followup_a}")
    if args.draft and not args.draft.is_file():
        parser.error(f"draft is not a file: {args.draft}")
    if args.baseline_binary and not args.baseline_binary.is_file():
        parser.error(f"baseline-binary is not a file: {args.baseline_binary}")
    if args.out.exists():
        parser.error(f"out directory already exists; choose a new path: {args.out}")
    if not (1 <= args.prompt_tokens <= MAX_PROMPT_LIMIT):
        parser.error(f"prompt-tokens must be in 1..{MAX_PROMPT_LIMIT}")
    if not (args.prompt_tokens <= args.max_prompt_tokens <= MAX_PROMPT_LIMIT):
        parser.error(f"max-prompt-tokens must be in prompt-tokens..{MAX_PROMPT_LIMIT}")
    if args.max_new_tokens < 1 or args.cache_min < 1:
        parser.error("max-new-tokens and cache-min must be positive")
    if args.check_shared_rewind and (args.max_new_tokens < 2 or args.prompt_tokens - args.chunk < args.cache_min):
        parser.error("the shared-rewind check needs at least two new tokens and a cacheable prefix before the final chunk")
    if not (2 <= args.draft_window <= 8):
        parser.error("draft-window must be in 2..8")
    if args.disk_gb <= 0 or args.ram_cache_gb < 0:
        parser.error("disk-gb must be positive and ram-cache-gb cannot be negative")
    if args.context <= 0 or args.chunk <= 0 or args.threads <= 0 or args.gpus <= 0:
        parser.error("context, chunk, threads and gpus must be positive")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if args.context <= args.max_prompt_tokens + args.max_new_tokens:
        parser.error("context must exceed max-prompt-tokens plus max-new-tokens")
    if not args.no_align_replay and args.prompt_tokens % args.chunk:
        parser.error(
            "for exact cold/cache replay parity, prompt-tokens must be a multiple of chunk; "
            "use 4096 or 29696 with chunk 512, or pass --no-align-replay"
        )
    return args


def run() -> int:
    args = parse_args()
    binary = args.binary.resolve()
    baseline_binary = (args.baseline_binary or args.binary).resolve()
    model = args.model.resolve()
    prompt_a_path = args.prompt_a.resolve()
    prompt_b_path = args.prompt_b.resolve()
    followup_path = args.followup_a.resolve() if args.followup_a else None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cache_dir = out / "session-cache"
    cache_dir.mkdir()
    baseline_cache_dir = out / "baseline-cache"
    baseline_cache_dir.mkdir()
    candidate_cache_dir = out / "candidate-disabled-cache"
    candidate_cache_dir.mkdir()
    active_cache_dir = out / "active-session-cache"
    if args.check_active_restart:
        active_cache_dir.mkdir()

    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "tools"))
    try:
        from strata_tokenizer import Tokenizer
    except ImportError as exc:
        raise FixtureError(
            "could not import tools/strata_tokenizer.py; run this script with Python that has `regex` installed "
            "(Ubuntu package: python3-regex)"
        ) from exc

    tokenizer = Tokenizer.from_gguf(model)
    a_ids = read_prompt(prompt_a_path, tokenizer, args.prompt_tokens, "prompt A")
    b_ids = read_prompt(prompt_b_path, tokenizer, args.prompt_tokens, "prompt B")
    if a_ids == b_ids:
        raise FixtureError("A and B token payloads are identical; provide distinct real prompts")
    if followup_path:
        followup_ids = tokenizer.encode(followup_path.read_text(encoding="utf-8"), parse_special=True)
        if not followup_ids:
            raise FixtureError("followup-a contains no tokens")
    else:
        # A real token from A makes the restored prompt strictly longer than its saved checkpoint.
        followup_ids = [a_ids[-1]]

    def engine_argv(engine_binary: Path) -> list[str]:
        argv = [
            str(engine_binary),
            "--model",
            str(model),
            "--serve",
            "--ctx",
            str(args.context),
            "--chunk",
            str(args.chunk),
            "--cache-gb",
            str(args.expert_cache_gb),
            "--threads",
            str(args.threads),
            "--gpus",
            str(args.gpus),
        ]
        if args.draft:
            argv.extend(("--draft", str(args.draft), "--drafting", "on"))
        else:
            argv.extend(("--drafting", "off"))
        return argv

    def cache_env(directory: Path, *, disk_gb: float, ram_gb: float) -> dict[str, str]:
        env = os.environ.copy()
        env["IK2_SESSION_CACHE_GB"] = str(ram_gb)
        env["IK2_SESSION_CACHE_DISK_GB"] = str(disk_gb)
        env["IK2_SESSION_CACHE_DIR"] = str(directory)
        env["IK2_SESSION_CACHE_MIN"] = str(args.cache_min)
        if args.draft:
            # The DONE offered counter includes both DSpark and prompt-lookup offers; disable lookup so it measures DSpark.
            env["IK2_LOOKUP"] = "0"
        return env

    def start(
        name: str,
        directory: Path,
        *,
        disk_gb: float,
        ram_gb: float,
        engine_binary: Path,
    ) -> ServeEngine:
        return ServeEngine(
            engine_argv(engine_binary),
            cache_env(directory, disk_gb=disk_gb, ram_gb=ram_gb),
            args.timeout,
            args.draft_window if args.draft else 1,
        )

    def close(engine: ServeEngine, name: str) -> None:
        code = engine.finish(out / f"{name}.stdout.log", out / f"{name}.stderr.log")
        if code != 0:
            raise FixtureError(f"{name} engine exited with status {code}")

    def ensure_length(prompt: list[int], label: str) -> None:
        if len(prompt) >= args.max_prompt_tokens:
            raise FixtureError(
                f"{label} has {len(prompt)} tokens; must be shorter than the configured "
                f"upper bound {args.max_prompt_tokens}"
            )
        if len(prompt) + args.max_new_tokens >= args.context:
            raise FixtureError(f"{label} plus generation does not fit engine context {args.context}")

    def check_parity(actual: dict[str, Any], baseline: dict[str, Any], label: str) -> None:
        if actual["generated_tokens"] != baseline["generated_tokens"]:
            raise FixtureError(
                f"{label} output differs from the no-session-cache baseline: "
                f"{actual['generated_tokens']} vs {baseline['generated_tokens']}"
            )

    def require_disk_event(log_path: Path, action: str, minimum_tokens: int) -> dict[str, int | float]:
        verb = "put aside" if action == "write" else "took up"
        suffix = "on disk" if action == "write" else "from disk"
        pattern = re.compile(
            rf"session cache: {re.escape(verb)} (\d+) tokens {re.escape(suffix)}"
            r"(?: \((\d+) bytes written, (\d+) KV tokens reused"
            r"(?:, (\d+) rolling bytes written)?\))? in ([\d.]+) ms"
        )
        log = log_path.read_text(encoding="utf-8", errors="replace")
        matches = [
            {
                "tokens": int(match.group(1)),
                "bytes_written": int(match.group(2) or 0),
                "kv_tokens_reused": int(match.group(3) or 0),
                "rolling_bytes_written": int(match.group(4) or 0),
                "milliseconds": float(match.group(5)),
            }
            for match in pattern.finditer(log)
        ]
        adequate = [event for event in matches if event["tokens"] >= minimum_tokens]
        if not adequate:
            raise FixtureError(
                f"{log_path.name} has no disk-cache {action} event for at least "
                f"{minimum_tokens} tokens; saw {matches}"
            )
        return max(adequate, key=lambda event: event["tokens"])

    results: dict[str, Any] = {"baseline": {}, "candidate_disabled": {}, "disk": {}}
    a1: list[int] = []
    a2: list[int] = []
    a3_prompt: list[int] = []
    a2_prompt: list[int] = []
    a2_snapshot_len = 0
    a1_snapshot_len = len(a_ids)
    followup_padding_tokens = 0

    # Cold baseline: A -> B -> A2 -> B2 -> A3. B forces each A turn cold before the next request.
    # Both session-cache budgets are disabled, so no RAM/disk stash can satisfy those A requests.
    baseline = start(
        "baseline",
        baseline_cache_dir,
        disk_gb=0.0,
        ram_gb=0.0,
        engine_binary=baseline_binary,
    )
    try:
        baseline_a1 = baseline.request(a_ids, args.max_new_tokens, "baseline A")
        a1 = baseline_a1["generated_tokens"]
        if not args.no_align_replay:
            followup_padding_tokens = (-(len(a_ids) + len(a1) + len(followup_ids))) % args.chunk
            if followup_padding_tokens:
                # Match the cold and cached prefill pieces after the A checkpoint. Repeating the final follow-up
                # token is deterministic and keeps both saved prefixes on --chunk boundaries.
                followup_ids.extend([followup_ids[-1]] * followup_padding_tokens)
        baseline_b = baseline.request(b_ids, args.max_new_tokens, "baseline B")
        a2_prompt = a_ids + a1 + followup_ids
        ensure_length(a2_prompt, "A follow-up")
        baseline_a2 = baseline.request(a2_prompt, args.max_new_tokens, "baseline A follow-up")
        a2 = baseline_a2["generated_tokens"]
        a3_prompt = a2_prompt + a2 + followup_ids
        ensure_length(a3_prompt, "A restart follow-up")
        baseline_b2 = baseline.request(b_ids, args.max_new_tokens, "baseline B switch-out")
        baseline_a3 = baseline.request(a3_prompt, args.max_new_tokens, "baseline A restart follow-up")
        results["baseline"] = {
            "A": baseline_a1,
            "B": baseline_b,
            "A_followup_cold_after_B": baseline_a2,
            "B_switch_out": baseline_b2,
            "A_restart_cold_after_B": baseline_a3,
        }
    finally:
        close(baseline, "baseline")

    # Run the same interleaved sequence on the candidate with both cache modes disabled. When an unmodified
    # reference binary was supplied, compare candidate-disabled outputs to it before exercising disk caching.
    if binary == baseline_binary:
        results["candidate_disabled"] = results["baseline"]
        candidate_disabled_source = "same run as baseline"
    else:
        candidate_disabled = start(
            "candidate-disabled",
            candidate_cache_dir,
            disk_gb=0.0,
            ram_gb=0.0,
            engine_binary=binary,
        )
        try:
            candidate_a1 = candidate_disabled.request(a_ids, args.max_new_tokens, "candidate-disabled A")
            candidate_b = candidate_disabled.request(b_ids, args.max_new_tokens, "candidate-disabled B")
            candidate_a2 = candidate_disabled.request(
                a2_prompt, args.max_new_tokens, "candidate-disabled A follow-up"
            )
            candidate_b2 = candidate_disabled.request(b_ids, args.max_new_tokens, "candidate-disabled B switch-out")
            candidate_a3 = candidate_disabled.request(
                a3_prompt, args.max_new_tokens, "candidate-disabled A restart follow-up"
            )
            results["candidate_disabled"] = {
                "A": candidate_a1,
                "B": candidate_b,
                "A_followup_cold_after_B": candidate_a2,
                "B_switch_out": candidate_b2,
                "A_restart_cold_after_B": candidate_a3,
            }
        finally:
            close(candidate_disabled, "candidate-disabled")
        for key in results["baseline"]:
            check_parity(results["candidate_disabled"][key], results["baseline"][key], f"candidate-disabled {key}")
        candidate_disabled_source = "candidate binary with RAM and disk budgets set to zero"
    cold = results["candidate_disabled"]

    # A/B/A: B forces A's checkpoint out of the live GPU slot. Returning to A uses the persisted session.
    disk = start(
        "disk-pass",
        cache_dir,
        disk_gb=args.disk_gb,
        ram_gb=args.ram_cache_gb,
        engine_binary=binary,
    )
    try:
        disk_a1 = disk.request(a_ids, args.max_new_tokens, "disk A")
        check_parity(disk_a1, cold["A"], "A seed")
        disk_b = disk.request(b_ids, args.max_new_tokens, "disk B")
        disk_a2 = disk.request(a2_prompt, args.max_new_tokens, "disk A follow-up")
        check_parity(disk_a2, cold["A_followup_cold_after_B"], "A follow-up after B")
        if disk_a2["reused_prefix"] < a1_snapshot_len:
            raise FixtureError(
                f"A/B/A did not report reusing A's prefix: expected at least {a1_snapshot_len}, "
                f"got {disk_a2['reused_prefix']}"
            )
        if not disk_a2["pp_reused_prefixes"] or max(disk_a2["pp_reused_prefixes"]) < a1_snapshot_len:
            raise FixtureError("A/B/A PP progress lines did not report the reused A prefix")
        # B parks the A2 prompt checkpoint so a fresh engine must restore it from disk for A3.
        disk_b2 = disk.request(b_ids, args.max_new_tokens, "disk B switch-out")
        a2_snapshot_len = len(a2_prompt)
        results["disk"] = {
            "A": disk_a1,
            "B": disk_b,
            "A_followup_after_B": disk_a2,
            "B_switch_out": disk_b2,
        }
    finally:
        close(disk, "disk-pass")

    disk_write_tokens = require_disk_event(out / "disk-pass.stderr.log", "write", a2_snapshot_len)
    if disk_write_tokens["kv_tokens_reused"] != a1_snapshot_len or disk_write_tokens["bytes_written"] == 0:
        raise FixtureError(f"A follow-up should append KV after the first {a1_snapshot_len} tokens: {disk_write_tokens}")
    disk_restore_tokens = require_disk_event(out / "disk-pass.stderr.log", "read", a1_snapshot_len)
    disk_files = sorted(cache_dir.rglob("*.ik2"))
    if not disk_files:
        raise FixtureError(
            f"disk cache directory has no persisted .ik2 sessions: {cache_dir}"
        )

    # This engine has no memory from the prior process. Its cold A3 comparison follows B2; the disk path
    # can continue only by restoring A2's parked checkpoint.
    restart = start(
        "restart",
        cache_dir,
        disk_gb=args.disk_gb,
        ram_gb=args.ram_cache_gb,
        engine_binary=binary,
    )
    try:
        restart_a3 = restart.request(a3_prompt, args.max_new_tokens, "restart A")
        check_parity(restart_a3, cold["A_restart_cold_after_B"], "clean-restart A after B")
        if restart_a3["reused_prefix"] < a2_snapshot_len:
            raise FixtureError(
                "clean restart did not restore the latest A checkpoint from disk: "
                f"expected at least {a2_snapshot_len} reused tokens, got {restart_a3['reused_prefix']}"
            )
        if not restart_a3["pp_reused_prefixes"] or max(restart_a3["pp_reused_prefixes"]) < a2_snapshot_len:
            raise FixtureError("restart PP progress lines did not report A's persisted prefix")
        results["disk"]["restart_A"] = restart_a3
    finally:
        close(restart, "restart")
    restart_restore_tokens = require_disk_event(out / "restart.stderr.log", "read", a2_snapshot_len)

    active_restart_results: dict[str, Any] | None = None
    active_write_event: dict[str, Any] | None = None
    active_read_event: dict[str, Any] | None = None
    active_files: list[Path] = []
    if args.check_active_restart:
        # Separate directory and process pair: A stays active until QUIT, then a fresh engine must reload it.
        active_save = start(
            "active-save",
            active_cache_dir,
            disk_gb=args.disk_gb,
            ram_gb=args.ram_cache_gb,
            engine_binary=binary,
        )
        try:
            active_a1 = active_save.request(a_ids, args.max_new_tokens, "active-only A")
            check_parity(active_a1, cold["A"], "active-only A seed")
        finally:
            close(active_save, "active-save")
        active_write_event = require_disk_event(out / "active-save.stderr.log", "write", a1_snapshot_len)

        active_restart = start(
            "active-restart",
            active_cache_dir,
            disk_gb=args.disk_gb,
            ram_gb=args.ram_cache_gb,
            engine_binary=binary,
        )
        try:
            active_a2 = active_restart.request(a2_prompt, args.max_new_tokens, "active-only restart A follow-up")
            check_parity(active_a2, cold["A_followup_cold_after_B"], "active-only clean restart A follow-up")
            if active_a2["reused_prefix"] < a1_snapshot_len:
                raise FixtureError(
                    "active-only clean restart did not restore A from disk: "
                    f"expected at least {a1_snapshot_len} reused tokens, got {active_a2['reused_prefix']}"
                )
            active_restart_results = {"saved_A": active_a1, "restart_A_followup": active_a2}
            results["active_clean_restart"] = active_restart_results
        finally:
            close(active_restart, "active-restart")
        active_read_event = require_disk_event(out / "active-restart.stderr.log", "read", a1_snapshot_len)
        active_files = sorted(active_cache_dir.rglob("*.ik2"))
        if not active_files:
            raise FixtureError(f"active-only cache directory has no persisted .ik2 sessions: {active_cache_dir}")

    if args.check_shared_rewind:
        rewind_cache = out / "shared-rewind-cache"
        rewind = start("shared-rewind", rewind_cache, disk_gb=args.disk_gb, ram_gb=args.ram_cache_gb,
                       engine_binary=binary)
        try:
            results["shared_rewind"] = check_shared_rewind(
                rewind, a_ids[:-args.chunk], a_ids[-args.chunk:], b_ids[-args.chunk:], b_ids, args.max_new_tokens,
            )
        finally:
            close(rewind, "shared-rewind")
        require_disk_event(out / "shared-rewind.stderr.log", "read", len(a_ids))

    final_files = sorted(cache_dir.rglob("*.ik2"))
    disk_file_facts = [
        {"path": str(p.relative_to(cache_dir)), "bytes": p.stat().st_size}
        for p in final_files
    ]
    active_file_facts = [
        {"path": str(p.relative_to(active_cache_dir)), "bytes": p.stat().st_size}
        for p in active_files
    ]
    log_names = ["baseline", "disk-pass", "restart"]
    if "candidate-disabled" in results["candidate_disabled"]["A"]["label"]:
        log_names.insert(1, "candidate-disabled")
    if args.check_active_restart:
        log_names.extend(("active-save", "active-restart"))
    if args.check_shared_rewind:
        log_names.append("shared-rewind")
    draft_requests = {}
    if args.draft:
        for phase in ("baseline", "candidate_disabled", "disk"):
            if phase == "candidate_disabled" and candidate_disabled_source == "same run as baseline":
                continue
            for label, request in results[phase].items():
                draft_requests[f"{phase}.{label}"] = {
                    "offered": request["draft_offered"],
                    "kept": request["draft_kept"],
                    "offered_any": request["draft_offered"] > 0,
                }
        draft_requests["restart.A"] = {
            "offered": results["disk"]["restart_A"]["draft_offered"],
            "kept": results["disk"]["restart_A"]["draft_kept"],
            "offered_any": results["disk"]["restart_A"]["draft_offered"] > 0,
        }
        if args.check_active_restart:
            for label, request in results["active_clean_restart"].items():
                draft_requests[f"active_clean_restart.{label}"] = {
                    "offered": request["draft_offered"],
                    "kept": request["draft_kept"],
                    "offered_any": request["draft_offered"] > 0,
                }
    followup_source = (
        {"path": str(followup_path), "sha256": sha256(followup_path)}
        if followup_path
        else {"source": "final token of A"}
    )
    followup_source.update(
        {
            "encoded_tokens_before_alignment": len(followup_ids) - followup_padding_tokens,
            "alignment_padding_tokens": followup_padding_tokens,
            "tokens_sent": len(followup_ids),
        }
    )
    receipt = {
        "passed": True,
        "engine": str(binary),
        "baseline_engine": str(baseline_binary),
        "model": str(model),
        "prompt_sources": {
            "A": {"path": str(prompt_a_path), "sha256": sha256(prompt_a_path), "tokens": len(a_ids)},
            "B": {"path": str(prompt_b_path), "sha256": sha256(prompt_b_path), "tokens": len(b_ids)},
            "followup_A": followup_source,
        },
        "limits": {
            "a_b_tokens": args.prompt_tokens,
            "max_prompt_tokens": args.max_prompt_tokens,
            "all_prompt_lengths": {
                "A": len(a_ids),
                "B": len(b_ids),
                "A_followup": len(a2_prompt),
                "A_restart": len(a3_prompt),
            },
            "max_new_tokens": args.max_new_tokens,
            "prompt_chunk_alignment": {
                "enabled": not args.no_align_replay,
                "chunk_tokens": args.chunk,
                "A_checkpoint_tokens": a1_snapshot_len,
                "A_checkpoint_aligned": a1_snapshot_len % args.chunk == 0,
                "A_followup_checkpoint_tokens": len(a2_prompt),
                "A_followup_checkpoint_aligned": len(a2_prompt) % args.chunk == 0,
            },
        },
        "cache": {
            "disk_gb": args.disk_gb,
            "ram_cache_gb_also_enabled_to_check_precedence": args.ram_cache_gb,
            "cache_min": args.cache_min,
            "directory": str(cache_dir),
            "files_after_disk_pass": [
                {"path": str(p.relative_to(cache_dir)), "bytes": p.stat().st_size} for p in disk_files
            ],
            "files_after_restart": disk_file_facts,
            "a_checkpoint_tokens_expected_after_switch_out": a2_snapshot_len,
            "disk_write_tokens": disk_write_tokens,
            "disk_restore_tokens_during_a_b_a": disk_restore_tokens,
            "disk_restore_tokens_after_restart": restart_restore_tokens,
        },
        "active_only_restart": {
            "enabled": args.check_active_restart,
            "directory": str(active_cache_dir) if args.check_active_restart else None,
            "files": active_file_facts,
            "disk_write_event": active_write_event,
            "disk_restore_event": active_read_event,
        },
        "drafting": {
            "enabled": bool(args.draft),
            "draft_model": str(args.draft.resolve()) if args.draft else None,
            "window": args.draft_window if args.draft else None,
            "lookup_disabled_to_measure_dspark_only": bool(args.draft),
            "per_request_offers": draft_requests,
            "requests_without_offers": [name for name, data in draft_requests.items() if not data["offered_any"]],
        },
        "checks": {
            "baseline_session_caches_disabled": True,
            "candidate_disabled_source": candidate_disabled_source,
            "candidate_disabled_matches_reference": True,
            "a_seed_output_parity": True,
            "a_followup_cold_output_parity": True,
            "a_b_a_reported_reused_prefix": results["disk"]["A_followup_after_B"]["reused_prefix"],
            "clean_restart_output_parity": True,
            "clean_restart_reported_reused_prefix": results["disk"]["restart_A"]["reused_prefix"],
            "active_only_clean_restart_output_parity": (
                results["active_clean_restart"]["restart_A_followup"]["generated_tokens"]
                == cold["A_followup_cold_after_B"]["generated_tokens"]
                if args.check_active_restart
                else None
            ),
            "active_only_restart_reported_reused_prefix": (
                results["active_clean_restart"]["restart_A_followup"]["reused_prefix"]
                if args.check_active_restart
                else None
            ),
            "disk_cache_persisted_files": len(disk_files),
        },
        "requests": results,
        "logs": {
            name: {"stdout": str(out / f"{name}.stdout.log"), "stderr": str(out / f"{name}.stderr.log")}
            for name in log_names
        },
    }
    receipt_path = out / "receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": True,
                "receipt": str(receipt_path),
                "checks": receipt["checks"],
                "timings": {
                    "cold_A2_ttft_seconds": cold["A_followup_cold_after_B"]["ttft_seconds"],
                    "cached_A2_ttft_seconds": results["disk"]["A_followup_after_B"]["ttft_seconds"],
                    "cold_A3_ttft_seconds": cold["A_restart_cold_after_B"]["ttft_seconds"],
                    "restart_A3_ttft_seconds": results["disk"]["restart_A"]["ttft_seconds"],
                    "active_only_cold_A2_ttft_seconds": (
                        cold["A_followup_cold_after_B"]["ttft_seconds"] if args.check_active_restart else None
                    ),
                    "active_only_restart_A2_ttft_seconds": (
                        results["active_clean_restart"]["restart_A_followup"]["ttft_seconds"]
                        if args.check_active_restart
                        else None
                    ),
                },
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    try:
        return run()
    except FixtureError as exc:
        print(f"session_cache_e2e: FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
