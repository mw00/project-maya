#!/usr/bin/env python3
"""maya-core vs v1.2.38 NVIDIA A/B benchmark & parity comparison harness.

Runs maya-core (--engine core) against shipping v1.2.38 legacy binaries across
the 6 in-scope models (qwen4moe, ik2, nemochonk, glm53, ds4, hy4) with:
  - Isolated/reset expert profile per run (never reuses stale warm profiles).
  - Fixed prompt token IDs and deterministic greedy decoding (--temp 0 --seed 0).
  - Prefill tok/s, decode tok/s, peak VRAM (MiB), greedy token match, and logit
    cosine similarity reporting.
  - Structured JSON + Markdown comparison output.
  - Non-zero exit on any greedy token mismatch, low cosine similarity, or
    throughput regression exceeding the configured threshold.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

IN_SCOPE_MODELS: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "nemochonk",
    "glm53",
    "ds4",
    "hy4",
)

DEFAULT_PROMPT_IDS: Tuple[int, ...] = (1, 15496, 11, 995, 0, 262, 1115, 318)


@dataclass
class RunMetrics:
    engine: str
    model: str
    prefill_tps: float
    decode_tps: float
    vram_mib: float
    tokens: List[int] = field(default_factory=list)
    logits: Optional[List[float]] = None
    profile_isolated: bool = True
    command: List[str] = field(default_factory=list)
    returncode: int = 0


@dataclass
class PairReport:
    model: str
    core: RunMetrics
    legacy: RunMetrics
    greedy_match: bool
    first_mismatch_idx: Optional[int]
    logit_cosine: Optional[float]
    prefill_ratio: float
    decode_ratio: float
    vram_delta_mib: float
    passed: bool
    failures: List[str] = field(default_factory=list)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("logit vectors must be non-empty and equal length")
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def first_token_mismatch(a: Sequence[int], b: Sequence[int]) -> Optional[int]:
    n = min(len(a), len(b))
    for i in range(n):
        if int(a[i]) != int(b[i]):
            return i
    if len(a) != len(b):
        return n
    return None


def parse_engine_output(stdout: str, stderr: str = "") -> Dict[str, Any]:
    """Parse prefill tok/s, decode tok/s, VRAM MiB, token IDs, and optional logits."""
    text = stdout + "\n" + stderr
    # Support JSON line output if the engine emitted a summary object.
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if "prefill_tps" in obj or "decode_tps" in obj:
                    return {
                        "prefill_tps": float(obj.get("prefill_tps", 0.0)),
                        "decode_tps": float(obj.get("decode_tps", 0.0)),
                        "vram_mib": float(obj.get("vram_mib", 0.0)),
                        "tokens": [int(t) for t in obj.get("tokens", [])],
                        "logits": [float(v) for v in obj["logits"]] if obj.get("logits") is not None else None,
                    }
            except json.JSONDecodeError:
                pass

    def _find_float(patterns: Sequence[str]) -> float:
        for pat in patterns:
            m = re.search(pat, text, re.IGNORECASE)
            if m:
                return float(m.group(1))
        return 0.0

    prefill = _find_float((
        r"prefill[:\s=]+([0-9]+(?:\.[0-9]+)?)\s*tok/s",
        r"prompt\s+eval[^:]*:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
    ))
    decode = _find_float((
        r"decode[:\s=]+([0-9]+(?:\.[0-9]+)?)\s*tok/s",
        r"eval[^:]*:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
    ))
    vram = _find_float((
        r"vram[:\s=]+([0-9]+(?:\.[0-9]+)?)\s*MiB",
        r"peak\s+vram[:\s=]+([0-9]+(?:\.[0-9]+)?)\s*MB",
    ))
    tokens: List[int] = []
    m_tok = re.search(r"tokens[:\s=]+\[([0-9,\s]+)\]", text, re.IGNORECASE)
    if m_tok:
        tokens = [int(x.strip()) for x in m_tok.group(1).split(",") if x.strip()]
    logits: Optional[List[float]] = None
    m_log = re.search(r"logits[:\s=]+\[([0-9eE.+\-,\s]+)\]", text, re.IGNORECASE)
    if m_log:
        logits = [float(x.strip()) for x in m_log.group(1).split(",") if x.strip()]
    return {
        "prefill_tps": prefill,
        "decode_tps": decode,
        "vram_mib": vram,
        "tokens": tokens,
        "logits": logits,
    }


def build_engine_command(
    binary: str,
    model_path: str,
    *,
    prompt_ids: Sequence[int],
    max_tokens: int,
    profile_path: Path,
    extra_args: Sequence[str] = (),
) -> List[str]:
    ids_csv = ",".join(str(int(t)) for t in prompt_ids)
    cmd = [
        binary,
        "--model",
        model_path,
        "--prompt-ids",
        ids_csv,
        "--max-tokens",
        str(int(max_tokens)),
        "--temp",
        "0",
        "--seed",
        "0",
        "--profile",
        str(profile_path),
    ]
    cmd.extend(extra_args)
    return cmd


def run_isolated_engine(
    engine_label: str,
    model_name: str,
    binary: str,
    model_path: str,
    *,
    prompt_ids: Sequence[int],
    max_tokens: int,
    extra_args: Sequence[str] = (),
    runner: Optional[Callable[[Sequence[str], Mapping[str, str]], Tuple[int, str, str]]] = None,
) -> RunMetrics:
    """Run one engine binary with a freshly created, isolated expert profile."""
    with tempfile.TemporaryDirectory(prefix=f"maya_ab_{model_name}_{engine_label}_") as tmp:
        profile_path = Path(tmp) / "isolated-expert-profile.bin"
        if profile_path.exists():
            profile_path.unlink()
        cmd = build_engine_command(
            binary,
            model_path,
            prompt_ids=prompt_ids,
            max_tokens=max_tokens,
            profile_path=profile_path,
            extra_args=extra_args,
        )
        env = dict(os.environ)
        env["MAYA_EXPERT_PROFILE"] = str(profile_path)
        env["MAYA_PROFILE_RESET"] = "1"
        if runner is not None:
            rc, out, err = runner(cmd, env)
        else:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            rc, out, err = proc.returncode, proc.stdout, proc.stderr
        parsed = parse_engine_output(out, err)
        return RunMetrics(
            engine=engine_label,
            model=model_name,
            prefill_tps=parsed["prefill_tps"],
            decode_tps=parsed["decode_tps"],
            vram_mib=parsed["vram_mib"],
            tokens=parsed["tokens"],
            logits=parsed["logits"],
            profile_isolated=True,
            command=list(cmd),
            returncode=rc,
        )


def compare_pair(
    core: RunMetrics,
    legacy: RunMetrics,
    *,
    min_cosine: float = 0.999,
    max_regression_pct: float = 10.0,
) -> PairReport:
    failures: List[str] = []
    if core.returncode != 0:
        failures.append(f"core exited with rc={core.returncode}")
    if legacy.returncode != 0:
        failures.append(f"legacy exited with rc={legacy.returncode}")
    if not core.profile_isolated or not legacy.profile_isolated:
        failures.append("expert profile was not isolated/reset before A/B run")

    mismatch = first_token_mismatch(core.tokens, legacy.tokens)
    greedy_match = mismatch is None and len(core.tokens) > 0
    if not core.tokens or not legacy.tokens:
        failures.append("missing generated token sequence")
    elif mismatch is not None:
        failures.append(f"greedy token mismatch at index {mismatch}")

    cos: Optional[float] = None
    if core.logits is not None and legacy.logits is not None:
        cos = cosine_similarity(core.logits, legacy.logits)
        if cos < min_cosine:
            failures.append(f"logit cosine {cos:.6f} < {min_cosine:.6f}")

    prefill_ratio = (core.prefill_tps / legacy.prefill_tps) if legacy.prefill_tps > 0 else 1.0
    decode_ratio = (core.decode_tps / legacy.decode_tps) if legacy.decode_tps > 0 else 1.0
    min_ratio = 1.0 - (max_regression_pct / 100.0)
    if legacy.prefill_tps > 0 and prefill_ratio < min_ratio:
        failures.append(
            f"prefill regression {(1.0 - prefill_ratio) * 100.0:.2f}% > {max_regression_pct:.2f}%"
        )
    if legacy.decode_tps > 0 and decode_ratio < min_ratio:
        failures.append(
            f"decode regression {(1.0 - decode_ratio) * 100.0:.2f}% > {max_regression_pct:.2f}%"
        )

    return PairReport(
        model=core.model,
        core=core,
        legacy=legacy,
        greedy_match=greedy_match,
        first_mismatch_idx=mismatch,
        logit_cosine=cos,
        prefill_ratio=prefill_ratio,
        decode_ratio=decode_ratio,
        vram_delta_mib=core.vram_mib - legacy.vram_mib,
        passed=len(failures) == 0,
        failures=failures,
    )


def format_markdown(reports: Sequence[PairReport]) -> str:
    lines = [
        "| Model | Prefill Core (tok/s) | Prefill v1.2.38 | Ratio | Decode Core (tok/s) | Decode v1.2.38 | Ratio | VRAM Delta (MiB) | Greedy | Cosine | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|:---:|",
    ]
    for r in reports:
        cos_s = f"{r.logit_cosine:.6f}" if r.logit_cosine is not None else "n/a"
        greedy_s = "MATCH" if r.greedy_match else f"DIFF@{r.first_mismatch_idx}"
        status = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| `{r.model}` | {r.core.prefill_tps:.2f} | {r.legacy.prefill_tps:.2f} | {r.prefill_ratio:.3f}x "
            f"| {r.core.decode_tps:.2f} | {r.legacy.decode_tps:.2f} | {r.decode_ratio:.3f}x "
            f"| {r.vram_delta_mib:+.1f} | {greedy_s} | {cos_s} | {status} |"
        )
    return "\n".join(lines) + "\n"


def evaluate_suite(
    manifest: Mapping[str, Any],
    *,
    min_cosine: float = 0.999,
    max_regression_pct: float = 10.0,
    runner: Optional[Callable[[Sequence[str], Mapping[str, str]], Tuple[int, str, str]]] = None,
) -> Tuple[List[PairReport], bool]:
    reports: List[PairReport] = []
    prompt_ids = manifest.get("prompt_ids", list(DEFAULT_PROMPT_IDS))
    max_tokens = int(manifest.get("max_tokens", 64))
    for entry in manifest.get("models", []):
        model = str(entry["model"])
        if model not in IN_SCOPE_MODELS:
            raise ValueError(f"out-of-scope model '{model}'; allowed: {IN_SCOPE_MODELS}")
        if "core_metrics" in entry and "legacy_metrics" in entry:
            cm = entry["core_metrics"]
            lm = entry["legacy_metrics"]
            core = RunMetrics(
                engine="core",
                model=model,
                prefill_tps=float(cm["prefill_tps"]),
                decode_tps=float(cm["decode_tps"]),
                vram_mib=float(cm["vram_mib"]),
                tokens=[int(t) for t in cm.get("tokens", [])],
                logits=[float(v) for v in cm["logits"]] if cm.get("logits") is not None else None,
                profile_isolated=bool(cm.get("profile_isolated", True)),
                returncode=int(cm.get("returncode", 0)),
            )
            legacy = RunMetrics(
                engine="v1.2.38",
                model=model,
                prefill_tps=float(lm["prefill_tps"]),
                decode_tps=float(lm["decode_tps"]),
                vram_mib=float(lm["vram_mib"]),
                tokens=[int(t) for t in lm.get("tokens", [])],
                logits=[float(v) for v in lm["logits"]] if lm.get("logits") is not None else None,
                profile_isolated=bool(lm.get("profile_isolated", True)),
                returncode=int(lm.get("returncode", 0)),
            )
        else:
            core = run_isolated_engine(
                "core",
                model,
                str(entry["core_bin"]),
                str(entry["model_path"]),
                prompt_ids=prompt_ids,
                max_tokens=max_tokens,
                extra_args=entry.get("core_args", ()),
                runner=runner,
            )
            legacy = run_isolated_engine(
                "v1.2.38",
                model,
                str(entry["legacy_bin"]),
                str(entry["model_path"]),
                prompt_ids=prompt_ids,
                max_tokens=max_tokens,
                extra_args=entry.get("legacy_args", ()),
                runner=runner,
            )
        reports.append(
            compare_pair(
                core,
                legacy,
                min_cosine=min_cosine,
                max_regression_pct=max_regression_pct,
            )
        )
    all_ok = bool(reports) and all(r.passed for r in reports)
    return reports, all_ok


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="maya-core vs v1.2.38 NVIDIA A/B benchmark & parity gate")
    ap.add_argument("--config", required=True, help="JSON config describing models/binaries or pre-recorded A/B results")
    ap.add_argument("--min-cosine", type=float, default=0.999, help="Minimum logit cosine similarity (default: 0.999)")
    ap.add_argument("--max-regression-pct", type=float, default=10.0, help="Max allowed tok/s regression percent (default: 10)")
    ap.add_argument("--json-out", help="Optional path to write full JSON report")
    ap.add_argument("--md-out", help="Optional path to write Markdown table")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    reports, all_ok = evaluate_suite(
        cfg,
        min_cosine=args.min_cosine,
        max_regression_pct=args.max_regression_pct,
    )
    md = format_markdown(reports)
    payload = {
        "passed": all_ok,
        "min_cosine": args.min_cosine,
        "max_regression_pct": args.max_regression_pct,
        "reports": [asdict(r) for r in reports],
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    if not all_ok:
        for r in reports:
            if not r.passed:
                sys.stderr.write(f"FAIL {r.model}: {'; '.join(r.failures)}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
