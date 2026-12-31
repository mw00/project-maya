#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Alternating --bench --compare speed parity gate harness for Maya-Core cutover (H42a).

Runs counterbalanced ABBA (default) or ABAB alternating benchmark rounds comparing
legacy vs maya-core across all 6 launch models and workload cells to cancel thermal
drift bias, and enforces strict per-cell speed parity (core_tps / legacy_tps >= 1.00
by default). An aggregate average can NEVER mask a single regressed cell.

Supported modes:
  - --selftest           Run built-in deterministic self-tests and exit 0 on pass.
  - --dry-run            Run deterministic simulated ABBA rounds across selected cells.
  - --input-json FILE    Replay recorded cell/round measurements through the parity gate.
  - --config FILE        Execute live alternating subprocess commands per cell.

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Canonical 6 launch models in Maya-Core cutover scope.
LAUNCH_MODELS: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "nemochonk",
    "glm53",
    "ds4",
    "hy4",
)
LAUNCH_MODEL_SET = frozenset(LAUNCH_MODELS)

OUT_OF_SCOPE_MODELS = frozenset((
    "mm3",
    "ling",
    "qwen38",
    "glm53-744b",
    "ik2-small",
))

_MODEL_ALIASES: Dict[str, str] = {
    "qwen4moe": "qwen4moe",
    "qwen4": "qwen4moe",
    "qwen4exp": "qwen4moe",
    "ik2": "ik2",
    "ik2-mini": "ik2",
    "inkling2": "ik2",
    "inkling2-mini": "ik2",
    "nemochonk": "nemochonk",
    "nc": "nemochonk",
    "mistral5": "nemochonk",
    "mistral-5-nano": "nemochonk",
    "glm53": "glm53",
    "glm": "glm53",
    "glm53-flash": "glm53",
    "glm-5.3-flash": "glm53",
    "ds4": "ds4",
    "deepseek": "ds4",
    "deepseek4": "ds4",
    "deepseek41": "ds4",
    "hy4": "hy4",
    "hy4-flash": "hy4",
    "hy4.1": "hy4",
    "hy4.1-flash": "hy4",
}

DEFAULT_MIN_RATIO: float = 1.00
DEFAULT_ROUNDS: int = 2
VALID_PATTERNS: Tuple[str, ...] = ("abba", "abab")

# Cold environment isolating benchmark rounds from persistent caches and profiles.
COLD_BENCH_ENV: Dict[str, str] = {
    "MAYA_PROFILE_RESET": "1",
    "MAYA_Q4_SLOT_KEEP": "0",
    "MAYA_Q4_NO_REUSE": "1",
    "MAYA_DS4_SLOT_KEEP": "0",
    "MAYA_GLM_SLOT_KEEP": "0",
    "MAYA_GLM_SLOTS": "0",
    "MAYA_GLM_NO_REUSE": "1",
    "MAYA_HY4_SLOT_KEEP": "0",
}


def normalize_launch_model(model_id: str) -> str:
    """Resolve a launch model alias and fail loudly on out-of-scope models."""
    key = (model_id or "").strip().lower()
    if key in OUT_OF_SCOPE_MODELS:
        raise ValueError(f"model {model_id!r} is out of 6-model launch cutover scope")
    canonical = _MODEL_ALIASES.get(key)
    if canonical is None or canonical not in LAUNCH_MODEL_SET:
        raise ValueError(
            f"unknown or out-of-scope model {model_id!r}; expected one of {list(LAUNCH_MODELS)}"
        )
    return canonical


@dataclass(frozen=True)
class WorkloadCell:
    """Definition of one benchmark workload cell."""

    cell_id: str
    kind: str  # "prefill", "decode", "parallel"
    prompt_tokens: int
    gen_tokens: int
    parallel: int = 1
    draft: bool = False
    metric: str = "decode_tps"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "kind": self.kind,
            "prompt_tokens": self.prompt_tokens,
            "gen_tokens": self.gen_tokens,
            "parallel": self.parallel,
            "draft": self.draft,
            "metric": self.metric,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkloadCell":
        kind = str(data.get("kind", "decode")).strip().lower()
        default_metric = "prefill_tps" if kind == "prefill" else "decode_tps"
        return cls(
            cell_id=str(data["cell_id"]),
            kind=kind,
            prompt_tokens=int(data.get("prompt_tokens", 512)),
            gen_tokens=int(data.get("gen_tokens", 128)),
            parallel=max(1, int(data.get("parallel", 1))),
            draft=bool(data.get("draft", False)),
            metric=str(data.get("metric", default_metric)),
        )


DEFAULT_WORKLOAD_CELLS: Tuple[WorkloadCell, ...] = (
    WorkloadCell("p512", "prefill", prompt_tokens=512, gen_tokens=1, parallel=1, draft=False, metric="prefill_tps"),
    WorkloadCell("p4096", "prefill", prompt_tokens=4096, gen_tokens=1, parallel=1, draft=False, metric="prefill_tps"),
    WorkloadCell("p32768", "prefill", prompt_tokens=32768, gen_tokens=1, parallel=1, draft=False, metric="prefill_tps"),
    WorkloadCell("tg128_draft_off", "decode", prompt_tokens=128, gen_tokens=128, parallel=1, draft=False, metric="decode_tps"),
    WorkloadCell("tg128_draft_on", "decode", prompt_tokens=128, gen_tokens=128, parallel=1, draft=True, metric="decode_tps"),
    WorkloadCell("par4", "parallel", prompt_tokens=256, gen_tokens=128, parallel=4, draft=False, metric="decode_tps"),
)

DEFAULT_CELL_MAP: Dict[str, WorkloadCell] = {c.cell_id: c for c in DEFAULT_WORKLOAD_CELLS}


@dataclass(frozen=True)
class RunMeasurement:
    """Single measurement produced by running one side ('legacy' or 'core')."""

    side: str  # "legacy" or "core"
    round_index: int
    tps: float
    tokens: Optional[Tuple[int, ...]] = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "side": self.side,
            "round_index": self.round_index,
            "tps": self.tps,
        }
        if self.tokens is not None:
            out["tokens"] = list(self.tokens)
        if self.extra:
            out["extra"] = dict(self.extra)
        return out


@dataclass(frozen=True)
class CellGateResult:
    """Strict per-cell speed parity verdict."""

    model: str
    cell_id: str
    kind: str
    metric: str
    parallel: int
    draft: bool
    pattern: str
    run_order: Tuple[str, ...]
    legacy_samples: Tuple[float, ...]
    core_samples: Tuple[float, ...]
    legacy_median_tps: float
    core_median_tps: float
    ratio: float
    min_ratio: float
    passed: bool
    tokens_match: Optional[bool]
    failures: Tuple[str, ...]

    @property
    def parity_pct(self) -> float:
        return self.ratio * 100.0 if math.isfinite(self.ratio) else 0.0

    @property
    def delta_pct(self) -> float:
        return (self.ratio - 1.0) * 100.0 if math.isfinite(self.ratio) else -100.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "cell_id": self.cell_id,
            "kind": self.kind,
            "metric": self.metric,
            "parallel": self.parallel,
            "draft": self.draft,
            "pattern": self.pattern,
            "run_order": list(self.run_order),
            "legacy_samples": list(self.legacy_samples),
            "core_samples": list(self.core_samples),
            "legacy_median_tps": round(self.legacy_median_tps, 4) if math.isfinite(self.legacy_median_tps) else None,
            "core_median_tps": round(self.core_median_tps, 4) if math.isfinite(self.core_median_tps) else None,
            "ratio": round(self.ratio, 6) if math.isfinite(self.ratio) else None,
            "parity_pct": round(self.parity_pct, 2),
            "delta_pct": round(self.delta_pct, 2),
            "min_ratio": self.min_ratio,
            "passed": self.passed,
            "tokens_match": self.tokens_match,
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class GateReport:
    """Complete parity gate report across all evaluated (model, cell) entries."""

    min_ratio: float
    pattern: str
    rounds: int
    models_evaluated: Tuple[str, ...]
    cells: Tuple[CellGateResult, ...]
    missing_models: Tuple[str, ...]
    passed: bool
    aggregate_mean_ratio: float
    aggregate_geomean_ratio: float
    min_cell_ratio: float
    aggregate_masked_regression: bool

    @property
    def failing_cells(self) -> Tuple[CellGateResult, ...]:
        return tuple(c for c in self.cells if not c.passed)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": 1,
            "gate": "cutover_bench_parity",
            "strict_per_cell": True,
            "min_ratio": self.min_ratio,
            "min_parity_pct": round(self.min_ratio * 100.0, 2),
            "pattern": self.pattern,
            "rounds": self.rounds,
            "passed": self.passed,
            "models_evaluated": list(self.models_evaluated),
            "missing_models": list(self.missing_models),
            "total_cells": len(self.cells),
            "passed_cells": sum(1 for c in self.cells if c.passed),
            "failed_cells": len(self.failing_cells),
            "min_cell_ratio": round(self.min_cell_ratio, 6) if math.isfinite(self.min_cell_ratio) else None,
            "min_cell_parity_pct": round(self.min_cell_ratio * 100.0, 2) if math.isfinite(self.min_cell_ratio) else 0.0,
            "aggregate_mean_ratio": round(self.aggregate_mean_ratio, 6) if math.isfinite(self.aggregate_mean_ratio) else None,
            "aggregate_mean_parity_pct": round(self.aggregate_mean_ratio * 100.0, 2) if math.isfinite(self.aggregate_mean_ratio) else 0.0,
            "aggregate_geomean_ratio": round(self.aggregate_geomean_ratio, 6) if math.isfinite(self.aggregate_geomean_ratio) else None,
            "aggregate_masked_regression": self.aggregate_masked_regression,
            "failing_cells": [c.to_dict() for c in self.failing_cells],
            "cells": [c.to_dict() for c in self.cells],
        }


# ---------------------------------------------------------------------------
# Alternating schedule generation
# ---------------------------------------------------------------------------


def round_sides(round_index: int, *, pattern: str = "abba") -> Tuple[str, str]:
    """Return the pair of sides for round_index under ABBA or ABAB alternation.

    ABBA (counterbalanced):
      round 0: ("legacy", "core")   [A, B]
      round 1: ("core", "legacy")   [B, A]
      round 2: ("legacy", "core")   [A, B]
      round 3: ("core", "legacy")   [B, A]
    ABAB (strict alternating):
      every round: ("legacy", "core") [A, B]
    """
    pat = pattern.strip().lower()
    if pat not in VALID_PATTERNS:
        raise ValueError(f"unsupported alternation pattern {pattern!r}; expected one of {VALID_PATTERNS}")
    if round_index < 0:
        raise ValueError("round_index must be >= 0")
    if pat == "abba":
        return ("legacy", "core") if (round_index % 2 == 0) else ("core", "legacy")
    return ("legacy", "core")


def build_alternating_schedule(rounds: int, *, pattern: str = "abba") -> List[Tuple[int, str]]:
    """Build the ordered list of (round_index, side) executions for one cell."""
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    schedule: List[Tuple[int, str]] = []
    for r in range(rounds):
        first, second = round_sides(r, pattern=pattern)
        schedule.append((r, first))
        schedule.append((r, second))
    return schedule


def is_valid_alternating_order(run_order: Sequence[str], *, pattern: str = "abba") -> bool:
    """Verify a recorded side sequence matches the expected ABBA or ABAB schedule."""
    if not run_order or len(run_order) % 2 != 0:
        return False
    expected = [side for _, side in build_alternating_schedule(len(run_order) // 2, pattern=pattern)]
    return list(run_order) == expected


# ---------------------------------------------------------------------------
# Strict per-cell evaluation
# ---------------------------------------------------------------------------


def _valid_positive_finite(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) > 0.0
    )


def evaluate_cell(
    model: str,
    cell: WorkloadCell,
    legacy_samples: Sequence[float],
    core_samples: Sequence[float],
    *,
    min_ratio: float = DEFAULT_MIN_RATIO,
    pattern: str = "abba",
    run_order: Sequence[str] = (),
    legacy_tokens: Optional[Sequence[int]] = None,
    core_tokens: Optional[Sequence[int]] = None,
) -> CellGateResult:
    """Evaluate strict speed parity for a single (model, cell) entry."""
    canonical_model = normalize_launch_model(model)
    if not _valid_positive_finite(min_ratio):
        raise ValueError(f"min_ratio must be a finite positive number, got {min_ratio!r}")

    failures: List[str] = []
    leg_vals = [float(x) for x in legacy_samples if _valid_positive_finite(x)]
    core_vals = [float(x) for x in core_samples if _valid_positive_finite(x)]

    if len(leg_vals) != len(legacy_samples) or not leg_vals:
        failures.append("missing or non-positive/non-finite legacy throughput samples")
    if len(core_vals) != len(core_samples) or not core_vals:
        failures.append("missing or non-positive/non-finite core throughput samples")
    if leg_vals and core_vals and len(leg_vals) != len(core_vals):
        failures.append(
            f"unbalanced alternating sample counts (legacy={len(leg_vals)}, core={len(core_vals)})"
        )

    if run_order and not is_valid_alternating_order(run_order, pattern=pattern):
        failures.append(f"run_order {list(run_order)} violates {pattern.upper()} alternation")

    leg_med = statistics.median(leg_vals) if leg_vals else 0.0
    core_med = statistics.median(core_vals) if core_vals else 0.0
    ratio = (core_med / leg_med) if (leg_med > 0.0 and core_med > 0.0) else 0.0

    if not failures and ratio < min_ratio:
        failures.append(
            f"speed parity regression: {core_med:.2f} / {leg_med:.2f} = {ratio * 100.0:.2f}% "
            f"< {min_ratio * 100.0:.2f}% required"
        )

    tokens_match: Optional[bool] = None
    if legacy_tokens is not None or core_tokens is not None:
        if legacy_tokens is None or core_tokens is None:
            tokens_match = False
            failures.append("incomplete greedy token sequences for exactness comparison")
        else:
            tokens_match = list(legacy_tokens) == list(core_tokens)
            if not tokens_match:
                mismatch_idx = next(
                    (i for i, (a, b) in enumerate(zip(legacy_tokens, core_tokens)) if a != b),
                    min(len(legacy_tokens), len(core_tokens)),
                )
                failures.append(
                    f"greedy token mismatch at index {mismatch_idx} "
                    f"(legacy_len={len(legacy_tokens)}, core_len={len(core_tokens)})"
                )

    return CellGateResult(
        model=canonical_model,
        cell_id=cell.cell_id,
        kind=cell.kind,
        metric=cell.metric,
        parallel=cell.parallel,
        draft=cell.draft,
        pattern=pattern,
        run_order=tuple(run_order),
        legacy_samples=tuple(leg_vals),
        core_samples=tuple(core_vals),
        legacy_median_tps=leg_med,
        core_median_tps=core_med,
        ratio=ratio,
        min_ratio=min_ratio,
        passed=(len(failures) == 0),
        tokens_match=tokens_match,
        failures=tuple(failures),
    )


def build_gate_report(
    results: Sequence[CellGateResult],
    *,
    min_ratio: float = DEFAULT_MIN_RATIO,
    pattern: str = "abba",
    rounds: int = DEFAULT_ROUNDS,
    require_all_models: bool = False,
) -> GateReport:
    """Aggregate CellGateResults with strict per-cell gating (zero averaging bypass)."""
    cells = tuple(results)
    models_seen = tuple(dict.fromkeys(c.model for c in cells))
    missing = tuple(m for m in LAUNCH_MODELS if m not in models_seen) if require_all_models else ()

    valid_ratios = [c.ratio for c in cells if math.isfinite(c.ratio) and c.ratio > 0.0]
    if valid_ratios:
        mean_ratio = sum(valid_ratios) / len(valid_ratios)
        geomean_ratio = math.exp(sum(math.log(r) for r in valid_ratios) / len(valid_ratios))
        min_cell = min(c.ratio for c in cells)
    else:
        mean_ratio = 0.0
        geomean_ratio = 0.0
        min_cell = 0.0

    any_failed = any(not c.passed for c in cells)
    gate_passed = bool(cells) and (not any_failed) and (not missing)
    masked = bool(cells) and (mean_ratio >= min_ratio) and any_failed

    return GateReport(
        min_ratio=min_ratio,
        pattern=pattern,
        rounds=rounds,
        models_evaluated=models_seen,
        cells=cells,
        missing_models=missing,
        passed=gate_passed,
        aggregate_mean_ratio=mean_ratio,
        aggregate_geomean_ratio=geomean_ratio,
        min_cell_ratio=min_cell,
        aggregate_masked_regression=masked,
    )


# ---------------------------------------------------------------------------
# Subprocess output parsing & execution
# ---------------------------------------------------------------------------

_PREFILL_RE = re.compile(r"(?:prefill|prompt)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s|t/s)?", re.I)
_DECODE_RE = re.compile(r"(?:decode|gen(?:eration)?)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s|t/s)?", re.I)
_GENERIC_TPS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s)", re.I)
_DONE_RE = re.compile(
    r"^DONE(?:\s+\d+)?\s+(\d+)\s+(\d+)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+\S+",
    re.M,
)


def parse_bench_output(stdout: str, *, metric: str = "decode_tps") -> Tuple[float, Optional[Tuple[int, ...]]]:
    """Parse throughput (tok/s) and optional token list from JSON, DONE, or text output."""
    text = (stdout or "").strip()
    if not text:
        raise ValueError("benchmark command produced empty stdout")

    # 1. JSON payload on full stdout or last JSON line.
    for candidate in (text, *reversed(text.splitlines())):
        s = candidate.strip()
        if not s.startswith("{"):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, Mapping):
            tokens = obj.get("tokens")
            tok_tuple = tuple(int(t) for t in tokens) if isinstance(tokens, list) else None
            for key in (metric, "tps", "tok_s", "decode_tps", "prefill_tps"):
                if key in obj and _valid_positive_finite(obj[key]):
                    return float(obj[key]), tok_tuple

    # 2. maya-core stdio DONE line: DONE [rid] produced prompt prompt_ms decode_ms finish ...
    m_done = _DONE_RE.search(text)
    if m_done:
        produced = int(m_done.group(1))
        prompt = int(m_done.group(2))
        prompt_ms = float(m_done.group(3))
        decode_ms = float(m_done.group(4))
        if metric == "prefill_tps" and prompt_ms > 0.0 and prompt > 0:
            return prompt / prompt_ms * 1000.0, None
        if decode_ms > 0.0 and produced > 0:
            return produced / decode_ms * 1000.0, None

    # 3. Human-readable text lines ("prefill: 1812.4 tok/s", "decode: 74.2 tok/s").
    if metric == "prefill_tps":
        m_pre = _PREFILL_RE.search(text)
        if m_pre:
            return float(m_pre.group(1)), None
    else:
        m_dec = _DECODE_RE.search(text)
        if m_dec:
            return float(m_dec.group(1)), None

    m_any = _GENERIC_TPS_RE.search(text)
    if m_any:
        return float(m_any.group(1)), None

    raise ValueError(f"could not parse {metric} from benchmark output: {text[:200]!r}")


CommandRunner = Callable[[Sequence[str], Mapping[str, str]], Tuple[int, str, str]]


def _default_subprocess_runner(cmd: Sequence[str], env: Mapping[str, str]) -> Tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd),
        env=dict(env),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return int(proc.returncode), proc.stdout, proc.stderr


def _expand_cmd_template(
    template: Sequence[str],
    *,
    model: str,
    side: str,
    cell: WorkloadCell,
    round_index: int,
    profile_path: Path,
    extra_vars: Mapping[str, str],
) -> List[str]:
    fmt_vars = {
        "model": model,
        "side": side,
        "cell_id": cell.cell_id,
        "kind": cell.kind,
        "prompt_tokens": str(cell.prompt_tokens),
        "gen_tokens": str(cell.gen_tokens),
        "parallel": str(cell.parallel),
        "draft": "on" if cell.draft else "off",
        "draft_flag": "1" if cell.draft else "0",
        "round": str(round_index),
        "profile": str(profile_path),
        "python": sys.executable,
    }
    fmt_vars.update(extra_vars)
    return [str(tok).format(**fmt_vars) for tok in template]


def run_alternating_cell(
    model: str,
    cell: WorkloadCell,
    *,
    legacy_cmd: Sequence[str],
    core_cmd: Sequence[str],
    rounds: int = DEFAULT_ROUNDS,
    pattern: str = "abba",
    min_ratio: float = DEFAULT_MIN_RATIO,
    runner: Optional[CommandRunner] = None,
    extra_env: Optional[Mapping[str, str]] = None,
    template_vars: Optional[Mapping[str, str]] = None,
) -> CellGateResult:
    """Execute one (model, cell) using alternating ABBA/ABAB subprocess rounds."""
    canonical_model = normalize_launch_model(model)
    exec_fn = runner or _default_subprocess_runner
    schedule = build_alternating_schedule(rounds, pattern=pattern)

    legacy_samples: List[float] = []
    core_samples: List[float] = []
    run_order: List[str] = []
    legacy_tokens: Optional[Tuple[int, ...]] = None
    core_tokens: Optional[Tuple[int, ...]] = None
    t_vars = dict(template_vars or {})

    with tempfile.TemporaryDirectory(prefix=f"maya-gate-{canonical_model}-{cell.cell_id}-") as tmp:
        tmp_dir = Path(tmp)
        for step_idx, (round_idx, side) in enumerate(schedule):
            run_order.append(side)
            profile_path = tmp_dir / f"step{step_idx:02d}_r{round_idx}_{side}.profile"
            cmd_tmpl = legacy_cmd if side == "legacy" else core_cmd
            cmd = _expand_cmd_template(
                cmd_tmpl,
                model=canonical_model,
                side=side,
                cell=cell,
                round_index=round_idx,
                profile_path=profile_path,
                extra_vars=t_vars,
            )
            env = dict(os.environ)
            env.update(COLD_BENCH_ENV)
            env["MAYA_BENCH_SIDE"] = side
            env["MAYA_BENCH_MODEL"] = canonical_model
            env["MAYA_BENCH_CELL"] = cell.cell_id
            env["MAYA_BENCH_ROUND"] = str(round_idx)
            if extra_env:
                env.update(extra_env)

            rc, stdout, stderr = exec_fn(cmd, env)
            if rc != 0:
                raise RuntimeError(
                    f"benchmark failed for {canonical_model}/{cell.cell_id} "
                    f"(round {round_idx}, side={side}, rc={rc}): {stderr.strip()[:240]}"
                )
            tps, toks = parse_bench_output(stdout, metric=cell.metric)
            if side == "legacy":
                legacy_samples.append(tps)
                if legacy_tokens is None and toks is not None:
                    legacy_tokens = toks
            else:
                core_samples.append(tps)
                if core_tokens is None and toks is not None:
                    core_tokens = toks

    return evaluate_cell(
        canonical_model,
        cell,
        legacy_samples,
        core_samples,
        min_ratio=min_ratio,
        pattern=pattern,
        run_order=run_order,
        legacy_tokens=legacy_tokens,
        core_tokens=core_tokens,
    )


# ---------------------------------------------------------------------------
# Replay (--input-json) and deterministic simulation (--dry-run)
# ---------------------------------------------------------------------------


def evaluate_input_payload(
    payload: Mapping[str, Any],
    *,
    min_ratio: float = DEFAULT_MIN_RATIO,
    default_pattern: str = "abba",
    default_rounds: int = DEFAULT_ROUNDS,
    require_all_models: bool = False,
) -> GateReport:
    """Evaluate a JSON payload containing recorded per-cell measurements."""
    pattern = str(payload.get("pattern", default_pattern)).strip().lower()
    rounds = int(payload.get("rounds", default_rounds))
    raw_cells = payload.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        raise ValueError("input JSON must contain a non-empty 'cells' list")

    results: List[CellGateResult] = []
    for entry in raw_cells:
        if not isinstance(entry, Mapping):
            raise ValueError("each entry in 'cells' must be a JSON object")
        model = str(entry["model"])
        cell_id = str(entry["cell_id"])
        if cell_id in DEFAULT_CELL_MAP and "kind" not in entry:
            cell = DEFAULT_CELL_MAP[cell_id]
        else:
            cell = WorkloadCell.from_dict(entry)

        if "legacy_samples" in entry or "core_samples" in entry:
            leg_samples = list(entry.get("legacy_samples") or [])
            core_samples = list(entry.get("core_samples") or [])
        else:
            leg_tps = entry.get("legacy_tps")
            core_tps = entry.get("core_tps")
            leg_samples = [leg_tps] if leg_tps is not None else []
            core_samples = [core_tps] if core_tps is not None else []

        run_order = list(entry.get("run_order") or [])
        legacy_tokens = entry.get("legacy_tokens")
        core_tokens = entry.get("core_tokens")
        cell_pattern = str(entry.get("pattern", pattern)).strip().lower()

        results.append(
            evaluate_cell(
                model,
                cell,
                leg_samples,
                core_samples,
                min_ratio=min_ratio,
                pattern=cell_pattern,
                run_order=run_order,
                legacy_tokens=legacy_tokens,
                core_tokens=core_tokens,
            )
        )

    return build_gate_report(
        results,
        min_ratio=min_ratio,
        pattern=pattern,
        rounds=rounds,
        require_all_models=require_all_models,
    )


def run_live_config(
    config: Mapping[str, Any],
    *,
    min_ratio: float = DEFAULT_MIN_RATIO,
    rounds: Optional[int] = None,
    pattern: Optional[str] = None,
    selected_models: Optional[Sequence[str]] = None,
    selected_cells: Optional[Sequence[str]] = None,
    require_all_models: bool = False,
    runner: Optional[CommandRunner] = None,
) -> GateReport:
    """Execute live alternating benchmark rounds described in a JSON config."""
    eff_rounds = int(rounds if rounds is not None else config.get("rounds", DEFAULT_ROUNDS))
    eff_pattern = str(pattern if pattern is not None else config.get("pattern", "abba")).strip().lower()

    raw_cells = config.get("cells")
    if raw_cells is not None:
        cells = [
            DEFAULT_CELL_MAP[c] if isinstance(c, str) and c in DEFAULT_CELL_MAP else WorkloadCell.from_dict(c)
            for c in raw_cells
        ]
    else:
        cells = list(DEFAULT_WORKLOAD_CELLS)

    if selected_cells:
        wanted = set(selected_cells)
        cells = [c for c in cells if c.cell_id in wanted]
        if not cells:
            raise ValueError(f"no workload cells matched filter: {sorted(wanted)}")

    raw_models = config.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError("config must define a non-empty 'models' list")

    model_filter = {normalize_launch_model(m) for m in selected_models} if selected_models else None
    results: List[CellGateResult] = []

    for m_entry in raw_models:
        if not isinstance(m_entry, Mapping):
            raise ValueError("each item in config['models'] must be an object")
        mid = normalize_launch_model(str(m_entry["model"]))
        if model_filter is not None and mid not in model_filter:
            continue

        legacy_cmd = m_entry.get("legacy_cmd")
        core_cmd = m_entry.get("core_cmd")
        if not legacy_cmd or not core_cmd:
            # Build default --bench --compare style invocation if model_config/bins are provided.
            model_cfg = str(m_entry.get("model_config", ""))
            maya_py = str(m_entry.get("maya_py", "maya.py"))
            core_bin = str(m_entry.get("core_bin", "maya-core"))
            legacy_bin = str(m_entry.get("legacy_bin", f"maya-{mid}"))
            if not legacy_cmd:
                legacy_cmd = [
                    "{python}",
                    maya_py,
                    "--bench",
                    "--engine",
                    "legacy",
                    "--config",
                    model_cfg,
                    "--cell",
                    "{cell_id}",
                ]
            if not core_cmd:
                core_cmd = [
                    "{python}",
                    maya_py,
                    "--bench",
                    "--compare",
                    legacy_bin,
                    "--engine",
                    "core",
                    "--core-bin",
                    core_bin,
                    "--config",
                    model_cfg,
                    "--cell",
                    "{cell_id}",
                ]

        t_vars = {str(k): str(v) for k, v in (m_entry.get("vars") or {}).items()}
        for k in ("model_path", "model_config", "core_bin", "legacy_bin"):
            if k in m_entry and k not in t_vars:
                t_vars[k] = str(m_entry[k])

        extra_env = {str(k): str(v) for k, v in (m_entry.get("env") or {}).items()}

        for cell in cells:
            res = run_alternating_cell(
                mid,
                cell,
                legacy_cmd=legacy_cmd,
                core_cmd=core_cmd,
                rounds=eff_rounds,
                pattern=eff_pattern,
                min_ratio=min_ratio,
                runner=runner,
                extra_env=extra_env,
                template_vars=t_vars,
            )
            results.append(res)

    return build_gate_report(
        results,
        min_ratio=min_ratio,
        pattern=eff_pattern,
        rounds=eff_rounds,
        require_all_models=require_all_models,
    )


def run_dry_run(
    *,
    models: Sequence[str] = LAUNCH_MODELS,
    cell_ids: Optional[Sequence[str]] = None,
    rounds: int = DEFAULT_ROUNDS,
    pattern: str = "abba",
    min_ratio: float = DEFAULT_MIN_RATIO,
    inject_regression: Optional[Tuple[str, str, float]] = None,
    require_all_models: bool = False,
) -> GateReport:
    """Run deterministic simulated alternating rounds without spawning real binaries.

    Simulates a small linear thermal drift across steps within each cell to prove
    ABBA counterbalancing cancels drift cleanly.
    """
    canon_models = [normalize_launch_model(m) for m in models]
    if cell_ids:
        cells = []
        for cid in cell_ids:
            if cid not in DEFAULT_CELL_MAP:
                raise ValueError(f"unknown cell_id {cid!r}; expected one of {list(DEFAULT_CELL_MAP)}")
            cells.append(DEFAULT_CELL_MAP[cid])
    else:
        cells = list(DEFAULT_WORKLOAD_CELLS)

    base_tps_by_kind = {
        "prefill": 1800.0,
        "decode": 72.0,
        "parallel": 210.0,
    }
    model_scale = {
        "qwen4moe": 1.15,
        "ik2": 1.05,
        "nemochonk": 0.92,
        "glm53": 1.00,
        "ds4": 0.88,
        "hy4": 1.10,
    }

    schedule = build_alternating_schedule(rounds, pattern=pattern)
    results: List[CellGateResult] = []
    for mid in canon_models:
        for cell in cells:
            base = base_tps_by_kind[cell.kind] * model_scale[mid]
            if cell.draft:
                base *= 1.35
            target_ratio = 1.04
            if inject_regression and inject_regression[0] == mid and inject_regression[1] == cell.cell_id:
                target_ratio = float(inject_regression[2])

            leg_samples: List[float] = []
            core_samples: List[float] = []
            run_order: List[str] = []
            for step_idx, (_, side) in enumerate(schedule):
                run_order.append(side)
                # Deterministic -0.3% thermal drift per consecutive step
                drift = 1.0 - 0.003 * step_idx
                if side == "legacy":
                    leg_samples.append(round(base * drift, 4))
                else:
                    core_samples.append(round(base * target_ratio * drift, 4))

            results.append(
                evaluate_cell(
                    mid,
                    cell,
                    leg_samples,
                    core_samples,
                    min_ratio=min_ratio,
                    pattern=pattern,
                    run_order=run_order,
                    legacy_tokens=(101, 202, 303, 404),
                    core_tokens=(101, 202, 303, 404),
                )
            )

    return build_gate_report(
        results,
        min_ratio=min_ratio,
        pattern=pattern,
        rounds=rounds,
        require_all_models=require_all_models,
    )


# ---------------------------------------------------------------------------
# Report formatting (JSON & Markdown)
# ---------------------------------------------------------------------------


def format_json_report(report: GateReport) -> str:
    """Serialize GateReport to stable indented JSON."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=False) + "\n"


def format_markdown_report(report: GateReport) -> str:
    """Render a clear Markdown report highlighting any failing cell."""
    verdict = "PASS" if report.passed else "FAIL"
    lines: List[str] = [
        "# Maya-Core Cutover Alternating Bench Parity Gate",
        "",
        f"- Verdict: **{verdict}**",
        f"- Per-Cell Threshold: `>= {report.min_ratio * 100.0:.2f}%` (strict per-cell, no aggregate masking)",
        f"- Schedule: `{report.pattern.upper()}` x {report.rounds} round(s)",
        f"- Models Evaluated ({len(report.models_evaluated)}): {', '.join(f'`{m}`' for m in report.models_evaluated)}",
        f"- Cells Passed: `{sum(1 for c in report.cells if c.passed)}/{len(report.cells)}`",
        f"- Min Cell Parity: `{report.min_cell_ratio * 100.0:.2f}%`",
        f"- Aggregate Mean Parity (informational only): `{report.aggregate_mean_ratio * 100.0:.2f}%`",
        f"- Aggregate Geomean Parity (informational only): `{report.aggregate_geomean_ratio * 100.0:.2f}%`",
    ]
    if report.missing_models:
        lines.append(
            f"- Missing Required Launch Models: {', '.join(f'`{m}`' for m in report.missing_models)}"
        )

    failing = report.failing_cells
    if failing:
        lines.extend(["", "## Failing Cells", ""])
        if report.aggregate_masked_regression:
            lines.append(
                f"NOTE: Aggregate mean parity ({report.aggregate_mean_ratio * 100.0:.2f}%) "
                f"is >= {report.min_ratio * 100.0:.2f}%, but gate FAILED because "
                f"{len(failing)} cell(s) regressed below threshold."
            )
            lines.append("")
        for c in failing:
            reason = "; ".join(c.failures)
            lines.append(
                f"- `{c.model}` / `{c.cell_id}`: legacy={c.legacy_median_tps:.2f} tok/s, "
                f"core={c.core_median_tps:.2f} tok/s, parity={c.parity_pct:.2f}% ({c.delta_pct:+.2f}%) - {reason}"
            )

    lines.extend(
        [
            "",
            "## Per-Cell Results",
            "",
            "| Model | Cell | Kind | Parallel | Draft | Order | Legacy Med (tok/s) | Core Med (tok/s) | Parity | Delta | Status |",
            "|---|---|---|---:|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for c in report.cells:
        order_short = ",".join("A" if s == "legacy" else "B" for s in c.run_order) or "-"
        status = "PASS" if c.passed else "FAIL"
        lines.append(
            f"| `{c.model}` | `{c.cell_id}` | {c.kind} | {c.parallel} | {'on' if c.draft else 'off'} "
            f"| `{order_short}` | {c.legacy_median_tps:.2f} | {c.core_median_tps:.2f} "
            f"| {c.parity_pct:.2f}% | {c.delta_pct:+.2f}% | **{status}** |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Built-in self-test (--selftest)
# ---------------------------------------------------------------------------


def run_selftest() -> int:
    """Run deterministic self-tests verifying alternation, strict per-cell gating, and reporting."""
    # 1. Verify ABBA and ABAB alternation schedules.
    abba = build_alternating_schedule(2, pattern="abba")
    assert abba == [(0, "legacy"), (0, "core"), (1, "core"), (1, "legacy")], f"bad ABBA: {abba}"
    abab = build_alternating_schedule(2, pattern="abab")
    assert abab == [(0, "legacy"), (0, "core"), (1, "legacy"), (1, "core")], f"bad ABAB: {abab}"

    # 2. Verify all 6 launch models pass clean dry-run.
    rep_ok = run_dry_run(models=LAUNCH_MODELS, rounds=2, pattern="abba", require_all_models=True)
    assert rep_ok.passed, f"expected clean dry-run pass, got failures: {rep_ok.failing_cells}"
    assert len(rep_ok.models_evaluated) == 6
    assert len(rep_ok.cells) == 6 * len(DEFAULT_WORKLOAD_CELLS)

    # 3. Verify strict per-cell failure when aggregate mean > 115% but ONE cell is 98.5%.
    masked_payload = {
        "pattern": "abba",
        "rounds": 2,
        "cells": [
            {
                "model": "qwen4moe",
                "cell_id": "p512",
                "legacy_samples": [1000.0, 1000.0],
                "core_samples": [1200.0, 1200.0],
                "run_order": ["legacy", "core", "core", "legacy"],
            },
            {
                "model": "ik2",
                "cell_id": "p4096",
                "legacy_samples": [1000.0, 1000.0],
                "core_samples": [1180.0, 1180.0],
                "run_order": ["legacy", "core", "core", "legacy"],
            },
            {
                "model": "nemochonk",
                "cell_id": "tg128_draft_off",
                "legacy_samples": [100.0, 100.0],
                "core_samples": [118.0, 118.0],
                "run_order": ["legacy", "core", "core", "legacy"],
            },
            {
                "model": "glm53",
                "cell_id": "tg128_draft_on",
                "legacy_samples": [100.0, 100.0],
                "core_samples": [120.0, 120.0],
                "run_order": ["legacy", "core", "core", "legacy"],
            },
            {
                "model": "ds4",
                "cell_id": "par4",
                "legacy_samples": [200.0, 200.0],
                "core_samples": [238.0, 238.0],
                "run_order": ["legacy", "core", "core", "legacy"],
            },
            {
                "model": "hy4",
                "cell_id": "p32768",
                "legacy_samples": [1000.0, 1000.0],
                "core_samples": [985.0, 985.0],
                "run_order": ["legacy", "core", "core", "legacy"],
            },
        ],
    }
    rep_fail = evaluate_input_payload(masked_payload, min_ratio=1.00)
    assert rep_fail.aggregate_mean_ratio > 1.15, f"expected mean > 1.15, got {rep_fail.aggregate_mean_ratio}"
    assert not rep_fail.passed, "gate MUST FAIL when any single cell is 98.5%"
    assert rep_fail.aggregate_masked_regression
    assert len(rep_fail.failing_cells) == 1
    assert rep_fail.failing_cells[0].model == "hy4"
    assert rep_fail.failing_cells[0].cell_id == "p32768"

    md = format_markdown_report(rep_fail)
    js = json.loads(format_json_report(rep_fail))
    assert "hy4" in md and "p32768" in md and "FAIL" in md
    assert js["passed"] is False and js["failed_cells"] == 1
    assert js["failing_cells"][0]["model"] == "hy4"

    # 4. Verify out-of-scope model is rejected loudly.
    try:
        normalize_launch_model("mm3")
    except ValueError:
        pass
    else:
        raise AssertionError("out-of-scope model 'mm3' must raise ValueError")

    print("cutover_bench_gate selftest: PASS (ABBA/ABAB, 6 launch models, strict per-cell gate, JSON+MD)")
    return 0


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Alternating --bench --compare speed parity gate harness (strict per-cell >= 100.0%)."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="Run built-in deterministic self-tests")
    mode.add_argument("--dry-run", action="store_true", help="Run simulated alternating rounds across cells")
    mode.add_argument("--input-json", type=Path, help="Replay recorded cell measurements from a JSON file")
    mode.add_argument("--config", type=Path, help="Live benchmark configuration JSON")

    ap.add_argument(
        "--min-ratio",
        type=float,
        default=DEFAULT_MIN_RATIO,
        help="Strict minimum per-cell core/legacy speed ratio (default: 1.00 = 100.0%%)",
    )
    ap.add_argument(
        "--rounds",
        type=int,
        default=DEFAULT_ROUNDS,
        help="Number of alternating rounds per cell (default: 2 -> ABBA 4 runs)",
    )
    ap.add_argument(
        "--pattern",
        choices=VALID_PATTERNS,
        default="abba",
        help="Alternation schedule per cell: abba (counterbalanced) or abab (default: abba)",
    )
    ap.add_argument(
        "--models",
        default="",
        help="Comma-separated subset of launch models (default: all 6)",
    )
    ap.add_argument(
        "--cells",
        default="",
        help="Comma-separated subset of cell IDs (default: all canonical cells)",
    )
    ap.add_argument(
        "--require-all-models",
        action="store_true",
        help="Fail gate unless all 6 launch models are present in the report",
    )
    ap.add_argument("--json-out", type=Path, help="Write JSON report to this path")
    ap.add_argument("--md-out", type=Path, help="Write Markdown report to this path")
    ap.add_argument("--json", action="store_true", dest="print_json", help="Print JSON report to stdout")
    return ap


def _split_csv(raw: str) -> List[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.selftest:
        return run_selftest()

    selected_models = _split_csv(args.models) if args.models else None
    selected_cells = _split_csv(args.cells) if args.cells else None

    try:
        if args.input_json is not None:
            payload = json.loads(args.input_json.read_text(encoding="utf-8"))
            report = evaluate_input_payload(
                payload,
                min_ratio=args.min_ratio,
                default_pattern=args.pattern,
                default_rounds=args.rounds,
                require_all_models=args.require_all_models,
            )
        elif args.config is not None:
            cfg = json.loads(args.config.read_text(encoding="utf-8"))
            report = run_live_config(
                cfg,
                min_ratio=args.min_ratio,
                rounds=args.rounds,
                pattern=args.pattern,
                selected_models=selected_models,
                selected_cells=selected_cells,
                require_all_models=args.require_all_models,
            )
        elif args.dry_run:
            report = run_dry_run(
                models=selected_models or LAUNCH_MODELS,
                cell_ids=selected_cells,
                rounds=args.rounds,
                pattern=args.pattern,
                min_ratio=args.min_ratio,
                require_all_models=args.require_all_models,
            )
        else:
            parser.print_help(sys.stderr)
            return 2
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"cutover_bench_gate: error: {exc}", file=sys.stderr)
        return 2

    json_text = format_json_report(report)
    md_text = format_markdown_report(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text, encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    if args.print_json:
        print(json_text, end="")
    else:
        print(md_text, end="")

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
