#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/contract-gates.md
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
  - --ceiling-dry-run    Run deterministic 6-topology x 6-model ceiling and #2334 recall sweep.
  - --ceiling-live       Run live maya-core --serve ceiling, 128/128 parity, and #2334 recall harness.

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import argparse
import array
import collections
import errno
import hashlib
import json
import math
import os
import queue
import re
import select
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# Canonical 6 launch models in Maya-Core cutover scope.
LAUNCH_MODELS: Tuple[str, ...] = ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4")
LAUNCH_MODEL_SET = frozenset(LAUNCH_MODELS)

OUT_OF_SCOPE_MODELS = frozenset(("mm3", "ling", "qwen38", "glm53-744b", "ik2-small"))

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
        min_parity = self.min_ratio * 100.0
        if not math.isfinite(self.min_ratio) or not math.isfinite(min_parity):
            raise ValueError(f"non-finite min_ratio/min_parity_pct in GateReport: {self.min_ratio!r}")
        min_cell_pct = (
            round(self.min_cell_ratio * 100.0, 2)
            if (math.isfinite(self.min_cell_ratio) and math.isfinite(self.min_cell_ratio * 100.0))
            else 0.0
        )
        mean_pct = (
            round(self.aggregate_mean_ratio * 100.0, 2)
            if (math.isfinite(self.aggregate_mean_ratio) and math.isfinite(self.aggregate_mean_ratio * 100.0))
            else 0.0
        )
        return {
            "schema": 1,
            "gate": "cutover_bench_parity",
            "strict_per_cell": True,
            "min_ratio": self.min_ratio,
            "min_parity_pct": round(min_parity, 2),
            "pattern": self.pattern,
            "rounds": self.rounds,
            "passed": self.passed,
            "models_evaluated": list(self.models_evaluated),
            "missing_models": list(self.missing_models),
            "total_cells": len(self.cells),
            "passed_cells": sum(1 for c in self.cells if c.passed),
            "failed_cells": len(self.failing_cells),
            "min_cell_ratio": round(self.min_cell_ratio, 6) if math.isfinite(self.min_cell_ratio) else None,
            "min_cell_parity_pct": min_cell_pct,
            "aggregate_mean_ratio": round(self.aggregate_mean_ratio, 6) if math.isfinite(self.aggregate_mean_ratio) else None,
            "aggregate_mean_parity_pct": mean_pct,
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


def _validate_min_ratio(min_ratio: Any) -> float:
    """Validate min_ratio is finite, positive, and its derived percentage is finite."""
    if not _valid_positive_finite(min_ratio):
        raise ValueError(f"min_ratio must be a finite positive number, got {min_ratio!r}")
    val = float(min_ratio)
    if not math.isfinite(val * 100.0):
        raise ValueError(f"min_ratio {min_ratio!r} overflows derived percentage min_parity_pct")
    return val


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
    eff_min_ratio = _validate_min_ratio(min_ratio)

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
    raw_ratio = (core_med / leg_med) if (leg_med > 0.0 and core_med > 0.0) else 0.0
    if not math.isfinite(raw_ratio) or not math.isfinite(raw_ratio * 100.0):
        ratio = 0.0
        failures.append("non-finite throughput parity ratio")
    else:
        ratio = raw_ratio

    if not failures and ratio < eff_min_ratio:
        failures.append(
            f"speed parity regression: {core_med:.2f} / {leg_med:.2f} = {ratio * 100.0:.2f}% "
            f"< {eff_min_ratio * 100.0:.2f}% required"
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
        min_ratio=eff_min_ratio,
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
    eff_min_ratio = _validate_min_ratio(min_ratio)
    cells = tuple(results)
    models_seen = tuple(dict.fromkeys(c.model for c in cells))
    missing = tuple(m for m in LAUNCH_MODELS if m not in models_seen) if require_all_models else ()

    valid_ratios = [
        c.ratio for c in cells if math.isfinite(c.ratio) and c.ratio > 0.0 and math.isfinite(c.ratio * 100.0)
    ]
    agg_finite_ok = True
    if valid_ratios:
        try:
            raw_sum = math.fsum(valid_ratios)
        except OverflowError:
            raw_sum = float("inf")
        raw_mean = (raw_sum / len(valid_ratios)) if math.isfinite(raw_sum) else float("inf")
        if math.isfinite(raw_sum) and math.isfinite(raw_mean) and math.isfinite(raw_mean * 100.0):
            mean_ratio = raw_mean
        else:
            mean_ratio = 0.0
            agg_finite_ok = False
        try:
            raw_log_sum = math.fsum(math.log(r) for r in valid_ratios)
            raw_geo = math.exp(raw_log_sum / len(valid_ratios)) if math.isfinite(raw_log_sum) else float("inf")
        except (OverflowError, ValueError):
            raw_geo = float("inf")
        if math.isfinite(raw_geo) and math.isfinite(raw_geo * 100.0):
            geomean_ratio = raw_geo
        else:
            geomean_ratio = 0.0
            agg_finite_ok = False
        raw_min = min(c.ratio for c in cells)
        if math.isfinite(raw_min) and math.isfinite(raw_min * 100.0):
            min_cell = raw_min
        else:
            min_cell = 0.0
            agg_finite_ok = False
    else:
        mean_ratio = 0.0
        geomean_ratio = 0.0
        min_cell = 0.0

    any_failed = any(not c.passed for c in cells) or (not agg_finite_ok)
    gate_passed = bool(cells) and (not any_failed) and (not missing)
    masked = bool(cells) and agg_finite_ok and (mean_ratio >= eff_min_ratio) and any_failed

    return GateReport(
        min_ratio=eff_min_ratio,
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
    """Serialize GateReport to stable indented JSON (strict RFC 8259, no NaN/Infinity)."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=False, allow_nan=False) + "\n"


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
# v2 6-Topology Ceiling Benchmark, Verified --serve Protocol & #2334 Recall
# ---------------------------------------------------------------------------

DEFAULT_CEILING_TARGET_PCT: float = 80.0
DEFAULT_REPEATABLE_TOKENS: int = 128
DEFAULT_RECALL_2334_CONTEXT: int = 468000
DEFAULT_RECALL_2334_PROBES: int = 10
SERVE_CONTEXT_SPARE_POSITIONS: int = 8
RECALL_2334_MIN_HEADROOM: int = 12
DEFAULT_RECALL_ANSWER_TOKENS: int = 4
ENGINE_DEFAULT_MAX_CONTEXT: int = 32768
NATIVE_DSPARK_MAX_DRAFT_PER_STEP: int = 4
SPEC_MAX_WINDOW: int = 16
_REPO_ROOT = Path(__file__).resolve().parents[1]

# Verified against maya-core/q4_main.cpp parse_args() and maya-core/q4_kv_config.h.
VERIFIED_SERVE_FLAGS_BOOL = frozenset((
    "--serve",
    "--repeatable",
    "--require-mtp",
    "--ignore-cal",
    "--recalibrate",
    "--engram-ram",
    "--prefix-sharing",
))

VERIFIED_SERVE_FLAGS_VALUE = frozenset((
    "--model",
    "--gguf",
    "-m",
    "--backend",
    "--gpus",
    "--max-context",
    "--ctx",
    "--kv",
    "--k",
    "-k",
    "--v",
    "-v",
    "--kv-tail",
    "--kv-tail-tokens",
    "--kv-kvarn-iters",
    "--kv-streaming",
    "--kv-resident",
    "--kv-prefetch",
    "--kv-host-dma",
    "--kv-host-register",
    "--prompt-cache",
    "--profile",
    "--drafting",
    "--spec",
    "--spec-min-p",
    "--draft-floor",
    "--draft-ids",
    "--draft",
    "--draft-model",
    "--dflash-tree",
    "--mtp",
    "--dfly2",
    "--dspark",
    "--ple",
    "--mmproj",
    "--reserve-gb",
    "--layer-split",
    "--parallel",
    "--prefill-chunk",
    "--prefill",
    "--cpu-threads",
    "--threads",
    "--cal-file",
    "--eos",
    "--prefix-block-tokens",
    "--kv-cold-dir",
    "--kv-warm-cache-mib",
))

FORBIDDEN_SERVE_FLAGS = frozenset((
    "--port",
    "--tp",
    "--bench",
    "--host",
    "--api-key",
    "--n-gpu-layers",
    "-ngl",
    "--ctx-size",
    "--drafting-dspark",
))

VERIFIED_BACKEND_VALUES = frozenset(("cpu", "cuda", "hip", "sycl", "metal", "cuda+sycl"))
VERIFIED_DRAFTING_VALUES = frozenset(("auto", "on", "off", "mtp", "lookup", "mtp+lookup"))
VERIFIED_KV_VALUES = frozenset((
    "f16",
    "fp16",
    "f32",
    "q8",
    "int8",
    "q4_0",
    "q4",
    "nvfp4",
    "mla_fp4",
    "mlafp4",
    "rq4",
    "seal4",
    "k8v4",
    "kvarn2",
    "kvarn3",
    "kvarn4",
    "kvarn5",
    "kvarn6",
    "kvarn7",
    "kvarn8",
))

_GPU_LIST_RE = re.compile(r"\A[0-9]+(?:,[0-9]+)*\Z")
_NONNEG_INT_RE = re.compile(r"\A[0-9]+\Z")
_STRICT_INT_RE = re.compile(r"\A-?[0-9]+\Z")
_STRICT_FLOAT_RE = re.compile(r"\A[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")

# The 5 launch families that route through maya-core/src/exec/module_backend.cpp
# (which populates INFO gpus=... and leaves info_.vram empty so q4_serve emits 0 VRAM rows).
MODULE_BACKEND_MODELS = frozenset(("ik2", "nemochonk", "glm53", "ds4", "hy4"))

# Module families whose GPU KV store falls back to F16 when requested format is Q8
# (verified in maya-core/src/exec/gpu_model.cpp:8206, 10223, 13124).
MODULE_Q8_FALLBACK_F16_MODELS = frozenset(("ik2", "nemochonk", "glm53"))

# Architectures belonging strictly to out-of-scope variants (e.g. 78L glm-dsa = glm53-744b).
OUT_OF_SCOPE_ARCHS = frozenset((
    "glm-dsa",
    "glm53-744b",
    "mm3",
    "ling",
    "qwen38",
    "ik2-small",
    "inkling2-small",
))


@dataclass(frozen=True)
class DeviceSpec:
    """Hardware specifications of a single NVIDIA GPU device.

    Explicitly separates manufacturer spec-sheet memory bandwidth (vram_bw_gbps)
    from measured D2D calibration bandwidth (measured_d2d_bw_gbps / range).
    """

    name: str
    arch: str
    vram_gb: float
    vram_bw_gbps: float
    fp16_tflops: float
    pcie_bw_gbps: float = 31.5
    measured_d2d_bw_gbps: float = 0.0
    measured_d2d_bw_range_gbps: Tuple[float, float] = (0.0, 0.0)

    @property
    def effective_measured_d2d_bw_gbps(self) -> float:
        """Return measured D2D bandwidth if calibrated (> 0), else 0.0 (never silently substitute spec BW)."""
        if self.measured_d2d_bw_gbps is None or isinstance(self.measured_d2d_bw_gbps, bool):
            return 0.0
        val = float(self.measured_d2d_bw_gbps)
        return val if math.isfinite(val) and val > 0.0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "arch": self.arch,
            "vram_gb": self.vram_gb,
            "vram_bw_gbps": self.vram_bw_gbps,
            "spec_vram_bw_gbps": self.vram_bw_gbps,
            "fp16_tflops": self.fp16_tflops,
            "pcie_bw_gbps": self.pcie_bw_gbps,
        }
        if self.effective_measured_d2d_bw_gbps > 0.0:
            out["measured_d2d_bw_gbps"] = self.effective_measured_d2d_bw_gbps
            lo, hi = self.measured_d2d_bw_range_gbps
            if lo > 0.0 and hi > 0.0:
                out["measured_d2d_bw_range_gbps"] = [lo, hi]
        return out


RTX_3090_SPEC = DeviceSpec(
    name="RTX 3090",
    arch="sm_86",
    vram_gb=24.0,
    vram_bw_gbps=936.0,
    fp16_tflops=142.0,
    pcie_bw_gbps=31.5,
    measured_d2d_bw_gbps=835.0,
    measured_d2d_bw_range_gbps=(835.0, 835.0),
)

RTX_5060_TI_SPEC = DeviceSpec(
    name="RTX 5060 Ti",
    arch="sm_120",
    vram_gb=16.0,
    vram_bw_gbps=448.0,
    fp16_tflops=95.0,
    pcie_bw_gbps=31.5,
    measured_d2d_bw_gbps=388.0,
    measured_d2d_bw_range_gbps=(386.0, 390.0),
)


@dataclass(frozen=True)
class TopologySpec:
    """Definition of one NVIDIA hardware topology for ceiling benchmarking."""

    topology_id: str
    topology_group: int  # 1..6 canonical topology group
    label: str
    devices: Tuple[DeviceSpec, ...]
    default_gpus: Tuple[int, ...]
    interconnect: str
    comm_efficiency: float
    supports_recall_2334: bool = False
    heterogeneous: bool = False

    @property
    def gpu_count(self) -> int:
        return len(self.devices)

    @property
    def aggregate_vram_gb(self) -> float:
        try:
            return float(math.fsum(float(d.vram_gb) for d in self.devices))
        except OverflowError:
            return float("inf")

    @property
    def aggregate_bw_gbps(self) -> float:
        try:
            return float(math.fsum(float(d.vram_bw_gbps) for d in self.devices))
        except OverflowError:
            return float("inf")

    @property
    def aggregate_measured_bw_gbps(self) -> float:
        if not self.has_measured_calibration:
            return 0.0
        try:
            return float(math.fsum(d.effective_measured_d2d_bw_gbps for d in self.devices))
        except OverflowError:
            return float("inf")

    @property
    def aggregate_fp16_tflops(self) -> float:
        try:
            return float(math.fsum(float(d.fp16_tflops) for d in self.devices))
        except OverflowError:
            return float("inf")

    @property
    def has_measured_calibration(self) -> bool:
        return bool(self.devices) and all(d.effective_measured_d2d_bw_gbps > 0.0 for d in self.devices)

    @property
    def min_pcie_bw_gbps(self) -> float:
        return min(d.pcie_bw_gbps for d in self.devices)

    @property
    def gpus_arg(self) -> str:
        return ",".join(str(g) for g in self.default_gpus)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "topology_id": self.topology_id,
            "topology_group": self.topology_group,
            "label": self.label,
            "gpu_count": self.gpu_count,
            "default_gpus": list(self.default_gpus),
            "interconnect": self.interconnect,
            "comm_efficiency": self.comm_efficiency,
            "heterogeneous": self.heterogeneous,
            "supports_recall_2334": self.supports_recall_2334,
            "aggregate_vram_gb": round(self.aggregate_vram_gb, 2),
            "aggregate_bw_gbps": round(self.aggregate_bw_gbps, 2),
            "aggregate_spec_bw_gbps": round(self.aggregate_bw_gbps, 2),
            "measured_calibration_available": self.has_measured_calibration,
            "aggregate_fp16_tflops": round(self.aggregate_fp16_tflops, 2),
            "devices": [d.to_dict() for d in self.devices],
        }
        if self.has_measured_calibration:
            out["aggregate_measured_d2d_bw_gbps"] = round(self.aggregate_measured_bw_gbps, 2)
        else:
            out["aggregate_measured_d2d_bw_gbps"] = None
        return out


# All 6 canonical NVIDIA topologies (Group 4 covers both 4x and 8x RTX 5060 Ti).
NVIDIA_TOPOLOGIES: Dict[str, TopologySpec] = {
    "1x_rtx3090": TopologySpec(
        topology_id="1x_rtx3090",
        topology_group=1,
        label="1x RTX 3090 (sm_86, 24 GB, 936 GB/s)",
        devices=(RTX_3090_SPEC,),
        default_gpus=(0,),
        interconnect="single_gpu",
        comm_efficiency=1.00,
    ),
    "1x_rtx5060ti": TopologySpec(
        topology_id="1x_rtx5060ti",
        topology_group=2,
        label="1x RTX 5060 Ti (sm_120, 16 GB, 448 GB/s)",
        devices=(RTX_5060_TI_SPEC,),
        default_gpus=(0,),
        interconnect="single_gpu",
        comm_efficiency=1.00,
    ),
    "2x_rtx5060ti": TopologySpec(
        topology_id="2x_rtx5060ti",
        topology_group=3,
        label="2x RTX 5060 Ti (2x sm_120, 32 GB, 896 GB/s, #2334 468K recall)",
        devices=(RTX_5060_TI_SPEC, RTX_5060_TI_SPEC),
        default_gpus=(0, 1),
        interconnect="pcie_p2p_2gpu",
        comm_efficiency=0.92,
        supports_recall_2334=True,
    ),
    "4x_rtx5060ti": TopologySpec(
        topology_id="4x_rtx5060ti",
        topology_group=4,
        label="4x RTX 5060 Ti (4x sm_120, 64 GB, 1792 GB/s)",
        devices=(RTX_5060_TI_SPEC,) * 4,
        default_gpus=(0, 1, 2, 3),
        interconnect="pcie_p2p_4gpu",
        comm_efficiency=0.86,
    ),
    "8x_rtx5060ti": TopologySpec(
        topology_id="8x_rtx5060ti",
        topology_group=4,
        label="8x RTX 5060 Ti (8x sm_120, 128 GB, 3584 GB/s)",
        devices=(RTX_5060_TI_SPEC,) * 8,
        default_gpus=(0, 1, 2, 3, 4, 5, 6, 7),
        interconnect="pcie_p2p_8gpu",
        comm_efficiency=0.80,
    ),
    "hetero_1x3090_1x5060ti": TopologySpec(
        topology_id="hetero_1x3090_1x5060ti",
        topology_group=5,
        label="Heterogeneous 1x RTX 3090 + 1x RTX 5060 Ti (40 GB, 1384 GB/s)",
        devices=(RTX_3090_SPEC, RTX_5060_TI_SPEC),
        default_gpus=(0, 1),
        interconnect="hetero_bw_weighted_2gpu",
        comm_efficiency=0.88,
        heterogeneous=True,
    ),
    "9gpu_1x3090_8x5060ti": TopologySpec(
        topology_id="9gpu_1x3090_8x5060ti",
        topology_group=6,
        label="9-GPU 1+4+4 (1x RTX 3090 + 8x RTX 5060 Ti, 152 GB, 4520 GB/s)",
        devices=(RTX_3090_SPEC,) + (RTX_5060_TI_SPEC,) * 8,
        default_gpus=(0, 1, 2, 3, 4, 5, 6, 7, 8),
        interconnect="hetero_1_4_4_9gpu",
        comm_efficiency=0.78,
        heterogeneous=True,
    ),
}

CANONICAL_TOPOLOGY_IDS: Tuple[str, ...] = tuple(NVIDIA_TOPOLOGIES.keys())

_TOPOLOGY_ALIASES: Dict[str, str] = {
    "1x_rtx3090": "1x_rtx3090",
    "1x3090": "1x_rtx3090",
    "3090": "1x_rtx3090",
    "1x_rtx5060ti": "1x_rtx5060ti",
    "1x5060ti": "1x_rtx5060ti",
    "5060ti": "1x_rtx5060ti",
    "2x_rtx5060ti": "2x_rtx5060ti",
    "2x5060ti": "2x_rtx5060ti",
    "4x_rtx5060ti": "4x_rtx5060ti",
    "4x5060ti": "4x_rtx5060ti",
    "8x_rtx5060ti": "8x_rtx5060ti",
    "8x5060ti": "8x_rtx5060ti",
    "hetero_1x3090_1x5060ti": "hetero_1x3090_1x5060ti",
    "hetero": "hetero_1x3090_1x5060ti",
    "3090+5060ti": "hetero_1x3090_1x5060ti",
    "9gpu_1x3090_8x5060ti": "9gpu_1x3090_8x5060ti",
    "9gpu": "9gpu_1x3090_8x5060ti",
    "1+4+4": "9gpu_1x3090_8x5060ti",
}


def resolve_topology(topology_id: str) -> TopologySpec:
    """Resolve a canonical NVIDIA topology or alias."""
    key = (topology_id or "").strip().lower()
    canon = _TOPOLOGY_ALIASES.get(key)
    if canon is None or canon not in NVIDIA_TOPOLOGIES:
        raise ValueError(
            f"unknown NVIDIA topology {topology_id!r}; expected one of {list(CANONICAL_TOPOLOGY_IDS)}"
        )
    return NVIDIA_TOPOLOGIES[canon]


def _load_manifest_metadata(repo_root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load display names, GGUF architectures, and metadata from models/<id>/manifest.json."""
    root = repo_root or _REPO_ROOT
    models_dir = root / "models"
    out: Dict[str, Dict[str, Any]] = {}
    for mid in LAUNCH_MODELS:
        mpath = models_dir / mid / "manifest.json"
        if not mpath.is_file():
            continue
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            out[mid] = data
    return out


_MODEL_MANIFESTS: Dict[str, Dict[str, Any]] = _load_manifest_metadata()


def get_manifest_display_name(model_id: str, *, manifests: Optional[Mapping[str, Mapping[str, Any]]] = None) -> str:
    """Return the model's display name sourced from models/<id>/manifest.json."""
    canonical = normalize_launch_model(model_id)
    src = manifests if manifests is not None else _MODEL_MANIFESTS
    entry = src.get(canonical)
    if isinstance(entry, Mapping):
        variants = entry.get("variants")
        if canonical == "ik2" and isinstance(variants, list):
            for v in variants:
                if isinstance(v, Mapping) and str(v.get("id", "")).strip().lower() == "inkling2-mini":
                    v_name = str(v.get("display_name", "")).strip()
                    if v_name:
                        return v_name
        dname = str(entry.get("display_name", "")).strip()
        if dname:
            return dname
    return canonical


def _build_arch_to_model_map(manifests: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, str]:
    """Map in-scope GGUF architectures and engine_kind aliases to canonical launch model IDs.

    Excludes out-of-scope variant architectures (such as 78-layer 'glm-dsa' for glm53-744b).
    """
    mapping: Dict[str, str] = dict(_MODEL_ALIASES)
    src = manifests if manifests is not None else _MODEL_MANIFESTS
    for mid in LAUNCH_MODELS:
        entry = src.get(mid)
        if not isinstance(entry, Mapping):
            continue
        # Identify architectures that belong ONLY to out-of-scope variants in this manifest.
        in_scope_variant_archs: set[str] = set()
        oos_variant_archs: set[str] = set()
        variants = entry.get("variants")
        if isinstance(variants, list):
            for v in variants:
                if not isinstance(v, Mapping):
                    continue
                vid = str(v.get("id", "")).strip().lower()
                v_archs = [str(a).strip().lower() for a in (v.get("real_gguf_architectures") or []) if str(a).strip()]
                if vid in OUT_OF_SCOPE_MODELS or vid in OUT_OF_SCOPE_ARCHS:
                    oos_variant_archs.update(v_archs)
                else:
                    in_scope_variant_archs.update(v_archs)
        oos_only_archs = oos_variant_archs - in_scope_variant_archs
        for key in ("gguf_architecture", "hf_model_types"):
            vals = entry.get(key)
            if isinstance(vals, list):
                for raw in vals:
                    s = str(raw).strip().lower()
                    if s and s not in OUT_OF_SCOPE_MODELS and s not in OUT_OF_SCOPE_ARCHS and s not in oos_only_archs:
                        mapping[s] = mid
    # Always include verified in-scope GGUF architecture aliases even outside a full repo checkout.
    mapping.update(
        {
            "qwen4exp": "qwen4moe",
            "qwen4_moe": "qwen4moe",
            "inkling2": "ik2",
            "inkling2_loop": "ik2",
            "nemochonk": "nemochonk",
            "glm53": "glm53",
            "glm5-next": "glm53",
            "glm5next": "glm53",
            "deepseek4": "ds4",
            "deepseek41": "ds4",
            "hy4": "hy4",
            "hy4_flash": "hy4",
            "hy_v4_flash": "hy4",
        }
    )
    for bad in OUT_OF_SCOPE_ARCHS:
        mapping.pop(bad, None)
    return mapping


_ARCH_TO_LAUNCH_MODEL: Dict[str, str] = _build_arch_to_model_map()


def _get_manifest_launch_dimensions(
    model_id: str,
    *,
    manifests: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[int, int]:
    """Return expected release (layers, hidden_width) for every launch family from manifest + profile."""
    canonical = normalize_launch_model(model_id)
    base = MODEL_CEILING_PROFILES[canonical]
    exp_layers = int(base.n_layers)
    exp_hidden = int(base.n_hidden)
    src = manifests if manifests is not None else _MODEL_MANIFESTS
    entry = src.get(canonical)
    if isinstance(entry, Mapping):
        variants = entry.get("variants")
        if isinstance(variants, list):
            chosen: Optional[Mapping[str, Any]] = None
            for v in variants:
                if not isinstance(v, Mapping):
                    continue
                vid = str(v.get("id", "")).strip().lower()
                if vid in OUT_OF_SCOPE_MODELS or vid in OUT_OF_SCOPE_ARCHS:
                    continue
                chosen = v
                break
            if chosen is not None:
                v_layers = chosen.get("layers")
                v_embd = chosen.get("n_embd")
                if type(v_layers) is int and v_layers > 0:  # noqa: E721
                    exp_layers = int(v_layers)
                if type(v_embd) is int and v_embd > 0:  # noqa: E721
                    exp_hidden = int(v_embd)
    return exp_layers, exp_hidden


def effective_kv_info_format(
    kv_format: str,
    *,
    model_id: Optional[str] = None,
    repeatable: bool = False,
) -> str:
    """Map a requested --kv format to the engine's reported INFO kv= label.

    Mirrors:
      - maya-core/q4_kv_config.h & q4_main.cpp:1957-1966 (where --kv k8v4 expands to
        key=q8, value=q4_0 and passes mopt.kv_type="q8" to module_backend.cpp)
      - maya-core/src/exec/gpu_kv_store.cpp GpuStore::parse_format() and
        module_backend.cpp:1066 (info_.kv_type = GpuStore::format_name(kv_format()))
    """
    raw = (kv_format or "").strip().lower()
    # Strip optional ":tailN:fitM" suffix emitted by native q4_main/INFO.
    if ":" in raw:
        raw = raw.split(":", 1)[0]
    if raw == "q8/q4_0":
        raw = "k8v4"

    if model_id is not None:
        canon_mid = normalize_launch_model(model_id)
        if canon_mid in MODULE_BACKEND_MODELS:
            if raw in ("", "auto"):
                return "f32" if repeatable else "f16"
            if raw in ("f32", "fp32"):
                return "f32"
            if raw in ("f16", "fp16"):
                return "f16"
            if raw in ("q8", "q8_0", "int8", "i8", "k8v4"):
                # q4_main.cpp:1962 forwards key format q8 for k8v4; GpuStore::parse_format
                # maps "q8" -> MAYA_KV_Q8 -> INFO kv=q8 in BOTH fast and --repeatable modes.
                return "q8"
            if raw in ("fp8", "f8", "mla_fp8"):
                return "fp8"
            if raw in ("mla_fp4", "mlafp4", "nvfp4", "q4", "q4_0", "fp4", "rq4", "seal4"):
                return "mla_fp4"
            if len(raw) == 6 and raw.startswith("kvarn") and "2" <= raw[5] <= "8":
                return "mla_fp4" if raw[5] <= "4" else "fp8"
            if "/" in raw:
                k_part, v_part = raw.split("/", 1)
                if k_part.startswith("kvarn") and v_part.startswith("kvarn") and len(k_part) == 6 and "2" <= k_part[5] <= "8":
                    return "mla_fp4" if k_part[5] <= "4" else "fp8"
            raise ValueError(f"unsupported KV format {kv_format!r}")

    if raw in ("f32", "fp32"):
        return "f32"
    if raw in ("f16", "fp16"):
        return "f16"
    if raw in ("q8", "q8_0", "int8", "i8"):
        return "q8"
    if raw in ("fp8", "f8", "mla_fp8"):
        return "fp8"
    if raw in ("q4", "q4_0"):
        return "q4_0"
    if raw in ("nvfp4", "mla_fp4", "mlafp4", "fp4"):
        return "nvfp4"
    if raw in ("rq4", "seal4", "k8v4"):
        return raw
    if len(raw) == 6 and raw.startswith("kvarn") and "2" <= raw[5] <= "8":
        return raw
    if "/" in raw:
        k_part, v_part = raw.split("/", 1)
        if (
            len(k_part) == 6
            and k_part.startswith("kvarn")
            and "2" <= k_part[5] <= "8"
            and len(v_part) == 6
            and v_part.startswith("kvarn")
            and "2" <= v_part[5] <= "8"
        ):
            return f"{k_part}/{v_part}"
    raise ValueError(f"unsupported KV format {kv_format!r}")


def effective_kv_storage_format(
    kv_format: str,
    *,
    model_id: Optional[str] = None,
    repeatable: bool = False,
) -> str:
    """Map a requested --kv format to the physical GPU KV store format.

    Separates the engine's reported INFO kv= label from physical F16 storage fallback on
    ik2, nemochonk, and glm53 (gpu_model.cpp:8206, 10223, 13124: MAYA_KV_Q8 -> MAYA_KV_F16).
    """
    info_label = effective_kv_info_format(kv_format, model_id=model_id, repeatable=repeatable)
    if model_id is not None:
        canon_mid = normalize_launch_model(model_id)
        if canon_mid in MODULE_Q8_FALLBACK_F16_MODELS and info_label == "q8":
            return "f16"
    return info_label


def _parse_kv_tail_tokens(kv_format: str, *, model_id: Optional[str] = None) -> int:
    """Parse explicit :tailN suffix or default KVarN F16 tail (128 tokens) on native backend."""
    raw = (kv_format or "").strip().lower()
    if model_id is not None and normalize_launch_model(model_id) in MODULE_BACKEND_MODELS:
        return 0
    m = re.search(r":tail([0-9]+)", raw)
    if m:
        return int(m.group(1))
    base = raw.split(":", 1)[0]
    k_part = base.split("/", 1)[0]
    if len(k_part) == 6 and k_part.startswith("kvarn") and "2" <= k_part[5] <= "8":
        return 128
    return 0


def _format_effective_kv_with_tail(
    kv_format: str,
    *,
    model_id: Optional[str] = None,
    repeatable: bool = False,
) -> str:
    """Return canonical INFO kv label while preserving native :tailN suffixes (P1-03)."""
    base_info = effective_kv_info_format(kv_format, model_id=model_id, repeatable=repeatable)
    if model_id is not None and normalize_launch_model(model_id) in MODULE_BACKEND_MODELS:
        return base_info
    tail = _parse_kv_tail_tokens(kv_format, model_id=model_id)
    k_part = base_info.split("/", 1)[0]
    is_kvarn = len(k_part) == 6 and k_part.startswith("kvarn") and "2" <= k_part[5] <= "8"
    if tail > 0 or (is_kvarn and ":tail" in (kv_format or "").strip().lower()):
        return f"{base_info}:tail{tail}"
    return base_info


def _mean_kvarn_packed_and_tail(
    start_pos: int,
    end_pos: int,
    *,
    tail: int,
    is_kvarn: bool,
) -> Tuple[float, float]:
    """Exact O(1) mean of (packed_tokens, f16_tail_tokens) over inclusive 1-based positions [start_pos..end_pos].

    Mirrors q4_kv_config.h::tail_start(q): for 0-based query q = t - 1:
      - KVarN: sealed = (q // 128) * 128; packed = max(0, sealed - tail); f16 = t - packed.
      - Non-KVarN with explicit tail: packed = max(0, t - tail); f16 = min(t, tail).
    """
    lo = int(start_pos)
    hi = int(end_pos)
    if lo < 1 or hi < lo:
        raise ValueError(f"invalid position range [{lo}, {hi}]")
    count = hi - lo + 1
    total_attended = 0.5 * float(lo + hi) * float(count)

    if not is_kvarn:
        if tail <= 0:
            return total_attended / float(count), 0.0
        # f16(t) = min(t, tail)
        f16_mean = _mean_attended_positions(lo, hi, window=tail)
        mean_all = 0.5 * float(lo + hi)
        return max(0.0, mean_all - f16_mean), f16_mean

    # KVarN: q = t - 1 ranges [lo - 1 .. hi - 1]. For block b = q // 128, sealed = 128 * b.
    q_lo = lo - 1
    q_hi = hi - 1
    b_lo = q_lo // 128
    b_hi = q_hi // 128
    min_b = (tail + 127) // 128 if tail > 0 else 0  # smallest b with 128*b - tail > 0 (or == 0)

    def _sum_packed_block(b: int, n_in_block: int) -> float:
        p = max(0, 128 * b - tail)
        return float(p) * float(n_in_block)

    packed_sum = 0.0
    if b_lo == b_hi:
        packed_sum = _sum_packed_block(b_lo, count)
    else:
        # Partial first block [q_lo .. 128*(b_lo+1)-1]
        n_first = 128 * (b_lo + 1) - q_lo
        packed_sum += _sum_packed_block(b_lo, n_first)
        # Partial last block [128*b_hi .. q_hi]
        n_last = q_hi - 128 * b_hi + 1
        packed_sum += _sum_packed_block(b_hi, n_last)
        # Full middle blocks b in [b_lo + 1 .. b_hi - 1]
        mid_lo = max(b_lo + 1, min_b)
        mid_hi = b_hi - 1
        if mid_lo <= mid_hi:
            n_blocks = mid_hi - mid_lo + 1
            sum_b = 0.5 * float(mid_lo + mid_hi) * float(n_blocks)
            packed_sum += 128.0 * (128.0 * sum_b - float(tail) * float(n_blocks))

    packed_mean = packed_sum / float(count)
    f16_mean = (total_attended - packed_sum) / float(count)
    return packed_mean, f16_mean


def kv_bytes_per_element(kv_format: str) -> float:
    """Return KV cache bytes per element for a verified maya-core --kv format.

    Mirrors maya-core/include/maya/side_table.h (row_q8_0=34/32, row_mxfp8=33/32,
    row_nvfp4=9/16), gpu_kv_store.cpp, and q4_kv_config.h.
    """
    fmt = (kv_format or "").strip().lower()
    if ":" in fmt:
        fmt = fmt.split(":", 1)[0]
    if fmt == "q8/q4_0":
        fmt = "k8v4"
    if fmt in ("f32", "fp32"):
        return 4.0
    if fmt in ("f16", "fp16"):
        return 2.0
    if fmt in ("q8", "q8_0", "int8", "i8"):
        return 34.0 / 32.0
    if fmt in ("fp8", "f8", "mla_fp8"):
        # side_table.h row_mxfp8: 33 bytes per 32-value block (e.g. 576 elems -> 594 B).
        return 33.0 / 32.0
    if fmt in ("q4", "q4_0", "fp4", "nvfp4", "mla_fp4", "mlafp4", "rq4", "seal4"):
        return 18.0 / 32.0
    if fmt == "k8v4":
        return 26.0 / 32.0
    if "/" in fmt:
        k_part, v_part = fmt.split("/", 1)
        if (
            len(k_part) == 6
            and k_part.startswith("kvarn")
            and "2" <= k_part[5] <= "8"
            and len(v_part) == 6
            and v_part.startswith("kvarn")
            and "2" <= v_part[5] <= "8"
        ):
            kb = int(k_part[5])
            vb = int(v_part[5])
            return 0.5 * ((float(kb) / 8.0 + 0.0625) + (float(vb) / 8.0 + 0.0625))
    if len(fmt) == 6 and fmt.startswith("kvarn") and "2" <= fmt[5] <= "8":
        bits = int(fmt[5])
        return float(bits) / 8.0 + 0.0625
    raise ValueError(f"unsupported KV format {kv_format!r}")


def _mean_attended_positions(start_pos: int, end_pos: int, window: int = 0) -> float:
    """Exact per-position mean of attended KV tokens over inclusive positions [start_pos..end_pos].

    For causal attention with sliding window W > 0, position t attends to min(t, W) tokens.
    For example, prefill positions 1..1024 with W=512 yields exactly 384.25 (not min(512.5, 512)=512).
    """
    lo = int(start_pos)
    hi = int(end_pos)
    if lo < 1 or hi < lo:
        raise ValueError(f"invalid position range [{lo}, {hi}]")
    count = hi - lo + 1
    if window <= 0 or hi <= window:
        return 0.5 * float(lo + hi)
    if lo >= window:
        return float(window)
    # Split into [lo..window] (linear) and [window+1..hi] (clamped at window).
    n_lin = window - lo + 1
    sum_lin = 0.5 * float(n_lin) * float(lo + window)
    sum_clamp = float(hi - window) * float(window)
    return (sum_lin + sum_clamp) / float(count)


def _mean_compressed_positions(start_pos: int, end_pos: int, ratio: int) -> float:
    """Exact O(1) mean of floor(t / ratio) over inclusive 1-based positions t in [start_pos..end_pos].

    Mirrors DS4 compressed KV length clen = (pos0 + T) / ratio (gpu_model.cpp:18534, 18673).
    """
    lo = int(start_pos)
    hi = int(end_pos)
    r = int(ratio)
    if lo < 1 or hi < lo or r < 1:
        raise ValueError(f"invalid compressed position range [{lo}, {hi}] with ratio={r}")
    count = hi - lo + 1
    if r == 1:
        return 0.5 * float(lo + hi)

    def _sum_floor_prefix(n: int) -> int:
        # Sum_{t=1..n} floor(t / r): quotient q = n // r occurs (n % r + 1) times; 1..q-1 each occur r times.
        if n <= 0:
            return 0
        q, rem = divmod(n, r)
        return r * (q * (q - 1) // 2) + q * (rem + 1)

    total = _sum_floor_prefix(hi) - _sum_floor_prefix(lo - 1)
    return float(total) / float(count)


# Approximate bytes per weight parameter for GGUF general.file_type and filename quant tags.
_GGUF_FILE_TYPE_BPP: Dict[int, Tuple[str, float]] = {
    0: ("F32", 4.0),
    1: ("F16", 2.0),
    2: ("Q4_0", 0.5625),
    3: ("Q4_1", 0.625),
    7: ("Q8_0", 1.0625),
    8: ("Q5_0", 0.6875),
    9: ("Q5_1", 0.75),
    10: ("Q2_K", 0.35),
    11: ("Q3_K_S", 0.43),
    12: ("Q3_K_M", 0.49),
    13: ("Q3_K_L", 0.53),
    14: ("Q4_K_S", 0.56),
    15: ("Q4_K_M", 0.60),
    16: ("Q5_K_S", 0.69),
    17: ("Q5_K_M", 0.71),
    18: ("Q6_K", 0.82),
    19: ("IQ2_XXS", 0.26),
    20: ("IQ2_XS", 0.29),
    21: ("Q2_K_S", 0.33),
    22: ("IQ3_XS", 0.41),
    23: ("IQ3_XXS", 0.38),
    24: ("IQ1_S", 0.195),
    25: ("IQ4_NL", 0.5625),
    26: ("IQ3_S", 0.43),
    27: ("IQ3_M", 0.46),
    28: ("IQ2_S", 0.31),
    29: ("IQ2_M", 0.34),
    30: ("IQ4_XS", 0.53),
    31: ("IQ1_M", 0.22),
    32: ("BF16", 2.0),
    36: ("TQ1_0", 0.21),
    37: ("TQ2_0", 0.26),
    38: ("MXFP4_MOE", 0.53),
}

_QUANT_TAG_PATTERNS: Tuple[Tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"(?:^|[-_.])f32(?:$|[-_.])", re.I), "F32", 4.0),
    (re.compile(r"(?:^|[-_.])bf16(?:$|[-_.])", re.I), "BF16", 2.0),
    (re.compile(r"(?:^|[-_.])f16(?:$|[-_.])", re.I), "F16", 2.0),
    (re.compile(r"(?:^|[-_.])fp8(?:$|[-_.])", re.I), "FP8", 1.0),
    (re.compile(r"(?:^|[-_.])q8_0(?:$|[-_.])", re.I), "Q8_0", 1.0625),
    (re.compile(r"(?:^|[-_.])q6_k(?:$|[-_.])", re.I), "Q6_K", 0.82),
    (re.compile(r"(?:^|[-_.])q5_k_[sml](?:$|[-_.])", re.I), "Q5_K", 0.71),
    (re.compile(r"(?:^|[-_.])q5_[01](?:$|[-_.])", re.I), "Q5_0", 0.6875),
    (re.compile(r"(?:^|[-_.])q4_k_[sml](?:$|[-_.])", re.I), "Q4_K_M", 0.60),
    (re.compile(r"(?:^|[-_.])q4_k_xl(?:$|[-_.])", re.I), "Q4_K_XL", 0.64),
    (re.compile(r"(?:^|[-_.])q4_[01](?:$|[-_.])", re.I), "Q4_0", 0.5625),
    (re.compile(r"(?:^|[-_.])iq4_nl(?:$|[-_.])", re.I), "IQ4_NL", 0.5625),
    (re.compile(r"(?:^|[-_.])iq4_xs(?:$|[-_.])", re.I), "IQ4_XS", 0.53),
    (re.compile(r"(?:^|[-_.])mxfp4(?:_moe)?(?:$|[-_.])", re.I), "MXFP4", 0.53),
    (re.compile(r"(?:^|[-_.])iq3_[a-z]+(?:$|[-_.])", re.I), "IQ3", 0.43),
    (re.compile(r"(?:^|[-_.])q3_k_[sml](?:$|[-_.])", re.I), "Q3_K", 0.49),
    (re.compile(r"(?:^|[-_.])iq2_xxs(?:$|[-_.])", re.I), "IQ2_XXS", 0.26),
    (re.compile(r"(?:^|[-_.])iq2_[a-z]+(?:$|[-_.])", re.I), "IQ2", 0.31),
    (re.compile(r"(?:^|[-_.])q2_k(?:$|[-_.])", re.I), "Q2_K", 0.35),
    (re.compile(r"(?:^|[-_.])iq1_[sm](?:$|[-_.])", re.I), "IQ1_S", 0.20),
    (re.compile(r"(?:^|[-_.])exl3(?:$|[-_.])", re.I), "EXL3", 0.50),
    (re.compile(r"(?:^|[-_.])fitq(?:$|[-_.])", re.I), "FITQ", 0.55),
)


# Native GGUF parser limits matching maya-core/q4_gguf.cpp:75-77 and q4_exl3_load.cpp:629,704.
_GGUF_MAX_KV: int = 1 << 20
_GGUF_MAX_TENSORS: int = 1 << 20
_GGUF_MAX_STR: int = 1 << 30
_EXL3_CONFIG_MAX_BYTES: int = 4 << 20
_EXL3_INDEX_MAX_BYTES: int = 128 << 20


def _read_gguf_string(
    f: Any,
    *,
    limit: int = _GGUF_MAX_STR,
    file_size: Optional[int] = None,
    skip: bool = False,
) -> str:
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise ValueError("truncated GGUF string length")
    (slen,) = struct.unpack("<Q", raw_len)
    if slen > limit:
        raise ValueError(f"GGUF string too large: {slen} > {limit}")
    if file_size is not None:
        cur = f.tell()
        if cur + slen > file_size:
            raise ValueError(f"truncated GGUF string payload (need {slen} bytes at offset {cur}, file_size={file_size})")
    if skip:
        if slen > 0:
            f.seek(slen, os.SEEK_CUR)
        return ""
    raw = f.read(slen)
    if len(raw) != slen:
        raise ValueError("truncated GGUF string payload")
    return raw.decode("utf-8", errors="replace")


_GGUF_SCALAR_FMTS: Dict[int, Tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _read_gguf_scalar(
    f: Any,
    vtype: int,
    *,
    file_size: Optional[int] = None,
    skip: bool = False,
    key: str = "",
) -> Any:
    if vtype == 8:
        return _read_gguf_string(f, limit=_GGUF_MAX_STR, file_size=file_size, skip=skip)
    if vtype in _GGUF_SCALAR_FMTS:
        fmt, sz = _GGUF_SCALAR_FMTS[vtype]
        if skip:
            if file_size is not None and f.tell() + sz > file_size:
                raise ValueError("truncated GGUF scalar")
            f.seek(sz, os.SEEK_CUR)
            return None
        raw = f.read(sz)
        if len(raw) != sz:
            raise ValueError("truncated GGUF scalar")
        return struct.unpack(fmt, raw)[0]
    if vtype == 9:
        hdr = f.read(12)
        if len(hdr) != 12:
            raise ValueError("truncated GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type == 9:
            # Mirror maya-core/q4_gguf.cpp:557-559: nested arrays are rejected unconditionally.
            raise ValueError(f"nested GGUF arrays are not supported (key {key!r})")
        if elem_type in _GGUF_SCALAR_FMTS:
            fmt, sz = _GGUF_SCALAR_FMTS[elem_type]
            byte_len = sz * count
            if file_size is not None and f.tell() + byte_len > file_size:
                raise ValueError(f"truncated GGUF scalar array (count={count}, elem_size={sz})")
            if not skip and count > 65536:
                raise ValueError(
                    f"wanted GGUF numeric array for key {key!r} exceeds 65536 elements (count={count})"
                )
            if skip:
                f.seek(byte_len, os.SEEK_CUR)
                return None
            raw_arr = f.read(byte_len)
            if len(raw_arr) != byte_len:
                raise ValueError("truncated GGUF scalar array payload")
            return [struct.unpack_from(fmt, raw_arr, off)[0] for off in range(0, byte_len, sz)]
        if elem_type == 8:
            if file_size is not None and count > file_size:
                raise ValueError(f"implausible GGUF string array length for key {key!r} (count={count})")
            if not skip and count > 2048:
                raise ValueError(
                    f"wanted GGUF string array for key {key!r} exceeds 2048 elements (count={count})"
                )
            if skip:
                for _ in range(count):
                    _read_gguf_string(f, limit=_GGUF_MAX_STR, file_size=file_size, skip=True)
                return None
            return [_read_gguf_string(f, limit=_GGUF_MAX_STR, file_size=file_size, skip=False) for _ in range(count)]
        raise ValueError(f"unsupported GGUF array elem_type={elem_type} (key {key!r})")
    raise ValueError(f"unsupported GGUF value type {vtype} (key {key!r})")


_GGUF_TYPE_UINT16 = 2
_GGUF_MAX_DIMS = 4

# Exact ggml tensor layouts (block_elems, block_bytes) matching maya-core/q4_gguf.cpp:100-124.
_GGUF_TENSOR_TYPES: Dict[int, Tuple[int, int]] = {
    0: (1, 4),      # f32
    1: (1, 2),      # f16
    2: (32, 18),    # q4_0
    3: (32, 20),    # q4_1
    6: (32, 22),    # q5_0
    7: (32, 24),    # q5_1
    8: (32, 34),    # q8_0
    9: (32, 36),    # q8_1
    10: (256, 84),  # q2_K
    11: (256, 110), # q3_K
    12: (256, 144), # q4_K
    13: (256, 176), # q5_K
    14: (256, 210), # q6_K
    15: (256, 292), # q8_K
    16: (256, 66),  # iq2_xxs
    17: (256, 74),  # iq2_xs
    18: (256, 98),  # iq3_xxs
    19: (256, 50),  # iq1_s
    20: (32, 18),   # iq4_nl
    21: (256, 110), # iq3_s
    22: (256, 82),  # iq2_s
    23: (256, 136), # iq4_xs
    24: (1, 1),     # i8
    25: (1, 2),     # i16
    26: (1, 4),     # i32
    27: (1, 8),     # i64
    28: (1, 8),     # f64
    29: (256, 56),  # iq1_m
    30: (1, 2),     # bf16
    34: (256, 54),  # tq1_0
    35: (256, 66),  # tq2_0
    39: (32, 17),   # mxfp4
    40: (64, 36),   # nvfp4
    41: (128, 18),  # q1_0
    42: (64, 18),   # q2_0
    43: (1, 1),     # f8_e4m3
}
# Integer/scalar-only ggml types that are NOT valid projection weight matrices for NextN eh_proj.
_GGUF_NON_WEIGHT_TYPES = frozenset((24, 25, 26, 27, 28))


def _gguf_tensor_byte_size(dims: Tuple[int, ...], ttype: int) -> Optional[int]:
    """Compute exact byte size of a GGUF tensor matching q4_gguf.cpp, or None if type/shape invalid."""
    spec = _GGUF_TENSOR_TYPES.get(int(ttype))
    if spec is None or not dims:
        return None
    blk_elems, blk_bytes = spec
    ne0 = int(dims[0])
    if ne0 <= 0 or (ne0 % blk_elems) != 0:
        return None
    n_rows = 1
    for d in dims[1:]:
        if int(d) <= 0:
            return None
        n_rows *= int(d)
    return (ne0 // blk_elems) * blk_bytes * n_rows


def _read_gguf_header_core(
    gguf_path: Path,
    *,
    collect_tensor_names: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, int], Dict[str, Tuple[Tuple[int, ...], int, int]], int, int]:
    """Read GGUF header metadata (and optionally full tensor directory + data_start + file_size)."""
    if not gguf_path.is_file():
        raise ValueError(f"GGUF file does not exist: {gguf_path}")
    meta: Dict[str, Any] = {}
    types: Dict[str, int] = {}
    tensor_infos: Dict[str, Tuple[Tuple[int, ...], int, int]] = {}
    data_start = 0
    wanted_suffixes = (
        "general.alignment",
        "general.architecture",
        "general.file_type",
        "general.name",
        "maya.meta_prefix",
        "maya.layer_is_recurrent",
        "split.no",
        "split.count",
        ".block_count",
        ".nextn_predict_layers",
        ".embedding_length",
        ".context_length",
        ".rope.dimension_count",
        ".attention.head_count",
        ".attention.head_count_kv",
        ".attention.key_length",
        ".attention.kv_lora_rank",
        ".attention.sliding_window",
        ".attention.kv_source_layers",
        ".attention.compress_ratios",
        ".expert_count",
        ".expert_used_count",
        ".full_attention_interval",
    )
    try:
        file_size = gguf_path.stat().st_size
        with gguf_path.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{gguf_path.name}: missing GGUF magic header")
            hdr = f.read(20)
            if len(hdr) != 20:
                raise ValueError(f"{gguf_path.name}: truncated GGUF header")
            version, n_tensors, n_kv = struct.unpack("<IQQ", hdr)
            if version not in (2, 3):
                raise ValueError(f"{gguf_path.name}: unsupported GGUF version {version} (expected 2 or 3)")
            if n_tensors > _GGUF_MAX_TENSORS or n_kv > _GGUF_MAX_KV:
                raise ValueError(
                    f"{gguf_path.name}: implausible GGUF counts ({n_tensors} tensors, {n_kv} keys; "
                    f"limits {_GGUF_MAX_TENSORS}/{_GGUF_MAX_KV})"
                )
            seen_keys: set[str] = set()
            for _ in range(n_kv):
                key = _read_gguf_string(f, limit=_GGUF_MAX_STR, file_size=file_size, skip=False)
                raw_t = f.read(4)
                if len(raw_t) != 4:
                    raise ValueError(f"{gguf_path.name}: truncated GGUF value type for key {key!r}")
                (vtype,) = struct.unpack("<I", raw_t)
                want = any(key == s or key.endswith(s) for s in wanted_suffixes)
                val = _read_gguf_scalar(f, vtype, file_size=file_size, skip=(not want), key=key)
                # Mirror maya-core/q4_gguf.cpp:581-583: reject duplicate metadata keys unconditionally.
                if key in seen_keys:
                    raise ValueError(f"{gguf_path.name}: duplicate GGUF metadata key {key!r}")
                seen_keys.add(key)
                if want:
                    meta[key] = val
                    types[key] = int(vtype)

            if collect_tensor_names and n_tensors > 0:
                for _ in range(n_tensors):
                    tname = _read_gguf_string(f, limit=_GGUF_MAX_STR, file_size=file_size, skip=False)
                    raw_nd = f.read(4)
                    if len(raw_nd) != 4:
                        raise ValueError(f"{gguf_path.name}: truncated tensor dims for {tname!r}")
                    (n_dims,) = struct.unpack("<I", raw_nd)
                    if n_dims == 0 or n_dims > _GGUF_MAX_DIMS:
                        raise ValueError(f"{gguf_path.name}: tensor {tname!r} has invalid n_dims={n_dims}")
                    dims_bytes = f.read(n_dims * 8)
                    if len(dims_bytes) != n_dims * 8:
                        raise ValueError(f"{gguf_path.name}: truncated tensor shape for {tname!r}")
                    dims = struct.unpack(f"<{n_dims}q", dims_bytes)
                    if any(d < 0 for d in dims):
                        raise ValueError(f"{gguf_path.name}: tensor {tname!r} has negative dimension {dims}")
                    tail_bytes = f.read(12)  # u32 type + u64 offset
                    if len(tail_bytes) != 12:
                        raise ValueError(f"{gguf_path.name}: truncated tensor type/offset for {tname!r}")
                    ttype, toffset = struct.unpack("<IQ", tail_bytes)
                    if tname in tensor_infos:
                        raise ValueError(f"{gguf_path.name}: duplicate GGUF tensor {tname!r}")
                    tensor_infos[tname] = (tuple(int(d) for d in dims), int(ttype), int(toffset))
                raw_align = meta.get("general.alignment", 32)
                align = int(raw_align) if (type(raw_align) is int and raw_align > 0) else 32  # noqa: E721
                end_pos = f.tell()
                rem = end_pos % align
                data_start = end_pos if rem == 0 else (end_pos + (align - rem))
    except (OSError, struct.error) as exc:
        raise ValueError(f"{gguf_path.name}: failed to read complete GGUF header: {exc}") from exc
    return meta, types, tensor_infos, data_start, file_size


def read_gguf_metadata_typed(gguf_path: Path) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Read key architectural/quant/split metadata and GGUF value types from a GGUF header (fail-closed).

    Matches maya-core/q4_gguf.cpp:520-585 limits (version 2..3, n_kv <= 1,048,576, n_tensors <= 1,048,576,
    string length <= 1 GiB, rejects duplicate keys, rejects nested arrays, and fails explicitly if a
    wanted numeric array exceeds 65,536 elements).
    """
    meta, types, _, _, _ = _read_gguf_header_core(gguf_path, collect_tensor_names=False)
    return meta, types


def _gguf_files_contain_tensor(
    gguf_paths: Sequence[Path],
    target_name: str,
    *,
    expected_shape: Optional[Tuple[int, ...]] = None,
    require_valid_weight_and_eof: bool = False,
) -> bool:
    """Check whether any resolved GGUF shard header binds `target_name` (optionally verifying shape, type, and EOF)."""
    for p in gguf_paths:
        if not p.is_file() or not _is_gguf_binary_file(p):
            continue
        _, _, tinfos, data_start, file_size = _read_gguf_header_core(p, collect_tensor_names=True)
        if target_name not in tinfos:
            continue
        if not require_valid_weight_and_eof and expected_shape is None:
            return True
        dims, ttype, toffset = tinfos[target_name]
        if expected_shape is not None and dims != expected_shape:
            return False
        if require_valid_weight_and_eof:
            if ttype in _GGUF_NON_WEIGHT_TYPES:
                return False
            byte_size = _gguf_tensor_byte_size(dims, ttype)
            if byte_size is None or byte_size <= 0:
                return False
            if toffset < 0 or data_start + toffset + byte_size > file_size:
                return False
        return True
    return False


def read_gguf_metadata(gguf_path: Path) -> Dict[str, Any]:
    """Read key architectural/quant metadata from a GGUF header (pure stdlib)."""
    meta, _ = read_gguf_metadata_typed(gguf_path)
    return meta


def infer_quant_bytes_per_param(
    model_path: Optional[Path] = None,
    *,
    gguf_meta: Optional[Mapping[str, Any]] = None,
    quant_hint: Optional[str] = None,
) -> Tuple[str, float]:
    """Infer (quant_label, bytes_per_param) from GGUF metadata, quant hint, or filename."""
    if quant_hint:
        for pat, label, bpp in _QUANT_TAG_PATTERNS:
            if pat.search(quant_hint):
                return label, bpp
    if gguf_meta:
        ft = gguf_meta.get("general.file_type")
        if isinstance(ft, int) and ft in _GGUF_FILE_TYPE_BPP:
            return _GGUF_FILE_TYPE_BPP[ft]
    if model_path is not None:
        name = model_path.name
        for pat, label, bpp in _QUANT_TAG_PATTERNS:
            if pat.search(name):
                return label, bpp
    return "Q4_K_M", 0.60


_SHARD_PART_RE = re.compile(
    r"\A(?P<prefix>.+)-(?P<idx>[0-9]{5})-of-(?P<total>[0-9]{5})(?P<ext>\.(?:gguf|gguf_file|safetensors|fitq|bin))\Z",
    re.I,
)
_SIDECAR_FILE_RE = re.compile(
    r"(?:^|[-_.])(mmproj|dspark|dflash[0-9]*|dfly[0-9]*|drafter|draft|mtp|vision|vit|projector|ple|engram|tokenizer|vocab)(?:$|[-_.])",
    re.I,
)


def _classify_role_engine(path: Path) -> str:
    """Mirror maya-core/src/exec/inspect.cpp::classify_role()."""
    name = path.name.lower()
    if name.startswith("mmproj"):
        return "mmproj"
    if name.startswith("mtp-") or name == "mtp.gguf" or ".mtp." in name:
        return "mtp"
    if name.startswith("ple-") or name.startswith("no-ple-"):
        return "ple"
    if "engram" in name:
        return "engram"
    if (
        "drafter" in name
        or "draft" in name
        or name.startswith("dspark")
        or name.startswith("dflash")
        or name.startswith("dfly2")
    ):
        return "drafter"
    if name.endswith(".gguf") or name.endswith(".gguf_file") or name.endswith(".fitq"):
        return "model"
    return "other"


def _is_first_shard_name_engine(path: Path) -> bool:
    """Mirror maya-core/src/exec/inspect.cpp::is_first_shard_name()."""
    return "-00001-of-" in str(path)


def _is_gguf_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def _fitq_resolve_path_engine(path: Path) -> Optional[Path]:
    """Mirror maya-core/q4_fitq.cpp::fitq_resolve_path()."""
    if path.is_dir():
        found = sorted(p for p in path.iterdir() if p.is_file() and p.name.endswith(".fitq"))
        if not found:
            return None
        if len(found) > 1:
            raise ValueError(
                f"{path}: ambiguous FITQ folder: found {len(found)} *.fitq files (expected exactly one)"
            )
        return found[0]
    if path.is_file():
        if path.name.endswith(".fitq"):
            return path
        try:
            with path.open("rb") as f:
                if f.read(4) == b"FITQ":
                    return path
        except OSError:
            return None
    return None


def _is_ds4_exl3_config_engine(cfg: Mapping[str, Any]) -> bool:
    """Mirror maya-core/q4_exl3_load.cpp::is_ds4_exl3_config()."""
    qc = cfg.get("quantization_config")
    if not isinstance(qc, Mapping):
        return False
    if qc.get("quant_method") != "exl3":
        return False
    mt = cfg.get("model_type")
    if isinstance(mt, str) and mt in ("deepseek_v41", "deepseek_v41_text"):
        return True
    archs = cfg.get("architectures")
    if isinstance(archs, list):
        for a in archs:
            if isinstance(a, str) and "DeepseekV41" in a:
                return True
    return False


def _read_bounded_file_bytes(path: Path, max_bytes: int) -> Optional[bytes]:
    """Mirror maya-core/q4_exl3_load.cpp::read_file_bytes(path, out, max_bytes)."""
    try:
        with path.open("rb") as f:
            data = f.read(max_bytes + 1)
    except OSError:
        return None
    if len(data) > max_bytes:
        return None
    return data


def _exl3_safetensors_resolve_dir_engine(path: Path) -> Optional[Path]:
    """Mirror maya-core/q4_exl3_load.cpp::exl3_safetensors_resolve_dir() with 4 MiB JSON limit."""
    if path.is_dir():
        d = path
    elif path.is_file() and path.name in (
        "config.json",
        "model.safetensors.index.json",
        "model.safetensors",
        "exl3_k_map.json",
    ):
        d = path.parent
    else:
        return None
    cfg_p = d / "config.json"
    if not cfg_p.is_file():
        return None
    has_idx = (d / "model.safetensors.index.json").is_file()
    has_one = (d / "model.safetensors").is_file()
    if not has_idx and not has_one:
        return None
    raw_cfg = _read_bounded_file_bytes(cfg_p, _EXL3_CONFIG_MAX_BYTES)
    if raw_cfg is None:
        return None
    try:
        cfg = json.loads(raw_cfg.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(cfg, Mapping) or not _is_ds4_exl3_config_engine(cfg):
        return None
    return d


def _resolve_exl3_safetensors_files(exl3_dir: Path) -> List[Path]:
    """Resolve all safetensors shard files belonging to a validated EXL3 checkpoint directory."""
    idx_file = exl3_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        raw_idx = _read_bounded_file_bytes(idx_file, _EXL3_INDEX_MAX_BYTES)
        if raw_idx is None:
            raise ValueError(
                f"EXL3 safetensors index {idx_file} unreadable or exceeds {_EXL3_INDEX_MAX_BYTES} byte limit"
            )
        try:
            idx_data = json.loads(raw_idx.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"malformed EXL3 safetensors index {idx_file}: {exc}") from exc
        wmap = idx_data.get("weight_map") if isinstance(idx_data, Mapping) else None
        if not isinstance(wmap, Mapping) or not wmap:
            raise ValueError(f"EXL3 safetensors index {idx_file} has empty weight_map")
        shard_names = sorted({str(v) for v in wmap.values() if str(v).strip()})
        missing_sf = [name for name in shard_names if not (exl3_dir / name).is_file()]
        if missing_sf:
            raise ValueError(f"incomplete EXL3 safetensors shard set in {idx_file.name}: missing {missing_sf}")
        return [exl3_dir / name for name in shard_names]
    single = exl3_dir / "model.safetensors"
    if single.is_file():
        return [single]
    raise ValueError(f"EXL3 directory {exl3_dir} has no safetensors weights")


def _find_sibling_engram_shard_engine(first_path: Path, part_1based: int, n_split: int) -> Optional[Path]:
    """Mirror maya-core/q4_gguf.cpp:678-711 find_sibling_engram_shard()."""
    parent_dir = first_path.parent
    base = first_path.name
    engram_tail = f"-engram-{part_1based:05d}-of-{n_split:05d}.gguf"
    try:
        entries = sorted(p.name for p in parent_dir.iterdir() if p.is_file())
    except OSError:
        return None
    best = ""
    best_prefix = 0
    matches = 0
    for name in entries:
        if not name.endswith(engram_tail):
            continue
        matches += 1
        cp = 0
        lim = min(len(base), len(name))
        while cp < lim and base[cp] == name[cp]:
            cp += 1
        if not best or cp > best_prefix:
            best = name
            best_prefix = cp
    if not best or (matches > 1 and best_prefix == 0):
        return None
    return parent_dir / best


def _resolve_gguf_pointer_file(pointer_path: Path, base_dir: Path, *, allow_fallback: bool = False) -> Optional[Path]:
    """Resolve a `<dir>/.gguf_file` pointer matching maya-core/src/exec/inspect.cpp:184-212 (first line)."""
    try:
        with pointer_path.open("r", encoding="utf-8", errors="replace") as pf:
            first_line = pf.readline()
    except OSError as exc:
        if allow_fallback:
            return None
        raise ValueError(f"failed to read .gguf_file pointer {pointer_path}: {exc}") from exc
    target = first_line.strip(" \t\r\n")
    if not target:
        if allow_fallback:
            return None
        raise ValueError(f".gguf_file pointer {pointer_path} is empty")
    tp = Path(target)
    if not tp.is_absolute():
        tp = base_dir / tp
    if not tp.is_file():
        if allow_fallback:
            return None
        raise ValueError(f".gguf_file pointer {pointer_path} targets missing file {tp}")
    return tp


def _resolve_gguf_split_parts_engine(first_path: Path) -> Tuple[List[Path], Path]:
    """Validate and resolve GGUF split parts mirroring maya-core/q4_gguf.cpp:818-861,930-940.

    Enforces:
      - split.count and split.no MUST have GGUF value type u16 (vtype == 2)
      - Input file MUST be part 0 (split.no == 0) whenever split.count > 1 (load from part 1)
      - Exact numbered sibling naming `*-00001-of-NNNNN.gguf` / `.gguf_file`
      - Every sibling part i (1..n_split-1) MUST exist, have u16 split.no == i, and consistent split.count
    """
    meta, types = read_gguf_metadata_typed(first_path)
    n_split = 0
    if "split.count" in meta:
        if types.get("split.count") != _GGUF_TYPE_UINT16:
            raise ValueError(
                f"{first_path.name}: split.count has GGUF type {types.get('split.count')}, expected u16 (2)"
            )
        n_split = int(meta["split.count"])
    if "split.no" in meta:
        if types.get("split.no") != _GGUF_TYPE_UINT16:
            raise ValueError(
                f"{first_path.name}: split.no has GGUF type {types.get('split.no')}, expected u16 (2)"
            )
        if n_split <= 1 and int(meta["split.no"]) != 0:
            raise ValueError(
                f"{first_path.name} has split.no={meta['split.no']} (non-zero): load the model from part 1"
            )

    if n_split <= 1:
        # Also reject passing a non-first numbered shard file whose header claims no split.count
        # only if split.no > 0 (already checked above); single-part GGUF resolves to [first_path].
        return [first_path], first_path

    if "split.no" not in meta:
        raise ValueError(
            f"{first_path.name} says it is split in {n_split} parts, but has no split.no key"
        )
    idx0 = int(meta["split.no"])
    if idx0 != 0:
        raise ValueError(
            f"{first_path.name} is part {idx0 + 1} of {n_split} of a split model: load the model from part 1"
        )

    fname_str = str(first_path)
    tail_gguf = f"-{1:05d}-of-{n_split:05d}.gguf"
    tail_hub = f"-{1:05d}-of-{n_split:05d}.gguf_file"
    is_hub = fname_str.endswith(tail_hub)
    tail = tail_hub if is_hub else tail_gguf
    if not fname_str.endswith(tail):
        raise ValueError(
            f"{first_path.name} is part 1 of {n_split}, but its name does not end in {tail}, "
            "so its other parts cannot be found by name"
        )
    prefix = fname_str[: len(fname_str) - len(tail)]
    backbone: List[Path] = [first_path]
    for i in range(1, n_split):
        std_part = Path(f"{prefix}-{i + 1:05d}-of-{n_split:05d}.gguf")
        hub_part = Path(f"{prefix}-{i + 1:05d}-of-{n_split:05d}.gguf_file")
        chosen_part = hub_part if (is_hub and not std_part.is_file() and hub_part.is_file()) else std_part
        if not chosen_part.is_file():
            sib = _find_sibling_engram_shard_engine(first_path, i + 1, n_split)
            if sib is not None and sib.is_file():
                chosen_part = sib
        if not chosen_part.is_file():
            raise ValueError(
                f"incomplete GGUF split set for {first_path.name}: missing part {i + 1} of {n_split} "
                f"({chosen_part.name})"
            )
        p_meta, p_types = read_gguf_metadata_typed(chosen_part)
        if "split.no" not in p_meta:
            raise ValueError(f"{chosen_part.name}: a part of a split model must have the key split.no")
        if p_types.get("split.no") != _GGUF_TYPE_UINT16:
            raise ValueError(
                f"{chosen_part.name}: split.no has GGUF type {p_types.get('split.no')}, expected u16 (2)"
            )
        if int(p_meta["split.no"]) != i:
            raise ValueError(
                f"{chosen_part.name} says it is part {int(p_meta['split.no']) + 1}, expected part {i + 1}"
            )
        if "split.count" in p_meta:
            if p_types.get("split.count") != _GGUF_TYPE_UINT16:
                raise ValueError(
                    f"{chosen_part.name}: split.count has GGUF type {p_types.get('split.count')}, expected u16 (2)"
                )
            if int(p_meta["split.count"]) != n_split:
                raise ValueError(
                    f"{chosen_part.name}: inconsistent split.count={p_meta['split.count']} != {n_split}"
                )
        backbone.append(chosen_part)
    return backbone, first_path


def resolve_checkpoint_files(model_path: Path) -> Tuple[List[Path], Optional[Path]]:
    """Resolve checkpoint weight file(s) matching maya-core engine resolution order exactly.

    Mirrors maya-core/q4_main.cpp:1789-1794, maya-core/src/exec/inspect.cpp:169-235,
    maya-core/q4_fitq.cpp:1433-1479, maya-core/q4_exl3_load.cpp:602-635, and
    maya-core/q4_gguf.cpp:818-861,930-940:
      1. FITQ (.fitq file/magic or single *.fitq in directory; >1 *.fitq fails closed)
      2. EXL3 safetensors directory (validated DS4 EXL3 config.json + safetensors index/file)
      3. Valid `<dir>/.gguf_file` pointer (invalid/missing target in directory falls through like inspect.cpp)
      4. Directory model GGUFs classified by inspect.cpp::classify_role, sorted by:
         first shards (`-00001-of-`), then `.gguf` before `.gguf_file`, then lexical order
      5. Strict `u16` split.count / split.no validation starting from input part 0
    """
    # 1. FITQ first (inspect.cpp:172).
    fitq_file = _fitq_resolve_path_engine(model_path)
    if fitq_file is not None:
        return [fitq_file], None

    # 2. EXL3 safetensors second (inspect.cpp:176).
    exl3_dir = _exl3_safetensors_resolve_dir_engine(model_path)
    if exl3_dir is not None:
        return _resolve_exl3_safetensors_files(exl3_dir), None

    # Non-directory inputs match maya-core/src/exec/inspect.cpp:179-184: return path directly
    # without following .gguf_file text pointers (directory pointers are only checked on directories).
    if not model_path.is_dir():
        if not model_path.is_file():
            return [], None
        if _is_gguf_binary_file(model_path) or model_path.suffix.lower() in (".gguf", ".gguf_file"):
            return _resolve_gguf_split_parts_engine(model_path)
        return [model_path], None

    # 3. Valid `<dir>/.gguf_file` pointer (inspect.cpp:184-212: invalid/missing target falls through).
    ptr_file = model_path / ".gguf_file"
    if ptr_file.is_file():
        target = _resolve_gguf_pointer_file(ptr_file, model_path, allow_fallback=True)
        if target is not None:
            return resolve_checkpoint_files(target)

    # 4. Directory GGUF scan: classify_role == "model", first shards, .gguf before .gguf_file, lexical order.
    model_ggufs: List[Path] = []
    for entry in model_path.iterdir():
        if not entry.is_file():
            continue
        low = entry.name.lower()
        if _classify_role_engine(entry) == "model" and (low.endswith(".gguf") or low.endswith(".gguf_file")):
            model_ggufs.append(entry)
    if not model_ggufs:
        return [], None

    model_ggufs.sort(
        key=lambda p: (
            0 if _is_first_shard_name_engine(p) else 1,
            0 if p.name.lower().endswith(".gguf") else 1,
            str(p),
        )
    )
    chosen = model_ggufs[0]
    return _resolve_gguf_split_parts_engine(chosen)


def _idx_i8_row_bytes(elems: int) -> int:
    """Mirror maya-core/src/exec/gpu_kv_store.cpp idx_i8_row_bytes()."""
    if elems <= 0:
        return 0
    return ((int(elems) + 2 + 3) // 4) * 4


@dataclass(frozen=True)
class ModelCeilingProfile:
    """Active-parameter and bandwidth footprint profile for one in-scope model."""

    model_id: str
    display_name: str
    n_layers: int
    n_hidden: int
    active_params: float
    active_weight_bytes: int
    kv_bytes_per_tok: int
    default_kv: str
    default_context: int
    drafter_kind: str = "mtp"
    active_file_fraction: float = 0.75
    n_attn_layers: int = 10
    n_swa_layers: int = 0
    swa_window: int = 0
    kv_elems_per_tok: int = 1024
    swa_elems_per_tok: int = 0
    total_params: float = 0.0
    quant_label: str = "Q4_K_M"
    weight_bytes_per_param: float = 0.60
    n_executed_layers: Optional[int] = None
    pooled_key_elems_per_tok: int = 0
    kv_rope_dim: int = 0
    swa_kv_format_override: Optional[str] = None
    compressed_src_ratios: Tuple[int, ...] = ()
    compressed_layer_ratios: Tuple[int, ...] = ()

    @property
    def executed_layers(self) -> int:
        """Number of layer executions per token (e.g. 48 looped visits for 24-layer ik2)."""
        return int(self.n_executed_layers) if self.n_executed_layers else int(self.n_layers)

    def kv_layer_bytes_per_tok(self, kv_format: Optional[str] = None, *, elems: Optional[int] = None, include_pooled: bool = True) -> float:
        """Exact per-layer KV bytes per token mirroring actual GPU KV store allocation.

        Accounts for:
          - DS4 custom packed MLA_FP4 row (gpu_model.cpp:16915-16919, ik2_gpustore_box.cpp:78-81):
            latent (HD - ROT) in NVFP4 9 B/16 + ROT in FP16 2 B/elem (448/16*9 + 64*2 = 380 B)
          - GLM53 45-layer rank 512 -> 1,024 B main row on physical F16 storage (gpu_model.cpp:13124)
          - Module Q8 -> F16 fallback on ik2, nemochonk, glm53 (gpu_model.cpp:8206,10223,13124)
          - Module Q8 idx_i8_row_bytes on ds4 (516 B) and hy4 (580 B)
          - MXFP8 33-byte blocks per 32 values (side_table.h row_mxfp8: 512 -> 528 B, 576 -> 594 B)
          - Native k8v4 (Q8_0 keys + pooled keys, Q4_0 values)
        """
        raw_fmt = (kv_format or self.default_kv).strip().lower()
        storage_fmt = effective_kv_storage_format(raw_fmt, model_id=self.model_id)
        base_elems = int(self.kv_elems_per_tok if elems is None else elems)
        pooled = int(self.pooled_key_elems_per_tok) if include_pooled else 0
        total_elems = base_elems + pooled

        if (
            self.model_id == "ds4"
            and storage_fmt == "mla_fp4"
            and self.kv_rope_dim > 0
            and base_elems > self.kv_rope_dim
            and (base_elems - self.kv_rope_dim) % 16 == 0
        ):
            latent_dim = base_elems - self.kv_rope_dim
            return float((latent_dim // 16) * 9 + self.kv_rope_dim * 2)
        if self.model_id in MODULE_BACKEND_MODELS and storage_fmt == "q8":
            return float(_idx_i8_row_bytes(total_elems))
        if storage_fmt == "fp8":
            return float(((total_elems + 31) // 32) * 33)
        if storage_fmt == "mla_fp4":
            return float(((total_elems + 15) // 16) * 9)
        if storage_fmt == "k8v4":
            # K half + pooled keys stored in Q8_0 (34/32 B/elem), V half in Q4_0 (18/32 B/elem).
            k_elems = (base_elems // 2) + pooled
            v_elems = base_elems - (base_elems // 2)
            return float(k_elems) * (34.0 / 32.0) + float(v_elems) * (18.0 / 32.0)
        return float(total_elems) * kv_bytes_per_element(storage_fmt)

    def kv_bytes_for_range(self, start_pos: int, end_pos: int, kv_format: Optional[str] = None) -> float:
        """Compute exact per-step KV bytes read averaged over inclusive positions [start_pos..end_pos].

        Uses exact per-position sliding-window averaging (e.g. 384.25 for P=1024, W=512),
        DS4 positive per-layer compression ratios + F32 rolling window store (gpu_model.cpp:16832-17102),
        and native KVarN / explicit-tail FP16 tail accounting (q4_kv_config.h::tail_start).
        """
        raw_fmt = (kv_format or self.default_kv).strip().lower()
        storage_fmt = effective_kv_storage_format(raw_fmt, model_id=self.model_id)
        full_layer_b = self.kv_layer_bytes_per_tok(raw_fmt, elems=self.kv_elems_per_tok, include_pooled=True)

        is_native = self.model_id not in MODULE_BACKEND_MODELS
        k_part = storage_fmt.split("/", 1)[0]
        is_kvarn = is_native and len(k_part) == 6 and k_part.startswith("kvarn") and "2" <= k_part[5] <= "8"
        tail_tokens = _parse_kv_tail_tokens(raw_fmt, model_id=self.model_id) if is_native else 0

        if self.model_id == "ds4" and (self.compressed_layer_ratios or self.n_attn_layers == 0):
            full_bytes = 0.0
            for ratio in self.compressed_layer_ratios:
                if ratio > 0:
                    full_bytes += full_layer_b * _mean_compressed_positions(start_pos, end_pos, ratio)
        elif is_native and (is_kvarn or tail_tokens > 0):
            packed_mean, f16_mean = _mean_kvarn_packed_and_tail(
                start_pos, end_pos, tail=tail_tokens, is_kvarn=is_kvarn
            )
            f16_layer_b = self.kv_layer_bytes_per_tok("f16", elems=self.kv_elems_per_tok, include_pooled=True)
            full_bytes = float(self.n_attn_layers) * (packed_mean * full_layer_b + f16_mean * f16_layer_b)
        else:
            full_mean = _mean_attended_positions(start_pos, end_pos, window=0)
            full_bytes = float(self.n_attn_layers) * full_layer_b * full_mean

        swa_bytes = 0.0
        if self.n_swa_layers > 0 and self.swa_window > 0 and self.swa_elems_per_tok > 0:
            swa_mean = _mean_attended_positions(start_pos, end_pos, window=self.swa_window)
            swa_fmt = self.swa_kv_format_override or raw_fmt
            swa_layer_b = self.kv_layer_bytes_per_tok(swa_fmt, elems=self.swa_elems_per_tok, include_pooled=False)
            swa_bytes = float(self.n_swa_layers) * swa_layer_b * swa_mean
        return full_bytes + swa_bytes

    def kv_bytes_at_context(self, context_tokens: float, kv_format: Optional[str] = None) -> float:
        """Compute per-step KV bytes read across full/compressed and SWA/window layers at a fixed context."""
        ctx = max(0.0, float(context_tokens))
        full_layer_b = self.kv_layer_bytes_per_tok(kv_format, elems=self.kv_elems_per_tok, include_pooled=True)
        if self.model_id == "ds4" and (self.compressed_layer_ratios or self.n_attn_layers == 0):
            full_bytes = sum(full_layer_b * (ctx / float(r)) for r in self.compressed_layer_ratios if r > 0)
        else:
            full_bytes = float(self.n_attn_layers) * full_layer_b * ctx
        swa_bytes = 0.0
        if self.n_swa_layers > 0 and self.swa_window > 0 and self.swa_elems_per_tok > 0:
            swa_ctx = min(ctx, float(self.swa_window))
            swa_fmt = self.swa_kv_format_override or kv_format
            swa_layer_b = self.kv_layer_bytes_per_tok(swa_fmt, elems=self.swa_elems_per_tok, include_pooled=False)
            swa_bytes = float(self.n_swa_layers) * swa_layer_b * swa_ctx
        return full_bytes + swa_bytes

    def kv_bytes_per_token_for_format(self, kv_format: Optional[str] = None) -> float:
        """Compute per-token persistent KV storage bytes for the given --kv precision."""
        full_layer_b = self.kv_layer_bytes_per_tok(
            kv_format, elems=self.kv_elems_per_tok, include_pooled=True
        )
        if self.model_id == "ds4" and (self.compressed_src_ratios or self.n_attn_layers == 0):
            return sum(full_layer_b / float(r) for r in self.compressed_src_ratios if r > 0)
        return float(self.n_attn_layers) * full_layer_b

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "n_layers": self.n_layers,
            "n_executed_layers": self.executed_layers,
            "n_hidden": self.n_hidden,
            "n_attn_layers": self.n_attn_layers,
            "n_swa_layers": self.n_swa_layers,
            "swa_window": self.swa_window,
            "kv_elems_per_tok": self.kv_elems_per_tok,
            "pooled_key_elems_per_tok": self.pooled_key_elems_per_tok,
            "swa_elems_per_tok": self.swa_elems_per_tok,
            "active_params": self.active_params,
            "active_weight_bytes": self.active_weight_bytes,
            "kv_bytes_per_tok": self.kv_bytes_per_tok,
            "default_kv": self.default_kv,
            "default_context": self.default_context,
            "drafter_kind": self.drafter_kind,
            "quant_label": self.quant_label,
            "weight_bytes_per_param": round(self.weight_bytes_per_param, 4),
        }


# Verified model geometries cross-checked against models/*/manifest.json,
# models/*/src/tensor_map.h, docs/maya-core/GPU_DESIGN.md, docs/INKLING2.md,
# and maya-core/src/exec/gpu_kv_store.cpp.
# Display names are sourced from models/<id>/manifest.json via get_manifest_display_name().
MODEL_CEILING_PROFILES: Dict[str, ModelCeilingProfile] = {
    "qwen4moe": ModelCeilingProfile(
        model_id="qwen4moe",
        display_name=get_manifest_display_name("qwen4moe"),
        n_layers=40,
        n_executed_layers=40,
        n_hidden=2048,
        active_params=3.0e9,
        total_params=35.0e9,
        active_weight_bytes=int(3.0e9 * 0.60),
        # 10 QSA layers * (1024 K/V + 32 pooled-key elems) * (34/32) = 10 * 1122 = 11220 B/tok.
        kv_bytes_per_tok=int(round(10 * (1024 + 32) * kv_bytes_per_element("q8"))),
        default_kv="q8",
        default_context=32768,
        drafter_kind="mtp",
        active_file_fraction=0.75,
        n_attn_layers=10,
        n_swa_layers=0,
        swa_window=0,
        kv_elems_per_tok=1024,
        pooled_key_elems_per_tok=32,
        swa_elems_per_tok=0,
        quant_label="Q4_K_M",
        weight_bytes_per_param=0.60,
    ),
    "ik2": ModelCeilingProfile(
        model_id="ik2",
        display_name=get_manifest_display_name("ik2"),
        n_layers=24,
        # Looped core (layers 6..17 x 3 passes) executes 48 layer visits per token
        # (8 full-attention visits + 40 SWA visits with window 1024; docs/INKLING2.md).
        n_executed_layers=48,
        n_hidden=2304,
        active_params=2.8e9,
        total_params=26.0e9,
        active_weight_bytes=int(2.8e9 * 0.60),
        kv_bytes_per_tok=int(round(8 * 2048 * kv_bytes_per_element("f16"))),
        default_kv="f16",
        default_context=65536,
        drafter_kind="dspark",
        active_file_fraction=0.75,
        n_attn_layers=8,
        n_swa_layers=40,
        swa_window=1024,
        kv_elems_per_tok=2048,
        pooled_key_elems_per_tok=0,
        swa_elems_per_tok=2048,
        quant_label="Q4_K_M",
        weight_bytes_per_param=0.60,
    ),
    "nemochonk": ModelCeilingProfile(
        model_id="nemochonk",
        display_name=get_manifest_display_name("nemochonk"),
        n_layers=72,
        n_executed_layers=72,
        n_hidden=3072,
        active_params=7.0e9,
        total_params=95.0e9,
        active_weight_bytes=int(7.0e9 * 0.60),
        kv_bytes_per_tok=int(round(18 * 512 * kv_bytes_per_element("mla_fp4"))),
        default_kv="seal4",
        default_context=131072,
        drafter_kind="mtp",
        active_file_fraction=0.70,
        n_attn_layers=18,
        n_swa_layers=0,
        swa_window=0,
        kv_elems_per_tok=512,
        pooled_key_elems_per_tok=0,
        swa_elems_per_tok=0,
        quant_label="Q4_K_M",
        weight_bytes_per_param=0.60,
    ),
    "glm53": ModelCeilingProfile(
        model_id="glm53",
        display_name=get_manifest_display_name("glm53"),
        n_layers=45,
        n_executed_layers=45,
        n_hidden=4096,
        active_params=3.6e9,
        total_params=38.0e9,
        active_weight_bytes=int(3.6e9 * 0.60),
        # 45-layer glm53: 0 RoPE width, rank 512 -> 1,024 B main row on F16/Q8 fallback (gpu_model.cpp:13124),
        # 11 MLA/DSA attention layers (il % 4 == 3 for il in 0..44; tensor_map.h:326) -> 11 * 1024 = 11264 B/tok.
        kv_bytes_per_tok=11 * 512 * 2,
        default_kv="q8",
        default_context=131072,
        drafter_kind="dflash2",
        active_file_fraction=0.72,
        n_attn_layers=11,
        n_swa_layers=0,
        swa_window=0,
        kv_elems_per_tok=512,
        pooled_key_elems_per_tok=0,
        swa_elems_per_tok=0,
        kv_rope_dim=0,
        quant_label="Q4_K_M",
        weight_bytes_per_param=0.60,
    ),
    "ds4": ModelCeilingProfile(
        model_id="ds4",
        display_name=get_manifest_display_name("ds4"),
        n_layers=40,
        n_executed_layers=40,
        n_hidden=5120,
        active_params=16.0e9,
        total_params=64.0e9,
        active_weight_bytes=int(16.0e9 * 0.53),
        # DS4 HD = attention.key_length = 512, n_rot = 64 -> custom packed MLA_FP4 row = (448/16)*9 + 64*2 = 380 B
        # across 4 KV source layers [2, 8, 14, 20] + 40-layer F32 rolling window store (WIN=128, gpu_model.cpp:17097).
        kv_bytes_per_tok=4 * ((448 // 16) * 9 + 64 * 2),
        default_kv="mla_fp4",
        default_context=131072,
        drafter_kind="dspark",
        active_file_fraction=0.68,
        n_attn_layers=4,
        n_swa_layers=40,
        swa_window=128,
        kv_elems_per_tok=512,
        pooled_key_elems_per_tok=0,
        swa_elems_per_tok=512,
        kv_rope_dim=64,
        swa_kv_format_override="f32",
        compressed_src_ratios=(1, 1, 1, 1),
        compressed_layer_ratios=(1,) * 38,
        quant_label="IQ4_XS",
        weight_bytes_per_param=0.53,
    ),
    "hy4": ModelCeilingProfile(
        model_id="hy4",
        display_name=get_manifest_display_name("hy4"),
        n_layers=42,
        n_executed_layers=42,
        n_hidden=3072,
        active_params=9.0e9,
        total_params=32.0e9,
        active_weight_bytes=int(9.0e9 * 0.5625),
        kv_bytes_per_tok=12 * _idx_i8_row_bytes(576),
        default_kv="q8",
        default_context=131072,
        drafter_kind="dfly2",
        active_file_fraction=0.72,
        n_attn_layers=12,
        n_swa_layers=30,
        swa_window=512,
        kv_elems_per_tok=576,
        pooled_key_elems_per_tok=0,
        swa_elems_per_tok=576,
        kv_rope_dim=64,
        quant_label="Q4_0",
        weight_bytes_per_param=0.5625,
    ),
}


def _compute_ds4_compression_layout(
    n_layers: int,
    kv_source_layers: Optional[Sequence[Any]],
    compress_ratios: Optional[Sequence[Any]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Mirror maya-core/src/exec/gpu_model.cpp:16832-16859 DS4 per-layer compression ratio layout.

    Returns (active_src_ratios, active_layer_ratios):
      - Only positive ratio r > 0 entries participate (r == 0 disables compressed KV on that layer/source).
      - When compress_ratios is omitted and kv_source_layers is non-empty, r defaults to 1 starting at
        the first KV source layer (matching gpu_model.cpp:16848-16850).
    """
    kv_src_set = {
        int(x) for x in (kv_source_layers or ()) if type(x) is int and int(x) >= 0  # noqa: E721
    }
    has_ratios = compress_ratios is not None and len(compress_ratios) > 0
    comp_list = [
        int(x) if (type(x) is int and int(x) >= 0) else 0  # noqa: E721
        for x in (compress_ratios or ())
    ]
    last_src = -1
    src_cnt = 0
    active_src_ratios: List[int] = []
    active_layer_ratios: List[int] = []
    for il in range(max(0, int(n_layers))):
        is_kv = il in kv_src_set
        r = comp_list[il] if (has_ratios and il < len(comp_list)) else 0
        if not has_ratios and kv_src_set:
            if is_kv or last_src >= 0:
                r = 1
        if is_kv and r > 0:
            last_src = src_cnt
            src_cnt += 1
            active_src_ratios.append(r)
        if r > 0 and last_src >= 0:
            active_layer_ratios.append(r)
    return tuple(active_src_ratios), tuple(active_layer_ratios)


def _glm53_effective_trunk_layers(
    block_count: int,
    nextn_predict_layers: int,
    has_bound_final_nextn: bool,
) -> int:
    """Mirror models/glm53/src/tensor_map.h:173-179,304-312 trunk_layers().

    Only subtracts 1 trailing NextN block when nextn_predict_layers > 0, block_count > 1,
    AND the final NextN projection tensor `blk.<block_count-1>.nextn.eh_proj.weight` is
    bound in the GGUF tensor table (NEVER subtracts numeric nextn_predict_layers unconditionally).
    """
    if has_bound_final_nextn and nextn_predict_layers > 0 and block_count > 1:
        return block_count - 1
    return block_count


def _validate_gguf_variant_matches_launch_family(
    canonical_model: str,
    gguf_meta: Mapping[str, Any],
    *,
    release_evidence: bool = False,
    has_bound_final_nextn: bool = False,
) -> None:
    """Reject out-of-scope variants, contradictory dimension aliases, and release manifest mismatches."""
    g_arch = str(gguf_meta.get("general.architecture", "")).strip().lower()
    if g_arch:
        if g_arch in OUT_OF_SCOPE_ARCHS:
            raise ValueError(
                f"checkpoint GGUF architecture {g_arch!r} is out of 6-model launch scope "
                f"(cannot map into {canonical_model!r})"
            )
        mapped = _ARCH_TO_LAUNCH_MODEL.get(g_arch)
        if mapped is not None and mapped != canonical_model:
            raise ValueError(
                f"checkpoint GGUF architecture {g_arch!r} maps to {mapped!r}, not requested {canonical_model!r}"
            )

    block_count, embd_len = _extract_meta_layer_and_hidden(gguf_meta)
    nextn_n = 0
    for k, v in gguf_meta.items():
        if k.endswith(".nextn_predict_layers") and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            nextn_n = int(v)

    exp_layers, exp_hidden = _get_manifest_launch_dimensions(canonical_model)

    if canonical_model == "glm53":
        eff_trunk = _glm53_effective_trunk_layers(block_count, nextn_n, has_bound_final_nextn)
        if block_count >= 70 or (block_count > 0 and block_count != exp_layers and eff_trunk != exp_layers):
            raise ValueError(
                f"checkpoint has {block_count} layers (nextn={nextn_n}, bound_final_nextn={has_bound_final_nextn}, "
                f"trunk={eff_trunk}, out-of-scope variant); "
                f"only the {exp_layers}-layer / {exp_hidden}-hidden glm53 launch variant is in scope"
            )
        if embd_len > 0 and embd_len != exp_hidden:
            raise ValueError(
                f"checkpoint has hidden dim {embd_len} "
                f"(conflicts with {exp_layers}-layer / {exp_hidden}-hidden glm53 launch variant)"
            )
    elif canonical_model == "ik2":
        if block_count >= 48 or embd_len >= 4608:
            raise ValueError(
                f"checkpoint has {block_count} layers and {embd_len} hidden dim (out-of-scope 48L/4608d variant); "
                f"only the {exp_layers}-layer / {exp_hidden}-hidden looped ik2 launch variant is in scope"
            )
        if block_count > 0 and block_count != exp_layers:
            raise ValueError(
                f"checkpoint has {block_count} layers (conflicts with {exp_layers}-layer / {exp_hidden}-hidden ik2 launch variant)"
            )
        if embd_len > 0 and embd_len != exp_hidden:
            raise ValueError(
                f"checkpoint has hidden dim {embd_len} (conflicts with {exp_layers}-layer / {exp_hidden}-hidden ik2 launch variant; "
                f"second variant is 48L/4608d)"
            )
    else:
        if block_count == exp_layers and embd_len > 0 and embd_len != exp_hidden:
            raise ValueError(
                f"checkpoint has conflicting hidden dim {embd_len} for {block_count}-layer {canonical_model!r} "
                f"(expected {exp_hidden})"
            )

    if release_evidence:
        eff_blocks = (
            _glm53_effective_trunk_layers(block_count, nextn_n, has_bound_final_nextn)
            if canonical_model == "glm53"
            else block_count
        )
        if eff_blocks > 0 and eff_blocks != exp_layers:
            raise ValueError(
                f"release checkpoint for {canonical_model!r} has {block_count} layers (effective trunk={eff_blocks}), "
                f"expected launch manifest {exp_layers} layers / {exp_hidden} hidden width"
            )
        if embd_len > 0 and embd_len != exp_hidden:
            raise ValueError(
                f"release checkpoint for {canonical_model!r} has hidden width {embd_len}, "
                f"expected launch manifest {exp_layers} layers / {exp_hidden} hidden width"
            )


def derive_model_ceiling_profile_from_file(
    model_id: str,
    model_path: Path,
    *,
    kv_format: Optional[str] = None,
    quant_hint: Optional[str] = None,
    active_fraction: Optional[float] = None,
    release_evidence: bool = False,
) -> ModelCeilingProfile:
    """Derive a ceiling profile from exact checkpoint shards, GGUF metadata, and quant precision."""
    canonical = normalize_launch_model(model_id)
    base = MODEL_CEILING_PROFILES[canonical]
    eff_kv = (kv_format or base.default_kv).strip().lower()
    # Validate KV format and compute physical storage format.
    effective_kv_storage_format(eff_kv, model_id=canonical)

    ckpt_files, first_gguf = resolve_checkpoint_files(model_path)
    total_bytes = sum(p.stat().st_size for p in ckpt_files if p.is_file())

    gguf_meta = read_gguf_metadata(first_gguf) if first_gguf is not None else {}

    def _meta_int(suffix: str, fallback: int) -> int:
        for k, v in gguf_meta.items():
            if k.endswith(suffix) and isinstance(v, int) and not isinstance(v, bool) and v > 0:
                return int(v)
        return fallback

    def _meta_int_nonneg(suffix: str) -> Optional[int]:
        for k, v in gguf_meta.items():
            if k.endswith(suffix) and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                return int(v)
        return None

    def _meta_list(suffix: str) -> Optional[List[Any]]:
        for k, v in gguf_meta.items():
            if (k == suffix or k.endswith(suffix)) and isinstance(v, list):
                return v
        return None

    nextn_predict = _meta_int_nonneg(".nextn_predict_layers") or 0
    hdr_block_count = _meta_int(".block_count", 0)
    hdr_embd_len = _meta_int(".embedding_length", base.n_hidden)
    has_bound_final_nextn = False
    if canonical == "glm53" and first_gguf is not None and nextn_predict > 0 and hdr_block_count > 1:
        # Mirror models/glm53/src/tensor_map.h:305-308,545: verify blk.<n_layer-1>.nextn.eh_proj.weight
        # has exact shape (2*E, E), valid GGUF weight type, and payload within file EOF bounds!
        has_bound_final_nextn = _gguf_files_contain_tensor(
            ckpt_files,
            f"blk.{hdr_block_count - 1}.nextn.eh_proj.weight",
            expected_shape=(hdr_embd_len * 2, hdr_embd_len),
            require_valid_weight_and_eof=True,
        )

    if gguf_meta:
        _validate_gguf_variant_matches_launch_family(
            canonical,
            gguf_meta,
            release_evidence=release_evidence,
            has_bound_final_nextn=has_bound_final_nextn,
        )
    quant_label, bpp = infer_quant_bytes_per_param(model_path, gguf_meta=gguf_meta, quant_hint=quant_hint)

    if total_bytes <= 0:
        scaled_active = int(round(base.active_params * bpp))
        prof_empty = ModelCeilingProfile(
            model_id=canonical,
            display_name=base.display_name,
            n_layers=base.n_layers,
            n_executed_layers=base.executed_layers,
            n_hidden=base.n_hidden,
            active_params=base.active_params,
            total_params=base.total_params,
            active_weight_bytes=max(1, scaled_active),
            kv_bytes_per_tok=int(round(base.kv_bytes_per_token_for_format(eff_kv))),
            default_kv=eff_kv,
            default_context=base.default_context,
            drafter_kind=base.drafter_kind,
            active_file_fraction=base.active_file_fraction,
            n_attn_layers=base.n_attn_layers,
            n_swa_layers=base.n_swa_layers,
            swa_window=base.swa_window,
            kv_elems_per_tok=base.kv_elems_per_tok,
            pooled_key_elems_per_tok=base.pooled_key_elems_per_tok,
            swa_elems_per_tok=base.swa_elems_per_tok,
            kv_rope_dim=base.kv_rope_dim,
            swa_kv_format_override=base.swa_kv_format_override,
            compressed_src_ratios=base.compressed_src_ratios,
            compressed_layer_ratios=base.compressed_layer_ratios,
            quant_label=quant_label,
            weight_bytes_per_param=bpp,
        )
        return prof_empty

    recr_arr = _meta_list("maya.layer_is_recurrent")
    if recr_arr is not None and len(recr_arr) == 0:
        recr_arr = None
    hkv_arr = _meta_list(".attention.head_count_kv")
    if hkv_arr is not None and len(hkv_arr) == 0:
        hkv_arr = None
    kv_src_arr = _meta_list(".attention.kv_source_layers")
    comp_ratios_arr = _meta_list(".attention.compress_ratios")
    hdr_rope_dim = _meta_int_nonneg(".rope.dimension_count")

    # Small synthetic / tiny test fixtures (< 512 MiB) derive geometry and bytes directly from GGUF + size.
    if total_bytes < 512 * 1024 * 1024:
        frac = active_fraction if active_fraction is not None else base.active_file_fraction
        n_layers = len(recr_arr) if recr_arr is not None else _meta_int(".block_count", 4)
        n_hidden = _meta_int(".embedding_length", 512)
        n_kv_head = (
            next((int(x) for x in hkv_arr if isinstance(x, int) and x > 0), 2)
            if hkv_arr is not None
            else _meta_int(".attention.head_count_kv", 2)
        )
        head_dim = _meta_int(".attention.key_length", 128)
        kv_lora = _meta_int(".attention.kv_lora_rank", 0)
        hdr_swa_win = _meta_int(".attention.sliding_window", 0)
        n_exec = n_layers
        n_swa = 0
        swa_window = 0
        swa_elems = 0
        swa_fmt_ovr: Optional[str] = None
        comp_src_ratios: Tuple[int, ...] = ()
        comp_layer_ratios: Tuple[int, ...] = ()

        if canonical == "glm53":
            # gpu_model.cpp:13125 configures glm53_kv_store with KVR = kv_lora_rank even when rope.dimension_count=64!
            eff_rope_dim = hdr_rope_dim if hdr_rope_dim is not None else 0
            kv_elems = kv_lora if kv_lora > 0 else 512
            trunk_n = _glm53_effective_trunk_layers(n_layers, nextn_predict, has_bound_final_nextn)
            n_exec = trunk_n
        elif canonical == "ds4":
            # models/ds4/src/tensor_map.h:213 & gpu_model.cpp:16766 read attention.key_length (NOT kv_lora_rank!).
            eff_rope_dim = hdr_rope_dim if hdr_rope_dim is not None else 64
            kv_elems = _meta_int(".attention.key_length", 512)
            swa_window = hdr_swa_win if hdr_swa_win > 0 else 128
            n_swa = n_layers
            swa_elems = kv_elems
            swa_fmt_ovr = "f32"
        elif kv_lora > 0:
            eff_rope_dim = hdr_rope_dim if hdr_rope_dim is not None else 64
            kv_elems = kv_lora + eff_rope_dim
        else:
            kv_elems = 2 * n_kv_head * head_dim
            eff_rope_dim = 0

        if canonical == "ds4":
            # Mirror models/ds4/src/tensor_map.h:245-248 & gpu_model.cpp:16838-16856:
            # on GGUFs, never invent default kv_source_layers when neither array is present.
            if first_gguf is not None:
                comp_src_ratios, comp_layer_ratios = _compute_ds4_compression_layout(
                    n_layers, kv_src_arr, comp_ratios_arr
                )
                n_attn = len(comp_src_ratios)
            else:
                comp_src_ratios = base.compressed_src_ratios
                comp_layer_ratios = base.compressed_layer_ratios
                n_attn = len(comp_src_ratios)
        elif canonical == "glm53":
            trunk_n = _glm53_effective_trunk_layers(n_layers, nextn_predict, has_bound_final_nextn)
            if hkv_arr is not None:
                n_attn = max(1, sum(1 for x in hkv_arr[:trunk_n] if isinstance(x, int) and int(x) > 0))
            else:
                n_attn = max(1, sum(1 for il in range(trunk_n) if il % 4 == 3))
        elif recr_arr is not None:
            n_attn = max(1, sum(1 for x in recr_arr if not bool(x)))
        elif hkv_arr is not None:
            n_attn = max(1, sum(1 for x in hkv_arr[:n_layers] if isinstance(x, int) and int(x) > 0))
        else:
            interval = _meta_int(".full_attention_interval", 4)
            n_attn = max(1, n_layers // max(1, interval)) if n_layers >= interval else max(1, n_layers)

        pooled_elems = base.pooled_key_elems_per_tok if canonical == "qwen4moe" else 0
        # If no explicit quant tag or file_type was found on tiny fixture, default to F32 (4 B/param).
        if not quant_hint and "general.file_type" not in gguf_meta and quant_label == "Q4_K_M":
            quant_label, bpp = "F32", 4.0
        active_bytes = max(1_048_576, int(total_bytes * frac))
        est_active_params = max(1.0e6, float(active_bytes) / max(0.125, bpp))
        tmp_prof = ModelCeilingProfile(
            model_id=canonical,
            display_name=f"{base.display_name} ({model_path.name})",
            n_layers=n_layers,
            n_executed_layers=n_exec,
            n_hidden=n_hidden,
            active_params=est_active_params,
            total_params=float(total_bytes) / max(0.125, bpp),
            active_weight_bytes=active_bytes,
            kv_bytes_per_tok=1,
            default_kv=eff_kv,
            default_context=_meta_int(".context_length", 2048),
            drafter_kind=base.drafter_kind,
            active_file_fraction=frac,
            n_attn_layers=n_attn,
            n_swa_layers=n_swa,
            swa_window=swa_window,
            kv_elems_per_tok=kv_elems,
            pooled_key_elems_per_tok=pooled_elems,
            swa_elems_per_tok=swa_elems,
            kv_rope_dim=eff_rope_dim,
            swa_kv_format_override=swa_fmt_ovr,
            compressed_src_ratios=comp_src_ratios,
            compressed_layer_ratios=comp_layer_ratios,
            quant_label=quant_label,
            weight_bytes_per_param=bpp,
        )
        return ModelCeilingProfile(
            model_id=tmp_prof.model_id,
            display_name=tmp_prof.display_name,
            n_layers=tmp_prof.n_layers,
            n_executed_layers=tmp_prof.n_executed_layers,
            n_hidden=tmp_prof.n_hidden,
            active_params=tmp_prof.active_params,
            total_params=tmp_prof.total_params,
            active_weight_bytes=tmp_prof.active_weight_bytes,
            kv_bytes_per_tok=int(round(tmp_prof.kv_bytes_per_token_for_format(eff_kv))),
            default_kv=tmp_prof.default_kv,
            default_context=tmp_prof.default_context,
            drafter_kind=tmp_prof.drafter_kind,
            active_file_fraction=tmp_prof.active_file_fraction,
            n_attn_layers=tmp_prof.n_attn_layers,
            n_swa_layers=tmp_prof.n_swa_layers,
            swa_window=tmp_prof.swa_window,
            kv_elems_per_tok=tmp_prof.kv_elems_per_tok,
            pooled_key_elems_per_tok=tmp_prof.pooled_key_elems_per_tok,
            swa_elems_per_tok=tmp_prof.swa_elems_per_tok,
            kv_rope_dim=tmp_prof.kv_rope_dim,
            swa_kv_format_override=tmp_prof.swa_kv_format_override,
            compressed_src_ratios=tmp_prof.compressed_src_ratios,
            compressed_layer_ratios=tmp_prof.compressed_layer_ratios,
            quant_label=tmp_prof.quant_label,
            weight_bytes_per_param=tmp_prof.weight_bytes_per_param,
        )

    # Full-sized checkpoint (>= 512 MiB): honour parsed GGUF header geometry and derive
    # effective bytes/param from the resolved primary checkpoint shards & quant metadata.
    n_layers = len(recr_arr) if recr_arr is not None else _meta_int(".block_count", base.n_layers)
    n_hidden = _meta_int(".embedding_length", base.n_hidden)
    hdr_kv_lora = _meta_int(".attention.kv_lora_rank", 0)
    hdr_n_kv_head = (
        next((int(x) for x in hkv_arr if isinstance(x, int) and x > 0), 0)
        if hkv_arr is not None
        else _meta_int(".attention.head_count_kv", 0)
    )
    hdr_head_dim = _meta_int(".attention.key_length", 0)
    hdr_swa_win = _meta_int(".attention.sliding_window", 0)
    hdr_interval = _meta_int(".full_attention_interval", 0)

    if canonical == "glm53":
        # gpu_model.cpp:13125 configures main row width at kv_lora_rank even when rope.dimension_count=64.
        eff_rope_dim = hdr_rope_dim if hdr_rope_dim is not None else base.kv_rope_dim
        kv_elems = hdr_kv_lora if hdr_kv_lora > 0 else base.kv_elems_per_tok
    elif canonical == "ds4":
        # models/ds4/src/tensor_map.h:213 reads attention.key_length (NOT kv_lora_rank).
        eff_rope_dim = hdr_rope_dim if hdr_rope_dim is not None else base.kv_rope_dim
        kv_elems = hdr_head_dim if hdr_head_dim > 0 else base.kv_elems_per_tok
    elif hdr_kv_lora > 0:
        eff_rope_dim = hdr_rope_dim if hdr_rope_dim is not None else base.kv_rope_dim
        kv_elems = hdr_kv_lora + eff_rope_dim
    elif hdr_n_kv_head > 0 and hdr_head_dim > 0:
        eff_rope_dim = 0
        kv_elems = 2 * hdr_n_kv_head * hdr_head_dim
    else:
        eff_rope_dim = base.kv_rope_dim
        kv_elems = base.kv_elems_per_tok

    comp_src_ratios = base.compressed_src_ratios
    comp_layer_ratios = base.compressed_layer_ratios
    swa_fmt_ovr = base.swa_kv_format_override

    if canonical == "ds4":
        # Mirror models/ds4/src/tensor_map.h:207-248 & gpu_model.cpp:16838-16856:
        # on GGUFs (>= 512 MiB as well as tiny), do NOT invent 4 default sources when neither array is present!
        if first_gguf is not None:
            comp_src_ratios, comp_layer_ratios = _compute_ds4_compression_layout(
                n_layers, kv_src_arr, comp_ratios_arr
            )
            n_attn = len(comp_src_ratios)
        else:
            comp_src_ratios = base.compressed_src_ratios
            comp_layer_ratios = base.compressed_layer_ratios
            n_attn = base.n_attn_layers
        swa_window = hdr_swa_win if hdr_swa_win > 0 else base.swa_window
        n_exec = n_layers
        n_swa = n_layers
        swa_elems = kv_elems
        swa_fmt_ovr = "f32"
    elif canonical == "glm53":
        trunk_n = _glm53_effective_trunk_layers(n_layers, nextn_predict, has_bound_final_nextn)
        if hkv_arr is not None:
            n_attn = max(1, sum(1 for x in hkv_arr[:trunk_n] if isinstance(x, int) and int(x) > 0))
        else:
            n_attn = max(1, sum(1 for il in range(trunk_n) if il % 4 == 3))
        swa_window = hdr_swa_win if hdr_swa_win > 0 else base.swa_window
        n_exec = trunk_n
        n_swa = 0
        swa_elems = 0
    else:
        if recr_arr is not None:
            n_attn = max(1, sum(1 for x in recr_arr if not bool(x)))
        elif hkv_arr is not None:
            n_attn = max(1, sum(1 for x in hkv_arr[:n_layers] if isinstance(x, int) and int(x) > 0))
        elif hdr_interval > 0:
            n_attn = max(1, n_layers // hdr_interval)
        elif n_layers != base.n_layers and base.n_layers > 0:
            n_attn = max(1, int(round(base.n_attn_layers * (float(n_layers) / float(base.n_layers)))))
        else:
            n_attn = base.n_attn_layers

        swa_window = hdr_swa_win if hdr_swa_win > 0 else base.swa_window
        n_exec = base.executed_layers if n_layers == base.n_layers else n_layers
        n_swa = base.n_swa_layers if n_layers == base.n_layers else max(0, n_exec - n_attn) if swa_window > 0 else 0
        swa_elems = kv_elems if (n_swa > 0 and (hdr_kv_lora > 0 or (hdr_n_kv_head > 0 and hdr_head_dim > 0))) else base.swa_elems_per_tok

    eff_bpp = bpp
    if base.total_params > 0.0:
        file_bpp = float(total_bytes) / base.total_params
        # Use measured file bpp when consistent with a real full checkpoint (0.12..4.5 B/param).
        if 0.12 <= file_bpp <= 4.5:
            eff_bpp = file_bpp
    active_bytes = max(1_048_576, int(round(base.active_params * eff_bpp)))
    tmp_full = ModelCeilingProfile(
        model_id=canonical,
        display_name=base.display_name,
        n_layers=n_layers,
        n_executed_layers=n_exec,
        n_hidden=n_hidden,
        active_params=base.active_params,
        total_params=base.total_params,
        active_weight_bytes=active_bytes,
        kv_bytes_per_tok=1,
        default_kv=eff_kv,
        default_context=_meta_int(".context_length", base.default_context),
        drafter_kind=base.drafter_kind,
        active_file_fraction=base.active_file_fraction,
        n_attn_layers=n_attn,
        n_swa_layers=n_swa,
        swa_window=swa_window,
        kv_elems_per_tok=kv_elems,
        pooled_key_elems_per_tok=base.pooled_key_elems_per_tok,
        swa_elems_per_tok=swa_elems,
        kv_rope_dim=eff_rope_dim,
        swa_kv_format_override=swa_fmt_ovr,
        compressed_src_ratios=comp_src_ratios,
        compressed_layer_ratios=comp_layer_ratios,
        quant_label=quant_label,
        weight_bytes_per_param=eff_bpp,
    )
    return ModelCeilingProfile(
        model_id=tmp_full.model_id,
        display_name=tmp_full.display_name,
        n_layers=tmp_full.n_layers,
        n_executed_layers=tmp_full.n_executed_layers,
        n_hidden=tmp_full.n_hidden,
        active_params=tmp_full.active_params,
        total_params=tmp_full.total_params,
        active_weight_bytes=tmp_full.active_weight_bytes,
        kv_bytes_per_tok=int(round(tmp_full.kv_bytes_per_token_for_format(eff_kv))),
        default_kv=tmp_full.default_kv,
        default_context=tmp_full.default_context,
        drafter_kind=tmp_full.drafter_kind,
        active_file_fraction=tmp_full.active_file_fraction,
        n_attn_layers=tmp_full.n_attn_layers,
        n_swa_layers=tmp_full.n_swa_layers,
        swa_window=tmp_full.swa_window,
        kv_elems_per_tok=tmp_full.kv_elems_per_tok,
        pooled_key_elems_per_tok=tmp_full.pooled_key_elems_per_tok,
        swa_elems_per_tok=tmp_full.swa_elems_per_tok,
        kv_rope_dim=tmp_full.kv_rope_dim,
        swa_kv_format_override=tmp_full.swa_kv_format_override,
        compressed_src_ratios=tmp_full.compressed_src_ratios,
        compressed_layer_ratios=tmp_full.compressed_layer_ratios,
        quant_label=tmp_full.quant_label,
        weight_bytes_per_param=tmp_full.weight_bytes_per_param,
    )


@dataclass(frozen=True)
class HardwareCeiling:
    """Theoretical hardware bandwidth/compute ceilings for (topology, model).

    Preserves BOTH manufacturer spec-sheet bandwidth and measured D2D calibration
    bandwidth without ever substituting spec values in measured mode, clearly labels
    which basis was graded (bw_basis), and keeps heuristic PCIe ring / tile-64
    figures strictly outside the graded ceiling in informational_estimates.
    """

    topology_id: str
    model_id: str
    p512_ceiling_tps: float
    tg128_ceiling_tps: float
    active_weight_bytes: int
    kv_read_bytes_per_tok: int
    effective_vram_bw_gbps: float
    effective_fp16_tflops: float
    comm_overhead_us_per_tok: float
    prefill_kv_bytes_per_tok: int = 0
    kv_format: str = "q8"
    prefill_prompt_tokens: int = 512
    decode_prompt_tokens: int = 128
    decode_gen_tokens: int = 128
    effective_kv_storage: str = ""
    info_kv_label: str = ""
    bw_basis: str = "measured_calibration"
    spec_vram_bw_gbps: float = 0.0
    spec_p512_ceiling_tps: float = 0.0
    spec_tg128_ceiling_tps: float = 0.0
    measured_vram_bw_gbps: float = 0.0
    measured_p512_ceiling_tps: float = 0.0
    measured_tg128_ceiling_tps: float = 0.0
    measured_calibration_available: bool = True
    calibration_note: str = ""
    informational_ring_decode_tps: float = 0.0
    informational_tile64_prefill_tps: float = 0.0
    active_params: float = 0.0

    @property
    def prefill_label(self) -> str:
        return "p512" if self.prefill_prompt_tokens == 512 else f"p{self.prefill_prompt_tokens}"

    @property
    def decode_label(self) -> str:
        if self.decode_prompt_tokens == 128 and self.decode_gen_tokens == 128:
            return "tg128"
        return f"p{self.decode_prompt_tokens}_tg{self.decode_gen_tokens}"

    @property
    def is_standard_lengths(self) -> bool:
        return (
            self.prefill_prompt_tokens == 512
            and self.decode_prompt_tokens == 128
            and self.decode_gen_tokens == 128
        )

    def _workload_tps_fields(self, prefill_tps: float, decode_tps: float) -> Dict[str, Any]:
        pf_lbl = self.prefill_label
        dc_lbl = self.decode_label
        if self.is_standard_lengths:
            return {
                "p512_tps": round(prefill_tps, 2),
                "tg128_tps": round(decode_tps, 2),
            }
        return {
            "prefill_tps": round(prefill_tps, 2),
            "decode_tps": round(decode_tps, 2),
            f"{pf_lbl}_tps": round(prefill_tps, 2),
            f"{dc_lbl}_tps": round(decode_tps, 2),
        }

    def to_dict(self) -> Dict[str, Any]:
        prefill_label = self.prefill_label
        decode_label = self.decode_label
        spec_bw = self.spec_vram_bw_gbps if self.spec_vram_bw_gbps > 0.0 else self.effective_vram_bw_gbps
        spec_pf = self.spec_p512_ceiling_tps if self.spec_p512_ceiling_tps > 0.0 else self.p512_ceiling_tps
        spec_dc = self.spec_tg128_ceiling_tps if self.spec_tg128_ceiling_tps > 0.0 else self.tg128_ceiling_tps
        out: Dict[str, Any] = {
            "topology_id": self.topology_id,
            "model_id": self.model_id,
            "prefill_label": prefill_label,
            "decode_label": decode_label,
            **self._workload_tps_fields(self.p512_ceiling_tps, self.tg128_ceiling_tps),
            "active_params": float(self.active_params),
            "active_weight_bytes": self.active_weight_bytes,
            "kv_read_bytes_per_tok": self.kv_read_bytes_per_tok,
            "prefill_kv_bytes_per_tok": self.prefill_kv_bytes_per_tok,
            "kv_format": self.kv_format,
            "info_kv_label": self.info_kv_label or self.effective_kv_storage or self.kv_format,
            "effective_kv_storage": self.effective_kv_storage or self.kv_format,
            "prefill_prompt_tokens": self.prefill_prompt_tokens,
            "decode_prompt_tokens": self.decode_prompt_tokens,
            "decode_gen_tokens": self.decode_gen_tokens,
            "bw_basis": self.bw_basis,
            "graded_bw_basis": self.bw_basis,
            "effective_vram_bw_gbps": round(self.effective_vram_bw_gbps, 2),
            "spec_effective_vram_bw_gbps": round(spec_bw, 2),
            "effective_fp16_tflops": round(self.effective_fp16_tflops, 2),
            "comm_overhead_us_per_tok": round(self.comm_overhead_us_per_tok, 2),
            "spec_sheet": {
                "basis": "spec_sheet",
                "graded": self.bw_basis == "spec_sheet",
                "informational": self.bw_basis != "spec_sheet",
                "effective_vram_bw_gbps": round(spec_bw, 2),
                **self._workload_tps_fields(spec_pf, spec_dc),
            },
        }
        if self.measured_calibration_available and self.measured_vram_bw_gbps > 0.0:
            meas_pf = self.measured_p512_ceiling_tps if self.measured_p512_ceiling_tps > 0.0 else self.p512_ceiling_tps
            meas_dc = self.measured_tg128_ceiling_tps
            cal_obj: Dict[str, Any] = {
                "basis": "measured_d2d_calibration",
                "graded": self.bw_basis == "measured_calibration",
                "informational": self.bw_basis != "measured_calibration",
                "measured_calibration_available": True,
                "effective_vram_bw_gbps": round(self.measured_vram_bw_gbps, 2),
                **self._workload_tps_fields(meas_pf, meas_dc),
                "note": self.calibration_note,
            }
            out["measured_calibration"] = cal_obj
        out["informational_estimates"] = {
            "graded": False,
            "comm_model": "informational_pcie_ring_estimate",
            "comm_overhead_us_per_tok": round(self.comm_overhead_us_per_tok, 2),
            "ring_adjusted_decode_tps": round(self.informational_ring_decode_tps, 2),
            "prefill_tile_reuse": "informational_tile64_roofline_estimate",
            "tile64_prefill_tps": round(self.informational_tile64_prefill_tps, 2),
            "measured_calibration_available": self.measured_calibration_available,
        }
        return out


def compute_hardware_ceiling(
    topology: TopologySpec,
    profile: ModelCeilingProfile,
    *,
    prompt_tokens: int = 512,
    decode_prompt_tokens: int = 128,
    decode_gen_tokens: int = DEFAULT_REPEATABLE_TOKENS,
    kv_format: Optional[str] = None,
    bw_basis: str = "measured_calibration",
) -> HardwareCeiling:
    """Compute theoretical decode (BW-bound) and prefill (roofline) tok/s ceilings.

    - Defaults to measured_calibration (never silently inheriting spec_sheet) and
      refuses to substitute spec-sheet BW when any device lacks measured calibration.
    - Keeps heuristic PCIe ring-allreduce overhead and fixed-tile prefill estimates
      strictly OUT of the graded ceilings (preserved only in informational_estimates).
    - Validates all per-device specs and summed topology aggregates for finiteness.
    """
    if prompt_tokens < 1 or decode_prompt_tokens < 1 or decode_gen_tokens < 1:
        raise ValueError("prompt_tokens, decode_prompt_tokens, and decode_gen_tokens must be >= 1")
    if profile.active_weight_bytes <= 0 or not _valid_positive_finite(profile.active_params):
        raise ValueError("profile active_weight_bytes and active_params must be finite and > 0")
    if not topology.devices:
        raise ValueError("topology must define at least one device")
    if not _valid_positive_finite(topology.comm_efficiency):
        raise ValueError(f"topology comm_efficiency must be finite and > 0, got {topology.comm_efficiency!r}")
    for dev in topology.devices:
        if (
            not _valid_positive_finite(dev.vram_gb)
            or not _valid_positive_finite(dev.vram_bw_gbps)
            or not _valid_positive_finite(dev.fp16_tflops)
            or not _valid_positive_finite(dev.pcie_bw_gbps)
        ):
            raise ValueError(f"device {dev.name!r} has non-positive or non-finite hardware specs")
        if (
            isinstance(dev.measured_d2d_bw_gbps, bool)
            or not isinstance(dev.measured_d2d_bw_gbps, (int, float))
            or not math.isfinite(float(dev.measured_d2d_bw_gbps))
            or float(dev.measured_d2d_bw_gbps) < 0.0
        ):
            raise ValueError(f"device {dev.name!r} has invalid measured_d2d_bw_gbps={dev.measured_d2d_bw_gbps!r}")
        lo_m, hi_m = dev.measured_d2d_bw_range_gbps
        if (
            not math.isfinite(float(lo_m))
            or not math.isfinite(float(hi_m))
            or float(lo_m) < 0.0
            or float(hi_m) < 0.0
            or float(lo_m) > float(hi_m)
        ):
            raise ValueError(f"device {dev.name!r} has invalid measured_d2d_bw_range_gbps={dev.measured_d2d_bw_range_gbps!r}")

    eff_basis = (bw_basis or "").strip().lower()
    if eff_basis not in ("spec_sheet", "measured_calibration"):
        raise ValueError(f"unsupported bw_basis {bw_basis!r}; expected 'measured_calibration' or 'spec_sheet'")

    has_cal = topology.has_measured_calibration
    if eff_basis == "measured_calibration" and not has_cal:
        raise ValueError(
            f"topology {topology.topology_id!r} lacks measured D2D calibration on one or more devices; "
            "refusing to substitute spec_sheet bandwidth in measured_calibration mode"
        )

    eff_kv = (kv_format or profile.default_kv).strip().lower()
    info_kv = effective_kv_info_format(eff_kv, model_id=profile.model_id)
    storage_kv = effective_kv_storage_format(eff_kv, model_id=profile.model_id)
    kv_bytes_per_element(storage_kv)

    # Validate ALL summed topology aggregates for finiteness before deriving ceilings.
    agg_vram = topology.aggregate_vram_gb
    spec_agg_bw = topology.aggregate_bw_gbps
    meas_agg_bw = topology.aggregate_measured_bw_gbps if has_cal else 0.0
    agg_tflops = topology.aggregate_fp16_tflops
    for label, val in (
        ("aggregate_vram_gb", agg_vram),
        ("spec_agg_bw", spec_agg_bw),
        ("agg_tflops", agg_tflops),
    ):
        if not _valid_positive_finite(val):
            raise ValueError(f"summed topology aggregate {label} must be finite and > 0, got {val!r}")
    if has_cal and not _valid_positive_finite(meas_agg_bw):
        raise ValueError(f"summed topology aggregate meas_agg_bw must be finite and > 0, got {meas_agg_bw!r}")

    spec_eff_bw_gbps = spec_agg_bw * float(topology.comm_efficiency)
    measured_eff_bw_gbps = (meas_agg_bw * float(topology.comm_efficiency)) if has_cal else 0.0
    eff_bw_gbps = measured_eff_bw_gbps if eff_basis == "measured_calibration" else spec_eff_bw_gbps
    eff_tflops = agg_tflops * float(topology.comm_efficiency)
    for label, val in (
        ("spec_eff_bw_gbps", spec_eff_bw_gbps),
        ("eff_bw_gbps", eff_bw_gbps),
        ("eff_tflops", eff_tflops),
    ):
        if not _valid_positive_finite(val):
            raise ValueError(f"derived topology parameter {label} must be finite and > 0, got {val!r}")
    if has_cal and not _valid_positive_finite(measured_eff_bw_gbps):
        raise ValueError(f"derived topology parameter measured_eff_bw_gbps must be finite and > 0, got {measured_eff_bw_gbps!r}")

    # Separate KV traffic for decode vs prefill using exact per-position window & KVarN tail averaging.
    decode_start = int(decode_prompt_tokens)
    decode_end = int(decode_prompt_tokens) + int(decode_gen_tokens) - 1
    decode_kv_bytes = int(round(profile.kv_bytes_for_range(decode_start, decode_end, eff_kv)))
    total_decode_bytes = float(profile.active_weight_bytes + decode_kv_bytes)
    if not _valid_positive_finite(total_decode_bytes):
        raise ValueError(f"derived total_decode_bytes must be finite and > 0, got {total_decode_bytes!r}")

    prefill_kv_bytes = int(round(profile.kv_bytes_for_range(1, int(prompt_tokens), eff_kv)))

    # Pure memory-bandwidth decode ceiling (informational PCIe ring estimate kept strictly OUT of the grade).
    spec_mem_time_s = total_decode_bytes / (spec_eff_bw_gbps * 1.0e9)
    if not _valid_positive_finite(spec_mem_time_s):
        raise ValueError("derived spec decode time divisor must be finite and > 0")
    spec_tg128_ceiling = 1.0 / spec_mem_time_s

    if has_cal:
        meas_mem_time_s = total_decode_bytes / (measured_eff_bw_gbps * 1.0e9)
        if not _valid_positive_finite(meas_mem_time_s):
            raise ValueError("derived measured decode time divisor must be finite and > 0")
        measured_tg128_ceiling = 1.0 / meas_mem_time_s
    else:
        meas_mem_time_s = 0.0
        measured_tg128_ceiling = 0.0
    tg128_ceiling = measured_tg128_ceiling if eff_basis == "measured_calibration" else spec_tg128_ceiling

    # Informational multi-GPU PCIe ring comm estimate (NOT part of graded ceiling!).
    exec_layers = profile.executed_layers
    if topology.gpu_count > 1:
        min_pcie = topology.min_pcie_bw_gbps
        if not _valid_positive_finite(min_pcie):
            raise ValueError(f"topology min_pcie_bw_gbps must be finite and > 0, got {min_pcie!r}")
        n_g = topology.gpu_count
        ring_factor = 2.0 * (n_g - 1) / float(n_g)
        comm_bytes = exec_layers * 2 * profile.n_hidden * 2 * ring_factor
        comm_time_s = comm_bytes / (min_pcie * 1.0e9)
        comm_time_s += exec_layers * 2.0 * 1.5e-6
    else:
        comm_time_s = 0.0
    if not math.isfinite(comm_time_s) or comm_time_s < 0.0:
        raise ValueError(f"derived comm_time_s must be finite and >= 0, got {comm_time_s!r}")
    eff_mem_time_s = meas_mem_time_s if eff_basis == "measured_calibration" else spec_mem_time_s
    info_ring_decode_tps = 1.0 / (eff_mem_time_s + comm_time_s)

    # Pure prefill roofline: compute bound vs exact whole-prompt weight amortization + causal KV
    # (fixed tile_reuse=64 heuristic kept strictly OUT of the grade in informational_estimates).
    flops_per_tok = 2.0 * float(profile.active_params)
    exact_prefill_bytes_per_tok = (float(profile.active_weight_bytes) / float(prompt_tokens)) + float(prefill_kv_bytes)
    if not _valid_positive_finite(flops_per_tok) or not _valid_positive_finite(exact_prefill_bytes_per_tok):
        raise ValueError("derived prefill divisors must be finite and > 0")
    compute_tps = (eff_tflops * 1.0e12) / flops_per_tok
    spec_bw_prefill_tps = (spec_eff_bw_gbps * 1.0e9) / exact_prefill_bytes_per_tok
    spec_p512_ceiling = min(compute_tps, spec_bw_prefill_tps)
    if has_cal:
        meas_bw_prefill_tps = (measured_eff_bw_gbps * 1.0e9) / exact_prefill_bytes_per_tok
        measured_p512_ceiling = min(compute_tps, meas_bw_prefill_tps)
    else:
        measured_p512_ceiling = 0.0
    p512_ceiling = measured_p512_ceiling if eff_basis == "measured_calibration" else spec_p512_ceiling

    tile64_bytes_per_tok = (float(profile.active_weight_bytes) / float(min(prompt_tokens, 64))) + float(prefill_kv_bytes)
    info_tile64_prefill_tps = min(compute_tps, (eff_bw_gbps * 1.0e9) / tile64_bytes_per_tok)

    checked_vals: List[Tuple[str, float]] = [
        ("p512_ceiling", p512_ceiling),
        ("tg128_ceiling", tg128_ceiling),
        ("spec_p512_ceiling", spec_p512_ceiling),
        ("spec_tg128_ceiling", spec_tg128_ceiling),
        ("info_ring_decode_tps", info_ring_decode_tps),
        ("info_tile64_prefill_tps", info_tile64_prefill_tps),
    ]
    if has_cal:
        checked_vals.extend(
            [
                ("measured_p512_ceiling", measured_p512_ceiling),
                ("measured_tg128_ceiling", measured_tg128_ceiling),
            ]
        )
    for label, val in checked_vals:
        if not _valid_positive_finite(val):
            raise ValueError(f"derived ceiling {label} must be finite and > 0, got {val!r}")

    cal_note = (
        "Measured D2D calibration: RTX 3090 835 GB/s (spec 936 GB/s), "
        "RTX 5060 Ti 386-390 GB/s nominal 388 GB/s (spec 448 GB/s)"
        if has_cal
        else "Measured D2D calibration unavailable for one or more devices in topology"
    )

    return HardwareCeiling(
        topology_id=topology.topology_id,
        model_id=profile.model_id,
        p512_ceiling_tps=p512_ceiling,
        tg128_ceiling_tps=tg128_ceiling,
        active_weight_bytes=profile.active_weight_bytes,
        kv_read_bytes_per_tok=decode_kv_bytes,
        effective_vram_bw_gbps=eff_bw_gbps,
        effective_fp16_tflops=eff_tflops,
        comm_overhead_us_per_tok=comm_time_s * 1.0e6,
        prefill_kv_bytes_per_tok=prefill_kv_bytes,
        kv_format=eff_kv,
        prefill_prompt_tokens=prompt_tokens,
        decode_prompt_tokens=decode_prompt_tokens,
        decode_gen_tokens=decode_gen_tokens,
        effective_kv_storage=storage_kv,
        info_kv_label=info_kv,
        bw_basis=eff_basis,
        spec_vram_bw_gbps=spec_eff_bw_gbps,
        spec_p512_ceiling_tps=spec_p512_ceiling,
        spec_tg128_ceiling_tps=spec_tg128_ceiling,
        measured_vram_bw_gbps=measured_eff_bw_gbps,
        measured_p512_ceiling_tps=measured_p512_ceiling,
        measured_tg128_ceiling_tps=measured_tg128_ceiling,
        measured_calibration_available=has_cal,
        calibration_note=cal_note,
        informational_ring_decode_tps=info_ring_decode_tps,
        informational_tile64_prefill_tps=info_tile64_prefill_tps,
        active_params=float(profile.active_params),
    )


# ---------------------------------------------------------------------------
# Verified maya-core --serve CLI builder, validator, and stdin protocol driver
# ---------------------------------------------------------------------------


def _normalize_binary_arg(binary: str | Path) -> str:
    """Preserve explicit relative paths like './engine' without stripping './' or PATH search."""
    if isinstance(binary, str):
        raw = binary.strip()
        if not raw:
            raise ValueError("maya-core binary path must be non-empty")
        return raw
    if isinstance(binary, Path):
        raw = str(binary).strip()
        if not raw:
            raise ValueError("maya-core binary path must be non-empty")
        return raw
    raise ValueError(f"invalid binary argument: {binary!r}")


def _validate_launcher_prefix_tokens(parts: Sequence[str]) -> None:
    """Allow ONLY [executable] or [interpreter, script]; reject benchmark or CLI flags in prefix."""
    if len(parts) not in (1, 2):
        raise ValueError(
            f"maya-core launcher prefix must be [executable] or [interpreter, script], "
            f"got {len(parts)} token(s): {list(parts)!r}"
        )
    all_known_flags = VERIFIED_SERVE_FLAGS_BOOL | VERIFIED_SERVE_FLAGS_VALUE | FORBIDDEN_SERVE_FLAGS
    for idx, tok in enumerate(parts):
        s = str(tok)
        if not s.strip() or "\n" in s or "\r" in s:
            raise ValueError(f"invalid empty or multiline token at launcher prefix index {idx}: {tok!r}")
        st = s.strip()
        if st.startswith("-") or st.split("=", 1)[0] in all_known_flags:
            raise ValueError(
                f"benchmark or CLI flags are forbidden inside launcher prefix (index {idx}: {tok!r}); "
                "use [executable] or [interpreter, script] only"
            )


def _normalize_binary_prefix(binary: str | Path | Sequence[str]) -> List[str]:
    """Normalize a binary path or 2-token launcher prefix ([executable] or [interpreter, script])."""
    if isinstance(binary, (str, Path)):
        parts = [_normalize_binary_arg(binary)]
        _validate_launcher_prefix_tokens(parts)
        return parts
    if isinstance(binary, Sequence) and not isinstance(binary, (bytes, bytearray)):
        parts = [_normalize_binary_arg(tok) for tok in binary]
        _validate_launcher_prefix_tokens(parts)
        return parts
    raise ValueError(f"invalid binary argument: {binary!r}")


def _is_explicit_binary_path(binary: str) -> bool:
    """True when binary contains a path separator (e.g. './engine', '/abs/maya-core')."""
    return (os.path.sep in binary) or (os.altsep is not None and os.altsep in binary)


def _canonical_kv_token(val: str) -> str:
    """Normalize a KV format token mirroring maya-core/q4_kv_config.h."""
    v = val.strip().lower()
    if v in ("f16", "fp16"):
        return "f16"
    if v == "f32":
        return "f32"
    if v in ("q8", "int8"):
        return "q8"
    if v in ("q4_0", "q4"):
        return "q4_0"
    if v in ("nvfp4", "mla_fp4", "mlafp4"):
        return "nvfp4"
    if v == "rq4":
        return "rq4"
    if v == "seal4":
        return "seal4"
    if len(v) == 6 and v.startswith("kvarn") and "2" <= v[5] <= "8":
        return v
    raise ValueError(f"invalid KV token {val!r}")


def _kvarn_bits(canon_kv: str) -> int:
    if len(canon_kv) == 6 and canon_kv.startswith("kvarn") and "2" <= canon_kv[5] <= "8":
        return int(canon_kv[5])
    return 0


def _valid_kvarn_pair(kb: int, vb: int) -> bool:
    """Mirror q4::kvarn_pair() default build policy in maya-core/q4_kv_config.h."""
    if kb < 2 or kb > 8 or vb < 2 or vb > 8:
        return False
    return (
        kb == vb
        or kb == vb + 1
        or (kb == 8 and vb in (5, 6))
        or (kb == 7 and vb == 5)
        or (kb == 6 and vb == 4)
    )


def _parse_strict_int(val: str, lo: int, hi: int, flag: str) -> int:
    """Parse an exact ASCII integer with zero leading/trailing whitespace (mirrors std::from_chars)."""
    if not val or "\n" in val or "\r" in val or val != val.strip() or not _STRICT_INT_RE.fullmatch(val):
        raise ValueError(f"invalid {flag} {val!r}: expected exact ASCII integer in {lo}..{hi} without whitespace")
    n = int(val)
    if n < lo or n > hi:
        raise ValueError(f"invalid {flag} {val!r}: must be in {lo}..{hi}")
    return n


def _parse_strict_float(val: str, flag: str) -> float:
    """Parse an exact ASCII C-style floating-point literal with no whitespace or underscores."""
    if (
        not val
        or "\n" in val
        or "\r" in val
        or val != val.strip()
        or "_" in val
        or not _STRICT_FLOAT_RE.fullmatch(val)
    ):
        raise ValueError(f"invalid {flag} {val!r}: expected exact ASCII decimal number without whitespace or underscores")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"invalid {flag} {val!r}: must be finite")
    return fval


def _require_strict_int_param(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"invalid {name} {val!r}: expected exact integer (no bool or float rounding)")
    return int(val)


def validate_maya_core_serve_cmd(cmd: Sequence[str], *, prefix_len: int = 1) -> None:
    """Validate that argv uses ONLY verified maya-core --serve flags, values, and dependencies.

    Mirrors maya-core/q4_main.cpp parse_args() + runtime dependency checks and
    maya-core/q4_kv_config.h kv_options::set()/resolve().
    Rejects non-existent flags (--port, --tp, --bench, --drafting dspark, etc.),
    benchmark flags smuggled inside the launcher prefix, underscore floats, and
    trailing newlines in GPU/layer lists. Distinguishes omitted --backend (auto GPU)
    from explicit --backend cpu.
    """
    if prefix_len not in (1, 2) or not cmd or len(cmd) < prefix_len:
        raise ValueError("maya-core command must start with [executable] or [interpreter, script]")
    _validate_launcher_prefix_tokens([str(cmd[idx]) for idx in range(prefix_len)])

    has_serve = False
    has_model = False
    backend: Optional[str] = None  # None = omitted (auto GPU selection); explicit "cpu" is distinct
    gpus_wanted: List[int] = []
    max_context = 0
    base_k = "f16"
    base_v = "f16"
    k_override: Optional[str] = None
    v_override: Optional[str] = None
    kv_tail: Optional[int] = None
    kv_fit_iters = 16
    drafting = "auto"
    require_mtp = False
    dflash2 = False
    draft_model = ""
    draft_window = 0
    dflash_tree = 0
    mtp_path = ""
    layer_split_vals: Optional[List[int]] = None

    i = prefix_len
    while i < len(cmd):
        tok = str(cmd[i])
        if tok in FORBIDDEN_SERVE_FLAGS or tok.split("=", 1)[0] in FORBIDDEN_SERVE_FLAGS:
            raise ValueError(f"forbidden non-existent maya-core flag: {tok!r}")
        if "=" in tok and tok.startswith("-"):
            raise ValueError(f"maya-core flags take separate values, not '=' syntax: {tok!r}")

        if tok in VERIFIED_SERVE_FLAGS_BOOL:
            if tok == "--serve":
                has_serve = True
            elif tok == "--require-mtp":
                require_mtp = True
            elif tok == "--prefix-sharing":
                if i + 1 < len(cmd) and not str(cmd[i + 1]).startswith("-"):
                    pv = str(cmd[i + 1])
                    if pv not in ("on", "off", "1", "0", "true", "false"):
                        raise ValueError(f"invalid --prefix-sharing {pv!r}: expected on or off")
                    i += 2
                    continue
            i += 1
            continue

        if tok in VERIFIED_SERVE_FLAGS_VALUE:
            if i + 1 >= len(cmd):
                raise ValueError(f"flag {tok!r} requires a value")
            val = str(cmd[i + 1])
            if tok in ("--model", "--gguf", "-m"):
                if not val.strip():
                    raise ValueError(f"{tok} requires a non-empty model path")
                has_model = True
            elif tok == "--backend":
                if val not in VERIFIED_BACKEND_VALUES:
                    raise ValueError(f"invalid --backend {val!r}; expected one of {sorted(VERIFIED_BACKEND_VALUES)}")
                backend = val
            elif tok == "--gpus":
                if "\n" in val or "\r" in val or not _GPU_LIST_RE.fullmatch(val):
                    raise ValueError(f"invalid --gpus {val!r}; expected ASCII comma-separated card ids like 0 or 0,1")
                parts = val.split(",")
                for p in parts:
                    if len(p) > 6:
                        raise ValueError(f"invalid --gpus {val!r}: card id {p!r} too long")
                gpus_wanted = [int(p) for p in parts]
            elif tok in ("--max-context", "--ctx"):
                max_context = _parse_strict_int(val, 16, 2147483647, tok)
            elif tok == "--kv":
                if val not in VERIFIED_KV_VALUES:
                    raise ValueError(f"invalid --kv {val!r}; expected one of {sorted(VERIFIED_KV_VALUES)}")
                if val == "k8v4":
                    base_k, base_v = "q8", "q4_0"
                else:
                    c = _canonical_kv_token(val)
                    base_k = base_v = c
            elif tok in ("--k", "-k", "--v", "-v"):
                if val == "k8v4" or val not in VERIFIED_KV_VALUES:
                    raise ValueError(
                        f"invalid {tok} {val!r}; k8v4 is only valid with --kv, expected one of "
                        f"{sorted(VERIFIED_KV_VALUES - {'k8v4'})}"
                    )
                c = _canonical_kv_token(val)
                if tok in ("--k", "-k"):
                    k_override = c
                else:
                    v_override = c
            elif tok in ("--kv-tail", "--kv-tail-tokens"):
                t_n = _parse_strict_int(val, 0, 2147483647, tok)
                if t_n % 128 != 0:
                    raise ValueError(f"invalid {tok} {val!r}: must be a nonnegative multiple of 128")
                kv_tail = t_n
            elif tok == "--kv-kvarn-iters":
                if val not in ("8", "16"):
                    raise ValueError(f"invalid --kv-kvarn-iters {val!r}: must be 8 or 16")
                kv_fit_iters = int(val)
            elif tok == "--kv-streaming":
                if val not in ("on", "off", "auto"):
                    raise ValueError(f"invalid --kv-streaming {val!r}: expected on, off or auto")
            elif tok == "--kv-resident":
                _parse_strict_int(val, 0, 2147483644, tok)
            elif tok in ("--kv-prefetch", "--kv-host-dma", "--kv-host-register"):
                if val not in ("on", "off"):
                    raise ValueError(f"invalid {tok} {val!r}: expected on or off")
            elif tok == "--kv-warm-cache-mib":
                _parse_strict_int(val, 0, 2147483647, tok)
            elif tok == "--kv-cold-dir":
                if not val.strip():
                    raise ValueError("--kv-cold-dir requires a non-empty directory path")
            elif tok == "--prompt-cache":
                _parse_strict_int(val, 0, 64, tok)
            elif tok == "--drafting":
                if val not in VERIFIED_DRAFTING_VALUES:
                    raise ValueError(
                        f"invalid --drafting {val!r}; expected one of {sorted(VERIFIED_DRAFTING_VALUES)} "
                        "(use --dspark FILE for DSpark, never --drafting dspark)"
                    )
                drafting = val
            elif tok == "--draft":
                if val != "dflash2":
                    raise ValueError(f"invalid --draft {val!r}; only 'dflash2' is supported")
                dflash2 = True
            elif tok == "--draft-model":
                if not val.strip():
                    raise ValueError("--draft-model requires a non-empty GGUF path")
                draft_model = val
            elif tok == "--spec":
                draft_window = _parse_strict_int(val, 2, 8, tok)
            elif tok == "--dflash-tree":
                dflash_tree = _parse_strict_int(val, 0, 4, tok)
            elif tok in ("--spec-min-p", "--draft-floor"):
                fval = _parse_strict_float(val, tok)
                if fval < 0.0 or fval > 1.0:
                    raise ValueError(f"invalid {tok} {val!r}: must be finite in 0..1")
            elif tok == "--parallel":
                _parse_strict_int(val, 1, 1024, tok)
            elif tok == "--prefill-chunk":
                _parse_strict_int(val, 1, 2147483647, tok)
            elif tok == "--prefill":
                if val != "auto":
                    _parse_strict_int(val, 1, 2147483647, tok)
            elif tok in ("--cpu-threads", "--threads"):
                _parse_strict_int(val, 1, 4096, tok)
            elif tok == "--layer-split":
                if val == "auto":
                    layer_split_vals = []
                else:
                    if "\n" in val or "\r" in val or not _GPU_LIST_RE.fullmatch(val):
                        raise ValueError(
                            f"invalid --layer-split {val!r}: expected 'auto' or comma-separated ASCII layer counts"
                        )
                    parts = val.split(",")
                    for p in parts:
                        if len(p) > 6:
                            raise ValueError(f"invalid --layer-split {val!r}: count {p!r} too long")
                    layer_split_vals = [int(p) for p in parts]
            elif tok == "--reserve-gb":
                if not val.strip() or "\n" in val or "\r" in val:
                    raise ValueError("--reserve-gb requires a valid single-line value")
                for part in val.split(","):
                    rv = _parse_strict_float(part, "--reserve-gb")
                    if rv < 0.0:
                        raise ValueError(f"invalid --reserve-gb {val!r}: must be finite and >= 0")
            elif tok == "--eos":
                if "\n" in val or "\r" in val or not _GPU_LIST_RE.fullmatch(val):
                    raise ValueError(f"invalid --eos {val!r}: expected comma-separated ASCII nonnegative token ids")
                for part in val.split(","):
                    _parse_strict_int(part, 0, 2147483647, "--eos")
            elif tok == "--prefix-block-tokens":
                _parse_strict_int(val, 16, 256, tok)
            elif tok == "--mtp":
                if not val.strip():
                    raise ValueError("--mtp requires a non-empty file path")
                mtp_path = val
            elif tok in ("--profile", "--dfly2", "--dspark", "--ple", "--mmproj", "--draft-ids", "--cal-file"):
                if not val.strip():
                    raise ValueError(f"{tok} requires a non-empty file path")
            i += 2
            continue

        raise ValueError(f"unverified or unsupported maya-core --serve flag: {tok!r}")

    if not has_serve:
        raise ValueError("maya-core command must include --serve")
    if not has_model:
        raise ValueError("maya-core command must include --model <path>")

    # Cross-flag dependency checks mirroring maya-core/q4_main.cpp:1086-1098, 1502-1510, 1585-1589, 2497.
    if backend == "cuda+sycl":
        if gpus_wanted and len(gpus_wanted) != 2:
            raise ValueError("--backend cuda+sycl needs one CUDA and one SYCL device")
        if (
            not layer_split_vals
            or len(layer_split_vals) > 2
            or any(v <= 0 for v in layer_split_vals)
        ):
            raise ValueError("--backend cuda+sycl needs --layer-split with a positive boundary or two positive counts")
    else:
        seen_gpus: set[int] = set()
        for gid in gpus_wanted:
            if gid in seen_gpus:
                raise ValueError(f"--gpus: card {gid} is named twice")
            seen_gpus.add(gid)

    if require_mtp and (drafting == "off" or dflash2):
        raise ValueError("--require-mtp conflicts with --drafting off or --draft dflash2")
    if dflash_tree > 0 and (not dflash2 or len(gpus_wanted) > 1):
        raise ValueError("--dflash-tree needs --draft dflash2 on one GPU")
    explicit_drafting = (drafting in ("on", "mtp", "lookup", "mtp+lookup")) or bool(mtp_path)
    if (dflash2 != bool(draft_model)) or (draft_window > 0 and not dflash2 and not explicit_drafting):
        raise ValueError("use --draft dflash2 --draft-model GGUF [--spec 2..8] together")
    if dflash2 and (bool(mtp_path) or drafting not in ("auto", "off", "lookup")):
        raise ValueError("DFlash2 cannot be combined with MTP drafting")

    # KV configuration resolution mirroring maya-core/q4_kv_config.h kv_options::resolve().
    key_kv = k_override or base_k
    val_kv = v_override or base_v
    kb = _kvarn_bits(key_kv)
    vb = _kvarn_bits(val_kv)
    if kb or vb:
        if not kb or not vb:
            raise ValueError("KVarN requires both --k and --v to use KVarN")
        if not _valid_kvarn_pair(kb, vb):
            raise ValueError(f"unsupported KVarN pair {key_kv}/{val_kv}")
    elif key_kv != val_kv and not (key_kv == "q8" and val_kv == "q4_0"):
        raise ValueError(f"unsupported KV pair {key_kv}/{val_kv}")
    if kv_fit_iters not in (8, 16):
        raise ValueError("KVarN fit requires 8 or 16 iterations")
    eff_ctx = max_context if max_context > 0 else ENGINE_DEFAULT_MAX_CONTEXT
    eff_tail = kv_tail if kv_tail is not None else (128 if kb else 0)
    if eff_tail < 0 or eff_tail % 128 != 0 or eff_tail > eff_ctx:
        raise ValueError(f"KV tail {eff_tail} must be a nonnegative multiple of 128 within context {eff_ctx}")
    if eff_tail > 0 and key_kv in ("f16", "f32"):
        raise ValueError("a nonzero KV tail requires quantized KV")
    # Mirror maya-core/q4_main.cpp:303, 1500-1510, 1585-1589:
    # Default --backend is "cpu"; auto-GPU selection happens ONLY when --backend is omitted AND --gpus is given!
    # Explicit --backend cpu (or sycl/metal/cuda+sycl) and omitted --backend without --gpus cannot run packed KV.
    effective_backend_is_cpu = (backend == "cpu") or (backend is None and not gpus_wanted)
    if (
        eff_tail > 0
        or kb > 0
        or val_kv == "q4_0"
        or key_kv in ("q4_0", "nvfp4", "rq4", "seal4")
    ):
        if effective_backend_is_cpu or (backend is not None and backend not in ("cuda", "hip")):
            raise ValueError(
                "KVarN, q4_0, k8v4, nvfp4, rq4, seal4 and FP16 tails require --backend cuda or hip "
                "(omitted --backend without --gpus defaults to cpu)"
            )


def _resolve_serve_cmd_context_cap(
    cmd: Sequence[str],
    *,
    prefix_len: int = 1,
    trained_context: Optional[int] = None,
) -> int:
    """Resolve the engine's effective context cap from serve_cmd (q4_main.cpp:275,2405-2409; module_backend.cpp:1053-1059).

    When --max-context / --ctx is omitted, the engine caps context at min(32768, trained_context) <= 32768.
    """
    raw_ctx = _extract_cmd_flag_value(cmd, ("--max-context", "--ctx"), prefix_len=prefix_len)
    if raw_ctx is not None:
        return _parse_strict_int(raw_ctx, 16, 2147483647, "--max-context")
    if trained_context is not None and type(trained_context) is int and trained_context > 0:  # noqa: E721
        return max(16, min(ENGINE_DEFAULT_MAX_CONTEXT, int(trained_context)))
    return ENGINE_DEFAULT_MAX_CONTEXT


def _resolve_cmd_effective_kv(cmd: Sequence[str], *, prefix_len: int = 1) -> Tuple[str, bool]:
    """Resolve effective KV format from serve_cmd honoring --kv, --k/-k, --v/-v, and --kv-tail."""
    base_k = "f16"
    base_v = "f16"
    k_override: Optional[str] = None
    v_override: Optional[str] = None
    kv_tail: Optional[int] = None
    explicit = False

    i = prefix_len
    while i < len(cmd):
        tok = str(cmd[i])
        if tok in ("--kv", "--k", "-k", "--v", "-v", "--kv-tail", "--kv-tail-tokens") and i + 1 < len(cmd):
            val = str(cmd[i + 1])
            explicit = True
            if tok == "--kv":
                if val == "k8v4":
                    base_k, base_v = "q8", "q4_0"
                else:
                    c = _canonical_kv_token(val)
                    base_k = base_v = c
            elif tok in ("--k", "-k"):
                k_override = _canonical_kv_token(val)
            elif tok in ("--v", "-v"):
                v_override = _canonical_kv_token(val)
            elif tok in ("--kv-tail", "--kv-tail-tokens"):
                kv_tail = _parse_strict_int(val, 0, 2147483647, tok)
            i += 2
            continue
        i += 1

    key_kv = k_override or base_k
    val_kv = v_override or base_v
    if key_kv == "q8" and val_kv == "q4_0":
        eff = "k8v4"
    elif key_kv == val_kv:
        eff = key_kv
    else:
        eff = f"{key_kv}/{val_kv}"
    if kv_tail is not None:
        eff = f"{eff}:tail{kv_tail}"
    return eff, explicit


def build_maya_core_serve_cmd(
    binary: str | Path | Sequence[str],
    model_path: str | Path,
    *,
    backend: str = "cuda",
    gpus: Optional[Sequence[int] | str] = None,
    max_context: int = 4096,
    kv: str = "q8",
    kv_tail: Optional[int] = None,
    prompt_cache: int = 0,
    profile: Optional[str | Path] = None,
    repeatable: bool = False,
    drafting: Optional[str] = None,
    require_mtp: bool = False,
    dfly2: Optional[str | Path] = None,
    dspark: Optional[str | Path] = None,
    draft_dflash2_model: Optional[str | Path] = None,
    spec: Optional[int] = None,
    spec_min_p: Optional[float] = None,
    reserve_gb: Optional[str] = None,
    layer_split: Optional[str] = None,
    parallel: Optional[int] = None,
    prefill_chunk: Optional[int] = None,
    kv_streaming: Optional[str] = None,
    kv_resident: Optional[int] = None,
    eos: Optional[Sequence[int] | str] = None,
    ignore_cal: bool = False,
) -> List[str]:
    """Construct and validate a maya-core --serve argv using verified flags only."""
    bin_prefix = _normalize_binary_prefix(binary)
    cmd: List[str] = [
        *bin_prefix,
        "--serve",
        "--model",
        str(model_path),
        "--backend",
        str(backend),
    ]
    if gpus is not None:
        if isinstance(gpus, str):
            if "\n" in gpus or "\r" in gpus:
                raise ValueError(f"invalid --gpus {gpus!r}: newlines are not allowed")
            gpu_str = gpus
        else:
            gpu_str = ",".join(str(_require_strict_int_param(g, "gpus")) for g in gpus)
        if gpu_str:
            cmd.extend(["--gpus", gpu_str])
    if max_context is not None:
        cmd.extend(["--max-context", str(_require_strict_int_param(max_context, "max_context"))])
    raw_kv_arg = str(kv).strip()
    eff_kv_tail = kv_tail
    if ":tail" in raw_kv_arg.lower():
        m_tail = re.search(r":tail([0-9]+)", raw_kv_arg, re.I)
        if m_tail:
            parsed_tail = int(m_tail.group(1))
            if eff_kv_tail is not None and int(eff_kv_tail) != parsed_tail:
                raise ValueError(
                    f"conflicting kv_tail={eff_kv_tail} vs tail suffix in kv={raw_kv_arg!r}"
                )
            eff_kv_tail = parsed_tail
            raw_kv_arg = raw_kv_arg.split(":", 1)[0]
    cmd.extend(["--kv", raw_kv_arg])
    if eff_kv_tail is not None:
        cmd.extend(["--kv-tail", str(_require_strict_int_param(eff_kv_tail, "kv_tail"))])
    cmd.extend(["--prompt-cache", str(_require_strict_int_param(prompt_cache, "prompt_cache"))])
    if profile is not None and str(profile).strip():
        cmd.extend(["--profile", str(profile)])
    if repeatable:
        cmd.append("--repeatable")
    if drafting is not None and str(drafting).strip():
        cmd.extend(["--drafting", str(drafting)])
    if require_mtp:
        cmd.append("--require-mtp")
    if dfly2 is not None and str(dfly2).strip():
        cmd.extend(["--dfly2", str(dfly2)])
    if dspark is not None and str(dspark).strip():
        cmd.extend(["--dspark", str(dspark)])
    if draft_dflash2_model is not None and str(draft_dflash2_model).strip():
        cmd.extend(["--draft", "dflash2", "--draft-model", str(draft_dflash2_model)])
    if spec is not None:
        cmd.extend(["--spec", str(_require_strict_int_param(spec, "spec"))])
    if spec_min_p is not None:
        # Validate BEFORE formatting so values like 1.00001 cannot round into 1.0 before validation!
        if isinstance(spec_min_p, bool) or not isinstance(spec_min_p, (int, float)):
            raise ValueError(f"invalid --spec-min-p {spec_min_p!r}: expected finite number in 0..1")
        smp = float(spec_min_p)
        if not math.isfinite(smp) or smp < 0.0 or smp > 1.0:
            raise ValueError(f"invalid --spec-min-p {spec_min_p!r}: must be finite in 0..1")
        cmd.extend(["--spec-min-p", f"{smp:.6g}"])
    if reserve_gb is not None and str(reserve_gb).strip():
        cmd.extend(["--reserve-gb", str(reserve_gb)])
    if layer_split is not None and str(layer_split).strip():
        cmd.extend(["--layer-split", str(layer_split)])
    if parallel is not None:
        par = _require_strict_int_param(parallel, "--parallel")
        if par < 1 or par > 1024:
            raise ValueError(f"invalid --parallel {parallel!r}: must be an integer in 1..1024")
        if par > 1:
            cmd.extend(["--parallel", str(par)])
    if prefill_chunk is not None:
        cmd.extend(["--prefill-chunk", str(_require_strict_int_param(prefill_chunk, "prefill_chunk"))])
    if kv_streaming is not None and str(kv_streaming).strip():
        cmd.extend(["--kv-streaming", str(kv_streaming)])
    if kv_resident is not None:
        cmd.extend(["--kv-resident", str(_require_strict_int_param(kv_resident, "kv_resident"))])
    if eos is not None:
        if isinstance(eos, str):
            if "\n" in eos or "\r" in eos:
                raise ValueError(f"invalid --eos {eos!r}: newlines are not allowed")
            eos_str = eos
        else:
            eos_str = ",".join(str(_require_strict_int_param(e, "eos")) for e in eos)
        if eos_str.strip():
            cmd.extend(["--eos", eos_str.strip()])
    if ignore_cal:
        cmd.append("--ignore-cal")

    validate_maya_core_serve_cmd(cmd, prefix_len=len(bin_prefix))
    return cmd


def format_gen_command(
    max_new: int,
    prompt_ids: Sequence[int],
    *,
    temperature: float = 0.0,
    cold: bool = True,
    rid: Optional[int] = None,
    logit_bias: Optional[Mapping[int, float]] = None,
    extra_keys: Optional[Mapping[str, str]] = None,
) -> str:
    """Format a verified maya-core --serve GEN stdin command line."""
    if int(max_new) < 1:
        raise ValueError(f"max_new must be >= 1, got {max_new!r}")
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if not math.isfinite(float(temperature)):
        raise ValueError(f"temperature must be finite, got {temperature!r}")

    temp_str = "0" if float(temperature) == 0.0 else f"{float(temperature):g}"
    parts: List[str] = ["GEN", str(int(max_new))]
    if rid is not None:
        parts.append(f"rid={int(rid)}")
    parts.append(f"temperature={temp_str}")
    parts.append(f"cold={'1' if cold else '0'}")
    if logit_bias:
        bias_items = ",".join(f"{int(tid)}:{float(b):g}" for tid, b in sorted(logit_bias.items()))
        parts.append(f"logit_bias={bias_items}")
    if extra_keys:
        for k, v in extra_keys.items():
            parts.append(f"{k}={v}")
    ids_csv = ",".join(str(int(tid)) for tid in prompt_ids)
    parts.append(ids_csv)
    return " ".join(parts)


@dataclass(frozen=True)
class ServeProtocolResult:
    """Parsed result of one GEN request executed over maya-core --serve stdio.

    Note on DONE trailing counters (maya-core/q4_serve.cpp):
      - reused: prompt-cache reused tokens (must be 0 on cold requests)
      - cache_hits / cache_lookups: expert VRAM/RAM cache hits & lookups (0 <= hits <= lookups)
    """

    ready_context: int
    info: Mapping[str, Any]
    vram_lines: Tuple[str, ...]
    tokens: Tuple[int, ...]
    generated: int
    prompt_tokens: int
    prompt_ms: float
    decode_ms: float
    prefill_tps: float
    decode_tps: float
    finish: str
    drafts_accepted: int
    drafts_offered: int
    draft_acceptance_rate: Optional[float]
    reused: int
    cache_hits: int
    cache_lookups: int
    dp_fields: Mapping[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    rid: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ready_context": self.ready_context,
            "generated": self.generated,
            "prompt_tokens": self.prompt_tokens,
            "prompt_ms": round(self.prompt_ms, 3),
            "decode_ms": round(self.decode_ms, 3),
            "prefill_tps": round(self.prefill_tps, 2),
            "decode_tps": round(self.decode_tps, 2),
            "finish": self.finish,
            "drafts_accepted": self.drafts_accepted,
            "drafts_offered": self.drafts_offered,
            "draft_acceptance_rate": (
                round(self.draft_acceptance_rate, 4) if self.draft_acceptance_rate is not None else None
            ),
            "reused": self.reused,
            "cache_hits": self.cache_hits,
            "cache_lookups": self.cache_lookups,
            "tokens_count": len(self.tokens),
            "error": self.error,
        }
        if self.rid is not None:
            out["rid"] = self.rid
        return out


_INFO_SINGLE_VALUE_KEYS = frozenset(
    (
        "engine_kind",
        "arch",
        "backend",
        "kv",
        "gpus",
        "context",
        "repeatable",
        "spec",
        "mtp",
        "lookup",
        "eos",
        "layers",
        "block_count",
        "hidden",
        "n_embd",
        "embedding_length",
    )
)


def _is_info_layer_alias(key: str) -> bool:
    return key in ("layers", "block_count") or key.endswith(".block_count")


def _is_info_hidden_alias(key: str) -> bool:
    return key in ("hidden", "n_embd", "embedding_length") or key.endswith(".embedding_length")


def _parse_kv_fields(tokens: Sequence[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tok in tokens:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if _STRICT_INT_RE.fullmatch(v):
            out[k] = int(v)
        elif _STRICT_FLOAT_RE.fullmatch(v):
            f = float(v)
            out[k] = f if math.isfinite(f) else v
        else:
            out[k] = v
    return out


def _merge_info_tokens_checked(info: Dict[str, Any], tokens: Sequence[str], *, line: str) -> None:
    """Merge INFO key=value tokens while rejecting contradictory duplicates and dimension aliases."""
    for tok in tokens:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        parsed: Any
        if _STRICT_INT_RE.fullmatch(v):
            parsed = int(v)
        elif _STRICT_FLOAT_RE.fullmatch(v):
            f = float(v)
            parsed = f if math.isfinite(f) else v
        else:
            parsed = v

        is_single = k in _INFO_SINGLE_VALUE_KEYS or _is_info_layer_alias(k) or _is_info_hidden_alias(k)
        if is_single and k in info and info[k] != parsed:
            raise ValueError(
                f"contradictory repeated INFO key {k!r}: {info[k]!r} vs {parsed!r} in line {line!r}"
            )
        if _is_info_layer_alias(k):
            for prev_k, prev_v in info.items():
                if _is_info_layer_alias(prev_k) and prev_v != parsed:
                    raise ValueError(
                        f"contradictory INFO layer dimension aliases: {prev_k}={prev_v!r} vs {k}={parsed!r} "
                        f"in line {line!r}"
                    )
        if _is_info_hidden_alias(k):
            for prev_k, prev_v in info.items():
                if _is_info_hidden_alias(prev_k) and prev_v != parsed:
                    raise ValueError(
                        f"contradictory INFO hidden dimension aliases: {prev_k}={prev_v!r} vs {k}={parsed!r} "
                        f"in line {line!r}"
                    )
        info[k] = parsed


_DP_INT_KEYS = frozenset(("kept", "offered", "ds_kept", "ds_offered", "lk_kept", "lk_offered", "rounds"))


def _require_dp_int(dp_fields: Mapping[str, Any], key: str, context: str = "DP") -> int:
    val = dp_fields[key]
    if type(val) is not int:  # noqa: E721
        raise ValueError(f"malformed {context} field {key}={val!r}: expected exact integer (no floats like 1.5)")
    return val


def parse_vram_lines(vram_lines: Sequence[str]) -> List[Dict[str, Any]]:
    """Parse VRAM dev=... lines from a maya-core --serve transcript."""
    parsed: List[Dict[str, Any]] = []
    for raw in vram_lines:
        parts = raw.strip().split()
        if not parts or parts[0] != "VRAM":
            continue
        fields = _parse_kv_fields(parts[1:])
        parsed.append(fields)
    return parsed


def _parse_rid_token(parts: Sequence[str], tag: str, line: str) -> int:
    if len(parts) < 2 or not _NONNEG_INT_RE.fullmatch(parts[1]):
        raise ValueError(f"malformed multi-request {tag} line missing nonnegative integer rid: {line!r}")
    return int(parts[1])


def _parse_done_int(raw: str, name: str, line: str) -> int:
    if not _STRICT_INT_RE.fullmatch(raw):
        raise ValueError(f"malformed DONE {name}={raw!r} (expected integer) in line: {line!r}")
    return int(raw)


def _parse_done_float(raw: str, name: str, line: str) -> float:
    if not _STRICT_FLOAT_RE.fullmatch(raw):
        raise ValueError(f"malformed DONE {name}={raw!r} (expected ASCII float) in line: {line!r}")
    return float(raw)


def parse_serve_startup(
    lines: Iterable[str],
) -> Tuple[int, Dict[str, Any], Tuple[str, ...], bool]:
    """Parse maya-core --serve startup lines ONCE, rejecting out-of-request T/PP/DP/DONE lines."""
    ready_ctx = 0
    ready_seen = False
    multi = False
    info: Dict[str, Any] = {}
    vram_lines: List[str] = []

    for raw in lines:
        line = raw.rstrip("\r\n").strip()
        if not line:
            continue
        parts = line.split()
        tag = parts[0]
        if ready_seen:
            raise ValueError(f"unexpected line after READY in startup header: {line!r}")
        if tag == "INFO":
            _merge_info_tokens_checked(info, parts[1:], line=line)
        elif tag == "VRAM":
            vram_lines.append(line)
        elif tag == "ERR":
            msg = " ".join(parts[1:]) if len(parts) > 1 else "unknown startup error"
            raise RuntimeError(f"maya-core --serve emitted ERR during startup: {msg}")
        elif tag == "READY":
            if len(parts) < 2 or not _NONNEG_INT_RE.fullmatch(parts[1]):
                raise ValueError(f"malformed READY line: {line!r}")
            ready_ctx = int(parts[1])
            for p in parts[2:]:
                if p.startswith("multi="):
                    multi = True
            ready_seen = True
        elif tag in ("PP", "T", "DP", "DONE"):
            raise ValueError(f"out-of-request {tag} line received before READY: {line!r}")
        else:
            raise ValueError(f"unexpected startup line before READY: {line!r}")

    if not ready_seen:
        raise ValueError("startup header did not contain READY")
    return ready_ctx, info, tuple(vram_lines), multi


def parse_serve_request_slice(
    lines: Iterable[str],
    *,
    ready_ctx: int,
    info: Mapping[str, Any],
    vram_lines: Tuple[str, ...],
    multi: bool = False,
    expected_active_rids: Optional[Sequence[int]] = None,
) -> List[ServeProtocolResult]:
    """Parse post-READY request response lines without replaying startup headers."""
    results: List[ServeProtocolResult] = []
    active_rid_set = {int(r) for r in expected_active_rids} if expected_active_rids is not None else None
    completed_rids: set[int] = set()

    acc_tokens: Dict[Optional[int], List[int]] = {}
    acc_dp: Dict[Optional[int], Dict[str, Any]] = {}
    acc_err: Dict[Optional[int], Optional[str]] = {}

    def _check_multi_rid(rid_val: int, tag_name: str, raw_line: str) -> None:
        if rid_val in completed_rids:
            raise ValueError(
                f"unsolicited {tag_name} line for already-completed/retired rid={rid_val}: {raw_line!r}"
            )
        if active_rid_set is not None and rid_val not in active_rid_set:
            raise ValueError(f"unsolicited {tag_name} line for inactive rid={rid_val}: {raw_line!r}")

    for raw in lines:
        line = raw.rstrip("\r\n").strip()
        if not line:
            continue
        parts = line.split()
        tag = parts[0]

        if tag in ("INFO", "VRAM", "READY"):
            raise ValueError(f"unexpected startup tag {tag} inside request response: {line!r}")
        elif tag == "PP":
            if multi:
                rid = _parse_rid_token(parts, "PP", line)
                _check_multi_rid(rid, "PP", line)
        elif tag in ("LP", "STAT"):
            if multi:
                rid = _parse_rid_token(parts, tag, line)
                _check_multi_rid(rid, tag, line)
        elif tag == "T":
            rid = _parse_rid_token(parts, "T", line) if multi else None
            if multi and rid is not None:
                _check_multi_rid(rid, "T", line)
            off = 2 if multi else 1
            if len(parts) != off + 1:
                raise ValueError(f"malformed T line (expected {off + 1} columns, got {len(parts)}): {line!r}")
            if not _NONNEG_INT_RE.fullmatch(parts[off]):
                raise ValueError(f"malformed T line (token id must be a nonnegative ASCII integer): {line!r}")
            tok_id = int(parts[off])
            if tok_id > 2147483647:
                raise ValueError(f"malformed T line (token id out of int32 range): {line!r}")
            acc_tokens.setdefault(rid, []).append(tok_id)
        elif tag == "DP":
            rid = _parse_rid_token(parts, "DP", line) if multi else None
            if multi and rid is not None:
                _check_multi_rid(rid, "DP", line)
            off = 2 if multi else 1
            dp_parsed = _parse_kv_fields(parts[off:])
            for dk in _DP_INT_KEYS:
                if dk in dp_parsed:
                    _require_dp_int(dp_parsed, dk, context=f"DP ({line!r})")
            acc_dp.setdefault(rid, {}).update(dp_parsed)
        elif tag == "ERR":
            rid = _parse_rid_token(parts, "ERR", line) if multi else None
            if multi and rid is not None:
                _check_multi_rid(rid, "ERR", line)
            off = 2 if multi else 1
            acc_err[rid] = " ".join(parts[off:]) if len(parts) > off else "unknown error"
        elif tag == "DONE":
            rid = _parse_rid_token(parts, "DONE", line) if multi else None
            if multi and rid is not None:
                _check_multi_rid(rid, "DONE", line)
                completed_rids.add(rid)
                if active_rid_set is not None:
                    active_rid_set.discard(rid)
            off = 2 if multi else 1
            fields = parts[off:]
            if len(fields) < 5 or len(fields) > 10:
                raise ValueError(f"malformed DONE line (expected 5..10 fields, got {len(fields)}): {line!r}")
            cur_tokens = acc_tokens.pop(rid, [])
            cur_dp = acc_dp.pop(rid, {})
            cur_err = acc_err.pop(rid, None)

            generated = _parse_done_int(fields[0], "generated", line)
            prompt_tokens = _parse_done_int(fields[1], "prompt_tokens", line)
            prompt_ms = _parse_done_float(fields[2], "prompt_ms", line)
            decode_ms = _parse_done_float(fields[3], "decode_ms", line)
            finish = str(fields[4])
            drafts_accepted = (
                _parse_done_int(fields[5], "drafts_accepted", line)
                if len(fields) > 5
                else (_require_dp_int(cur_dp, "kept") if "kept" in cur_dp else 0)
            )
            drafts_offered = (
                _parse_done_int(fields[6], "drafts_offered", line)
                if len(fields) > 6
                else (_require_dp_int(cur_dp, "offered") if "offered" in cur_dp else 0)
            )
            reused = _parse_done_int(fields[7], "reused", line) if len(fields) > 7 else 0
            hits = _parse_done_int(fields[8], "cache_hits", line) if len(fields) > 8 else 0
            lookups = _parse_done_int(fields[9], "cache_lookups", line) if len(fields) > 9 else 0

            # Never attribute positive speed to errored, cancelled, negative-reused, or zero-prompt_ms requests.
            if cur_err is not None or finish == "cancel" or reused < 0 or reused > prompt_tokens:
                prefill_tps = 0.0
                decode_tps = 0.0
            else:
                read_tokens = prompt_tokens - reused
                if math.isfinite(prompt_ms) and prompt_ms > 0.0 and read_tokens > 0:
                    prefill_tps = read_tokens / prompt_ms * 1000.0
                else:
                    prefill_tps = 0.0
                decode_tps = (
                    (generated / decode_ms * 1000.0)
                    if (math.isfinite(decode_ms) and decode_ms > 0.0 and generated > 0)
                    else 0.0
                )

            acc_rate = (
                (drafts_accepted / float(drafts_offered))
                if (drafts_offered > 0 and 0 <= drafts_accepted <= drafts_offered)
                else None
            )

            results.append(
                ServeProtocolResult(
                    ready_context=ready_ctx,
                    info=dict(info),
                    vram_lines=tuple(vram_lines),
                    tokens=tuple(cur_tokens),
                    generated=generated,
                    prompt_tokens=prompt_tokens,
                    prompt_ms=prompt_ms,
                    decode_ms=decode_ms,
                    prefill_tps=prefill_tps,
                    decode_tps=decode_tps,
                    finish=finish,
                    drafts_accepted=drafts_accepted,
                    drafts_offered=drafts_offered,
                    draft_acceptance_rate=acc_rate,
                    reused=reused,
                    cache_hits=hits,
                    cache_lookups=lookups,
                    dp_fields=dict(cur_dp),
                    error=cur_err,
                    rid=rid,
                )
            )
        else:
            raise ValueError(f"unexpected protocol line in request response: {line!r}")

    orphan_errs = [(k, v) for k, v in acc_err.items() if v is not None]
    if orphan_errs:
        rid_k, err_msg = orphan_errs[0]
        prefix = f"rid={rid_k} " if rid_k is not None else ""
        raise RuntimeError(f"maya-core --serve emitted {prefix}ERR without DONE: {err_msg}")
    orphan_toks = [(k, v) for k, v in acc_tokens.items() if v]
    if orphan_toks:
        rid_k, toks = orphan_toks[0]
        prefix = f"rid={rid_k} " if rid_k is not None else ""
        raise RuntimeError(f"maya-core --serve emitted orphan {prefix}T line(s) ({len(toks)}) without DONE")
    orphan_dp = [(k, v) for k, v in acc_dp.items() if v]
    if orphan_dp:
        rid_k, dpv = orphan_dp[0]
        prefix = f"rid={rid_k} " if rid_k is not None else ""
        raise RuntimeError(f"maya-core --serve emitted orphan {prefix}DP line ({dpv!r}) without DONE")

    return results


def parse_serve_transcript(
    lines: Iterable[str],
    *,
    multi: bool = False,
    expected_active_rids: Optional[Sequence[int]] = None,
) -> Tuple[int, Dict[str, Any], Tuple[str, ...], List[ServeProtocolResult]]:
    """Parse a complete maya-core --serve stdout transcript into per-request results.

    Parses startup metadata ONCE before READY (rejecting out-of-request T/PP/DP/DONE
    lines before READY), rejects negative token IDs and surplus T columns, enforces
    strict integer draft counts, and fails loudly on orphan ERR/T/DP lines.
    """
    startup_lines: List[str] = []
    body_lines: List[str] = []
    ready_seen = False

    for raw in lines:
        line = raw.rstrip("\r\n").strip()
        if not line:
            continue
        if not ready_seen:
            startup_lines.append(line)
            if line.split()[0] == "READY":
                ready_seen = True
        else:
            body_lines.append(line)

    if ready_seen:
        ready_ctx, info, vram_lines, startup_multi = parse_serve_startup(startup_lines)
        eff_multi = bool(multi or startup_multi)
        results = parse_serve_request_slice(
            body_lines,
            ready_ctx=ready_ctx,
            info=info,
            vram_lines=vram_lines,
            multi=eff_multi,
            expected_active_rids=expected_active_rids,
        )
        return ready_ctx, info, vram_lines, results

    # No READY line seen at all: still reject out-of-request T/PP/DP/DONE lines.
    info_only: Dict[str, Any] = {}
    vram_only: List[str] = []
    for line in startup_lines:
        parts = line.split()
        tag = parts[0]
        if tag == "INFO":
            _merge_info_tokens_checked(info_only, parts[1:], line=line)
        elif tag == "VRAM":
            vram_only.append(line)
        elif tag == "ERR":
            msg = " ".join(parts[1:]) if len(parts) > 1 else "unknown startup error"
            raise RuntimeError(f"maya-core --serve emitted ERR without READY: {msg}")
        elif tag in ("PP", "T", "DP", "DONE"):
            raise ValueError(f"out-of-request {tag} line received before READY: {line!r}")
        else:
            raise ValueError(f"unexpected line received before READY: {line!r}")
    return 0, info_only, tuple(vram_only), []


def validate_serve_protocol_result(
    res: ServeProtocolResult,
    *,
    expected_prompt_tokens: int,
    expected_max_new: int,
    expect_cold: bool = True,
    require_full_length: bool = False,
    request_index: Optional[int] = None,
    expected_rid: Optional[int] = None,
    expected_eos: Optional[Sequence[int]] = None,
    request_stop_ids: Optional[Sequence[int]] = None,
    expected_spec_window: Optional[int] = None,
) -> None:
    """Strictly validate a ServeProtocolResult before recording any benchmark metric.

    Fails closed on ERR lines, cancel finish, rid mismatch, token-count mismatch,
    negative token IDs, prompt-token mismatch, early EOS/stop tokens before final token,
    finish='stop' without active end-set evidence, CLI --eos mismatching INFO eos=,
    negative/overflow reused tokens, prompt-cache reuse on cold requests, invalid
    expert-cache counters, incomplete DP draft source breakdown, impossible draft counts
    (reconciled with native mid-block speculative stops per gpu_model.cpp:9473-9488 and
    q4_serve.cpp:2266-2386), zero prompt_ms, or non-finite timings.
    """
    def _fail(msg: str) -> None:
        prefix = f"request #{request_index}: " if request_index is not None else ""
        raise RuntimeError(f"{prefix}{msg}")

    if expected_rid is not None and res.rid != expected_rid:
        _fail(f"serve protocol rid mismatch: expected rid={expected_rid}, got rid={res.rid!r}")
    if res.error is not None:
        _fail(f"maya-core --serve request failed with ERR: {res.error}")
    if res.finish == "cancel":
        _fail("maya-core --serve request finished with 'cancel'")
    if res.finish not in ("length", "stop"):
        _fail(f"maya-core --serve request returned unexpected finish status {res.finish!r}")
    if len(res.tokens) != res.generated:
        _fail(
            f"serve protocol token count mismatch: streamed {len(res.tokens)} T lines != DONE generated={res.generated}"
        )
    for tok_idx, tok_val in enumerate(res.tokens):
        if type(tok_val) is not int or tok_val < 0 or tok_val > 2147483647:  # noqa: E721
            _fail(f"serve protocol invalid negative or out-of-range token id {tok_val!r} at index {tok_idx}")
    if res.prompt_tokens != expected_prompt_tokens:
        _fail(
            f"serve protocol prompt token mismatch: expected {expected_prompt_tokens}, DONE reported {res.prompt_tokens}"
        )
    if res.generated < 1 or res.generated > expected_max_new:
        _fail(
            f"serve protocol generated token count out of bounds: got {res.generated}, expected 1..{expected_max_new}"
        )
    if res.finish == "length" and res.generated != expected_max_new:
        _fail(
            f"serve protocol finish='length' inconsistent with generated={res.generated} != max_new={expected_max_new}"
        )

    # Validate ENTIRE token sequence against active end-set evidence (INFO eos= corroborated against CLI --eos,
    # union per-request stop_ids). Never accept finish='stop' with an empty end set or blind CLI override!
    info_eos = set(_parse_eos_from_info(res.info))
    cli_eos = {int(x) for x in expected_eos} if (expected_eos is not None and len(expected_eos) > 0) else set()
    req_stops = {int(x) for x in request_stop_ids} if request_stop_ids else set()
    if cli_eos:
        if info_eos and cli_eos != info_eos:
            _fail(
                f"serve protocol end-set mismatch: CLI --eos {sorted(cli_eos)} != INFO eos={sorted(info_eos)}"
            )
        if res.info and not info_eos:
            _fail(
                f"serve protocol startup INFO omitted eos= despite explicit CLI --eos {sorted(cli_eos)}"
            )
    base_eos = info_eos if info_eos else cli_eos
    end_set = base_eos | req_stops
    if end_set and len(res.tokens) > 1:
        for tok_idx, tok_val in enumerate(res.tokens[:-1]):
            if tok_val in end_set:
                _fail(
                    f"early EOS/stop token {tok_val} at index {tok_idx} before final token "
                    f"(end_set={sorted(end_set)}, finish={res.finish!r})"
                )
    if res.finish == "stop":
        if not res.tokens:
            _fail("serve protocol finish='stop' emitted zero tokens")
        if not end_set:
            _fail(
                "serve protocol finish='stop' has no active end-set evidence "
                "(INFO eos= and request stop_ids are both empty)"
            )
        if res.tokens[-1] not in end_set:
            _fail(
                f"serve protocol finish='stop' final token {res.tokens[-1]} not in end set {sorted(end_set)}"
            )
    elif res.finish == "length" and end_set and res.tokens and res.tokens[-1] in end_set:
        _fail(
            f"serve protocol finish='length' inconsistent with final EOS/stop token {res.tokens[-1]} "
            f"in end set {sorted(end_set)}"
        )

    if require_full_length and res.generated != expected_max_new:
        _fail(
            f"serve protocol stopped early: generated {res.generated} < required {expected_max_new} (finish={res.finish!r})"
        )

    # Validate prompt-cache reuse (reused) independently from expert-cache hits/lookups.
    if res.reused < 0 or res.reused > res.prompt_tokens:
        _fail(
            f"invalid reused token count: reused={res.reused} outside 0..{res.prompt_tokens}"
        )
    if expect_cold and res.reused != 0:
        _fail(f"unexpected prompt-cache reuse on cold request: reused={res.reused}")
    if res.cache_hits < 0 or res.cache_lookups < 0 or res.cache_hits > res.cache_lookups:
        _fail(
            f"invalid expert-cache counters: hits={res.cache_hits}, lookups={res.cache_lookups} "
            "(expected 0 <= hits <= lookups)"
        )

    # Validate integer draft counts, complete DP breakdown (P1-02), and feasible bounds
    # reconciled with native mid-block speculative stops (gpu_model.cpp:9473-9488, q4_serve.cpp:2266-2386).
    if type(res.drafts_accepted) is not int or type(res.drafts_offered) is not int:  # noqa: E721
        _fail(
            f"non-integer draft counts in DONE: accepted={res.drafts_accepted!r}, offered={res.drafts_offered!r}"
        )
    if res.drafts_accepted < 0 or res.drafts_offered < 0 or res.drafts_accepted > res.drafts_offered:
        _fail(
            f"impossible draft counts in DONE: accepted={res.drafts_accepted}, offered={res.drafts_offered}"
        )
    if res.generated == 1 and (res.drafts_offered > 0 or res.drafts_accepted > 0):
        _fail(
            f"impossible draft counts on 1-token request: offered={res.drafts_offered}, accepted={res.drafts_accepted}"
        )

    # Require complete DP breakdown whenever drafts were offered or a DP line was emitted.
    required_dp_breakdown = ("kept", "offered", "ds_kept", "ds_offered", "lk_kept", "lk_offered")
    if res.drafts_offered > 0 and not res.dp_fields:
        _fail(
            f"missing DP draft source breakdown line despite DONE drafts_offered={res.drafts_offered}"
        )
    if res.dp_fields:
        for dk in _DP_INT_KEYS:
            if dk in res.dp_fields and type(res.dp_fields[dk]) is not int:  # noqa: E721
                _fail(f"non-integer DP counter {dk}={res.dp_fields[dk]!r}")
        missing_dp = [dk for dk in required_dp_breakdown if dk not in res.dp_fields]
        if missing_dp:
            _fail(f"incomplete DP draft source breakdown: missing required key(s) {missing_dp}")
        if res.dp_fields["kept"] != res.drafts_accepted:
            _fail(f"inconsistent DP vs DONE: DP kept={res.dp_fields['kept']} != DONE accepted={res.drafts_accepted}")
        if res.dp_fields["offered"] != res.drafts_offered:
            _fail(f"inconsistent DP vs DONE: DP offered={res.dp_fields['offered']} != DONE offered={res.drafts_offered}")
        for prefix_k, prefix_o in (("ds_kept", "ds_offered"), ("lk_kept", "lk_offered")):
            pk = res.dp_fields[prefix_k]
            po = res.dp_fields[prefix_o]
            if pk < 0 or po < 0 or pk > po:
                _fail(f"impossible DP counters: {prefix_k}={pk}, {prefix_o}={po}")
        if res.dp_fields["ds_kept"] + res.dp_fields["lk_kept"] != res.drafts_accepted:
            _fail(
                f"inconsistent DP breakdown: ds_kept({res.dp_fields['ds_kept']}) + "
                f"lk_kept({res.dp_fields['lk_kept']}) != accepted({res.drafts_accepted})"
            )
        if res.dp_fields["ds_offered"] + res.dp_fields["lk_offered"] != res.drafts_offered:
            _fail(
                f"inconsistent DP breakdown: ds_offered({res.dp_fields['ds_offered']}) + "
                f"lk_offered({res.dp_fields['lk_offered']}) != offered({res.drafts_offered})"
            )

    # Distinguish actual native DSpark greedy loop vs spec_decoder (do NOT use rounds == 0 alone,
    # because draft_stats::dp_line emits rounds=rounds[lookup] which is 0 for MTP/DFly2/DFlash2 too!).
    # Native DSpark (module_backend.cpp:2046-2091, gpu_model.cpp:9473-9488):
    #   - Emits spec in ("dspark", "dspark+lookup"), lk_offered=0, lk_kept=0, rounds=0, NO pos= field.
    #   - Samples first_tok separately (0 drafts), then each proposal step proposes at most
    #     min(4, rem - 1) drafts (0 if rem < 2) and emits accepted + 1 tokens (capped by max_new or EOS).
    spec_str = str(res.info.get("spec", "")).strip().lower()
    if "spec" in res.info and (not spec_str or spec_str not in _KNOWN_INFO_SPECS):
        _fail(f"unknown or malformed startup INFO spec={res.info.get('spec')!r}")
    if spec_str in ("off", "none") and (res.drafts_offered > 0 or res.drafts_accepted > 0):
        _fail(
            f"contradictory draft report: startup INFO spec={spec_str!r} yet "
            f"drafts_offered={res.drafts_offered}, drafts_accepted={res.drafts_accepted}"
        )
    if res.dp_fields:
        if spec_str == "lookup" and res.dp_fields.get("ds_offered", 0) > 0:
            _fail(
                f"contradictory DP draft source: startup INFO spec='lookup' yet "
                f"ds_offered={res.dp_fields['ds_offered']}"
            )
        if spec_str in ("mtp", "dspark", "dfly2", "dflash2") and res.dp_fields.get("lk_offered", 0) > 0:
            _fail(
                f"contradictory DP draft source: startup INFO spec={spec_str!r} (no lookup) yet "
                f"lk_offered={res.dp_fields['lk_offered']}"
            )
    is_native_dspark = (
        spec_str in ("dspark", "dspark+lookup")
        and bool(res.dp_fields)
        and res.dp_fields.get("lk_offered", 0) == 0
        and res.dp_fields.get("lk_kept", 0) == 0
        and res.dp_fields.get("rounds", 0) == 0
        and "pos" not in res.dp_fields
    )
    if is_native_dspark:
        if not _is_native_dspark_draft_feasible(
            res.generated, expected_max_new, res.finish, res.drafts_offered, res.drafts_accepted
        ):
            _fail(
                f"impossible draft counts: native DSpark pair (offered={res.drafts_offered}, "
                f"accepted={res.drafts_accepted}) is infeasible for generated={res.generated}, "
                f"max_new={expected_max_new}, finish={res.finish!r}"
            )
    else:
        eff_spec_k_max = _effective_spec_decoder_k_max(spec_str, expected_spec_window)
        if not _is_spec_decoder_draft_feasible(
            res.generated,
            expected_max_new,
            res.finish,
            res.drafts_offered,
            res.drafts_accepted,
            k_max=eff_spec_k_max,
        ):
            _fail(
                f"impossible draft counts: spec_decoder pair (offered={res.drafts_offered}, "
                f"accepted={res.drafts_accepted}, k_max={eff_spec_k_max}) is infeasible for "
                f"generated={res.generated}, max_new={expected_max_new}, finish={res.finish!r}"
            )

    if not math.isfinite(res.prompt_ms) or res.prompt_ms < 0.0:
        _fail(f"invalid non-finite or negative prompt_ms: {res.prompt_ms!r}")
    if not math.isfinite(res.decode_ms) or res.decode_ms < 0.0:
        _fail(f"invalid non-finite or negative decode_ms: {res.decode_ms!r}")
    read_tokens = res.prompt_tokens - res.reused
    if read_tokens > 0 and res.prompt_ms <= 0.0:
        _fail(f"zero prompt_ms ({res.prompt_ms!r}) on non-empty prompt ({read_tokens} read tokens)")
    if not math.isfinite(res.prefill_tps) or res.prefill_tps <= 0.0:
        _fail(f"invalid prefill throughput on completed request: {res.prefill_tps!r}")
    if res.generated > 1 and (not math.isfinite(res.decode_tps) or res.decode_tps <= 0.0):
        _fail(f"invalid decode throughput on {res.generated}-token request: {res.decode_tps!r}")


SPEC_DECODER_MAX_DRAFT_PER_STEP: int = 15  # q4_draft.h:75 SPEC_MAX = 16 -> pending + at most 15 drafts


def _effective_spec_decoder_k_max(spec_str: str, expected_spec_window: Optional[int]) -> int:
    """Resolve effective per-step max draft count matching q4_draft.cpp:486-505."""
    if expected_spec_window is not None:
        win = max(1, min(SPEC_DECODER_MAX_DRAFT_PER_STEP + 1, int(expected_spec_window)))
        if win <= 1:
            return 0
        # q4_draft.cpp:492 only expands dp_.window when win == 4 (default); explicit --spec != 4 is fixed!
        if win != 4:
            return win - 1
    if not spec_str:
        return SPEC_DECODER_MAX_DRAFT_PER_STEP
    if spec_str in ("off", "none"):
        return 0
    if "lookup" in spec_str or spec_str.startswith("dflash2"):
        return SPEC_DECODER_MAX_DRAFT_PER_STEP
    if spec_str == "mtp":
        # Plain MTP without lookup or parallel draft block keeps dp_.window == 4 -> at most 3 drafts/step.
        return 3
    if spec_str in ("dspark", "dfly2"):
        return NATIVE_DSPARK_MAX_DRAFT_PER_STEP
    return SPEC_DECODER_MAX_DRAFT_PER_STEP


def _sum_capped_room(start: int, step: int, count: int, max_new: int, k_max: int) -> int:
    """Exact O(1) sum_{i=0..count-1} max(0, min(k_max, (max_new - 1) - (start + i * step)))."""
    if count <= 0 or k_max <= 0:
        return 0
    r0 = (max_new - 1) - start
    if r0 <= 0:
        return 0
    if r0 >= k_max:
        n_full = min(count, (r0 - k_max) // step + 1)
    else:
        n_full = 0
    total = n_full * k_max
    rem_cnt = count - n_full
    if rem_cnt <= 0:
        return total
    r_rem0 = r0 - n_full * step
    if r_rem0 <= 0:
        return total
    n_pos = min(rem_cnt, (r_rem0 - 1) // step + 1)
    total += (n_pos * (2 * r_rem0 - (n_pos - 1) * step)) // 2
    return total


def _completed_steps_max_offered(max_new: int, emitted_loop: int, accepted: int, k_max: int) -> Optional[int]:
    """Exact O(1) max feasible total offered across completed steps (each emitting a_t + 1 tokens).

    Returns None when (emitted_loop, accepted) has no valid completed-step producer history.
    Applies identically to completed non-EOS steps of spec_decoder (q4_draft.cpp:702)
    when step cap is fixed at k_max.
    """
    if emitted_loop < 0 or emitted_loop > max_new - 1 or accepted < 0:
        return None
    if emitted_loop == 0:
        return 0 if accepted == 0 else None
    steps = emitted_loop - accepted
    if steps < 1 or accepted > steps * k_max:
        return None
    if k_max == 0:
        return 0 if accepted == 0 else None
    # Pointwise-minimum valid trajectory g*_t = max(1 + t, (1 + emitted_loop) - (steps - t) * (k_max + 1))
    # maximizes sum_{t=0..steps-1} max(0, min(k_max, max_new - 1 - g_t)).
    t_lin_end = (steps * k_max - accepted) // k_max
    n1 = min(steps, t_lin_end + 1)
    n2 = steps - n1
    max_off = _sum_capped_room(1, 1, n1, max_new, k_max)
    if n2 > 0:
        start2 = (1 + emitted_loop) - (steps - n1) * (k_max + 1)
        max_off += _sum_capped_room(start2, k_max + 1, n2, max_new, k_max)
    return max_off


# Native DSpark adaptive miss-cap modes matching gpu_model.cpp:142-158, 19805-19907:
#   0: auto_drafts=hi (4), miss_streak=0, plain_left=0
#   1: auto_drafts=lo (1), miss_streak=1, plain_left=0
#   2: auto_drafts=lo (1), miss_streak=2, plain_left=0
#   3: plain_left=3 (forced 0 drafts -> mode 4)
#   4: plain_left=2 (forced 0 drafts -> mode 5)
#   5: plain_left=1 (forced 0 drafts -> mode 6)
#   6: auto_drafts=lo (1), miss_streak=0, plain_left=0 (post-cooldown or mid-sync prune)
_DSPARK_MODE_CAP: Tuple[int, ...] = (4, 1, 1, 0, 0, 0, 1)


def _dspark_completed_steps_max_by_mode(
    max_new: int,
    emitted_loop: int,
    accepted: int,
) -> Optional[List[int]]:
    """Exact max offered per ending adaptive mode (0..6) across completed native DSpark steps.

    Models gpu_model.cpp:142-158 adaptive miss caps:
      - Start in mode 0 (auto_drafts=4, miss_streak=0, plain_left=0).
      - On a >= 1 (requires mode cap >= a): restores mode 0 (auto_drafts=4, miss_streak=0).
      - On p >= 1, a == 0: drops auto_drafts=1, increments miss_streak (3rd consecutive miss -> plain_left=3).
      - On plain_left > 0 (modes 3..5): forced p=0, a=0, decrements plain_left.
      - On mid-sync prune (p=0, a=0 in modes 0/1/2/6): auto_drafts=1, miss_streak unchanged.
    """
    if emitted_loop < 0 or emitted_loop > max_new - 1 or accepted < 0:
        return None
    if emitted_loop == 0:
        if accepted != 0:
            return None
        res0 = [-1] * 7
        res0[0] = 0
        return res0
    steps = emitted_loop - accepted
    if steps < 1 or accepted > steps * NATIVE_DSPARK_MAX_DRAFT_PER_STEP:
        return None

    # For very large synthetic horizons, fall back to safe upper bound intersected with room cap.
    if steps * (accepted + 1) > 25000:
        raw_cap = _completed_steps_max_offered(max_new, emitted_loop, accepted, NATIVE_DSPARK_MAX_DRAFT_PER_STEP)
        if raw_cap is None:
            return None
        if accepted == 0:
            m = steps
            extra = max(0, m - 1)
            first2 = min(extra, 2)
            tail = max(0, extra - 2)
            adaptive_ub = 4 + first2 + 3 * (tail // 6) + max(0, (tail % 6) - 3)
        else:
            r_max = min(accepted, steps)
            adaptive_ub = 4 * (r_max + 1) + max(0, steps - r_max - 1)
        ub = min(raw_cap, adaptive_ub)
        return [ub] * 7

    # dp[a_so_far] = list of 7 ints (-1 means unreachable) at current step count t.
    # Position at step t with a_so_far accepted drafts is uniquely g = 1 + t + a_so_far.
    dp: Dict[int, List[int]] = {0: [0, -1, -1, -1, -1, -1, -1]}
    k_max = NATIVE_DSPARK_MAX_DRAFT_PER_STEP
    for t in range(steps):
        rem_steps_after = steps - t - 1
        min_a_next = max(0, accepted - rem_steps_after * k_max)
        max_a_next = min(accepted, (t + 1) * k_max)
        ndp: Dict[int, List[int]] = {}
        for a_cur, modes in dp.items():
            g = 1 + t + a_cur
            rem = max_new - g
            room = (rem - 1) if rem >= 2 else 0
            for mode in range(7):
                cur_off = modes[mode]
                if cur_off < 0:
                    continue
                mcap = _DSPARK_MODE_CAP[mode]
                cap = min(mcap, room) if mcap > 0 and room > 0 else 0

                # Transition 1: a_step = 0 (plain / miss / mid-sync prune)
                if min_a_next <= a_cur <= max_a_next:
                    row = ndp.get(a_cur)
                    if row is None:
                        row = [-1] * 7
                        ndp[a_cur] = row
                    if mode in (3, 4, 5):
                        # Forced plain step: p = 0, decrement plain_left
                        nm = mode + 1
                        if cur_off > row[nm]:
                            row[nm] = cur_off
                    elif room <= 0:
                        # rem < 2 -> plain step without running DSpark propose/update
                        if cur_off > row[mode]:
                            row[mode] = cur_off
                    else:
                        # Option 1a: propose p = cap (>= 1), accepted = 0 -> adaptive miss cap
                        nm_miss = 1 if mode in (0, 6) else (2 if mode == 1 else 3)
                        cand_miss = cur_off + cap
                        if cand_miss > row[nm_miss]:
                            row[nm_miss] = cand_miss
                        # Option 1b: mid-sync prune p = 0 -> auto_drafts=1, miss_streak unchanged
                        nm_prune = 6 if mode == 0 else mode
                        if cur_off > row[nm_prune]:
                            row[nm_prune] = cur_off

                # Transition 2: a_step in 1..min(cap, accepted - a_cur) -> restores mode 0!
                if cap >= 1:
                    a_step_hi = min(cap, max_a_next - a_cur)
                    a_step_lo = max(1, min_a_next - a_cur)
                    if a_step_lo <= a_step_hi:
                        cand_hit = cur_off + cap
                        for a_step in range(a_step_lo, a_step_hi + 1):
                            na = a_cur + a_step
                            row_h = ndp.get(na)
                            if row_h is None:
                                row_h = [-1] * 7
                                ndp[na] = row_h
                            if cand_hit > row_h[0]:
                                row_h[0] = cand_hit
        dp = ndp
        if not dp:
            return None

    final_modes = dp.get(accepted)
    if final_modes is None or max(final_modes) < 0:
        return None
    return final_modes


def _is_native_dspark_draft_feasible(
    generated: int,
    max_new: int,
    finish: str,
    offered: int,
    accepted: int,
) -> bool:
    """Exact joint (offered, accepted) feasibility for native DSpark including adaptive miss caps (gpu_model.cpp:142-158).

    - First token is sampled before the loop (0 offered, 0 accepted).
    - Adaptive cap starts at hi=4; any 0-accept proposal drops next step cap to lo=1, and 3 consecutive
      misses force 3 plain 0-draft steps (plain_left=3). Any step with a >= 1 restores hi=4.
    - On finish != 'stop': no mid-block EOS rollback occurs, so all loop steps are completed steps.
    - On finish == 'stop': the final step may roll back mid-block on EOS after committing its full
      (p, a), emitting u in 1..min(a + 1, 5) tokens.
    """
    if offered < 0 or accepted < 0 or accepted > offered:
        return False
    if generated < 1 or generated > max_new:
        return False
    if generated == 1 or max_new <= 2:
        return offered == 0 and accepted == 0

    g_loop = generated - 1
    k_max = NATIVE_DSPARK_MAX_DRAFT_PER_STEP  # 4
    block_max = k_max + 1  # 5

    if finish != "stop":
        modes = _dspark_completed_steps_max_by_mode(max_new, g_loop, accepted)
        return modes is not None and offered <= max(modes)

    # finish == "stop": final step emitted u in 1..min(g_loop, 5) tokens from a + 1 generated tokens.
    for u in range(1, min(g_loop, block_max) + 1):
        e_prev = g_loop - u
        g_last = 1 + e_prev
        rem_last = max_new - g_last
        room_last = (rem_last - 1) if rem_last >= 2 else 0
        a_last_lo = u - 1
        a_last_hi = min(k_max, room_last, accepted)
        if a_last_lo > a_last_hi:
            continue
        for a_last in range(a_last_lo, a_last_hi + 1):
            a_prev = accepted - a_last
            prev_modes = _dspark_completed_steps_max_by_mode(max_new, e_prev, a_prev)
            if prev_modes is None:
                continue
            for mode in range(7):
                if prev_modes[mode] < 0:
                    continue
                mcap = _DSPARK_MODE_CAP[mode]
                cap_last = min(mcap, room_last) if mcap > 0 and room_last > 0 else 0
                if a_last > cap_last:
                    continue
                if offered <= prev_modes[mode] + cap_last:
                    return True
    return False


def _is_spec_decoder_draft_feasible(
    generated: int,
    max_new: int,
    finish: str,
    offered: int,
    accepted: int,
    *,
    k_max: int = SPEC_DECODER_MAX_DRAFT_PER_STEP,
) -> bool:
    """Exact joint (offered, accepted) feasibility for spec_decoder (q4_draft.cpp:486-505, 695-940).

    - begin() emits 1 token with 0 offered / 0 accepted.
    - Each round computes room = max_new - n_gen - 1 (q4_draft.cpp:702); when room <= 0
      (including max_new <= 2 where 2 - 1 - 1 == 0) or k_max <= 0, 0 drafts can be proposed.
    - Non-EOS rounds offer 0 <= p <= min(k_max, room), accept 0 <= a <= p, and emit a + 1 tokens.
    - On finish == 'stop': the final round either ended on a plain/mismatch/bonus EOS token
      (emitting a + 1 tokens) OR ended on an accepted draft EOS token (emitting u = a_last tokens
      with 1 <= a_last <= min(k_max, room_last)).
    """
    if offered < 0 or accepted < 0 or accepted > offered:
        return False
    if generated < 1 or generated > max_new:
        return False
    if generated == 1 or max_new <= 2 or k_max <= 0:
        return offered == 0 and accepted == 0

    g_loop = generated - 1
    eff_k = min(SPEC_DECODER_MAX_DRAFT_PER_STEP, int(k_max))

    # Case 1: All rounds (including final) emitted a_t + 1 tokens (plain, mismatch, or bonus token).
    max_off_completed = _completed_steps_max_offered(max_new, g_loop, accepted, eff_k)
    if max_off_completed is not None and offered <= max_off_completed:
        return True

    if finish != "stop":
        return False

    # Case 2 (finish == "stop" only): final round stopped on an accepted draft token that was EOS,
    # emitting u = a_last tokens (1 <= u <= min(g_loop, eff_k, accepted)).
    for u in range(1, min(g_loop, eff_k, accepted) + 1):
        e_prev = g_loop - u
        g_last = 1 + e_prev
        cap_last = min(eff_k, max_new - 1 - g_last)
        if u > cap_last:
            continue
        prev_max_off = _completed_steps_max_offered(max_new, e_prev, accepted - u, eff_k)
        if prev_max_off is None:
            continue
        if offered <= prev_max_off + cap_last:
            return True
    return False


def _native_dspark_draft_bounds(generated: int, max_new: int, finish: str) -> Tuple[int, int]:
    """Marginal upper bounds (max_accepted, max_offered) for native DSpark (exact joint check above)."""
    if generated <= 1 or max_new <= 2:
        return 0, 0
    g_loop = generated - 1
    k_max = NATIVE_DSPARK_MAX_DRAFT_PER_STEP
    block_max = k_max + 1
    if finish != "stop":
        max_acc = g_loop - ((g_loop + block_max - 1) // block_max)
        max_off = _completed_steps_max_offered(max_new, g_loop, 0, k_max) or 0
        return min(max_acc, max_off), max_off
    best_acc = 0
    best_off = 0
    for u in range(1, min(g_loop, block_max) + 1):
        e_prev = g_loop - u
        rem_last = max_new - (1 + e_prev)
        cap_last = min(k_max, rem_last - 1) if rem_last >= 2 else 0
        if u > cap_last + 1:
            continue
        prev_acc = e_prev - ((e_prev + block_max - 1) // block_max) if e_prev > 0 else 0
        prev_off = _completed_steps_max_offered(max_new, e_prev, 0, k_max) or 0
        best_acc = max(best_acc, min(prev_acc, prev_off) + cap_last)
        best_off = max(best_off, prev_off + cap_last)
    return best_acc, best_off


_PCI_BUS_RE = re.compile(r"\A[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]\Z", re.I)


def _normalize_pci_bus_id(raw: str) -> str:
    s = (raw or "").strip().lower()
    if not _PCI_BUS_RE.match(s):
        return ""
    domain, rest = s.split(":", 1)
    return f"{domain[-4:].zfill(4)}:{rest}"


def probe_host_nvidia_gpus(env: Optional[Mapping[str, str]] = None) -> List[Dict[str, Any]]:
    """Query host NVIDIA GPUs via nvidia-smi, applying CUDA_VISIBLE_DEVICES mapping when set.

    Returns a list of dicts indexed by visible runtime GPU id:
      {"runtime_index": int, "physical_index": int, "pci": str, "total_bytes": int,
       "name": str, "backend": "cuda", "uuid": str}
    Returns [] if nvidia-smi is unavailable.
    """
    eff_env = dict(os.environ)
    if env:
        eff_env.update({str(k): str(v) for k, v in env.items()})
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,pci.bus_id,memory.total,name,uuid",
                "--format=csv,noheader,nounits",
            ],
            env=eff_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    physical: List[Dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            mem_mib = float(parts[2])
        except ValueError:
            continue
        pci = _normalize_pci_bus_id(parts[1])
        physical.append(
            {
                "physical_index": idx,
                "pci": pci,
                "total_bytes": int(round(mem_mib * 1024.0 * 1024.0)),
                "name": parts[3],
                "backend": "cuda",
                "uuid": parts[4] if len(parts) > 4 else "",
            }
        )

    cvd = eff_env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        by_phys = {d["physical_index"]: d for d in physical}
        by_uuid = {d["uuid"]: d for d in physical if d.get("uuid")}
        visible: List[Dict[str, Any]] = []
        for r_idx, tok in enumerate(cvd.split(",")):
            tok_s = tok.strip()
            if not tok_s:
                continue
            matched_rec: Optional[Dict[str, Any]] = None
            if _NONNEG_INT_RE.fullmatch(tok_s):
                matched_rec = by_phys.get(int(tok_s))
            elif tok_s in by_uuid:
                matched_rec = by_uuid[tok_s]
            if matched_rec is None:
                # Mirror CUDA_VISIBLE_DEVICES enumeration: stop at the first nonexistent device id.
                break
            rec = dict(matched_rec)
            rec["runtime_index"] = r_idx
            visible.append(rec)
        return visible

    out: List[Dict[str, Any]] = []
    for r_idx, d in enumerate(physical):
        rec = dict(d)
        rec["runtime_index"] = r_idx
        out.append(rec)
    return out


@dataclass(frozen=True)
class ServeHardwareValidation:
    """Verified hardware, VRAM, capacity, and model-variant summary for a --serve session."""

    model_id: str
    topology_id: str
    backend: str
    effective_kv: str
    vram_verified: bool
    vram_source: str  # "serve_vram+host_probe", "host_probe", "serve_vram_uncorroborated", "host_probe_uncorroborated", or "module_no_vram"
    mapped_devices: Tuple[Dict[str, Any], ...] = ()
    variant_verified: bool = True
    variant_source: str = "info_metadata"
    ready_context: int = 0
    physical_kv_storage: str = ""
    checkpoint_id: str = ""
    session_id: str = ""
    ordered_response_ids: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "model_id": self.model_id,
            "topology_id": self.topology_id,
            "backend": self.backend,
            "effective_kv": self.effective_kv,
            "physical_kv_storage": self.physical_kv_storage or self.effective_kv,
            "ready_context": self.ready_context,
            "vram_verified": self.vram_verified,
            "vram_source": self.vram_source,
            "variant_verified": self.variant_verified,
            "variant_source": self.variant_source,
            "mapped_devices": [dict(d) for d in self.mapped_devices],
        }
        if self.checkpoint_id:
            out["checkpoint_id"] = self.checkpoint_id
        if self.session_id:
            out["session_id"] = self.session_id
        if self.ordered_response_ids:
            out["ordered_response_ids"] = list(self.ordered_response_ids)
        return out


_KNOWN_INFO_SPECS = frozenset((
    "off",
    "none",
    "mtp",
    "lookup",
    "mtp+lookup",
    "dspark",
    "dspark+lookup",
    "dfly2",
    "dfly2+lookup",
    "dflash2",
    "dflash2+lookup",
))

_VERIFIED_VRAM_SOURCES = frozenset(("serve_vram+host_probe", "host_probe"))
_UNVERIFIED_VRAM_SOURCES = frozenset(
    ("module_no_vram", "serve_vram_uncorroborated", "host_probe_uncorroborated", "unverified")
)
_ALL_LIVE_VRAM_SOURCES = _VERIFIED_VRAM_SOURCES | _UNVERIFIED_VRAM_SOURCES
_VERIFIED_VARIANT_SOURCES = frozenset(("gguf_and_info", "info_metadata", "gguf_header"))
_ALL_VARIANT_SOURCES = _VERIFIED_VARIANT_SOURCES | frozenset(("unverified",))


def _resolve_loaded_model_from_info(info: Mapping[str, Any]) -> Tuple[Optional[str], str, str]:
    """Resolve canonical model ID from INFO engine_kind & arch, rejecting any conflict or out-of-scope value."""
    raw_kind = str(info.get("engine_kind", "")).strip().lower()
    raw_arch = str(info.get("arch", "")).strip().lower()
    if raw_arch in OUT_OF_SCOPE_ARCHS or raw_kind in OUT_OF_SCOPE_ARCHS:
        return None, raw_kind, raw_arch

    kind_model: Optional[str] = None
    arch_model: Optional[str] = None
    if raw_kind:
        kind_model = _ARCH_TO_LAUNCH_MODEL.get(raw_kind)
        if kind_model is None:
            raise RuntimeError(
                f"unrecognized INFO engine_kind={raw_kind!r} (arch={raw_arch!r})"
            )
    if raw_arch:
        arch_model = _ARCH_TO_LAUNCH_MODEL.get(raw_arch)
        if arch_model is None:
            raise RuntimeError(
                f"unrecognized INFO arch={raw_arch!r} (engine_kind={raw_kind!r})"
            )
    if kind_model is not None and arch_model is not None and kind_model != arch_model:
        raise RuntimeError(
            f"conflicting loaded model identity in INFO: engine_kind={raw_kind!r} ({kind_model!r}) "
            f"conflicts with arch={raw_arch!r} ({arch_model!r})"
        )
    return (kind_model or arch_model), raw_kind, raw_arch


def _validate_startup_drafting_info(
    info: Mapping[str, Any],
    *,
    serve_cmd: Optional[Sequence[str]] = None,
    cmd_prefix_len: int = 1,
    model_id: Optional[str] = None,
) -> None:
    """Validate complete startup INFO (spec, mtp, lookup) tuple and match against serve_cmd (P1-02)."""
    missing_keys = [k for k in ("spec", "mtp", "lookup") if k not in info]
    if missing_keys:
        raise RuntimeError(
            f"incomplete startup INFO drafting tuple: missing required field(s) {missing_keys}"
        )
    spec_raw = str(info.get("spec", "")).strip().lower()
    if not spec_raw or spec_raw not in _KNOWN_INFO_SPECS:
        raise RuntimeError(f"unknown or malformed startup INFO spec={info.get('spec')!r}")
    if type(info["mtp"]) is not int or info["mtp"] not in (0, 1):  # noqa: E721
        raise RuntimeError(f"malformed startup INFO mtp={info['mtp']!r}: expected 0 or 1")
    mtp_val: int = int(info["mtp"])
    if type(info["lookup"]) is not int or info["lookup"] not in (0, 1):  # noqa: E721
        raise RuntimeError(f"malformed startup INFO lookup={info['lookup']!r}: expected 0 or 1")
    lookup_val: int = int(info["lookup"])

    if spec_raw in ("off", "none"):
        if mtp_val == 1 or lookup_val == 1:
            raise RuntimeError(
                f"contradictory startup INFO drafting: spec={spec_raw!r} with mtp={mtp_val}, lookup={lookup_val}"
            )
    elif spec_raw == "mtp":
        if mtp_val == 0 or lookup_val == 1:
            raise RuntimeError(
                f"contradictory startup INFO drafting: spec='mtp' with mtp={mtp_val}, lookup={lookup_val}"
            )
    elif spec_raw == "lookup":
        if mtp_val == 1 or lookup_val == 0:
            raise RuntimeError(
                f"contradictory startup INFO drafting: spec='lookup' with mtp={mtp_val}, lookup={lookup_val}"
            )
    elif spec_raw == "mtp+lookup":
        if mtp_val == 0 or lookup_val == 0:
            raise RuntimeError(
                f"contradictory startup INFO drafting: spec='mtp+lookup' with mtp={mtp_val}, lookup={lookup_val}"
            )
    elif spec_raw in ("dspark", "dfly2"):
        if mtp_val == 0 or lookup_val == 1:
            raise RuntimeError(
                f"contradictory startup INFO drafting: spec={spec_raw!r} with mtp={mtp_val}, lookup={lookup_val}"
            )
    elif spec_raw in ("dspark+lookup", "dfly2+lookup"):
        if mtp_val == 0 or lookup_val == 0:
            raise RuntimeError(
                f"contradictory startup INFO drafting: spec={spec_raw!r} with mtp={mtp_val}, lookup={lookup_val}"
            )
    elif spec_raw == "dflash2":
        if mtp_val == 1 or lookup_val == 1:
            raise RuntimeError(
                f"contradictory startup INFO drafting: spec='dflash2' with mtp={mtp_val}, lookup={lookup_val}"
            )
    elif spec_raw == "dflash2+lookup":
        if mtp_val == 1 or lookup_val == 0:
            raise RuntimeError(
                f"contradictory startup INFO drafting: spec='dflash2+lookup' with mtp={mtp_val}, lookup={lookup_val}"
            )

    if serve_cmd is None:
        return
    canon_mid: Optional[str] = normalize_launch_model(model_id) if model_id is not None else None
    if canon_mid is None and (info.get("engine_kind") or info.get("arch")):
        try:
            inferred_mid, _, _ = _resolve_loaded_model_from_info(info)
            canon_mid = inferred_mid
        except RuntimeError:
            pass
    req_label, explicit_req, req_mtp, selected_file_kind = _inspect_cmd_drafting(
        serve_cmd, prefix_len=cmd_prefix_len, model_id=canon_mid
    )
    is_module_model = canon_mid in MODULE_BACKEND_MODELS if canon_mid is not None else False

    if req_label == "off":
        if spec_raw not in ("", "off", "none") or mtp_val == 1 or lookup_val == 1:
            raise RuntimeError(
                f"startup INFO drafting contradicts --drafting off: spec={spec_raw!r}, mtp={mtp_val}, lookup={lookup_val}"
            )
        return

    if req_mtp:
        if spec_raw in ("", "off", "none", "lookup") or mtp_val != 1:
            raise RuntimeError(
                f"startup INFO drafting contradicts --require-mtp: spec={spec_raw!r}, mtp={mtp_val}, lookup={lookup_val}"
            )

    if explicit_req:
        if req_label == "on":
            # --drafting on MUST activate drafting in startup INFO (never pass with spec=off mtp=0 lookup=0!).
            if spec_raw in ("", "off", "none") or (mtp_val != 1 and lookup_val != 1):
                raise RuntimeError(
                    f"startup INFO drafting contradicts --drafting on: spec={spec_raw!r}, mtp={mtp_val}, lookup={lookup_val}"
                )
            # On module backends (q4_main.cpp:1973-1977), --drafting on sets want_lookup=false:
            # reject spec=lookup, spec=mtp+lookup (or any +lookup), and lookup=1!
            if is_module_model and (spec_raw == "lookup" or "+lookup" in spec_raw or lookup_val == 1 or mtp_val != 1):
                raise RuntimeError(
                    f"startup INFO drafting contradicts --drafting on for module {canon_mid!r} "
                    f"(lookup is disabled without explicit lookup mode): "
                    f"spec={spec_raw!r}, mtp={mtp_val}, lookup={lookup_val}"
                )
        elif req_label == "mtp":
            if spec_raw in ("", "off", "none", "lookup") or mtp_val != 1 or lookup_val == 1 or "+lookup" in spec_raw:
                raise RuntimeError(
                    f"startup INFO drafting contradicts requested 'mtp': spec={spec_raw!r}, mtp={mtp_val}, lookup={lookup_val}"
                )
        elif req_label == "lookup":
            if "lookup" not in spec_raw or lookup_val != 1:
                raise RuntimeError(
                    f"startup INFO drafting contradicts requested 'lookup': spec={spec_raw!r}, mtp={mtp_val}, lookup={lookup_val}"
                )
        elif req_label == "mtp+lookup":
            if spec_raw != "mtp+lookup" or mtp_val != 1 or lookup_val != 1:
                raise RuntimeError(
                    f"startup INFO drafting contradicts requested 'mtp+lookup': spec={spec_raw!r}, mtp={mtp_val}, lookup={lookup_val}"
                )
        elif req_label in ("dspark", "dspark+lookup", "dfly2", "dfly2+lookup", "dflash2", "dflash2+lookup"):
            base_kind = req_label.split("+", 1)[0]
            if spec_raw in ("", "off", "none", "lookup"):
                raise RuntimeError(
                    f"startup INFO drafting contradicts requested {req_label!r} (selected drafter {selected_file_kind!r}): "
                    f"spec={spec_raw!r}, mtp={mtp_val}, lookup={lookup_val}"
                )
            if base_kind in ("dspark", "dfly2"):
                if mtp_val != 1:
                    raise RuntimeError(
                        f"startup INFO drafting contradicts requested {req_label!r}: spec={spec_raw!r}, mtp={mtp_val}"
                    )
                # Reject mismatched drafter family (e.g. --dspark selected but INFO reports dfly2/dflash2).
                spec_base = spec_raw.split("+", 1)[0]
                if spec_base not in (base_kind, "mtp"):
                    raise RuntimeError(
                        f"startup INFO drafting spec={spec_raw!r} conflicts with selected drafter {base_kind!r}"
                    )
            elif base_kind == "dflash2":
                if not spec_raw.startswith("dflash2") or mtp_val == 1:
                    raise RuntimeError(
                        f"startup INFO drafting contradicts requested {req_label!r}: spec={spec_raw!r}, mtp={mtp_val}"
                    )
            if "+lookup" in req_label:
                if lookup_val != 1 or "lookup" not in spec_raw:
                    raise RuntimeError(
                        f"startup INFO drafting contradicts requested {req_label!r}: spec={spec_raw!r}, lookup={lookup_val}"
                    )
            elif lookup_val == 1 or "lookup" in spec_raw:
                raise RuntimeError(
                    f"startup INFO drafting reported unexpected lookup for {req_label!r}: spec={spec_raw!r}, lookup={lookup_val}"
                )


def _normalize_device_name_for_compare(name: str) -> str:
    return re.sub(r"[\s_]+", " ", (name or "").strip().lower())


def _device_name_matches(probed_name: str, expected_spec: DeviceSpec) -> bool:
    """Verify a probed GPU model name matches the expected DeviceSpec card type without false positives."""
    p_norm = _normalize_device_name_for_compare(probed_name)
    e_norm = _normalize_device_name_for_compare(expected_spec.name)
    if not p_norm or not e_norm:
        return False
    # Match expected model token sequence on word boundaries, and disallow an extra trailing "ti"
    # when the expected spec is non-Ti (e.g. RTX 3090 must not match RTX 3090 Ti).
    pat = r"(?<![a-z0-9])" + re.escape(e_norm) + r"(?![a-z0-9])"
    if not re.search(pat, p_norm):
        return False
    if not e_norm.endswith(" ti") and re.search(re.escape(e_norm) + r"\s+ti(?![a-z0-9])", p_norm):
        return False
    return True


def _device_names_consistent(native_name: str, host_name: str) -> bool:
    """Check whether native VRAM name and host probe name agree before merging."""
    n_norm = _normalize_device_name_for_compare(native_name)
    h_norm = _normalize_device_name_for_compare(host_name)
    if not n_norm or not h_norm:
        return True
    if n_norm == h_norm:
        return True
    # Allow vendor prefix differences (e.g. 'RTX 5060 Ti' vs 'NVIDIA GeForce RTX 5060 Ti'),
    # while rejecting distinct suffixes like 'RTX 3090' vs 'RTX 3090 Ti' or different card numbers.
    for short, long_s in ((n_norm, h_norm), (h_norm, n_norm)):
        pat = r"(?<![a-z0-9])" + re.escape(short) + r"(?![a-z0-9])"
        if re.search(pat, long_s):
            if not short.endswith(" ti") and re.search(re.escape(short) + r"\s+ti(?![a-z0-9])", long_s):
                return False
            return True
    return False


_GPU_UUID_RE = re.compile(
    r"\A(?:(?:gpu|mig)-)?(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32})\Z"
)
_GPU_UUID_PLACEHOLDERS = frozenset((
    "",
    "-",
    "0",
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "nil",
    "unset",
    "default",
    "not_supported",
    "not supported",
    "unsupported",
))


def _normalize_gpu_uuid(raw: str) -> str:
    """Canonicalize a hardware GPU UUID to '<prefix>-8-4-4-4-12' lowercase, rejecting placeholders/zeros (P0-08)."""
    s = (raw or "").strip().lower()
    if s in _GPU_UUID_PLACEHOLDERS:
        return ""
    if not _GPU_UUID_RE.fullmatch(s):
        return ""
    prefix = "gpu-"
    core = s
    if core.startswith("gpu-"):
        prefix = "gpu-"
        core = core[4:]
    elif core.startswith("mig-"):
        prefix = "mig-"
        core = core[4:]
    hex_only = core.replace("-", "")
    if len(hex_only) != 32 or set(hex_only) <= {"0"}:
        return ""
    return (
        f"{prefix}{hex_only[0:8]}-{hex_only[8:12]}-{hex_only[12:16]}-"
        f"{hex_only[16:20]}-{hex_only[20:32]}"
    )


def _extract_info_common_ids(info: Mapping[str, Any], gpu_count: int) -> Tuple[List[str], List[str]]:
    """Extract optional per-slot PCI bus IDs and GPU UUIDs reported by engine INFO lines."""
    pcis = [""] * gpu_count
    uuids = [""] * gpu_count
    raw_pcis = info.get("device_pcis", info.get("pcis", info.get("pci")))
    if raw_pcis is not None:
        parts = [p.strip() for p in str(raw_pcis).split(",") if p.strip()]
        if len(parts) == gpu_count:
            for i, p in enumerate(parts):
                if p != "-":
                    norm_p = _normalize_pci_bus_id(p)
                    if not norm_p:
                        raise RuntimeError(f"malformed PCI bus id in INFO: {p!r}")
                    pcis[i] = norm_p
    raw_uuids = info.get("device_uuids", info.get("uuids", info.get("uuid")))
    if raw_uuids is not None:
        parts = [u.strip() for u in str(raw_uuids).split(",") if u.strip()]
        if len(parts) == gpu_count:
            for i, u in enumerate(parts):
                uuids[i] = _normalize_gpu_uuid(u)
    return pcis, uuids


def _validate_device_capacities(
    reported_total_bytes: Sequence[int],
    expected_topology: TopologySpec,
    *,
    source_label: str,
    reported_names: Optional[Sequence[Optional[str]]] = None,
) -> None:
    """Verify each runtime slot IN ORDER against expected_topology.devices capacity and card type."""
    if len(reported_total_bytes) != expected_topology.gpu_count:
        raise RuntimeError(
            f"{source_label} device count ({len(reported_total_bytes)}) != topology "
            f"{expected_topology.topology_id!r} gpu_count={expected_topology.gpu_count}"
        )
    if reported_names is not None and len(reported_names) != expected_topology.gpu_count:
        raise RuntimeError(
            f"{source_label} device name count ({len(reported_names)}) != topology "
            f"{expected_topology.topology_id!r} gpu_count={expected_topology.gpu_count}"
        )
    for slot_i, (exp_dev, total_b) in enumerate(zip(expected_topology.devices, reported_total_bytes)):
        rep_gib = float(total_b) / float(1 << 30)
        exp_gb = float(exp_dev.vram_gb)
        # Usable NVIDIA VRAM is typically 95..100% of nominal GB (e.g. 15.54..15.93 GiB for 16 GB,
        # 23.68..24.00 GiB for 24 GB). Reject out-of-order or wrong-capacity cards tightly.
        if rep_gib <= 0.0 or rep_gib < exp_gb * 0.92 or rep_gib > exp_gb * 1.05:
            raise RuntimeError(
                f"{source_label} slot {slot_i} VRAM capacity mismatch for topology {expected_topology.topology_id!r}: "
                f"reported {rep_gib:.2f} GiB vs expected {exp_gb:.1f} GB ({exp_dev.name})"
            )
        if reported_names is not None:
            pname = reported_names[slot_i]
            if pname is not None and str(pname).strip():
                if not _device_name_matches(str(pname), exp_dev):
                    raise RuntimeError(
                        f"{source_label} slot {slot_i} card type mismatch for topology {expected_topology.topology_id!r}: "
                        f"probed {pname!r} does not match expected {exp_dev.name!r}"
                    )


def _extract_meta_layer_and_hidden(meta: Optional[Mapping[str, Any]]) -> Tuple[int, int]:
    """Extract (layers, hidden) from INFO or GGUF metadata, rejecting contradictory dimension aliases."""
    if not meta:
        return 0, 0
    layer_vals: Dict[str, int] = {}
    hidden_vals: Dict[str, int] = {}
    for k, v in meta.items():
        if _is_info_layer_alias(k):
            if type(v) is not int or v <= 0:  # noqa: E721
                raise ValueError(f"invalid non-positive or non-integer layer alias {k}={v!r}")
            layer_vals[k] = int(v)
        elif _is_info_hidden_alias(k):
            if type(v) is not int or v <= 0:  # noqa: E721
                raise ValueError(f"invalid non-positive or non-integer hidden alias {k}={v!r}")
            hidden_vals[k] = int(v)
    if len(set(layer_vals.values())) > 1:
        raise ValueError(f"contradictory layer dimension aliases: {layer_vals!r}")
    if len(set(hidden_vals.values())) > 1:
        raise ValueError(f"contradictory hidden dimension aliases: {hidden_vals!r}")
    layers = next(iter(layer_vals.values()), 0)
    hidden = next(iter(hidden_vals.values()), 0)
    return layers, hidden


def _backend_compatible_with_topology(exp_backend: str, expected_topology: TopologySpec) -> bool:
    """Verify the reported backend is compatible with the expected topology's device architecture."""
    if exp_backend == "cpu":
        return expected_topology.gpu_count == 0
    if any(d.arch.lower().startswith("sm_") for d in expected_topology.devices):
        return exp_backend == "cuda"
    return exp_backend in ("cuda", "hip", "sycl", "metal", "cuda+sycl")


def validate_serve_hardware_and_model(
    res: ServeProtocolResult,
    *,
    expected_model_id: str,
    expected_topology: TopologySpec,
    expected_gpus: Sequence[int],
    expected_backend: str = "cuda",
    expected_kv: Optional[str] = None,
    repeatable: bool = False,
    host_gpus: Optional[Sequence[Mapping[str, Any]]] = None,
    probe_host_on_empty_vram: bool = False,
    env: Optional[Mapping[str, str]] = None,
    checkpoint_meta: Optional[Mapping[str, Any]] = None,
    expected_serve_cmd: Optional[Sequence[str]] = None,
    cmd_prefix_len: int = 1,
    release_evidence: bool = False,
    has_bound_final_nextn: bool = False,
    checkpoint_id: str = "",
    session_id: str = "",
    ordered_response_ids: Sequence[str] = (),
) -> ServeHardwareValidation:
    """Strictly validate INFO and VRAM lines against expected topology, ordered slots, KV, backend, and variant.

    - Requires a stable common hardware identifier (matching PCI bus ID or GPU UUID) to corroborate
      a nameless native VRAM row OR a host-only module slot (never verifies by ordinal alone).
    - Compares native VRAM names vs host probe names BEFORE overwriting.
    - Rejects contradictory dimension aliases on the same or repeated INFO/GGUF metadata rows.
    - Verifies release dimensions against the launch manifest for EVERY launch family (e.g. ds4 40L/5120d).
    - Verifies EVERY device slot exists for multi-card topologies and exports actual READY capacity.
    """
    canonical_expected = normalize_launch_model(expected_model_id)
    exp_backend = expected_backend.strip().lower()

    if type(res.ready_context) is not int or res.ready_context < 16:  # noqa: E721
        raise RuntimeError(f"invalid session READY context capacity: {res.ready_context!r} (expected int >= 16)")

    # Reject CPU or incompatible backend against expected GPU topology.
    if exp_backend == "cpu" and expected_topology.gpu_count > 0:
        raise RuntimeError(
            f"backend 'cpu' cannot be evaluated against GPU topology ceiling {expected_topology.topology_id!r}"
        )
    if not _backend_compatible_with_topology(exp_backend, expected_topology):
        raise RuntimeError(
            f"backend {exp_backend!r} is incompatible with topology {expected_topology.topology_id!r} "
            f"({[d.arch for d in expected_topology.devices]})"
        )

    # 1. Validate loaded model identity (rejecting engine_kind vs arch conflicts) and variant dimensions.
    resolved_model, raw_kind, raw_arch = _resolve_loaded_model_from_info(res.info)
    if raw_arch in OUT_OF_SCOPE_ARCHS or raw_kind in OUT_OF_SCOPE_ARCHS:
        raise RuntimeError(
            f"loaded model variant is out of 6-model launch scope: "
            f"engine_kind={raw_kind!r}, arch={raw_arch!r} (expected {canonical_expected!r})"
        )
    if resolved_model is None:
        raise RuntimeError(
            f"INFO missing or unrecognized loaded model identity "
            f"(engine_kind={raw_kind!r}, arch={raw_arch!r}, expected={canonical_expected!r})"
        )
    if resolved_model != canonical_expected:
        raise RuntimeError(
            f"loaded model identity mismatch: expected {canonical_expected!r}, "
            f"INFO reported engine_kind={raw_kind!r} arch={raw_arch!r} (resolved={resolved_model!r})"
        )

    if checkpoint_meta:
        ckpt_arch = str(checkpoint_meta.get("general.architecture", "")).strip().lower()
        if ckpt_arch:
            if ckpt_arch in OUT_OF_SCOPE_ARCHS:
                raise RuntimeError(
                    f"checkpoint GGUF architecture {ckpt_arch!r} is out of 6-model launch scope"
                )
            ckpt_mapped = _ARCH_TO_LAUNCH_MODEL.get(ckpt_arch)
            if ckpt_mapped is None or ckpt_mapped != canonical_expected:
                raise RuntimeError(
                    f"checkpoint GGUF architecture {ckpt_arch!r} conflicts with expected model {canonical_expected!r}"
                )

    try:
        info_layers, info_hidden = _extract_meta_layer_and_hidden(res.info)
        ckpt_layers, ckpt_hidden = _extract_meta_layer_and_hidden(checkpoint_meta)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if info_layers > 0 and ckpt_layers > 0 and info_layers != ckpt_layers:
        raise RuntimeError(
            f"layer count mismatch between INFO (layers={info_layers}) and checkpoint metadata (block_count={ckpt_layers})"
        )
    if info_hidden > 0 and ckpt_hidden > 0 and info_hidden != ckpt_hidden:
        raise RuntimeError(
            f"hidden dim mismatch between INFO (hidden={info_hidden}) and checkpoint metadata (embedding_length={ckpt_hidden})"
        )
    eff_layers = info_layers or ckpt_layers
    eff_hidden = info_hidden or ckpt_hidden
    nextn_n = 0
    if checkpoint_meta:
        for mk, mv in checkpoint_meta.items():
            if mk.endswith(".nextn_predict_layers") and type(mv) is int and mv >= 0:  # noqa: E721
                nextn_n = int(mv)

    exp_layers, exp_hidden = _get_manifest_launch_dimensions(canonical_expected)
    eff_trunk_layers = (
        _glm53_effective_trunk_layers(eff_layers, nextn_n, has_bound_final_nextn)
        if canonical_expected == "glm53"
        else eff_layers
    )

    if canonical_expected == "glm53":
        if eff_layers >= 70 or (eff_layers > 0 and eff_layers != exp_layers and eff_trunk_layers != exp_layers):
            raise RuntimeError(
                f"metadata reports {eff_layers} layers (out-of-scope variant) "
                f"which conflicts with the {exp_layers}-layer / {exp_hidden}-hidden glm53 launch family"
            )
        if eff_hidden > 0 and eff_hidden != exp_hidden:
            raise RuntimeError(
                f"metadata reports hidden dim {eff_hidden} which conflicts with {exp_layers}-layer / {exp_hidden}-hidden glm53"
            )
    elif canonical_expected == "ik2":
        if eff_layers >= 48 or eff_hidden >= 4608:
            raise RuntimeError(
                f"metadata reports {eff_layers}L/{eff_hidden}d (out-of-scope 48L/4608d variant) "
                f"which cannot map into the {exp_layers}-layer / {exp_hidden}-hidden ik2 launch family"
            )
        if eff_layers > 0 and eff_layers != exp_layers:
            raise RuntimeError(
                f"ik2 layer metadata ({eff_layers}L) conflicts with the {exp_layers}-layer / {exp_hidden}-hidden launch variant"
            )
        if eff_hidden > 0 and eff_hidden != exp_hidden:
            raise RuntimeError(
                f"ik2 hidden dim metadata ({eff_hidden}d) conflicts with the {exp_layers}-layer / {exp_hidden}-hidden launch variant "
                "(second variant is 48L/4608d)"
            )
    else:
        if eff_layers == exp_layers and eff_hidden > 0 and eff_hidden != exp_hidden:
            raise RuntimeError(
                f"metadata reports conflicting hidden dim {eff_hidden} for {eff_layers}-layer {canonical_expected!r} "
                f"(expected {exp_hidden})"
            )

    # Require launch manifest dimensions (exp_layers, exp_hidden) to verify release variant for EVERY family!
    dims_match_manifest = (eff_trunk_layers == exp_layers and eff_hidden == exp_hidden)
    if dims_match_manifest:
        variant_verified = True
        variant_source = (
            "gguf_and_info"
            if (ckpt_layers > 0 and info_layers > 0)
            else ("info_metadata" if info_layers > 0 else "gguf_header")
        )
    else:
        variant_verified = False
        variant_source = "unverified"
        if release_evidence:
            raise RuntimeError(
                f"release dimensions for {canonical_expected!r} do not match launch manifest "
                f"(got layers={eff_layers}, hidden={eff_hidden}; expected layers={exp_layers}, hidden={exp_hidden})"
            )

    # 2. Validate backend match (fail closed if missing, mismatched, or incompatible with topology).
    info_backend = str(res.info.get("backend", "")).strip().lower()
    if not info_backend:
        raise RuntimeError(
            f"INFO missing required backend= field (expected backend={exp_backend!r})"
        )
    if info_backend == "cpu" and expected_topology.gpu_count > 0:
        raise RuntimeError(
            f"INFO reported backend='cpu' against GPU topology ceiling {expected_topology.topology_id!r}"
        )
    if info_backend != exp_backend:
        raise RuntimeError(
            f"backend mismatch: expected {exp_backend!r}, INFO reported backend={info_backend!r}"
        )

    # 2b. If INFO reports repeatable=0/1, verify it matches expected mode.
    if "repeatable" in res.info:
        rep_raw = str(res.info["repeatable"]).strip().lower()
        if rep_raw in ("1", "true", "on") and not repeatable:
            raise RuntimeError("fast mode session reported INFO repeatable=1")
        if rep_raw in ("0", "false", "off") and repeatable:
            raise RuntimeError("repeatable mode session reported INFO repeatable=0")

    # 2c. Validate startup INFO spec / mtp / lookup consistency against serve_cmd (P1-02).
    _validate_startup_drafting_info(
        res.info,
        serve_cmd=expected_serve_cmd,
        cmd_prefix_len=cmd_prefix_len,
        model_id=canonical_expected,
    )

    # 3. Validate effective INFO kv label (separate from physical storage) and native tail suffix.
    info_kv_raw = str(res.info.get("kv", "")).strip().lower()
    if expected_kv is not None:
        if not info_kv_raw:
            raise RuntimeError(
                f"INFO missing required kv= field (requested --kv {expected_kv!r})"
            )
        exp_info_kv = effective_kv_info_format(expected_kv, model_id=canonical_expected, repeatable=repeatable)
        try:
            got_info_kv = effective_kv_info_format(info_kv_raw, model_id=canonical_expected, repeatable=repeatable)
        except ValueError:
            got_info_kv = info_kv_raw
        if got_info_kv != exp_info_kv:
            raise RuntimeError(
                f"effective KV mismatch: requested --kv {expected_kv!r} (expected INFO kv {exp_info_kv!r}), "
                f"INFO reported kv={info_kv_raw!r} (resolved {got_info_kv!r})"
            )
        if canonical_expected not in MODULE_BACKEND_MODELS:
            exp_tail = _parse_kv_tail_tokens(expected_kv, model_id=canonical_expected)
            got_tail = _parse_kv_tail_tokens(info_kv_raw, model_id=canonical_expected)
            if got_tail != exp_tail:
                raise RuntimeError(
                    f"effective KV tail mismatch: requested --kv {expected_kv!r} (tail={exp_tail}), "
                    f"INFO reported kv={info_kv_raw!r} (tail={got_tail})"
                )
            effective_kv = _format_effective_kv_with_tail(
                info_kv_raw, model_id=canonical_expected, repeatable=repeatable
            )
        else:
            effective_kv = got_info_kv
        physical_kv = effective_kv_storage_format(expected_kv, model_id=canonical_expected, repeatable=repeatable)
    else:
        if info_kv_raw:
            try:
                effective_kv = _format_effective_kv_with_tail(
                    info_kv_raw, model_id=canonical_expected, repeatable=repeatable
                )
            except ValueError:
                effective_kv = info_kv_raw
        else:
            effective_kv = ""
        physical_kv = (
            effective_kv_storage_format(info_kv_raw, model_id=canonical_expected, repeatable=repeatable)
            if info_kv_raw
            else ""
        )

    # 4. Validate GPU count, ordered runtime slots, PCI/UUID corroboration, native vs host names, and slot existence.
    exp_gpu_list = [int(g) for g in expected_gpus]
    if len(exp_gpu_list) != expected_topology.gpu_count:
        raise RuntimeError(
            f"GPU count mismatch for topology {expected_topology.topology_id!r}: "
            f"topology requires {expected_topology.gpu_count} GPU(s), got {exp_gpu_list}"
        )
    if "gpus" in res.info:
        info_gpus = int(res.info["gpus"])
        if info_gpus != expected_topology.gpu_count:
            raise RuntimeError(
                f"INFO gpus={info_gpus} does not match topology {expected_topology.topology_id!r} "
                f"gpu_count={expected_topology.gpu_count}"
            )

    host_by_runtime: Dict[int, Mapping[str, Any]] = {}
    host_supplied = host_gpus is not None
    if host_gpus is not None:
        for idx, rec in enumerate(host_gpus):
            r_idx = int(rec.get("runtime_index", rec.get("index", idx)))
            host_by_runtime[r_idx] = rec
    elif probe_host_on_empty_vram:
        for rec in probe_host_nvidia_gpus(env=env):
            host_by_runtime[int(rec["runtime_index"])] = rec

    # Verify EVERY requested device slot exists when host GPU inventory is available (especially multi-card).
    if host_supplied or host_by_runtime:
        missing_slots = [g for g in exp_gpu_list if g not in host_by_runtime]
        if missing_slots:
            raise RuntimeError(
                f"device slot(s) {missing_slots} missing from host GPU inventory for topology "
                f"{expected_topology.topology_id!r} (requested GPUs {exp_gpu_list}, available {sorted(host_by_runtime.keys())})"
            )

    vram_entries = parse_vram_lines(res.vram_lines)
    if vram_entries:
        if len(vram_entries) != expected_topology.gpu_count:
            raise RuntimeError(
                f"VRAM line count ({len(vram_entries)}) does not match topology "
                f"{expected_topology.topology_id!r} gpu_count={expected_topology.gpu_count}"
            )
        vram_devs: List[int] = []
        vram_totals: List[int] = []
        vram_pcis: List[str] = []
        vram_uuids: List[str] = []
        vram_names: List[Optional[str]] = []
        for ve in vram_entries:
            if "dev" not in ve or type(ve["dev"]) is not int:  # noqa: E721
                raise RuntimeError(f"malformed VRAM line missing integer dev= field: {ve!r}")
            vram_devs.append(int(ve["dev"]))
            if "total" not in ve or type(ve["total"]) is not int or int(ve["total"]) <= 0:  # noqa: E721
                raise RuntimeError(f"malformed VRAM line missing positive integer total= field: {ve!r}")
            vram_totals.append(int(ve["total"]))
            raw_pci = str(ve.get("pci", "")).strip()
            if raw_pci and raw_pci != "-":
                norm_pci = _normalize_pci_bus_id(raw_pci)
                if not norm_pci:
                    raise RuntimeError(f"malformed PCI bus id in VRAM line: pci={raw_pci!r}")
                vram_pcis.append(norm_pci)
            elif expected_topology.gpu_count > 1:
                raise RuntimeError(f"multi-GPU VRAM line missing PCI bus id: {ve!r}")
            else:
                vram_pcis.append("")
            vram_uuids.append(_normalize_gpu_uuid(str(ve.get("uuid", ""))))
            raw_name = str(ve.get("name", "")).strip()
            vram_names.append(raw_name if raw_name else None)

        if len(set(vram_devs)) != len(vram_devs):
            raise RuntimeError(f"duplicate dev IDs reported in VRAM lines: {vram_devs}")

        local_expected = list(range(expected_topology.gpu_count))
        if vram_devs == local_expected:
            mapped_phys = list(exp_gpu_list)
        elif vram_devs == exp_gpu_list:
            mapped_phys = list(vram_devs)
        else:
            raise RuntimeError(
                f"VRAM device IDs {vram_devs} match neither ordered local indices {local_expected} "
                f"nor ordered --gpus {exp_gpu_list} for topology {expected_topology.topology_id!r}"
            )

        non_empty_pcis = [p for p in vram_pcis if p]
        if len(set(non_empty_pcis)) != len(non_empty_pcis):
            raise RuntimeError(f"duplicate PCI bus IDs reported across VRAM lines: {vram_pcis}")
        non_empty_uuids = [u for u in vram_uuids if u]
        if len(set(non_empty_uuids)) != len(non_empty_uuids):
            raise RuntimeError(f"duplicate GPU UUIDs reported across VRAM lines: {vram_uuids}")

        # Corroborate EACH ordered runtime slot via stable common hardware ID (matching PCI or UUID),
        # comparing native vs host names BEFORE overwriting.
        eff_names: List[Optional[str]] = list(vram_names)
        mapped_records: List[Dict[str, Any]] = []
        corroborated_slots = 0
        for slot_i, (local_dev, phys_gpu, total_b, pci, v_uuid) in enumerate(
            zip(vram_devs, mapped_phys, vram_totals, vram_pcis, vram_uuids)
        ):
            native_name = vram_names[slot_i]
            probed_name = native_name
            slot_corroborated = False
            common_id_matched = False
            matched_id_kind: Optional[str] = None
            matched_id_value: Optional[str] = None
            if native_name is not None and not _device_name_matches(native_name, expected_topology.devices[slot_i]):
                raise RuntimeError(
                    f"VRAM slot {slot_i} native card type mismatch for topology {expected_topology.topology_id!r}: "
                    f"VRAM reported {native_name!r} vs expected {expected_topology.devices[slot_i].name!r}"
                )
            if host_by_runtime and phys_gpu in host_by_runtime:
                hrec = host_by_runtime[phys_gpu]
                h_backend = str(hrec.get("backend", "cuda")).strip().lower()
                if h_backend and h_backend != exp_backend:
                    raise RuntimeError(
                        f"host probe backend mismatch for slot {slot_i} (mapped GPU {phys_gpu}): "
                        f"host probe backend={h_backend!r} != expected {exp_backend!r}"
                    )
                h_pci = _normalize_pci_bus_id(str(hrec.get("pci", "")))
                if pci and h_pci and pci != h_pci:
                    raise RuntimeError(
                        f"PCI mismatch for slot {slot_i} (local dev={local_dev}, mapped GPU {phys_gpu}): "
                        f"VRAM reported {pci!r}, host probe reported {h_pci!r}"
                    )
                h_uuid = _normalize_gpu_uuid(str(hrec.get("uuid", "")))
                if v_uuid and h_uuid and v_uuid != h_uuid:
                    raise RuntimeError(
                        f"UUID mismatch for slot {slot_i} (local dev={local_dev}, mapped GPU {phys_gpu}): "
                        f"VRAM reported {v_uuid!r}, host probe reported {h_uuid!r}"
                    )
                pci_match = bool(pci and h_pci and pci == h_pci)
                uuid_match = bool(v_uuid and h_uuid and v_uuid == h_uuid)
                common_id_matched = pci_match or uuid_match
                if pci_match:
                    matched_id_kind = "pci"
                    matched_id_value = pci
                elif uuid_match:
                    matched_id_kind = "uuid"
                    matched_id_value = v_uuid

                h_name = str(hrec.get("name", "")).strip()
                # Compare native vs host names BEFORE overwriting!
                if native_name is not None and h_name and not _device_names_consistent(native_name, h_name):
                    raise RuntimeError(
                        f"native vs host card name mismatch for slot {slot_i} (mapped GPU {phys_gpu}): "
                        f"VRAM reported {native_name!r}, host probe reported {h_name!r}"
                    )
                if h_name:
                    eff_names[slot_i] = h_name
                    probed_name = h_name
                h_total = int(hrec.get("total_bytes", 0))
                if h_total <= 0:
                    raise RuntimeError(
                        f"host probe slot {slot_i} (mapped GPU {phys_gpu}) reported non-positive VRAM bytes: {h_total}"
                    )
                exp_gb = float(expected_topology.devices[slot_i].vram_gb)
                h_gib = float(h_total) / float(1 << 30)
                if h_gib < exp_gb * 0.92 or h_gib > exp_gb * 1.05:
                    raise RuntimeError(
                        f"host probe slot {slot_i} VRAM mismatch for mapped GPU {phys_gpu}: "
                        f"{h_gib:.2f} GiB vs expected {exp_gb:.1f} GB"
                    )
                # Require stable common hardware ID (matching PCI or valid non-placeholder UUID) to corroborate!
                if h_name and common_id_matched:
                    slot_corroborated = True
            if not slot_corroborated:
                matched_id_kind = None
                matched_id_value = None
            else:
                corroborated_slots += 1
            mapped_records.append(
                {
                    "slot": slot_i,
                    "local_dev": local_dev,
                    "requested_gpu": phys_gpu,
                    "pci": pci or None,
                    "uuid": v_uuid or None,
                    "total_bytes": total_b,
                    "name": probed_name,
                    "identity_corroborated": slot_corroborated,
                    "matched_id_kind": matched_id_kind,
                    "matched_id_value": matched_id_value,
                }
            )

        _validate_device_capacities(
            vram_totals,
            expected_topology,
            source_label="VRAM",
            reported_names=eff_names,
        )
        all_corroborated = corroborated_slots == expected_topology.gpu_count
        return ServeHardwareValidation(
            model_id=canonical_expected,
            topology_id=expected_topology.topology_id,
            backend=exp_backend,
            effective_kv=effective_kv,
            vram_verified=all_corroborated,
            vram_source="serve_vram+host_probe" if all_corroborated else "serve_vram_uncorroborated",
            mapped_devices=tuple(mapped_records),
            variant_verified=variant_verified,
            variant_source=variant_source,
            ready_context=int(res.ready_context),
            physical_kv_storage=physical_kv,
            checkpoint_id=checkpoint_id,
            session_id=session_id,
            ordered_response_ids=tuple(str(x) for x in ordered_response_ids),
        )

    # Zero VRAM rows emitted: valid ONLY for authentic module backends with INFO gpus == gpu_count.
    if canonical_expected not in MODULE_BACKEND_MODELS:
        raise RuntimeError(
            f"VRAM line count (0) does not match topology {expected_topology.topology_id!r} "
            f"gpu_count={expected_topology.gpu_count} for native model {canonical_expected!r}"
        )
    if "gpus" not in res.info:
        raise RuntimeError(
            f"module backend {canonical_expected!r} emitted zero VRAM rows and omitted INFO gpus= count"
        )

    info_pcis, info_uuids = _extract_info_common_ids(res.info, expected_topology.gpu_count)

    if host_by_runtime and all(g in host_by_runtime for g in exp_gpu_list):
        probed_totals: List[int] = []
        probed_pcis: List[str] = []
        probed_names: List[Optional[str]] = []
        mapped_records = []
        corroborated_slots = 0
        for local_i, phys_gpu in enumerate(exp_gpu_list):
            rec = host_by_runtime[phys_gpu]
            h_backend = str(rec.get("backend", "cuda")).strip().lower()
            if h_backend and h_backend != exp_backend:
                raise RuntimeError(
                    f"host probe backend mismatch for GPU {phys_gpu}: "
                    f"host probe backend={h_backend!r} != expected {exp_backend!r}"
                )
            tb = int(rec.get("total_bytes", 0))
            pci = _normalize_pci_bus_id(str(rec.get("pci", "")))
            h_uuid = _normalize_gpu_uuid(str(rec.get("uuid", "")))
            pname = str(rec.get("name", "")).strip() or None
            if tb <= 0:
                raise RuntimeError(f"host probe GPU {phys_gpu} reported non-positive VRAM bytes: {tb}")
            if expected_topology.gpu_count > 1 and not pci:
                raise RuntimeError(f"host probe GPU {phys_gpu} missing PCI bus id for multi-GPU topology")
            i_pci = info_pcis[local_i]
            i_uuid = info_uuids[local_i]
            if i_pci and pci and i_pci != pci:
                raise RuntimeError(
                    f"module INFO PCI mismatch for slot {local_i} (GPU {phys_gpu}): "
                    f"INFO reported {i_pci!r}, host probe reported {pci!r}"
                )
            if i_uuid and h_uuid and i_uuid != h_uuid:
                raise RuntimeError(
                    f"module INFO UUID mismatch for slot {local_i} (GPU {phys_gpu}): "
                    f"INFO reported {i_uuid!r}, host probe reported {h_uuid!r}"
                )
            pci_match = bool(i_pci and pci and i_pci == pci)
            uuid_match = bool(i_uuid and h_uuid and i_uuid == h_uuid)
            common_id_matched = pci_match or uuid_match
            matched_id_kind = "pci" if pci_match else ("uuid" if uuid_match else None)
            matched_id_value = pci if pci_match else (h_uuid if uuid_match else None)
            slot_corroborated = bool(pname is not None and common_id_matched)
            if not slot_corroborated:
                matched_id_kind = None
                matched_id_value = None
            else:
                corroborated_slots += 1
            probed_totals.append(tb)
            probed_names.append(pname)
            if pci:
                probed_pcis.append(pci)
            mapped_records.append(
                {
                    "slot": local_i,
                    "local_dev": local_i,
                    "requested_gpu": phys_gpu,
                    "pci": pci or None,
                    "uuid": h_uuid or None,
                    "total_bytes": tb,
                    "name": pname,
                    "identity_corroborated": slot_corroborated,
                    "matched_id_kind": matched_id_kind,
                    "matched_id_value": matched_id_value,
                }
            )
        if len(set(probed_pcis)) != len(probed_pcis):
            raise RuntimeError(f"duplicate PCI bus IDs in host probe for GPUs {exp_gpu_list}: {probed_pcis}")
        _validate_device_capacities(
            probed_totals,
            expected_topology,
            source_label="host_probe",
            reported_names=probed_names,
        )
        all_corroborated = corroborated_slots == expected_topology.gpu_count
        return ServeHardwareValidation(
            model_id=canonical_expected,
            topology_id=expected_topology.topology_id,
            backend=exp_backend,
            effective_kv=effective_kv,
            vram_verified=all_corroborated,
            vram_source="host_probe" if all_corroborated else "host_probe_uncorroborated",
            mapped_devices=tuple(mapped_records),
            variant_verified=variant_verified,
            variant_source=variant_source,
            ready_context=int(res.ready_context),
            physical_kv_storage=physical_kv,
            checkpoint_id=checkpoint_id,
            session_id=session_id,
            ordered_response_ids=tuple(str(x) for x in ordered_response_ids),
        )

    # Valid module transcript without host probe: explicitly mark vram_verified=False.
    unverified_records = tuple(
        {
            "slot": i,
            "local_dev": i,
            "requested_gpu": g,
            "pci": None,
            "uuid": None,
            "total_bytes": None,
            "name": None,
            "identity_corroborated": False,
            "matched_id_kind": None,
            "matched_id_value": None,
        }
        for i, g in enumerate(exp_gpu_list)
    )
    return ServeHardwareValidation(
        model_id=canonical_expected,
        topology_id=expected_topology.topology_id,
        backend=exp_backend,
        effective_kv=effective_kv,
        vram_verified=False,
        vram_source="module_no_vram",
        mapped_devices=unverified_records,
        variant_verified=variant_verified,
        variant_source=variant_source,
        ready_context=int(res.ready_context),
        physical_kv_storage=physical_kv,
        checkpoint_id=checkpoint_id,
        session_id=session_id,
        ordered_response_ids=tuple(str(x) for x in ordered_response_ids),
    )


def _combine_hardware_validations(
    named_validations: Sequence[Tuple[str, ServeHardwareValidation]],
) -> Tuple[bool, str, bool, str, Dict[str, Dict[str, Any]]]:
    """Propagate the weakest hardware and variant verification status across ALL sessions."""
    if not named_validations:
        raise ValueError("named_validations must be non-empty")
    sessions_dict = {name: val.to_dict() for name, val in named_validations}
    all_vram_ok = all(val.vram_verified for _, val in named_validations)
    all_variant_ok = all(val.variant_verified for _, val in named_validations)

    vram_rank = {
        "module_no_vram": 0,
        "host_probe_uncorroborated": 1,
        "serve_vram_uncorroborated": 1,
        "unverified": 1,
        "host_probe": 2,
        "serve_vram": 3,
        "serve_vram+host_probe": 4,
    }
    weakest_vram = min(
        (val for _, val in named_validations),
        key=lambda v: (1 if v.vram_verified else 0, vram_rank.get(v.vram_source, 1)),
    )
    variant_rank = {"unverified": 0, "info_arch": 1, "gguf_header": 2, "info_metadata": 3, "gguf_and_info": 4}
    weakest_variant = min(
        (val for _, val in named_validations),
        key=lambda v: (1 if v.variant_verified else 0, variant_rank.get(v.variant_source, 1)),
    )
    return (
        all_vram_ok,
        weakest_vram.vram_source,
        all_variant_ok,
        weakest_variant.variant_source,
        sessions_dict,
    )


def _parse_eos_from_info(info: Mapping[str, Any]) -> Tuple[int, ...]:
    raw = info.get("eos")
    if raw is None:
        return ()
    if isinstance(raw, int):
        return (raw,)
    out: List[int] = []
    for part in str(raw).split(","):
        s = part.strip()
        if re.fullmatch(r"[0-9]+", s):
            out.append(int(s))
    return tuple(out)


def _pgid_alive_posix(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except OSError as exc:
        return exc.errno == errno.EPERM
    return True


_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_CREATE_SUSPENDED = 0x00000004
_TH32CS_SNAPTHREAD = 0x00000004
_THREAD_SUSPEND_RESUME = 0x0002


def _checked_close_handle(kernel32: Any, handle: int, label: str) -> None:
    """Call Win32 CloseHandle and fail closed on 0 return value or OSError."""
    ok = kernel32.CloseHandle(handle)
    if not ok:
        raise OSError(f"CloseHandle failed for {label} (handle={handle})")


class _WindowsJobObject:
    """Windows Job Object wrapper owning an entire child process tree from suspended creation.

    Configures JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE so descendants are terminated even
    if the leader process exits early or crashes. Protects the acquired Job handle
    from the moment CreateJobObjectW succeeds and checks CloseHandle return values.
    """

    def __init__(self, *, kernel32: Optional[Any] = None) -> None:
        self._kernel32 = kernel32
        self._handle: Optional[int] = None
        self.assigned: bool = False
        self.limit_flags: int = 0

    def create_and_configure(self) -> None:
        import ctypes

        k32 = self._kernel32
        if k32 is None:
            if os.name != "nt":
                raise RuntimeError("_WindowsJobObject requires Windows or an injected kernel32")
            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            self._kernel32 = k32

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError("CreateJobObjectW failed")
        # Own and protect the raw Job handle from the exact instant CreateJobObjectW returns (P0-10).
        try:
            self._handle = int(handle)
        except BaseException as own_exc:
            try:
                _checked_close_handle(k32, handle, "Windows Job Object")
            except BaseException as close_exc:
                raise OSError(f"{own_exc}; Job close failed: {close_exc}") from own_exc
            raise

        try:
            ok = k32.SetInformationJobObject(
                self._handle,
                _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                raise OSError("SetInformationJobObject(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE) failed")
            self.limit_flags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        except BaseException as orig_exc:
            try:
                self.close()
            except BaseException as close_exc:
                raise OSError(f"{orig_exc}; Job close failed: {close_exc}") from orig_exc
            raise

    def assign_process(self, proc_handle: int) -> None:
        if self._handle is None or self._kernel32 is None:
            raise RuntimeError("Windows Job Object is not initialized")
        ok = self._kernel32.AssignProcessToJobObject(self._handle, int(proc_handle))
        if not ok:
            raise OSError("AssignProcessToJobObject failed")
        self.assigned = True

    def terminate_and_close(self, exit_code: int = 1) -> None:
        term_err: Optional[BaseException] = None
        close_err: Optional[BaseException] = None
        if self._handle is not None and self._kernel32 is not None:
            try:
                ok = self._kernel32.TerminateJobObject(self._handle, int(exit_code))
                if not ok:
                    term_err = OSError("TerminateJobObject failed")
            except BaseException as exc:  # noqa: BLE001
                term_err = exc
            finally:
                try:
                    self.close()
                except BaseException as cexc:  # noqa: BLE001
                    close_err = cexc
        if term_err is not None and close_err is not None:
            raise OSError(f"{term_err}; Job close failed: {close_err}") from term_err
        if term_err is not None:
            raise term_err
        if close_err is not None:
            raise close_err

    def close(self) -> None:
        if self._handle is not None and self._kernel32 is not None:
            h = self._handle
            # Do NOT clear self._handle before CloseHandle succeeds (P0-10):
            # if CloseHandle fails, the handle stays preserved for caller visibility / retry.
            _checked_close_handle(self._kernel32, h, "Windows Job Object")
            self._handle = None


_UNCLOSED_WINDOWS_JOBS_LOCK = threading.Lock()
_UNCLOSED_WINDOWS_JOBS: List[_WindowsJobObject] = []


def _retain_unclosed_windows_job(job: _WindowsJobObject) -> None:
    """Retain a Windows Job Object whose CloseHandle failed so its handle is never silently dropped (P0-10)."""
    if job._handle is None:
        return
    with _UNCLOSED_WINDOWS_JOBS_LOCK:
        if not any(existing is job for existing in _UNCLOSED_WINDOWS_JOBS):
            _UNCLOSED_WINDOWS_JOBS.append(job)


def _drain_retained_windows_jobs() -> List[_WindowsJobObject]:
    """Return and clear retained unclosed Windows Job Objects (for diagnostics/cleanup retries)."""
    with _UNCLOSED_WINDOWS_JOBS_LOCK:
        items = list(_UNCLOSED_WINDOWS_JOBS)
        _UNCLOSED_WINDOWS_JOBS.clear()
        return items


def _resume_windows_process_threads(pid: int, *, kernel32: Any) -> int:
    """Resume suspended thread(s) of a CREATE_SUSPENDED Windows child via Toolhelp32, checking CloseHandle."""
    import ctypes

    class _THREADENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_uint32),
            ("cntUsage", ctypes.c_uint32),
            ("th32ThreadID", ctypes.c_uint32),
            ("th32OwnerProcessID", ctypes.c_uint32),
            ("tpBasePri", ctypes.c_long),
            ("tpDeltaPri", ctypes.c_long),
            ("dwFlags", ctypes.c_uint32),
        ]

    invalid_h = ctypes.c_void_p(-1).value
    snap = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
    if not snap or snap == -1 or snap == invalid_h:
        raise OSError(f"CreateToolhelp32Snapshot failed while resuming pid={pid}")
    resumed = 0
    primary_err: Optional[BaseException] = None
    close_errors: List[str] = []
    try:
        entry = _THREADENTRY32()
        entry.dwSize = ctypes.sizeof(entry)
        has_entry = bool(kernel32.Thread32First(snap, ctypes.byref(entry)))
        while has_entry:
            if int(entry.th32OwnerProcessID) == int(pid):
                h_thr = kernel32.OpenThread(_THREAD_SUSPEND_RESUME, False, int(entry.th32ThreadID))
                if not h_thr:
                    raise OSError(f"OpenThread failed for tid={entry.th32ThreadID} (pid={pid})")
                try:
                    prev = int(kernel32.ResumeThread(h_thr))
                    if prev < 0 or prev == 0xFFFFFFFF:
                        raise OSError(f"ResumeThread failed for tid={entry.th32ThreadID} (pid={pid})")
                    resumed += 1
                finally:
                    try:
                        _checked_close_handle(kernel32, h_thr, f"thread handle tid={entry.th32ThreadID}")
                    except BaseException as cexc:  # noqa: BLE001
                        close_errors.append(str(cexc))
            entry.dwSize = ctypes.sizeof(entry)
            has_entry = bool(kernel32.Thread32Next(snap, ctypes.byref(entry)))
        if resumed < 1:
            raise OSError(f"no suspended primary thread found for Windows child pid={pid}")
    except BaseException as exc:  # noqa: BLE001
        primary_err = exc
    finally:
        try:
            _checked_close_handle(kernel32, snap, f"Toolhelp32 snapshot for pid={pid}")
        except BaseException as cexc:  # noqa: BLE001
            close_errors.append(str(cexc))

    if primary_err is not None:
        if close_errors:
            raise OSError(f"{primary_err}; handle close failed: {'; '.join(close_errors)}") from primary_err
        raise primary_err
    if close_errors:
        raise OSError(f"CloseHandle failed while resuming pid={pid}: {'; '.join(close_errors)}")
    return resumed


def _spawn_windows_process_in_job(
    cmd: Sequence[str],
    popen_kwargs: Mapping[str, Any],
    *,
    kernel32: Optional[Any] = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    win_job: Optional[_WindowsJobObject] = None,
    _run_fn: Optional[Any] = None,
) -> Tuple[Any, _WindowsJobObject]:
    """Create a kill-on-close Windows Job, spawn child CREATE_SUSPENDED, assign BEFORE run, then resume.

    Keeps ownership of the Job handle from first CreateJobObjectW acquisition through confirmed
    transfer/exit. On assignment or resume failure, runs the checked tree-termination path and
    preserves BOTH the original error AND any kill/wait/close/survivor failure.
    """
    job = win_job if win_job is not None else _WindowsJobObject(kernel32=kernel32)
    proc: Optional[Any] = None
    resumed_started = False
    try:
        if job._handle is None:
            job.create_and_configure()
        spawn_kwargs = dict(popen_kwargs)
        base_flags = int(spawn_kwargs.get("creationflags", 0))
        c_new_grp = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        spawn_kwargs["creationflags"] = base_flags | c_new_grp | _CREATE_SUSPENDED
        proc = popen_fn(list(cmd), **spawn_kwargs)
        proc_handle = getattr(proc, "_handle", None)
        if proc_handle is None:
            raise OSError("Windows Popen object missing process _handle for Job assignment")
        job.assign_process(int(proc_handle))
        resumed_started = True
        _resume_windows_process_threads(int(proc.pid), kernel32=job._kernel32)
        return proc, job
    except BaseException as orig_exc:
        cleanup_errors: List[str] = []
        if proc is not None:
            # Run checked tree-termination path so kill/wait/close/survivor/Job failures are NEVER lost!
            # For an unassigned child that never ran (assign failed before ResumeThread), skip external
            # taskkill.exe lookup on POSIX test hosts ONLY when proc.kill()+wait() already reaped it
            # and no _run_fn was explicitly injected.
            try:
                _terminate_process_tree(
                    proc,
                    win_job=job,
                    grace_s=0.05,
                    _platform_name="nt",
                    _run_fn=_run_fn if _run_fn is not None else subprocess.run,
                    _skip_fallback_if_reaped=(not resumed_started and _run_fn is None and os.name != "nt"),
                )
            except BaseException as term_exc:  # noqa: BLE001
                cleanup_errors.append(str(term_exc))
            for pipe_name in ("stdin", "stdout", "stderr"):
                pipe = getattr(proc, pipe_name, None)
                if pipe is not None:
                    try:
                        pipe.close()
                    except BaseException as pexc:  # noqa: BLE001
                        cleanup_errors.append(f"close {pipe_name} failed: {pexc}")
        # Always attempt a post-terminate close retry if the Job handle is still open (P0-10).
        if job._handle is not None:
            try:
                job.close()
            except BaseException as jexc:  # noqa: BLE001
                cleanup_errors.append(f"Job close retry failed: {jexc}")
                if job._handle is not None:
                    _retain_unclosed_windows_job(job)

        if cleanup_errors:
            detail = "; ".join(cleanup_errors)
            err_out: BaseException
            if isinstance(orig_exc, OSError):
                err_out = OSError(f"{orig_exc}; cleanup failed: {detail}")
            else:
                err_out = RuntimeError(f"{orig_exc}; cleanup failed: {detail}")
            if job._handle is not None:
                setattr(err_out, "retained_win_job", job)
            raise err_out from orig_exc
        raise


def _write_all_unbuffered(
    stream: Any,
    raw_payload: bytes,
    deadline_mono: float,
    *,
    on_before_first_write: Optional[Callable[[], None]] = None,
) -> None:
    """Write all bytes to an unbuffered RawIOBase pipe, looping short writes within ONE deadline.

    Invokes optional `on_before_first_write()` immediately prior to the first `stream.write()`
    call so protocol phase transitions align strictly with actual dispatch write (P0-09).
    Rejects zero progress (write() returning 0 or None) or invalid write counts immediately.
    """
    view = memoryview(raw_payload)
    total = len(view)
    written = 0
    while written < total:
        if time.monotonic() >= deadline_mono:
            raise TimeoutError("deadline expired while looping short writes on unbuffered stdin pipe")
        if written == 0 and on_before_first_write is not None:
            on_before_first_write()
        n = stream.write(view[written:])
        if n is None or type(n) is not int or n <= 0:  # noqa: E721
            raise OSError(
                f"unbuffered stdin pipe made zero progress (write returned {n!r} at offset {written}/{total})"
            )
        if n > total - written:
            raise OSError(
                f"unbuffered stdin pipe returned invalid write count {n} > remaining {total - written}"
            )
        written += n
    stream.flush()


def _terminate_process_tree(
    proc: subprocess.Popen[Any],
    *,
    pgid: Optional[int] = None,
    win_job: Optional[_WindowsJobObject] = None,
    grace_s: float = 2.0,
    _platform_name: Optional[str] = None,
    _run_fn: Any = subprocess.run,
    _skip_fallback_if_reaped: bool = False,
) -> None:
    """Terminate, kill, and reap the subprocess and its entire process group/tree.

    - On POSIX: tracks the process group independently of its leader (killing descendants
      even if a wrapper leader already exited while a grandchild holds stdout open).
    - On Windows: terminates the owning Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
      assigned before child execution, with taskkill /F /T fallback.
    - Guards every proc.poll() call with try/except OSError (P0-10) so poll() errors can
      NEVER skip termination, Job cleanup, wait, fallback, or survivor reporting!
    - Surfaces fallback tree-termination failures AND cleanup/final-wait timeouts on BOTH
      platforms, even if the leader process already exited!
    """
    pid = proc.pid
    eff_pgid = pgid if pgid is not None else pid
    plat = _platform_name if _platform_name is not None else os.name
    poll_err: Optional[BaseException] = None

    def _safe_poll() -> Optional[int]:
        nonlocal poll_err
        try:
            return proc.poll()
        except OSError as exc:
            if poll_err is None:
                poll_err = exc
            return None

    if plat == "posix":
        # Always signal the entire process group regardless of proc.poll() state,
        # because a wrapper leader may exit while descendants still hold pipes open.
        try:
            os.killpg(eff_pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            if _safe_poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass

        deadline = time.monotonic() + max(0.05, float(grace_s))
        while time.monotonic() < deadline:
            if _safe_poll() is None:
                try:
                    proc.wait(timeout=min(0.05, max(0.01, deadline - time.monotonic())))
                except (subprocess.TimeoutExpired, OSError):
                    pass
            if _safe_poll() is not None and not _pgid_alive_posix(eff_pgid):
                break
            time.sleep(0.02)

        if _safe_poll() is None or _pgid_alive_posix(eff_pgid):
            try:
                os.killpg(eff_pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
            if _safe_poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
            kill_deadline = time.monotonic() + 3.0
            while time.monotonic() < kill_deadline:
                if _safe_poll() is None:
                    try:
                        proc.wait(timeout=min(0.05, max(0.01, kill_deadline - time.monotonic())))
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                if _safe_poll() is not None and not _pgid_alive_posix(eff_pgid):
                    break
                time.sleep(0.02)
        poll_suffix = f"; poll error ({poll_err})" if poll_err is not None else ""
        if _safe_poll() is None:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(
                    f"process tree cleanup timed out waiting for pid={pid} (pgid={eff_pgid}) to exit{poll_suffix}"
                ) from exc
            except OSError as exc:
                if poll_err is None:
                    poll_err = exc
                    poll_suffix = f"; poll error ({poll_err})"
        if _pgid_alive_posix(eff_pgid):
            raise TimeoutError(
                f"process tree cleanup failed: process group pgid={eff_pgid} still alive after SIGKILL{poll_suffix}"
            )
        if poll_err is not None and _safe_poll() is None:
            raise RuntimeError(
                f"process tree cleanup failed for pid={pid} (pgid={eff_pgid}): poll error ({poll_err})"
            ) from poll_err
    else:
        job_err: Optional[BaseException] = None
        fallback_err: Optional[BaseException] = None
        kill_err: Optional[BaseException] = None
        wait_err: Optional[BaseException] = None
        if _safe_poll() is None:
            try:
                if hasattr(proc, "terminate"):
                    proc.terminate()
                    proc.wait(timeout=max(0.05, float(grace_s)))
            except subprocess.TimeoutExpired:
                pass
            except OSError:
                pass
        if win_job is not None:
            if win_job.assigned:
                try:
                    win_job.terminate_and_close(1)
                except BaseException as exc:  # noqa: BLE001
                    job_err = exc
            else:
                try:
                    win_job.close()
                except BaseException as exc:  # noqa: BLE001
                    job_err = exc
        if _safe_poll() is None:
            try:
                proc.kill()
            except BaseException as exc:  # noqa: BLE001
                kill_err = exc
        if _safe_poll() is None:
            try:
                proc.wait(timeout=2.0)
            except BaseException as exc:  # noqa: BLE001
                wait_err = exc
        # Fallback tree termination runs whenever no assigned Job succeeded (unless caller explicitly
        # verified a never-resumed suspended child was already killed and reaped with clean poll() on non-Windows).
        need_fallback = (win_job is None or not win_job.assigned or job_err is not None)
        pre_fb_rc = _safe_poll()
        if need_fallback and not (
            _skip_fallback_if_reaped
            and pre_fb_rc is not None
            and poll_err is None
            and kill_err is None
            and wait_err is None
        ):
            try:
                tk_res = _run_fn(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=5.0,
                    check=False,
                )
                rc = getattr(tk_res, "returncode", 0)
                if rc != 0:
                    raw_err = getattr(tk_res, "stderr", b"") or getattr(tk_res, "stdout", b"") or b""
                    if isinstance(raw_err, bytes):
                        err_txt = raw_err.decode("utf-8", errors="replace").strip()
                    else:
                        err_txt = str(raw_err).strip()
                    fallback_err = RuntimeError(
                        f"Windows fallback taskkill /F /T /PID {pid} failed (rc={rc}): {err_txt or 'non-zero exit'}"
                    )
            except (OSError, subprocess.SubprocessError) as exc:
                fallback_err = exc
            # Re-check reap after fallback taskkill.
            if _safe_poll() is None:
                try:
                    proc.wait(timeout=2.0)
                except BaseException as exc:  # noqa: BLE001
                    if wait_err is None:
                        wait_err = exc

        final_rc = _safe_poll()
        errors: List[str] = []
        if poll_err is not None:
            errors.append(f"poll error ({poll_err})")
        if job_err is not None:
            errors.append(f"job error ({job_err})")
        if kill_err is not None:
            errors.append(f"kill error ({kill_err})")
        if wait_err is not None:
            errors.append(f"wait error ({wait_err})")
        if fallback_err is not None:
            errors.append(f"fallback tree-termination failed ({fallback_err})")
        if final_rc is None:
            errors.append(f"survivor pid={pid} still running")
        if errors:
            detail = "; ".join(errors)
            if final_rc is None or isinstance(wait_err, (TimeoutError, subprocess.TimeoutExpired)):
                raise TimeoutError(f"Windows process tree cleanup failed for pid={pid}: {detail}")
            raise RuntimeError(f"Windows process tree cleanup failed for pid={pid}: {detail}")


def _parse_request_stop_ids(req: Mapping[str, Any], req_idx: int) -> Tuple[int, ...]:
    """Parse per-request extra_keys['stop_ids'] (mirrors q4_serve.cpp:513-525)."""
    extra = req.get("extra_keys")
    if not isinstance(extra, Mapping) or "stop_ids" not in extra:
        return ()
    raw = str(extra["stop_ids"]).strip()
    if not raw:
        return ()
    if "\n" in raw or "\r" in raw or not _GPU_LIST_RE.fullmatch(raw):
        raise ValueError(
            f"request #{req_idx}: invalid extra_keys['stop_ids']={raw!r}: expected comma-separated nonnegative token ids"
        )
    return tuple(_parse_strict_int(part, 0, 2147483647, "stop_ids") for part in raw.split(","))


def _cmd_has_prompt_cache_zero(cmd: Sequence[str], *, prefix_len: int = 1) -> bool:
    for idx in range(prefix_len, len(cmd) - 1):
        if str(cmd[idx]) == "--prompt-cache":
            return str(cmd[idx + 1]).strip() == "0"
    return False


def _cmd_eos_tuple(cmd: Sequence[str], *, prefix_len: int = 1) -> Tuple[int, ...]:
    raw = _extract_cmd_flag_value(cmd, ("--eos",), prefix_len=prefix_len)
    if not raw:
        return ()
    out: List[int] = []
    for part in raw.split(","):
        s = part.strip()
        if re.fullmatch(r"\A[0-9]+\Z", s):
            out.append(int(s))
    return tuple(out)


def run_maya_core_serve_session(
    cmd: Sequence[str],
    requests: Sequence[Mapping[str, Any]],
    *,
    env: Optional[Mapping[str, str]] = None,
    timeout_s: float = 600.0,
    startup_timeout_s: Optional[float] = None,
    per_request_timeout_s: Optional[float] = None,
    shutdown_timeout_s: Optional[float] = None,
    validate_cmd: bool = True,
    cmd_prefix_len: int = 1,
) -> List[ServeProtocolResult]:
    """Run an interactive READY -> GEN -> DONE -> QUIT session over maya-core --serve.

    Uses raw-byte bounded (65,536 B before decoding) concurrent stderr draining,
    pre-GEN READY capacity checks (zero GEN dispatch on insufficient READY), active
    request ID enforcement while streaming T/DP/DONE, per-request stop_ids union,
    deadline-enforced stdout reads and stdin writes, preserved request indices on
    ALL malformed-line and write errors, Windows Job Object tree ownership from
    creation, and surfaced cleanup/final-wait timeout errors on both platforms.
    """
    if validate_cmd:
        validate_maya_core_serve_cmd(cmd, prefix_len=cmd_prefix_len)
    if not requests:
        raise ValueError("requests must be non-empty")
    if not _valid_positive_finite(timeout_s):
        raise ValueError(f"timeout_s must be finite and positive, got {timeout_s!r}")

    # Make end-token policy explicit and pre-parse per-request stop_ids before launching.
    req_stop_ids_list: List[Tuple[int, ...]] = []
    for req_idx, req in enumerate(requests):
        if req.get("ignore_eos"):
            raise ValueError(
                f"request #{req_idx}: 'ignore_eos' is not supported via GEN logit_bias "
                "(would disable plain_greedy() and native GPU spec loop); pass explicit --eos on --serve startup"
            )
        req_stop_ids_list.append(_parse_request_stop_ids(req, req_idx))

    eff_startup_s = float(startup_timeout_s if startup_timeout_s is not None else timeout_s)
    eff_req_s = float(per_request_timeout_s if per_request_timeout_s is not None else timeout_s)
    eff_shutdown_s = float(shutdown_timeout_s if shutdown_timeout_s is not None else min(30.0, float(timeout_s)))
    for label, val in (
        ("startup_timeout_s", eff_startup_s),
        ("per_request_timeout_s", eff_req_s),
        ("shutdown_timeout_s", eff_shutdown_s),
    ):
        if not _valid_positive_finite(val):
            raise ValueError(f"{label} must be finite and positive, got {val!r}")

    eff_env = dict(os.environ)
    eff_env.update(COLD_BENCH_ENV)
    if env:
        eff_env.update({str(k): str(v) for k, v in env.items()})

    # Open pipes in binary mode so stderr is bounded strictly in RAW BYTES (65,536 B) before decoding.
    popen_kwargs: Dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "bufsize": 0,
        "env": eff_env,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    elif os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    # Protect ALL acquired handles (Windows Job, child process, pipes, threads) from first allocation!
    win_job: Optional[_WindowsJobObject] = None
    proc: Optional[subprocess.Popen[Any]] = None
    pgid: Optional[int] = None
    t_err: Optional[threading.Thread] = None
    t_out: Optional[threading.Thread] = None
    active_writer_threads: List[threading.Thread] = []
    parsed_results: List[ServeProtocolResult] = []
    primary_exc: Optional[BaseException] = None

    # Strictly raw-byte bounded concurrent stderr drainer (65,536 raw bytes BEFORE decoding).
    _MAX_STDERR_BYTES = 65536
    stderr_chunks: collections.deque[bytes] = collections.deque()
    stderr_bytes_len = 0
    stderr_lock = threading.Lock()
    # Tagged stdout queue distinguishes ("line", phase_at_read, text), ("eof", None, None), ("error", None, exc).
    stdout_q: "queue.Queue[Tuple[str, Optional[str], Any]]" = queue.Queue()
    phase_lock = threading.Lock()
    io_phase: str = "startup"
    first_write_ns: Optional[int] = None
    pending_partial_bytes: bytes = b""
    pending_first_phase: Optional[str] = None
    pending_first_ns: Optional[int] = None
    stdout_eof_seen: bool = False

    def _stderr_tail() -> str:
        with stderr_lock:
            raw_tail = b"".join(stderr_chunks)[-_MAX_STDERR_BYTES:]
        return raw_tail.decode("utf-8", errors="replace")[-1200:].strip()

    def _next_stdout_event(deadline_mono: float, phase: str) -> Tuple[Optional[str], Optional[str]]:
        """Read next (phase_at_read, line) or (None, None) on verified EOF; raises on reader error or timeout."""
        nonlocal stdout_eof_seen
        rem = deadline_mono - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError(f"maya-core --serve timed out during {phase}: {_stderr_tail()}")
        try:
            kind, line_phase, payload = stdout_q.get(timeout=rem)
        except queue.Empty as exc:
            raise TimeoutError(f"maya-core --serve timed out during {phase}: {_stderr_tail()}") from exc
        if kind == "error":
            raise RuntimeError(
                f"maya-core --serve stdout reader error during {phase}: {payload} ({_stderr_tail()})"
            ) from payload
        if kind == "eof":
            stdout_eof_seen = True
            return None, None
        return line_phase, str(payload)

    def _drain_unsolicited_lines(phase: str) -> None:
        nonlocal stdout_eof_seen
        while True:
            try:
                kind, _line_phase, payload = stdout_q.get_nowait()
            except queue.Empty:
                return
            if kind == "error":
                raise RuntimeError(
                    f"maya-core --serve stdout reader error during {phase}: {payload}"
                ) from payload
            if kind == "eof":
                stdout_eof_seen = True
                # Preserve EOF sentinel so subsequent reads observe clean termination.
                stdout_q.put(("eof", None, None))
                return
            stripped_extra = str(payload).strip()
            if stripped_extra:
                raise RuntimeError(
                    f"maya-core --serve emitted unexpected trailing/unsolicited response during {phase}: "
                    f"{stripped_extra!r}"
                )

    def _write_stdin_with_deadline(
        payload: str,
        deadline_mono: float,
        phase: str,
        *,
        request_index: Optional[int] = None,
        on_before_final_byte: Optional[Callable[[], None]] = None,
        on_write_failed: Optional[Callable[[], None]] = None,
    ) -> None:
        write_exc: List[BaseException] = []
        raw_payload = payload.encode("utf-8")

        def _do_write() -> None:
            try:
                assert proc is not None and proc.stdin is not None
                if on_before_final_byte is not None and len(raw_payload) > 1:
                    # Keep io_phase='idle' across the entire command body before the terminating newline!
                    _write_all_unbuffered(proc.stdin, raw_payload[:-1], deadline_mono)
                    on_before_final_byte()
                    try:
                        _write_all_unbuffered(proc.stdin, raw_payload[-1:], deadline_mono)
                    except BaseException:
                        if on_write_failed is not None:
                            on_write_failed()
                        raise
                else:
                    _write_all_unbuffered(
                        proc.stdin,
                        raw_payload,
                        deadline_mono,
                        on_before_first_write=on_before_final_byte,
                    )
            except BaseException as exc:  # noqa: BLE001
                write_exc.append(exc)

        wt = threading.Thread(target=_do_write, name="maya-serve-stdin", daemon=True)
        wt.start()
        active_writer_threads.append(wt)
        rem = deadline_mono - time.monotonic()
        prefix = f"request #{request_index}: " if request_index is not None else ""
        if rem <= 0.0:
            raise TimeoutError(f"{prefix}maya-core --serve stdin write timed out during {phase}: {_stderr_tail()}")
        wt.join(timeout=rem)
        if wt.is_alive():
            raise TimeoutError(f"{prefix}maya-core --serve stdin write timed out during {phase}: {_stderr_tail()}")
        if write_exc:
            exc0 = write_exc[0]
            if isinstance(exc0, TimeoutError):
                raise TimeoutError(
                    f"{prefix}maya-core --serve stdin write timed out during {phase}: {exc0}"
                ) from exc0
            if isinstance(exc0, BrokenPipeError) and request_index is None:
                raise exc0
            if isinstance(exc0, RuntimeError) and "unsolicited" in str(exc0):
                raise RuntimeError(f"{prefix}{exc0}") from exc0
            raise RuntimeError(
                f"{prefix}maya-core --serve stdin write failed during {phase}: {exc0}"
            ) from exc0

    prompt_cache_zero = _cmd_has_prompt_cache_zero(cmd, prefix_len=cmd_prefix_len)
    cmd_eos = _cmd_eos_tuple(cmd, prefix_len=cmd_prefix_len)
    raw_cmd_spec = _extract_cmd_flag_value(cmd, ("--spec",), prefix_len=cmd_prefix_len)
    cmd_spec_window: Optional[int] = int(raw_cmd_spec) if (raw_cmd_spec is not None and raw_cmd_spec.strip().isdigit()) else None

    try:
        if os.name == "nt":
            win_job = _WindowsJobObject()
            proc, win_job = _spawn_windows_process_in_job(cmd, popen_kwargs, win_job=win_job)
        else:
            proc = subprocess.Popen(list(cmd), **popen_kwargs)
            pgid = proc.pid
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

        def _drain_stderr() -> None:
            nonlocal stderr_bytes_len
            try:
                assert proc is not None and proc.stderr is not None
                while True:
                    chunk = proc.stderr.read(4096)
                    if not chunk:
                        break
                    with stderr_lock:
                        if len(chunk) >= _MAX_STDERR_BYTES:
                            stderr_chunks.clear()
                            stderr_chunks.append(chunk[-_MAX_STDERR_BYTES:])
                            stderr_bytes_len = _MAX_STDERR_BYTES
                        else:
                            stderr_chunks.append(chunk)
                            stderr_bytes_len += len(chunk)
                            while stderr_bytes_len > _MAX_STDERR_BYTES and stderr_chunks:
                                overflow = stderr_bytes_len - _MAX_STDERR_BYTES
                                head = stderr_chunks[0]
                                if len(head) <= overflow:
                                    stderr_chunks.popleft()
                                    stderr_bytes_len -= len(head)
                                else:
                                    stderr_chunks[0] = head[overflow:]
                                    stderr_bytes_len -= overflow
            except (OSError, ValueError):
                pass

        def _enqueue_tagged_lines_locked(
            tagged_batch: Sequence[Tuple[str, Optional[str], int]],
            *,
            tail_partial: bytes = b"",
            tail_recv_ns: Optional[int] = None,
        ) -> None:
            nonlocal io_phase, first_write_ns, pending_partial_bytes, pending_first_phase, pending_first_ns
            with phase_lock:
                for text, forced_phase, line_ns in tagged_batch:
                    cur_phase = forced_phase if forced_phase is not None else io_phase
                    if cur_phase == "in_flight" and first_write_ns is not None and line_ns < first_write_ns:
                        # Bytes were already read from stdout BEFORE the first stream.write() occurred!
                        cur_phase = "pre_write"
                    stdout_q.put(("line", cur_phase, text))
                    stripped_r = text.strip()
                    if stripped_r:
                        first_tok = stripped_r.split()[0]
                        if cur_phase == "startup" and first_tok == "READY":
                            # Immediately transition to idle so ANY line or partial bytes before GEN dispatch are caught!
                            io_phase = "idle"
                            first_write_ns = None
                        elif cur_phase == "in_flight" and first_tok == "DONE":
                            # Immediately return to idle on DONE so any trailing line before next GEN/QUIT is caught!
                            io_phase = "idle"
                            first_write_ns = None
                if tail_partial:
                    # Preserve the phase/timestamp at which buffered partial line bytes first arrived (P0-09).
                    if not pending_partial_bytes or tagged_batch:
                        rem_phase = io_phase
                        if (
                            rem_phase == "in_flight"
                            and first_write_ns is not None
                            and tail_recv_ns is not None
                            and tail_recv_ns < first_write_ns
                        ):
                            rem_phase = "pre_write"
                        pending_first_phase = rem_phase
                        pending_first_ns = tail_recv_ns
                    pending_partial_bytes = tail_partial
                else:
                    pending_partial_bytes = b""
                    pending_first_phase = None
                    pending_first_ns = None

        def _read_stdout() -> None:
            try:
                assert proc is not None and proc.stdout is not None
                read_fn = getattr(proc.stdout, "read", None)
                if callable(read_fn):
                    buf = b""
                    while True:
                        chunk = read_fn(4096)
                        recv_ns = time.monotonic_ns()
                        if not chunk:
                            if buf:
                                with phase_lock:
                                    p_phase = pending_first_phase
                                    p_ns = pending_first_ns if pending_first_ns is not None else recv_ns
                                _enqueue_tagged_lines_locked(
                                    [(buf.decode("utf-8", errors="replace"), p_phase, p_ns)],
                                    tail_partial=b"",
                                    tail_recv_ns=None,
                                )
                            break
                        had_buf = bool(buf)
                        buf += chunk
                        if b"\n" in buf:
                            parts_b = buf.split(b"\n")
                            buf = parts_b[-1]
                            with phase_lock:
                                p_phase = pending_first_phase if had_buf else None
                                p_ns = pending_first_ns if (had_buf and pending_first_ns is not None) else recv_ns
                            tagged_batch: List[Tuple[str, Optional[str], int]] = []
                            for idx_p, part_b in enumerate(parts_b[:-1]):
                                line_txt = (part_b + b"\n").decode("utf-8", errors="replace")
                                if idx_p == 0 and had_buf:
                                    tagged_batch.append((line_txt, p_phase, p_ns))
                                else:
                                    tagged_batch.append((line_txt, None, recv_ns))
                            _enqueue_tagged_lines_locked(
                                tagged_batch,
                                tail_partial=buf,
                                tail_recv_ns=recv_ns if buf else None,
                            )
                        else:
                            # Buffered partial line without newline yet: record arrival phase/ns immediately!
                            _enqueue_tagged_lines_locked(
                                [],
                                tail_partial=buf,
                                tail_recv_ns=recv_ns,
                            )
                else:
                    for raw_line in proc.stdout:
                        recv_ns = time.monotonic_ns()
                        _enqueue_tagged_lines_locked(
                            [(raw_line.decode("utf-8", errors="replace"), None, recv_ns)],
                            tail_partial=b"",
                            tail_recv_ns=None,
                        )
            except BaseException as exc:  # noqa: BLE001
                stdout_q.put(("error", None, exc))
            else:
                stdout_q.put(("eof", None, None))

        err_thr = threading.Thread(target=_drain_stderr, name="maya-serve-stderr", daemon=True)
        err_thr.start()
        t_err = err_thr
        out_thr = threading.Thread(target=_read_stdout, name="maya-serve-stdout", daemon=True)
        out_thr.start()
        t_out = out_thr

        # 1. Wait for READY with dedicated startup deadline and parse startup metadata ONCE.
        header_lines: List[str] = []
        ready_seen = False
        startup_deadline = time.monotonic() + eff_startup_s
        while True:
            _lphase, line = _next_stdout_event(startup_deadline, "startup (waiting for READY)")
            if line is None:
                break
            stripped = line.strip()
            if not stripped:
                continue
            header_lines.append(stripped)
            tag = stripped.split()[0]
            if tag == "ERR":
                raise RuntimeError(f"maya-core --serve emitted ERR during startup: {stripped}")
            if tag in ("PP", "T", "DP", "DONE"):
                raise RuntimeError(f"maya-core --serve emitted out-of-request {tag} line before READY: {stripped!r}")
            if tag == "READY":
                ready_seen = True
                break

        if not ready_seen:
            rc = proc.poll()
            raise RuntimeError(f"maya-core --serve exited before READY (rc={rc}): {_stderr_tail()}")

        try:
            ready_ctx, info_map, vram_lines_tuple, multi = parse_serve_startup(header_lines)
        except ValueError as exc:
            raise RuntimeError(f"malformed startup metadata: {exc}") from exc

        # 1b. Pre-GEN READY capacity check across ALL planned requests with engine's 8-position spare budget
        # (matching maya-core/q4_serve.cpp:2045-2055,3042-3047; ZERO GEN dispatch on insufficient READY!).
        for req_idx, req in enumerate(requests):
            max_new = int(req["max_new"])
            prompt_len = len(req["prompt_ids"])
            raw_spare = req.get("min_spare_context", SERVE_CONTEXT_SPARE_POSITIONS)
            min_spare = _require_strict_int_param(raw_spare, "min_spare_context")
            if min_spare < SERVE_CONTEXT_SPARE_POSITIONS:
                raise ValueError(
                    f"request #{req_idx}: min_spare_context={min_spare} < engine required "
                    f"{SERVE_CONTEXT_SPARE_POSITIONS} positions (q4_serve.cpp:2045-2055)"
                )
            required_ctx = prompt_len + max_new + min_spare
            if ready_ctx < required_ctx:
                raise RuntimeError(
                    f"request #{req_idx}: READY context ({ready_ctx}) < required {required_ctx} "
                    f"(prompt={prompt_len}, max_new={max_new}, spare={min_spare}); aborting before GEN dispatch"
                )

        # 2. Send each GEN request sequentially with phase-tagged unsolicited detection & per-request deadline.
        for req_idx, req in enumerate(requests):
            req_deadline = time.monotonic() + eff_req_s
            max_new = int(req["max_new"])
            prompt_ids = [int(t) for t in req["prompt_ids"]]
            temperature = float(req.get("temperature", 0.0))
            cold = bool(req.get("cold", True))
            rid = req.get("rid")
            if multi and rid is None:
                rid = req_idx + 1
            active_rid: Optional[int] = int(rid) if (multi and rid is not None) else None
            logit_bias: Dict[int, float] = dict(req.get("logit_bias") or {})
            extra_keys = req.get("extra_keys")

            gen_line = format_gen_command(
                max_new,
                prompt_ids,
                temperature=temperature,
                cold=cold,
                rid=rid,
                logit_bias=logit_bias or None,
                extra_keys=extra_keys,
            )
            # Synchronize phase transition strictly at the moment of the terminating newline write (P0-09):
            # the entire GEN command body is written while io_phase=='idle' (the line-oriented serve
            # loop cannot legitimately respond before receiving '\n'); right before writing the final
            # byte '\n', drain any already-readable pre-dispatch stdout while still 'idle', record
            # first_write_ns, and flip io_phase='in_flight' (reverting if the newline write fails).
            def _mark_dispatch_before_newline(_ridx: int = req_idx) -> None:
                nonlocal io_phase, first_write_ns
                if os.name == "posix" and proc is not None and proc.stdout is not None and hasattr(proc.stdout, "fileno"):
                    try:
                        out_fd = proc.stdout.fileno()
                        wait_end = time.monotonic() + 0.05
                        while time.monotonic() < wait_end and stdout_q.empty():
                            rlist, _, _ = select.select([out_fd], [], [], 0.0)
                            if not rlist:
                                break
                            time.sleep(0.001)
                    except (OSError, ValueError):
                        pass
                with phase_lock:
                    _drain_unsolicited_lines(f"pre-dispatch before request #{_ridx}")
                    if pending_partial_bytes.strip():
                        raise RuntimeError(
                            f"maya-core --serve emitted unsolicited partial stdout bytes before GEN dispatch "
                            f"(request #{_ridx}, phase={pending_first_phase!r}): "
                            f"{pending_partial_bytes.decode('utf-8', errors='replace')!r}"
                        )
                    first_write_ns = time.monotonic_ns()
                    io_phase = "in_flight"

            def _revert_dispatch_on_fail() -> None:
                nonlocal io_phase, first_write_ns
                with phase_lock:
                    io_phase = "idle"
                    first_write_ns = None

            _write_stdin_with_deadline(
                gen_line + "\n",
                req_deadline,
                "GEN stdin write",
                request_index=req_idx,
                on_before_final_byte=_mark_dispatch_before_newline,
                on_write_failed=_revert_dispatch_on_fail,
            )

            req_lines: List[str] = []
            done_seen = False
            while True:
                lphase, line = _next_stdout_event(req_deadline, f"request #{req_idx} (waiting for DONE)")
                if line is None:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if lphase != "in_flight":
                    raise RuntimeError(
                        f"request #{req_idx}: unsolicited protocol line emitted during {lphase!r} phase "
                        f"before GEN dispatch: {stripped!r}"
                    )
                req_lines.append(stripped)
                parts = stripped.split()
                tag = parts[0]

                # Enforce active request ID immediately while streaming PP/T/DP/ERR/DONE.
                if multi and tag in ("PP", "T", "DP", "ERR", "DONE"):
                    try:
                        line_rid = _parse_rid_token(parts, tag, stripped)
                    except ValueError as exc:
                        raise RuntimeError(f"request #{req_idx}: {exc}") from exc
                    if line_rid != active_rid:
                        raise RuntimeError(
                            f"request #{req_idx}: unsolicited {tag} line for inactive/future rid={line_rid} "
                            f"(active rid={active_rid}): {stripped!r}"
                        )

                if tag == "ERR":
                    try:
                        ekind, _ephase, epayload = stdout_q.get(timeout=0.5)
                        if ekind == "line":
                            req_lines.append(str(epayload))
                    except queue.Empty:
                        pass
                    raise RuntimeError(f"request #{req_idx}: maya-core --serve returned {stripped}")
                if tag == "DONE":
                    done_seen = True
                    break
            if not done_seen:
                raise RuntimeError(
                    f"request #{req_idx}: maya-core --serve ended before DONE: {_stderr_tail()}"
                )

            # Parse ONLY this request's slice (NEVER replay startup header_lines!) so request_index is preserved.
            try:
                slice_res = parse_serve_request_slice(
                    req_lines,
                    ready_ctx=ready_ctx,
                    info=info_map,
                    vram_lines=vram_lines_tuple,
                    multi=multi,
                    expected_active_rids=[active_rid] if active_rid is not None else None,
                )
            except (ValueError, RuntimeError) as exc:
                raise RuntimeError(f"request #{req_idx}: {exc}") from exc
            if len(slice_res) != 1:
                raise RuntimeError(f"request #{req_idx}: expected 1 DONE result, parsed {len(slice_res)}")
            res = slice_res[0]
            expect_cold = bool(req.get("cold", True)) or prompt_cache_zero
            require_full = bool(req.get("require_full_length", False))
            req_spec_win: Optional[int] = cmd_spec_window
            if isinstance(extra_keys, Mapping) and "spec" in extra_keys:
                raw_rs = str(extra_keys["spec"]).strip()
                if raw_rs.isdigit():
                    req_spec_win = int(raw_rs)
            validate_serve_protocol_result(
                res,
                expected_prompt_tokens=len(prompt_ids),
                expected_max_new=max_new,
                expect_cold=expect_cold,
                require_full_length=require_full,
                request_index=req_idx,
                expected_rid=active_rid,
                expected_eos=cmd_eos or None,
                request_stop_ids=req_stop_ids_list[req_idx] or None,
                expected_spec_window=req_spec_win,
            )
            parsed_results.append(res)

        # 3. Cleanly terminate with QUIT and bounded shutdown deadline, requiring verified EOF within deadline!
        shutdown_deadline = time.monotonic() + eff_shutdown_s
        with phase_lock:
            io_phase = "shutdown"
        try:
            _write_stdin_with_deadline("QUIT\n", shutdown_deadline, "shutdown QUIT")
        except BrokenPipeError:
            pass
        if not any(wt.is_alive() for wt in active_writer_threads):
            try:
                proc.stdin.close()
            except OSError:
                pass

        rem_shutdown = shutdown_deadline - time.monotonic()
        if rem_shutdown <= 0.0:
            rc = proc.poll()
            if rc is None:
                raise TimeoutError(f"maya-core --serve timed out waiting to exit after QUIT: {_stderr_tail()}")
        else:
            try:
                rc = proc.wait(timeout=rem_shutdown)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(
                    f"maya-core --serve timed out waiting to exit after QUIT: {_stderr_tail()}"
                ) from exc
        if rc != 0:
            raise RuntimeError(f"maya-core --serve exited with code {rc}: {_stderr_tail()}")

        # Require verified stdout EOF within the SAME shutdown_deadline (reject reader errors & trailing lines!).
        while not stdout_eof_seen:
            _tphase, trailing = _next_stdout_event(shutdown_deadline, "shutdown (waiting for stdout EOF)")
            if trailing is None:
                break
            stripped_tail = trailing.strip()
            if stripped_tail:
                raise RuntimeError(
                    f"maya-core --serve emitted trailing response after completion: {stripped_tail!r}"
                )
        rem_join = max(0.05, shutdown_deadline - time.monotonic())
        t_out.join(timeout=rem_join)
        if t_out.is_alive():
            raise TimeoutError(
                f"maya-core --serve stdout reader thread did not terminate at EOF within shutdown deadline: {_stderr_tail()}"
            )
    except BaseException as exc:  # noqa: BLE001
        primary_exc = exc
        raise
    finally:
        cleanup_exc: Optional[BaseException] = None
        if proc is not None:
            try:
                # Kill entire process group / Windows Job Object tree FIRST so reader/writer threads unblock.
                _terminate_process_tree(proc, pgid=pgid, win_job=win_job, grace_s=min(1.0, eff_shutdown_s))
            except BaseException as exc:  # noqa: BLE001
                cleanup_exc = exc
        # Unconditional post-terminate retry if Windows Job handle is still open (P0-10),
        # retaining any still-open handle so it is NEVER dropped when cleanup raises!
        if win_job is not None and win_job._handle is not None:
            try:
                win_job.close()
            except BaseException as exc:  # noqa: BLE001
                if cleanup_exc is None:
                    cleanup_exc = exc
                else:
                    cleanup_exc = OSError(f"{cleanup_exc}; Job close retry failed: {exc}")
                if win_job._handle is not None:
                    _retain_unclosed_windows_job(win_job)
        # Join ONLY threads that were actually started (t_out/t_err/wt are assigned only after .start() succeeds).
        if t_out is not None:
            t_out.join(timeout=1.0)
        if t_err is not None:
            t_err.join(timeout=1.0)
        for wt in active_writer_threads:
            if wt.is_alive():
                wt.join(timeout=0.5)
        # Never call synchronous close() behind a still-live reader/writer thread.
        if proc is not None:
            if proc.stdin is not None and not any(wt.is_alive() for wt in active_writer_threads):
                try:
                    proc.stdin.close()
                except (OSError, ValueError):
                    pass
            if proc.stdout is not None and (t_out is None or not t_out.is_alive()):
                try:
                    proc.stdout.close()
                except (OSError, ValueError):
                    pass
            if proc.stderr is not None and (t_err is None or not t_err.is_alive()):
                try:
                    proc.stderr.close()
                except (OSError, ValueError):
                    pass
        if cleanup_exc is not None:
            if win_job is not None and win_job._handle is not None:
                setattr(cleanup_exc, "retained_win_job", win_job)
            if primary_exc is None:
                raise cleanup_exc
            comb_exc = RuntimeError(f"{primary_exc}; cleanup failed: {cleanup_exc}")
            if win_job is not None and win_job._handle is not None:
                setattr(comb_exc, "retained_win_job", win_job)
            raise comb_exc from primary_exc

    return parsed_results


# ---------------------------------------------------------------------------
# 128/128 Exact --repeatable Parity & #2334 468K End-of-List 10/10 Recall
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepeatableParityVerdict:
    """Verdict for exact token-for-token --repeatable parity (target 128/128)."""

    expected_tokens: int
    matched_tokens: int
    total_tokens: int
    first_mismatch_index: Optional[int]
    exact: bool
    status: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expected_tokens": self.expected_tokens,
            "matched_tokens": self.matched_tokens,
            "total_tokens": self.total_tokens,
            "first_mismatch_index": self.first_mismatch_index,
            "exact": self.exact,
            "status": self.status,
        }


def evaluate_repeatable_parity(
    tokens_a: Sequence[int],
    tokens_b: Sequence[int],
    *,
    expected_tokens: int = DEFAULT_REPEATABLE_TOKENS,
) -> RepeatableParityVerdict:
    """Compare two greedy token sequences and enforce exact 128/128 parity."""
    if expected_tokens < 1:
        raise ValueError("expected_tokens must be >= 1")
    seq_a = [int(t) for t in tokens_a]
    seq_b = [int(t) for t in tokens_b]
    min_len = min(len(seq_a), len(seq_b))
    max_len = max(len(seq_a), len(seq_b))

    matched = 0
    first_mismatch: Optional[int] = None
    for idx in range(min_len):
        if seq_a[idx] == seq_b[idx]:
            matched += 1
        else:
            first_mismatch = idx
            break

    if first_mismatch is None and len(seq_a) != len(seq_b):
        first_mismatch = min_len

    exact = (
        first_mismatch is None
        and len(seq_a) == len(seq_b)
        and len(seq_a) == expected_tokens
    )
    if exact:
        status = f"{expected_tokens}/{expected_tokens} EXACT"
    elif first_mismatch is not None:
        status = f"{matched}/{max_len} MISMATCH at idx {first_mismatch}"
    elif len(seq_a) > expected_tokens:
        status = f"{matched}/{expected_tokens} LENGTH_MISMATCH (got {len(seq_a)})"
    else:
        status = f"{matched}/{expected_tokens} SHORT (got {len(seq_a)})"

    return RepeatableParityVerdict(
        expected_tokens=expected_tokens,
        matched_tokens=matched,
        total_tokens=max_len,
        first_mismatch_index=first_mismatch,
        exact=exact,
        status=status,
    )


@dataclass(frozen=True)
class Recall2334ResponseRecord:
    """Immutable dispatch/response record binding KV, tail, checkpoint, command, READY, and token digest (P0-01)."""

    lane: str  # "fast" or "repeatable"
    origin: str
    model_id: str
    topology_id: str
    kv_format: str
    kv_tail_tokens: int
    checkpoint_id: str
    command_digest: str
    probe_index: int
    sent_prompt_digest: str
    ready_context: int
    prompt_tokens: int
    tokens_digest: str
    prompt_ms: float
    decode_ms: float
    finish: str
    rid: Optional[int] = None
    response_id: str = ""
    session_id: str = ""
    request_seq: int = -1

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "lane": self.lane,
            "origin": self.origin,
            "model_id": self.model_id,
            "topology_id": self.topology_id,
            "kv_format": self.kv_format,
            "kv_tail_tokens": self.kv_tail_tokens,
            "checkpoint_id": self.checkpoint_id,
            "command_digest": self.command_digest,
            "probe_index": self.probe_index,
            "sent_prompt_digest": self.sent_prompt_digest,
            "ready_context": self.ready_context,
            "prompt_tokens": self.prompt_tokens,
            "tokens_digest": self.tokens_digest,
            "prompt_ms": round(float(self.prompt_ms), 3),
            "decode_ms": round(float(self.decode_ms), 3),
            "finish": self.finish,
            "response_id": self.response_id,
        }
        if self.rid is not None:
            out["rid"] = self.rid
        if self.session_id:
            out["session_id"] = self.session_id
        if self.request_seq >= 0:
            out["request_seq"] = self.request_seq
        return out


@dataclass(frozen=True)
class Recall2334Case:
    """Single end-of-list recall probe for #2334 468K long-context verification with provenance."""

    probe_index: int
    context_tokens: int
    needle_position: int
    expected_tokens: Tuple[int, ...]
    actual_tokens: Tuple[int, ...]
    matched: bool
    latency_ms: float = 0.0
    repeatable_tokens: Optional[Tuple[int, ...]] = None
    repeatable_matched: Optional[bool] = None
    sent_prompt_digest: str = ""
    key_tokens: Tuple[int, ...] = ()
    query_tokens: Tuple[int, ...] = ()
    model_id: str = ""
    case_origin: str = ""
    fast_response_id: str = ""
    repeatable_response_id: str = ""
    kv_format: str = ""
    kv_tail_tokens: int = 0
    checkpoint_id: str = ""
    command_digest: str = ""
    fast_ready_context: int = 0
    repeatable_ready_context: int = 0
    fast_response_record: Optional[Recall2334ResponseRecord] = None
    repeatable_response_record: Optional[Recall2334ResponseRecord] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "probe_index": self.probe_index,
            "context_tokens": self.context_tokens,
            "needle_position": self.needle_position,
            "expected_tokens": list(self.expected_tokens),
            "actual_tokens": list(self.actual_tokens),
            "matched": self.matched,
            "latency_ms": round(self.latency_ms, 2),
        }
        if self.repeatable_tokens is not None:
            out["repeatable_tokens"] = list(self.repeatable_tokens)
            out["repeatable_matched"] = bool(self.repeatable_matched)
        if self.sent_prompt_digest:
            out["sent_prompt_digest"] = self.sent_prompt_digest
        if self.key_tokens:
            out["key_tokens"] = list(self.key_tokens)
        if self.query_tokens:
            out["query_tokens"] = list(self.query_tokens)
        if self.model_id:
            out["model_id"] = self.model_id
        if self.case_origin:
            out["case_origin"] = self.case_origin
        if self.kv_format:
            out["kv_format"] = self.kv_format
            out["kv_tail_tokens"] = self.kv_tail_tokens
        if self.checkpoint_id:
            out["checkpoint_id"] = self.checkpoint_id
        if self.command_digest:
            out["command_digest"] = self.command_digest
        if self.fast_ready_context > 0:
            out["fast_ready_context"] = self.fast_ready_context
        if self.repeatable_ready_context > 0:
            out["repeatable_ready_context"] = self.repeatable_ready_context
        if self.fast_response_id:
            out["fast_response_id"] = self.fast_response_id
        if self.repeatable_response_id:
            out["repeatable_response_id"] = self.repeatable_response_id
        if self.fast_response_record is not None:
            out["fast_response_record"] = self.fast_response_record.to_dict()
        if self.repeatable_response_record is not None:
            out["repeatable_response_record"] = self.repeatable_response_record.to_dict()
        return out


@dataclass(frozen=True)
class Recall2334FrozenProbe:
    """Immutable materialized recall probe frozen at dispatch time (P0-01)."""

    probe_index: int
    context_tokens: int
    needle_position: int
    key_tokens: Tuple[int, ...]
    expected_tokens: Tuple[int, ...]
    query_tokens: Tuple[int, ...]
    prompt_ids: Tuple[int, ...]
    prompt_digest: str


@dataclass(frozen=True)
class Recall2334MaterializedPlan:
    """Immutable materialized #2334 recall plan frozen at dispatch before execution (P0-01)."""

    model_id: str
    topology_id: str
    context_tokens: int
    release_evidence: bool
    recall_origin: str
    probes: Tuple[Recall2334FrozenProbe, ...]
    plan_digest: str
    required_spare_positions: int
    kv_format: str = ""
    kv_tail_tokens: int = 0
    checkpoint_id: str = ""
    command_digest: str = ""

    def probe_by_index(self) -> Dict[int, Recall2334FrozenProbe]:
        return {p.probe_index: p for p in self.probes}


@dataclass(frozen=True)
class Recall2334Verdict:
    """Aggregate verdict for #2334 468K end-of-list 10/10 recall mode with full plan provenance."""

    enabled: bool
    issue: str
    topology_id: str
    context_tokens: int
    kv_format: str
    passed_probes: int
    total_probes: int
    recall_ratio: float
    verdict: str
    passed: bool
    cases: Tuple[Recall2334Case, ...] = ()
    required_spare_positions: int = 0
    release_validated: bool = False
    plan_validated: bool = False
    plan_digest: str = ""
    cases_binding_digest: str = ""
    recall_origin: str = "diagnostic"
    model_id: str = ""
    kv_tail_tokens: int = 0
    checkpoint_id: str = ""
    command_digest: str = ""
    fast_session_id: str = ""
    repeatable_session_id: str = ""
    fast_ordered_response_ids: Tuple[str, ...] = ()
    repeatable_ordered_response_ids: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "enabled": self.enabled,
            "issue": self.issue,
            "topology_id": self.topology_id,
            "context_tokens": self.context_tokens,
            "kv_format": self.kv_format,
            "kv_tail_tokens": self.kv_tail_tokens,
            "passed_probes": self.passed_probes,
            "total_probes": self.total_probes,
            "recall_ratio": round(self.recall_ratio, 4),
            "verdict": self.verdict,
            "passed": self.passed,
            "required_spare_positions": self.required_spare_positions,
            "release_validated": self.release_validated,
            "plan_validated": self.plan_validated,
            "plan_digest": self.plan_digest,
            "cases_binding_digest": self.cases_binding_digest,
            "recall_origin": self.recall_origin,
            "cases": [c.to_dict() for c in self.cases],
        }
        if self.model_id:
            out["model_id"] = self.model_id
        if self.checkpoint_id:
            out["checkpoint_id"] = self.checkpoint_id
        if self.command_digest:
            out["command_digest"] = self.command_digest
        if self.fast_session_id:
            out["fast_session_id"] = self.fast_session_id
        if self.repeatable_session_id:
            out["repeatable_session_id"] = self.repeatable_session_id
        if self.fast_ordered_response_ids:
            out["fast_ordered_response_ids"] = list(self.fast_ordered_response_ids)
        if self.repeatable_ordered_response_ids:
            out["repeatable_ordered_response_ids"] = list(self.repeatable_ordered_response_ids)
        return out


_RECALL_FILLER_CYCLE: Tuple[int, ...] = tuple(range(10, 210))


def _make_recall_filler(ctx_len: int) -> List[int]:
    """Deterministic background filler in 10..209 (equivalent to [(i % 200) + 10 for i in range(ctx_len)])."""
    reps = (ctx_len // len(_RECALL_FILLER_CYCLE)) + 1
    return list((_RECALL_FILLER_CYCLE * reps)[:ctx_len])


def _subseq_occurs_in_slice(seq: Sequence[int], sub: Sequence[int], start: int, end: int) -> bool:
    """Fast C-assisted contiguous subsequence check inside seq[start:end]."""
    sub_len = len(sub)
    if sub_len == 0 or end - start < sub_len:
        return False
    first = sub[0]
    limit = end - sub_len + 1
    idx = start
    if isinstance(seq, list):
        sub_list = list(sub)
        while idx < limit:
            try:
                found = seq.index(first, idx, limit)
            except ValueError:
                return False
            if sub_len == 1 or seq[found : found + sub_len] == sub_list:
                return True
            idx = found + 1
        return False
    sub_tuple = tuple(sub)
    for pos in range(start, limit):
        if seq[pos] == first and tuple(seq[pos : pos + sub_len]) == sub_tuple:
            return True
    return False


def _prompt_content_digest(seq: Sequence[int]) -> str:
    """Exact SHA-256 digest of a materialized prompt token sequence."""
    arr = array.array("q", seq)
    if sys.byteorder != "little":
        arr.byteswap()
    h = hashlib.sha256()
    h.update(struct.pack("<Q", len(seq)))
    h.update(arr.tobytes())
    return h.hexdigest()


_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def _canonical_recall_kv_and_tail(
    kv_format: str,
    *,
    model_id: str = "",
) -> Tuple[str, int]:
    """Canonicalize (info_kv_label, kv_tail_tokens) for recall identity binding (P0-01)."""
    raw = (kv_format or "").strip()
    if not raw:
        return "", 0
    mid_opt = normalize_launch_model(model_id) if str(model_id).strip() else None
    kv_info = effective_kv_info_format(raw, model_id=mid_opt)
    kv_tail = _parse_kv_tail_tokens(raw, model_id=mid_opt)
    return kv_info, kv_tail


def _validate_case_kv_and_tail(
    case_kv: str,
    case_tail: Any,
    *,
    model_id: str,
    probe_index: Any,
) -> Tuple[str, int]:
    """Validate per-case kv_format and kv_tail_tokens BEFORE normalization, rejecting conflicting tails (P0-01)."""
    if type(case_tail) is not int or case_tail < 0:  # noqa: E721
        raise ValueError(
            f"#2334 recall probe {probe_index} invalid kv_tail_tokens={case_tail!r} (expected nonnegative int)"
        )
    raw = (case_kv or "").strip()
    if not raw:
        return "", int(case_tail)
    canon_mid = normalize_launch_model(model_id) if str(model_id).strip() else ""
    c_kv_info, c_kv_tail = _canonical_recall_kv_and_tail(raw, model_id=canon_mid)
    has_explicit_tail = ":tail" in raw.lower()
    if has_explicit_tail and int(case_tail) != c_kv_tail:
        raise ValueError(
            f"#2334 recall probe {probe_index} conflicting KV tail: kv_format={case_kv!r} specifies tail={c_kv_tail}, "
            f"but kv_tail_tokens={case_tail}"
        )
    if canon_mid in MODULE_BACKEND_MODELS and int(case_tail) != 0:
        raise ValueError(
            f"#2334 recall probe {probe_index} invalid non-zero kv_tail_tokens={case_tail} for module model {canon_mid!r}"
        )
    eff_tail = c_kv_tail if has_explicit_tail else (int(case_tail) if int(case_tail) > 0 else c_kv_tail)
    return c_kv_info, eff_tail


def _make_session_id(origin: str, session_name: str, *, seed_material: str = "") -> str:
    """Create a unique session identity for a --serve execution (deterministic when seed_material is given)."""
    h = hashlib.sha256()
    if seed_material:
        h.update(f"sess_det|{origin}|{session_name}|{seed_material}".encode("utf-8"))
    else:
        h.update(f"sess_live|{origin}|{session_name}|{os.getpid()}|{time.monotonic_ns()}".encode("utf-8"))
        h.update(os.urandom(16))
    return f"{origin}:{session_name}:{h.hexdigest()[:24]}"


def _recall_command_binding_digest(cmd: Sequence[str], *, prefix_len: int = 1) -> str:
    """Deterministic SHA-256 binding serve_cmd flags (canonicalized across fast/repeatable pair)."""
    h = hashlib.sha256()
    h.update(f"cmd_v1|{int(prefix_len)}".encode("utf-8"))
    for idx, tok in enumerate(cmd):
        s = str(tok)
        if idx >= prefix_len and s == "--repeatable":
            continue
        b = s.encode("utf-8")
        h.update(struct.pack("<I", len(b)))
        h.update(b)
    return h.hexdigest()


def _checkpoint_id_from_cmd(cmd: Sequence[str], *, prefix_len: int = 1) -> str:
    """Extract canonical checkpoint identity from serve_cmd's --model flag."""
    model_arg = _extract_cmd_flag_value(cmd, ("--model",), prefix_len=prefix_len)
    if not model_arg or not model_arg.strip():
        return ""
    return f"model:{model_arg.strip()}"


def _checkpoint_id_from_path(model_path: Path, *, cmd_model_arg: Optional[str] = None) -> str:
    """Bind checkpoint identity to --model arg plus resolved shard byte total and header fingerprint."""
    label = (cmd_model_arg if cmd_model_arg is not None else str(model_path)).strip()
    ckpt_files, first_gguf = resolve_checkpoint_files(model_path)
    total_bytes = sum(p.stat().st_size for p in ckpt_files if p.is_file())
    fp_target = first_gguf if (first_gguf is not None and first_gguf.is_file()) else (
        ckpt_files[0] if ckpt_files else None
    )
    hdr_hex = ""
    if fp_target is not None and fp_target.is_file():
        try:
            with fp_target.open("rb") as fh:
                hdr_hex = hashlib.sha256(fh.read(4096)).hexdigest()[:16]
        except OSError:
            hdr_hex = ""
    if total_bytes > 0 and hdr_hex:
        return f"model:{label}|bytes:{total_bytes}|hdr:{hdr_hex}"
    return f"model:{label}"


def _checkpoint_id_matches_cmd(checkpoint_id: str, cmd: Sequence[str], *, prefix_len: int = 1) -> bool:
    """Verify checkpoint_id binds the exact --model checkpoint passed in serve_cmd."""
    base = _checkpoint_id_from_cmd(cmd, prefix_len=prefix_len)
    if not base or not checkpoint_id:
        return False
    return checkpoint_id == base or checkpoint_id.startswith(base + "|")


def _compute_recall_response_id_from_record(rec: Recall2334ResponseRecord) -> str:
    """Recompute deterministic response_id from ALL bound fields of a Recall2334ResponseRecord (P0-01)."""
    h = hashlib.sha256()
    h.update(
        f"resp_v4|{rec.origin}|{rec.lane}|{rec.model_id}|{rec.topology_id}|"
        f"{rec.kv_format}|{int(rec.kv_tail_tokens)}|{rec.checkpoint_id}|{rec.command_digest}|"
        f"{rec.session_id}|{int(rec.request_seq)}|"
        f"{int(rec.probe_index)}|{rec.sent_prompt_digest}|{int(rec.ready_context)}|"
        f"{int(rec.prompt_tokens)}|{rec.tokens_digest}|{float(rec.prompt_ms):.3f}|"
        f"{float(rec.decode_ms):.3f}|{rec.finish}|{rec.rid}".encode("utf-8")
    )
    return f"{rec.origin}:{rec.lane}:{h.hexdigest()[:32]}"


def _make_recall_response_record(
    *,
    origin: str,
    lane: str,
    model_id: str,
    topology_id: str,
    kv_format: str = "",
    kv_tail_tokens: Optional[int] = None,
    checkpoint_id: str = "",
    command_digest: str = "",
    probe_index: int,
    sent_prompt_digest: str,
    tokens: Sequence[int],
    ready_context: int = 0,
    prompt_tokens: int = 0,
    prompt_ms: float = 0.0,
    decode_ms: float = 0.0,
    finish: str = "length",
    rid: Optional[int] = None,
    session_id: str = "",
    request_seq: int = -1,
) -> Recall2334ResponseRecord:
    """Construct a verified Recall2334ResponseRecord including exact token digest, session_id, request_seq, and response_id (P0-01)."""
    eff_origin = str(origin).strip().lower()
    eff_lane = str(lane).strip().lower()
    canon_mid = normalize_launch_model(model_id) if str(model_id).strip() else ""
    kv_info, parsed_tail = _canonical_recall_kv_and_tail(kv_format, model_id=canon_mid)
    eff_tail = int(kv_tail_tokens) if kv_tail_tokens is not None else parsed_tail
    tok_tuple = tuple(int(t) for t in tokens)
    tok_digest = _prompt_content_digest(tok_tuple)
    rec0 = Recall2334ResponseRecord(
        lane=eff_lane,
        origin=eff_origin,
        model_id=canon_mid,
        topology_id=str(topology_id),
        kv_format=kv_info,
        kv_tail_tokens=eff_tail,
        checkpoint_id=str(checkpoint_id),
        command_digest=str(command_digest),
        probe_index=int(probe_index),
        sent_prompt_digest=str(sent_prompt_digest),
        ready_context=int(ready_context),
        prompt_tokens=int(prompt_tokens),
        tokens_digest=tok_digest,
        prompt_ms=float(prompt_ms),
        decode_ms=float(decode_ms),
        finish=str(finish),
        rid=int(rid) if rid is not None else None,
        response_id="",
        session_id=str(session_id).strip(),
        request_seq=int(request_seq),
    )
    resp_id = _compute_recall_response_id_from_record(rec0)
    return Recall2334ResponseRecord(**{**rec0.__dict__, "response_id": resp_id})


def _make_recall_response_id(
    *,
    origin: str,
    lane: str,
    model_id: str,
    topology_id: str,
    probe_index: int,
    sent_prompt_digest: str,
    tokens: Sequence[int],
    ready_context: int = 0,
    prompt_ms: float = 0.0,
    decode_ms: float = 0.0,
    finish: str = "length",
    rid: Optional[int] = None,
    kv_format: str = "",
    kv_tail_tokens: Optional[int] = None,
    checkpoint_id: str = "",
    command_digest: str = "",
    prompt_tokens: int = 0,
) -> str:
    """Build a deterministic provenance-tagged response identity for a recall probe execution."""
    return _make_recall_response_record(
        origin=origin,
        lane=lane,
        model_id=model_id,
        topology_id=topology_id,
        kv_format=kv_format,
        kv_tail_tokens=kv_tail_tokens,
        checkpoint_id=checkpoint_id,
        command_digest=command_digest,
        probe_index=probe_index,
        sent_prompt_digest=sent_prompt_digest,
        tokens=tokens,
        ready_context=ready_context,
        prompt_tokens=prompt_tokens,
        prompt_ms=prompt_ms,
        decode_ms=decode_ms,
        finish=finish,
        rid=rid,
    ).response_id


def _verify_recall_response_record(
    rec: Optional[Recall2334ResponseRecord],
    *,
    expected_lane: str,
    expected_origin: str,
    expected_model_id: str,
    expected_topology_id: str,
    expected_kv_info: str,
    expected_kv_tail: int,
    expected_checkpoint_id: str,
    expected_command_digest: str,
    expected_probe_index: int,
    expected_sent_prompt_digest: str,
    expected_ready_context: int,
    expected_prompt_tokens: int,
    actual_tokens: Sequence[int],
    claimed_response_id: str,
    required: bool,
    expected_session_id: str = "",
    expected_request_seq: Optional[int] = None,
) -> None:
    """Re-verify a paired dispatch/response record and recompute its token digest and response_id (P0-01)."""
    if rec is None:
        if required or claimed_response_id:
            raise ValueError(
                f"#2334 recall probe {expected_probe_index} {expected_lane} lane missing verifiable "
                f"Recall2334ResponseRecord (claimed response_id={claimed_response_id!r})"
            )
        return
    if not isinstance(rec, Recall2334ResponseRecord):
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record must be "
            f"Recall2334ResponseRecord, got {type(rec).__name__}"
        )
    if rec.lane != expected_lane:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} response record lane={rec.lane!r} != {expected_lane!r}"
        )
    if rec.origin != expected_origin:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record origin={rec.origin!r} != {expected_origin!r}"
        )
    if expected_model_id and rec.model_id != expected_model_id:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record model_id={rec.model_id!r} != {expected_model_id!r}"
        )
    if rec.topology_id != expected_topology_id:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record topology_id={rec.topology_id!r} != {expected_topology_id!r}"
        )
    if expected_kv_info and rec.kv_format != expected_kv_info:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record kv_format={rec.kv_format!r} != {expected_kv_info!r}"
        )
    if type(rec.kv_tail_tokens) is not int or rec.kv_tail_tokens != expected_kv_tail:  # noqa: E721
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record kv_tail_tokens={rec.kv_tail_tokens!r} != {expected_kv_tail}"
        )
    if expected_checkpoint_id and rec.checkpoint_id != expected_checkpoint_id:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record checkpoint_id={rec.checkpoint_id!r} != {expected_checkpoint_id!r}"
        )
    if expected_command_digest and rec.command_digest != expected_command_digest:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record command_digest={rec.command_digest!r} != {expected_command_digest!r}"
        )
    if type(rec.probe_index) is not int or rec.probe_index != expected_probe_index:  # noqa: E721
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record probe_index={rec.probe_index!r}"
        )
    if expected_sent_prompt_digest and rec.sent_prompt_digest != expected_sent_prompt_digest:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record sent_prompt_digest mismatch"
        )
    if type(rec.ready_context) is not int or rec.ready_context < 16:  # noqa: E721
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record invalid ready_context={rec.ready_context!r}"
        )
    if expected_ready_context > 0 and rec.ready_context != expected_ready_context:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record ready_context={rec.ready_context} != case ready_context={expected_ready_context}"
        )
    if type(rec.prompt_tokens) is not int or rec.prompt_tokens != expected_prompt_tokens:  # noqa: E721
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record prompt_tokens={rec.prompt_tokens!r} != {expected_prompt_tokens}"
        )
    for tname, tval in (("prompt_ms", rec.prompt_ms), ("decode_ms", rec.decode_ms)):
        if (
            isinstance(tval, bool)
            or not isinstance(tval, (int, float))
            or not math.isfinite(float(tval))
            or float(tval) < 0.0
        ):
            raise ValueError(
                f"#2334 recall probe {expected_probe_index} {expected_lane} response record invalid {tname}={tval!r}"
            )
    if rec.finish not in ("length", "stop"):
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record invalid finish={rec.finish!r}"
        )
    if type(rec.request_seq) is not int or (required and rec.request_seq < 0):  # noqa: E721
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record invalid request_seq={rec.request_seq!r}"
        )
    if expected_request_seq is not None and rec.request_seq != expected_request_seq:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record request_seq={rec.request_seq} != expected {expected_request_seq}"
        )
    if required and not rec.session_id.strip():
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record missing required session_id"
        )
    if expected_session_id and rec.session_id.strip() != expected_session_id:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response record session_id={rec.session_id!r} != expected {expected_session_id!r} "
            "(cherry-picking recall cases across multiple runs/sessions is forbidden)"
        )
    actual_tok_digest = _prompt_content_digest(tuple(int(t) for t in actual_tokens))
    if rec.tokens_digest != actual_tok_digest:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} response token digest mismatch: "
            f"tokens were modified after response capture (record={rec.tokens_digest[:12]} != actual={actual_tok_digest[:12]})"
        )
    recomputed_rid = _compute_recall_response_id_from_record(rec)
    if not rec.response_id or rec.response_id != recomputed_rid:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} stale or forged response_id "
            f"in record ({rec.response_id!r} != recomputed {recomputed_rid!r})"
        )
    if claimed_response_id and claimed_response_id != recomputed_rid:
        raise ValueError(
            f"#2334 recall probe {expected_probe_index} {expected_lane} stale or mismatched case response_id "
            f"({claimed_response_id!r} != recomputed {recomputed_rid!r})"
        )


def _compute_recall_plan_digest(
    *,
    model_id: str,
    topology_id: str,
    context_tokens: int,
    release_evidence: bool,
    recall_origin: str,
    entries: Sequence[Tuple[int, int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], str]],
    kv_format: str = "",
    kv_tail_tokens: int = 0,
    checkpoint_id: str = "",
    command_digest: str = "",
) -> str:
    """Deterministic SHA-256 binding the complete frozen materialized plan including KV/tail/checkpoint/command (P0-01)."""
    h = hashlib.sha256()
    h.update(
        f"plan_v3|{model_id}|{topology_id}|{int(context_tokens)}|"
        f"{kv_format}|{int(kv_tail_tokens)}|{checkpoint_id}|{command_digest}|"
        f"{1 if release_evidence else 0}|{recall_origin}".encode("utf-8")
    )
    for pidx, pctx, ppos, key_t, exp_t, qry_t, pdig in sorted(entries, key=lambda item: item[0]):
        h.update(
            f"|{pidx}:{pctx}:{ppos}:{','.join(str(x) for x in key_t)}:"
            f"{','.join(str(x) for x in exp_t)}:{','.join(str(x) for x in qry_t)}:{pdig}".encode("utf-8")
        )
    return h.hexdigest()


def _compute_recall_cases_binding_digest(
    *,
    plan_digest: str,
    model_id: str,
    topology_id: str,
    context_tokens: int,
    recall_origin: str,
    entries: Sequence[
        Tuple[
            int,
            int,
            int,
            Tuple[int, ...],
            Tuple[int, ...],
            Tuple[int, ...],
            str,
            Tuple[int, ...],
            Optional[Tuple[int, ...]],
            str,
            str,
            int,
            int,
        ]
    ],
    kv_format: str = "",
    kv_tail_tokens: int = 0,
    checkpoint_id: str = "",
    command_digest: str = "",
    fast_session_id: str = "",
    repeatable_session_id: str = "",
    fast_ordered_response_ids: Sequence[str] = (),
    repeatable_ordered_response_ids: Sequence[str] = (),
) -> str:
    """Deterministic SHA-256 binding plan, KV/tail, checkpoint, command, READY, single-session IDs, ordered response IDs, and outputs."""
    h = hashlib.sha256()
    h.update(
        f"cases_v4|{plan_digest}|{model_id}|{topology_id}|{int(context_tokens)}|"
        f"{kv_format}|{int(kv_tail_tokens)}|{checkpoint_id}|{command_digest}|{recall_origin}|"
        f"{fast_session_id}|{repeatable_session_id}|"
        f"{','.join(fast_ordered_response_ids)}|{','.join(repeatable_ordered_response_ids)}".encode("utf-8")
    )
    for (
        pidx,
        pctx,
        ppos,
        key_t,
        exp_t,
        qry_t,
        pdig,
        act_t,
        rep_t,
        fast_rid,
        rep_rid,
        fast_ready,
        rep_ready,
    ) in sorted(entries, key=lambda item: item[0]):
        act_dig = _prompt_content_digest(act_t)
        rep_dig = "" if rep_t is None else _prompt_content_digest(rep_t)
        h.update(
            f"|{pidx}:{pctx}:{ppos}:{','.join(str(x) for x in key_t)}:"
            f"{','.join(str(x) for x in exp_t)}:{','.join(str(x) for x in qry_t)}:"
            f"{pdig}:{act_dig}:{rep_dig}:{int(fast_ready)}:{int(rep_ready)}:{fast_rid}:{rep_rid}".encode("utf-8")
        )
    return h.hexdigest()


def build_recall_2334_probes(
    *,
    context_tokens: int = DEFAULT_RECALL_2334_CONTEXT,
    num_probes: int = DEFAULT_RECALL_2334_PROBES,
    answer_len: int = DEFAULT_RECALL_ANSWER_TOKENS,
) -> List[Dict[str, Any]]:
    """Construct deterministic end-of-list key-value retrieval probes for #2334 recall.

    Each probe has a unique probe_index, a unique needle_position in the end-of-list
    tail (>= 90% of context_tokens), a unique key_tokens cue (disjoint from filler),
    and an independently known a priori ground-truth expected_tokens answer.
    """
    if context_tokens < 256:
        raise ValueError("context_tokens must be >= 256")
    if num_probes < 1:
        raise ValueError("num_probes must be >= 1")
    if answer_len < 1:
        raise ValueError("answer_len must be >= 1")

    key_len = 2
    needle_len = key_len + answer_len
    query_len = key_len
    tail_start = int(context_tokens * 0.90)
    max_pos = context_tokens - query_len - needle_len
    if max_pos - tail_start + 1 < num_probes:
        raise ValueError(
            f"context_tokens={context_tokens} cannot fit {num_probes} distinct probes in 90%..100% tail "
            f"(tail_start={tail_start}, max_pos={max_pos})"
        )

    span = max_pos - tail_start
    probes: List[Dict[str, Any]] = []
    seen_pos: set[int] = set()
    for idx in range(num_probes):
        if num_probes == 1:
            pos = tail_start
        else:
            pos = tail_start + (idx * span) // (num_probes - 1)
        while pos in seen_pos and pos < max_pos:
            pos += 1
        if pos in seen_pos or pos > max_pos:
            raise ValueError(f"failed to allocate distinct tail position for probe {idx}")
        seen_pos.add(pos)

        # Filler uses IDs 10..209; keys use 220..299; ground-truth answers use 300..499.
        key_tokens = (220 + (idx * 2) % 70, 221 + (idx * 3 + 11) % 70)
        expected = tuple(300 + (idx * 13 + k * 7) % 200 for k in range(answer_len))
        probes.append(
            {
                "probe_index": idx,
                "context_tokens": int(context_tokens),
                "needle_position": int(pos),
                "key_tokens": key_tokens,
                "expected_tokens": expected,
                "query_tokens": key_tokens,
            }
        )
    return probes


def _validate_recall_query_vs_key_and_answer(
    probe_index: Any,
    key_tokens: Sequence[int],
    expected_tokens: Sequence[int],
    query_tokens: Sequence[int],
) -> None:
    """Enforce that query_tokens references the planted key_tokens and excludes the answer (P0-01)."""
    if not _subseq_occurs_in_slice(query_tokens, key_tokens, 0, len(query_tokens)):
        raise ValueError(
            f"recall probe {probe_index} query_tokens {list(query_tokens)} does not reference "
            f"planted key_tokens {list(key_tokens)}"
        )
    if _subseq_occurs_in_slice(query_tokens, expected_tokens, 0, len(query_tokens)):
        raise ValueError(
            f"recall probe {probe_index} query_tokens {list(query_tokens)} leaks "
            f"expected_tokens {list(expected_tokens)} (answers must be excluded from query_tokens)"
        )
    exp_set = set(expected_tokens)
    overlap = [t for t in query_tokens if t in exp_set]
    if overlap:
        raise ValueError(
            f"recall probe {probe_index} query_tokens {list(query_tokens)} shares answer token(s) "
            f"{overlap} with expected_tokens {list(expected_tokens)} (answers must be excluded from query_tokens)"
        )


def build_recall_2334_prompt(probe: Mapping[str, Any]) -> List[int]:
    """Build and uniformly validate an exact-length prompt with planted key/answer differing from filler."""
    ctx_len = _require_strict_int_param(probe["context_tokens"], "context_tokens")
    pos = _require_strict_int_param(probe["needle_position"], "needle_position")
    key_tokens = [_require_strict_int_param(t, "key_tokens") for t in probe.get("key_tokens", ())]
    expected = [_require_strict_int_param(t, "expected_tokens") for t in probe["expected_tokens"]]
    query_tokens = [_require_strict_int_param(t, "query_tokens") for t in probe.get("query_tokens", key_tokens)]
    if ctx_len < 256:
        raise ValueError(f"recall probe {probe.get('probe_index')} context_tokens={ctx_len} must be >= 256")
    if not key_tokens:
        raise ValueError(f"recall probe {probe.get('probe_index')} must specify non-empty key_tokens")
    if not expected:
        raise ValueError("recall probe must specify non-empty ground-truth expected_tokens")
    if not query_tokens:
        raise ValueError(f"recall probe {probe.get('probe_index')} must specify non-empty query_tokens")
    if any(t < 0 or t > 2147483647 for t in (*key_tokens, *expected, *query_tokens)):
        raise ValueError(f"recall probe {probe.get('probe_index')} contains negative or out-of-range token IDs")
    _validate_recall_query_vs_key_and_answer(probe.get("probe_index"), key_tokens, expected, query_tokens)

    needle = key_tokens + expected
    tail_start = int(ctx_len * 0.90)
    max_pos = ctx_len - len(query_tokens) - len(needle)
    if pos < tail_start or pos > max_pos:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} needle_position={pos} outside end-of-list tail "
            f"[{tail_start}..{max_pos}]"
        )

    prompt = _make_recall_filler(ctx_len)
    if key_tokens == prompt[pos : pos + len(key_tokens)]:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} planted key_tokens {key_tokens} matches background filler at {pos}"
        )
    ans_start = pos + len(key_tokens)
    if expected == prompt[ans_start : ans_start + len(expected)]:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} planted expected_tokens {expected} matches background filler at {ans_start}"
        )
    if query_tokens == prompt[ctx_len - len(query_tokens) :]:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} trailing query_tokens {query_tokens} matches background filler"
        )
    prompt[pos : pos + len(needle)] = needle
    prompt[ctx_len - len(query_tokens) :] = query_tokens
    return validate_recall_2334_prompt(probe, prompt, _trusted_ints=True)


def validate_recall_2334_prompt(
    probe: Mapping[str, Any],
    prompt_ids: Sequence[int],
    *,
    _trusted_ints: bool = False,
) -> List[int]:
    """Validate prompt_ids matches tail position/key/answer/cue, query-key relation, answer exclusion, and non-filler."""
    ctx_len = _require_strict_int_param(probe["context_tokens"], "context_tokens")
    pos = _require_strict_int_param(probe["needle_position"], "needle_position")
    key_tokens = [_require_strict_int_param(t, "key_tokens") for t in probe.get("key_tokens", ())]
    expected = [_require_strict_int_param(t, "expected_tokens") for t in probe["expected_tokens"]]
    query_tokens = [_require_strict_int_param(t, "query_tokens") for t in probe.get("query_tokens", key_tokens)]
    if ctx_len < 256:
        raise ValueError(f"recall probe {probe.get('probe_index')} context_tokens={ctx_len} must be >= 256")
    if not key_tokens:
        raise ValueError(f"recall probe {probe.get('probe_index')} has empty key_tokens")
    if not expected:
        raise ValueError(f"recall probe {probe.get('probe_index')} has empty ground-truth expected_tokens")
    if not query_tokens:
        raise ValueError(f"recall probe {probe.get('probe_index')} has empty query_tokens")
    _validate_recall_query_vs_key_and_answer(probe.get("probe_index"), key_tokens, expected, query_tokens)
    if _trusted_ints and isinstance(prompt_ids, list):
        seq = list(prompt_ids)
    else:
        seq = list(prompt_ids)
        for t in seq:
            if type(t) is not int or t < 0 or t > 2147483647:  # noqa: E721
                raise ValueError(
                    f"recall probe {probe.get('probe_index')} prompt_ids contains invalid/negative token ID {t!r}"
                )
    if len(seq) != ctx_len:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} prompt_ids len {len(seq)} != context_tokens {ctx_len}"
        )
    tail_start = int(ctx_len * 0.90)
    needle = key_tokens + expected
    max_pos = ctx_len - len(query_tokens) - len(needle)
    if pos < tail_start or pos > max_pos:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} needle_position={pos} outside end-of-list tail "
            f"[{tail_start}..{max_pos}]"
        )
    if seq[pos : pos + len(key_tokens)] != key_tokens:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} prompt_ids key slice at {pos} "
            f"does not match key_tokens {key_tokens}"
        )
    ans_start = pos + len(key_tokens)
    if seq[ans_start : ans_start + len(expected)] != expected:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} prompt_ids answer slice at {ans_start} "
            f"does not match expected_tokens {expected}"
        )
    q_start = ctx_len - len(query_tokens)
    if seq[q_start:] != query_tokens:
        raise ValueError(
            f"recall probe {probe.get('probe_index')} prompt_ids trailing query slice "
            f"does not match query_tokens {query_tokens}"
        )
    # Require planted key_tokens and expected_tokens to differ from the background filler
    # (neither may appear as a contiguous subsequence anywhere in the unplanted background filler).
    bg_mid_start = pos + len(needle)
    if _subseq_occurs_in_slice(seq, key_tokens, 0, pos) or _subseq_occurs_in_slice(seq, key_tokens, bg_mid_start, q_start):
        raise ValueError(
            f"recall probe {probe.get('probe_index')} planted key_tokens {key_tokens} occurs in background filler "
            "(planted key must differ from filler)"
        )
    if _subseq_occurs_in_slice(seq, expected, 0, pos) or _subseq_occurs_in_slice(seq, expected, bg_mid_start, q_start):
        raise ValueError(
            f"recall probe {probe.get('probe_index')} planted expected_tokens {expected} occurs in background filler "
            "(planted answer must differ from filler)"
        )
    return seq


def freeze_recall_2334_plan(
    planned_probes: Sequence[Mapping[str, Any]],
    *,
    topology: TopologySpec | str,
    context_tokens: int,
    release_evidence: bool = True,
    max_context: Optional[int] = None,
    model_id: str = "",
    recall_origin: str = "diagnostic",
    kv_format: str = "",
    checkpoint_id: str = "",
    command_digest: str = "",
    serve_cmd: Optional[Sequence[str]] = None,
    cmd_prefix_len: int = 1,
) -> Recall2334MaterializedPlan:
    """Validate and freeze an immutable materialized #2334 recall plan BEFORE dispatch (P0-01, P0-02).

    Freezes every prompt into an immutable tuple with its exact SHA-256 sent_prompt_digest so
    post-dispatch caller mutation cannot alter plan inputs, rejects mixed-form duplicate prompts,
    enforces query-to-key relation and answer exclusion, and binds model_id, recall_origin,
    KV format, tail, checkpoint_id, and command_digest.
    """
    if not isinstance(release_evidence, bool):
        raise ValueError(f"release_evidence must be a bool, got {release_evidence!r}")
    topo = resolve_topology(topology) if isinstance(topology, str) else topology
    ctx_tok = _require_strict_int_param(context_tokens, "context_tokens")
    if ctx_tok < 256:
        raise ValueError(f"#2334 recall context_tokens must be >= 256, got {ctx_tok}")
    if not planned_probes:
        raise ValueError("#2334 recall planned_probes must be non-empty")
    canon_model = normalize_launch_model(model_id) if str(model_id).strip() else ""
    eff_origin = (recall_origin or "diagnostic").strip().lower()
    if eff_origin not in ("live", "live_smoke", "dry_run", "diagnostic"):
        raise ValueError(
            f"invalid recall_origin {recall_origin!r}; expected 'live', 'live_smoke', 'dry_run', or 'diagnostic'"
        )
    raw_kv = str(kv_format).strip()
    if not raw_kv and serve_cmd is not None:
        raw_kv, _ = _resolve_cmd_effective_kv(serve_cmd, prefix_len=cmd_prefix_len)
    if not raw_kv and canon_model:
        raw_kv = MODEL_CEILING_PROFILES[canon_model].default_kv
    kv_info, kv_tail = _canonical_recall_kv_and_tail(raw_kv, model_id=canon_model)
    eff_ckpt_id = str(checkpoint_id).strip()
    if not eff_ckpt_id and serve_cmd is not None:
        eff_ckpt_id = _checkpoint_id_from_cmd(serve_cmd, prefix_len=cmd_prefix_len)
    eff_cmd_digest = str(command_digest).strip()
    if not eff_cmd_digest and serve_cmd is not None:
        eff_cmd_digest = _recall_command_binding_digest(serve_cmd, prefix_len=cmd_prefix_len)

    if release_evidence:
        if not topo.supports_recall_2334:
            raise ValueError(
                f"topology {topo.topology_id!r} does not support #2334 468K recall "
                "(supports_recall_2334=False; use 2x_rtx5060ti or non-release smoke mode)"
            )
        if ctx_tok < DEFAULT_RECALL_2334_CONTEXT:
            raise ValueError(
                f"#2334 release recall requires context_tokens >= {DEFAULT_RECALL_2334_CONTEXT}, got {ctx_tok}"
            )
        if len(planned_probes) != DEFAULT_RECALL_2334_PROBES:
            raise ValueError(
                f"#2334 release recall requires strictly {DEFAULT_RECALL_2334_PROBES} distinct probes, "
                f"got {len(planned_probes)}"
            )

    seen_idx: set[int] = set()
    seen_pos: set[int] = set()
    seen_keys: set[Tuple[int, ...]] = set()
    seen_queries: set[Tuple[int, ...]] = set()
    seen_expected: set[Tuple[int, ...]] = set()
    seen_prompt_digests: Dict[str, Tuple[int, ...]] = {}
    frozen_probes: List[Recall2334FrozenProbe] = []
    plan_entries: List[Tuple[int, int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], str]] = []
    req_spare = 0

    for p in planned_probes:
        pidx = _require_strict_int_param(p["probe_index"], "probe_index")
        pctx = _require_strict_int_param(p["context_tokens"], "probe context_tokens")
        ppos = _require_strict_int_param(p["needle_position"], "needle_position")
        if pctx != ctx_tok:
            raise ValueError(
                f"#2334 recall probe {pidx} context_tokens={pctx} does not match plan context_tokens={ctx_tok}"
            )
        if pidx in seen_idx:
            raise ValueError(f"duplicate probe_index {pidx} in planned_probes")
        if ppos in seen_pos:
            raise ValueError(f"duplicate needle_position {ppos} in planned_probes")
        key_t = tuple(_require_strict_int_param(t, "key_tokens") for t in p.get("key_tokens", ()))
        exp_t = tuple(_require_strict_int_param(t, "expected_tokens") for t in p.get("expected_tokens", ()))
        qry_t = tuple(_require_strict_int_param(t, "query_tokens") for t in p.get("query_tokens", key_t))
        if not key_t or not exp_t or not qry_t:
            raise ValueError(f"planned probe {pidx} must specify non-empty key_tokens, expected_tokens, and query_tokens")
        if key_t in seen_keys:
            raise ValueError(f"indistinguishable planned probes: duplicate key_tokens {key_t} on probe {pidx}")
        if qry_t in seen_queries:
            raise ValueError(f"indistinguishable planned probes: duplicate query_tokens {qry_t} on probe {pidx}")
        if exp_t in seen_expected:
            raise ValueError(f"indistinguishable planned probes: duplicate expected_tokens {exp_t} on probe {pidx}")

        # Materialize & validate BOTH input forms (supplied prompt_ids AND built prompts) BEFORE dispatch!
        if "prompt_ids" in p:
            mat_prompt = tuple(validate_recall_2334_prompt(p, p["prompt_ids"]))
        else:
            mat_prompt = tuple(build_recall_2334_prompt(p))

        p_digest = _prompt_content_digest(mat_prompt)
        if p_digest in seen_prompt_digests and seen_prompt_digests[p_digest] == mat_prompt:
            raise ValueError(
                f"indistinguishable planned probes: materialized prompt content on probe {pidx} "
                "is identical to an earlier probe"
            )
        seen_prompt_digests[p_digest] = mat_prompt

        spare_for_probe = len(exp_t) + SERVE_CONTEXT_SPARE_POSITIONS
        if spare_for_probe > req_spare:
            req_spare = spare_for_probe
        if max_context is not None:
            needed = len(mat_prompt) + spare_for_probe
            if int(max_context) < needed:
                raise ValueError(
                    f"#2334 recall probe {pidx} (input={len(mat_prompt)}, outputs={len(exp_t)}, "
                    f"spare={SERVE_CONTEXT_SPARE_POSITIONS}) requires --max-context >= {needed}, "
                    f"got {max_context} (silent prompt clamping is forbidden)"
                )

        seen_idx.add(pidx)
        seen_pos.add(ppos)
        seen_keys.add(key_t)
        seen_queries.add(qry_t)
        seen_expected.add(exp_t)
        frozen_probes.append(
            Recall2334FrozenProbe(
                probe_index=pidx,
                context_tokens=pctx,
                needle_position=ppos,
                key_tokens=key_t,
                expected_tokens=exp_t,
                query_tokens=qry_t,
                prompt_ids=mat_prompt,
                prompt_digest=p_digest,
            )
        )
        plan_entries.append((pidx, pctx, ppos, key_t, exp_t, qry_t, p_digest))

    plan_digest = _compute_recall_plan_digest(
        model_id=canon_model,
        topology_id=topo.topology_id,
        context_tokens=ctx_tok,
        release_evidence=release_evidence,
        recall_origin=eff_origin,
        entries=plan_entries,
        kv_format=kv_info,
        kv_tail_tokens=kv_tail,
        checkpoint_id=eff_ckpt_id,
        command_digest=eff_cmd_digest,
    )
    return Recall2334MaterializedPlan(
        model_id=canon_model,
        topology_id=topo.topology_id,
        context_tokens=ctx_tok,
        release_evidence=release_evidence,
        recall_origin=eff_origin,
        probes=tuple(frozen_probes),
        plan_digest=plan_digest,
        required_spare_positions=req_spare,
        kv_format=kv_info,
        kv_tail_tokens=kv_tail,
        checkpoint_id=eff_ckpt_id,
        command_digest=eff_cmd_digest,
    )


def validate_recall_2334_plan(
    planned_probes: Sequence[Mapping[str, Any]],
    *,
    topology: TopologySpec | str,
    context_tokens: int,
    release_evidence: bool = True,
    max_context: Optional[int] = None,
    model_id: str = "",
    recall_origin: str = "diagnostic",
    kv_format: str = "",
    checkpoint_id: str = "",
    command_digest: str = "",
    serve_cmd: Optional[Sequence[str]] = None,
    cmd_prefix_len: int = 1,
) -> Tuple[Dict[int, Recall2334FrozenProbe], List[List[int]], str, str, int]:
    """Shared release & diagnostic recall plan validator backed by freeze_recall_2334_plan (P0-01, P0-02)."""
    frozen = freeze_recall_2334_plan(
        planned_probes,
        topology=topology,
        context_tokens=context_tokens,
        release_evidence=release_evidence,
        max_context=max_context,
        model_id=model_id,
        recall_origin=recall_origin,
        kv_format=kv_format,
        checkpoint_id=checkpoint_id,
        command_digest=command_digest,
        serve_cmd=serve_cmd,
        cmd_prefix_len=cmd_prefix_len,
    )
    planned_by_idx = frozen.probe_by_index()
    materialized_prompts = [list(fp.prompt_ids) for fp in frozen.probes]
    return (
        planned_by_idx,
        materialized_prompts,
        frozen.plan_digest,
        frozen.plan_digest,
        frozen.required_spare_positions,
    )


def evaluate_recall_2334(
    cases: Sequence[Recall2334Case],
    *,
    topology_id: str = "2x_rtx5060ti",
    context_tokens: int = DEFAULT_RECALL_2334_CONTEXT,
    kv_format: str = "mla_fp4",
    required_probes: int = DEFAULT_RECALL_2334_PROBES,
    planned_probes: Optional[Sequence[Mapping[str, Any]]] = None,
    frozen_plan: Optional[Recall2334MaterializedPlan] = None,
    release_evidence: bool = False,
    recall_origin: Optional[str] = None,
    model_id: str = "",
    checkpoint_id: str = "",
    command_digest: str = "",
    serve_cmd: Optional[Sequence[str]] = None,
    cmd_prefix_len: int = 1,
    fast_session_id: str = "",
    repeatable_session_id: str = "",
) -> Recall2334Verdict:
    """Evaluate #2334 end-of-list recall cases with frozen plan binding, KV/tail/checkpoint/command/READY, and paired token-digest verification.

    In release_evidence=True mode:
      - Requires frozen_plan OR planned_probes binding, supported topology, context_tokens >= 468,000,
        required_probes == 10, strictly len(cases) == 10, and canonical model_id.
      - Binds KV format, tail, checkpoint_id, command_digest, READY contexts, and paired dispatch/response
        records (including actual token SHA-256 digests for BOTH fast and repeatable responses) into case
        identity and re-verifies every response ID against its record!
      - Rejects Q8 cases passed as kv_format="f16", rejects edited actual_tokens/repeatable_tokens with
        stale response IDs, and rejects dry/simulated cases reused under another plan, model, or origin.
    """
    if not isinstance(release_evidence, bool):
        raise ValueError(f"release_evidence must be a bool, got {release_evidence!r}")
    if isinstance(required_probes, bool) or required_probes < 1:
        raise ValueError(f"required_probes must be >= 1, got {required_probes!r}")
    if isinstance(context_tokens, bool) or context_tokens < 256:
        raise ValueError(f"context_tokens must be >= 256, got {context_tokens!r}")

    eff_origin = (recall_origin or "diagnostic").strip().lower()
    if eff_origin not in ("live", "live_smoke", "dry_run", "diagnostic"):
        raise ValueError(
            f"invalid recall_origin {recall_origin!r}; expected 'live', 'live_smoke', 'dry_run', or 'diagnostic'"
        )
    canon_model = (
        normalize_launch_model(model_id)
        if str(model_id).strip()
        else (frozen_plan.model_id if frozen_plan is not None else "")
    )
    if frozen_plan is not None and canon_model and frozen_plan.model_id and frozen_plan.model_id != canon_model:
        raise ValueError(
            f"#2334 recall model mismatch: model_id={canon_model!r} != frozen_plan.model_id={frozen_plan.model_id!r}"
        )

    case_tuple = tuple(cases)
    if release_evidence:
        if required_probes != DEFAULT_RECALL_2334_PROBES:
            raise ValueError(
                f"#2334 release recall requires required_probes == {DEFAULT_RECALL_2334_PROBES}, got {required_probes}"
            )
        if frozen_plan is None and planned_probes is None:
            raise ValueError("#2334 release recall requires mandatory frozen_plan or planned_probes binding")
        if len(case_tuple) != DEFAULT_RECALL_2334_PROBES:
            raise ValueError(
                f"#2334 release recall requires strictly {DEFAULT_RECALL_2334_PROBES} probe cases, got {len(case_tuple)}"
            )
        if not canon_model:
            case_models = {c.model_id.strip().lower() for c in case_tuple if c.model_id.strip()}
            if len(case_models) == 1:
                canon_model = normalize_launch_model(next(iter(case_models)))
            else:
                raise ValueError("#2334 release recall requires canonical model_id binding")

    norm_kv_info, norm_kv_tail = _canonical_recall_kv_and_tail(kv_format, model_id=canon_model)
    if not norm_kv_info:
        raise ValueError(f"#2334 recall requires valid kv_format, got {kv_format!r}")

    eff_ckpt_id = str(checkpoint_id).strip()
    if not eff_ckpt_id and serve_cmd is not None:
        eff_ckpt_id = _checkpoint_id_from_cmd(serve_cmd, prefix_len=cmd_prefix_len)
    if not eff_ckpt_id and frozen_plan is not None and frozen_plan.checkpoint_id:
        eff_ckpt_id = frozen_plan.checkpoint_id
    eff_cmd_digest = str(command_digest).strip()
    if not eff_cmd_digest and serve_cmd is not None:
        eff_cmd_digest = _recall_command_binding_digest(serve_cmd, prefix_len=cmd_prefix_len)
    if not eff_cmd_digest and frozen_plan is not None and frozen_plan.command_digest:
        eff_cmd_digest = frozen_plan.command_digest
    if serve_cmd is not None:
        cmd_ckpt_match = _checkpoint_id_matches_cmd(eff_ckpt_id, serve_cmd, prefix_len=cmd_prefix_len)
        if eff_ckpt_id and not cmd_ckpt_match:
            raise ValueError(
                f"#2334 recall checkpoint_id={eff_ckpt_id!r} conflicts with serve_cmd --model"
            )
        exp_cdig = _recall_command_binding_digest(serve_cmd, prefix_len=cmd_prefix_len)
        if eff_cmd_digest and eff_cmd_digest != exp_cdig:
            raise ValueError(
                f"#2334 recall command_digest={eff_cmd_digest!r} conflicts with serve_cmd"
            )

    seen_indices: set[int] = set()
    seen_positions: set[int] = set()
    seen_expected: set[Tuple[int, ...]] = set()
    seen_sent_digests: set[str] = set()
    seen_resp_ids: set[str] = set()
    total_latency_ms = 0.0

    for c in case_tuple:
        if not isinstance(c.matched, bool):
            raise ValueError(f"#2334 recall probe {c.probe_index} matched must be a bool, got {c.matched!r}")
        if c.repeatable_matched is not None and not isinstance(c.repeatable_matched, bool):
            raise ValueError(
                f"#2334 recall probe {c.probe_index} repeatable_matched must be a bool or None, "
                f"got {c.repeatable_matched!r}"
            )
        if c.probe_index in seen_indices:
            raise ValueError(f"duplicate #2334 recall probe_index {c.probe_index}")
        seen_indices.add(c.probe_index)
        if c.needle_position in seen_positions:
            raise ValueError(f"duplicate #2334 recall needle_position {c.needle_position}")
        seen_positions.add(c.needle_position)
        if c.context_tokens != context_tokens:
            raise ValueError(
                f"#2334 recall probe {c.probe_index} context_tokens={c.context_tokens} "
                f"does not match reported context_tokens={context_tokens}"
            )
        if not c.expected_tokens:
            raise ValueError(f"#2334 recall probe {c.probe_index} has empty expected_tokens")
        if c.expected_tokens in seen_expected:
            raise ValueError(
                f"indistinguishable #2334 recall probes: duplicate expected_tokens {c.expected_tokens} "
                f"on probe {c.probe_index}"
            )
        seen_expected.add(c.expected_tokens)
        if (
            isinstance(c.latency_ms, bool)
            or not isinstance(c.latency_ms, (int, float))
            or not math.isfinite(float(c.latency_ms))
            or float(c.latency_ms) < 0.0
        ):
            raise ValueError(
                f"#2334 recall probe {c.probe_index} has invalid non-finite or negative latency_ms={c.latency_ms!r}"
            )
        total_latency_ms += float(c.latency_ms)
        if not math.isfinite(total_latency_ms):
            raise ValueError("#2334 recall summed latency_ms overflowed to non-finite")
        if release_evidence and c.repeatable_tokens is None:
            raise ValueError(
                f"#2334 release recall probe {c.probe_index} missing repeatable_tokens "
                "(both fast and repeatable outputs must be present and independently match ground truth)"
            )
        if c.model_id and canon_model and normalize_launch_model(c.model_id) != canon_model:
            raise ValueError(
                f"#2334 recall probe {c.probe_index} model_id={c.model_id!r} != verdict model_id={canon_model!r}"
            )
        if c.case_origin and c.case_origin.strip().lower() != eff_origin:
            raise ValueError(
                f"#2334 recall probe {c.probe_index} case_origin={c.case_origin!r} != recall_origin={eff_origin!r} "
                "(reusing cases across origins is forbidden)"
            )
        # P0-01: Never allow Q8 (or any KV/tail) cases or conflicting per-case tail strings to be scored under another kv_format!
        if c.kv_format:
            c_kv_info, eff_c_tail = _validate_case_kv_and_tail(
                c.kv_format, c.kv_tail_tokens, model_id=(canon_model or c.model_id), probe_index=c.probe_index
            )
            if c_kv_info != norm_kv_info or eff_c_tail != norm_kv_tail:
                raise ValueError(
                    f"#2334 recall probe {c.probe_index} KV mismatch: case kv={c.kv_format!r} "
                    f"(info={c_kv_info!r}, tail={eff_c_tail}) != scored kv_format={kv_format!r} "
                    f"(info={norm_kv_info!r}, tail={norm_kv_tail})"
                )
        elif release_evidence:
            raise ValueError(f"#2334 release recall probe {c.probe_index} missing required kv_format binding")
        if c.checkpoint_id and eff_ckpt_id and c.checkpoint_id != eff_ckpt_id:
            raise ValueError(
                f"#2334 recall probe {c.probe_index} checkpoint_id={c.checkpoint_id!r} != {eff_ckpt_id!r}"
            )
        if c.command_digest and eff_cmd_digest and c.command_digest != eff_cmd_digest:
            raise ValueError(
                f"#2334 recall probe {c.probe_index} command_digest={c.command_digest!r} != {eff_cmd_digest!r}"
            )

    active_plan: Optional[Recall2334MaterializedPlan] = frozen_plan
    if active_plan is None and planned_probes is not None:
        active_plan = freeze_recall_2334_plan(
            planned_probes,
            topology=topology_id,
            context_tokens=context_tokens,
            release_evidence=release_evidence,
            model_id=canon_model,
            recall_origin=eff_origin,
            kv_format=kv_format,
            checkpoint_id=eff_ckpt_id,
            command_digest=eff_cmd_digest,
            serve_cmd=serve_cmd,
            cmd_prefix_len=cmd_prefix_len,
        )
    elif active_plan is not None:
        if active_plan.topology_id != topology_id:
            raise ValueError(
                f"frozen_plan topology_id={active_plan.topology_id!r} != verdict topology_id={topology_id!r}"
            )
        if active_plan.context_tokens != context_tokens:
            raise ValueError(
                f"frozen_plan context_tokens={active_plan.context_tokens} != verdict context_tokens={context_tokens}"
            )
        if active_plan.recall_origin != eff_origin:
            raise ValueError(
                f"frozen_plan recall_origin={active_plan.recall_origin!r} != verdict recall_origin={eff_origin!r}"
            )
        if active_plan.kv_format and (
            active_plan.kv_format != norm_kv_info or active_plan.kv_tail_tokens != norm_kv_tail
        ):
            raise ValueError(
                f"frozen_plan KV mismatch: plan=({active_plan.kv_format!r}, tail={active_plan.kv_tail_tokens}) "
                f"!= verdict=({norm_kv_info!r}, tail={norm_kv_tail})"
            )
        if active_plan.checkpoint_id and eff_ckpt_id and active_plan.checkpoint_id != eff_ckpt_id:
            raise ValueError(
                f"frozen_plan checkpoint_id={active_plan.checkpoint_id!r} != verdict checkpoint_id={eff_ckpt_id!r}"
            )
        if active_plan.command_digest and eff_cmd_digest and active_plan.command_digest != eff_cmd_digest:
            raise ValueError(
                f"frozen_plan command_digest={active_plan.command_digest!r} != verdict command_digest={eff_cmd_digest!r}"
            )
        if release_evidence and not active_plan.release_evidence:
            raise ValueError("non-release frozen_plan cannot back a release_evidence=True recall verdict")

    plan_validated = False
    plan_digest = ""
    cases_binding_digest = ""
    req_spare_from_plan = 0
    eff_fast_session_id = str(fast_session_id).strip()
    eff_rep_session_id = str(repeatable_session_id).strip()
    fast_ordered_rids: Tuple[str, ...] = ()
    rep_ordered_rids: Tuple[str, ...] = ()
    normalized_cases: List[Recall2334Case] = []

    if active_plan is not None:
        if len(case_tuple) != len(active_plan.probes):
            raise ValueError(
                f"#2334 recall case count ({len(case_tuple)}) != planned_probes count ({len(active_plan.probes)})"
            )
        planned_by_idx = active_plan.probe_by_index()
        plan_digest = active_plan.plan_digest
        req_spare_from_plan = active_plan.required_spare_positions
        plan_validated = True

        # P0-01: Determine & verify single shared fast_session_id / repeatable_session_id across ALL cases!
        if not eff_fast_session_id:
            for c0 in case_tuple:
                if c0.fast_response_record is not None and c0.fast_response_record.session_id.strip():
                    eff_fast_session_id = c0.fast_response_record.session_id.strip()
                    break
        if not eff_rep_session_id:
            for c0 in case_tuple:
                if c0.repeatable_response_record is not None and c0.repeatable_response_record.session_id.strip():
                    eff_rep_session_id = c0.repeatable_response_record.session_id.strip()
                    break
        if release_evidence:
            if not eff_fast_session_id or not eff_rep_session_id:
                raise ValueError(
                    "#2334 release recall requires non-empty fast_session_id and repeatable_session_id "
                    "(all probes in each lane must come from one shared session)"
                )
            if eff_fast_session_id == eff_rep_session_id:
                raise ValueError(
                    f"#2334 release recall fast_session_id and repeatable_session_id must be distinct "
                    f"(both={eff_fast_session_id!r})"
                )

        fast_seq_to_rid: Dict[int, str] = {}
        rep_seq_to_rid: Dict[int, str] = {}

        binding_entries: List[
            Tuple[
                int,
                int,
                int,
                Tuple[int, ...],
                Tuple[int, ...],
                Tuple[int, ...],
                str,
                Tuple[int, ...],
                Optional[Tuple[int, ...]],
                str,
                str,
                int,
                int,
            ]
        ] = []

        for c in case_tuple:
            if c.probe_index not in planned_by_idx:
                raise ValueError(f"unexpected #2334 recall probe_index {c.probe_index} not in planned_probes")
            fp = planned_by_idx[c.probe_index]
            if fp.context_tokens != c.context_tokens:
                raise ValueError(
                    f"probe {c.probe_index} context_tokens={c.context_tokens} != planned {fp.context_tokens}"
                )
            if fp.needle_position != c.needle_position:
                raise ValueError(
                    f"probe {c.probe_index} needle_position={c.needle_position} != planned {fp.needle_position}"
                )
            if tuple(c.expected_tokens) != fp.expected_tokens:
                raise ValueError(
                    f"probe {c.probe_index} expected_tokens={c.expected_tokens} != planned ground-truth {fp.expected_tokens}"
                )
            if c.key_tokens and tuple(c.key_tokens) != fp.key_tokens:
                raise ValueError(
                    f"probe {c.probe_index} key_tokens={c.key_tokens} != planned key_tokens {fp.key_tokens}"
                )
            if c.query_tokens and tuple(c.query_tokens) != fp.query_tokens:
                raise ValueError(
                    f"probe {c.probe_index} query_tokens={c.query_tokens} != planned query_tokens {fp.query_tokens}"
                )
            if c.sent_prompt_digest:
                if c.sent_prompt_digest != fp.prompt_digest:
                    raise ValueError(
                        f"probe {c.probe_index} sent_prompt_digest mismatch: case was run on a different prompt "
                        f"({c.sent_prompt_digest[:12]} != planned {fp.prompt_digest[:12]})"
                    )
            elif release_evidence:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} missing required sent_prompt_digest "
                    "(per-case sent prompt digest must be recorded at dispatch)"
                )

            eff_key = tuple(c.key_tokens) if c.key_tokens else fp.key_tokens
            eff_qry = tuple(c.query_tokens) if c.query_tokens else fp.query_tokens
            eff_pdig = c.sent_prompt_digest or fp.prompt_digest
            eff_mid = normalize_launch_model(c.model_id) if c.model_id else canon_model
            eff_corig = c.case_origin.strip().lower() if c.case_origin else eff_origin
            eff_c_ckpt = c.checkpoint_id or eff_ckpt_id
            eff_c_cmd = c.command_digest or eff_cmd_digest
            eff_fast_ready = (
                int(c.fast_ready_context)
                if c.fast_ready_context > 0
                else (c.fast_response_record.ready_context if c.fast_response_record is not None else 0)
            )
            eff_rep_ready = (
                int(c.repeatable_ready_context)
                if c.repeatable_ready_context > 0
                else (c.repeatable_response_record.ready_context if c.repeatable_response_record is not None else 0)
            )

            if release_evidence:
                if not c.model_id or normalize_launch_model(c.model_id) != canon_model:
                    raise ValueError(
                        f"#2334 release recall probe {c.probe_index} missing or mismatched model_id "
                        f"({c.model_id!r} != {canon_model!r})"
                    )
                if c.case_origin.strip().lower() != eff_origin:
                    raise ValueError(
                        f"#2334 release recall probe {c.probe_index} missing or mismatched case_origin "
                        f"({c.case_origin!r} != {eff_origin!r})"
                    )
                if not c.fast_response_id or not c.repeatable_response_id:
                    raise ValueError(
                        f"#2334 release recall probe {c.probe_index} missing fast_response_id or repeatable_response_id"
                    )
                if c.fast_response_id == c.repeatable_response_id:
                    raise ValueError(
                        f"#2334 release recall probe {c.probe_index} fast_response_id and repeatable_response_id must be distinct"
                    )
                if not c.fast_response_id.startswith(f"{eff_origin}:fast:") or not c.repeatable_response_id.startswith(
                    f"{eff_origin}:repeatable:"
                ):
                    raise ValueError(
                        f"#2334 release recall probe {c.probe_index} response identities must match origin {eff_origin!r} "
                        f"(got fast={c.fast_response_id!r}, rep={c.repeatable_response_id!r})"
                    )
                if eff_fast_ready < 16 or eff_rep_ready < 16:
                    raise ValueError(
                        f"#2334 release recall probe {c.probe_index} missing valid READY context "
                        f"(fast_ready={eff_fast_ready}, repeatable_ready={eff_rep_ready})"
                    )
                if c.sent_prompt_digest in seen_sent_digests:
                    raise ValueError(f"duplicate sent_prompt_digest across cases on probe {c.probe_index}")
                seen_sent_digests.add(c.sent_prompt_digest)
                if c.fast_response_id in seen_resp_ids or c.repeatable_response_id in seen_resp_ids:
                    raise ValueError(f"duplicate response identity replayed across probes on probe {c.probe_index}")
                seen_resp_ids.add(c.fast_response_id)
                seen_resp_ids.add(c.repeatable_response_id)

            # P0-01: Re-verify paired dispatch/response records, token digests, and single-session seq for BOTH lanes!
            _verify_recall_response_record(
                c.fast_response_record,
                expected_lane="fast",
                expected_origin=eff_corig,
                expected_model_id=eff_mid,
                expected_topology_id=topology_id,
                expected_kv_info=norm_kv_info,
                expected_kv_tail=norm_kv_tail,
                expected_checkpoint_id=eff_c_ckpt,
                expected_command_digest=eff_c_cmd,
                expected_probe_index=c.probe_index,
                expected_sent_prompt_digest=eff_pdig,
                expected_ready_context=eff_fast_ready,
                expected_prompt_tokens=c.context_tokens,
                actual_tokens=c.actual_tokens,
                claimed_response_id=c.fast_response_id,
                required=release_evidence,
                expected_session_id=eff_fast_session_id if release_evidence else "",
            )
            if c.fast_response_record is not None and c.fast_response_record.request_seq >= 0:
                fseq = c.fast_response_record.request_seq
                if fseq in fast_seq_to_rid:
                    raise ValueError(
                        f"#2334 recall duplicate fast request_seq={fseq} across probes (probe {c.probe_index})"
                    )
                fast_seq_to_rid[fseq] = c.fast_response_id
            if c.repeatable_tokens is not None or c.repeatable_response_id or c.repeatable_response_record is not None:
                if c.repeatable_tokens is None:
                    raise ValueError(
                        f"#2334 recall probe {c.probe_index} has repeatable_response_id/record without repeatable_tokens"
                    )
                _verify_recall_response_record(
                    c.repeatable_response_record,
                    expected_lane="repeatable",
                    expected_origin=eff_corig,
                    expected_model_id=eff_mid,
                    expected_topology_id=topology_id,
                    expected_kv_info=norm_kv_info,
                    expected_kv_tail=norm_kv_tail,
                    expected_checkpoint_id=eff_c_ckpt,
                    expected_command_digest=eff_c_cmd,
                    expected_probe_index=c.probe_index,
                    expected_sent_prompt_digest=eff_pdig,
                    expected_ready_context=eff_rep_ready,
                    expected_prompt_tokens=c.context_tokens,
                    actual_tokens=c.repeatable_tokens,
                    claimed_response_id=c.repeatable_response_id,
                    required=release_evidence,
                    expected_session_id=eff_rep_session_id if release_evidence else "",
                )
                if c.repeatable_response_record is not None and c.repeatable_response_record.request_seq >= 0:
                    rseq = c.repeatable_response_record.request_seq
                    if rseq in rep_seq_to_rid:
                        raise ValueError(
                            f"#2334 recall duplicate repeatable request_seq={rseq} across probes (probe {c.probe_index})"
                        )
                    rep_seq_to_rid[rseq] = c.repeatable_response_id

            # Re-derive per-case match strictly from paired outputs (reject contradictory precomputed flags!).
            fast_ok = len(c.expected_tokens) > 0 and tuple(c.actual_tokens) == tuple(c.expected_tokens)
            rep_ok = (
                c.repeatable_tokens is not None
                and len(c.expected_tokens) > 0
                and tuple(c.repeatable_tokens) == tuple(c.expected_tokens)
            )
            if c.repeatable_tokens is not None and c.repeatable_matched is not None and c.repeatable_matched != rep_ok:
                raise ValueError(
                    f"#2334 recall probe {c.probe_index} repeatable_matched={c.repeatable_matched} "
                    f"contradicts repeatable_tokens vs expected_tokens ({rep_ok})"
                )
            expected_matched = (fast_ok and rep_ok) if c.repeatable_tokens is not None else fast_ok
            if c.matched and not expected_matched:
                raise ValueError(
                    f"#2334 recall probe {c.probe_index} precomputed matched=True contradicts paired outputs"
                )

            norm_c = Recall2334Case(
                probe_index=c.probe_index,
                context_tokens=c.context_tokens,
                needle_position=c.needle_position,
                expected_tokens=tuple(c.expected_tokens),
                actual_tokens=tuple(c.actual_tokens),
                matched=(fast_ok and rep_ok) if c.repeatable_tokens is not None else fast_ok,
                latency_ms=float(c.latency_ms),
                repeatable_tokens=tuple(c.repeatable_tokens) if c.repeatable_tokens is not None else None,
                repeatable_matched=rep_ok if c.repeatable_tokens is not None else None,
                sent_prompt_digest=eff_pdig,
                key_tokens=eff_key,
                query_tokens=eff_qry,
                model_id=eff_mid,
                case_origin=eff_corig,
                fast_response_id=c.fast_response_id,
                repeatable_response_id=c.repeatable_response_id,
                kv_format=norm_kv_info,
                kv_tail_tokens=norm_kv_tail,
                checkpoint_id=eff_c_ckpt,
                command_digest=eff_c_cmd,
                fast_ready_context=eff_fast_ready,
                repeatable_ready_context=eff_rep_ready,
                fast_response_record=c.fast_response_record,
                repeatable_response_record=c.repeatable_response_record,
            )
            normalized_cases.append(norm_c)
            binding_entries.append(
                (
                    norm_c.probe_index,
                    norm_c.context_tokens,
                    norm_c.needle_position,
                    norm_c.key_tokens,
                    norm_c.expected_tokens,
                    norm_c.query_tokens,
                    norm_c.sent_prompt_digest,
                    norm_c.actual_tokens,
                    norm_c.repeatable_tokens,
                    norm_c.fast_response_id,
                    norm_c.repeatable_response_id,
                    norm_c.fast_ready_context,
                    norm_c.repeatable_ready_context,
                )
            )
        n_cases = len(normalized_cases)
        expected_seqs = list(range(n_cases))
        if release_evidence:
            if sorted(fast_seq_to_rid.keys()) != expected_seqs:
                raise ValueError(
                    f"#2334 release recall fast lane request_seq set {sorted(fast_seq_to_rid.keys())} != contiguous {expected_seqs} "
                    "(all probes must form one complete contiguous session sequence)"
                )
            if sorted(rep_seq_to_rid.keys()) != expected_seqs:
                raise ValueError(
                    f"#2334 release recall repeatable lane request_seq set {sorted(rep_seq_to_rid.keys())} != contiguous {expected_seqs} "
                    "(all probes must form one complete contiguous session sequence)"
                )
            fast_ordered_rids = tuple(fast_seq_to_rid[i] for i in expected_seqs)
            rep_ordered_rids = tuple(rep_seq_to_rid[i] for i in expected_seqs)
        else:
            if len(fast_seq_to_rid) == n_cases and sorted(fast_seq_to_rid.keys()) == expected_seqs:
                fast_ordered_rids = tuple(fast_seq_to_rid[i] for i in expected_seqs)
            if len(rep_seq_to_rid) == n_cases and sorted(rep_seq_to_rid.keys()) == expected_seqs:
                rep_ordered_rids = tuple(rep_seq_to_rid[i] for i in expected_seqs)

        cases_binding_digest = _compute_recall_cases_binding_digest(
            plan_digest=plan_digest,
            model_id=canon_model,
            topology_id=topology_id,
            context_tokens=context_tokens,
            recall_origin=eff_origin,
            entries=binding_entries,
            kv_format=norm_kv_info,
            kv_tail_tokens=norm_kv_tail,
            checkpoint_id=eff_ckpt_id,
            command_digest=eff_cmd_digest,
            fast_session_id=eff_fast_session_id,
            repeatable_session_id=eff_rep_session_id,
            fast_ordered_response_ids=fast_ordered_rids,
            repeatable_ordered_response_ids=rep_ordered_rids,
        )
    else:
        for c in case_tuple:
            eff_mid = normalize_launch_model(c.model_id) if c.model_id else canon_model
            eff_corig = c.case_origin.strip().lower() if c.case_origin else eff_origin
            if c.fast_response_record is not None or c.fast_response_id:
                _verify_recall_response_record(
                    c.fast_response_record,
                    expected_lane="fast",
                    expected_origin=eff_corig,
                    expected_model_id=eff_mid,
                    expected_topology_id=topology_id,
                    expected_kv_info=norm_kv_info,
                    expected_kv_tail=norm_kv_tail,
                    expected_checkpoint_id=c.checkpoint_id or eff_ckpt_id,
                    expected_command_digest=c.command_digest or eff_cmd_digest,
                    expected_probe_index=c.probe_index,
                    expected_sent_prompt_digest=c.sent_prompt_digest,
                    expected_ready_context=c.fast_ready_context,
                    expected_prompt_tokens=c.context_tokens,
                    actual_tokens=c.actual_tokens,
                    claimed_response_id=c.fast_response_id,
                    required=False,
                )
            if c.repeatable_response_record is not None or c.repeatable_response_id:
                if c.repeatable_tokens is None:
                    raise ValueError(
                        f"#2334 recall probe {c.probe_index} has repeatable_response_id/record without repeatable_tokens"
                    )
                _verify_recall_response_record(
                    c.repeatable_response_record,
                    expected_lane="repeatable",
                    expected_origin=eff_corig,
                    expected_model_id=eff_mid,
                    expected_topology_id=topology_id,
                    expected_kv_info=norm_kv_info,
                    expected_kv_tail=norm_kv_tail,
                    expected_checkpoint_id=c.checkpoint_id or eff_ckpt_id,
                    expected_command_digest=c.command_digest or eff_cmd_digest,
                    expected_probe_index=c.probe_index,
                    expected_sent_prompt_digest=c.sent_prompt_digest,
                    expected_ready_context=c.repeatable_ready_context,
                    expected_prompt_tokens=c.context_tokens,
                    actual_tokens=c.repeatable_tokens,
                    claimed_response_id=c.repeatable_response_id,
                    required=False,
                )
            fast_ok = len(c.expected_tokens) > 0 and tuple(c.actual_tokens) == tuple(c.expected_tokens)
            rep_ok = (
                c.repeatable_tokens is not None
                and len(c.expected_tokens) > 0
                and tuple(c.repeatable_tokens) == tuple(c.expected_tokens)
            )
            if c.repeatable_tokens is not None and c.repeatable_matched is not None and c.repeatable_matched != rep_ok:
                raise ValueError(
                    f"#2334 recall probe {c.probe_index} repeatable_matched={c.repeatable_matched} "
                    f"contradicts repeatable_tokens vs expected_tokens ({rep_ok})"
                )
            pair_ok = (fast_ok and rep_ok) if c.repeatable_tokens is not None else fast_ok
            if c.matched and not pair_ok:
                raise ValueError(
                    f"#2334 recall probe {c.probe_index} precomputed matched=True contradicts paired outputs"
                )
            normalized_cases.append(
                Recall2334Case(
                    probe_index=c.probe_index,
                    context_tokens=c.context_tokens,
                    needle_position=c.needle_position,
                    expected_tokens=tuple(c.expected_tokens),
                    actual_tokens=tuple(c.actual_tokens),
                    matched=pair_ok,
                    latency_ms=float(c.latency_ms),
                    repeatable_tokens=tuple(c.repeatable_tokens) if c.repeatable_tokens is not None else None,
                    repeatable_matched=rep_ok if c.repeatable_tokens is not None else None,
                    sent_prompt_digest=c.sent_prompt_digest,
                    key_tokens=tuple(c.key_tokens),
                    query_tokens=tuple(c.query_tokens),
                    model_id=c.model_id,
                    case_origin=c.case_origin,
                    fast_response_id=c.fast_response_id,
                    repeatable_response_id=c.repeatable_response_id,
                    kv_format=c.kv_format or norm_kv_info,
                    kv_tail_tokens=c.kv_tail_tokens if c.kv_format else norm_kv_tail,
                    checkpoint_id=c.checkpoint_id or eff_ckpt_id,
                    command_digest=c.command_digest or eff_cmd_digest,
                    fast_ready_context=c.fast_ready_context,
                    repeatable_ready_context=c.repeatable_ready_context,
                    fast_response_record=c.fast_response_record,
                    repeatable_response_record=c.repeatable_response_record,
                )
            )

    final_cases = tuple(normalized_cases)
    total = len(final_cases)
    passed_cnt = 0
    for c in final_cases:
        fast_matches = len(c.expected_tokens) > 0 and tuple(c.actual_tokens) == tuple(c.expected_tokens)
        if release_evidence:
            rep_matches = c.repeatable_tokens is not None and tuple(c.repeatable_tokens) == tuple(c.expected_tokens)
        else:
            rep_matches = c.repeatable_tokens is None or tuple(c.repeatable_tokens) == tuple(c.expected_tokens)
        if fast_matches and rep_matches:
            passed_cnt += 1

    ratio = (passed_cnt / float(total)) if total > 0 else 0.0
    ok = (total == required_probes) and (passed_cnt == total)
    verdict = f"{passed_cnt}/{total} PASS" if ok else f"{passed_cnt}/{total} FAIL"
    req_spare = max(
        req_spare_from_plan,
        max((len(c.expected_tokens) + SERVE_CONTEXT_SPARE_POSITIONS for c in final_cases), default=RECALL_2334_MIN_HEADROOM),
    )
    eff_kv_str = _format_effective_kv_with_tail(kv_format, model_id=canon_model or None)
    return Recall2334Verdict(
        enabled=True,
        issue="#2334",
        topology_id=topology_id,
        context_tokens=context_tokens,
        kv_format=eff_kv_str,
        passed_probes=passed_cnt,
        total_probes=total,
        recall_ratio=ratio,
        verdict=verdict,
        passed=ok,
        cases=final_cases,
        required_spare_positions=req_spare,
        release_validated=bool(release_evidence and plan_validated),
        plan_validated=plan_validated,
        plan_digest=plan_digest,
        cases_binding_digest=cases_binding_digest,
        recall_origin=eff_origin,
        model_id=canon_model,
        kv_tail_tokens=norm_kv_tail,
        checkpoint_id=eff_ckpt_id,
        command_digest=eff_cmd_digest,
        fast_session_id=eff_fast_session_id,
        repeatable_session_id=eff_rep_session_id,
        fast_ordered_response_ids=fast_ordered_rids,
        repeatable_ordered_response_ids=rep_ordered_rids,
    )


def not_run_recall_2334(
    *,
    topology_id: str,
    context_tokens: int = DEFAULT_RECALL_2334_CONTEXT,
    kv_format: str = "mla_fp4",
    model_id: str = "",
) -> Recall2334Verdict:
    """Return a clean NOT_RUN recall verdict for runs without #2334 recall enabled."""
    return Recall2334Verdict(
        enabled=False,
        issue="#2334",
        topology_id=topology_id,
        context_tokens=context_tokens,
        kv_format=kv_format,
        passed_probes=0,
        total_probes=0,
        recall_ratio=0.0,
        verdict="NOT_RUN",
        passed=True,
        cases=(),
        release_validated=False,
        plan_validated=False,
        plan_digest="",
        cases_binding_digest="",
        recall_origin="not_run",
        model_id=model_id,
    )


# ---------------------------------------------------------------------------
# 6-Topology Ceiling Benchmark Entries, Report, Dry-Run & Live Driver
# ---------------------------------------------------------------------------


def _validate_target_ceiling_pct(val: Any, *, release_evidence: bool = False) -> float:
    """Validate target_ceiling_pct is finite, positive, and >= 80.0 for release evidence."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"target_ceiling_pct must be a finite positive number, got {val!r}")
    x = float(val)
    if not math.isfinite(x) or x <= 0.0:
        raise ValueError(f"target_ceiling_pct must be finite and > 0, got {val!r}")
    if release_evidence and x < DEFAULT_CEILING_TARGET_PCT:
        raise ValueError(
            f"target_ceiling_pct must be >= {DEFAULT_CEILING_TARGET_PCT:.1f} for release evidence, got {x}"
        )
    return x


def _extract_cmd_flag_value(cmd: Sequence[str], flags: Sequence[str], *, prefix_len: int = 1) -> Optional[str]:
    flag_set = set(flags)
    val: Optional[str] = None
    i = prefix_len
    while i < len(cmd):
        tok = str(cmd[i])
        if tok in flag_set and i + 1 < len(cmd):
            val = str(cmd[i + 1])
            i += 2
            continue
        i += 1
    return val


def _cmd_has_flag(cmd: Sequence[str], flag: str, *, prefix_len: int = 1) -> bool:
    return any(str(cmd[i]) == flag for i in range(prefix_len, len(cmd)))


def _inspect_cmd_drafting(
    cmd: Sequence[str],
    *,
    prefix_len: int = 1,
    model_id: Optional[str] = None,
) -> Tuple[str, bool, bool, str]:
    """Return (requested_draft_label, explicit_draft_requested, require_mtp, selected_file_kind).

    Mirrors maya-core/q4_main.cpp:1973-1985, 2175-2195, 2892-2898 and q4_draft_cal.cpp:211-215:
      1. --draft dflash2 --draft-model:
         - Native qwen4moe (q4_main.cpp:2895): so.draft.lookup = (a.drafting != "off"),
           so default/auto/lookup -> "dflash2+lookup", explicit --drafting off -> "dflash2".
         - Module backends (q4_main.cpp:1977,2177): so.draft.lookup = (a.drafting == "lookup"),
           so --drafting lookup -> "dflash2+lookup", default/auto/off -> "dflash2".
      2. --drafting off overrides --mtp / --dfly2 / --dspark.
      3. Drafter file selection priority: --mtp > --dfly2 > --dspark (orthogonal to --require-mtp!).
      4. Lookup combination:
         - Module backends (q4_main.cpp:1977): want_lookup = (drafting in ("lookup", "mtp+lookup")).
         - Native backend (q4_draft_cal.cpp:213): want_lookup = (drafting in ("on", "lookup", "mtp+lookup")).
    """
    cmd_drafting = _extract_cmd_flag_value(cmd, ("--drafting",), prefix_len=prefix_len)
    has_dflash2 = _extract_cmd_flag_value(cmd, ("--draft-model",), prefix_len=prefix_len) is not None
    has_dspark = _extract_cmd_flag_value(cmd, ("--dspark",), prefix_len=prefix_len) is not None
    has_dfly2 = _extract_cmd_flag_value(cmd, ("--dfly2",), prefix_len=prefix_len) is not None
    has_mtp_file = _extract_cmd_flag_value(cmd, ("--mtp",), prefix_len=prefix_len) is not None
    req_mtp = _cmd_has_flag(cmd, "--require-mtp", prefix_len=prefix_len)

    canon_mid = normalize_launch_model(model_id) if model_id is not None else None
    is_native_model = (canon_mid is not None) and (canon_mid not in MODULE_BACKEND_MODELS)

    if has_dflash2:
        if is_native_model:
            dflash_lookup = cmd_drafting != "off"
        else:
            dflash_lookup = cmd_drafting in ("lookup", "mtp+lookup")
        lbl = "dflash2+lookup" if dflash_lookup else "dflash2"
        return lbl, True, False, "dflash2"
    if cmd_drafting == "off":
        return "off", False, req_mtp, ""

    want_lookup = (
        cmd_drafting in ("on", "lookup", "mtp+lookup")
        if is_native_model
        else cmd_drafting in ("lookup", "mtp+lookup")
    )
    if has_mtp_file:
        return ("mtp+lookup" if want_lookup else "mtp"), True, req_mtp, "mtp"
    if has_dfly2:
        return ("dfly2+lookup" if want_lookup else "dfly2"), True, req_mtp, "dfly2"
    if has_dspark:
        return ("dspark+lookup" if want_lookup else "dspark"), True, req_mtp, "dspark"
    if req_mtp:
        return ("mtp+lookup" if want_lookup else "mtp"), True, True, ""
    if cmd_drafting in ("on", "mtp", "lookup", "mtp+lookup"):
        return str(cmd_drafting), True, False, ""
    return "auto", False, False, ""


def _infer_requested_drafting(
    cmd: Sequence[str],
    *,
    prefix_len: int = 1,
    model_id: Optional[str] = None,
) -> Tuple[str, bool]:
    """Return (requested_draft_label, explicit_draft_requested) matching engine drafter priority."""
    req_label, explicit_req, _, _ = _inspect_cmd_drafting(cmd, prefix_len=prefix_len, model_id=model_id)
    return req_label, explicit_req


def _infer_end_token_policy(cmd: Sequence[str], *, prefix_len: int = 1) -> str:
    eos_val = _extract_cmd_flag_value(cmd, ("--eos",), prefix_len=prefix_len)
    if eos_val is not None and eos_val.strip():
        return f"explicit_eos:{eos_val.strip()} (plain_greedy preserved; no logit_bias)"
    return "model_default_eos"


def _fmt_context_label(ctx_tokens: int) -> str:
    if ctx_tokens >= 1000 and ctx_tokens % 1000 == 0:
        return f"{ctx_tokens // 1000}K"
    return f"{ctx_tokens} tok"


_SHIPPING_BASELINE_VERSION_RE = re.compile(r"\Av1\.2\.(?:4[3-9]|[5-9]\d)\Z")
_UNPINNED_BUILD_TOKENS = frozenset(("unknown", "unpinned", "dev", "dirty", "test", "fake", "dummy", "mock", "latest", "local"))


def _resolve_cmd_backend_and_gpus(
    cmd: Sequence[str],
    *,
    prefix_len: int = 1,
) -> Tuple[str, Tuple[int, ...]]:
    """Resolve effective (backend, gpus) from serve_cmd without inventing CUDA or topology.default_gpus (P0-08).

    Matches maya-core/q4_main.cpp defaults:
      - Omitting both --backend and --gpus defaults to CPU ('cpu', ()).
      - Specifying --gpus without --backend defaults to ('cuda', parsed_gpus).
      - Specifying a GPU --backend without --gpus defaults to single GPU (0,) (never multi-GPU default_gpus).
    """
    raw_backend = _extract_cmd_flag_value(cmd, ("--backend",), prefix_len=prefix_len)
    raw_gpus = _extract_cmd_flag_value(cmd, ("--gpus",), prefix_len=prefix_len)
    has_gpus = raw_gpus is not None and bool(raw_gpus.strip())
    has_backend = raw_backend is not None and bool(raw_backend.strip())
    if has_gpus:
        parsed_gpus = _normalize_gpus_tuple(raw_gpus, ())
        eff_backend = raw_backend.strip().lower() if has_backend else "cuda"
        return eff_backend, parsed_gpus
    if not has_backend:
        return "cpu", ()
    eff_backend = raw_backend.strip().lower()
    if eff_backend == "cpu":
        return "cpu", ()
    return eff_backend, (0,)


def _extract_cmd_model_flag_normalized(cmd: Sequence[str], *, prefix_len: int = 1) -> str:
    """Extract normalized model path from --model, -m, or --gguf, rejecting conflicting duplicates."""
    model_flags = ("--model", "-m", "--gguf")
    vals: List[str] = []
    i = prefix_len
    while i < len(cmd):
        tok = str(cmd[i])
        if tok in model_flags and i + 1 < len(cmd):
            vals.append(str(cmd[i + 1]).strip())
            i += 2
            continue
        i += 1
    non_empty = [v for v in vals if v]
    if len(set(non_empty)) > 1:
        raise ValueError(f"conflicting model path flags in command: {non_empty!r}")
    return non_empty[-1] if non_empty else ""


@dataclass(frozen=True)
class ShippingParityEvidence:
    """Independent workload-matched shipping baseline measurements for cutover parity verdicts (P0-07).

    Implements CUTOVER_PARITY_RECORDS.md:29,35: throughput >= 80% of measured hardware ceiling OR
    >= 1.0x shipping tok/s on target hardware (measured independently on the exact same workload,
    tied to the required build, devices, model/checkpoint, KV/tail, command, and verified measurement_id).
    """

    model_id: str
    topology_id: str
    baseline_version: str
    baseline_origin: str
    kv_format: str
    prefill_prompt_tokens: int
    decode_prompt_tokens: int
    decode_gen_tokens: int
    shipping_p512_tps: float
    shipping_tg128_tps: float
    baseline_command: Tuple[str, ...]
    measurement_id: str = ""
    baseline_build: str = ""
    checkpoint_path: str = ""
    devices: Tuple[str, ...] = ()
    backend: str = "cuda"
    baseline_cmd_prefix_len: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "topology_id": self.topology_id,
            "baseline_version": self.baseline_version,
            "baseline_build": self.baseline_build,
            "baseline_origin": self.baseline_origin,
            "backend": self.backend,
            "checkpoint_path": self.checkpoint_path,
            "devices": list(self.devices),
            "kv_format": self.kv_format,
            "prefill_prompt_tokens": self.prefill_prompt_tokens,
            "decode_prompt_tokens": self.decode_prompt_tokens,
            "decode_gen_tokens": self.decode_gen_tokens,
            "shipping_p512_tps": float(self.shipping_p512_tps),
            "shipping_tg128_tps": float(self.shipping_tg128_tps),
            "baseline_command": list(self.baseline_command),
            "baseline_cmd_prefix_len": int(self.baseline_cmd_prefix_len),
            "measurement_id": self.measurement_id,
        }


def compute_shipping_parity_measurement_id(evidence: ShippingParityEvidence) -> str:
    """Compute deterministic SHA-256 measurement_id binding build, devices, model, KV/tail, workload, and command (P0-07)."""
    canon_mid = normalize_launch_model(evidence.model_id)
    kv_info, kv_tail = _canonical_recall_kv_and_tail(evidence.kv_format, model_id=canon_mid)
    h = hashlib.sha256()
    h.update(
        f"ship_v1|{canon_mid}|{evidence.topology_id}|{evidence.baseline_version.strip()}|"
        f"{evidence.baseline_build.strip()}|{evidence.baseline_origin.strip().lower()}|"
        f"{evidence.backend.strip().lower()}|{evidence.checkpoint_path.strip()}|"
        f"{kv_info}|{kv_tail}|{int(evidence.prefill_prompt_tokens)}|"
        f"{int(evidence.decode_prompt_tokens)}|{int(evidence.decode_gen_tokens)}|"
        f"{float(evidence.shipping_p512_tps):.6f}|{float(evidence.shipping_tg128_tps):.6f}|"
        f"{int(evidence.baseline_cmd_prefix_len)}".encode("utf-8")
    )
    h.update(struct.pack("<I", len(evidence.devices)))
    for d in evidence.devices:
        db = str(d).strip().encode("utf-8")
        h.update(struct.pack("<I", len(db)))
        h.update(db)
    h.update(struct.pack("<I", len(evidence.baseline_command)))
    for tok in evidence.baseline_command:
        tb = str(tok).encode("utf-8")
        h.update(struct.pack("<I", len(tb)))
        h.update(tb)
    return f"ship_v1:{h.hexdigest()[:32]}"


def _coerce_shipping_parity_evidence(
    raw: Optional[ShippingParityEvidence | Mapping[str, Any]],
) -> Optional[ShippingParityEvidence]:
    if raw is None:
        return None
    if isinstance(raw, ShippingParityEvidence):
        return raw
    if isinstance(raw, Mapping):
        bcmd = raw.get("baseline_command")
        if not isinstance(bcmd, Sequence) or isinstance(bcmd, (str, bytes, bytearray)):
            raise ValueError("shipping_parity_evidence.baseline_command must be a non-empty command sequence")
        raw_devs = raw.get("devices", ())
        if isinstance(raw_devs, (str, bytes, bytearray)) or not isinstance(raw_devs, Sequence):
            raise ValueError("shipping_parity_evidence.devices must be a sequence of device names")
        return ShippingParityEvidence(
            model_id=str(raw.get("model_id", "")),
            topology_id=str(raw.get("topology_id", "")),
            baseline_version=str(raw.get("baseline_version", "")),
            baseline_origin=str(raw.get("baseline_origin", "")),
            kv_format=str(raw.get("kv_format", "")),
            prefill_prompt_tokens=_require_strict_int_param(raw.get("prefill_prompt_tokens"), "prefill_prompt_tokens"),
            decode_prompt_tokens=_require_strict_int_param(raw.get("decode_prompt_tokens"), "decode_prompt_tokens"),
            decode_gen_tokens=_require_strict_int_param(raw.get("decode_gen_tokens"), "decode_gen_tokens"),
            shipping_p512_tps=float(raw.get("shipping_p512_tps", 0.0)),
            shipping_tg128_tps=float(raw.get("shipping_tg128_tps", 0.0)),
            baseline_command=tuple(str(x) for x in bcmd),
            measurement_id=str(raw.get("measurement_id", "")),
            baseline_build=str(raw.get("baseline_build", "")),
            checkpoint_path=str(raw.get("checkpoint_path", "")),
            devices=tuple(str(x) for x in raw_devs),
            backend=str(raw.get("backend", "cuda")),
            baseline_cmd_prefix_len=_require_strict_int_param(
                raw.get("baseline_cmd_prefix_len", 1), "baseline_cmd_prefix_len"
            ),
        )
    raise ValueError(f"invalid shipping_parity_evidence: {raw!r}")


def _validate_shipping_parity_evidence(
    evidence: Optional[ShippingParityEvidence],
    *,
    shipping_parity_verified: bool,
    shipping_parity_ratio: Optional[float],
    canonical_model: str,
    topology: TopologySpec,
    ceiling: HardwareCeiling,
    serve_cmd: Sequence[str],
    entry_origin: str,
    delivered_p512_tps: float,
    delivered_tg128_tps: float,
    cmd_prefix_len: int = 1,
    session_hardware_verification: Optional[Mapping[str, Any]] = None,
) -> Tuple[bool, Optional[float], Optional[float], Optional[float]]:
    """Validate independent workload-matched shipping parity evidence bound to build, devices, model, KV, command, and measurement_id (P0-07)."""
    if not isinstance(shipping_parity_verified, bool):
        raise ValueError(f"shipping_parity_verified must be a bool, got {shipping_parity_verified!r}")
    if shipping_parity_ratio is not None and not _valid_positive_finite(shipping_parity_ratio):
        raise ValueError(f"shipping_parity_ratio must be finite and > 0, got {shipping_parity_ratio!r}")

    if evidence is None:
        if shipping_parity_verified:
            raise ValueError(
                "shipping_parity_verified=True requires independent workload-matched shipping_parity_evidence "
                "(bare boolean/scalar shipping parity claims without independent measurements are forbidden)"
            )
        return False, (float(shipping_parity_ratio) if shipping_parity_ratio is not None else None), None, None

    if normalize_launch_model(evidence.model_id) != canonical_model:
        raise ValueError(
            f"shipping parity model mismatch: evidence={evidence.model_id!r} != entry={canonical_model!r}"
        )
    if evidence.topology_id != topology.topology_id:
        raise ValueError(
            f"shipping parity topology mismatch: evidence={evidence.topology_id!r} != entry={topology.topology_id!r}"
        )
    b_ver = evidence.baseline_version.strip()
    if not _SHIPPING_BASELINE_VERSION_RE.fullmatch(b_ver):
        raise ValueError(
            f"shipping parity baseline_version={evidence.baseline_version!r} is not a designated shipping release "
            "(expected pinned v1.2.43+ release tag such as 'v1.2.43' or 'v1.2.48')"
        )
    b_build = evidence.baseline_build.strip()
    if not b_build:
        raise ValueError(
            "shipping parity evidence requires non-empty baseline_build tying baseline to the required shipping build"
        )
    b_build_lower = b_build.lower()
    build_tokens = set(re.split(r"[^a-z0-9]+", b_build_lower))
    if b_ver.lower() not in b_build_lower or (build_tokens & _UNPINNED_BUILD_TOKENS):
        raise ValueError(
            f"shipping parity baseline_build={evidence.baseline_build!r} must be a pinned build matching "
            f"designated baseline_version={b_ver!r} (no unpinned/dev/mock tokens)"
        )
    b_origin = evidence.baseline_origin.strip().lower()
    if b_origin != entry_origin:
        raise ValueError(
            f"shipping parity baseline_origin={b_origin!r} must match entry_origin={entry_origin!r}"
        )
    if (
        not evidence.baseline_command
        or any(not str(t).strip() for t in evidence.baseline_command)
        or tuple(str(t) for t in evidence.baseline_command) == tuple(str(t) for t in serve_cmd)
    ):
        raise ValueError(
            "shipping parity evidence requires a non-empty independent baseline_command distinct from serve_cmd"
        )
    b_pfx = int(evidence.baseline_cmd_prefix_len)
    if b_pfx < 1 or b_pfx >= len(evidence.baseline_command):
        raise ValueError(f"shipping parity invalid baseline_cmd_prefix_len={b_pfx}")

    # Tie baseline record to the exact checkpoint/model (normalizing --model/-m/--gguf aliases),
    # backend, GPU ordinals, devices, and KV/tail of serve_cmd without implicit CUDA/GPU defaulting!
    serve_model = _extract_cmd_model_flag_normalized(serve_cmd, prefix_len=cmd_prefix_len)
    base_model = _extract_cmd_model_flag_normalized(evidence.baseline_command, prefix_len=b_pfx)
    if not evidence.checkpoint_path.strip():
        raise ValueError("shipping parity evidence requires non-empty checkpoint_path matching serve_cmd --model")
    if serve_model and evidence.checkpoint_path.strip() != serve_model:
        raise ValueError(
            f"shipping parity checkpoint mismatch: evidence.checkpoint_path={evidence.checkpoint_path!r} != serve_cmd --model={serve_model!r}"
        )
    if not base_model or base_model != evidence.checkpoint_path.strip():
        raise ValueError(
            f"shipping parity baseline_command model={base_model!r} must match checkpoint_path={evidence.checkpoint_path!r}"
        )

    serve_backend, serve_gpus = _resolve_cmd_backend_and_gpus(serve_cmd, prefix_len=cmd_prefix_len)
    base_backend, base_gpus = _resolve_cmd_backend_and_gpus(evidence.baseline_command, prefix_len=b_pfx)
    ev_backend = evidence.backend.strip().lower()
    if not ev_backend or ev_backend != serve_backend:
        raise ValueError(
            f"shipping parity backend mismatch: evidence.backend={ev_backend!r} != serve_cmd resolved backend={serve_backend!r}"
        )
    if base_backend != ev_backend:
        raise ValueError(
            f"shipping parity baseline_command resolved backend={base_backend!r} != evidence.backend={ev_backend!r}"
        )

    raw_base_gpus = _extract_cmd_flag_value(evidence.baseline_command, ("--gpus",), prefix_len=b_pfx)
    if topology.gpu_count > 0 and (raw_base_gpus is None or not raw_base_gpus.strip()):
        raise ValueError("shipping parity baseline_command must specify explicit --gpus matching serve_cmd")
    if base_gpus != serve_gpus:
        raise ValueError(
            f"shipping parity baseline_command --gpus={list(base_gpus)} != serve_cmd --gpus={list(serve_gpus)}"
        )

    if len(evidence.devices) != topology.gpu_count:
        raise ValueError(
            f"shipping parity devices count ({len(evidence.devices)}) != topology {topology.topology_id!r} gpu_count={topology.gpu_count}"
        )
    for slot_i, (ev_dev_name, exp_dev) in enumerate(zip(evidence.devices, topology.devices)):
        if not str(ev_dev_name).strip() or not _device_name_matches(str(ev_dev_name), exp_dev):
            raise ValueError(
                f"shipping parity device slot {slot_i} mismatch: evidence={ev_dev_name!r} does not match expected {exp_dev.name!r}"
            )
    if isinstance(session_hardware_verification, Mapping):
        fs_rec = session_hardware_verification.get("fast_speed")
        if isinstance(fs_rec, Mapping) and isinstance(fs_rec.get("mapped_devices"), (list, tuple)):
            fs_mapped = fs_rec["mapped_devices"]
            if len(fs_mapped) == topology.gpu_count:
                for slot_i, (ev_dev_name, s_dev) in enumerate(zip(evidence.devices, fs_mapped)):
                    if isinstance(s_dev, Mapping) and s_dev.get("name"):
                        if not _device_names_consistent(str(ev_dev_name), str(s_dev["name"])):
                            raise ValueError(
                                f"shipping parity device slot {slot_i} ({ev_dev_name!r}) conflicts with "
                                f"backing session device ({s_dev['name']!r})"
                            )

    if (
        evidence.prefill_prompt_tokens != ceiling.prefill_prompt_tokens
        or evidence.decode_prompt_tokens != ceiling.decode_prompt_tokens
        or evidence.decode_gen_tokens != ceiling.decode_gen_tokens
    ):
        raise ValueError(
            "shipping parity workload mismatch: evidence "
            f"({evidence.prefill_prompt_tokens}/{evidence.decode_prompt_tokens}/{evidence.decode_gen_tokens}) != "
            f"ceiling ({ceiling.prefill_prompt_tokens}/{ceiling.decode_prompt_tokens}/{ceiling.decode_gen_tokens})"
        )
    ev_kv_info = effective_kv_info_format(evidence.kv_format, model_id=canonical_model)
    ceil_kv_info = effective_kv_info_format(ceiling.kv_format, model_id=canonical_model)
    if ev_kv_info != ceil_kv_info:
        raise ValueError(
            f"shipping parity KV mismatch: evidence={evidence.kv_format!r} ({ev_kv_info!r}) != "
            f"ceiling={ceiling.kv_format!r} ({ceil_kv_info!r})"
        )
    if canonical_model not in MODULE_BACKEND_MODELS:
        if _parse_kv_tail_tokens(evidence.kv_format, model_id=canonical_model) != _parse_kv_tail_tokens(
            ceiling.kv_format, model_id=canonical_model
        ):
            raise ValueError(
                f"shipping parity KV tail mismatch: evidence={evidence.kv_format!r} != ceiling={ceiling.kv_format!r}"
            )
    bcmd_kv, bcmd_kv_explicit = _resolve_cmd_effective_kv(evidence.baseline_command, prefix_len=b_pfx)
    bcmd_kv_for_res = bcmd_kv if bcmd_kv_explicit else ("" if canonical_model in MODULE_BACKEND_MODELS else "f16")
    bcmd_kv_info = effective_kv_info_format(bcmd_kv_for_res, model_id=canonical_model)
    if bcmd_kv_info != ceil_kv_info:
        raise ValueError(
            f"shipping parity baseline_command KV {bcmd_kv!r} ({bcmd_kv_info!r}) != ceiling KV {ceiling.kv_format!r} ({ceil_kv_info!r})"
        )
    if canonical_model not in MODULE_BACKEND_MODELS:
        if _parse_kv_tail_tokens(bcmd_kv, model_id=canonical_model) != _parse_kv_tail_tokens(
            ceiling.kv_format, model_id=canonical_model
        ):
            raise ValueError(
                f"shipping parity baseline_command KV tail {bcmd_kv!r} != ceiling KV {ceiling.kv_format!r}"
            )

    if not _valid_positive_finite(evidence.shipping_p512_tps) or not _valid_positive_finite(evidence.shipping_tg128_tps):
        raise ValueError(
            f"shipping parity baseline tok/s must be finite and > 0 "
            f"(p512={evidence.shipping_p512_tps!r}, tg128={evidence.shipping_tg128_tps!r})"
        )

    expected_mid = compute_shipping_parity_measurement_id(evidence)
    if not evidence.measurement_id or evidence.measurement_id != expected_mid:
        raise ValueError(
            f"shipping parity measurement_id mismatch or missing: got {evidence.measurement_id!r}, "
            f"expected verified digest {expected_mid!r}"
        )

    if not _valid_positive_finite(delivered_p512_tps) or not _valid_positive_finite(delivered_tg128_tps):
        return False, 0.0, 0.0, 0.0

    p512_ship_ratio = float(delivered_p512_tps) / float(evidence.shipping_p512_tps)
    tg128_ship_ratio = float(delivered_tg128_tps) / float(evidence.shipping_tg128_tps)
    if not _valid_positive_finite(p512_ship_ratio) or not _valid_positive_finite(tg128_ship_ratio):
        raise ValueError("derived shipping parity ratio must be finite and > 0")
    derived_min_ratio = min(p512_ship_ratio, tg128_ship_ratio)
    if shipping_parity_ratio is not None and not math.isclose(
        float(shipping_parity_ratio), derived_min_ratio, rel_tol=1e-3, abs_tol=1e-3
    ):
        raise ValueError(
            f"reported shipping_parity_ratio={shipping_parity_ratio} does not match derived workload-matched "
            f"min ratio {derived_min_ratio:.4f} (p512={p512_ship_ratio:.4f}, tg128={tg128_ship_ratio:.4f})"
        )
    meets_1x = (p512_ship_ratio >= 1.0) and (tg128_ship_ratio >= 1.0)
    if shipping_parity_verified and not meets_1x:
        raise ValueError(
            f"shipping_parity_verified=True requires both prefill and decode >= 1.0x shipping baseline "
            f"(got p512={p512_ship_ratio:.4f}x, tg128={tg128_ship_ratio:.4f}x)"
        )
    return meets_1x, derived_min_ratio, p512_ship_ratio, tg128_ship_ratio


@dataclass(frozen=True)
class CeilingBenchEntry:
    """Single (model, topology) result in the v2 6-topology ceiling report."""

    model: str
    topology: TopologySpec
    serve_cmd: Tuple[str, ...]
    delivered_p512_tps: float
    delivered_tg128_tps: float
    ceiling: HardwareCeiling
    p512_ceiling_pct: float
    tg128_ceiling_pct: float
    target_ceiling_pct: float
    draft_enabled: bool
    draft_mode: str
    drafts_accepted: int
    drafts_offered: int
    draft_acceptance_rate: Optional[float]
    repeatable_parity: RepeatableParityVerdict
    recall_2334: Recall2334Verdict
    smoke_mode: bool
    passed: bool
    failures: Tuple[str, ...]
    draft_requested: str = "auto"
    draft_configured: str = "off"
    draft_observed: bool = False
    end_token_policy: str = "model_default_eos"
    vram_verified: bool = True
    vram_source: str = "dry_run"
    entry_origin: str = "dry_run"
    variant_verified: bool = True
    variant_source: str = "info_metadata"
    session_hardware_verification: Mapping[str, Any] = field(default_factory=dict)
    draft_source_offers: Mapping[str, int] = field(default_factory=dict)
    shipping_parity_verified: bool = False
    shipping_parity_ratio: Optional[float] = None
    shipping_parity_evidence: Optional[ShippingParityEvidence] = None
    cmd_prefix_len: int = 1

    @property
    def prefill_label(self) -> str:
        return self.ceiling.prefill_label

    @property
    def decode_label(self) -> str:
        return self.ceiling.decode_label

    @property
    def is_standard_lengths(self) -> bool:
        return self.ceiling.is_standard_lengths

    def to_dict(self) -> Dict[str, Any]:
        p512_meets = self.p512_ceiling_pct >= self.target_ceiling_pct
        tg128_meets = self.tg128_ceiling_pct >= self.target_ceiling_pct
        pf_lbl = self.prefill_label
        dc_lbl = self.decode_label

        if self.is_standard_lengths:
            delivered_dict: Dict[str, Any] = {
                "prefill_label": pf_lbl,
                "decode_label": dc_lbl,
                "p512_tps": round(self.delivered_p512_tps, 2),
                "tg128_tps": round(self.delivered_tg128_tps, 2),
            }
            ceil_pct_dict: Dict[str, Any] = {
                "prefill_label": pf_lbl,
                "decode_label": dc_lbl,
                "p512_pct": round(self.p512_ceiling_pct, 2),
                "tg128_pct": round(self.tg128_ceiling_pct, 2),
                "target_pct": round(self.target_ceiling_pct, 2),
                "p512_meets_target": p512_meets,
                "tg128_meets_target": tg128_meets,
                "meets_target": p512_meets and tg128_meets,
            }
        else:
            delivered_dict = {
                "prefill_label": pf_lbl,
                "decode_label": dc_lbl,
                "prefill_tps": round(self.delivered_p512_tps, 2),
                "decode_tps": round(self.delivered_tg128_tps, 2),
                f"{pf_lbl}_tps": round(self.delivered_p512_tps, 2),
                f"{dc_lbl}_tps": round(self.delivered_tg128_tps, 2),
            }
            ceil_pct_dict = {
                "prefill_label": pf_lbl,
                "decode_label": dc_lbl,
                "prefill_pct": round(self.p512_ceiling_pct, 2),
                "decode_pct": round(self.tg128_ceiling_pct, 2),
                f"{pf_lbl}_pct": round(self.p512_ceiling_pct, 2),
                f"{dc_lbl}_pct": round(self.tg128_ceiling_pct, 2),
                "target_pct": round(self.target_ceiling_pct, 2),
                "prefill_meets_target": p512_meets,
                "decode_meets_target": tg128_meets,
                "meets_target": p512_meets and tg128_meets,
            }

        hw_ver: Dict[str, Any] = {
            "vram_verified": self.vram_verified,
            "vram_source": self.vram_source,
            "variant_verified": self.variant_verified,
            "variant_source": self.variant_source,
        }
        if self.session_hardware_verification:
            hw_ver["sessions"] = dict(self.session_hardware_verification)

        draft_dict: Dict[str, Any] = {
            "requested": self.draft_requested,
            "configured": self.draft_configured,
            "observed": self.draft_observed,
            "enabled": self.draft_enabled,
            "mode": self.draft_mode,
            "accepted": self.drafts_accepted,
            "offered": self.drafts_offered,
            "acceptance_rate": (
                round(self.draft_acceptance_rate, 4) if self.draft_acceptance_rate is not None else None
            ),
        }
        if self.draft_source_offers:
            draft_dict["source_offers"] = dict(self.draft_source_offers)

        return {
            "model": self.model,
            "model_display_name": get_manifest_display_name(self.model),
            "entry_origin": self.entry_origin,
            "topology_id": self.topology.topology_id,
            "topology_group": self.topology.topology_group,
            "topology_label": self.topology.label,
            "topology": self.topology.to_dict(),
            "serve_cmd": list(self.serve_cmd),
            "delivered": delivered_dict,
            "theoretical_ceiling": self.ceiling.to_dict(),
            "ceiling_pct": ceil_pct_dict,
            "draft": draft_dict,
            "end_token_policy": self.end_token_policy,
            "hardware_verification": hw_ver,
            "shipping_parity": {
                "verified": self.shipping_parity_verified,
                "ratio": round(self.shipping_parity_ratio, 4) if self.shipping_parity_ratio is not None else None,
                "evidence": self.shipping_parity_evidence.to_dict() if self.shipping_parity_evidence is not None else None,
            },
            "repeatable_parity": self.repeatable_parity.to_dict(),
            "recall_2334": self.recall_2334.to_dict(),
            "smoke_mode": self.smoke_mode,
            "passed": self.passed,
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class CeilingBenchReport:
    """Complete v2 6-topology ceiling and #2334 recall benchmark report."""

    mode: str
    target_ceiling_pct: float
    models_evaluated: Tuple[str, ...]
    topologies_evaluated: Tuple[str, ...]
    entries: Tuple[CeilingBenchEntry, ...]
    passed: bool
    missing_models: Tuple[str, ...] = ()

    @property
    def failing_entries(self) -> Tuple[CeilingBenchEntry, ...]:
        return tuple(e for e in self.entries if not e.passed)

    def to_dict(self) -> Dict[str, Any]:
        recall_entries = [e.recall_2334 for e in self.entries if e.recall_2334.enabled]
        recall_summary = {
            "evaluated": len(recall_entries),
            "passed": sum(1 for r in recall_entries if r.passed),
            "verdict": (
                "PASS"
                if (recall_entries and all(r.passed for r in recall_entries))
                else ("FAIL" if recall_entries else "NOT_RUN")
            ),
        }
        unver_vram = [
            {"model": e.model, "topology_id": e.topology.topology_id, "vram_source": e.vram_source}
            for e in self.entries
            if not e.vram_verified
        ]
        unver_variant = [
            {"model": e.model, "topology_id": e.topology.topology_id, "variant_source": e.variant_source}
            for e in self.entries
            if not e.variant_verified
        ]
        graded_bases = list(dict.fromkeys(e.ceiling.bw_basis for e in self.entries))
        return {
            "schema": 2,
            "gate": "v2_6topo_ceiling",
            "mode": self.mode,
            "graded_bw_bases": graded_bases,
            "target_ceiling_pct": round(self.target_ceiling_pct, 2),
            "passed": self.passed,
            "models_evaluated": list(self.models_evaluated),
            "missing_models": list(self.missing_models),
            "topologies_evaluated": list(self.topologies_evaluated),
            "total_entries": len(self.entries),
            "passed_entries": sum(1 for e in self.entries if e.passed),
            "failed_entries": len(self.failing_entries),
            "hardware_verification_summary": {
                "all_vram_verified": len(unver_vram) == 0,
                "all_variant_verified": len(unver_variant) == 0,
                "unverified_vram_entries": len(unver_vram),
                "unverified_variant_entries": len(unver_variant),
                "unverified_vram": unver_vram,
                "unverified_variant": unver_variant,
            },
            "recall_2334_summary": recall_summary,
            "entries": [e.to_dict() for e in self.entries],
        }


def _assert_all_numeric_values_finite(obj: Any, path: str) -> None:
    """Recursively reject NaN/Inf floats inside exported session or ceiling mappings (P1-03)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"non-finite numeric value at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_all_numeric_values_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_all_numeric_values_finite(item, f"{path}[{i}]")
        return


def _validate_workload_context_capacity(
    *,
    serve_cmd: Sequence[str],
    ceiling: HardwareCeiling,
    recall: Recall2334Verdict,
    session_hardware_verification: Optional[Mapping[str, Any]],
    entry_origin: str,
    cmd_prefix_len: int = 1,
    trained_context: Optional[int] = None,
) -> List[str]:
    """Shared resolved capacity validation across speed AND recall workloads (P0-02).

    - Applies engine default context cap (<= 32,768 per q4_main.cpp:275,2405-2409 and
      module_backend.cpp:1053-1059) when --max-context / --ctx is omitted.
    - Requires resolved CLI capacity AND actual exported session READY capacity >= longest
      request + 8 spare positions for BOTH speed and recall workloads.
    """
    cap_failures: List[str] = []
    cmd_cap = _resolve_serve_cmd_context_cap(
        serve_cmd, prefix_len=cmd_prefix_len, trained_context=trained_context
    )

    prefill_req = int(ceiling.prefill_prompt_tokens) + 1 + SERVE_CONTEXT_SPARE_POSITIONS
    decode_req = int(ceiling.decode_prompt_tokens) + int(ceiling.decode_gen_tokens) + SERVE_CONTEXT_SPARE_POSITIONS
    speed_req = max(prefill_req, decode_req)

    if cmd_cap < speed_req:
        cap_failures.append(
            f"insufficient resolved context capacity for speed workload: serve_cmd effective context cap is {cmd_cap} "
            f"< required {speed_req} (p={ceiling.prefill_prompt_tokens}+1+{SERVE_CONTEXT_SPARE_POSITIONS}, "
            f"tg={ceiling.decode_prompt_tokens}+{ceiling.decode_gen_tokens}+{SERVE_CONTEXT_SPARE_POSITIONS})"
        )

    recall_req = 0
    if recall.enabled:
        case_headroom = max((len(c.expected_tokens) + SERVE_CONTEXT_SPARE_POSITIONS for c in recall.cases), default=0)
        needed_headroom = max(
            int(recall.required_spare_positions),
            case_headroom,
            RECALL_2334_MIN_HEADROOM if case_headroom == 0 else SERVE_CONTEXT_SPARE_POSITIONS,
        )
        case_longest = max(
            (int(c.context_tokens) + len(c.expected_tokens) + SERVE_CONTEXT_SPARE_POSITIONS for c in recall.cases),
            default=0,
        )
        recall_req = max(int(recall.context_tokens) + needed_headroom, case_longest)
        if cmd_cap < recall_req:
            cap_failures.append(
                f"contradictory #2334 recall context: recall requires {recall_req} positions "
                f"(context={recall.context_tokens}, spare={recall_req - recall.context_tokens}) "
                f"but serve_cmd resolved context cap is {cmd_cap} (< {recall_req})"
            )

    if entry_origin in ("live", "live_smoke") and isinstance(session_hardware_verification, Mapping):
        session_reqs: Dict[str, int] = {
            "fast_speed": speed_req,
            "repeatable_speed": decode_req,
        }
        if recall.enabled:
            session_reqs["fast_recall"] = recall_req
            session_reqs["repeatable_recall"] = recall_req
        for s_name, req_ctx in session_reqs.items():
            s_rec = session_hardware_verification.get(s_name)
            if isinstance(s_rec, Mapping):
                s_ready = s_rec.get("ready_context")
                if type(s_ready) is not int or s_ready < 16:  # noqa: E721
                    cap_failures.append(
                        f"backing session {s_name!r} missing valid exported READY context capacity: {s_ready!r}"
                    )
                elif s_ready < req_ctx:
                    cap_failures.append(
                        f"backing session {s_name!r} exported READY context ({s_ready}) < required {req_ctx} "
                        f"(longest request + {SERVE_CONTEXT_SPARE_POSITIONS} spare positions)"
                    )
    return cap_failures


def _validate_repeatable_parity_verdict(rp: Any) -> None:
    """Validate ALL exported fields of RepeatableParityVerdict (strict ints/bools, finiteness, consistency; P1-03)."""
    if rp is None or not isinstance(rp, RepeatableParityVerdict):
        raise ValueError(f"repeatable_parity must be a RepeatableParityVerdict, got {rp!r}")
    if not isinstance(rp.exact, bool):
        raise ValueError(f"repeatable_parity.exact must be a bool, got {rp.exact!r}")
    if type(rp.expected_tokens) is not int or rp.expected_tokens < 1:  # noqa: E721
        raise ValueError(
            f"repeatable_parity.expected_tokens must be a finite positive int, got {rp.expected_tokens!r}"
        )
    if type(rp.total_tokens) is not int or rp.total_tokens < 0:  # noqa: E721
        raise ValueError(
            f"repeatable_parity.total_tokens must be a finite nonnegative int, got {rp.total_tokens!r}"
        )
    if type(rp.matched_tokens) is not int or rp.matched_tokens < 0 or rp.matched_tokens > rp.total_tokens:  # noqa: E721
        raise ValueError(
            f"repeatable_parity.matched_tokens must be a finite int in 0..total_tokens ({rp.total_tokens}), "
            f"got {rp.matched_tokens!r}"
        )
    if rp.first_mismatch_index is not None:
        if (
            type(rp.first_mismatch_index) is not int  # noqa: E721
            or rp.first_mismatch_index < 0
            or rp.first_mismatch_index > rp.total_tokens
        ):
            raise ValueError(
                f"repeatable_parity.first_mismatch_index must be None or int in 0..{rp.total_tokens}, "
                f"got {rp.first_mismatch_index!r}"
            )
    if not isinstance(rp.status, str) or not rp.status.strip():
        raise ValueError(f"repeatable_parity.status must be a non-empty string, got {rp.status!r}")
    if rp.exact:
        if (
            rp.first_mismatch_index is not None
            or rp.matched_tokens != rp.expected_tokens
            or rp.total_tokens != rp.expected_tokens
        ):
            raise ValueError(
                f"repeatable_parity.exact=True contradicts exported counts "
                f"(matched={rp.matched_tokens}, total={rp.total_tokens}, expected={rp.expected_tokens}, "
                f"first_mismatch={rp.first_mismatch_index})"
            )
    elif rp.first_mismatch_index is not None and rp.matched_tokens != rp.first_mismatch_index:
        raise ValueError(
            f"repeatable_parity.matched_tokens={rp.matched_tokens} != first_mismatch_index={rp.first_mismatch_index}"
        )


def _validate_session_hardware_backing(
    session_hw: Mapping[str, Any],
    *,
    canonical_model: str,
    topology: TopologySpec,
    ceiling: HardwareCeiling,
    serve_cmd: Sequence[str],
    entry_origin: str,
    vram_verified: bool,
    variant_verified: bool,
    recall_enabled: bool,
    require_verified_identity: bool,
    cmd_prefix_len: int = 1,
    entry_vram_source: Optional[str] = None,
    entry_variant_source: Optional[str] = None,
) -> None:
    """Validate mandatory session hardware backing against serve_cmd, graded device specs, and source allowlists (P0-08, P1-03)."""
    if not isinstance(vram_verified, bool) or not isinstance(variant_verified, bool):
        raise ValueError(
            f"vram_verified and variant_verified must be bool, got {vram_verified!r}, {variant_verified!r}"
        )
    if not isinstance(session_hw, Mapping) or not session_hw:
        raise ValueError(
            f"entry_origin={entry_origin!r} requires non-empty session_hardware_verification backing"
        )
    required_sessions = ["fast_speed", "repeatable_speed"]
    if recall_enabled:
        required_sessions.extend(["fast_recall", "repeatable_recall"])
    missing_sess = [s for s in required_sessions if s not in session_hw]
    if missing_sess:
        raise ValueError(
            f"entry_origin={entry_origin!r} missing required backing session hardware verification: {missing_sess}"
        )

    cmd_backend, cmd_gpus = _resolve_cmd_backend_and_gpus(serve_cmd, prefix_len=cmd_prefix_len)
    if cmd_backend == "cpu" and topology.gpu_count > 0:
        raise ValueError(
            f"serve_cmd resolved backend 'cpu' (omitting --backend/--gpus defaults to CPU) conflicts with GPU topology {topology.topology_id!r}"
        )
    if not _backend_compatible_with_topology(cmd_backend, topology):
        raise ValueError(
            f"serve_cmd resolved backend {cmd_backend!r} is incompatible with topology {topology.topology_id!r}"
        )
    if len(cmd_gpus) != topology.gpu_count:
        raise ValueError(
            f"serve_cmd resolved --gpus {list(cmd_gpus)} count != topology {topology.topology_id!r} gpu_count={topology.gpu_count}"
        )

    if entry_vram_source is not None:
        ev_src = str(entry_vram_source).strip().lower()
        if ev_src not in _ALL_LIVE_VRAM_SOURCES:
            raise ValueError(
                f"entry vram_source={entry_vram_source!r} is not in verified/live allowlist {sorted(_ALL_LIVE_VRAM_SOURCES)}"
            )
        if vram_verified and ev_src not in _VERIFIED_VRAM_SOURCES:
            raise ValueError(
                f"entry claims vram_verified=True with non-verified vram_source={entry_vram_source!r}"
            )
    if entry_variant_source is not None:
        evar_src = str(entry_variant_source).strip().lower()
        if evar_src not in _ALL_VARIANT_SOURCES:
            raise ValueError(
                f"entry variant_source={entry_variant_source!r} is not in allowlist {sorted(_ALL_VARIANT_SOURCES)}"
            )
        if variant_verified and evar_src not in _VERIFIED_VARIANT_SOURCES:
            raise ValueError(
                f"entry claims variant_verified=True with non-verified variant_source={entry_variant_source!r}"
            )

    all_sess_vram_ok = True
    all_sess_var_ok = True
    cmd_ckpt = _checkpoint_id_from_cmd(serve_cmd, prefix_len=cmd_prefix_len)
    seen_session_ckpts: Dict[str, str] = {}
    seen_session_ids: Dict[str, str] = {}
    per_session_slot_identities: Dict[str, List[Dict[str, Any]]] = {}
    for s_name, s_rec in session_hw.items():
        if not isinstance(s_rec, Mapping):
            raise ValueError(f"backing session {s_name!r} hardware verification must be a mapping")
        _assert_all_numeric_values_finite(s_rec, f"session_hardware_verification.{s_name}")
        if str(s_rec.get("model_id", "")).strip().lower() != canonical_model:
            raise ValueError(
                f"backing session {s_name!r} model_id={s_rec.get('model_id')!r} != entry model {canonical_model!r}"
            )
        if str(s_rec.get("topology_id", "")).strip().lower() != topology.topology_id.lower():
            raise ValueError(
                f"backing session {s_name!r} topology_id={s_rec.get('topology_id')!r} != entry topology {topology.topology_id!r}"
            )
        # P0-01: Reconcile session checkpoint_id against serve_cmd --model AND across ALL sessions!
        s_ckpt = str(s_rec.get("checkpoint_id") or "").strip()
        if s_ckpt:
            if cmd_ckpt and not _checkpoint_id_matches_cmd(s_ckpt, serve_cmd, prefix_len=cmd_prefix_len):
                raise ValueError(
                    f"backing session {s_name!r} checkpoint_id={s_ckpt!r} conflicts with serve_cmd --model ({cmd_ckpt!r})"
                )
        seen_session_ckpts[s_name] = s_ckpt
        s_sid = str(s_rec.get("session_id") or "").strip()
        if s_sid:
            if s_sid in seen_session_ids.values():
                other_s = next(k for k, v in seen_session_ids.items() if v == s_sid)
                raise ValueError(
                    f"backing session {s_name!r} reuses duplicate session_id={s_sid!r} from session {other_s!r}"
                )
            seen_session_ids[s_name] = s_sid
        # P0-08: Validate backing session backend against serve_cmd and graded topology!
        s_backend = str(s_rec.get("backend", "")).strip().lower()
        if not s_backend or s_backend != cmd_backend or not _backend_compatible_with_topology(s_backend, topology):
            raise ValueError(
                f"backing session {s_name!r} backend={s_rec.get('backend')!r} conflicts with "
                f"serve_cmd --backend={cmd_backend!r} / topology {topology.topology_id!r}"
            )
        # P1-03: Enforce matching effective_kv, native tail, AND physical_kv_storage on EVERY live backing session!
        is_rep_sess = s_name.startswith("repeatable_")
        exp_info_kv = effective_kv_info_format(ceiling.kv_format, model_id=canonical_model, repeatable=is_rep_sess)
        exp_phys_kv = effective_kv_storage_format(ceiling.kv_format, model_id=canonical_model, repeatable=is_rep_sess)
        s_eff_kv = s_rec.get("effective_kv")
        if not isinstance(s_eff_kv, str) or not s_eff_kv.strip():
            raise ValueError(
                f"backing session {s_name!r} missing required effective_kv (expected {exp_info_kv!r})"
            )
        try:
            got_info_kv = effective_kv_info_format(s_eff_kv, model_id=canonical_model, repeatable=is_rep_sess)
        except ValueError as exc:
            raise ValueError(f"backing session {s_name!r} has invalid effective_kv={s_eff_kv!r}: {exc}") from exc
        if got_info_kv != exp_info_kv:
            raise ValueError(
                f"backing session {s_name!r} effective_kv={s_eff_kv!r} ({got_info_kv!r}) != "
                f"expected ceiling INFO KV {exp_info_kv!r} (from {ceiling.kv_format!r})"
            )
        if canonical_model not in MODULE_BACKEND_MODELS:
            if _parse_kv_tail_tokens(s_eff_kv, model_id=canonical_model) != _parse_kv_tail_tokens(
                ceiling.kv_format, model_id=canonical_model
            ):
                raise ValueError(
                    f"backing session {s_name!r} effective_kv tail mismatch: {s_eff_kv!r} != {ceiling.kv_format!r}"
                )
        s_phys_kv = s_rec.get("physical_kv_storage")
        if s_phys_kv is None or not isinstance(s_phys_kv, str) or not s_phys_kv.strip():
            raise ValueError(
                f"backing session {s_name!r} missing required physical_kv_storage (expected {exp_phys_kv!r})"
            )
        if s_phys_kv.strip().lower() != exp_phys_kv:
            raise ValueError(
                f"backing session {s_name!r} physical_kv_storage={s_phys_kv!r} != expected {exp_phys_kv!r} "
                f"(from {ceiling.kv_format!r}, repeatable={is_rep_sess})"
            )

        # P0-02: Require exported integer READY context capacity >= 16 on every live backing session!
        s_ready = s_rec.get("ready_context")
        if type(s_ready) is not int or s_ready < 16:  # noqa: E721
            raise ValueError(
                f"backing session {s_name!r} missing valid exported ready_context (got {s_ready!r}, expected int >= 16)"
            )

        # P0-08: Strict allowlist for vram_source and variant_source on EVERY backing session!
        s_vsrc = str(s_rec.get("vram_source", "")).strip().lower()
        if s_vsrc not in _ALL_LIVE_VRAM_SOURCES:
            raise ValueError(
                f"backing session {s_name!r} has invalid vram_source={s_vsrc!r} "
                f"(expected allowlisted source in {sorted(_ALL_LIVE_VRAM_SOURCES)})"
            )
        s_varsrc = str(s_rec.get("variant_source", "")).strip().lower()
        if s_varsrc not in _ALL_VARIANT_SOURCES:
            raise ValueError(
                f"backing session {s_name!r} has invalid variant_source={s_varsrc!r} "
                f"(expected allowlisted source in {sorted(_ALL_VARIANT_SOURCES)})"
            )
        # P1-03: Strict typed booleans (reject "false", 1, "0", etc.!)
        raw_vok = s_rec.get("vram_verified")
        raw_varok = s_rec.get("variant_verified")
        if not isinstance(raw_vok, bool):
            raise ValueError(
                f"backing session {s_name!r} vram_verified must be a bool, got {raw_vok!r}"
            )
        if not isinstance(raw_varok, bool):
            raise ValueError(
                f"backing session {s_name!r} variant_verified must be a bool, got {raw_varok!r}"
            )
        s_vok = raw_vok
        s_varok = raw_varok
        if s_vok and s_vsrc not in _VERIFIED_VRAM_SOURCES:
            raise ValueError(
                f"backing session {s_name!r} claims vram_verified=True with unverified vram_source={s_vsrc!r}"
            )
        if not s_vok and s_vsrc in _VERIFIED_VRAM_SOURCES:
            raise ValueError(
                f"backing session {s_name!r} claims vram_verified=False with verified vram_source={s_vsrc!r}"
            )
        if s_varok and s_varsrc not in _VERIFIED_VARIANT_SOURCES:
            raise ValueError(
                f"backing session {s_name!r} claims variant_verified=True with unverified variant_source={s_varsrc!r}"
            )

        # P0-08: Verify EVERY device slot's ordinal, card name, capacity, and matched PCI/UUID against cmd & topology!
        mapped = s_rec.get("mapped_devices")
        if not isinstance(mapped, (list, tuple)) or len(mapped) != topology.gpu_count:
            raise ValueError(
                f"backing session {s_name!r} mapped_devices count "
                f"({len(mapped) if isinstance(mapped, (list, tuple)) else 'missing'}) != "
                f"topology {topology.topology_id!r} gpu_count={topology.gpu_count}"
            )
        seen_slots: set[int] = set()
        seen_phys: set[int] = set()
        seen_common_ids: set[Tuple[str, str]] = set()
        seen_pcis: set[str] = set()
        seen_uuids: set[str] = set()
        slot_id_list: List[Dict[str, Any]] = []
        for dev_idx, dev_rec in enumerate(mapped):
            if not isinstance(dev_rec, Mapping):
                raise ValueError(f"backing session {s_name!r} mapped_devices[{dev_idx}] must be a mapping")
            exp_dev = topology.devices[dev_idx]
            slot_val = dev_rec.get("slot")
            if type(slot_val) is not int or slot_val != dev_idx:  # noqa: E721
                raise ValueError(
                    f"backing session {s_name!r} mapped_devices[{dev_idx}] slot={slot_val!r} != expected {dev_idx}"
                )
            seen_slots.add(slot_val)
            req_gpu = dev_rec.get("requested_gpu")
            if type(req_gpu) is not int or req_gpu < 0:  # noqa: E721
                raise ValueError(
                    f"backing session {s_name!r} mapped_devices[{dev_idx}] missing valid integer requested_gpu: {req_gpu!r}"
                )
            if req_gpu != cmd_gpus[dev_idx]:
                raise ValueError(
                    f"backing session {s_name!r} mapped_devices[{dev_idx}] requested_gpu={req_gpu} "
                    f"!= serve_cmd --gpus[{dev_idx}]={cmd_gpus[dev_idx]}"
                )
            if req_gpu in seen_phys:
                raise ValueError(
                    f"backing session {s_name!r} duplicate requested_gpu={req_gpu} across mapped_devices"
                )
            seen_phys.add(req_gpu)
            id_corr = dev_rec.get("identity_corroborated")
            if not isinstance(id_corr, bool):
                raise ValueError(
                    f"backing session {s_name!r} mapped_devices[{dev_idx}].identity_corroborated must be a bool, "
                    f"got {id_corr!r}"
                )
            tb = dev_rec.get("total_bytes")
            if tb is not None:
                if type(tb) is not int or tb <= 0:  # noqa: E721
                    raise ValueError(
                        f"backing session {s_name!r} mapped_devices[{dev_idx}].total_bytes must be positive int or None, got {tb!r}"
                    )
                rep_gib = float(tb) / float(1 << 30)
                exp_gb = float(exp_dev.vram_gb)
                if rep_gib < exp_gb * 0.92 or rep_gib > exp_gb * 1.05:
                    raise ValueError(
                        f"backing session {s_name!r} slot {dev_idx} VRAM capacity mismatch: "
                        f"{rep_gib:.2f} GiB vs expected {exp_gb:.1f} GB ({exp_dev.name})"
                    )
            d_name = dev_rec.get("name")
            if d_name is not None and str(d_name).strip():
                if not _device_name_matches(str(d_name), exp_dev):
                    raise ValueError(
                        f"backing session {s_name!r} slot {dev_idx} card name mismatch: "
                        f"{d_name!r} does not match expected {exp_dev.name!r}"
                    )
            pci_s = _normalize_pci_bus_id(str(dev_rec.get("pci") or ""))
            uuid_s = _normalize_gpu_uuid(str(dev_rec.get("uuid") or ""))
            if pci_s:
                if pci_s in seen_pcis:
                    raise ValueError(f"backing session {s_name!r} duplicate PCI {pci_s!r} across mapped_devices")
                seen_pcis.add(pci_s)
            if uuid_s:
                if uuid_s in seen_uuids:
                    raise ValueError(f"backing session {s_name!r} duplicate UUID {uuid_s!r} across mapped_devices")
                seen_uuids.add(uuid_s)
            if s_vok:
                if not id_corr:
                    raise ValueError(
                        f"backing session {s_name!r} claims vram_verified=True but slot {dev_idx} has identity_corroborated=False"
                    )
                if d_name is None or not str(d_name).strip():
                    raise ValueError(
                        f"backing session {s_name!r} slot {dev_idx} claims vram_verified=True without card name"
                    )
                if tb is None:
                    raise ValueError(
                        f"backing session {s_name!r} slot {dev_idx} claims vram_verified=True with total_bytes=None"
                    )
                m_kind = dev_rec.get("matched_id_kind")
                m_val = dev_rec.get("matched_id_value")
                if m_kind not in ("pci", "uuid") or not isinstance(m_val, str) or not m_val.strip():
                    raise ValueError(
                        f"backing session {s_name!r} slot {dev_idx} claims vram_verified=True without "
                        f"preserved matched_id_kind/matched_id_value (got kind={m_kind!r}, value={m_val!r})"
                    )
                if m_kind == "pci":
                    norm_mv = _normalize_pci_bus_id(m_val)
                    if not norm_mv or norm_mv != m_val or norm_mv != pci_s:
                        raise ValueError(
                            f"backing session {s_name!r} slot {dev_idx} matched PCI {m_val!r} invalid or != slot pci={pci_s!r}"
                        )
                else:
                    norm_mv = _normalize_gpu_uuid(m_val)
                    if not norm_mv or norm_mv != uuid_s:
                        raise ValueError(
                            f"backing session {s_name!r} slot {dev_idx} matched UUID {m_val!r} invalid/placeholder or != slot uuid={uuid_s!r}"
                        )
                key_id = (str(m_kind), norm_mv)
                if key_id in seen_common_ids:
                    raise ValueError(
                        f"backing session {s_name!r} duplicate matched device ID {key_id!r} across mapped_devices"
                    )
                seen_common_ids.add(key_id)
                slot_id_list.append(
                    {
                        "requested_gpu": req_gpu,
                        "pci": pci_s,
                        "uuid": uuid_s,
                        "matched_id_kind": str(m_kind),
                        "matched_id_value": norm_mv,
                        "name": str(d_name),
                        "total_bytes": int(tb),
                    }
                )
            else:
                slot_id_list.append(
                    {
                        "requested_gpu": req_gpu,
                        "pci": pci_s,
                        "uuid": uuid_s,
                        "matched_id_kind": dev_rec.get("matched_id_kind"),
                        "matched_id_value": (
                            _normalize_pci_bus_id(str(dev_rec.get("matched_id_value") or ""))
                            if dev_rec.get("matched_id_kind") == "pci"
                            else _normalize_gpu_uuid(str(dev_rec.get("matched_id_value") or ""))
                            if dev_rec.get("matched_id_kind") == "uuid"
                            else None
                        ),
                        "name": str(d_name) if d_name is not None else "",
                        "total_bytes": int(tb) if tb is not None else None,
                    }
                )
        if len(seen_slots) != topology.gpu_count:
            raise ValueError(
                f"backing session {s_name!r} missing device slot(s) for topology {topology.topology_id!r}"
            )
        per_session_slot_identities[s_name] = slot_id_list

        all_sess_vram_ok = all_sess_vram_ok and s_vok
        all_sess_var_ok = all_sess_var_ok and s_varok
        if require_verified_identity and (not s_vok or not s_varok):
            raise ValueError(
                f"backing session {s_name!r} has unverified identity (vram_verified={s_vok}, "
                f"vram_source={s_vsrc!r}, variant_verified={s_varok}) in live release mode"
            )

    # P0-01: Reconcile checkpoint_id across ALL required live sessions (fast_speed, repeatable_speed, fast_recall, repeatable_recall)!
    non_empty_ckpts = {k: v for k, v in seen_session_ckpts.items() if v}
    if non_empty_ckpts:
        distinct_ckpts = set(non_empty_ckpts.values())
        if len(distinct_ckpts) > 1:
            raise ValueError(
                f"cross-session checkpoint_id mismatch across backing sessions: {seen_session_ckpts!r}"
            )
        missing_req_ckpts = [s for s in required_sessions if not seen_session_ckpts.get(s)]
        if missing_req_ckpts:
            raise ValueError(
                f"backing session(s) {missing_req_ckpts} missing checkpoint_id while sibling session(s) "
                f"reported {next(iter(distinct_ckpts))!r}"
            )

    # P0-08: Reconcile ordered physical device identities (PCI, canonical UUID, matched ID, name, total_bytes)
    # across ALL sessions so fast/repeatable/recall cannot run on different physical GPUs!
    ref_sess_name = "fast_speed"
    ref_slots = per_session_slot_identities[ref_sess_name]
    for other_name, other_slots in per_session_slot_identities.items():
        if other_name == ref_sess_name:
            continue
        for slot_i, (r_dev, o_dev) in enumerate(zip(ref_slots, other_slots)):
            if r_dev["requested_gpu"] != o_dev["requested_gpu"]:
                raise ValueError(
                    f"cross-session GPU ordinal mismatch on slot {slot_i}: "
                    f"{ref_sess_name}={r_dev['requested_gpu']} != {other_name}={o_dev['requested_gpu']}"
                )
            if r_dev["pci"] and o_dev["pci"] and r_dev["pci"] != o_dev["pci"]:
                raise ValueError(
                    f"cross-session physical GPU PCI mismatch on slot {slot_i}: "
                    f"{ref_sess_name}={r_dev['pci']!r} != {other_name}={o_dev['pci']!r}"
                )
            if r_dev["uuid"] and o_dev["uuid"] and r_dev["uuid"] != o_dev["uuid"]:
                raise ValueError(
                    f"cross-session physical GPU UUID mismatch on slot {slot_i}: "
                    f"{ref_sess_name}={r_dev['uuid']!r} != {other_name}={o_dev['uuid']!r}"
                )
            if (
                r_dev["matched_id_kind"]
                and o_dev["matched_id_kind"]
                and (
                    r_dev["matched_id_kind"] != o_dev["matched_id_kind"]
                    or r_dev["matched_id_value"] != o_dev["matched_id_value"]
                )
            ):
                raise ValueError(
                    f"cross-session physical GPU matched ID mismatch on slot {slot_i}: "
                    f"{ref_sess_name}=({r_dev['matched_id_kind']!r}, {r_dev['matched_id_value']!r}) != "
                    f"{other_name}=({o_dev['matched_id_kind']!r}, {o_dev['matched_id_value']!r})"
                )
            if r_dev["name"] and o_dev["name"] and not _device_names_consistent(r_dev["name"], o_dev["name"]):
                raise ValueError(
                    f"cross-session physical GPU card name mismatch on slot {slot_i}: "
                    f"{ref_sess_name}={r_dev['name']!r} != {other_name}={o_dev['name']!r}"
                )
            if (
                r_dev["total_bytes"] is not None
                and o_dev["total_bytes"] is not None
                and r_dev["total_bytes"] != o_dev["total_bytes"]
            ):
                raise ValueError(
                    f"cross-session physical GPU VRAM total_bytes mismatch on slot {slot_i}: "
                    f"{ref_sess_name}={r_dev['total_bytes']} != {other_name}={o_dev['total_bytes']}"
                )

    if vram_verified and not all_sess_vram_ok:
        raise ValueError("entry claims vram_verified=True but one or more backing sessions are unverified")
    if variant_verified and not all_sess_var_ok:
        raise ValueError("entry claims variant_verified=True but one or more backing sessions are unverified")


def _validate_release_recall_provenance(
    recall: Recall2334Verdict,
    *,
    canonical_model: str,
    topology: TopologySpec,
    entry_origin: str,
    release_mode: bool,
    ceiling: Optional[HardwareCeiling] = None,
    serve_cmd: Optional[Sequence[str]] = None,
    cmd_prefix_len: int = 1,
    session_hardware_verification: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Re-verify FULL recall plan binding, KV/tail/checkpoint/command/READY, paired token digests, and outputs (P0-01).

    Never trusts a nonempty plan_digest, response_id string, kv_format, or precomputed matched/summary flags!
    Returns derived_ok (True iff every probe's paired outputs match ground truth and count == expected).
    """
    if not isinstance(recall.enabled, bool):
        raise ValueError(f"recall.enabled must be a bool, got {recall.enabled!r}")
    if not recall.enabled:
        return True
    for bname, bval in (
        ("recall.passed", recall.passed),
        ("recall.release_validated", recall.release_validated),
        ("recall.plan_validated", recall.plan_validated),
    ):
        if not isinstance(bval, bool):
            raise ValueError(f"{bname} must be a bool, got {bval!r}")
    if not math.isfinite(float(recall.recall_ratio)) or float(recall.recall_ratio) < 0.0 or float(recall.recall_ratio) > 1.0:
        raise ValueError(f"#2334 recall_ratio must be finite in 0..1, got {recall.recall_ratio!r}")
    if recall.topology_id != topology.topology_id:
        raise ValueError(
            f"cross-record #2334 recall topology mismatch: recall={recall.topology_id!r} != "
            f"entry={topology.topology_id!r}"
        )
    if recall.model_id and normalize_launch_model(recall.model_id) != canonical_model:
        raise ValueError(
            f"cross-record #2334 recall model mismatch: recall={recall.model_id!r} != entry={canonical_model!r}"
        )

    # P0-01: Re-verify KV format and tail against ceiling & serve_cmd at BOTH entry AND aggregation!
    rec_kv_info, rec_kv_tail = _canonical_recall_kv_and_tail(recall.kv_format, model_id=canonical_model)
    if not rec_kv_info:
        raise ValueError(f"#2334 recall invalid kv_format={recall.kv_format!r}")
    if type(recall.kv_tail_tokens) is not int or recall.kv_tail_tokens != rec_kv_tail:  # noqa: E721
        raise ValueError(
            f"#2334 recall kv_tail_tokens={recall.kv_tail_tokens!r} contradicts kv_format={recall.kv_format!r} (tail={rec_kv_tail})"
        )
    if ceiling is not None:
        ceil_kv_info, ceil_kv_tail = _canonical_recall_kv_and_tail(ceiling.kv_format, model_id=canonical_model)
        if rec_kv_info != ceil_kv_info:
            raise ValueError(
                f"cross-record #2334 recall KV mismatch: recall={recall.kv_format!r} ({rec_kv_info!r}) != "
                f"ceiling={ceiling.kv_format!r} ({ceil_kv_info!r})"
            )
        if rec_kv_tail != ceil_kv_tail:
            raise ValueError(
                f"cross-record #2334 recall KV tail mismatch: recall={recall.kv_format!r} (tail={rec_kv_tail}) != "
                f"ceiling={ceiling.kv_format!r} (tail={ceil_kv_tail})"
            )
    if serve_cmd is not None:
        cmd_eff_kv, cmd_kv_explicit = _resolve_cmd_effective_kv(serve_cmd, prefix_len=cmd_prefix_len)
        cmd_kv_for_res = cmd_eff_kv if cmd_kv_explicit else ("" if canonical_model in MODULE_BACKEND_MODELS else "f16")
        cmd_kv_info, cmd_kv_tail = _canonical_recall_kv_and_tail(cmd_kv_for_res, model_id=canonical_model)
        if rec_kv_info != cmd_kv_info or rec_kv_tail != cmd_kv_tail:
            raise ValueError(
                f"cross-record #2334 recall KV mismatch vs serve_cmd: recall=({rec_kv_info!r}, tail={rec_kv_tail}) != "
                f"serve_cmd=({cmd_kv_info!r}, tail={cmd_kv_tail})"
            )
        if recall.checkpoint_id and not _checkpoint_id_matches_cmd(
            recall.checkpoint_id, serve_cmd, prefix_len=cmd_prefix_len
        ):
            raise ValueError(
                f"#2334 recall checkpoint_id={recall.checkpoint_id!r} conflicts with serve_cmd --model"
            )
        exp_cmd_digest = _recall_command_binding_digest(serve_cmd, prefix_len=cmd_prefix_len)
        if recall.command_digest and recall.command_digest != exp_cmd_digest:
            raise ValueError(
                f"#2334 recall command_digest={recall.command_digest!r} conflicts with serve_cmd"
            )

    if entry_origin == "live" and release_mode:
        if recall.recall_origin != "live":
            raise ValueError(
                f"live release mode rejects non-live recall verdict (recall_origin={recall.recall_origin!r}; "
                "diagnostic, simulated/dry_run, and smoke recall verdicts are forbidden in live release mode)"
            )
        if not recall.checkpoint_id or not recall.command_digest:
            raise ValueError(
                "#2334 live release recall verdict requires non-empty checkpoint_id and command_digest binding"
            )
    elif entry_origin == "dry_run" and recall.recall_origin != "dry_run":
        if release_mode:
            raise ValueError(
                f"dry_run release mode requires recall_origin='dry_run', got {recall.recall_origin!r}"
            )

    sess_fast_ready: Optional[int] = None
    sess_rep_ready: Optional[int] = None
    sess_fast_ckpt: str = ""
    sess_rep_ckpt: str = ""
    sess_fast_speed_ckpt: str = ""
    sess_rep_speed_ckpt: str = ""
    sess_fast_sid: str = ""
    sess_rep_sid: str = ""
    sess_fast_order: Optional[Tuple[str, ...]] = None
    sess_rep_order: Optional[Tuple[str, ...]] = None
    if isinstance(session_hardware_verification, Mapping):
        fs = session_hardware_verification.get("fast_speed")
        if isinstance(fs, Mapping):
            sess_fast_speed_ckpt = str(fs.get("checkpoint_id") or "").strip()
        rs = session_hardware_verification.get("repeatable_speed")
        if isinstance(rs, Mapping):
            sess_rep_speed_ckpt = str(rs.get("checkpoint_id") or "").strip()
        fr = session_hardware_verification.get("fast_recall")
        if isinstance(fr, Mapping):
            if type(fr.get("ready_context")) is int:  # noqa: E721
                sess_fast_ready = int(fr["ready_context"])
            sess_fast_ckpt = str(fr.get("checkpoint_id") or "").strip()
            sess_fast_sid = str(fr.get("session_id") or "").strip()
            raw_fo = fr.get("ordered_response_ids")
            if isinstance(raw_fo, (list, tuple)):
                sess_fast_order = tuple(str(x) for x in raw_fo)
        rr = session_hardware_verification.get("repeatable_recall")
        if isinstance(rr, Mapping):
            if type(rr.get("ready_context")) is int:  # noqa: E721
                sess_rep_ready = int(rr["ready_context"])
            sess_rep_ckpt = str(rr.get("checkpoint_id") or "").strip()
            sess_rep_sid = str(rr.get("session_id") or "").strip()
            raw_ro = rr.get("ordered_response_ids")
            if isinstance(raw_ro, (list, tuple)):
                sess_rep_order = tuple(str(x) for x in raw_ro)
    for lbl_ck, val_ck in (
        ("fast_speed", sess_fast_speed_ckpt),
        ("repeatable_speed", sess_rep_speed_ckpt),
        ("fast_recall", sess_fast_ckpt),
        ("repeatable_recall", sess_rep_ckpt),
    ):
        if val_ck and recall.checkpoint_id and recall.checkpoint_id != val_ck:
            raise ValueError(
                f"#2334 recall checkpoint_id={recall.checkpoint_id!r} != {lbl_ck} session checkpoint_id={val_ck!r}"
            )
        if (
            entry_origin == "live"
            and release_mode
            and isinstance(session_hardware_verification, Mapping)
            and lbl_ck in session_hardware_verification
            and recall.checkpoint_id
            and not val_ck
        ):
            raise ValueError(
                f"live {lbl_ck} session missing checkpoint_id (must match #2334 recall checkpoint_id={recall.checkpoint_id!r})"
            )

    # ALWAYS re-derive per-case and aggregate pass/fail from paired outputs (never trust matched/summary flags!).
    derived_total = len(recall.cases)
    if recall.total_probes != derived_total:
        raise ValueError(
            f"#2334 recall summary mismatch: total_probes={recall.total_probes} != len(cases)={derived_total}"
        )
    derived_passed = 0
    seen_idx: set[int] = set()
    seen_pos: set[int] = set()
    seen_keys: set[Tuple[int, ...]] = set()
    seen_queries: set[Tuple[int, ...]] = set()
    seen_expected: set[Tuple[int, ...]] = set()
    seen_sent_digests: set[str] = set()
    seen_resp_ids: set[str] = set()
    fast_seq_to_rid: Dict[int, str] = {}
    rep_seq_to_rid: Dict[int, str] = {}
    if release_mode:
        if not recall.fast_session_id.strip() or not recall.repeatable_session_id.strip():
            raise ValueError(
                "#2334 release recall verdict missing required fast_session_id or repeatable_session_id"
            )
        if recall.fast_session_id.strip() == recall.repeatable_session_id.strip():
            raise ValueError(
                f"#2334 release recall fast_session_id == repeatable_session_id ({recall.fast_session_id!r})"
            )
        if sess_fast_sid and sess_fast_sid != recall.fast_session_id.strip():
            raise ValueError(
                f"#2334 recall fast_session_id={recall.fast_session_id!r} != fast_recall session_id={sess_fast_sid!r}"
            )
        if sess_rep_sid and sess_rep_sid != recall.repeatable_session_id.strip():
            raise ValueError(
                f"#2334 recall repeatable_session_id={recall.repeatable_session_id!r} != repeatable_recall session_id={sess_rep_sid!r}"
            )
        if entry_origin == "live" and isinstance(session_hardware_verification, Mapping):
            if "fast_recall" in session_hardware_verification and not sess_fast_sid:
                raise ValueError("live fast_recall session missing required session_id binding")
            if "repeatable_recall" in session_hardware_verification and not sess_rep_sid:
                raise ValueError("live repeatable_recall session missing required session_id binding")
            if "fast_recall" in session_hardware_verification and sess_fast_order is None:
                raise ValueError("live fast_recall session missing required ordered_response_ids binding")
            if "repeatable_recall" in session_hardware_verification and sess_rep_order is None:
                raise ValueError("live repeatable_recall session missing required ordered_response_ids binding")
    plan_entries: List[Tuple[int, int, int, Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], str]] = []
    binding_entries: List[
        Tuple[
            int,
            int,
            int,
            Tuple[int, ...],
            Tuple[int, ...],
            Tuple[int, ...],
            str,
            Tuple[int, ...],
            Optional[Tuple[int, ...]],
            str,
            str,
            int,
            int,
        ]
    ] = []

    for c in recall.cases:
        if not isinstance(c.matched, bool):
            raise ValueError(f"#2334 recall probe {c.probe_index} matched must be a bool, got {c.matched!r}")
        if c.repeatable_matched is not None and not isinstance(c.repeatable_matched, bool):
            raise ValueError(
                f"#2334 recall probe {c.probe_index} repeatable_matched must be a bool or None, got {c.repeatable_matched!r}"
            )
        if (
            isinstance(c.latency_ms, bool)
            or not isinstance(c.latency_ms, (int, float))
            or not math.isfinite(float(c.latency_ms))
            or float(c.latency_ms) < 0.0
        ):
            raise ValueError(f"#2334 recall probe {c.probe_index} invalid latency_ms={c.latency_ms!r}")
        if c.probe_index in seen_idx:
            raise ValueError(f"duplicate #2334 recall probe_index {c.probe_index}")
        seen_idx.add(c.probe_index)
        if c.needle_position in seen_pos:
            raise ValueError(f"duplicate #2334 recall needle_position {c.needle_position}")
        seen_pos.add(c.needle_position)
        if c.context_tokens != recall.context_tokens:
            raise ValueError(
                f"#2334 recall probe {c.probe_index} context_tokens={c.context_tokens} != verdict {recall.context_tokens}"
            )
        if not c.expected_tokens:
            raise ValueError(f"#2334 recall probe {c.probe_index} has empty expected_tokens")
        exp_t = tuple(int(t) for t in c.expected_tokens)
        if exp_t in seen_expected:
            raise ValueError(f"duplicate expected_tokens across #2334 recall cases on probe {c.probe_index}")
        seen_expected.add(exp_t)

        fast_ok = tuple(c.actual_tokens) == exp_t
        rep_ok = (c.repeatable_tokens is not None) and (tuple(c.repeatable_tokens) == exp_t)
        if release_mode and c.repeatable_tokens is None:
            raise ValueError(f"#2334 release recall probe {c.probe_index} missing repeatable_tokens")
        if c.repeatable_tokens is not None and c.repeatable_matched is not None and c.repeatable_matched != rep_ok:
            raise ValueError(
                f"#2334 recall probe {c.probe_index} tampered repeatable_matched={c.repeatable_matched} != derived {rep_ok}"
            )
        pair_ok = (fast_ok and rep_ok) if (release_mode or c.repeatable_tokens is not None) else fast_ok
        if c.matched != pair_ok:
            raise ValueError(
                f"#2334 recall probe {c.probe_index} tampered matched={c.matched} != derived paired output {pair_ok}"
            )
        if pair_ok:
            derived_passed += 1

        if c.kv_format:
            c_kv_info, eff_c_tail = _validate_case_kv_and_tail(
                c.kv_format, c.kv_tail_tokens, model_id=canonical_model, probe_index=c.probe_index
            )
            if c_kv_info != rec_kv_info or eff_c_tail != rec_kv_tail:
                raise ValueError(
                    f"#2334 recall probe {c.probe_index} case KV ({c_kv_info!r}, tail={eff_c_tail}) != "
                    f"verdict KV ({rec_kv_info!r}, tail={rec_kv_tail})"
                )
        elif release_mode:
            raise ValueError(f"#2334 release recall probe {c.probe_index} missing kv_format")

        if release_mode:
            if not c.model_id or normalize_launch_model(c.model_id) != canonical_model:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} model_id={c.model_id!r} != entry model {canonical_model!r}"
                )
            if c.case_origin.strip().lower() != recall.recall_origin or c.case_origin.strip().lower() != entry_origin:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} case_origin={c.case_origin!r} "
                    f"conflicts with recall_origin={recall.recall_origin!r} / entry_origin={entry_origin!r}"
                )
            if c.checkpoint_id != recall.checkpoint_id:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} checkpoint_id={c.checkpoint_id!r} != verdict {recall.checkpoint_id!r}"
                )
            if c.command_digest != recall.command_digest:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} command_digest={c.command_digest!r} != verdict {recall.command_digest!r}"
                )
            if type(c.fast_ready_context) is not int or c.fast_ready_context < 16:  # noqa: E721
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} invalid fast_ready_context={c.fast_ready_context!r}"
                )
            if type(c.repeatable_ready_context) is not int or c.repeatable_ready_context < 16:  # noqa: E721
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} invalid repeatable_ready_context={c.repeatable_ready_context!r}"
                )
            if sess_fast_ready is not None and c.fast_ready_context != sess_fast_ready:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} fast_ready_context={c.fast_ready_context} != "
                    f"session fast_recall ready_context={sess_fast_ready}"
                )
            if sess_rep_ready is not None and c.repeatable_ready_context != sess_rep_ready:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} repeatable_ready_context={c.repeatable_ready_context} != "
                    f"session repeatable_recall ready_context={sess_rep_ready}"
                )
            if not _HEX64_RE.fullmatch(c.sent_prompt_digest):
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} missing valid 64-hex sent_prompt_digest"
                )
            if c.sent_prompt_digest in seen_sent_digests:
                raise ValueError(f"duplicate sent_prompt_digest across #2334 cases on probe {c.probe_index}")
            seen_sent_digests.add(c.sent_prompt_digest)
            key_t = tuple(int(t) for t in c.key_tokens)
            qry_t = tuple(int(t) for t in c.query_tokens)
            if not key_t or not qry_t:
                raise ValueError(f"#2334 release recall probe {c.probe_index} missing key_tokens or query_tokens")
            _validate_recall_query_vs_key_and_answer(c.probe_index, key_t, exp_t, qry_t)
            tail_start = int(c.context_tokens * 0.90)
            max_pos = c.context_tokens - len(qry_t) - (len(key_t) + len(exp_t))
            if c.needle_position < tail_start or c.needle_position > max_pos:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} needle_position={c.needle_position} "
                    f"outside tail [{tail_start}..{max_pos}]"
                )
            if key_t in seen_keys:
                raise ValueError(f"duplicate key_tokens across #2334 cases on probe {c.probe_index}")
            seen_keys.add(key_t)
            if qry_t in seen_queries:
                raise ValueError(f"duplicate query_tokens across #2334 cases on probe {c.probe_index}")
            seen_queries.add(qry_t)
            if not c.fast_response_id or not c.repeatable_response_id:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} missing fast_response_id or repeatable_response_id"
                )
            if c.fast_response_id == c.repeatable_response_id:
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} fast_response_id == repeatable_response_id"
                )
            if not c.fast_response_id.startswith(f"{recall.recall_origin}:fast:") or not c.repeatable_response_id.startswith(
                f"{recall.recall_origin}:repeatable:"
            ):
                raise ValueError(
                    f"#2334 release recall probe {c.probe_index} response identities do not match origin {recall.recall_origin!r}"
                )
            if c.fast_response_id in seen_resp_ids or c.repeatable_response_id in seen_resp_ids:
                raise ValueError(f"replayed response identity across #2334 probes on probe {c.probe_index}")
            seen_resp_ids.add(c.fast_response_id)
            seen_resp_ids.add(c.repeatable_response_id)

            # Re-verify BOTH fast and repeatable dispatch/response records, token digests, and shared session_id/seq!
            _verify_recall_response_record(
                c.fast_response_record,
                expected_lane="fast",
                expected_origin=recall.recall_origin,
                expected_model_id=canonical_model,
                expected_topology_id=recall.topology_id,
                expected_kv_info=rec_kv_info,
                expected_kv_tail=rec_kv_tail,
                expected_checkpoint_id=recall.checkpoint_id,
                expected_command_digest=recall.command_digest,
                expected_probe_index=c.probe_index,
                expected_sent_prompt_digest=c.sent_prompt_digest,
                expected_ready_context=c.fast_ready_context,
                expected_prompt_tokens=c.context_tokens,
                actual_tokens=c.actual_tokens,
                claimed_response_id=c.fast_response_id,
                required=True,
                expected_session_id=recall.fast_session_id.strip(),
            )
            assert c.fast_response_record is not None
            if c.fast_response_record.request_seq in fast_seq_to_rid:
                raise ValueError(
                    f"#2334 release recall duplicate fast request_seq={c.fast_response_record.request_seq} on probe {c.probe_index}"
                )
            fast_seq_to_rid[c.fast_response_record.request_seq] = c.fast_response_id
            assert c.repeatable_tokens is not None
            _verify_recall_response_record(
                c.repeatable_response_record,
                expected_lane="repeatable",
                expected_origin=recall.recall_origin,
                expected_model_id=canonical_model,
                expected_topology_id=recall.topology_id,
                expected_kv_info=rec_kv_info,
                expected_kv_tail=rec_kv_tail,
                expected_checkpoint_id=recall.checkpoint_id,
                expected_command_digest=recall.command_digest,
                expected_probe_index=c.probe_index,
                expected_sent_prompt_digest=c.sent_prompt_digest,
                expected_ready_context=c.repeatable_ready_context,
                expected_prompt_tokens=c.context_tokens,
                actual_tokens=c.repeatable_tokens,
                claimed_response_id=c.repeatable_response_id,
                required=True,
                expected_session_id=recall.repeatable_session_id.strip(),
            )
            assert c.repeatable_response_record is not None
            if c.repeatable_response_record.request_seq in rep_seq_to_rid:
                raise ValueError(
                    f"#2334 release recall duplicate repeatable request_seq={c.repeatable_response_record.request_seq} on probe {c.probe_index}"
                )
            rep_seq_to_rid[c.repeatable_response_record.request_seq] = c.repeatable_response_id

            plan_entries.append((c.probe_index, c.context_tokens, c.needle_position, key_t, exp_t, qry_t, c.sent_prompt_digest))
            binding_entries.append(
                (
                    c.probe_index,
                    c.context_tokens,
                    c.needle_position,
                    key_t,
                    exp_t,
                    qry_t,
                    c.sent_prompt_digest,
                    tuple(int(t) for t in c.actual_tokens),
                    tuple(int(t) for t in c.repeatable_tokens),
                    c.fast_response_id,
                    c.repeatable_response_id,
                    c.fast_ready_context,
                    c.repeatable_ready_context,
                )
            )
        else:
            if c.fast_response_record is not None or c.fast_response_id:
                _verify_recall_response_record(
                    c.fast_response_record,
                    expected_lane="fast",
                    expected_origin=c.case_origin or recall.recall_origin,
                    expected_model_id=canonical_model,
                    expected_topology_id=recall.topology_id,
                    expected_kv_info=rec_kv_info,
                    expected_kv_tail=rec_kv_tail,
                    expected_checkpoint_id=c.checkpoint_id or recall.checkpoint_id,
                    expected_command_digest=c.command_digest or recall.command_digest,
                    expected_probe_index=c.probe_index,
                    expected_sent_prompt_digest=c.sent_prompt_digest,
                    expected_ready_context=c.fast_ready_context,
                    expected_prompt_tokens=c.context_tokens,
                    actual_tokens=c.actual_tokens,
                    claimed_response_id=c.fast_response_id,
                    required=False,
                )
            if c.repeatable_response_record is not None or c.repeatable_response_id:
                if c.repeatable_tokens is None:
                    raise ValueError(
                        f"#2334 recall probe {c.probe_index} has repeatable_response_id/record without repeatable_tokens"
                    )
                _verify_recall_response_record(
                    c.repeatable_response_record,
                    expected_lane="repeatable",
                    expected_origin=c.case_origin or recall.recall_origin,
                    expected_model_id=canonical_model,
                    expected_topology_id=recall.topology_id,
                    expected_kv_info=rec_kv_info,
                    expected_kv_tail=rec_kv_tail,
                    expected_checkpoint_id=c.checkpoint_id or recall.checkpoint_id,
                    expected_command_digest=c.command_digest or recall.command_digest,
                    expected_probe_index=c.probe_index,
                    expected_sent_prompt_digest=c.sent_prompt_digest,
                    expected_ready_context=c.repeatable_ready_context,
                    expected_prompt_tokens=c.context_tokens,
                    actual_tokens=c.repeatable_tokens,
                    claimed_response_id=c.repeatable_response_id,
                    required=False,
                )

    derived_ratio = (derived_passed / float(derived_total)) if derived_total > 0 else 0.0
    if recall.passed_probes != derived_passed:
        raise ValueError(
            f"#2334 recall tampered passed_probes={recall.passed_probes} != derived {derived_passed}"
        )
    if not math.isclose(float(recall.recall_ratio), derived_ratio, rel_tol=0.0, abs_tol=1e-4):
        raise ValueError(
            f"#2334 recall tampered recall_ratio={recall.recall_ratio} != derived {derived_ratio:.4f}"
        )
    expected_probe_count = DEFAULT_RECALL_2334_PROBES if release_mode else derived_total
    derived_ok = (derived_total > 0) and (derived_total == expected_probe_count) and (derived_passed == derived_total)
    if recall.passed != derived_ok:
        raise ValueError(
            f"#2334 recall tampered summary passed={recall.passed} != derived {derived_ok} "
            f"({derived_passed}/{derived_total})"
        )

    if release_mode:
        if not topology.supports_recall_2334:
            raise ValueError(
                f"topology {topology.topology_id!r} does not support #2334 468K release recall "
                "(supports_recall_2334=False)"
            )
        if recall.context_tokens < DEFAULT_RECALL_2334_CONTEXT:
            raise ValueError(
                f"#2334 release recall requires context_tokens >= {DEFAULT_RECALL_2334_CONTEXT}, "
                f"got {recall.context_tokens}"
            )
        if not recall.release_validated or not recall.plan_validated or not _HEX64_RE.fullmatch(recall.plan_digest):
            raise ValueError(
                "#2334 release recall verdict lacks validated release plan provenance "
                f"(release_validated={recall.release_validated}, plan_validated={recall.plan_validated}, "
                f"plan_digest_valid={bool(_HEX64_RE.fullmatch(recall.plan_digest))})"
            )
        if derived_total != DEFAULT_RECALL_2334_PROBES:
            raise ValueError(
                f"#2334 release recall requires strictly {DEFAULT_RECALL_2334_PROBES} cases, got {derived_total}"
            )
        if not recall.model_id or normalize_launch_model(recall.model_id) != canonical_model:
            raise ValueError(
                f"#2334 release recall verdict missing or mismatched model_id ({recall.model_id!r} != {canonical_model!r})"
            )
        # Re-verify FULL plan_digest including KV/tail/checkpoint/command!
        recomputed_plan_digest = _compute_recall_plan_digest(
            model_id=canonical_model,
            topology_id=recall.topology_id,
            context_tokens=recall.context_tokens,
            release_evidence=True,
            recall_origin=recall.recall_origin,
            entries=plan_entries,
            kv_format=rec_kv_info,
            kv_tail_tokens=rec_kv_tail,
            checkpoint_id=recall.checkpoint_id,
            command_digest=recall.command_digest,
        )
        if recall.plan_digest != recomputed_plan_digest:
            raise ValueError(
                "#2334 release recall plan_digest does not match recomputed frozen plan binding "
                "(cases were reused under another plan/KV/checkpoint/command or plan_digest was forged)"
            )
        expected_seqs = list(range(derived_total))
        if sorted(fast_seq_to_rid.keys()) != expected_seqs:
            raise ValueError(
                f"#2334 release recall fast lane request_seq set {sorted(fast_seq_to_rid.keys())} != contiguous {expected_seqs}"
            )
        if sorted(rep_seq_to_rid.keys()) != expected_seqs:
            raise ValueError(
                f"#2334 release recall repeatable lane request_seq set {sorted(rep_seq_to_rid.keys())} != contiguous {expected_seqs}"
            )
        derived_fast_order = tuple(fast_seq_to_rid[i] for i in expected_seqs)
        derived_rep_order = tuple(rep_seq_to_rid[i] for i in expected_seqs)
        if tuple(recall.fast_ordered_response_ids) != derived_fast_order:
            raise ValueError(
                "#2334 release recall fast_ordered_response_ids does not match single-session request_seq order"
            )
        if tuple(recall.repeatable_ordered_response_ids) != derived_rep_order:
            raise ValueError(
                "#2334 release recall repeatable_ordered_response_ids does not match single-session request_seq order"
            )
        if sess_fast_order is not None and sess_fast_order != derived_fast_order:
            raise ValueError(
                "#2334 release recall fast_ordered_response_ids conflicts with fast_recall backing session ordered_response_ids"
            )
        if sess_rep_order is not None and sess_rep_order != derived_rep_order:
            raise ValueError(
                "#2334 release recall repeatable_ordered_response_ids conflicts with repeatable_recall backing session ordered_response_ids"
            )
        # Re-verify FULL cases_binding_digest including KV/tail, checkpoint, command, READY, single-session IDs, and ordered response IDs!
        recomputed_binding = _compute_recall_cases_binding_digest(
            plan_digest=recomputed_plan_digest,
            model_id=canonical_model,
            topology_id=recall.topology_id,
            context_tokens=recall.context_tokens,
            recall_origin=recall.recall_origin,
            entries=binding_entries,
            kv_format=rec_kv_info,
            kv_tail_tokens=rec_kv_tail,
            checkpoint_id=recall.checkpoint_id,
            command_digest=recall.command_digest,
            fast_session_id=recall.fast_session_id.strip(),
            repeatable_session_id=recall.repeatable_session_id.strip(),
            fast_ordered_response_ids=derived_fast_order,
            repeatable_ordered_response_ids=derived_rep_order,
        )
        if recall.cases_binding_digest != recomputed_binding:
            raise ValueError(
                "#2334 release recall cases_binding_digest does not match cases provenance "
                "(verdict cases were altered or not produced by freeze_recall_2334_plan)"
            )

    return derived_ok


def _validate_topology_and_ceiling_finiteness(topology: TopologySpec, ceiling: HardwareCeiling) -> None:
    """Validate ALL exported numerical fields & typed booleans on topology and ceiling (P1-03, P0-07)."""
    if not isinstance(topology.supports_recall_2334, bool) or not isinstance(topology.heterogeneous, bool):
        raise ValueError("topology boolean flags supports_recall_2334 and heterogeneous must be bool")
    if not isinstance(ceiling.measured_calibration_available, bool):
        raise ValueError(
            f"ceiling.measured_calibration_available must be a bool, got {ceiling.measured_calibration_available!r}"
        )
    if not topology.devices:
        raise ValueError("topology must define at least one device")
    if not _valid_positive_finite(topology.comm_efficiency):
        raise ValueError(f"topology comm_efficiency must be finite and > 0, got {topology.comm_efficiency!r}")
    for dev in topology.devices:
        for d_label, d_val in (
            ("vram_gb", dev.vram_gb),
            ("vram_bw_gbps", dev.vram_bw_gbps),
            ("fp16_tflops", dev.fp16_tflops),
            ("pcie_bw_gbps", dev.pcie_bw_gbps),
        ):
            if not _valid_positive_finite(d_val):
                raise ValueError(f"device {dev.name!r} {d_label} must be finite and > 0, got {d_val!r}")
        if (
            isinstance(dev.measured_d2d_bw_gbps, bool)
            or not isinstance(dev.measured_d2d_bw_gbps, (int, float))
            or not math.isfinite(float(dev.measured_d2d_bw_gbps))
            or float(dev.measured_d2d_bw_gbps) < 0.0
        ):
            raise ValueError(f"device {dev.name!r} invalid measured_d2d_bw_gbps={dev.measured_d2d_bw_gbps!r}")
        lo_m, hi_m = dev.measured_d2d_bw_range_gbps
        if (
            isinstance(lo_m, bool)
            or isinstance(hi_m, bool)
            or not math.isfinite(float(lo_m))
            or not math.isfinite(float(hi_m))
            or float(lo_m) < 0.0
            or float(hi_m) < 0.0
            or float(lo_m) > float(hi_m)
        ):
            raise ValueError(f"device {dev.name!r} invalid measured_d2d_bw_range_gbps={dev.measured_d2d_bw_range_gbps!r}")

    for t_label, t_val in (
        ("topology.aggregate_vram_gb", topology.aggregate_vram_gb),
        ("topology.aggregate_bw_gbps", topology.aggregate_bw_gbps),
        ("topology.aggregate_fp16_tflops", topology.aggregate_fp16_tflops),
    ):
        if not _valid_positive_finite(t_val):
            raise ValueError(f"non-finite or non-positive summed aggregate {t_label}={t_val!r}")
    if topology.has_measured_calibration:
        if not _valid_positive_finite(topology.aggregate_measured_bw_gbps):
            raise ValueError(
                f"non-finite or non-positive summed aggregate topology.aggregate_measured_bw_gbps="
                f"{topology.aggregate_measured_bw_gbps!r}"
            )

    # Validate EVERY exported numeric field on HardwareCeiling for finiteness and valid bounds!
    for pos_label, pos_val in (
        ("p512_ceiling_tps", ceiling.p512_ceiling_tps),
        ("tg128_ceiling_tps", ceiling.tg128_ceiling_tps),
        ("effective_vram_bw_gbps", ceiling.effective_vram_bw_gbps),
        ("effective_fp16_tflops", ceiling.effective_fp16_tflops),
        ("active_params", ceiling.active_params),
    ):
        if not _valid_positive_finite(pos_val):
            kind = "ceiling divisors" if pos_label in ("p512_ceiling_tps", "tg128_ceiling_tps") else "ceiling"
            raise ValueError(f"{kind} ({pos_label}) must be finite and > 0, got {pos_val!r}")
    for int_pos_label, int_pos_val in (
        ("active_weight_bytes", ceiling.active_weight_bytes),
        ("prefill_prompt_tokens", ceiling.prefill_prompt_tokens),
        ("decode_prompt_tokens", ceiling.decode_prompt_tokens),
        ("decode_gen_tokens", ceiling.decode_gen_tokens),
    ):
        if type(int_pos_val) is not int or int_pos_val < 1:  # noqa: E721
            raise ValueError(f"ceiling {int_pos_label} must be a positive int, got {int_pos_val!r}")
    for nonneg_label, nonneg_val in (
        ("kv_read_bytes_per_tok", ceiling.kv_read_bytes_per_tok),
        ("prefill_kv_bytes_per_tok", ceiling.prefill_kv_bytes_per_tok),
        ("comm_overhead_us_per_tok", ceiling.comm_overhead_us_per_tok),
        ("spec_vram_bw_gbps", ceiling.spec_vram_bw_gbps),
        ("spec_p512_ceiling_tps", ceiling.spec_p512_ceiling_tps),
        ("spec_tg128_ceiling_tps", ceiling.spec_tg128_ceiling_tps),
        ("measured_vram_bw_gbps", ceiling.measured_vram_bw_gbps),
        ("measured_p512_ceiling_tps", ceiling.measured_p512_ceiling_tps),
        ("measured_tg128_ceiling_tps", ceiling.measured_tg128_ceiling_tps),
        ("informational_ring_decode_tps", ceiling.informational_ring_decode_tps),
        ("informational_tile64_prefill_tps", ceiling.informational_tile64_prefill_tps),
    ):
        if (
            isinstance(nonneg_val, bool)
            or not isinstance(nonneg_val, (int, float))
            or not math.isfinite(float(nonneg_val))
            or float(nonneg_val) < 0.0
        ):
            raise ValueError(f"ceiling {nonneg_label} must be finite and >= 0, got {nonneg_val!r}")


def _validate_ceiling_topology_calibration(
    topology: TopologySpec,
    ceiling: HardwareCeiling,
    *,
    release_mode: bool,
    ship_parity_ok: bool,
) -> Tuple[float, float]:
    """Cross-check HardwareCeiling calibration flags, bandwidth, and derived divisors from selected basis (P0-07).

    Returns (graded_p512_divisor, graded_tg128_divisor) derived strictly from the selected bw_basis
    and verified against topology specs, active_weight_bytes, KV bytes, and active_params.
    """
    if ceiling.bw_basis not in ("measured_calibration", "spec_sheet"):
        raise ValueError(f"invalid ceiling.bw_basis={ceiling.bw_basis!r}")
    topo_has_cal = topology.has_measured_calibration
    if ceiling.measured_calibration_available != topo_has_cal:
        raise ValueError(
            f"ceiling measured_calibration_available={ceiling.measured_calibration_available} conflicts with "
            f"graded topology {topology.topology_id!r} has_measured_calibration={topo_has_cal}"
        )

    exp_spec_bw = topology.aggregate_bw_gbps * float(topology.comm_efficiency)
    exp_tflops = topology.aggregate_fp16_tflops * float(topology.comm_efficiency)
    if ceiling.spec_vram_bw_gbps > 0.0 and not math.isclose(
        float(ceiling.spec_vram_bw_gbps), exp_spec_bw, rel_tol=1e-3, abs_tol=1e-3
    ):
        raise ValueError(
            f"ceiling spec_vram_bw_gbps={ceiling.spec_vram_bw_gbps} conflicts with graded topology "
            f"{topology.topology_id!r} expected {exp_spec_bw:.2f} GB/s"
        )
    if not math.isclose(float(ceiling.effective_fp16_tflops), exp_tflops, rel_tol=1e-3, abs_tol=1e-3):
        raise ValueError(
            f"ceiling effective_fp16_tflops={ceiling.effective_fp16_tflops} conflicts with graded topology "
            f"{topology.topology_id!r} expected {exp_tflops:.2f} TFLOP/s"
        )

    exp_meas_bw = (topology.aggregate_measured_bw_gbps * float(topology.comm_efficiency)) if topo_has_cal else 0.0
    if topo_has_cal:
        if ceiling.measured_vram_bw_gbps > 0.0 and not math.isclose(
            float(ceiling.measured_vram_bw_gbps), exp_meas_bw, rel_tol=1e-3, abs_tol=1e-3
        ):
            raise ValueError(
                f"ceiling measured_vram_bw_gbps={ceiling.measured_vram_bw_gbps} conflicts with graded topology "
                f"{topology.topology_id!r} expected {exp_meas_bw:.2f} GB/s"
            )
    else:
        if ceiling.measured_vram_bw_gbps > 0.0:
            raise ValueError(
                f"ceiling reports measured_vram_bw_gbps={ceiling.measured_vram_bw_gbps} > 0 for uncalibrated "
                f"topology {topology.topology_id!r} (has_measured_calibration=False)"
            )

    if ceiling.bw_basis == "measured_calibration":
        if not topo_has_cal or not ceiling.measured_calibration_available or ceiling.measured_vram_bw_gbps <= 0.0:
            raise ValueError(
                f"bw_basis='measured_calibration' conflicts with uncalibrated topology {topology.topology_id!r} "
                "(refusing to substitute spec-sheet bandwidth)"
            )
        selected_bw = exp_meas_bw
        if not math.isclose(float(ceiling.effective_vram_bw_gbps), selected_bw, rel_tol=1e-3, abs_tol=1e-3):
            raise ValueError(
                f"ceiling effective_vram_bw_gbps={ceiling.effective_vram_bw_gbps} does not match topology "
                f"measured bandwidth {selected_bw:.2f} GB/s"
            )
    else:
        selected_bw = exp_spec_bw
        if not math.isclose(float(ceiling.effective_vram_bw_gbps), selected_bw, rel_tol=1e-3, abs_tol=1e-3):
            raise ValueError(
                f"ceiling effective_vram_bw_gbps={ceiling.effective_vram_bw_gbps} does not match topology "
                f"spec bandwidth {selected_bw:.2f} GB/s"
            )
        if release_mode and not ship_parity_ok:
            raise ValueError(
                "release verdict requires bw_basis='measured_calibration' or verified independent workload-matched "
                "shipping parity >= 1.00; refusing to grade release on bw_basis='spec_sheet' alone"
            )

    # P0-07: Derive graded decode & prefill ceiling divisors directly from the selected basis!
    decode_bytes = float(ceiling.active_weight_bytes + ceiling.kv_read_bytes_per_tok)
    exact_prefill_bytes = (
        float(ceiling.active_weight_bytes) / float(ceiling.prefill_prompt_tokens)
    ) + float(ceiling.prefill_kv_bytes_per_tok)
    if not _valid_positive_finite(decode_bytes) or not _valid_positive_finite(exact_prefill_bytes):
        raise ValueError("derived decode/prefill byte divisors must be finite and > 0")

    derived_spec_tg128 = 1.0 / (decode_bytes / (exp_spec_bw * 1.0e9))
    derived_meas_tg128 = (1.0 / (decode_bytes / (exp_meas_bw * 1.0e9))) if topo_has_cal else 0.0
    derived_tg128_div = derived_meas_tg128 if ceiling.bw_basis == "measured_calibration" else derived_spec_tg128

    if ceiling.spec_tg128_ceiling_tps > 0.0 and not math.isclose(
        float(ceiling.spec_tg128_ceiling_tps), derived_spec_tg128, rel_tol=1e-3, abs_tol=1e-2
    ):
        raise ValueError(
            f"ceiling spec_tg128_ceiling_tps={ceiling.spec_tg128_ceiling_tps:.2f} conflicts with derived "
            f"spec decode divisor {derived_spec_tg128:.2f} tok/s"
        )
    if topo_has_cal and ceiling.measured_tg128_ceiling_tps > 0.0 and not math.isclose(
        float(ceiling.measured_tg128_ceiling_tps), derived_meas_tg128, rel_tol=1e-3, abs_tol=1e-2
    ):
        raise ValueError(
            f"ceiling measured_tg128_ceiling_tps={ceiling.measured_tg128_ceiling_tps:.2f} conflicts with derived "
            f"measured decode divisor {derived_meas_tg128:.2f} tok/s"
        )
    if not math.isclose(float(ceiling.tg128_ceiling_tps), derived_tg128_div, rel_tol=1e-3, abs_tol=1e-2):
        raise ValueError(
            f"ceiling tg128_ceiling_tps={ceiling.tg128_ceiling_tps:.2f} conflicts with selected basis "
            f"{ceiling.bw_basis!r} derived decode divisor {derived_tg128_div:.2f} tok/s"
        )

    spec_bw_prefill = (exp_spec_bw * 1.0e9) / exact_prefill_bytes
    meas_bw_prefill = ((exp_meas_bw * 1.0e9) / exact_prefill_bytes) if topo_has_cal else 0.0
    if not _valid_positive_finite(ceiling.active_params):
        raise ValueError(
            f"ceiling active_params must be finite and > 0 (zeroing active_params to bypass compute roofline is forbidden), "
            f"got {ceiling.active_params!r}"
        )
    compute_tps = (exp_tflops * 1.0e12) / (2.0 * float(ceiling.active_params))
    derived_spec_p512 = min(compute_tps, spec_bw_prefill)
    derived_meas_p512 = min(compute_tps, meas_bw_prefill) if topo_has_cal else 0.0
    derived_p512_div = derived_meas_p512 if ceiling.bw_basis == "measured_calibration" else derived_spec_p512
    if ceiling.spec_p512_ceiling_tps > 0.0 and not math.isclose(
        float(ceiling.spec_p512_ceiling_tps), derived_spec_p512, rel_tol=1e-3, abs_tol=1e-2
    ):
        raise ValueError(
            f"ceiling spec_p512_ceiling_tps={ceiling.spec_p512_ceiling_tps:.2f} conflicts with derived "
            f"spec prefill divisor {derived_spec_p512:.2f} tok/s"
        )
    if topo_has_cal and ceiling.measured_p512_ceiling_tps > 0.0 and not math.isclose(
        float(ceiling.measured_p512_ceiling_tps), derived_meas_p512, rel_tol=1e-3, abs_tol=1e-2
    ):
        raise ValueError(
            f"ceiling measured_p512_ceiling_tps={ceiling.measured_p512_ceiling_tps:.2f} conflicts with derived "
            f"measured prefill divisor {derived_meas_p512:.2f} tok/s"
        )
    if not math.isclose(float(ceiling.p512_ceiling_tps), derived_p512_div, rel_tol=1e-3, abs_tol=1e-2):
        raise ValueError(
            f"ceiling p512_ceiling_tps={ceiling.p512_ceiling_tps:.2f} conflicts with selected basis "
            f"{ceiling.bw_basis!r} derived prefill divisor {derived_p512_div:.2f} tok/s"
        )

    return derived_p512_div, derived_tg128_div


def _validate_disabled_recall_record(recall: Recall2334Verdict, *, context_label: str) -> None:
    """Validate disabled (enabled=False) recall records for strict bools, finiteness, and empty cases (P1-03)."""
    for bname, bval in (
        ("enabled", recall.enabled),
        ("passed", recall.passed),
        ("release_validated", recall.release_validated),
        ("plan_validated", recall.plan_validated),
    ):
        if not isinstance(bval, bool):
            raise ValueError(f"{context_label} recall.{bname} must be a bool, got {bval!r}")
    for iname, ival in (
        ("context_tokens", recall.context_tokens),
        ("passed_probes", recall.passed_probes),
        ("total_probes", recall.total_probes),
        ("required_spare_positions", recall.required_spare_positions),
        ("kv_tail_tokens", recall.kv_tail_tokens),
    ):
        if type(ival) is not int or ival < 0:  # noqa: E721
            raise ValueError(f"{context_label} recall.{iname} must be nonnegative int, got {ival!r}")
    if (
        isinstance(recall.recall_ratio, bool)
        or not isinstance(recall.recall_ratio, (int, float))
        or not math.isfinite(float(recall.recall_ratio))
        or float(recall.recall_ratio) < 0.0
        or float(recall.recall_ratio) > 1.0
    ):
        raise ValueError(f"{context_label} disabled recall_ratio invalid: {recall.recall_ratio!r}")
    if recall.cases:
        raise ValueError(f"{context_label} disabled recall verdict must not carry non-empty cases")
    _assert_all_numeric_values_finite(recall.to_dict(), f"{context_label}.recall_2334")


def _validate_entry_drafting_consistency(
    *,
    canonical: str,
    serve_cmd: Sequence[str],
    cmd_prefix_len: int,
    draft_enabled: bool,
    draft_mode: str,
    drafts_accepted: int,
    drafts_offered: int,
    draft_requested: Optional[str],
    draft_configured: Optional[str],
    draft_source_offers: Optional[Mapping[str, Any]],
) -> Tuple[str, str, Dict[str, int], List[str]]:
    """Shared drafting validation for BOTH evaluate_ceiling_entry and build_ceiling_report (P1-02, P1-03).

    Raises ValueError on structural tampering (contradictory draft_requested, non-integer/NaN/bool
    draft_source_offers) and returns (eff_draft_requested, eff_draft_configured, norm_source_offers, draft_failures).
    """
    inferred_req, explicit_req, req_mtp, selected_file_kind = _inspect_cmd_drafting(
        serve_cmd, prefix_len=cmd_prefix_len, model_id=canonical
    )
    if draft_requested is not None:
        if not isinstance(draft_requested, str) or draft_requested.strip().lower() != inferred_req:
            raise ValueError(
                f"draft_requested={draft_requested!r} contradicts serve_cmd inferred drafting {inferred_req!r}"
            )
    eff_draft_requested = inferred_req
    eff_draft_configured = draft_configured if draft_configured is not None else str(draft_mode)
    cfg_spec = eff_draft_configured.strip().lower()

    norm_source_offers: Dict[str, int] = {}
    if draft_source_offers is not None:
        if not isinstance(draft_source_offers, Mapping):
            raise ValueError(f"draft_source_offers must be a mapping, got {type(draft_source_offers).__name__}")
        for sk, sv in draft_source_offers.items():
            if type(sv) is not int or sv < 0:  # noqa: E721
                raise ValueError(f"invalid draft_source_offers[{sk!r}]={sv!r}: expected nonnegative integer")
            norm_source_offers[str(sk)] = int(sv)

    draft_failures: List[str] = []
    if cfg_spec and cfg_spec not in _KNOWN_INFO_SPECS:
        draft_failures.append(f"unknown configured drafting spec={eff_draft_configured!r}")

    cmd_drafting = _extract_cmd_flag_value(serve_cmd, ("--drafting",), prefix_len=cmd_prefix_len)
    has_dflash2 = _extract_cmd_flag_value(serve_cmd, ("--draft-model",), prefix_len=cmd_prefix_len) is not None
    if cmd_drafting == "off" and not has_dflash2:
        if draft_enabled or drafts_accepted > 0 or drafts_offered > 0:
            draft_failures.append(
                f"contradictory draft report: serve_cmd specifies --drafting off "
                f"but entry reported draft_enabled={draft_enabled}, accepted={drafts_accepted}, offered={drafts_offered}"
            )
    if explicit_req and drafts_offered == 0:
        draft_failures.append(
            f"explicit drafting requested ({eff_draft_requested}) but engine offered 0 draft tokens"
        )
    if explicit_req and cfg_spec in ("", "off", "none"):
        draft_failures.append(
            f"explicit drafting requested ({eff_draft_requested}) but startup drafting is configured as {eff_draft_configured!r}"
        )
    if req_mtp and cfg_spec in ("", "off", "none", "lookup"):
        draft_failures.append(
            f"--require-mtp requested but startup drafting is configured as {eff_draft_configured!r}"
        )
    if cfg_spec in ("", "off", "none") and drafts_offered > 0:
        draft_failures.append(
            f"contradictory draft report: startup drafting configured as {eff_draft_configured!r} "
            f"yet drafts_offered={drafts_offered}"
        )
    if eff_draft_requested == "on" and canonical in MODULE_BACKEND_MODELS and (
        cfg_spec == "lookup" or "+lookup" in cfg_spec
    ):
        draft_failures.append(
            f"--drafting on for module {canonical!r} forbids lookup spec={eff_draft_configured!r}"
        )

    if drafts_offered > 0:
        if "ds_offered" not in norm_source_offers or "lk_offered" not in norm_source_offers:
            draft_failures.append(
                f"incomplete draft source breakdown: drafts_offered={drafts_offered} requires both "
                f"'ds_offered' and 'lk_offered' in draft_source_offers (got {sorted(norm_source_offers.keys())})"
            )
        elif norm_source_offers["ds_offered"] + norm_source_offers["lk_offered"] != drafts_offered:
            draft_failures.append(
                f"inconsistent draft source breakdown: ds_offered({norm_source_offers['ds_offered']}) + "
                f"lk_offered({norm_source_offers['lk_offered']}) != drafts_offered({drafts_offered})"
            )
        else:
            ds_off = norm_source_offers["ds_offered"]
            lk_off = norm_source_offers["lk_offered"]
            if cfg_spec in ("mtp", "dspark", "dfly2", "dflash2") and lk_off > 0:
                draft_failures.append(
                    f"contradictory draft offers: configured spec={eff_draft_configured!r} (no lookup) "
                    f"yet lk_offered={lk_off}"
                )
            if cfg_spec == "lookup" and ds_off > 0:
                draft_failures.append(
                    f"contradictory draft offers: configured spec='lookup' yet ds_offered={ds_off}"
                )
            if explicit_req:
                if req_mtp and ds_off <= 0:
                    draft_failures.append(
                        f"--require-mtp requested but MTP/trained drafter contributed 0 offers "
                        f"(ds_offered=0, lk_offered={lk_off})"
                    )
                if eff_draft_requested == "on":
                    if canonical in MODULE_BACKEND_MODELS and (
                        cfg_spec == "lookup" or "+lookup" in cfg_spec or lk_off > 0 or ds_off <= 0
                    ):
                        draft_failures.append(
                            f"--drafting on for module {canonical!r} requires MTP/trained drafter without lookup "
                            f"(got spec={eff_draft_configured!r}, ds_offered={ds_off}, lk_offered={lk_off})"
                        )
                elif eff_draft_requested in (
                    "mtp",
                    "dspark",
                    "dfly2",
                    "dflash2",
                    "mtp+lookup",
                    "dspark+lookup",
                    "dfly2+lookup",
                    "dflash2+lookup",
                ):
                    if ds_off <= 0:
                        draft_failures.append(
                            f"explicit trained drafter requested ({eff_draft_requested}) but trained drafter "
                            f"contributed 0 offers (ds_offered=0, lk_offered={lk_off})"
                        )
                    if selected_file_kind in ("dspark", "dfly2") and cfg_spec not in ("", "off", "none", "lookup"):
                        spec_base = cfg_spec.split("+", 1)[0]
                        if spec_base not in (selected_file_kind, "mtp"):
                            draft_failures.append(
                                f"configured spec={eff_draft_configured!r} conflicts with selected drafter {selected_file_kind!r}"
                            )
                elif eff_draft_requested == "lookup":
                    if lk_off <= 0:
                        draft_failures.append(
                            f"explicit lookup drafting requested but lookup contributed 0 offers "
                            f"(lk_offered=0, ds_offered={ds_off})"
                        )

    return eff_draft_requested, eff_draft_configured, norm_source_offers, draft_failures


def evaluate_ceiling_entry(
    model: str,
    topology: TopologySpec,
    serve_cmd: Sequence[str],
    *,
    delivered_p512_tps: float,
    delivered_tg128_tps: float,
    ceiling: HardwareCeiling,
    repeatable_parity: RepeatableParityVerdict,
    target_ceiling_pct: float = DEFAULT_CEILING_TARGET_PCT,
    draft_enabled: bool = False,
    draft_mode: str = "off",
    drafts_accepted: int = 0,
    drafts_offered: int = 0,
    draft_requested: Optional[str] = None,
    draft_configured: Optional[str] = None,
    draft_source_offers: Optional[Mapping[str, int]] = None,
    end_token_policy: Optional[str] = None,
    vram_verified: bool = True,
    vram_source: str = "dry_run",
    entry_origin: Optional[str] = None,
    variant_verified: bool = True,
    variant_source: str = "info_metadata",
    session_hardware_verification: Optional[Mapping[str, Any]] = None,
    recall_2334: Optional[Recall2334Verdict] = None,
    enforce_ceiling: bool = True,
    smoke_mode: bool = False,
    release_evidence: Optional[bool] = None,
    cmd_prefix_len: int = 1,
    shipping_parity_verified: bool = False,
    shipping_parity_ratio: Optional[float] = None,
    shipping_parity_evidence: Optional[ShippingParityEvidence | Mapping[str, Any]] = None,
) -> CeilingBenchEntry:
    """Evaluate one (model, topology) entry against ceiling, parity, drafting, capacity, identity, and #2334 gates.

    - Prevents live release callers from passing release_evidence=False (P0-01).
    - Re-verifies full #2334 recall plan binding & derives pass/fail from paired outputs (P0-01).
    - Runs shared resolved context capacity validation for BOTH speed and recall workloads, applying
      engine default context cap (<= 32,768) when --max-context is omitted (P0-02).
    - Cross-checks measured ceiling against the graded topology's own calibration flags and requires
      independent workload-matched shipping measurements for shipping-parity alternative verdicts,
      letting >= 1.0x shipping parity satisfy the cutover rule even below 80% of ceiling (P0-07).
    - Rejects unverified hardware/variant identity in passing live release reports (P0-08).
    - Enforces typed booleans, matching effective_kv, and full finiteness on backing sessions & ceilings (P1-03).
    - Validates --drafting on / --require-mtp against configured startup drafting & offers (P1-02).
    """
    for b_name, b_val in (
        ("draft_enabled", draft_enabled),
        ("vram_verified", vram_verified),
        ("variant_verified", variant_verified),
        ("enforce_ceiling", enforce_ceiling),
        ("smoke_mode", smoke_mode),
        ("shipping_parity_verified", shipping_parity_verified),
    ):
        if not isinstance(b_val, bool):
            raise ValueError(f"{b_name} must be a bool, got {b_val!r}")
    if release_evidence is not None and not isinstance(release_evidence, bool):
        raise ValueError(f"release_evidence must be a bool or None, got {release_evidence!r}")

    canonical = normalize_launch_model(model)
    validate_maya_core_serve_cmd(serve_cmd, prefix_len=cmd_prefix_len)

    # Validate explicit entry origin vs vram_source (prevents dry_run entries passing live aggregation).
    if entry_origin is None:
        if vram_source == "dry_run":
            eff_origin = "dry_run"
        elif smoke_mode:
            eff_origin = "live_smoke"
        else:
            eff_origin = "live"
    else:
        eff_origin = str(entry_origin).strip().lower()
    if eff_origin not in ("dry_run", "live", "live_smoke"):
        raise ValueError(f"invalid entry_origin {entry_origin!r}; expected 'dry_run', 'live', or 'live_smoke'")
    if eff_origin in ("live", "live_smoke") and vram_source == "dry_run":
        raise ValueError(f"entry_origin={eff_origin!r} cannot use vram_source='dry_run'")
    if eff_origin == "dry_run" and vram_source != "dry_run":
        raise ValueError(f"entry_origin='dry_run' requires vram_source='dry_run', got {vram_source!r}")

    # P0-01: Prevent live release callers from bypassing release validation via release_evidence=False!
    if eff_origin == "live":
        if smoke_mode:
            raise ValueError("entry_origin='live' cannot set smoke_mode=True (use entry_origin='live_smoke')")
        if release_evidence is False:
            raise ValueError("entry_origin='live' forbids release_evidence=False (live release validation is mandatory)")
        if not enforce_ceiling:
            raise ValueError("entry_origin='live' forbids enforce_ceiling=False (use entry_origin='live_smoke')")
        eff_release = True
    else:
        eff_release = (enforce_ceiling and not smoke_mode) if release_evidence is None else release_evidence

    target_pct = _validate_target_ceiling_pct(target_ceiling_pct, release_evidence=eff_release)

    if ceiling is None:
        raise ValueError("ceiling must not be None")
    if normalize_launch_model(ceiling.model_id) != canonical:
        raise ValueError(
            f"cross-record model mismatch: entry model={canonical!r} != ceiling.model_id={ceiling.model_id!r}"
        )
    if ceiling.topology_id != topology.topology_id:
        raise ValueError(
            f"cross-record topology mismatch: entry topology={topology.topology_id!r} != "
            f"ceiling.topology_id={ceiling.topology_id!r}"
        )

    # Validate ALL exported numerical fields and typed booleans on topology and ceiling (P1-03).
    _validate_topology_and_ceiling_finiteness(topology, ceiling)

    # P0-07: Validate independent workload-matched shipping parity evidence (no bare bool/scalar bypass!).
    ship_ev = _coerce_shipping_parity_evidence(shipping_parity_evidence)
    ship_parity_ok, eff_ship_ratio, p512_ship_ratio, tg128_ship_ratio = _validate_shipping_parity_evidence(
        ship_ev,
        shipping_parity_verified=shipping_parity_verified,
        shipping_parity_ratio=shipping_parity_ratio,
        canonical_model=canonical,
        topology=topology,
        ceiling=ceiling,
        serve_cmd=serve_cmd,
        entry_origin=eff_origin,
        delivered_p512_tps=delivered_p512_tps,
        delivered_tg128_tps=delivered_tg128_tps,
        cmd_prefix_len=cmd_prefix_len,
        session_hardware_verification=session_hardware_verification,
    )

    # P0-07: Cross-check measured ceiling against graded topology's own calibration flags & derived basis divisors!
    graded_p512_div, graded_tg128_div = _validate_ceiling_topology_calibration(
        topology,
        ceiling,
        release_mode=eff_release,
        ship_parity_ok=ship_parity_ok,
    )

    # P1-03: Compare resolved effective KV ALWAYS (including omitted implicit f16 / repeatable module f32)
    # separating INFO KV label from physical storage, plus native tail suffixes and ceiling storage reconciliation.
    cmd_eff_kv, cmd_kv_explicit = _resolve_cmd_effective_kv(serve_cmd, prefix_len=cmd_prefix_len)
    cmd_rep = _cmd_has_flag(serve_cmd, "--repeatable", prefix_len=cmd_prefix_len)
    cmd_kv_for_resolve = cmd_eff_kv if cmd_kv_explicit else ("" if canonical in MODULE_BACKEND_MODELS else "f16")
    cmd_kv_info = effective_kv_info_format(cmd_kv_for_resolve, model_id=canonical, repeatable=cmd_rep)
    ceil_kv_info = effective_kv_info_format(ceiling.kv_format, model_id=canonical, repeatable=cmd_rep)
    if cmd_kv_info != ceil_kv_info:
        raise ValueError(
            f"cross-record KV mismatch: serve_cmd resolved KV {cmd_eff_kv!r} (INFO {cmd_kv_info!r}) != "
            f"ceiling.kv_format {ceiling.kv_format!r} (INFO {ceil_kv_info!r})"
        )
    exp_ceil_storage = effective_kv_storage_format(ceiling.kv_format, model_id=canonical, repeatable=False)
    if ceiling.effective_kv_storage and ceiling.effective_kv_storage.strip().lower() != exp_ceil_storage:
        raise ValueError(
            f"ceiling effective_kv_storage={ceiling.effective_kv_storage!r} conflicts with kv_format={ceiling.kv_format!r} "
            f"(expected {exp_ceil_storage!r})"
        )
    exp_ceil_info_fast = effective_kv_info_format(ceiling.kv_format, model_id=canonical, repeatable=False)
    if ceiling.info_kv_label and ceiling.info_kv_label.strip().lower() != exp_ceil_info_fast:
        raise ValueError(
            f"ceiling info_kv_label={ceiling.info_kv_label!r} conflicts with kv_format={ceiling.kv_format!r} "
            f"(expected {exp_ceil_info_fast!r})"
        )
    if canonical not in MODULE_BACKEND_MODELS:
        cmd_tail = _parse_kv_tail_tokens(cmd_eff_kv, model_id=canonical)
        ceil_tail = _parse_kv_tail_tokens(ceiling.kv_format, model_id=canonical)
        if cmd_tail != ceil_tail:
            raise ValueError(
                f"cross-record KV tail mismatch: serve_cmd tail={cmd_tail} ({cmd_eff_kv!r}) != "
                f"ceiling tail={ceil_tail} ({ceiling.kv_format!r})"
            )
    # P0-08: Reject plain CPU commands (omitting both --backend and --gpus) against GPU topologies even in dry_run!
    entry_cmd_backend, entry_cmd_gpus = _resolve_cmd_backend_and_gpus(serve_cmd, prefix_len=cmd_prefix_len)
    if entry_cmd_backend == "cpu" and topology.gpu_count > 0:
        raise ValueError(
            f"serve_cmd resolved backend 'cpu' conflicts with GPU topology {topology.topology_id!r}"
        )
    if not _backend_compatible_with_topology(entry_cmd_backend, topology):
        raise ValueError(
            f"serve_cmd resolved backend {entry_cmd_backend!r} is incompatible with topology {topology.topology_id!r}"
        )
    if len(entry_cmd_gpus) != topology.gpu_count:
        raise ValueError(
            f"serve_cmd resolved --gpus {list(entry_cmd_gpus)} count != topology {topology.topology_id!r} gpu_count={topology.gpu_count}"
        )

    # P1-03: Validate ALL exported parity fields (expected_tokens, matched_tokens, total_tokens, first_mismatch_index, exact, status)!
    _validate_repeatable_parity_verdict(repeatable_parity)
    # P0-06: bind ceiling, delivered, and repeatable_parity to ONE checked workload!
    if repeatable_parity.expected_tokens != ceiling.decode_gen_tokens:
        raise ValueError(
            f"workload mismatch: repeatable_parity.expected_tokens={repeatable_parity.expected_tokens} != "
            f"ceiling.decode_gen_tokens={ceiling.decode_gen_tokens}"
        )
    if not smoke_mode:
        if not ceiling.is_standard_lengths or repeatable_parity.expected_tokens != DEFAULT_REPEATABLE_TOKENS:
            raise ValueError(
                f"non-smoke entry requires standard 512/128/128 workload and {DEFAULT_REPEATABLE_TOKENS}-token parity, "
                f"got ({ceiling.prefill_prompt_tokens}/{ceiling.decode_prompt_tokens}/{ceiling.decode_gen_tokens}, "
                f"parity_expected={repeatable_parity.expected_tokens})"
            )

    if (
        type(drafts_accepted) is not int  # noqa: E721
        or type(drafts_offered) is not int  # noqa: E721
        or drafts_accepted < 0
        or drafts_offered < 0
        or drafts_accepted > drafts_offered
    ):
        raise ValueError(
            f"invalid draft counts: accepted={drafts_accepted!r}, offered={drafts_offered!r}"
        )

    eff_recall = recall_2334 or not_run_recall_2334(
        topology_id=topology.topology_id,
        kv_format=ceiling.kv_format,
        model_id=canonical,
    )
    derived_recall_ok = True
    if eff_recall.enabled:
        derived_recall_ok = _validate_release_recall_provenance(
            eff_recall,
            canonical_model=canonical,
            topology=topology,
            entry_origin=eff_origin,
            release_mode=eff_release,
            ceiling=ceiling,
            serve_cmd=serve_cmd,
            cmd_prefix_len=cmd_prefix_len,
            session_hardware_verification=session_hardware_verification,
        )
    else:
        _validate_disabled_recall_record(eff_recall, context_label=f"entry({canonical},{topology.topology_id})")

    # P1-03 + P0-08 + P0-02: Require valid session hardware backing for live and live_smoke origins!
    if eff_origin in ("live", "live_smoke"):
        _validate_session_hardware_backing(
            session_hardware_verification or {},
            canonical_model=canonical,
            topology=topology,
            ceiling=ceiling,
            serve_cmd=serve_cmd,
            entry_origin=eff_origin,
            vram_verified=vram_verified,
            variant_verified=variant_verified,
            recall_enabled=eff_recall.enabled,
            require_verified_identity=False,
            cmd_prefix_len=cmd_prefix_len,
            entry_vram_source=vram_source,
            entry_variant_source=variant_source,
        )

    failures: List[str] = []

    # P0-02: Shared resolved capacity validation across BOTH speed AND recall workloads!
    cap_failures = _validate_workload_context_capacity(
        serve_cmd=serve_cmd,
        ceiling=ceiling,
        recall=eff_recall,
        session_hardware_verification=session_hardware_verification,
        entry_origin=eff_origin,
        cmd_prefix_len=cmd_prefix_len,
    )
    failures.extend(cap_failures)

    # P0-08: Never allow an unverified or non-allowlisted identity outcome in a passing live release entry!
    if eff_origin == "live" and eff_release:
        if not vram_verified or str(vram_source).strip().lower() not in _VERIFIED_VRAM_SOURCES:
            failures.append(
                f"unverified hardware/VRAM identity (vram_verified={vram_verified}, vram_source={vram_source!r}) "
                "is forbidden in live release reports"
            )
        if not variant_verified or str(variant_source).strip().lower() not in _VERIFIED_VARIANT_SOURCES:
            failures.append(
                f"unverified model variant identity (variant_verified={variant_verified}, variant_source={variant_source!r}) "
                "is forbidden in live release reports"
            )

    pf_lbl = ceiling.prefill_label
    dc_lbl = ceiling.decode_label
    p512_valid = _valid_positive_finite(delivered_p512_tps)
    tg128_valid = _valid_positive_finite(delivered_tg128_tps)
    if not p512_valid:
        failures.append(f"non-positive or non-finite delivered {pf_lbl}_tps")
    if not tg128_valid:
        failures.append(f"non-positive or non-finite delivered {dc_lbl}_tps")

    p512_val = float(delivered_p512_tps) if p512_valid else 0.0
    tg128_val = float(delivered_tg128_tps) if tg128_valid else 0.0

    raw_p512_pct = (p512_val / graded_p512_div) * 100.0 if p512_valid else 0.0
    raw_tg128_pct = (tg128_val / graded_tg128_div) * 100.0 if tg128_valid else 0.0
    if not math.isfinite(raw_p512_pct):
        failures.append(f"non-finite {pf_lbl} ceiling percentage")
        p512_pct = 0.0
    else:
        p512_pct = raw_p512_pct
    if not math.isfinite(raw_tg128_pct):
        failures.append(f"non-finite {dc_lbl} ceiling percentage")
        tg128_pct = 0.0
    else:
        tg128_pct = raw_tg128_pct

    # Cutover throughput rule (CUTOVER_PARITY_RECORDS.md:29,35):
    #   >= target_pct (80%) of measured hardware ceiling OR >= 1.0x independent workload-matched shipping tok/s.
    if enforce_ceiling and not smoke_mode:
        p512_ceil_ok = (ceiling.bw_basis == "measured_calibration") and (p512_pct >= target_pct)
        tg128_ceil_ok = (ceiling.bw_basis == "measured_calibration") and (tg128_pct >= target_pct)
        p512_ship_ok = bool(ship_parity_ok and p512_ship_ratio is not None and p512_ship_ratio >= 1.0)
        tg128_ship_ok = bool(ship_parity_ok and tg128_ship_ratio is not None and tg128_ship_ratio >= 1.0)
        if not (p512_ceil_ok or p512_ship_ok):
            failures.append(
                f"{pf_lbl} ceiling {p512_pct:.2f}% < {target_pct:.2f}% target "
                f"({p512_val:.2f} vs {graded_p512_div:.2f} tok/s)"
            )
        if not (tg128_ceil_ok or tg128_ship_ok):
            failures.append(
                f"{dc_lbl} ceiling {tg128_pct:.2f}% < {target_pct:.2f}% target "
                f"({tg128_val:.2f} vs {graded_tg128_div:.2f} tok/s)"
            )

    if not repeatable_parity.exact:
        failures.append(f"repeatable parity failed: {repeatable_parity.status}")

    # Track requested, configured, and observed drafting states separately and validate --drafting on / --require-mtp (P1-02).
    eff_draft_requested, eff_draft_configured, norm_source_offers, draft_failures = _validate_entry_drafting_consistency(
        canonical=canonical,
        serve_cmd=serve_cmd,
        cmd_prefix_len=cmd_prefix_len,
        draft_enabled=draft_enabled,
        draft_mode=str(draft_mode),
        drafts_accepted=int(drafts_accepted),
        drafts_offered=int(drafts_offered),
        draft_requested=draft_requested,
        draft_configured=draft_configured,
        draft_source_offers=draft_source_offers,
    )
    eff_draft_observed = drafts_offered > 0
    failures.extend(draft_failures)

    if eff_recall.enabled:
        if eff_release:
            if eff_recall.total_probes != DEFAULT_RECALL_2334_PROBES:
                failures.append(
                    f"#2334 release recall requires strictly {DEFAULT_RECALL_2334_PROBES} probes, "
                    f"got {eff_recall.total_probes}"
                )
            if eff_recall.cases and any(c.repeatable_tokens is None for c in eff_recall.cases):
                failures.append(
                    "#2334 release recall requires both fast and repeatable outputs on every probe"
                )
        if not derived_recall_ok:
            failures.append(f"#2334 recall failed: {eff_recall.verdict}")

    acc_rate = (drafts_accepted / float(drafts_offered)) if (drafts_offered > 0) else None
    eff_end_policy = (
        end_token_policy
        if end_token_policy is not None
        else _infer_end_token_policy(serve_cmd, prefix_len=cmd_prefix_len)
    )

    return CeilingBenchEntry(
        model=canonical,
        topology=topology,
        serve_cmd=tuple(serve_cmd),
        delivered_p512_tps=p512_val,
        delivered_tg128_tps=tg128_val,
        ceiling=ceiling,
        p512_ceiling_pct=p512_pct,
        tg128_ceiling_pct=tg128_pct,
        target_ceiling_pct=target_pct,
        draft_enabled=draft_enabled,
        draft_mode=str(draft_mode),
        drafts_accepted=int(drafts_accepted),
        drafts_offered=int(drafts_offered),
        draft_acceptance_rate=acc_rate,
        repeatable_parity=repeatable_parity,
        recall_2334=eff_recall,
        smoke_mode=smoke_mode,
        passed=(len(failures) == 0),
        failures=tuple(failures),
        draft_requested=eff_draft_requested,
        draft_configured=eff_draft_configured,
        draft_observed=eff_draft_observed,
        end_token_policy=eff_end_policy,
        vram_verified=vram_verified,
        vram_source=str(vram_source),
        entry_origin=eff_origin,
        variant_verified=variant_verified,
        variant_source=str(variant_source),
        session_hardware_verification=dict(session_hardware_verification) if session_hardware_verification else {},
        draft_source_offers=norm_source_offers,
        shipping_parity_verified=ship_parity_ok,
        shipping_parity_ratio=eff_ship_ratio,
        shipping_parity_evidence=ship_ev,
        cmd_prefix_len=int(cmd_prefix_len),
    )


def build_ceiling_report(
    entries: Sequence[CeilingBenchEntry],
    *,
    mode: str = "dry_run",
    target_ceiling_pct: float = DEFAULT_CEILING_TARGET_PCT,
    require_all_models: bool = False,
    required_models: Optional[Sequence[str]] = None,
) -> CeilingBenchReport:
    """Aggregate CeilingBenchEntry verdicts with FULL re-verification of plan, capacity, calibration, and identity.

    - Re-verifies full #2334 recall plan binding & derives pass/fail from paired outputs (P0-01).
    - Runs shared resolved context capacity validation for BOTH speed and recall workloads (P0-02).
    - Cross-checks measured ceiling against graded topology's own calibration flags and re-verifies
      independent workload-matched shipping parity evidence (P0-07).
    - Rejects unverified hardware/variant identity in passing live release reports (P0-08).
    - Enforces typed booleans, matching effective_kv, and full finiteness on backing sessions & ceilings (P1-03).
    """
    eff_mode = (mode or "").strip().lower()
    if eff_mode not in ("dry_run", "live", "live_smoke"):
        raise ValueError(f"invalid report mode {mode!r}; expected 'dry_run', 'live', or 'live_smoke'")
    is_smoke = eff_mode == "live_smoke"
    is_release = not is_smoke
    target_pct = _validate_target_ceiling_pct(target_ceiling_pct, release_evidence=is_release)
    items = tuple(entries)

    for e in items:
        for b_name, b_val in (
            ("passed", e.passed),
            ("smoke_mode", e.smoke_mode),
            ("draft_enabled", e.draft_enabled),
            ("draft_observed", e.draft_observed),
            ("vram_verified", e.vram_verified),
            ("variant_verified", e.variant_verified),
            ("shipping_parity_verified", e.shipping_parity_verified),
        ):
            if not isinstance(b_val, bool):
                raise ValueError(
                    f"entry ({e.model}, {e.topology.topology_id}) {b_name} must be a bool, got {b_val!r}"
                )

        canonical = normalize_launch_model(e.model)
        if normalize_launch_model(e.ceiling.model_id) != canonical:
            raise ValueError(
                f"cross-record model mismatch at aggregation: entry={canonical!r} != ceiling={e.ceiling.model_id!r}"
            )
        if e.ceiling.topology_id != e.topology.topology_id:
            raise ValueError(
                f"cross-record topology mismatch at aggregation: entry={e.topology.topology_id!r} != ceiling={e.ceiling.topology_id!r}"
            )
        cmd_eff_kv, cmd_kv_explicit = _resolve_cmd_effective_kv(e.serve_cmd, prefix_len=e.cmd_prefix_len)
        cmd_rep = _cmd_has_flag(e.serve_cmd, "--repeatable", prefix_len=e.cmd_prefix_len)
        cmd_kv_for_res = cmd_eff_kv if cmd_kv_explicit else ("" if canonical in MODULE_BACKEND_MODELS else "f16")
        if effective_kv_info_format(cmd_kv_for_res, model_id=canonical, repeatable=cmd_rep) != effective_kv_info_format(
            e.ceiling.kv_format, model_id=canonical, repeatable=cmd_rep
        ):
            raise ValueError(
                f"cross-record KV mismatch at aggregation: serve_cmd={cmd_eff_kv!r} != ceiling={e.ceiling.kv_format!r}"
            )
        exp_ceil_storage = effective_kv_storage_format(e.ceiling.kv_format, model_id=canonical, repeatable=False)
        if e.ceiling.effective_kv_storage and e.ceiling.effective_kv_storage.strip().lower() != exp_ceil_storage:
            raise ValueError(
                f"ceiling effective_kv_storage={e.ceiling.effective_kv_storage!r} conflicts with kv_format={e.ceiling.kv_format!r} "
                f"at aggregation (expected {exp_ceil_storage!r})"
            )
        exp_ceil_info_fast = effective_kv_info_format(e.ceiling.kv_format, model_id=canonical, repeatable=False)
        if e.ceiling.info_kv_label and e.ceiling.info_kv_label.strip().lower() != exp_ceil_info_fast:
            raise ValueError(
                f"ceiling info_kv_label={e.ceiling.info_kv_label!r} conflicts with kv_format={e.ceiling.kv_format!r} "
                f"at aggregation (expected {exp_ceil_info_fast!r})"
            )
        if canonical not in MODULE_BACKEND_MODELS:
            if _parse_kv_tail_tokens(cmd_eff_kv, model_id=canonical) != _parse_kv_tail_tokens(
                e.ceiling.kv_format, model_id=canonical
            ):
                raise ValueError(
                    f"cross-record KV tail mismatch at aggregation: serve_cmd={cmd_eff_kv!r} != ceiling={e.ceiling.kv_format!r}"
                )
        agg_cmd_backend, agg_cmd_gpus = _resolve_cmd_backend_and_gpus(e.serve_cmd, prefix_len=e.cmd_prefix_len)
        if agg_cmd_backend == "cpu" and e.topology.gpu_count > 0:
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) serve_cmd resolved backend 'cpu' conflicts with GPU topology"
            )
        if not _backend_compatible_with_topology(agg_cmd_backend, e.topology):
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) serve_cmd resolved backend {agg_cmd_backend!r} is incompatible with topology"
            )
        if len(agg_cmd_gpus) != e.topology.gpu_count:
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) serve_cmd resolved --gpus {list(agg_cmd_gpus)} count != gpu_count={e.topology.gpu_count}"
            )
        _validate_repeatable_parity_verdict(e.repeatable_parity)
        if (
            type(e.drafts_accepted) is not int  # noqa: E721
            or type(e.drafts_offered) is not int  # noqa: E721
            or e.drafts_accepted < 0
            or e.drafts_offered < 0
            or e.drafts_accepted > e.drafts_offered
        ):
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) invalid draft counts: "
                f"accepted={e.drafts_accepted!r}, offered={e.drafts_offered!r}"
            )
        if e.draft_observed != (e.drafts_offered > 0):
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) draft_observed={e.draft_observed} "
                f"contradicts drafts_offered={e.drafts_offered}"
            )
        # P1-02 + P1-03: Re-verify drafting consistency and draft_source_offers typing/finiteness at aggregation!
        _, _, _, agg_draft_failures = _validate_entry_drafting_consistency(
            canonical=canonical,
            serve_cmd=e.serve_cmd,
            cmd_prefix_len=e.cmd_prefix_len,
            draft_enabled=e.draft_enabled,
            draft_mode=str(e.draft_mode),
            drafts_accepted=int(e.drafts_accepted),
            drafts_offered=int(e.drafts_offered),
            draft_requested=e.draft_requested,
            draft_configured=e.draft_configured,
            draft_source_offers=e.draft_source_offers,
        )
        if e.passed and agg_draft_failures:
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) marked passed=True despite drafting validation failures: "
                f"{'; '.join(agg_draft_failures)}"
            )
        _validate_topology_and_ceiling_finiteness(e.topology, e.ceiling)
        if (
            isinstance(e.delivered_p512_tps, bool)
            or isinstance(e.delivered_tg128_tps, bool)
            or not math.isfinite(float(e.delivered_p512_tps))
            or not math.isfinite(float(e.delivered_tg128_tps))
        ):
            raise ValueError(f"entry ({e.model}, {e.topology.topology_id}) has non-finite delivered throughput")
        if (
            isinstance(e.p512_ceiling_pct, bool)
            or isinstance(e.tg128_ceiling_pct, bool)
            or not math.isfinite(float(e.p512_ceiling_pct))
            or not math.isfinite(float(e.tg128_ceiling_pct))
        ):
            raise ValueError(f"entry ({e.model}, {e.topology.topology_id}) has non-finite ceiling percentage")
        if e.draft_acceptance_rate is not None and (
            isinstance(e.draft_acceptance_rate, bool)
            or not math.isfinite(float(e.draft_acceptance_rate))
            or float(e.draft_acceptance_rate) < 0.0
            or float(e.draft_acceptance_rate) > 1.0
        ):
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) invalid draft_acceptance_rate={e.draft_acceptance_rate!r}"
            )

        # Re-verify independent workload-matched shipping parity evidence (P0-07).
        ship_ok, _, p512_ship_ratio, tg128_ship_ratio = _validate_shipping_parity_evidence(
            e.shipping_parity_evidence,
            shipping_parity_verified=e.shipping_parity_verified,
            shipping_parity_ratio=e.shipping_parity_ratio,
            canonical_model=canonical,
            topology=e.topology,
            ceiling=e.ceiling,
            serve_cmd=e.serve_cmd,
            entry_origin=e.entry_origin,
            delivered_p512_tps=e.delivered_p512_tps,
            delivered_tg128_tps=e.delivered_tg128_tps,
            cmd_prefix_len=e.cmd_prefix_len,
            session_hardware_verification=e.session_hardware_verification,
        )

        # Cross-check ceiling calibration flags, derived basis divisors, and RECOMPUTE percentages at aggregation (P0-07)!
        graded_p512_div, graded_tg128_div = _validate_ceiling_topology_calibration(
            e.topology,
            e.ceiling,
            release_mode=is_release,
            ship_parity_ok=ship_ok,
        )
        recomp_p512_pct = (
            (float(e.delivered_p512_tps) / graded_p512_div) * 100.0
            if float(e.delivered_p512_tps) > 0.0
            else 0.0
        )
        recomp_tg128_pct = (
            (float(e.delivered_tg128_tps) / graded_tg128_div) * 100.0
            if float(e.delivered_tg128_tps) > 0.0
            else 0.0
        )
        if not math.isfinite(recomp_p512_pct) or not math.isfinite(recomp_tg128_pct):
            raise ValueError(f"entry ({e.model}, {e.topology.topology_id}) recomputed ceiling percentage is non-finite")
        if not math.isclose(float(e.p512_ceiling_pct), recomp_p512_pct, rel_tol=1e-3, abs_tol=1e-2):
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) tampered p512_ceiling_pct={e.p512_ceiling_pct:.2f}% "
                f"!= recomputed {recomp_p512_pct:.2f}% (from delivered={e.delivered_p512_tps:.2f}, divisor={graded_p512_div:.2f})"
            )
        if not math.isclose(float(e.tg128_ceiling_pct), recomp_tg128_pct, rel_tol=1e-3, abs_tol=1e-2):
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) tampered tg128_ceiling_pct={e.tg128_ceiling_pct:.2f}% "
                f"!= recomputed {recomp_tg128_pct:.2f}% (from delivered={e.delivered_tg128_tps:.2f}, divisor={graded_tg128_div:.2f})"
            )

        if eff_mode == "live":
            if e.entry_origin != "live" or e.vram_source == "dry_run" or e.smoke_mode:
                raise ValueError(
                    f"cannot aggregate entry ({e.model}, {e.topology.topology_id}) with "
                    f"entry_origin={e.entry_origin!r}, vram_source={e.vram_source!r}, smoke_mode={e.smoke_mode} "
                    f"into mode='live'"
                )
            _validate_session_hardware_backing(
                e.session_hardware_verification,
                canonical_model=canonical,
                topology=e.topology,
                ceiling=e.ceiling,
                serve_cmd=e.serve_cmd,
                entry_origin=e.entry_origin,
                vram_verified=e.vram_verified,
                variant_verified=e.variant_verified,
                recall_enabled=e.recall_2334.enabled,
                require_verified_identity=False,
                cmd_prefix_len=e.cmd_prefix_len,
                entry_vram_source=e.vram_source,
                entry_variant_source=e.variant_source,
            )
            if e.passed and (
                not e.vram_verified
                or not e.variant_verified
                or str(e.vram_source).strip().lower() not in _VERIFIED_VRAM_SOURCES
                or str(e.variant_source).strip().lower() not in _VERIFIED_VARIANT_SOURCES
            ):
                raise ValueError(
                    f"entry ({e.model}, {e.topology.topology_id}) marked passed=True with unverified identity "
                    f"(vram_verified={e.vram_verified}, vram_source={e.vram_source!r}, "
                    f"variant_verified={e.variant_verified}, variant_source={e.variant_source!r}) in mode='live'"
                )
        elif eff_mode == "live_smoke":
            if e.entry_origin != "live_smoke" or e.vram_source == "dry_run":
                raise ValueError(
                    f"cannot aggregate entry ({e.model}, {e.topology.topology_id}) with "
                    f"entry_origin={e.entry_origin!r}, vram_source={e.vram_source!r} into mode='live_smoke'"
                )
            _validate_session_hardware_backing(
                e.session_hardware_verification,
                canonical_model=canonical,
                topology=e.topology,
                ceiling=e.ceiling,
                serve_cmd=e.serve_cmd,
                entry_origin=e.entry_origin,
                vram_verified=e.vram_verified,
                variant_verified=e.variant_verified,
                recall_enabled=e.recall_2334.enabled,
                require_verified_identity=False,
                cmd_prefix_len=e.cmd_prefix_len,
                entry_vram_source=e.vram_source,
                entry_variant_source=e.variant_source,
            )
        elif eff_mode == "dry_run":
            if e.entry_origin != "dry_run" or e.vram_source != "dry_run" or e.smoke_mode:
                raise ValueError(
                    f"cannot aggregate entry ({e.model}, {e.topology.topology_id}) with "
                    f"entry_origin={e.entry_origin!r}, vram_source={e.vram_source!r} into mode='dry_run'"
                )

        # P0-02: Shared resolved capacity validation across BOTH speed and recall workloads at aggregation!
        cap_failures = _validate_workload_context_capacity(
            serve_cmd=e.serve_cmd,
            ceiling=e.ceiling,
            recall=e.recall_2334,
            session_hardware_verification=e.session_hardware_verification,
            entry_origin=e.entry_origin,
            cmd_prefix_len=e.cmd_prefix_len,
        )
        if cap_failures and e.passed:
            raise ValueError(
                f"entry ({e.model}, {e.topology.topology_id}) marked passed=True despite insufficient resolved "
                f"context capacity: {'; '.join(cap_failures)}"
            )

        # P0-01 + P1-03: Re-verify FULL recall plan binding (or disabled recall record bools/finiteness) at aggregation!
        if e.recall_2334.enabled:
            derived_recall_ok = _validate_release_recall_provenance(
                e.recall_2334,
                canonical_model=canonical,
                topology=e.topology,
                entry_origin=e.entry_origin,
                release_mode=is_release,
                ceiling=e.ceiling,
                serve_cmd=e.serve_cmd,
                cmd_prefix_len=e.cmd_prefix_len,
                session_hardware_verification=e.session_hardware_verification,
            )
            if e.passed and not derived_recall_ok:
                raise ValueError(
                    f"entry ({e.model}, {e.topology.topology_id}) marked passed=True despite failed derived #2334 recall"
                )
        else:
            _validate_disabled_recall_record(
                e.recall_2334, context_label=f"entry({e.model},{e.topology.topology_id})"
            )

        if is_release:
            if not e.is_standard_lengths or e.repeatable_parity.expected_tokens != DEFAULT_REPEATABLE_TOKENS:
                raise ValueError(
                    f"non-smoke mode={eff_mode!r} rejects non-standard workload entry "
                    f"({e.model}, {e.topology.topology_id}): {e.prefill_label}/{e.decode_label}, "
                    f"parity_expected={e.repeatable_parity.expected_tokens}"
                )

        if not math.isclose(e.target_ceiling_pct, target_pct, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"mismatched report target_ceiling_pct: report target={target_pct}, "
                f"entry ({e.model}, {e.topology.topology_id}) target={e.target_ceiling_pct}"
            )
        if is_release and e.passed:
            if not e.repeatable_parity.exact:
                raise ValueError(
                    f"entry ({e.model}, {e.topology.topology_id}) marked passed=True despite failed repeatable parity"
                )
            p512_ceil_ok = (e.ceiling.bw_basis == "measured_calibration") and (recomp_p512_pct >= target_pct)
            tg128_ceil_ok = (e.ceiling.bw_basis == "measured_calibration") and (recomp_tg128_pct >= target_pct)
            p512_ship_ok = bool(ship_ok and p512_ship_ratio is not None and p512_ship_ratio >= 1.0)
            tg128_ship_ok = bool(ship_ok and tg128_ship_ratio is not None and tg128_ship_ratio >= 1.0)
            if not (p512_ceil_ok or p512_ship_ok) or not (tg128_ceil_ok or tg128_ship_ok):
                raise ValueError(
                    f"entry ({e.model}, {e.topology.topology_id}) marked passed=True below {target_pct}% ceiling "
                    f"without verified >= 1.0x shipping parity in mode={eff_mode!r} "
                    f"(p512={recomp_p512_pct:.2f}%, tg128={recomp_tg128_pct:.2f}%)"
                )

    models = tuple(dict.fromkeys(e.model for e in items))
    topos = tuple(dict.fromkeys(e.topology.topology_id for e in items))

    req_model_list: Tuple[str, ...]
    if required_models is not None:
        req_norm = tuple(dict.fromkeys(normalize_launch_model(m) for m in required_models))
        if not req_norm:
            raise ValueError("required_models must be non-empty when explicitly provided")
        if require_all_models and set(req_norm) != set(LAUNCH_MODELS):
            raise ValueError(
                f"required_models={list(req_norm)} cannot override require_all_models=True with an incomplete launch set"
            )
        req_model_list = req_norm
    elif require_all_models:
        req_model_list = LAUNCH_MODELS
    else:
        req_model_list = ()
    missing = tuple(m for m in req_model_list if m not in models)

    identity_ok = True
    if eff_mode == "live":
        identity_ok = all(
            e.vram_verified
            and e.variant_verified
            and str(e.vram_source).strip().lower() in _VERIFIED_VRAM_SOURCES
            and str(e.variant_source).strip().lower() in _VERIFIED_VARIANT_SOURCES
            for e in items
        )

    ok = bool(items) and all(e.passed for e in items) and identity_ok and (not missing)
    return CeilingBenchReport(
        mode=eff_mode,
        target_ceiling_pct=target_pct,
        models_evaluated=models,
        topologies_evaluated=topos,
        entries=items,
        passed=ok,
        missing_models=missing,
    )


def format_ceiling_json_report(report: CeilingBenchReport) -> str:
    """Serialize CeilingBenchReport to strict RFC 8259 JSON (allow_nan=False)."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=False, allow_nan=False) + "\n"


def _format_hw_verify_cell(e: CeilingBenchEntry) -> str:
    if e.entry_origin == "dry_run":
        return "simulated"
    parts: List[str] = []
    if e.vram_verified:
        parts.append(f"ok ({e.vram_source})")
    else:
        parts.append(f"UNVERIFIED ({e.vram_source})")
    if not e.variant_verified:
        parts.append(f"variant:UNVERIFIED ({e.variant_source})")
    return "; ".join(parts)


def format_ceiling_markdown_report(report: CeilingBenchReport) -> str:
    """Render a concise Markdown summary of the 6-topology ceiling report."""
    verdict = "PASS" if report.passed else "FAIL"
    all_std = all(e.is_standard_lengths for e in report.entries)
    graded_bases = list(dict.fromkeys(e.ceiling.bw_basis for e in report.entries)) or ["spec_sheet"]
    basis_str = ", ".join(f"`{b}`" for b in graded_bases)
    if graded_bases == ["spec_sheet"]:
        basis_detail = (
            "Graded on `spec_sheet` (RTX 3090 936 GB/s, RTX 5060 Ti 448 GB/s); "
            "measured D2D calibration (835 / 386-390 GB/s) preserved as informational"
        )
    elif graded_bases == ["measured_calibration"]:
        basis_detail = (
            "Graded on `measured_calibration` (RTX 3090 835 GB/s, RTX 5060 Ti 386-390 GB/s nominal 388 GB/s); "
            "spec-sheet (936 / 448 GB/s) preserved for reference"
        )
    else:
        basis_detail = f"Graded bases across entries: {basis_str}"

    unver_vram = [e for e in report.entries if not e.vram_verified]
    unver_var = [e for e in report.entries if not e.variant_verified]
    if unver_vram or unver_var:
        hw_summary = (
            f"**UNVERIFIED** ({len(unver_vram)} unverified VRAM, {len(unver_var)} unverified variant)"
        )
    elif report.mode == "dry_run":
        hw_summary = "simulated (`dry_run`)"
    else:
        hw_summary = "verified across all sessions"

    lines: List[str] = [
        "# Maya-Core v2 6-Topology Ceiling Benchmark & #2334 Recall Report",
        "",
        f"- Verdict: **{verdict}**",
        f"- Mode: `{report.mode}`",
        f"- Hardware Ceiling Target: `>= {report.target_ceiling_pct:.1f}%` (both prefill and decode)",
        f"- Graded Bandwidth Basis: {basis_detail}",
        f"- Hardware Verification: {hw_summary}",
        f"- Models ({len(report.models_evaluated)}): {', '.join(f'`{m}`' for m in report.models_evaluated)}",
        f"- Topologies ({len(report.topologies_evaluated)}): {', '.join(f'`{t}`' for t in report.topologies_evaluated)}",
    ]
    if report.missing_models:
        lines.append(
            f"- Missing Required Launch Models: {', '.join(f'`{m}`' for m in report.missing_models)}"
        )
    if all_std:
        lines.extend(
            [
                "",
                "| Model | Topology | p512 (tok/s) | p512 % Ceil | tg128 (tok/s) | tg128 % Ceil | Draft Acc | Repeatable | #2334 Recall | HW Verify | Status |",
                "|---|---|---:|---:|---:|---:|---:|---|---|---|---|",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "| Model | Topology | Prefill (tok/s) | Prefill % Ceil | Decode (tok/s) | Decode % Ceil | Draft Acc | Repeatable | #2334 Recall | HW Verify | Status |",
                "|---|---|---:|---:|---:|---:|---:|---|---|---|---|",
            ]
        )
    for e in report.entries:
        if e.draft_acceptance_rate is not None:
            draft_s = f"{e.draft_acceptance_rate * 100.0:.1f}%"
        elif e.draft_configured not in ("", "off", "none") or e.draft_enabled:
            draft_s = f"idle ({e.draft_configured}, 0 offers)"
        else:
            draft_s = "off"
        status = "PASS" if e.passed else "FAIL"
        if e.recall_2334.enabled:
            recall_s = f"{e.recall_2334.verdict} ({_fmt_context_label(e.recall_2334.context_tokens)})"
        else:
            recall_s = e.recall_2334.verdict
        if all_std:
            pf_cell = f"{e.delivered_p512_tps:.1f}"
            dc_cell = f"{e.delivered_tg128_tps:.1f}"
        else:
            pf_cell = f"`{e.prefill_label}` {e.delivered_p512_tps:.1f}"
            dc_cell = f"`{e.decode_label}` {e.delivered_tg128_tps:.1f}"
        hw_cell = _format_hw_verify_cell(e)
        lines.append(
            f"| `{e.model}` | `{e.topology.topology_id}` | {pf_cell} | {e.p512_ceiling_pct:.1f}% "
            f"| {dc_cell} | {e.tg128_ceiling_pct:.1f}% | {draft_s} "
            f"| `{e.repeatable_parity.status}` | `{recall_s}` | `{hw_cell}` | **{status}** |"
        )
    lines.append("")
    return "\n".join(lines)


def run_6topo_ceiling_dry_run(
    *,
    models: Sequence[str] = LAUNCH_MODELS,
    topology_ids: Sequence[str] = CANONICAL_TOPOLOGY_IDS,
    target_ceiling_pct: float = DEFAULT_CEILING_TARGET_PCT,
    enable_draft: bool = True,
    inject_ceiling_drop: Optional[Tuple[str, str, float]] = None,
    inject_recall_failures: int = 0,
    require_all_models: bool = False,
    bw_basis: str = "measured_calibration",
) -> CeilingBenchReport:
    """Run deterministic simulated 6-topology x 6-model ceiling and #2334 recall sweep."""
    target_pct = _validate_target_ceiling_pct(target_ceiling_pct, release_evidence=True)
    canon_models = [normalize_launch_model(m) for m in models]
    topos = [resolve_topology(t) for t in topology_ids]
    entries: List[CeilingBenchEntry] = []

    ref_tokens = tuple((i * 17 + 23) % 500 for i in range(DEFAULT_REPEATABLE_TOKENS))

    for mid in canon_models:
        prof = MODEL_CEILING_PROFILES[mid]
        for topo in topos:
            ceil = compute_hardware_ceiling(
                topo,
                prof,
                prompt_tokens=512,
                decode_prompt_tokens=128,
                decode_gen_tokens=DEFAULT_REPEATABLE_TOKENS,
                kv_format=prof.default_kv,
                bw_basis=bw_basis,
            )

            # Consistent max-context and drafter CLI flags matching the simulated execution.
            cmd_ctx = (
                max(prof.default_context, DEFAULT_RECALL_2334_CONTEXT + DEFAULT_RECALL_ANSWER_TOKENS + SERVE_CONTEXT_SPARE_POSITIONS)
                if topo.supports_recall_2334
                else prof.default_context
            )
            cmd_kwargs: Dict[str, Any] = {}
            if not enable_draft:
                cmd_kwargs["drafting"] = "off"
            elif prof.drafter_kind == "mtp":
                cmd_kwargs["drafting"] = "mtp"
            elif prof.drafter_kind == "dspark":
                cmd_kwargs["dspark"] = f"{mid}-dspark.gguf"
                cmd_kwargs["drafting"] = "on"
            elif prof.drafter_kind == "dflash2":
                cmd_kwargs["draft_dflash2_model"] = f"{mid}-dflash2.gguf"
                cmd_kwargs["spec"] = 4
            elif prof.drafter_kind == "dfly2":
                cmd_kwargs["dfly2"] = f"{mid}-dfly2.gguf"
                cmd_kwargs["drafting"] = "on"
            else:
                cmd_kwargs["drafting"] = "on"

            cmd = build_maya_core_serve_cmd(
                "maya-core",
                f"{mid}.gguf",
                backend="cuda",
                gpus=topo.default_gpus,
                max_context=cmd_ctx,
                kv=prof.default_kv,
                prompt_cache=0,
                profile=f"{mid}-{topo.topology_id}.profile",
                repeatable=True,
                **cmd_kwargs,
            )

            eff_frac = 0.86
            if inject_ceiling_drop and inject_ceiling_drop[0] == mid and inject_ceiling_drop[1] == topo.topology_id:
                eff_frac = float(inject_ceiling_drop[2]) / 100.0

            delivered_p512 = ceil.p512_ceiling_tps * 0.85
            delivered_tg128 = ceil.tg128_ceiling_tps * eff_frac
            parity = evaluate_repeatable_parity(ref_tokens, ref_tokens, expected_tokens=DEFAULT_REPEATABLE_TOKENS)

            if topo.supports_recall_2334:
                probes = build_recall_2334_probes(
                    context_tokens=DEFAULT_RECALL_2334_CONTEXT,
                    num_probes=DEFAULT_RECALL_2334_PROBES,
                )
                dry_ckpt_id = _checkpoint_id_from_cmd(cmd)
                dry_cmd_digest = _recall_command_binding_digest(cmd)
                frozen_plan = freeze_recall_2334_plan(
                    probes,
                    topology=topo,
                    context_tokens=DEFAULT_RECALL_2334_CONTEXT,
                    release_evidence=True,
                    max_context=cmd_ctx,
                    model_id=mid,
                    recall_origin="dry_run",
                    kv_format=prof.default_kv,
                    checkpoint_id=dry_ckpt_id,
                    command_digest=dry_cmd_digest,
                )
                dry_fast_sid = _make_session_id("dry_run", "fast_recall", seed_material=frozen_plan.plan_digest)
                dry_rep_sid = _make_session_id("dry_run", "repeatable_recall", seed_material=frozen_plan.plan_digest)
                cases: List[Recall2334Case] = []
                for seq_i, fp in enumerate(frozen_plan.probes):
                    idx = fp.probe_index
                    exp = fp.expected_tokens
                    bad = idx < inject_recall_failures
                    act = tuple((t + 1) for t in exp) if bad else exp
                    fast_rec = _make_recall_response_record(
                        origin="dry_run",
                        lane="fast",
                        model_id=mid,
                        topology_id=topo.topology_id,
                        kv_format=prof.default_kv,
                        checkpoint_id=dry_ckpt_id,
                        command_digest=dry_cmd_digest,
                        probe_index=idx,
                        sent_prompt_digest=fp.prompt_digest,
                        tokens=act,
                        ready_context=cmd_ctx,
                        prompt_tokens=fp.context_tokens,
                        prompt_ms=40.0 + idx * 0.2,
                        decode_ms=2.5 + idx * 0.1,
                        session_id=dry_fast_sid,
                        request_seq=seq_i,
                    )
                    rep_rec = _make_recall_response_record(
                        origin="dry_run",
                        lane="repeatable",
                        model_id=mid,
                        topology_id=topo.topology_id,
                        kv_format=prof.default_kv,
                        checkpoint_id=dry_ckpt_id,
                        command_digest=dry_cmd_digest,
                        probe_index=idx,
                        sent_prompt_digest=fp.prompt_digest,
                        tokens=act,
                        ready_context=cmd_ctx,
                        prompt_tokens=fp.context_tokens,
                        prompt_ms=41.0 + idx * 0.2,
                        decode_ms=2.6 + idx * 0.1,
                        session_id=dry_rep_sid,
                        request_seq=seq_i,
                    )
                    cases.append(
                        Recall2334Case(
                            probe_index=idx,
                            context_tokens=fp.context_tokens,
                            needle_position=fp.needle_position,
                            expected_tokens=exp,
                            actual_tokens=act,
                            matched=(act == exp),
                            latency_ms=42.5 + idx * 0.3,
                            repeatable_tokens=act,
                            repeatable_matched=(act == exp),
                            sent_prompt_digest=fp.prompt_digest,
                            key_tokens=fp.key_tokens,
                            query_tokens=fp.query_tokens,
                            model_id=mid,
                            case_origin="dry_run",
                            fast_response_id=fast_rec.response_id,
                            repeatable_response_id=rep_rec.response_id,
                            kv_format=frozen_plan.kv_format,
                            kv_tail_tokens=frozen_plan.kv_tail_tokens,
                            checkpoint_id=dry_ckpt_id,
                            command_digest=dry_cmd_digest,
                            fast_ready_context=cmd_ctx,
                            repeatable_ready_context=cmd_ctx,
                            fast_response_record=fast_rec,
                            repeatable_response_record=rep_rec,
                        )
                    )
                recall_v = evaluate_recall_2334(
                    cases,
                    topology_id=topo.topology_id,
                    context_tokens=DEFAULT_RECALL_2334_CONTEXT,
                    kv_format=prof.default_kv,
                    frozen_plan=frozen_plan,
                    release_evidence=True,
                    recall_origin="dry_run",
                    model_id=mid,
                    checkpoint_id=dry_ckpt_id,
                    command_digest=dry_cmd_digest,
                    fast_session_id=dry_fast_sid,
                    repeatable_session_id=dry_rep_sid,
                )
            else:
                recall_v = not_run_recall_2334(
                    topology_id=topo.topology_id,
                    kv_format=prof.default_kv,
                    model_id=mid,
                )

            draft_on = bool(enable_draft)
            d_offered = 96 if draft_on else 0
            d_accepted = 78 if draft_on else 0
            entries.append(
                evaluate_ceiling_entry(
                    mid,
                    topo,
                    cmd,
                    delivered_p512_tps=delivered_p512,
                    delivered_tg128_tps=delivered_tg128,
                    ceiling=ceil,
                    repeatable_parity=parity,
                    target_ceiling_pct=target_pct,
                    draft_enabled=draft_on,
                    draft_mode=prof.drafter_kind if draft_on else "off",
                    drafts_accepted=d_accepted,
                    drafts_offered=d_offered,
                    draft_source_offers={"ds_offered": d_offered, "lk_offered": 0} if draft_on else None,
                    vram_verified=True,
                    vram_source="dry_run",
                    entry_origin="dry_run",
                    recall_2334=recall_v,
                )
            )

    return build_ceiling_report(
        entries,
        mode="dry_run",
        target_ceiling_pct=target_pct,
        require_all_models=require_all_models,
    )


def _normalize_gpus_tuple(gpus: Optional[Sequence[int] | str], default_gpus: Tuple[int, ...]) -> Tuple[int, ...]:
    if gpus is None:
        return default_gpus
    if isinstance(gpus, str):
        if "\n" in gpus or "\r" in gpus:
            raise ValueError(f"invalid --gpus {gpus!r}: newlines are not allowed")
        s = gpus.strip()
        if not s:
            return default_gpus
        if not _GPU_LIST_RE.fullmatch(s):
            raise ValueError(f"invalid --gpus {gpus!r}: expected comma-separated card ids like 0 or 0,1")
        return tuple(int(p) for p in s.split(","))
    out = tuple(_require_strict_int_param(g, "gpus") for g in gpus)
    return out if out else default_gpus


def run_6topo_ceiling_live(
    *,
    binary: str | Path | Sequence[str],
    model_path: str | Path,
    model_id: str = "qwen4moe",
    topology_id: str = "1x_rtx5060ti",
    backend: str = "cuda",
    gpus: Optional[Sequence[int] | str] = None,
    max_context: Optional[int] = 2048,
    kv: str = "q8",
    profile_path: Optional[str | Path] = None,
    drafting: Optional[str] = None,
    dfly2: Optional[str | Path] = None,
    dspark: Optional[str | Path] = None,
    eos: Optional[Sequence[int] | str] = "0",
    p512_tokens: int = 512,
    tg128_prompt_tokens: int = 128,
    tg128_gen_tokens: int = DEFAULT_REPEATABLE_TOKENS,
    target_ceiling_pct: float = DEFAULT_CEILING_TARGET_PCT,
    smoke_mode: bool = False,
    run_recall_2334: bool = False,
    recall_context: int = DEFAULT_RECALL_2334_CONTEXT,
    recall_probes: Optional[Sequence[Mapping[str, Any]]] = None,
    require_all_models: bool = False,
    env: Optional[Mapping[str, str]] = None,
    timeout_s: float = 600.0,
    startup_timeout_s: Optional[float] = None,
    per_request_timeout_s: Optional[float] = None,
    shutdown_timeout_s: Optional[float] = None,
    host_gpus: Optional[Sequence[Mapping[str, Any]]] = None,
    probe_host_on_empty_vram: bool = True,
    bw_basis: str = "measured_calibration",
    shipping_parity_verified: bool = False,
    shipping_parity_ratio: Optional[float] = None,
    shipping_parity_evidence: Optional[ShippingParityEvidence | Mapping[str, Any]] = None,
) -> CeilingBenchReport:
    """Run live maya-core --serve p512 + tg128 + 128/128 repeatable parity (+ optional #2334 recall)."""
    canonical = normalize_launch_model(model_id)
    topo = resolve_topology(topology_id)
    eff_release = not smoke_mode
    eff_origin = "live_smoke" if smoke_mode else "live"
    target_pct = _validate_target_ceiling_pct(target_ceiling_pct, release_evidence=eff_release)
    bin_prefix = _normalize_binary_prefix(binary)
    cmd_prefix_len = len(bin_prefix)
    m_path = Path(model_path)

    # P0-08: reject CPU or incompatible backend against GPU hardware ceilings before launching.
    exp_backend = backend.strip().lower()
    if exp_backend == "cpu" and topo.gpu_count > 0:
        raise ValueError(
            f"--backend cpu cannot be evaluated against GPU topology ceiling {topo.topology_id!r}"
        )
    if not _backend_compatible_with_topology(exp_backend, topo):
        raise ValueError(
            f"--backend {exp_backend!r} is incompatible with topology {topo.topology_id!r}"
        )

    # P0-06: require standard 512/128/128 lengths for non-smoke live p512/tg128 labels.
    if not smoke_mode and (
        int(p512_tokens) != 512
        or int(tg128_prompt_tokens) != 128
        or int(tg128_gen_tokens) != DEFAULT_REPEATABLE_TOKENS
    ):
        raise ValueError(
            f"non-smoke live mode requires standard 512/128/128 lengths for p512/tg128 labels, "
            f"got ({p512_tokens}/{tg128_prompt_tokens}/{tg128_gen_tokens}); use smoke_mode=True for custom lengths"
        )

    prof = derive_model_ceiling_profile_from_file(
        canonical, m_path, kv_format=kv, release_evidence=eff_release
    )
    # P0-02: preflight speed context budget with engine's default context cap (<= 32,768) and 8-position spare BEFORE launch.
    if max_context is not None:
        eff_max_ctx = _require_strict_int_param(max_context, "max_context")
    else:
        eff_max_ctx = max(16, min(ENGINE_DEFAULT_MAX_CONTEXT, int(prof.default_context)))
    speed_needed_ctx = max(
        int(p512_tokens) + 1 + SERVE_CONTEXT_SPARE_POSITIONS,
        int(tg128_prompt_tokens) + int(tg128_gen_tokens) + SERVE_CONTEXT_SPARE_POSITIONS,
    )
    if eff_max_ctx < speed_needed_ctx:
        raise ValueError(
            f"--max-context {eff_max_ctx} < required {speed_needed_ctx} for speed workload "
            f"(p={p512_tokens}+1+{SERVE_CONTEXT_SPARE_POSITIONS}, "
            f"tg={tg128_prompt_tokens}+{tg128_gen_tokens}+{SERVE_CONTEXT_SPARE_POSITIONS})"
        )
    ckpt_files, first_gguf = resolve_checkpoint_files(m_path)
    ckpt_meta = read_gguf_metadata(first_gguf) if first_gguf is not None else {}
    has_bound_final_nextn = False
    if canonical == "glm53" and first_gguf is not None:
        ckpt_layers_v, ckpt_hidden_v = _extract_meta_layer_and_hidden(ckpt_meta)
        ckpt_nextn_v = 0
        for mk, mv in ckpt_meta.items():
            if mk.endswith(".nextn_predict_layers") and type(mv) is int and mv > 0:  # noqa: E721
                ckpt_nextn_v = int(mv)
        eff_glm_hidden = ckpt_hidden_v if ckpt_hidden_v > 0 else MODEL_CEILING_PROFILES["glm53"].n_hidden
        if ckpt_nextn_v > 0 and ckpt_layers_v > 1:
            has_bound_final_nextn = _gguf_files_contain_tensor(
                ckpt_files,
                f"blk.{ckpt_layers_v - 1}.nextn.eh_proj.weight",
                expected_shape=(eff_glm_hidden * 2, eff_glm_hidden),
                require_valid_weight_and_eof=True,
            )
    eff_gpu_tuple = _normalize_gpus_tuple(gpus, topo.default_gpus)

    if len(eff_gpu_tuple) != topo.gpu_count:
        raise ValueError(
            f"--gpus {list(eff_gpu_tuple)} has {len(eff_gpu_tuple)} GPU(s), "
            f"but topology {topo.topology_id!r} requires {topo.gpu_count}"
        )

    # Compute ceiling pre-launch so invalid bw_basis / uncalibrated measured_calibration fails fast!
    ceil = compute_hardware_ceiling(
        topo,
        prof,
        prompt_tokens=p512_tokens,
        decode_prompt_tokens=tg128_prompt_tokens,
        decode_gen_tokens=tg128_gen_tokens,
        kv_format=kv,
        bw_basis=bw_basis,
    )

    # Use verified --serve flags only. Use --eos (not -100 logit_bias) so plain_greedy()
    # and the native GPU speculative loop remain active.
    fast_cmd = build_maya_core_serve_cmd(
        bin_prefix,
        m_path,
        backend=backend,
        gpus=eff_gpu_tuple,
        max_context=max_context,
        kv=kv,
        prompt_cache=0,
        profile=profile_path,
        repeatable=False,
        drafting=drafting,
        dfly2=dfly2,
        dspark=dspark,
        eos=eos,
    )
    rep_cmd = build_maya_core_serve_cmd(
        bin_prefix,
        m_path,
        backend=backend,
        gpus=eff_gpu_tuple,
        max_context=max_context,
        kv=kv,
        prompt_cache=0,
        profile=profile_path,
        repeatable=True,
        drafting=drafting,
        dfly2=dfly2,
        dspark=dspark,
        eos=eos,
    )

    # R3-P0-02: verify effective mode of BOTH fast_cmd and rep_cmd across the entire argv.
    if any(str(tok) == "--repeatable" for tok in fast_cmd):
        raise ValueError(f"fast_cmd must not contain '--repeatable': {fast_cmd!r}")
    if not any(str(tok) == "--repeatable" for tok in rep_cmd[cmd_prefix_len:]):
        raise ValueError(f"rep_cmd must contain '--repeatable' after launcher prefix: {rep_cmd!r}")

    live_ckpt_id = _checkpoint_id_from_path(m_path, cmd_model_arg=str(m_path))
    live_cmd_digest = _recall_command_binding_digest(fast_cmd, prefix_len=cmd_prefix_len)

    # P0-01 + P0-02: Freeze the immutable materialized #2334 recall plan BEFORE launching any subprocess!
    frozen_recall_plan: Optional[Recall2334MaterializedPlan] = None
    recall_reqs: List[Dict[str, Any]] = []
    if run_recall_2334:
        raw_probes = (
            list(recall_probes)
            if recall_probes is not None
            else build_recall_2334_probes(
                context_tokens=int(recall_context),
                num_probes=DEFAULT_RECALL_2334_PROBES,
            )
        )
        frozen_recall_plan = freeze_recall_2334_plan(
            raw_probes,
            topology=topo,
            context_tokens=int(recall_context),
            release_evidence=eff_release,
            max_context=eff_max_ctx,
            model_id=canonical,
            recall_origin=eff_origin,
            kv_format=kv,
            checkpoint_id=live_ckpt_id,
            command_digest=live_cmd_digest,
        )
        for fp in frozen_recall_plan.probes:
            recall_reqs.append(
                {
                    "max_new": len(fp.expected_tokens),
                    "prompt_ids": list(fp.prompt_ids),
                    "temperature": 0.0,
                    "cold": True,
                    "require_full_length": True,
                    "min_spare_context": SERVE_CONTEXT_SPARE_POSITIONS,
                }
            )

    p512_ids = [(i % 200) + 10 for i in range(p512_tokens)]
    tg128_ids = [(i % 200) + 10 for i in range(tg128_prompt_tokens)]

    session_hw_vals: List[Tuple[str, ServeHardwareValidation]] = []

    # Measure delivered speed on fast serve session (p512 prefill + tg128 decode, 8-position spare budget).
    fast_results = run_maya_core_serve_session(
        fast_cmd,
        [
            {
                "max_new": 1,
                "prompt_ids": p512_ids,
                "temperature": 0.0,
                "cold": True,
                "require_full_length": True,
                "min_spare_context": SERVE_CONTEXT_SPARE_POSITIONS,
            },
            {
                "max_new": tg128_gen_tokens,
                "prompt_ids": tg128_ids,
                "temperature": 0.0,
                "cold": True,
                "require_full_length": True,
                "min_spare_context": SERVE_CONTEXT_SPARE_POSITIONS,
            },
        ],
        env=env,
        timeout_s=timeout_s,
        startup_timeout_s=startup_timeout_s,
        per_request_timeout_s=per_request_timeout_s,
        shutdown_timeout_s=shutdown_timeout_s,
        cmd_prefix_len=cmd_prefix_len,
    )
    p512_res, tg128_res = fast_results[0], fast_results[1]
    hw_fast_speed = validate_serve_hardware_and_model(
        tg128_res,
        expected_model_id=canonical,
        expected_topology=topo,
        expected_gpus=eff_gpu_tuple,
        expected_backend=backend,
        expected_kv=kv,
        repeatable=False,
        host_gpus=host_gpus,
        probe_host_on_empty_vram=probe_host_on_empty_vram,
        env=env,
        checkpoint_meta=ckpt_meta,
        expected_serve_cmd=fast_cmd,
        cmd_prefix_len=cmd_prefix_len,
        release_evidence=eff_release,
        has_bound_final_nextn=has_bound_final_nextn,
        checkpoint_id=live_ckpt_id,
        session_id=_make_session_id(eff_origin, "fast_speed"),
    )
    session_hw_vals.append(("fast_speed", hw_fast_speed))

    # Run two independent --repeatable cold requests to prove 128/128 exact bit-for-bit parity.
    rep_results = run_maya_core_serve_session(
        rep_cmd,
        [
            {
                "max_new": tg128_gen_tokens,
                "prompt_ids": tg128_ids,
                "temperature": 0.0,
                "cold": True,
                "require_full_length": True,
                "min_spare_context": SERVE_CONTEXT_SPARE_POSITIONS,
            },
            {
                "max_new": tg128_gen_tokens,
                "prompt_ids": tg128_ids,
                "temperature": 0.0,
                "cold": True,
                "require_full_length": True,
                "min_spare_context": SERVE_CONTEXT_SPARE_POSITIONS,
            },
        ],
        env=env,
        timeout_s=timeout_s,
        startup_timeout_s=startup_timeout_s,
        per_request_timeout_s=per_request_timeout_s,
        shutdown_timeout_s=shutdown_timeout_s,
        cmd_prefix_len=cmd_prefix_len,
    )
    hw_rep_speed = validate_serve_hardware_and_model(
        rep_results[0],
        expected_model_id=canonical,
        expected_topology=topo,
        expected_gpus=eff_gpu_tuple,
        expected_backend=backend,
        expected_kv=kv,
        repeatable=True,
        host_gpus=host_gpus,
        probe_host_on_empty_vram=probe_host_on_empty_vram,
        env=env,
        checkpoint_meta=ckpt_meta,
        expected_serve_cmd=rep_cmd,
        cmd_prefix_len=cmd_prefix_len,
        release_evidence=eff_release,
        has_bound_final_nextn=has_bound_final_nextn,
        checkpoint_id=live_ckpt_id,
        session_id=_make_session_id(eff_origin, "repeatable_speed"),
    )
    session_hw_vals.append(("repeatable_speed", hw_rep_speed))

    parity_rep = evaluate_repeatable_parity(
        rep_results[0].tokens,
        rep_results[1].tokens,
        expected_tokens=tg128_gen_tokens,
    )
    parity_cross = evaluate_repeatable_parity(
        tg128_res.tokens,
        rep_results[0].tokens,
        expected_tokens=tg128_gen_tokens,
    )
    parity = parity_cross if parity_rep.exact else parity_rep

    recall_verdict: Recall2334Verdict
    if run_recall_2334:
        assert frozen_recall_plan is not None
        # Execute BOTH fast and --repeatable recall sessions against the FROZEN materialized plan
        # and store per-case sent prompt digest, KV/tail, checkpoint, command, READY, and paired response records!
        live_fast_recall_sid = _make_session_id(eff_origin, "fast_recall")
        live_rep_recall_sid = _make_session_id(eff_origin, "repeatable_recall")
        recall_fast = run_maya_core_serve_session(
            fast_cmd,
            recall_reqs,
            env=env,
            timeout_s=timeout_s,
            startup_timeout_s=startup_timeout_s,
            per_request_timeout_s=per_request_timeout_s if per_request_timeout_s is not None else timeout_s,
            shutdown_timeout_s=shutdown_timeout_s,
            cmd_prefix_len=cmd_prefix_len,
        )
        recall_rep = run_maya_core_serve_session(
            rep_cmd,
            recall_reqs,
            env=env,
            timeout_s=timeout_s,
            startup_timeout_s=startup_timeout_s,
            per_request_timeout_s=per_request_timeout_s if per_request_timeout_s is not None else timeout_s,
            shutdown_timeout_s=shutdown_timeout_s,
            cmd_prefix_len=cmd_prefix_len,
        )

        cases: List[Recall2334Case] = []
        live_fast_rids: List[str] = []
        live_rep_rids: List[str] = []
        for seq_i, (fp, fast_r, rep_r) in enumerate(zip(frozen_recall_plan.probes, recall_fast, recall_rep)):
            expected_len = len(fp.prompt_ids)
            ground_truth = fp.expected_tokens
            needed_ctx = expected_len + len(ground_truth) + SERVE_CONTEXT_SPARE_POSITIONS
            if fast_r.ready_context < needed_ctx:
                raise RuntimeError(
                    f"#2334 fast recall process READY context ({fast_r.ready_context}) < required {needed_ctx} "
                    f"(input={expected_len}, outputs={len(ground_truth)})"
                )
            if rep_r.ready_context < needed_ctx:
                raise RuntimeError(
                    f"#2334 repeatable recall process READY context ({rep_r.ready_context}) < required {needed_ctx} "
                    f"(input={expected_len}, outputs={len(ground_truth)})"
                )
            if fast_r.prompt_tokens != expected_len:
                raise RuntimeError(
                    f"#2334 fast recall probe {fp.probe_index} prompt token mismatch: sent {expected_len}, "
                    f"engine reported {fast_r.prompt_tokens}"
                )
            if rep_r.prompt_tokens != expected_len:
                raise RuntimeError(
                    f"#2334 repeatable recall probe {fp.probe_index} prompt token mismatch: sent {expected_len}, "
                    f"engine reported {rep_r.prompt_tokens}"
                )
            fast_ok = fast_r.error is None and fast_r.finish != "cancel" and fast_r.tokens == ground_truth
            rep_ok = rep_r.error is None and rep_r.finish != "cancel" and rep_r.tokens == ground_truth
            lat_ms = float(fast_r.prompt_ms) + float(fast_r.decode_ms)
            if not math.isfinite(lat_ms) or lat_ms < 0.0:
                raise RuntimeError(f"#2334 recall probe {fp.probe_index} produced non-finite latency {lat_ms!r}")
            fast_rec = _make_recall_response_record(
                origin=eff_origin,
                lane="fast",
                model_id=canonical,
                topology_id=topo.topology_id,
                kv_format=kv,
                checkpoint_id=live_ckpt_id,
                command_digest=live_cmd_digest,
                probe_index=fp.probe_index,
                sent_prompt_digest=fp.prompt_digest,
                tokens=fast_r.tokens,
                ready_context=fast_r.ready_context,
                prompt_tokens=fast_r.prompt_tokens,
                prompt_ms=fast_r.prompt_ms,
                decode_ms=fast_r.decode_ms,
                finish=fast_r.finish,
                rid=fast_r.rid,
                session_id=live_fast_recall_sid,
                request_seq=seq_i,
            )
            rep_rec = _make_recall_response_record(
                origin=eff_origin,
                lane="repeatable",
                model_id=canonical,
                topology_id=topo.topology_id,
                kv_format=kv,
                checkpoint_id=live_ckpt_id,
                command_digest=live_cmd_digest,
                probe_index=fp.probe_index,
                sent_prompt_digest=fp.prompt_digest,
                tokens=rep_r.tokens,
                ready_context=rep_r.ready_context,
                prompt_tokens=rep_r.prompt_tokens,
                prompt_ms=rep_r.prompt_ms,
                decode_ms=rep_r.decode_ms,
                finish=rep_r.finish,
                rid=rep_r.rid,
                session_id=live_rep_recall_sid,
                request_seq=seq_i,
            )
            live_fast_rids.append(fast_rec.response_id)
            live_rep_rids.append(rep_rec.response_id)
            cases.append(
                Recall2334Case(
                    probe_index=fp.probe_index,
                    context_tokens=fast_r.prompt_tokens,
                    needle_position=fp.needle_position,
                    expected_tokens=ground_truth,
                    actual_tokens=fast_r.tokens,
                    matched=(fast_ok and rep_ok),
                    latency_ms=lat_ms,
                    repeatable_tokens=rep_r.tokens,
                    repeatable_matched=rep_ok,
                    sent_prompt_digest=fp.prompt_digest,
                    key_tokens=fp.key_tokens,
                    query_tokens=fp.query_tokens,
                    model_id=canonical,
                    case_origin=eff_origin,
                    fast_response_id=fast_rec.response_id,
                    repeatable_response_id=rep_rec.response_id,
                    kv_format=frozen_recall_plan.kv_format,
                    kv_tail_tokens=frozen_recall_plan.kv_tail_tokens,
                    checkpoint_id=live_ckpt_id,
                    command_digest=live_cmd_digest,
                    fast_ready_context=fast_r.ready_context,
                    repeatable_ready_context=rep_r.ready_context,
                    fast_response_record=fast_rec,
                    repeatable_response_record=rep_rec,
                )
            )
        hw_fast_recall = validate_serve_hardware_and_model(
            recall_fast[0],
            expected_model_id=canonical,
            expected_topology=topo,
            expected_gpus=eff_gpu_tuple,
            expected_backend=backend,
            expected_kv=kv,
            repeatable=False,
            host_gpus=host_gpus,
            probe_host_on_empty_vram=probe_host_on_empty_vram,
            env=env,
            checkpoint_meta=ckpt_meta,
            expected_serve_cmd=fast_cmd,
            cmd_prefix_len=cmd_prefix_len,
            release_evidence=eff_release,
            has_bound_final_nextn=has_bound_final_nextn,
            checkpoint_id=live_ckpt_id,
            session_id=live_fast_recall_sid,
            ordered_response_ids=live_fast_rids,
        )
        session_hw_vals.append(("fast_recall", hw_fast_recall))
        hw_rep_recall = validate_serve_hardware_and_model(
            recall_rep[0],
            expected_model_id=canonical,
            expected_topology=topo,
            expected_gpus=eff_gpu_tuple,
            expected_backend=backend,
            expected_kv=kv,
            repeatable=True,
            host_gpus=host_gpus,
            probe_host_on_empty_vram=probe_host_on_empty_vram,
            env=env,
            checkpoint_meta=ckpt_meta,
            expected_serve_cmd=rep_cmd,
            cmd_prefix_len=cmd_prefix_len,
            release_evidence=eff_release,
            has_bound_final_nextn=has_bound_final_nextn,
            checkpoint_id=live_ckpt_id,
            session_id=live_rep_recall_sid,
            ordered_response_ids=live_rep_rids,
        )
        session_hw_vals.append(("repeatable_recall", hw_rep_recall))
        recall_verdict = evaluate_recall_2334(
            cases,
            topology_id=topo.topology_id,
            context_tokens=int(recall_context),
            kv_format=kv,
            required_probes=DEFAULT_RECALL_2334_PROBES if not smoke_mode else len(frozen_recall_plan.probes),
            frozen_plan=frozen_recall_plan,
            release_evidence=eff_release,
            recall_origin=eff_origin,
            model_id=canonical,
            checkpoint_id=live_ckpt_id,
            command_digest=live_cmd_digest,
            fast_session_id=live_fast_recall_sid,
            repeatable_session_id=live_rep_recall_sid,
        )
    else:
        recall_verdict = not_run_recall_2334(
            topology_id=topo.topology_id,
            context_tokens=recall_context,
            kv_format=kv,
            model_id=canonical,
        )

    # R2-P0-01: propagate weakest hardware & variant verification across ALL sessions.
    comb_vram_ok, comb_vram_src, comb_var_ok, comb_var_src, sess_hw_dict = _combine_hardware_validations(
        session_hw_vals
    )

    spec_info = str(tg128_res.info.get("spec", "off")).strip()
    mtp_info = tg128_res.info.get("mtp", 0)
    lookup_info = tg128_res.info.get("lookup", 0)
    req_draft_label, _ = _infer_requested_drafting(fast_cmd, prefix_len=cmd_prefix_len, model_id=canonical)
    draft_enabled = (
        (tg128_res.drafts_offered > 0)
        or (spec_info.lower() not in ("", "off", "none"))
        or (mtp_info == 1)
        or (lookup_info == 1)
    )
    source_offers: Dict[str, int] = {}
    if "ds_offered" in tg128_res.dp_fields and type(tg128_res.dp_fields["ds_offered"]) is int:  # noqa: E721
        source_offers["ds_offered"] = int(tg128_res.dp_fields["ds_offered"])
    if "lk_offered" in tg128_res.dp_fields and type(tg128_res.dp_fields["lk_offered"]) is int:  # noqa: E721
        source_offers["lk_offered"] = int(tg128_res.dp_fields["lk_offered"])

    entry = evaluate_ceiling_entry(
        canonical,
        topo,
        fast_cmd,
        delivered_p512_tps=p512_res.prefill_tps,
        delivered_tg128_tps=tg128_res.decode_tps,
        ceiling=ceil,
        repeatable_parity=parity,
        target_ceiling_pct=target_pct,
        draft_enabled=draft_enabled,
        draft_mode=spec_info if draft_enabled else "off",
        drafts_accepted=tg128_res.drafts_accepted,
        drafts_offered=tg128_res.drafts_offered,
        draft_requested=req_draft_label,
        draft_configured=spec_info or "off",
        draft_source_offers=source_offers or None,
        end_token_policy=_infer_end_token_policy(fast_cmd, prefix_len=cmd_prefix_len),
        vram_verified=comb_vram_ok,
        vram_source=comb_vram_src,
        entry_origin=eff_origin,
        variant_verified=comb_var_ok,
        variant_source=comb_var_src,
        session_hardware_verification=sess_hw_dict,
        recall_2334=recall_verdict,
        enforce_ceiling=(not smoke_mode),
        smoke_mode=smoke_mode,
        release_evidence=(not smoke_mode),
        cmd_prefix_len=cmd_prefix_len,
        shipping_parity_verified=shipping_parity_verified,
        shipping_parity_ratio=shipping_parity_ratio,
        shipping_parity_evidence=shipping_parity_evidence,
    )
    return build_ceiling_report(
        [entry],
        mode=eff_origin,
        target_ceiling_pct=target_pct,
        require_all_models=require_all_models,
    )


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
    abba_order = ["legacy", "core", "core", "legacy"]
    masked_specs = (
        ("qwen4moe", "p512", 1000.0, 1200.0),
        ("ik2", "p4096", 1000.0, 1180.0),
        ("nemochonk", "tg128_draft_off", 100.0, 118.0),
        ("glm53", "tg128_draft_on", 100.0, 120.0),
        ("ds4", "par4", 200.0, 238.0),
        ("hy4", "p32768", 1000.0, 985.0),
    )
    masked_payload = {
        "pattern": "abba",
        "rounds": 2,
        "cells": [
            {
                "model": m_id,
                "cell_id": c_id,
                "legacy_samples": [leg_s, leg_s],
                "core_samples": [cor_s, cor_s],
                "run_order": list(abba_order),
            }
            for m_id, c_id, leg_s, cor_s in masked_specs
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

    # 5. Verify v2 6-topology ceiling dry-run, verified --serve flags, and #2334 10/10 recall.
    c_rep = run_6topo_ceiling_dry_run(require_all_models=True)
    assert c_rep.passed, f"expected 6-topology ceiling dry-run pass, got {c_rep.failing_entries}"
    assert len(c_rep.models_evaluated) == 6
    assert len(c_rep.topologies_evaluated) == len(CANONICAL_TOPOLOGY_IDS)
    c_rep_missing = run_6topo_ceiling_dry_run(models=("qwen4moe",), require_all_models=True)
    assert not c_rep_missing.passed and len(c_rep_missing.missing_models) == 5
    for bad_flag in ("--port", "--tp", "--bench"):
        try:
            validate_maya_core_serve_cmd(["maya-core", "--serve", "--model", "m.gguf", bad_flag, "1"])
        except ValueError:
            pass
        else:
            raise AssertionError(f"forbidden flag {bad_flag} must be rejected")
    try:
        validate_maya_core_serve_cmd(["maya-core", "--serve", "--model", "m.gguf", "--drafting", "dspark"])
    except ValueError:
        pass
    else:
        raise AssertionError("--drafting dspark must be rejected")

    print("cutover_bench_gate selftest: PASS (ABBA/ABAB, 6 launch models, 6-topo ceiling, #2334 recall, JSON+MD)")
    return 0


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Alternating --bench --compare speed parity gate and v2 6-topology ceiling harness."
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--selftest", action="store_true", help="Run built-in deterministic self-tests")
    mode.add_argument("--dry-run", action="store_true", help="Run simulated alternating rounds across cells")
    mode.add_argument("--input-json", type=Path, help="Replay recorded cell measurements from a JSON file")
    mode.add_argument("--config", type=Path, help="Live benchmark configuration JSON")
    mode.add_argument(
        "--ceiling-dry-run",
        action="store_true",
        help="Run simulated 6-topology x 6-model hardware ceiling and #2334 recall sweep",
    )
    mode.add_argument(
        "--ceiling-live",
        action="store_true",
        help="Run live maya-core --serve ceiling, 128/128 repeatable parity, and optional #2334 recall",
    )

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
        "--topologies",
        default="",
        help="Comma-separated NVIDIA topologies for --ceiling-dry-run (default: all 6 groups)",
    )
    ap.add_argument(
        "--target-ceiling-pct",
        type=float,
        default=DEFAULT_CEILING_TARGET_PCT,
        help="Minimum percent of theoretical hardware ceiling required (default: 80.0)",
    )
    ap.add_argument("--binary", type=str, help="Path to maya-core binary for --ceiling-live (preserves ./relative)")
    ap.add_argument("--model-path", type=Path, help="Path to model file/dir for --ceiling-live")
    ap.add_argument("--model-id", default="qwen4moe", help="Canonical model id for --ceiling-live (default: qwen4moe)")
    ap.add_argument(
        "--topology",
        default="1x_rtx5060ti",
        help="NVIDIA topology id for --ceiling-live (default: 1x_rtx5060ti)",
    )
    ap.add_argument("--backend", default="cuda", help="maya-core --backend for --ceiling-live (default: cuda)")
    ap.add_argument("--gpus", default="", help="Comma-separated GPU ids for --ceiling-live (default: topology devices)")
    ap.add_argument("--max-context", type=int, default=2048, help="maya-core --max-context for --ceiling-live")
    ap.add_argument("--kv", default="q8", help="maya-core --kv format for --ceiling-live (default: q8)")
    ap.add_argument("--profile", type=Path, help="Optional maya-core --profile path for --ceiling-live")
    ap.add_argument("--drafting", default="", help="Optional maya-core --drafting mode for --ceiling-live")
    ap.add_argument("--smoke", action="store_true", help="Smoke mode for tiny fixtures (verifies protocol, ceiling pct, 128/128 parity)")
    ap.add_argument("--recall-2334", action="store_true", help="Run #2334 10-probe end-of-list recall check in --ceiling-live")
    ap.add_argument("--recall-context", type=int, default=DEFAULT_RECALL_2334_CONTEXT, help="#2334 recall context length (default: 468000)")
    ap.add_argument(
        "--bw-basis",
        choices=("measured_calibration", "spec_sheet"),
        default="measured_calibration",
        help="Bandwidth basis for ceiling grading (default: measured_calibration)",
    )
    ap.add_argument("--timeout-s", type=float, default=600.0, help="Default session/long-request timeout in seconds for --ceiling-live (default: 600)")
    ap.add_argument("--request-timeout-s", type=float, default=None, help="Per-request timeout in seconds for long prompts / 468K recall (default: --timeout-s)")
    ap.add_argument("--startup-timeout-s", type=float, default=None, help="Engine startup timeout in seconds waiting for READY (default: --timeout-s)")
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
    selected_topos = _split_csv(args.topologies) if args.topologies else None

    try:
        if args.ceiling_dry_run or args.ceiling_live:
            if args.ceiling_dry_run:
                c_report = run_6topo_ceiling_dry_run(
                    models=selected_models or LAUNCH_MODELS,
                    topology_ids=selected_topos or CANONICAL_TOPOLOGY_IDS,
                    target_ceiling_pct=args.target_ceiling_pct,
                    require_all_models=args.require_all_models,
                    bw_basis=args.bw_basis,
                )
            else:
                if args.binary is None or args.model_path is None:
                    raise ValueError("--ceiling-live requires both --binary and --model-path")
                c_report = run_6topo_ceiling_live(
                    binary=args.binary,
                    model_path=args.model_path,
                    model_id=args.model_id,
                    topology_id=args.topology,
                    backend=args.backend,
                    gpus=args.gpus or None,
                    max_context=args.max_context,
                    kv=args.kv,
                    profile_path=args.profile,
                    drafting=args.drafting or None,
                    target_ceiling_pct=args.target_ceiling_pct,
                    smoke_mode=args.smoke,
                    run_recall_2334=args.recall_2334,
                    recall_context=args.recall_context,
                    require_all_models=args.require_all_models,
                    timeout_s=args.timeout_s,
                    startup_timeout_s=args.startup_timeout_s,
                    per_request_timeout_s=args.request_timeout_s,
                    bw_basis=args.bw_basis,
                )
            json_text = format_ceiling_json_report(c_report)
            md_text = format_ceiling_markdown_report(c_report)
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
            return 0 if c_report.passed else 1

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
    except (OSError, ValueError, RuntimeError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"cutover_bench_gate: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
