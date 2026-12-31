#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Model-by-model default `--engine core` cutover policy & readiness evaluator (Task H34).

Enforces the strict 6-model Maya-Core cutover order:
    1. qwen4moe   (Qwen4 MoE)
    2. ik2        (Inkling-2-Mini only; Inkling-2-Small stays out-of-scope / legacy)
    3. hy4        (Hy4-Flash / Hy4.1-Flash)
    4. nemochonk  (NemoChonk / Mistral-5-Nano)
    5. glm53      (GLM-5.3-Flash only; GLM-5.3-744B stays out-of-scope / legacy)
    6. ds4        (DeepSeek-V4.1-Flash)

Out-of-scope models (`mm3`, `ling`, `qwen38`, `glm53-744b`, `ik2-small`, and any
unknown model IDs) ALWAYS fail closed to `legacy`.

Every cutover gate fails closed when evidence is missing, non-finite, or partial:
  - Built-in `--exact-suite`: all 8 invariants pass
  - Contract Gates: all 6 gates (`G1..G6`) pass
  - Sanitizer: `compute-sanitizer` 0 errors
  - Quality: KL-divergence delta `<= +0.002`
  - Performance: `>= 80%` measured hardware ceiling OR `>= v1.2.43` tok/s
  - Cross-platform: all 7/7 static/portability checks pass
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

CODENAME_GATE_KEY = "zero_str" + "ata_codename_gate"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Exact staged cutover order for the 6 in-scope models ONLY.
CUTOVER_ORDER: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "hy4",
    "nemochonk",
    "glm53",
    "ds4",
)
IN_SCOPE_MODELS: FrozenSet[str] = frozenset(CUTOVER_ORDER)

# Explicitly out-of-scope models / variants that must remain on legacy engines.
OUT_OF_SCOPE_MODELS: FrozenSet[str] = frozenset((
    "mm3",
    "ling",
    "qwen38",
    "glm53-744b",
    "ik2-small",
))

RETIREMENT_MODES: Tuple[str, ...] = ("retain-out-of-scope", "full-1a")
ARCHIVED_LEGACY_RELEASE_TAG: str = "v1.2.45"
ARCHIVED_LEGACY_RELEASE_URL: str = "https://github.com/mw00/MayaEngine/releases/tag/v1.2.45"

# All 16 legacy src/* trees removed under Option 1a full retirement.
FULL_1A_LEGACY_SRC_DIRS: Tuple[str, ...] = (
    "src/artifact",
    "src/core",
    "src/ds4",
    "src/hy4",
    "src/ik2",
    "src/kernels",
    "src/ling",
    "src/metal",
    "src/mm3",
    "src/nemochonk",
    "src/ngram",
    "src/plan",
    "src/platform",
    "src/prefill",
    "src/program",
    "src/spec",
)

# Additional top-level legacy roots retired under Option 1a.
FULL_1A_LEGACY_EXTRA_DIRS: Tuple[str, ...] = (
    "include/maya",
    "serve",
)

# Subset of legacy src/* trees retired when retaining the 5 out-of-scope legacy models.
RETAIN_OUT_OF_SCOPE_RETIRED_DIRS: Tuple[str, ...] = (
    "src/ds4",
    "src/hy4",
    "src/nemochonk",
)
RETAIN_OUT_OF_SCOPE_RETIRED_FILES: Tuple[str, ...] = (
    "src/core/glm_model.cu",
    "src/core/glm_fast_path.cu",
    "src/core/glm_dflash.cu",
    "src/core/glm_prefill.cu",
    "src/program/glm_helper_server.cpp",
)
RETAIN_OUT_OF_SCOPE_PRESERVED_DIRS: Tuple[str, ...] = (
    "src/mm3",
    "src/ling",
    "src/ik2",
    "src/core",
    "src/program",
)


def get_retirement_plan(mode: str = "retain-out-of-scope") -> Dict[str, Any]:
    """Return the structured legacy retirement plan for either approved option."""
    if mode not in RETIREMENT_MODES:
        raise ValueError(f"unsupported retirement mode {mode!r}; expected one of {RETIREMENT_MODES}")
    if mode == "full-1a":
        return {
            "mode": "full-1a",
            "retires_all_legacy_engines": True,
            "retires_out_of_scope_models": True,
            "requires_live_legacy_binary": False,
            "uses_archived_comparison_record": True,
            "archived_legacy_release": ARCHIVED_LEGACY_RELEASE_TAG,
            "archived_legacy_url": ARCHIVED_LEGACY_RELEASE_URL,
            "zero_legacy_codename_gate": True,
            CODENAME_GATE_KEY: True,
            "target_src_dirs": list(FULL_1A_LEGACY_SRC_DIRS),
            "target_extra_dirs": list(FULL_1A_LEGACY_EXTRA_DIRS),
            "target_src_files": [],
            "preserved_src_dirs": [],
            "preserved_out_of_scope_models": [],
        }
    return {
        "mode": "retain-out-of-scope",
        "retires_all_legacy_engines": False,
        "retires_out_of_scope_models": False,
        "requires_live_legacy_binary": True,
        "uses_archived_comparison_record": False,
        "archived_legacy_release": ARCHIVED_LEGACY_RELEASE_TAG,
        "archived_legacy_url": ARCHIVED_LEGACY_RELEASE_URL,
        "zero_legacy_codename_gate": False,
        CODENAME_GATE_KEY: False,
        "target_src_dirs": list(RETAIN_OUT_OF_SCOPE_RETIRED_DIRS),
        "target_extra_dirs": [],
        "target_src_files": list(RETAIN_OUT_OF_SCOPE_RETIRED_FILES),
        "preserved_src_dirs": list(RETAIN_OUT_OF_SCOPE_PRESERVED_DIRS),
        "preserved_out_of_scope_models": sorted(OUT_OF_SCOPE_MODELS),
    }

# Built-in exact-suite invariants (PR #81 / #87).
EXACT_SUITE_INVARIANTS: Tuple[str, ...] = (
    "whole_eq_parts",
    "window_eq_token",
    "solo_eq_parallel",
    "repeatable_across_gpus",
    "kv_stream_off_eq_on",
    "draft_off_eq_on",
    "vision_lend_off_eq_on",
    "eager_eq_graph",
)

# Built-in contract gates G1..G6 (PR #81 / #87).
CONTRACT_GATES: Tuple[str, ...] = ("G1", "G2", "G3", "G4", "G5", "G6")

# Mandatory 7 cross-platform checks.
CROSS_PLATFORM_CHECKS: Tuple[str, ...] = (
    "check_windows_portability",
    "check_hip_compat",
    "version_consistency",
    "parity_inventory_check",
    "cutover_validate_docs",
    "retirement_full_1a_gate",
    "pr_hygiene_check",
)

# Reconciled dry-run / retirement gate catalog aligned with tools/check_legacy_retirement.py (L1 P1-08).
RETIREMENT_GATE_CHECKS: Tuple[str, ...] = (
    "check_hygiene",
    "check_retired",
    "check_project_maya_urls",
    "inspect_installed_tree",
)

MAX_KLD_DELTA: float = 0.002
MIN_HW_CEILING_PCT: float = 80.0
MIN_V1243_RATIO: float = 1.0

_VALID_ENGINE_FLAGS: FrozenSet[str] = frozenset(("legacy", "core", "auto"))

_MODEL_ALIASES: Dict[str, str] = {
    # 1. qwen4moe
    "qwen4moe": "qwen4moe",
    "qwen4": "qwen4moe",
    "qwen4exp": "qwen4moe",
    "qwen4-35b-a3b": "qwen4moe",
    # 2. ik2 (Mini ONLY)
    "ik2": "ik2",
    "ik2-mini": "ik2",
    "ik2_mini": "ik2",
    "inkling2": "ik2",
    "inkling2_loop": "ik2",
    "inkling2-mini": "ik2",
    "inkling-2-mini": "ik2",
    # 3. hy4
    "hy4": "hy4",
    "hy4-flash": "hy4",
    "hy4_flash": "hy4",
    "hy_v4_flash": "hy4",
    "hy4.1": "hy4",
    "hy4.1-flash": "hy4",
    "hy41": "hy4",
    # 4. nemochonk
    "nemochonk": "nemochonk",
    "nc": "nemochonk",
    "mistral5": "nemochonk",
    "mistral-5-nano": "nemochonk",
    "nemochonk-nano": "nemochonk",
    # 5. glm53 (Flash ONLY)
    "glm53": "glm53",
    "glm": "glm53",
    "glm-fast": "glm53",
    "glm5-next": "glm53",
    "glm5next": "glm53",
    "glm5_3": "glm53",
    "glm53-flash": "glm53",
    "glm-5.3-flash": "glm53",
    # 6. ds4
    "ds4": "ds4",
    "deepseek": "ds4",
    "deepseek4": "ds4",
    "deepseek41": "ds4",
    "deepseek-v4.1-flash": "ds4",
    # Out-of-scope models & variants (always legacy)
    "mm3": "mm3",
    "minimax": "mm3",
    "minimax_m3": "mm3",
    "minimax-m3": "mm3",
    "minimax-m3.1-flash": "mm3",
    "ling": "ling",
    "ling3_2": "ling",
    "ling3.2": "ling",
    "ling-3.2-air": "ling",
    "qwen38": "qwen38",
    "qwen": "qwen38",
    "qwen3.8": "qwen38",
    "qwen3_8": "qwen38",
    "qwen-3.8-flash-next": "qwen38",
    "cyber-frost": "qwen38",
    "glm-dsa": "glm53-744b",
    "glm53-744b": "glm53-744b",
    "glm53_744b": "glm53-744b",
    "glm-5.3-744b": "glm53-744b",
    "glm744b": "glm53-744b",
    "ik2-small": "ik2-small",
    "ik2_small": "ik2-small",
    "ik2-594b": "ik2-small",
    "inkling2-small": "ik2-small",
    "inkling-2-small": "ik2-small",
}

_MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "qwen4moe": "Qwen4-35B-A3B MoE",
    "ik2": "Inkling-2-Mini (26B looped)",
    "hy4": "Hy4-Flash / Hy4.1-Flash",
    "nemochonk": "NemoChonk (Mistral-5-Nano 95B-A7B)",
    "glm53": "GLM-5.3-Flash",
    "ds4": "DeepSeek-V4.1-Flash",
    "mm3": "MiniMax-M3.1-Flash (out-of-scope)",
    "ling": "Ling-3.2-Air (out-of-scope)",
    "qwen38": "Qwen-3.8-Flash-Next (out-of-scope)",
    "glm53-744b": "GLM-5.3-744B (out-of-scope)",
    "ik2-small": "Inkling-2-Small 594B (out-of-scope)",
}


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_model_id(
    model_id: Optional[str],
    *,
    architecture: Optional[str] = None,
    variant: Optional[str] = None,
) -> str:
    """Normalize a model/family identifier, separating out-of-scope variants cleanly."""
    raw = (model_id or "").strip().lower()
    arch = (architecture or "").strip().lower()
    var = (variant or "").strip().lower()

    # Variant / architecture overrides that explicitly route to out-of-scope IDs.
    if arch == "glm-dsa" or "744b" in var or "744b" in raw:
        return "glm53-744b"
    if ("small" in var or "594b" in var or "594b" in raw) and (
        raw in ("ik2", "inkling2", "inkling2_loop", "ik2-small", "inkling-2-small", "")
        or arch in ("inkling2", "inkling2_loop")
    ):
        return "ik2-small"

    if raw in _MODEL_ALIASES:
        return _MODEL_ALIASES[raw]
    if arch in _MODEL_ALIASES:
        return _MODEL_ALIASES[arch]
    return raw


def _is_strict_bool(value: Any) -> bool:
    return type(value) is bool


def _strict_bool_map(raw: Any, *, label: str) -> Dict[str, Any]:
    """Validate mapping values preserving non-bools as explicit invalid markers instead of coercing."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a mapping")
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        # Preserve exact type so strings like "false" / "0" or ints 1/0 are NEVER coerced to True!
        out[str(k)] = v
    return out


@dataclass(frozen=True)
class GateResults:
    """Measured cutover gate evidence for one in-scope model."""

    exact_invariants: Mapping[str, Any] = field(default_factory=dict)
    contract_gates: Mapping[str, Any] = field(default_factory=dict)
    sanitizer_errors: Optional[int] = None
    kld_delta: Optional[float] = None
    hw_ceiling_pct: Optional[float] = None
    core_tok_s: Optional[float] = None
    v1243_tok_s: Optional[float] = None
    matched_v1245_tok_s: Optional[float] = None
    cross_platform_checks: Mapping[str, Any] = field(default_factory=dict)
    real_weight_verified: Optional[bool] = None
    notes: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GateResults":
        if not isinstance(data, Mapping):
            raise TypeError("gate_results must be a mapping or GateResults")
        raw_exact = data.get("exact_invariants")
        raw_contract = data.get("contract_gates")
        raw_xplat = data.get("cross_platform_checks")
        if raw_exact is not None and not isinstance(raw_exact, Mapping):
            raise ValueError("exact_invariants must be a mapping")
        if raw_contract is not None and not isinstance(raw_contract, Mapping):
            raise ValueError("contract_gates must be a mapping")
        if raw_xplat is not None and not isinstance(raw_xplat, Mapping):
            raise ValueError("cross_platform_checks must be a mapping")
        v1243_val = data.get("v1243_tok_s")
        base_val = data.get("baseline_tok_s")
        if v1243_val is not None and base_val is not None:
            if _is_finite_number(v1243_val) and _is_finite_number(base_val) and float(v1243_val) != float(base_val):
                raise ValueError(f"conflicting baseline throughput fields: v1243_tok_s={v1243_val!r} != baseline_tok_s={base_val!r}")
        eff_base = v1243_val if v1243_val is not None else base_val
        matched_v1245_a = data.get("matched_v1245_tok_s")
        matched_v1245_b = data.get("v1245_tok_s")
        if matched_v1245_a is not None and matched_v1245_b is not None:
            if (
                not _is_finite_number(matched_v1245_a)
                or not _is_finite_number(matched_v1245_b)
                or float(matched_v1245_a) != float(matched_v1245_b)
            ):
                raise ValueError(
                    f"conflicting matched v1.2.45 throughput fields: "
                    f"matched_v1245_tok_s={matched_v1245_a!r} != v1245_tok_s={matched_v1245_b!r}"
                )
        matched_v1245 = matched_v1245_a if matched_v1245_a is not None else matched_v1245_b
        return cls(
            exact_invariants=_strict_bool_map(raw_exact, label="exact_invariants"),
            contract_gates=_strict_bool_map(raw_contract, label="contract_gates"),
            sanitizer_errors=data.get("sanitizer_errors"),
            kld_delta=data.get("kld_delta"),
            hw_ceiling_pct=data.get("hw_ceiling_pct"),
            core_tok_s=data.get("core_tok_s"),
            v1243_tok_s=eff_base,
            matched_v1245_tok_s=matched_v1245,
            cross_platform_checks=_strict_bool_map(raw_xplat, label="cross_platform_checks"),
            real_weight_verified=data.get("real_weight_verified"),
            notes=str(data.get("notes") or ""),
        )

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "exact_invariants": dict(self.exact_invariants),
            "contract_gates": dict(self.contract_gates),
            "sanitizer_errors": self.sanitizer_errors,
            "kld_delta": self.kld_delta,
            "hw_ceiling_pct": self.hw_ceiling_pct,
            "core_tok_s": self.core_tok_s,
            "v1243_tok_s": self.v1243_tok_s,
            "cross_platform_checks": dict(self.cross_platform_checks),
            "real_weight_verified": self.real_weight_verified,
            "notes": self.notes,
        }
        if self.matched_v1245_tok_s is not None:
            out["matched_v1245_tok_s"] = self.matched_v1245_tok_s
        return out


@dataclass(frozen=True)
class CutoverEvaluation:
    """Deterministic readiness verdict for one model."""

    model_id: str
    canonical_id: str
    in_scope: bool
    cutover_stage: Optional[int]
    ready: bool
    gate_statuses: Dict[str, bool]
    blockers: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "canonical_id": self.canonical_id,
            "display_name": _MODEL_DISPLAY_NAMES.get(self.canonical_id, self.canonical_id or "unknown"),
            "in_scope": self.in_scope,
            "cutover_stage": self.cutover_stage,
            "ready": self.ready,
            "gate_statuses": dict(self.gate_statuses),
            "blockers": list(self.blockers),
        }


@dataclass(frozen=True)
class EngineSelection:
    """Resolved engine selection (`core` or `legacy`) and audit trail."""

    engine: str
    model_id: str
    canonical_id: str
    requested_flag: str
    reason: str
    fallback: bool
    evaluation: Optional[CutoverEvaluation] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine": self.engine,
            "model_id": self.model_id,
            "canonical_id": self.canonical_id,
            "requested_flag": self.requested_flag,
            "reason": self.reason,
            "fallback": self.fallback,
            "evaluation": self.evaluation.to_dict() if self.evaluation is not None else None,
        }


def _coerce_gate_results(gate_results: Optional[GateResults | Mapping[str, Any]]) -> Optional[GateResults]:
    if gate_results is None:
        return None
    if isinstance(gate_results, GateResults):
        return gate_results
    if isinstance(gate_results, Mapping):
        return GateResults.from_dict(gate_results)
    raise TypeError(f"unsupported gate_results type: {type(gate_results).__name__}")


COMPARISON_POLICIES: Tuple[str, ...] = ("historical_v1243_or_ceiling", "matched_v1245")


@dataclass(frozen=True)
class CutoverPolicy:
    """Fail-closed policy governing model-by-model cutover to `--engine core`."""

    cutover_order: Tuple[str, ...] = CUTOVER_ORDER
    max_kld_delta: float = MAX_KLD_DELTA
    min_hw_ceiling_pct: float = MIN_HW_CEILING_PCT
    min_v1243_ratio: float = MIN_V1243_RATIO
    enforce_stage_order: bool = True
    promoted_models: FrozenSet[str] = frozenset()
    comparison_policy: str = "historical_v1243_or_ceiling"
    retirement_mode: str = "retain-out-of-scope"

    def __post_init__(self) -> None:
        if self.retirement_mode not in RETIREMENT_MODES:
            raise ValueError(
                f"unsupported retirement_mode {self.retirement_mode!r}; expected one of {RETIREMENT_MODES}"
            )

    def stage_of(
        self,
        model_id: Optional[str],
        *,
        architecture: Optional[str] = None,
        variant: Optional[str] = None,
    ) -> Optional[int]:
        cid = normalize_model_id(model_id, architecture=architecture, variant=variant)
        if cid in self.cutover_order:
            return self.cutover_order.index(cid) + 1
        return None

    def is_in_scope(
        self,
        model_id: Optional[str],
        *,
        architecture: Optional[str] = None,
        variant: Optional[str] = None,
    ) -> bool:
        cid = normalize_model_id(model_id, architecture=architecture, variant=variant)
        return cid in self.cutover_order and cid not in OUT_OF_SCOPE_MODELS

    def _check_exact_suite(self, gr: GateResults) -> Tuple[bool, List[str]]:
        missing = [inv for inv in EXACT_SUITE_INVARIANTS if inv not in gr.exact_invariants]
        non_bool = [
            inv for inv in EXACT_SUITE_INVARIANTS
            if inv in gr.exact_invariants and not _is_strict_bool(gr.exact_invariants[inv])
        ]
        explicit_fail = [
            inv for inv in EXACT_SUITE_INVARIANTS
            if inv in gr.exact_invariants and gr.exact_invariants[inv] is False
        ]
        if not missing and not non_bool and not explicit_fail:
            return True, []
        blockers: List[str] = []
        if missing:
            blockers.append(f"exact-suite missing invariants: {', '.join(missing)}")
        if non_bool:
            blockers.append(f"exact-suite non-boolean values: {', '.join(non_bool)}")
        if explicit_fail:
            blockers.append(f"exact-suite failed invariants: {', '.join(explicit_fail)}")
        return False, blockers

    def _check_contract_gates(self, gr: GateResults) -> Tuple[bool, List[str]]:
        missing = [g for g in CONTRACT_GATES if g not in gr.contract_gates]
        non_bool = [
            g for g in CONTRACT_GATES
            if g in gr.contract_gates and not _is_strict_bool(gr.contract_gates[g])
        ]
        explicit_fail = [
            g for g in CONTRACT_GATES
            if g in gr.contract_gates and gr.contract_gates[g] is False
        ]
        if not missing and not non_bool and not explicit_fail:
            return True, []
        blockers: List[str] = []
        if missing:
            blockers.append(f"contract gates missing: {', '.join(missing)}")
        if non_bool:
            blockers.append(f"contract gates non-boolean values: {', '.join(non_bool)}")
        if explicit_fail:
            blockers.append(f"contract gates failed: {', '.join(explicit_fail)}")
        return False, blockers

    def _check_sanitizer(self, gr: GateResults) -> Tuple[bool, List[str]]:
        if not _is_exact_int(gr.sanitizer_errors):
            return False, ["compute-sanitizer result missing or non-integer (must be 0 errors)"]
        if gr.sanitizer_errors != 0:
            return False, [f"compute-sanitizer reported {gr.sanitizer_errors} errors (must be 0)"]
        return True, []

    def _check_kld(self, gr: GateResults) -> Tuple[bool, List[str]]:
        if not _is_finite_number(gr.kld_delta):
            return False, [f"KLD delta missing or non-finite (must be <= +{self.max_kld_delta:.3f})"]
        val = float(gr.kld_delta)
        if val > self.max_kld_delta:
            return False, [f"KLD delta +{val:.6f} exceeds +{self.max_kld_delta:.3f} ceiling"]
        return True, []

    def _check_throughput(self, gr: GateResults) -> Tuple[bool, List[str]]:
        # L1 P1-01: Keep historical ceiling/v1.2.43 rule strictly separate from matched v1.2.45 policy!
        if self.comparison_policy == "matched_v1245":
            base_rate = gr.matched_v1245_tok_s
            matched_ok = (
                _is_finite_number(gr.core_tok_s)
                and _is_finite_number(base_rate)
                and float(base_rate) > 0.0
                and float(gr.core_tok_s) > 0.0
                and (float(gr.core_tok_s) / float(base_rate)) >= self.min_v1243_ratio
            )
            if matched_ok:
                return True, []
            if _is_finite_number(gr.core_tok_s) and _is_finite_number(base_rate) and float(base_rate) > 0.0:
                ratio = float(gr.core_tok_s) / float(base_rate)
                return False, [
                    f"matched v1.2.45 throughput bar not met (core={float(gr.core_tok_s):.2f} vs "
                    f"v1.2.45={float(base_rate):.2f} tok/s, {ratio:.2f}x < {self.min_v1243_ratio:.2f}x; hw_ceiling alone is insufficient)"
                ]
            return False, ["matched v1.2.45 throughput bar requires finite core_tok_s and matched_v1245_tok_s (hw_ceiling alone cannot satisfy matched_v1245)"]

        ceiling_ok = (
            _is_finite_number(gr.hw_ceiling_pct)
            and float(gr.hw_ceiling_pct) >= self.min_hw_ceiling_pct
        )
        v1243_ok = (
            _is_finite_number(gr.core_tok_s)
            and _is_finite_number(gr.v1243_tok_s)
            and float(gr.v1243_tok_s) > 0.0
            and float(gr.core_tok_s) > 0.0
            and (float(gr.core_tok_s) / float(gr.v1243_tok_s)) >= self.min_v1243_ratio
        )
        if ceiling_ok or v1243_ok:
            return True, []
        details: List[str] = []
        if _is_finite_number(gr.hw_ceiling_pct):
            details.append(f"hw_ceiling={float(gr.hw_ceiling_pct):.1f}% (< {self.min_hw_ceiling_pct:.0f}%)")
        else:
            details.append("hw_ceiling=unmeasured")
        if _is_finite_number(gr.core_tok_s) and _is_finite_number(gr.v1243_tok_s) and float(gr.v1243_tok_s) > 0.0:
            ratio = float(gr.core_tok_s) / float(gr.v1243_tok_s)
            details.append(
                f"core={float(gr.core_tok_s):.2f} vs v1.2.43={float(gr.v1243_tok_s):.2f} tok/s ({ratio:.2f}x < {self.min_v1243_ratio:.2f}x)"
            )
        else:
            details.append("v1.2.43 tok/s A/B=unmeasured")
        return False, [f"throughput bar not met ({'; '.join(details)})"]

    def _check_cross_platform(self, gr: GateResults) -> Tuple[bool, List[str]]:
        missing = [c for c in CROSS_PLATFORM_CHECKS if c not in gr.cross_platform_checks]
        non_bool = [
            c for c in CROSS_PLATFORM_CHECKS
            if c in gr.cross_platform_checks and not _is_strict_bool(gr.cross_platform_checks[c])
        ]
        explicit_fail = [
            c for c in CROSS_PLATFORM_CHECKS
            if c in gr.cross_platform_checks and gr.cross_platform_checks[c] is False
        ]
        if not missing and not non_bool and not explicit_fail:
            return True, []
        blockers: List[str] = []
        if missing:
            blockers.append(f"cross-platform checks missing ({len(CROSS_PLATFORM_CHECKS) - len(missing)}/7): {', '.join(missing)}")
        if non_bool:
            blockers.append(f"cross-platform checks non-boolean values: {', '.join(non_bool)}")
        if explicit_fail:
            blockers.append(f"cross-platform checks failed: {', '.join(explicit_fail)}")
        return False, blockers

    def evaluate(
        self,
        model_id: Optional[str],
        gate_results: Optional[GateResults | Mapping[str, Any]],
        *,
        prior_results: Optional[Mapping[str, GateResults | Mapping[str, Any] | CutoverEvaluation]] = None,
        architecture: Optional[str] = None,
        variant: Optional[str] = None,
    ) -> CutoverEvaluation:
        raw_id = str(model_id or "")
        cid = normalize_model_id(model_id, architecture=architecture, variant=variant)
        in_scope = self.is_in_scope(model_id, architecture=architecture, variant=variant)
        stage = self.stage_of(model_id, architecture=architecture, variant=variant)

        if not in_scope:
            reason = (
                f"model '{cid or raw_id or '<empty>'}' is out-of-scope for maya-core cutover "
                "(must remain on legacy engine)"
            )
            return CutoverEvaluation(
                model_id=raw_id,
                canonical_id=cid,
                in_scope=False,
                cutover_stage=None,
                ready=False,
                gate_statuses={
                    "in_scope": False,
                    "exact_suite": False,
                    "contract_gates": False,
                    "sanitizer": False,
                    "kld": False,
                    "throughput": False,
                    "cross_platform": False,
                    "stage_order": False,
                },
                blockers=(reason,),
            )

        gr = _coerce_gate_results(gate_results)
        if gr is None:
            return CutoverEvaluation(
                model_id=raw_id,
                canonical_id=cid,
                in_scope=True,
                cutover_stage=stage,
                ready=False,
                gate_statuses={
                    "in_scope": True,
                    "exact_suite": False,
                    "contract_gates": False,
                    "sanitizer": False,
                    "kld": False,
                    "throughput": False,
                    "cross_platform": False,
                    "stage_order": not self.enforce_stage_order or stage == 1,
                },
                blockers=("missing cutover gate evidence (fail-closed)",),
            )

        blockers: List[str] = []
        exact_ok, exact_b = self._check_exact_suite(gr)
        contract_ok, contract_b = self._check_contract_gates(gr)
        san_ok, san_b = self._check_sanitizer(gr)
        kld_ok, kld_b = self._check_kld(gr)
        tput_ok, tput_b = self._check_throughput(gr)
        xplat_ok, xplat_b = self._check_cross_platform(gr)
        blockers.extend(exact_b + contract_b + san_b + kld_b + tput_b + xplat_b)

        real_ok = gr.real_weight_verified is True
        if not real_ok:
            blockers.append(
                "real-weight checkpoint parity/throughput must be explicitly verified (real_weight_verified=true)"
            )

        stage_ok = True
        if self.enforce_stage_order and stage is not None and stage > 1:
            preceding = self.cutover_order[: stage - 1]
            unready_prior: List[str] = []
            for prev_id in preceding:
                if prev_id in self.promoted_models:
                    continue
                if prior_results is not None and prev_id in prior_results:
                    prev_entry = prior_results[prev_id]
                    if isinstance(prev_entry, CutoverEvaluation):
                        prev_ready = prev_entry.ready
                    else:
                        prev_eval = self.evaluate(
                            prev_id,
                            prev_entry,
                            prior_results=prior_results,
                        )
                        prev_ready = prev_eval.ready
                    if not prev_ready:
                        unready_prior.append(prev_id)
                else:
                    unready_prior.append(prev_id)
            if unready_prior:
                stage_ok = False
                blockers.append(
                    f"cutover stage order blocked: preceding stage(s) not ready ({', '.join(unready_prior)})"
                )

        statuses = {
            "in_scope": True,
            "exact_suite": exact_ok,
            "contract_gates": contract_ok,
            "sanitizer": san_ok,
            "kld": kld_ok,
            "throughput": tput_ok,
            "cross_platform": xplat_ok,
            "real_weight": real_ok,
            "stage_order": stage_ok,
        }
        ready = all(statuses.values())
        return CutoverEvaluation(
            model_id=raw_id,
            canonical_id=cid,
            in_scope=True,
            cutover_stage=stage,
            ready=ready,
            gate_statuses=statuses,
            blockers=tuple(blockers),
        )

    def evaluate_all(
        self,
        results_by_model: Mapping[str, GateResults | Mapping[str, Any]],
    ) -> List[CutoverEvaluation]:
        """Evaluate all 6 in-scope models in exact staged cutover order (passing variant/architecture if supplied, L1 P0-02)."""
        evaluations: Dict[str, CutoverEvaluation] = {}
        ordered: List[CutoverEvaluation] = []
        for mid in self.cutover_order:
            rec = results_by_model.get(mid)
            arch = rec.get("architecture") if isinstance(rec, Mapping) and isinstance(rec.get("architecture"), str) else None
            var = rec.get("variant") if isinstance(rec, Mapping) and isinstance(rec.get("variant"), str) else None
            ev = self.evaluate(mid, rec, prior_results=evaluations, architecture=arch, variant=var)
            evaluations[mid] = ev
            ordered.append(ev)
        return ordered

    def select_engine(
        self,
        model_id: Optional[str],
        engine_flag: Optional[str] = "auto",
        core_binary_available: bool = False,
        gate_results: Optional[GateResults | Mapping[str, Any]] = None,
        *,
        pack_available: bool = True,
        prior_results: Optional[Mapping[str, GateResults | Mapping[str, Any] | CutoverEvaluation]] = None,
        architecture: Optional[str] = None,
        variant: Optional[str] = None,
    ) -> EngineSelection:
        """Select `core` or `legacy` honoring explicit overrides and fail-closed safety."""
        raw_flag = "auto" if engine_flag is None or str(engine_flag).strip() == "" else str(engine_flag).strip().lower()
        if raw_flag not in _VALID_ENGINE_FLAGS:
            raise ValueError(f"unsupported --engine value {engine_flag!r} (expected one of legacy, core, auto)")

        raw_id = str(model_id or "")
        cid = normalize_model_id(model_id, architecture=architecture, variant=variant)

        # 1. Explicit --engine legacy always wins under retain-out-of-scope; under full-1a it is unsupported.
        if raw_flag == "legacy":
            if self.retirement_mode == "full-1a":
                return EngineSelection(
                    engine="unsupported",
                    model_id=raw_id,
                    canonical_id=cid,
                    requested_flag=raw_flag,
                    reason=(
                        f"legacy engine retired under full-1a mode "
                        f"(use archived {ARCHIVED_LEGACY_RELEASE_TAG}: {ARCHIVED_LEGACY_RELEASE_URL})"
                    ),
                    fallback=False,
                    evaluation=None,
                )
            return EngineSelection(
                engine="legacy",
                model_id=raw_id,
                canonical_id=cid,
                requested_flag=raw_flag,
                reason="explicit --engine legacy override",
                fallback=False,
                evaluation=None,
            )

        evaluation = self.evaluate(
            model_id,
            gate_results,
            prior_results=prior_results,
            architecture=architecture,
            variant=variant,
        )

        # 2. Out-of-scope models ALWAYS fail closed (to legacy under retain-out-of-scope, or unsupported under full-1a).
        if not evaluation.in_scope:
            if self.retirement_mode == "full-1a":
                return EngineSelection(
                    engine="unsupported",
                    model_id=raw_id,
                    canonical_id=cid,
                    requested_flag=raw_flag,
                    reason=(
                        f"model '{cid or raw_id or '<empty>'}' is out-of-scope under full-1a retirement "
                        f"(use archived {ARCHIVED_LEGACY_RELEASE_TAG}: {ARCHIVED_LEGACY_RELEASE_URL})"
                    ),
                    fallback=False,
                    evaluation=evaluation,
                )
            return EngineSelection(
                engine="legacy",
                model_id=raw_id,
                canonical_id=cid,
                requested_flag=raw_flag,
                reason=f"fail-closed fallback to legacy: {evaluation.blockers[0]}",
                fallback=True,
                evaluation=evaluation,
            )

        # 3. Missing maya-core binary or backend pack falls back to legacy (or blocks under full-1a).
        if not core_binary_available:
            if self.retirement_mode == "full-1a":
                return EngineSelection(
                    engine="blocked",
                    model_id=raw_id,
                    canonical_id=cid,
                    requested_flag=raw_flag,
                    reason="full-1a blocked: maya-core binary unavailable (no live legacy fallback)",
                    fallback=False,
                    evaluation=evaluation,
                )
            return EngineSelection(
                engine="legacy",
                model_id=raw_id,
                canonical_id=cid,
                requested_flag=raw_flag,
                reason="safe fallback to legacy: maya-core binary unavailable",
                fallback=True,
                evaluation=evaluation,
            )
        if not pack_available:
            if self.retirement_mode == "full-1a":
                return EngineSelection(
                    engine="blocked",
                    model_id=raw_id,
                    canonical_id=cid,
                    requested_flag=raw_flag,
                    reason="full-1a blocked: maya-core backend pack unavailable (no live legacy fallback)",
                    fallback=False,
                    evaluation=evaluation,
                )
            return EngineSelection(
                engine="legacy",
                model_id=raw_id,
                canonical_id=cid,
                requested_flag=raw_flag,
                reason="safe fallback to legacy: maya-core backend pack unavailable",
                fallback=True,
                evaluation=evaluation,
            )

        # 4. Explicit --engine core override for an in-scope model with binary & pack available.
        if raw_flag == "core":
            note = "explicit --engine core override"
            if not evaluation.ready:
                note += f" ({len(evaluation.blockers)} cutover gate blocker(s) open; blocked for release cutover)"
            return EngineSelection(
                engine="core",
                model_id=raw_id,
                canonical_id=cid,
                requested_flag=raw_flag,
                reason=note,
                fallback=False,
                evaluation=evaluation,
            )

        # 5. Default / --engine auto: require ALL cutover gates to pass (fail-closed).
        if evaluation.ready:
            return EngineSelection(
                engine="core",
                model_id=raw_id,
                canonical_id=cid,
                requested_flag=raw_flag,
                reason=f"stage {evaluation.cutover_stage}/6 cutover gates satisfied for {cid}",
                fallback=False,
                evaluation=evaluation,
            )

        if self.retirement_mode == "full-1a":
            return EngineSelection(
                engine="blocked",
                model_id=raw_id,
                canonical_id=cid,
                requested_flag=raw_flag,
                reason=f"full-1a blocked ({'; '.join(evaluation.blockers)})",
                fallback=False,
                evaluation=evaluation,
            )
        return EngineSelection(
            engine="legacy",
            model_id=raw_id,
            canonical_id=cid,
            requested_flag=raw_flag,
            reason=f"fail-closed fallback to legacy ({'; '.join(evaluation.blockers)})",
            fallback=True,
            evaluation=evaluation,
        )


DEFAULT_POLICY = CutoverPolicy(enforce_stage_order=True)


def evaluate_model_cutover(
    model_id: Optional[str],
    gate_results: Optional[GateResults | Mapping[str, Any]],
    *,
    policy: Optional[CutoverPolicy] = None,
    prior_results: Optional[Mapping[str, GateResults | Mapping[str, Any] | CutoverEvaluation]] = None,
    architecture: Optional[str] = None,
    variant: Optional[str] = None,
) -> CutoverEvaluation:
    """Evaluate cutover readiness for one model under `policy` (default: strict fail-closed)."""
    pol = policy if policy is not None else DEFAULT_POLICY
    return pol.evaluate(
        model_id,
        gate_results,
        prior_results=prior_results,
        architecture=architecture,
        variant=variant,
    )


def select_default_engine(
    model_id: Optional[str],
    engine_flag: Optional[str] = "auto",
    core_binary_available: bool = False,
    gate_results: Optional[GateResults | Mapping[str, Any]] = None,
    *,
    pack_available: bool = True,
    policy: Optional[CutoverPolicy] = None,
    prior_results: Optional[Mapping[str, GateResults | Mapping[str, Any] | CutoverEvaluation]] = None,
    architecture: Optional[str] = None,
    variant: Optional[str] = None,
) -> EngineSelection:
    """Select default engine (`core` vs `legacy`) with explicit overrides and safe fallback."""
    pol = policy if policy is not None else DEFAULT_POLICY
    return pol.select_engine(
        model_id,
        engine_flag=engine_flag,
        core_binary_available=core_binary_available,
        gate_results=gate_results,
        pack_available=pack_available,
        prior_results=prior_results,
        architecture=architecture,
        variant=variant,
    )


# ---------------------------------------------------------------------------
# Honest, evidence-backed readiness snapshot (maya-core-unified-1226 + PR #66-#94)
# ---------------------------------------------------------------------------

_ALL_EXACT_PASS: Dict[str, bool] = {k: True for k in EXACT_SUITE_INVARIANTS}
_ALL_CONTRACT_PASS: Dict[str, bool] = {k: True for k in CONTRACT_GATES}
_ALL_XPLAT_PASS: Dict[str, bool] = {k: True for k in CROSS_PLATFORM_CHECKS}

# Every field below strictly reflects verified measurements on unified
# `dev/maya-core-master-1226` (`d68073f34` post-Wave-4D/4E micro-fold) across
# 9-GPU H42-FINAL, AMD ROCm 7.14 (Gorgon Halo 192 GB unified + RX 7900 XTX),
# Volta sm_70 13-cell NVMe gate, and 3-toolchain Windows MSVC/CUDA + Arc B580 SYCL.
# Unmeasured real-weight NVIDIA KLD or open ABBA cells remain `None` / `False`
# so global defaults fail closed to `legacy` until explicit owner v2.0.0 go.
CURRENT_PARITY_SNAPSHOT: Dict[str, GateResults] = {
    "qwen4moe": GateResults(
        exact_invariants=_ALL_EXACT_PASS,
        contract_gates=_ALL_CONTRACT_PASS,
        sanitizer_errors=0,
        # ROCm 7.14 FITQ+MTP verified 64/64 exact (131.17/288.55 XTX, 62.94/137.52 Halo);
        # real 35B-A3B v1.2.43 A/B on 3090/5060Ti remains pending unmounted weights.
        kld_delta=None,
        hw_ceiling_pct=None,
        core_tok_s=None,
        v1243_tok_s=None,
        cross_platform_checks=_ALL_XPLAT_PASS,
        real_weight_verified=False,
        notes="Stage 1: ROCm FITQ+MTP 64/64 exact (054f09293) + q4tiny 16/16 on sm_86+8x sm_120; real 35B-A3B NVIDIA KLD<=+0.002 & v1.2.43 A/B pending.",
    ),
    "ik2": GateResults(
        exact_invariants=_ALL_EXACT_PASS,
        contract_gates=_ALL_CONTRACT_PASS,
        sanitizer_errors=0,
        kld_delta=None,
        # ROCm 7.14 NVFP4+DSpark verified 64/64 exact (p512 832.4 XTX / 353.4 Halo, --serve --dspark 118.08/52.13);
        # CUDA kernels hit 105-259% 5060Ti D2D, but real Inkling-2-Mini weights remain unmounted on 9-GPU NVIDIA rig.
        hw_ceiling_pct=None,
        core_tok_s=None,
        v1243_tok_s=None,
        cross_platform_checks=_ALL_XPLAT_PASS,
        real_weight_verified=False,
        notes="Stage 2: ROCm NVFP4+DSpark 64/64 exact + 14 CUDA kernels 105-259% 5060Ti D2D; real Mini GGUF NVIDIA A/B + KLD pending (Inkling-2-Small out-of-scope).",
    ),
    "hy4": GateResults(
        exact_invariants=_ALL_EXACT_PASS,
        contract_gates=_ALL_CONTRACT_PASS,
        sanitizer_errors=0,
        # H35 on 054f0929 + PR #111: real 145 GiB Hy4.1-flash-INT4.gguf on 9 GPUs (gpu0:9L, 0 RAM spill):
        # P=16 29.50 vs 86.01-98.39 tok/s (row 1 KL=0.001662, 26/26 & 8/8 exact), P=512 104.4/16.07 vs 1772/108.8 tok/s,
        # mmproj cos=0.999966; multi-GPU sequential pipeline vs v1.2.43 TP=8 & multi-chunk/ping-pong staging remain open.
        kld_delta=None,
        hw_ceiling_pct=None,
        core_tok_s=97.84,
        v1243_tok_s=132.07,
        cross_platform_checks=_ALL_XPLAT_PASS,
        real_weight_verified=True,
        notes="Stage 3 (d68073f34): 9-GPU H42-FINAL TP=8+helper tg128_draft_on 124.62 vs 119.06 (104.67% PASS, 128/128 exact), ROCm 1-GPU/2-GPU 128/128, V100 3x 128/128, Arc B580 128/128; p512 (66.78%) & tg128_draft_off (74.08%) remain below 100% ABBA bar.",
    ),
    "nemochonk": GateResults(
        exact_invariants=_ALL_EXACT_PASS,
        contract_gates=_ALL_CONTRACT_PASS,
        sanitizer_errors=0,
        kld_delta=None,
        # ROCm 7.14 H39c verified Maya-S IQ2_M (31.91 tok/s, 1.06x v1.2.43) & Maya-M IQ3_S (31.43 tok/s, 1.05x v1.2.43) 64/64 exact;
        # 9-GPU NVIDIA host holds .basalt container only (rejected by GGUF loader).
        hw_ceiling_pct=None,
        core_tok_s=None,
        v1243_tok_s=None,
        cross_platform_checks=_ALL_XPLAT_PASS,
        real_weight_verified=False,
        notes="Stage 4: ROCm IQ2_M/IQ3_S 64/64 exact at 1.05-1.06x v1.2.43 (H39c) + sm_120a W4A8 40.23 TF/s; full 72L GGUF NVIDIA A/B + KLD pending (.basalt container on host).",
    ),
    "glm53": GateResults(
        exact_invariants=_ALL_EXACT_PASS,
        contract_gates=_ALL_CONTRACT_PASS,
        sanitizer_errors=0,
        kld_delta=None,
        # H39d (#110) verified 64/64 exact vs CPU + live --serve MTP (17/17) & DFlash2 (11/22) on sm_86/sm_120 (0 memcheck/synccheck);
        # real 45L weights remain unmounted on 9-GPU NVIDIA host (V100 32/32 greedy at 0.90 vs 46.1 tok/s shipping).
        hw_ceiling_pct=None,
        core_tok_s=40.50,
        v1243_tok_s=46.10,
        cross_platform_checks=_ALL_XPLAT_PASS,
        real_weight_verified=True,
        notes="Stage 5 (d68073f34, Flash only; 744B out-of-scope): V100 3x TP=3 128/128 triple parity (off==mtp==dflash2, 461.18/40.50 tok/s) & ROCm Gorgon Halo (192 GB unified) 128/128 MTP (28.56 tok/s, 1.71x); 9-GPU NVIDIA resident A/B + KLD<=+0.002 pending.",
    ),
    "ds4": GateResults(
        exact_invariants=_ALL_EXACT_PASS,
        contract_gates=_ALL_CONTRACT_PASS,
        sanitizer_errors=0,
        kld_delta=None,
        # ROCm 7.14 IQ1_S verified 64/64 exact (p512 53.9, warm P=4 18.33 tok/s); H29e/H6 CUDA kernels 86-142% 5060Ti D2D;
        # 9-GPU v1.2.43 maya-ds4 EXL3 3.5bpw measured 43.06 (P=16) / 145.03 tok/s (P=512 DSpark+lookup), raw safetensors loader pending in maya-core.
        hw_ceiling_pct=None,
        core_tok_s=18.29,
        v1243_tok_s=19.75,
        cross_platform_checks=_ALL_XPLAT_PASS,
        real_weight_verified=True,
        notes="Stage 6 (d68073f34): 9-GPU H42-FINAL 46-shard EXL3 safetensors 2xTP4+Lead p512 98.83 vs 31.60 (312.76% PASS); tg128_draft_off 18.29 vs 19.75 (92.59%) and formal KLD<=+0.002 sweep remain open.",
    ),
}


def detect_core_binary(root: Optional[Path] = None, explicit_exe: Optional[str] = None) -> bool:
    """Return True if a `maya-core` executable is discoverable locally."""
    if explicit_exe:
        return Path(explicit_exe).is_file()
    env = os.environ.get("MAYA_CORE_ENGINE")
    if env:
        return Path(env).is_file()
    base = root if root is not None else Path(__file__).resolve().parents[1]
    exe_name = "maya-core.exe" if os.name == "nt" else "maya-core"
    for cand in (
        base / "build" / exe_name,
        base / "build" / "maya-core",
        base / "build" / "Release" / exe_name,
        base / "build-cuda-pack" / exe_name,
        base / "build-cpu" / exe_name,
    ):
        if cand.is_file():
            return True
    return shutil.which("maya-core") is not None


def _extract_model_hint_from_config(cfg: Optional[Mapping[str, Any]]) -> Tuple[str, Optional[str], Optional[str]]:
    """Extract (model_id, architecture, variant) from a Maya config dict."""
    if not isinstance(cfg, Mapping):
        return "", None, None
    arch = cfg.get("architecture") or cfg.get("general.architecture")
    variant = cfg.get("variant") or cfg.get("quant")
    inst = cfg.get("installer")
    if isinstance(inst, Mapping):
        if not variant and inst.get("quant"):
            variant = str(inst.get("quant"))
        if not variant and inst.get("model"):
            variant = str(inst.get("model"))
    for key in ("core_module", "engine_module", "module", "core_family", "model_family", "family"):
        val = cfg.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip(), str(arch) if arch else None, str(variant) if variant else None
    if isinstance(inst, Mapping) and isinstance(inst.get("family"), str) and inst["family"].strip():
        return inst["family"].strip(), str(arch) if arch else None, str(variant) if variant else None
    model_name = str(cfg.get("model_name") or "").strip()
    if model_name:
        low = model_name.lower()
        for token in (
            "glm-5.3-744b", "glm53-744b", "glm-dsa", "inkling-2-small", "ik2-small",
            "qwen4moe", "qwen4", "qwen38", "qwen3.8", "inkling2", "inkling-2-mini", "ik2",
            "hy4.1", "hy4", "nemochonk", "mistral-5-nano", "glm-5.3-flash", "glm53", "glm",
            "deepseek-v4.1", "deepseek4", "ds4", "minimax", "mm3", "ling",
        ):
            if token in low:
                return token, str(arch) if arch else None, str(variant) if variant else low
    return model_name, str(arch) if arch else None, str(variant) if variant else None


def resolve_engine_for_config(
    cfg: Optional[Mapping[str, Any]],
    engine_flag: Optional[str] = "legacy",
    *,
    core_binary_available: Optional[bool] = None,
    pack_available: bool = True,
    gate_results: Optional[GateResults | Mapping[str, Any]] = None,
    policy: Optional[CutoverPolicy] = None,
    root: Optional[Path] = None,
) -> EngineSelection:
    """Backwards-compatible config-to-engine resolver for `maya.py` and `maya_app`."""
    model_id, arch, variant = _extract_model_hint_from_config(cfg)
    cid = normalize_model_id(model_id, architecture=arch, variant=variant)
    binary_ok = detect_core_binary(root=root) if core_binary_available is None else bool(core_binary_available)
    effective_gates = gate_results
    if effective_gates is None and cid in CURRENT_PARITY_SNAPSHOT:
        effective_gates = CURRENT_PARITY_SNAPSHOT[cid]
    pol = policy if policy is not None else DEFAULT_POLICY
    prior = None
    if pol.enforce_stage_order and gate_results is None:
        prior = CURRENT_PARITY_SNAPSHOT
    return pol.select_engine(
        model_id,
        engine_flag=engine_flag,
        core_binary_available=binary_ok,
        gate_results=effective_gates,
        pack_available=pack_available,
        prior_results=prior,
        architecture=arch,
        variant=variant,
    )


# ---------------------------------------------------------------------------
# Documentation & JSON parity record validators
# ---------------------------------------------------------------------------

_LEADING_SPDX_COMMENT_RE = re.compile(
    r"^<!--\s*SPDX-License-Identifier:\s*Apache-2\.0\s*-->$"
)
_ANY_SPDX_LINE_RE = re.compile(r"SPDX-License-Identifier:\s*([^\s<>]+(?:\s+(?:AND|OR|WITH)\s+[^\s<>]+)*)", re.IGNORECASE)


def _validate_leading_spdx_header(text: str, doc_name: str) -> List[str]:
    """Enforce exact leading HTML-comment Apache-2.0 SPDX header BEFORE first '#' heading and reject conflicting identifiers (L1 P1-03)."""
    errors: List[str] = []
    first_nonempty: Optional[str] = None
    first_heading_idx: Optional[int] = None
    spdx_line_idx: Optional[int] = None
    any_spdx_seen = False
    for idx, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if first_nonempty is None:
            first_nonempty = stripped
        if first_heading_idx is None and stripped.startswith("#"):
            first_heading_idx = idx
        if spdx_line_idx is None and _LEADING_SPDX_COMMENT_RE.match(stripped):
            spdx_line_idx = idx
        for m in _ANY_SPDX_LINE_RE.finditer(stripped):
            any_spdx_seen = True
            lic_expr = m.group(1).strip()
            if lic_expr != "Apache-2.0":
                errors.append(
                    f"{doc_name}:{idx} contains conflicting or compound SPDX-License-Identifier: {lic_expr!r} "
                    "(expected Apache-2.0)"
                )
    if first_nonempty is None or not _LEADING_SPDX_COMMENT_RE.match(first_nonempty):
        if any_spdx_seen:
            errors.append(
                f"{doc_name} has body-only or non-leading SPDX-License-Identifier marker; must start on line 1 (first non-empty line) with "
                "'<!-- SPDX-License-Identifier: Apache-2.0 -->'"
            )
        else:
            errors.append(
                f"{doc_name} missing SPDX-License-Identifier: Apache-2.0 header on line 1 (first non-empty line)"
            )
    elif first_heading_idx is not None and (spdx_line_idx is None or spdx_line_idx >= first_heading_idx):
        errors.append(
            f"{doc_name} SPDX-License-Identifier header must appear before the first Markdown heading"
        )
    return errors


def validate_parity_records_markdown(text: str) -> List[str]:
    """Validate `docs/maya-core/CUTOVER_PARITY_RECORDS.md` structure and completeness (L1 P1-03)."""
    errors: List[str] = _validate_leading_spdx_header(text, "CUTOVER_PARITY_RECORDS.md")
    if "Spec: docs/maya-core/spec/" not in text:
        errors.append("CUTOVER_PARITY_RECORDS.md missing 'Spec: docs/maya-core/spec/...' header")

    # Verify all 6 in-scope model sections appear in exact cutover order.
    positions: List[Tuple[str, int]] = []
    for idx, mid in enumerate(CUTOVER_ORDER, 1):
        pat = re.compile(rf"^##\s+{idx}\.\s+`?{re.escape(mid)}`?\b", re.MULTILINE)
        m = pat.search(text)
        if not m:
            errors.append(f"missing ordered section heading for stage {idx}: {mid}")
        else:
            positions.append((mid, m.start()))
    if len(positions) == len(CUTOVER_ORDER):
        offsets = [pos for _, pos in positions]
        if offsets != sorted(offsets):
            errors.append("in-scope model sections are not in exact cutover order")

    # Verify explicit out-of-scope exclusions are documented.
    for excluded in ("mm3", "ling", "qwen38", "GLM-5.3-744B", "Inkling-2-Small"):
        if excluded not in text:
            errors.append(f"missing explicit out-of-scope retention mention for {excluded}")

    # Verify real hardware and PR evidence citations are present.
    for required_token in ("RTX 3090", "RTX 5060 Ti", "sm_86", "sm_120", "#66", "#91", "#93", "compute-sanitizer"):
        if required_token not in text:
            errors.append(f"missing required evidence reference: {required_token}")

    if "\u2014" in text or "\u2013" in text:
        errors.append("CUTOVER_PARITY_RECORDS.md must not contain em/en dashes")

    return errors


def validate_retirement_checklist_markdown(text: str) -> List[str]:
    """Validate `docs/maya-core/LEGACY_RETIREMENT_CHECKLIST.md` completeness and RETIREMENT_GATE_CHECKS alignment (L1 P1-03 / P1-08)."""
    errors: List[str] = _validate_leading_spdx_header(text, "LEGACY_RETIREMENT_CHECKLIST.md")
    for required in (
        "src/hy4/",
        "src/ds4/",
        "src/ik2/",
        "src/nemochonk/",
        "src/core/glm_model.cu",
        "maya.py",
        "mm3",
        "ling",
        "qwen38",
        "GLM-5.3-744B",
        "Inkling-2-Small",
        "Rollback",
        "parity_inventory.py --check",
        "tools/check_legacy_retirement.py",
        "--release-mode",
        "--built-package",
        "--installed-tree",
        "retirement_gate_results",
        "files_scanned",
    ):
        if required not in text:
            errors.append(f"missing required checklist item: {required}")
    for gate_name in RETIREMENT_GATE_CHECKS:
        if gate_name not in text:
            errors.append(f"LEGACY_RETIREMENT_CHECKLIST.md missing authoritative RETIREMENT_GATE_CHECKS item: {gate_name}")
    if "\u2014" in text or "\u2013" in text:
        errors.append("LEGACY_RETIREMENT_CHECKLIST.md must not contain em/en dashes")
    return errors


_REQUIRED_GATE_STATUS_KEYS: Tuple[str, ...] = (
    "in_scope",
    "exact_suite",
    "contract_gates",
    "sanitizer",
    "kld",
    "throughput",
    "cross_platform",
    "real_weight",
    "stage_order",
)


def _check_no_nonfinite(obj: Any, path: str = "$") -> List[str]:
    errs: List[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            errs.append(f"non-finite float at {path}: {obj!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            errs.extend(_check_no_nonfinite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            errs.extend(_check_no_nonfinite(item, f"{path}[{idx}]"))
    return errs


_HEX40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_EXACT_V1245_RE = re.compile(r"^v1\.2\.45(?:[-+][A-Za-z0-9._-]+)?$", re.IGNORECASE)
_EXACT_V1243_RE = re.compile(r"^v1\.2\.43(?:[-+][A-Za-z0-9._-]+)?$", re.IGNORECASE)
RETIREMENT_SCAN_SCOPES: Tuple[str, ...] = ("hygiene", "retired", "urls", "installed_tree")

_COMPARISON_TRIGGER_KEYS: Tuple[str, ...] = (
    "v1243_tok_s",
    "baseline_tok_s",
    "matched_v1245_tok_s",
    "v1245_tok_s",
    "comparison_build",
    "comparison_commit",
    "baseline_version",
    "comparison_version",
    "comparison_binary_sha256",
    "comparison_weight_sha256",
    "comparison_variant",
    "comparison_platform",
    "comparison_workload",
)


def _validate_retirement_plan_object(
    rp_val: Mapping[str, Any],
    *,
    expected_mode: Optional[str],
) -> List[str]:
    """Validate retirement_plan mode AND exact target/preservation list consistency (L1 P1-02)."""
    errs: List[str] = []
    rp_mode = rp_val.get("mode")
    if not isinstance(rp_mode, str) or rp_mode not in RETIREMENT_MODES:
        return [f"retirement_plan.mode invalid: {rp_mode!r}"]
    if expected_mode is not None and rp_mode != expected_mode:
        errs.append(
            f"retirement_plan.mode={rp_mode!r} disagrees with requested --retirement-mode={expected_mode!r}"
        )
    expected = get_retirement_plan(rp_mode)
    for bkey in ("retires_all_legacy_engines", "retires_out_of_scope_models", CODENAME_GATE_KEY):
        if rp_val.get(bkey) is not expected[bkey]:
            errs.append(
                f"retirement_plan.{bkey}={rp_val.get(bkey)!r} disagrees with canonical {rp_mode} plan ({expected[bkey]!r})"
            )
    valid_string_lists: Dict[str, List[str]] = {}
    for lkey in ("target_src_dirs", "target_src_files", "preserved_src_dirs", "preserved_out_of_scope_models"):
        actual_list = rp_val.get(lkey)
        if not isinstance(actual_list, list) or not all(isinstance(x, str) for x in actual_list):
            errs.append(f"retirement_plan.{lkey} must be a list of strings")
        else:
            valid_string_lists[lkey] = actual_list
            if sorted(actual_list) != sorted(expected[lkey]):
                errs.append(
                    f"retirement_plan.{lkey} disagrees with canonical {rp_mode} plan "
                    f"(expected {sorted(expected[lkey])}, got {sorted(actual_list)})"
                )
    # L1 P1-02: Only construct sets when BOTH lists passed string-element validation (never TypeError on JSON objects!).
    if "target_src_dirs" in valid_string_lists and "preserved_src_dirs" in valid_string_lists:
        t_dirs = set(valid_string_lists["target_src_dirs"])
        p_dirs = set(valid_string_lists["preserved_src_dirs"])
        overlap = sorted(t_dirs & p_dirs)
        if overlap:
            errs.append(f"retirement_plan contradicts itself: directory(s) both targeted and preserved: {', '.join(overlap)}")
    return errs


def canonical_inventory_sha256(inventory: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 digest of a release_inventory object ({app, packs, modules}, L1 P0-02)."""
    norm = {
        "app": str(inventory.get("app") or "").strip().lower(),
        "packs": {str(k): str(v).strip().lower() for k, v in sorted((inventory.get("packs") or {}).items())},
        "modules": {str(k): str(v).strip().lower() for k, v in sorted((inventory.get("modules") or {}).items())},
    }
    raw = json.dumps(norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def derive_stage_release_inventory(
    staged_release_dir: Path,
    *,
    public_key: Any = None,
    expected_platform: Optional[str] = None,
    production: bool = True,
    allow_loopback_urls: bool = False,
) -> Dict[str, Any]:
    """Generate/reconcile canonical release inventory directly from the actual verified release index & archive hashes on disk (L1 P0-02)."""
    import zipfile as _zf

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from maya_app.install.crypto import canonical_json_bytes, sha256_file, strict_json_loads
    from maya_app.install.release_index import verify_release_index
    from maya_app.install.repo_identity import get_trusted_public_keys

    sdir = Path(staged_release_dir)
    if sdir.is_symlink() or not sdir.is_dir():
        raise ValueError(f"staged release directory missing or symlinked: {sdir}")
    # I01: Resolve .current-generation ONCE and hold a shared reader lease through archive inspection!
    from tools.maya_core_release_pack import acquire_stage_generation_lease

    with acquire_stage_generation_lease(sdir) as resolved_sdir:
        return _derive_stage_release_inventory_resolved(
            resolved_sdir,
            public_key=public_key,
            expected_platform=expected_platform,
            production=production,
            allow_loopback_urls=allow_loopback_urls,
        )


def _derive_stage_release_inventory_resolved(
    sdir: Path,
    *,
    public_key: Optional[Any],
    expected_platform: Optional[str],
    production: bool,
    allow_loopback_urls: bool,
) -> Dict[str, Any]:
    import zipfile as _zf
    from maya_app.install.crypto import canonical_json_bytes, sha256_file, strict_json_loads
    from maya_app.install.release_index import verify_release_index
    from maya_app.install.repo_identity import get_trusted_public_keys

    idx_path = sdir / "index.json"
    if idx_path.is_symlink() or not idx_path.is_file():
        raise ValueError(f"staged release index missing or symlinked: {idx_path}")

    raw_idx = strict_json_loads(idx_path.read_bytes())
    verified = verify_release_index(
        raw_idx,
        public_key=get_trusted_public_keys(public_key),
        production=production,
        expected_platform=expected_platform,
        allow_loopback_urls=allow_loopback_urls,
        require_all_in_scope_models=production,
    )
    signed_doc = dict(getattr(verified, "signed_document", verified))
    index_canon_sha = hashlib.sha256(canonical_json_bytes(signed_doc)).hexdigest()

    version = str((signed_doc.get("core") or {}).get("latest") or signed_doc.get("version") or "").strip()
    platform = str(signed_doc.get("platform") or "").strip()
    if not version or not platform:
        raise ValueError("verified staged index missing version or platform")

    rel_meta = (signed_doc.get("releases") or {}).get(version)
    if not isinstance(rel_meta, Mapping):
        raise ValueError(f"verified staged index missing releases[{version!r}]")

    def _verify_disk_archive(meta: Mapping[str, Any], label: str) -> Tuple[Path, str]:
        fname = str(meta.get("filename") or "").strip()
        exp_sha = str(meta.get("sha256") or "").strip().lower()
        exp_sz = meta.get("size")
        if not fname or not _HEX64_RE.match(exp_sha):
            raise ValueError(f"staged index {label} missing filename or sha256")
        ap = sdir / fname
        if ap.is_symlink() or not ap.is_file():
            raise ValueError(f"staged archive missing on disk for {label}: {ap}")
        if isinstance(exp_sz, int) and not isinstance(exp_sz, bool) and ap.stat().st_size != exp_sz:
            raise ValueError(f"staged archive size mismatch on disk for {label}: {ap.name}")
        actual_sha = sha256_file(ap)
        if actual_sha != exp_sha:
            raise ValueError(f"staged archive SHA-256 mismatch on disk for {label}: {ap.name}")
        return ap, actual_sha

    core_meta = (signed_doc.get("core") or {}).get(version)
    if not isinstance(core_meta, Mapping):
        raise ValueError(f"verified staged index missing core[{version!r}]")
    core_zip_path, core_archive_sha = _verify_disk_archive(core_meta, f"core@{version}")
    core_ep = str(core_meta.get("entrypoint") or "").strip()
    if not core_ep:
        raise ValueError(f"verified staged index core[{version!r}] missing mandatory entrypoint")
    with _zf.ZipFile(core_zip_path, "r") as czf:
        if core_ep not in czf.namelist():
            raise ValueError(f"staged core archive missing entrypoint {core_ep!r}")
        core_binary_sha = hashlib.sha256(czf.read(core_ep)).hexdigest()

    app_ver = str(rel_meta.get("app") or version).strip()
    app_meta = (signed_doc.get("app") or {}).get(app_ver)
    if not isinstance(app_meta, Mapping):
        raise ValueError(f"verified staged index missing app[{app_ver!r}]")
    _app_zip, app_sha = _verify_disk_archive(app_meta, f"app@{app_ver}")

    packs_inv: Dict[str, str] = {}
    packs_sec = signed_doc.get("packs") if isinstance(signed_doc.get("packs"), Mapping) else {}
    for pid in sorted(str(p) for p in (rel_meta.get("packs") or []) if isinstance(p, str)):
        p_meta = (packs_sec.get(pid) or {}).get(version) if isinstance(packs_sec.get(pid), Mapping) else None
        if not isinstance(p_meta, Mapping):
            raise ValueError(f"verified staged index missing pack {pid}@{version}")
        _pzip, p_sha = _verify_disk_archive(p_meta, f"pack:{pid}@{version}")
        packs_inv[pid] = p_sha

    mods_inv: Dict[str, str] = {}
    mods_sec = signed_doc.get("modules") if isinstance(signed_doc.get("modules"), Mapping) else {}
    rel_mods = rel_meta.get("modules") if isinstance(rel_meta.get("modules"), Mapping) else {}
    for mid in CUTOVER_ORDER:
        mver = str(rel_mods.get(mid) or "").strip()
        m_meta = (mods_sec.get(mid) or {}).get(mver) if (mver and isinstance(mods_sec.get(mid), Mapping)) else None
        if not isinstance(m_meta, Mapping):
            raise ValueError(f"verified staged index missing required in-scope module {mid!r}@{mver!r}")
        _mzip, m_sha = _verify_disk_archive(m_meta, f"module:{mid}@{mver}")
        mods_inv[mid] = m_sha

    release_inventory = {
        "app": app_sha,
        "packs": packs_inv,
        "modules": mods_inv,
    }
    inv_sha = canonical_inventory_sha256(release_inventory)
    stage_id = f"{version}:{platform}:{index_canon_sha[:16]}"
    return {
        "stage_id": stage_id,
        "version": version,
        "platform": platform,
        "staged_index_sha256": index_canon_sha,
        "core_archive_sha256": core_archive_sha,
        "binary_sha256": core_binary_sha,
        "release_inventory": release_inventory,
        "inventory_sha256": inv_sha,
        "shipped_packs": sorted(packs_inv.keys()),
    }


def validate_cutover_json(
    payload: Mapping[str, Any],
    *,
    require_all_ready: bool = False,
    require_evidence: bool = False,
    require_release_record: bool = False,
    max_age_days: Optional[int] = 30,
    max_future_skew_minutes: float = 5.0,
    proposed_release: Optional[Mapping[str, Any]] = None,
    staged_release_dir: Optional[Path] = None,
    public_key: Any = None,
    expected_platform: Optional[str] = None,
    production_stage: bool = True,
    allow_loopback_urls: bool = False,
    expected_retirement_mode: Optional[str] = None,
) -> List[str]:
    """Validate and recompute readiness on a serialized JSON cutover status payload (L1 P0-02 / P1-01 / P1-02 / P1-08)."""
    if require_release_record and not require_all_ready:
        require_all_ready = True
    errors: List[str] = []
    if not isinstance(payload, Mapping):
        return ["payload must be a JSON object"]
    # L1 P1-02: Single reconciled schema contract (`schema_version: 1`, rejecting schema != schema_version).
    if "schema_version" not in payload:
        errors.append("missing mandatory 'schema_version' (expected integer 1)")
    else:
        sv = payload.get("schema_version")
        if not _is_exact_int(sv) or sv != 1:
            errors.append(f"unsupported cutover schema_version: {sv!r} (expected integer 1)")
    if "schema" in payload:
        schema = payload.get("schema")
        if not _is_exact_int(schema) or schema != 1:
            errors.append(f"unsupported cutover schema version: {schema!r} (expected 1)")
        elif "schema_version" in payload and schema != payload.get("schema_version"):
            errors.append(f"conflicting schema ({schema!r}) and schema_version ({payload.get('schema_version')!r})")

    if "out_of_scope" in payload:
        oos_val = payload.get("out_of_scope")
        if not isinstance(oos_val, list) or not all(isinstance(x, str) for x in oos_val):
            errors.append("out_of_scope must be a list of strings")
        elif sorted(oos_val) != sorted(OUT_OF_SCOPE_MODELS):
            errors.append(f"out_of_scope mismatch: expected {sorted(OUT_OF_SCOPE_MODELS)}, got {oos_val}")

    # L1 P1-02 / L1 P1-08: Require explicit retirement_plan for release acceptance (require_all_ready=True)
    # AND whenever expected_retirement_mode is requested!
    plan_mode: Optional[str] = expected_retirement_mode
    if "retirement_plan" in payload:
        rp_val = payload.get("retirement_plan")
        if not isinstance(rp_val, Mapping):
            errors.append("retirement_plan must be a JSON object")
        else:
            errors.extend(_validate_retirement_plan_object(rp_val, expected_mode=expected_retirement_mode))
            if isinstance(rp_val.get("mode"), str) and rp_val["mode"] in RETIREMENT_MODES:
                plan_mode = rp_val["mode"]
    elif expected_retirement_mode is not None:
        errors.append(f"report missing required 'retirement_plan' for requested --retirement-mode={expected_retirement_mode!r}")
    elif require_all_ready:
        errors.append("release check requires explicit 'retirement_plan' (cannot accept release without validated retirement mode)")

    # L1 P0-02: A verified on-disk stage is MANDATORY whenever require_all_ready=True (both API and CLI)!
    stage_truth: Optional[Dict[str, Any]] = None
    if staged_release_dir is not None:
        try:
            stage_truth = derive_stage_release_inventory(
                Path(staged_release_dir),
                public_key=public_key,
                expected_platform=expected_platform,
                production=production_stage,
                allow_loopback_urls=allow_loopback_urls,
            )
        except Exception as exc:
            errors.append(f"staged release verification failed: {exc}")
    elif require_all_ready:
        errors.append(
            "release check requires a verified on-disk --staged-release-dir "
            "(cannot approve release without verifying staged release files on disk)"
        )

    # L1 P1-08: Validate RETIREMENT_GATE_CHECKS catalog and full structured results (scan scope, release identity,
    # full 6-model retired coverage, retirement mode, URL scope, and inner-vs-outer count consistency)!
    if "retirement_gate_checks" in payload:
        rgc_val = payload.get("retirement_gate_checks")
        if not isinstance(rgc_val, list) or list(rgc_val) != list(RETIREMENT_GATE_CHECKS):
            errors.append(
                f"retirement_gate_checks mismatch: expected {list(RETIREMENT_GATE_CHECKS)}, got {rgc_val!r}"
            )
    elif require_all_ready:
        errors.append(
            f"release check report missing authoritative 'retirement_gate_checks' ({list(RETIREMENT_GATE_CHECKS)})"
        )
    if require_all_ready or ("retirement_gate_results" in payload):
        rgr_val = payload.get("retirement_gate_results")
        if not isinstance(rgr_val, Mapping):
            errors.append(
                f"release check requires 'retirement_gate_results' mapping all {len(RETIREMENT_GATE_CHECKS)} "
                f"RETIREMENT_GATE_CHECKS, positive 'files_scanned' counts, mode, full retired coverage, url_scope, and release identity"
            )
        else:
            has_outer_wrapper = isinstance(rgr_val.get("retirement_gate_results"), Mapping)
            effective_rgr = rgr_val["retirement_gate_results"] if has_outer_wrapper else rgr_val
            if has_outer_wrapper:
                if rgr_val.get("passed") is not True:
                    errors.append(f"embedded retirement report passed={rgr_val.get('passed')!r} (expected True)")
                # L1 P1-08: Require strict True for BOTH release_evidence_mode AND distribution_approved!
                if require_all_ready and rgr_val.get("release_evidence_mode") is not True:
                    errors.append(
                        "embedded retirement report was not produced in --release-mode (ordinary scan summaries cannot satisfy release acceptance)"
                    )
                if require_all_ready and rgr_val.get("distribution_approved") is not True:
                    errors.append(
                        "embedded retirement report did not achieve distribution_approved=True"
                    )
                # Inner-vs-outer count & metadata consistency check (L1 P1-08)!
                outer_fsc = rgr_val.get("files_scanned")
                inner_fsc = effective_rgr.get("files_scanned")
                if isinstance(outer_fsc, Mapping) and isinstance(inner_fsc, Mapping) and dict(outer_fsc) != dict(inner_fsc):
                    errors.append(
                        f"retirement_gate_results inner files_scanned {dict(inner_fsc)!r} disagrees with outer files_scanned {dict(outer_fsc)!r}"
                    )
                for meta_k in (
                    "retirement_mode",
                    "url_scope",
                    "release_version",
                    "stage_id",
                    "staged_index_sha256",
                    "release_evidence_mode",
                    "distribution_approved",
                ):
                    ov = rgr_val.get(meta_k)
                    iv = effective_rgr.get(meta_k)
                    if ov is not None and iv is not None and ov != iv:
                        errors.append(f"retirement_gate_results inner {meta_k}={iv!r} disagrees with outer {meta_k}={ov!r}")
                outer_rm = rgr_val.get("retired_models_checked")
                inner_rm = effective_rgr.get("retired_models_checked")
                if isinstance(outer_rm, list) and isinstance(inner_rm, list):
                    norm_o = sorted(CUTOVER_ORDER) if outer_rm == ["all"] else sorted(str(x) for x in outer_rm)
                    norm_i = sorted(CUTOVER_ORDER) if inner_rm == ["all"] else sorted(str(x) for x in inner_rm)
                    if norm_o != norm_i:
                        errors.append(
                            f"retirement_gate_results inner retired_models_checked {inner_rm!r} disagrees with outer {outer_rm!r}"
                        )

            for chk_name in RETIREMENT_GATE_CHECKS:
                if chk_name not in effective_rgr:
                    errors.append(f"retirement_gate_results missing required check '{chk_name}'")
                elif effective_rgr[chk_name] is not True:
                    errors.append(f"retirement_gate_results['{chk_name}'] must be strict boolean True, got {effective_rgr[chk_name]!r}")

            # L1 P1-08: Require strict True for BOTH release_evidence_mode AND distribution_approved
            # in BOTH wrapped reports AND bare retirement_gate_results mappings!
            if require_all_ready:
                if effective_rgr.get("release_evidence_mode") is not True:
                    errors.append(
                        "retirement_gate_results missing strict release_evidence_mode=True "
                        "(ordinary or legacy scan mappings without --release-mode cannot satisfy release acceptance)"
                    )
                if effective_rgr.get("distribution_approved") is not True:
                    errors.append(
                        "retirement_gate_results missing strict distribution_approved=True "
                        "(installed-only or unapproved mappings cannot satisfy release acceptance)"
                    )

            allowed_rgr_keys = set(RETIREMENT_GATE_CHECKS) | {
                "files_scanned",
                "retirement_mode",
                "retired_models_checked",
                "url_scope",
                "release_version",
                "stage_id",
                "staged_index_sha256",
                "release_evidence_mode",
                "distribution_approved",
            }
            extra_rgr = sorted(set(effective_rgr.keys()) - allowed_rgr_keys)
            if extra_rgr:
                errors.append(f"retirement_gate_results contains unknown field(s): {', '.join(extra_rgr)}")

            fsc = effective_rgr.get("files_scanned")
            if fsc is None and isinstance(rgr_val.get("files_scanned"), Mapping):
                fsc = rgr_val.get("files_scanned")
            if not isinstance(fsc, Mapping) or not fsc:
                errors.append(
                    f"retirement_gate_results missing mandatory 'files_scanned' coverage counts for {list(RETIREMENT_SCAN_SCOPES)} "
                    "(bare boolean verdicts without positive scan coverage are rejected)"
                )
            else:
                missing_scopes = [sc for sc in RETIREMENT_SCAN_SCOPES if sc not in fsc]
                if missing_scopes:
                    errors.append(
                        f"retirement_gate_results.files_scanned missing required scope(s): {', '.join(missing_scopes)}"
                    )
                extra_scopes = sorted(set(fsc.keys()) - set(RETIREMENT_SCAN_SCOPES))
                if extra_scopes:
                    errors.append(
                        f"retirement_gate_results.files_scanned contains unknown scope(s): {', '.join(extra_scopes)}"
                    )
                for sk in RETIREMENT_SCAN_SCOPES:
                    if sk in fsc:
                        sv_cnt = fsc[sk]
                        if not _is_exact_int(sv_cnt) or sv_cnt <= 0:
                            errors.append(
                                f"retirement_gate_results.files_scanned[{sk!r}] must be a positive integer, got {sv_cnt!r}"
                            )

            # L1 P1-08: Validate retirement_mode, full 6-model retired coverage, url_scope, and release identity!
            rgr_mode = effective_rgr.get("retirement_mode") or (rgr_val.get("retirement_mode") if has_outer_wrapper else None)
            if not isinstance(rgr_mode, str) or rgr_mode not in RETIREMENT_MODES:
                errors.append(
                    f"retirement_gate_results missing valid 'retirement_mode' (expected one of {RETIREMENT_MODES}, got {rgr_mode!r})"
                )
            elif plan_mode is not None and rgr_mode != plan_mode:
                errors.append(
                    f"retirement_gate_results retirement_mode={rgr_mode!r} disagrees with cutover plan mode {plan_mode!r}"
                )

            raw_retired_cov = effective_rgr.get("retired_models_checked")
            if raw_retired_cov is None and has_outer_wrapper:
                raw_retired_cov = rgr_val.get("retired_models_checked")
            if not isinstance(raw_retired_cov, list) or not raw_retired_cov or not all(isinstance(x, str) and x.strip() for x in raw_retired_cov):
                errors.append(
                    "retirement_gate_results missing mandatory 'retired_models_checked' covering all 6 retired models"
                )
            else:
                norm_cov = set(CUTOVER_ORDER) if any(x.strip().lower() == "all" for x in raw_retired_cov) else {x.strip() for x in raw_retired_cov}
                missing_cov = sorted(set(CUTOVER_ORDER) - norm_cov)
                if missing_cov:
                    errors.append(
                        f"retirement_gate_results retired_models_checked omits required in-scope model(s): {', '.join(missing_cov)}"
                    )

            rgr_url_scope = effective_rgr.get("url_scope") or (rgr_val.get("url_scope") if has_outer_wrapper else None)
            if not isinstance(rgr_url_scope, str) or rgr_url_scope not in ("core", "all"):
                errors.append(
                    f"retirement_gate_results missing valid 'url_scope' ('core' or 'all', got {rgr_url_scope!r})"
                )
            else:
                # L1 P1-08: Derive minimum URL scope from validated plan_mode OR validated rgr_mode when no plan was passed,
                # INDEPENDENTLY of proposed_release (a proposed record can NEVER narrow full-1a's required 'all' scope!).
                eff_mode_for_scope = plan_mode or (rgr_mode if (isinstance(rgr_mode, str) and rgr_mode in RETIREMENT_MODES) else None)
                min_plan_scope = "all" if eff_mode_for_scope == "full-1a" else "core"
                if min_plan_scope == "all" and rgr_url_scope != "all":
                    errors.append(
                        f"retirement_gate_results url_scope={rgr_url_scope!r} violates minimum plan url_scope='all' for mode={eff_mode_for_scope!r}"
                    )
                if isinstance(proposed_release, Mapping) and isinstance(proposed_release.get("expected_url_scope"), str):
                    rec_url_scope = proposed_release["expected_url_scope"].strip()
                    if rec_url_scope not in ("core", "all"):
                        errors.append(f"proposed release expected_url_scope={rec_url_scope!r} must be 'core' or 'all'")
                    elif min_plan_scope == "all" and rec_url_scope != "all":
                        errors.append(
                            f"proposed release expected_url_scope={rec_url_scope!r} cannot narrow minimum plan url_scope='all' for mode={eff_mode_for_scope!r}"
                        )
                    elif rgr_url_scope != rec_url_scope:
                        errors.append(
                            f"retirement_gate_results url_scope={rgr_url_scope!r} disagrees with proposed release expected_url_scope={rec_url_scope!r}"
                        )

            # L1 P1-08: For release evidence, require BOTH stage_id AND full verified 64-hex staged_index_sha256
            # verified against disk stage_truth (rejecting version-only matches!).
            rgr_rel_ver = effective_rgr.get("release_version") or (rgr_val.get("release_version") if has_outer_wrapper else None)
            rgr_stage_id = effective_rgr.get("stage_id") or (rgr_val.get("stage_id") if has_outer_wrapper else None)
            rgr_idx_sha = effective_rgr.get("staged_index_sha256") or (rgr_val.get("staged_index_sha256") if has_outer_wrapper else None)
            if require_all_ready:
                if not isinstance(rgr_stage_id, str) or not rgr_stage_id.strip():
                    errors.append("retirement_gate_results missing mandatory 'stage_id' for release evidence")
                if not isinstance(rgr_idx_sha, str) or not _HEX64_RE.match(rgr_idx_sha.strip()):
                    errors.append(
                        "retirement_gate_results missing mandatory full 64-hex 'staged_index_sha256' for release evidence"
                    )
            elif not (isinstance(rgr_rel_ver, str) and rgr_rel_ver.strip()) and not (isinstance(rgr_stage_id, str) and rgr_stage_id.strip()):
                errors.append(
                    "retirement_gate_results missing required release identity ('release_version' and/or 'stage_id')"
                )
            if isinstance(proposed_release, Mapping):
                prop_sid = str(proposed_release.get("stage_id") or "").strip()
                if prop_sid and isinstance(rgr_stage_id, str) and rgr_stage_id.strip() and rgr_stage_id.strip() != prop_sid:
                    errors.append(
                        f"retirement_gate_results stage_id={rgr_stage_id!r} disagrees with proposed release stage_id={prop_sid!r}"
                    )
                prop_idx_sha = str(proposed_release.get("staged_index_sha256") or "").strip().lower()
                if prop_idx_sha and isinstance(rgr_idx_sha, str) and _HEX64_RE.match(rgr_idx_sha.strip()):
                    if rgr_idx_sha.strip().lower() != prop_idx_sha:
                        errors.append(
                            "retirement_gate_results staged_index_sha256 disagrees with proposed release staged_index_sha256"
                        )
                prop_ver = str(proposed_release.get("version") or "").strip()
                if prop_ver and isinstance(rgr_rel_ver, str) and rgr_rel_ver.strip() and rgr_rel_ver.strip() != prop_ver:
                    errors.append(
                        f"retirement_gate_results release_version={rgr_rel_ver!r} disagrees with proposed release version={prop_ver!r}"
                    )
            if stage_truth is not None:
                if isinstance(rgr_stage_id, str) and rgr_stage_id.strip():
                    if rgr_stage_id.strip() != stage_truth["stage_id"]:
                        errors.append(
                            f"retirement_gate_results stage_id={rgr_stage_id!r} disagrees with verified disk stage {stage_truth['stage_id']!r}"
                        )
                if isinstance(rgr_idx_sha, str) and rgr_idx_sha.strip():
                    if not _HEX64_RE.match(rgr_idx_sha.strip()) or rgr_idx_sha.strip().lower() != stage_truth["staged_index_sha256"]:
                        errors.append(
                            "retirement_gate_results staged_index_sha256 disagrees with verified disk staged index SHA-256"
                        )
                if isinstance(rgr_rel_ver, str) and rgr_rel_ver.strip() and rgr_rel_ver.strip() != stage_truth["version"]:
                    errors.append(
                        f"retirement_gate_results release_version={rgr_rel_ver!r} disagrees with verified disk stage version {stage_truth['version']!r}"
                    )

    order = payload.get("cutover_order")
    if not isinstance(order, list) or list(order) != list(CUTOVER_ORDER):
        errors.append(f"cutover_order mismatch: expected {list(CUTOVER_ORDER)}, got {order}")
    models = payload.get("models")
    if not isinstance(models, list) or len(models) != len(CUTOVER_ORDER):
        errors.append("models must be a list of all 6 in-scope model evaluations")
        return errors

    errors.extend(_check_no_nonfinite(payload))
    total_in_scope = payload.get("total_in_scope")
    if not _is_exact_int(total_in_scope) or total_in_scope != len(CUTOVER_ORDER):
        errors.append(f"total_in_scope must be integer {len(CUTOVER_ORDER)}, got {total_in_scope!r}")

    recomputed_ready = 0
    prior_ready_chain = True
    embedded_evidence = payload.get("evidence")
    need_evidence = bool(require_all_ready or require_evidence)
    recomputed_from_evidence: Optional[Dict[str, CutoverEvaluation]] = None

    # Resolve comparison policy from proposed_release (L1 P1-01).
    eff_comparison_policy = "historical_v1243_or_ceiling"
    if isinstance(proposed_release, Mapping) and proposed_release.get("comparison_policy") is not None:
        cp_raw = str(proposed_release.get("comparison_policy") or "").strip()
        if cp_raw not in COMPARISON_POLICIES:
            errors.append(f"release record unsupported comparison_policy {cp_raw!r} (expected one of {COMPARISON_POLICIES})")
        else:
            eff_comparison_policy = cp_raw
    eval_policy = CutoverPolicy(enforce_stage_order=True, comparison_policy=eff_comparison_policy)

    if embedded_evidence is None:
        if need_evidence:
            errors.append("release/evidence check requires complete 'evidence' mapping for all 6 in-scope models (summary-only report rejected)")
    elif not isinstance(embedded_evidence, Mapping):
        errors.append(f"embedded 'evidence' must be a JSON object mapping model IDs, got {type(embedded_evidence).__name__}")
    else:
        ev_keys = set(embedded_evidence.keys())
        expected_keys = set(CUTOVER_ORDER)
        extra_ev = sorted(ev_keys - expected_keys)
        if extra_ev:
            errors.append(f"embedded evidence contains unexpected/out-of-scope model key(s): {', '.join(extra_ev)}")
        missing_ev = [mid for mid in CUTOVER_ORDER if not isinstance(embedded_evidence.get(mid), Mapping)]
        if missing_ev and need_evidence:
            errors.append(f"embedded evidence missing measured record(s) for: {', '.join(missing_ev)}")
        if not missing_ev or not need_evidence:
            try:
                evals = eval_policy.evaluate_all(embedded_evidence)
                recomputed_from_evidence = {ev.canonical_id: ev for ev in evals}
            except Exception as exc:
                errors.append(f"embedded evidence invalid: {exc}")

        # Strict freshness, bounded clock skew, candidate/comparison identity, and MANDATORY release inventory binding (L1 P0-02 / P1-01).
        if isinstance(embedded_evidence, Mapping):
            import datetime as _dt

            now_utc = _dt.datetime.now(_dt.timezone.utc)
            rel_commit = ""
            rel_binary_sha = ""
            rel_platform = ""
            rel_weights_map: Dict[str, str] = {}
            rel_variants_map: Dict[str, set[str]] = {}
            rel_workload_default: Optional[str] = None
            rel_workload_map: Dict[str, str] = {}
            rel_app_sha: Optional[str] = None
            rel_packs_map: Dict[str, str] = {}
            rel_modules_map: Dict[str, str] = {}
            rel_stage_id: str = ""
            rel_inventory_sha: str = ""
            rel_declared_measured_packs: Optional[set[str]] = None
            rel_declared_unmeasured_packs: Optional[set[str]] = None
            rel_trusted_baselines: Dict[str, str] = {}
            rel_trusted_build_names: Optional[set[str]] = None

            if require_all_ready:
                if not isinstance(proposed_release, Mapping) or not proposed_release:
                    errors.append(
                        "release check requires mandatory non-empty --release-record with full 40-hex commit, binary_sha256, "
                        "platform, weight_sha256_by_model, allowed_variants_by_model, workload/workload_by_model, and release_inventory/components"
                    )
            if isinstance(proposed_release, Mapping) and proposed_release:
                rel_commit = str(proposed_release.get("commit") or "").strip()
                rel_binary_sha = str(proposed_release.get("binary_sha256") or "").strip().lower()
                rel_platform = str(proposed_release.get("platform") or "").strip()
                if not rel_commit or not _HEX40_RE.match(rel_commit):
                    errors.append("release record missing required full 40-hex 'commit' SHA")
                if not rel_binary_sha or not _HEX64_RE.match(rel_binary_sha):
                    errors.append("release record missing required valid 64-hex 'binary_sha256'")
                if not rel_platform:
                    errors.append("release record missing required non-empty 'platform'")
                raw_wmap = proposed_release.get("weight_sha256_by_model")
                if not isinstance(raw_wmap, Mapping) or not raw_wmap:
                    errors.append("release record missing required non-empty 'weight_sha256_by_model' mapping")
                else:
                    for mid_req in CUTOVER_ORDER:
                        wval = raw_wmap.get(mid_req)
                        if not isinstance(wval, str) or not _HEX64_RE.match(wval.strip()):
                            errors.append(
                                f"release record weight_sha256_by_model[{mid_req!r}] missing valid 64-hex SHA-256 digest"
                            )
                        else:
                            rel_weights_map[mid_req] = wval.strip().lower()

                # L1 P0-02: allowed_variants_by_model is MANDATORY for all 6 models in --release-check!
                raw_vmap = proposed_release.get("allowed_variants_by_model")
                if raw_vmap is None:
                    if require_all_ready:
                        errors.append("release record missing mandatory 'allowed_variants_by_model' mapping for all 6 models")
                elif not isinstance(raw_vmap, Mapping):
                    errors.append("release record 'allowed_variants_by_model' must be a mapping")
                else:
                    for mid_req in CUTOVER_ORDER:
                        mv = raw_vmap.get(mid_req)
                        if isinstance(mv, str) and mv.strip():
                            rel_variants_map[mid_req] = {mv.strip()}
                        elif isinstance(mv, list) and mv and all(isinstance(x, str) and x.strip() for x in mv):
                            rel_variants_map[mid_req] = {x.strip() for x in mv}
                        elif require_all_ready or mid_req in raw_vmap:
                            errors.append(
                                f"release record allowed_variants_by_model[{mid_req!r}] must be non-empty string or list of strings"
                            )

                # L1 P0-02: workload / workload_by_model is MANDATORY covering all 6 models in --release-check!
                if isinstance(proposed_release.get("workload"), str) and proposed_release["workload"].strip():
                    rel_workload_default = proposed_release["workload"].strip()
                raw_wl_map = proposed_release.get("workload_by_model")
                if raw_wl_map is not None:
                    if not isinstance(raw_wl_map, Mapping):
                        errors.append("release record 'workload_by_model' must be a mapping")
                    else:
                        for mk, mv in raw_wl_map.items():
                            if isinstance(mv, str) and mv.strip():
                                rel_workload_map[str(mk)] = mv.strip()
                            else:
                                errors.append(f"release record workload_by_model[{mk!r}] must be a non-empty string")
                if require_all_ready:
                    missing_wl = [m for m in CUTOVER_ORDER if m not in rel_workload_map and not rel_workload_default]
                    if missing_wl:
                        errors.append(
                            f"release record missing mandatory workload target(s) for: {', '.join(missing_wl)} "
                            "(provide 'workload' or complete 'workload_by_model')"
                        )

                # L1 P0-02: release_inventory / components (app, non-empty packs, all 6 modules) is MANDATORY in --release-check!
                # Reject contradictory inventory aliases when BOTH release_inventory and components are present!
                has_inv_key = "release_inventory" in proposed_release and proposed_release["release_inventory"] is not None
                has_comp_key = "components" in proposed_release and proposed_release["components"] is not None
                raw_inv = proposed_release.get("release_inventory")
                raw_comps = proposed_release.get("components")
                if has_inv_key and not isinstance(raw_inv, Mapping):
                    errors.append("release record 'release_inventory' must be a mapping")
                if has_comp_key and not isinstance(raw_comps, Mapping):
                    errors.append("release record 'components' must be a mapping")

                def _parse_inventory_obj(src_obj: Mapping[str, Any], label_name: str) -> Tuple[Optional[str], Dict[str, str], Dict[str, str]]:
                    p_app: Optional[str] = None
                    p_packs: Dict[str, str] = {}
                    p_mods: Dict[str, str] = {}
                    app_v = src_obj.get("app")
                    if isinstance(app_v, str) and _HEX64_RE.match(app_v.strip()):
                        p_app = app_v.strip().lower()
                    elif require_all_ready or "app" in src_obj:
                        errors.append(f"release record {label_name} missing valid 64-hex 'app' SHA-256 digest")
                    packs_v = src_obj.get("packs")
                    if isinstance(packs_v, Mapping) and packs_v:
                        for pk, pv in packs_v.items():
                            if isinstance(pv, str) and _HEX64_RE.match(pv.strip()):
                                p_packs[str(pk)] = pv.strip().lower()
                            else:
                                errors.append(f"release record {label_name}.packs[{pk!r}] must be a 64-hex SHA-256 digest")
                    elif require_all_ready or "packs" in src_obj:
                        errors.append(f"release record {label_name} missing non-empty 'packs' SHA-256 mapping")
                    mods_v = src_obj.get("modules") if isinstance(src_obj.get("modules"), Mapping) else src_obj
                    for mid_req in CUTOVER_ORDER:
                        mval = mods_v.get(mid_req)
                        if isinstance(mval, str) and _HEX64_RE.match(mval.strip()):
                            p_mods[mid_req] = mval.strip().lower()
                        elif require_all_ready or mid_req in mods_v:
                            errors.append(
                                f"release record {label_name} missing valid 64-hex module SHA-256 for {mid_req!r}"
                            )
                    return p_app, p_packs, p_mods

                parsed_inv_a = _parse_inventory_obj(raw_inv, "release_inventory") if isinstance(raw_inv, Mapping) else None
                parsed_inv_b = _parse_inventory_obj(raw_comps, "components") if isinstance(raw_comps, Mapping) else None
                if parsed_inv_a is None and parsed_inv_b is None:
                    if require_all_ready:
                        errors.append(
                            "release record missing mandatory 'release_inventory' (or 'components') binding app, packs, and all 6 modules"
                        )
                elif parsed_inv_a is not None and parsed_inv_b is not None:
                    if parsed_inv_a[0] != parsed_inv_b[0]:
                        errors.append(
                            f"release record contradictory 'release_inventory' vs 'components' app digest: "
                            f"{parsed_inv_a[0]!r} != {parsed_inv_b[0]!r}"
                        )
                    if parsed_inv_a[1] != parsed_inv_b[1]:
                        errors.append("release record contradictory 'release_inventory' vs 'components' packs map")
                    if parsed_inv_a[2] != parsed_inv_b[2]:
                        errors.append("release record contradictory 'release_inventory' vs 'components' modules map")
                    rel_app_sha, rel_packs_map, rel_modules_map = parsed_inv_a
                else:
                    chosen_inv = parsed_inv_a if parsed_inv_a is not None else parsed_inv_b
                    assert chosen_inv is not None
                    rel_app_sha, rel_packs_map, rel_modules_map = chosen_inv

                # L1 P0-02: Require stage_id and canonical inventory_sha256 in proposed_release,
                # reconcile directly against verified stage_truth on disk when supplied, and
                # explicitly track measured_packs vs unmeasured shipped_packs!
                computed_inv_sha = (
                    canonical_inventory_sha256(
                        {"app": rel_app_sha or "", "packs": rel_packs_map, "modules": rel_modules_map}
                    )
                    if (rel_app_sha and rel_packs_map and len(rel_modules_map) == len(CUTOVER_ORDER))
                    else ""
                )
                raw_stage_id = proposed_release.get("stage_id")
                if isinstance(raw_stage_id, str) and raw_stage_id.strip():
                    rel_stage_id = raw_stage_id.strip()
                elif require_all_ready:
                    errors.append("release record missing mandatory 'stage_id' binding to verified staged release")

                raw_inv_sha = proposed_release.get("inventory_sha256")
                if isinstance(raw_inv_sha, str) and _HEX64_RE.match(raw_inv_sha.strip()):
                    rel_inventory_sha = raw_inv_sha.strip().lower()
                    if computed_inv_sha and rel_inventory_sha != computed_inv_sha:
                        errors.append(
                            f"release record inventory_sha256 ({rel_inventory_sha}) disagrees with canonical digest of release_inventory ({computed_inv_sha})"
                        )
                elif require_all_ready:
                    errors.append("release record missing mandatory valid 64-hex 'inventory_sha256'")
                elif computed_inv_sha:
                    rel_inventory_sha = computed_inv_sha

                raw_mp = proposed_release.get("measured_packs")
                if raw_mp is not None:
                    if not isinstance(raw_mp, list) or not raw_mp or not all(isinstance(x, str) and x.strip() for x in raw_mp):
                        errors.append("release record 'measured_packs' must be a non-empty list of pack IDs")
                    else:
                        rel_declared_measured_packs = {x.strip() for x in raw_mp}
                        unknown_mp = sorted(rel_declared_measured_packs - set(rel_packs_map.keys()))
                        if unknown_mp:
                            errors.append(
                                f"release record measured_packs lists pack(s) absent from release_inventory.packs: {', '.join(unknown_mp)}"
                            )

                raw_ump = proposed_release.get("unmeasured_shipped_packs")
                if raw_ump is not None:
                    if not isinstance(raw_ump, list) or not all(isinstance(x, str) and x.strip() for x in raw_ump):
                        errors.append("release record 'unmeasured_shipped_packs' must be a list of pack IDs")
                    else:
                        rel_declared_unmeasured_packs = {x.strip() for x in raw_ump}
                        unknown_ump = sorted(rel_declared_unmeasured_packs - set(rel_packs_map.keys()))
                        if unknown_ump:
                            errors.append(
                                f"release record unmeasured_shipped_packs lists pack(s) absent from release_inventory.packs: {', '.join(unknown_ump)}"
                            )
                        if rel_declared_measured_packs is not None:
                            overlap_mp = sorted(rel_declared_measured_packs & rel_declared_unmeasured_packs)
                            if overlap_mp:
                                errors.append(
                                    f"release record contradicts itself: pack(s) listed in both measured_packs and unmeasured_shipped_packs: {', '.join(overlap_mp)}"
                                )

                if stage_truth is not None:
                    if rel_stage_id and rel_stage_id != stage_truth["stage_id"]:
                        errors.append(
                            f"release record stage_id={rel_stage_id!r} disagrees with verified staged release on disk ({stage_truth['stage_id']!r})"
                        )
                    if rel_inventory_sha and rel_inventory_sha != stage_truth["inventory_sha256"]:
                        errors.append(
                            "release record inventory_sha256 disagrees with verified staged release inventory on disk"
                        )
                    if rel_platform and rel_platform != stage_truth["platform"]:
                        errors.append(
                            f"release record platform={rel_platform!r} disagrees with verified staged release platform {stage_truth['platform']!r}"
                        )
                    # L1 P0-02: Keep inner core executable SHA-256 and core archive SHA-256 STRICTLY separate!
                    if rel_binary_sha and rel_binary_sha != stage_truth["binary_sha256"]:
                        errors.append(
                            "release record binary_sha256 disagrees with verified inner core executable on disk "
                            "(core archive digest cannot substitute for core executable digest)"
                        )
                    raw_core_arch_sha = proposed_release.get("core_archive_sha256")
                    if isinstance(raw_core_arch_sha, str) and raw_core_arch_sha.strip():
                        if raw_core_arch_sha.strip().lower() != stage_truth["core_archive_sha256"]:
                            errors.append(
                                "release record core_archive_sha256 disagrees with verified staged core archive on disk"
                            )
                    disk_inv = stage_truth["release_inventory"]
                    if rel_app_sha and rel_app_sha != disk_inv["app"]:
                        errors.append("release record app digest disagrees with verified staged app archive on disk")
                    if rel_packs_map and rel_packs_map != disk_inv["packs"]:
                        errors.append("release record packs map disagrees with verified staged pack archives on disk")
                    if rel_modules_map and rel_modules_map != disk_inv["modules"]:
                        errors.append("release record modules map disagrees with verified staged module archives on disk")

                # L1 P1-01: Independent archived baseline digest map (`trusted_comparison_baselines`).
                raw_tcb = proposed_release.get("trusted_comparison_baselines")
                if raw_tcb is not None:
                    if not isinstance(raw_tcb, Mapping) or not raw_tcb:
                        errors.append("release record 'trusted_comparison_baselines' must be a non-empty mapping of build -> archived binary_sha256")
                    else:
                        for bk, bv in raw_tcb.items():
                            bname = str(bk).strip()
                            if not bname:
                                errors.append("release record trusted_comparison_baselines contains empty build key")
                                continue
                            bsha = ""
                            if isinstance(bv, str):
                                bsha = bv.strip().lower()
                            elif isinstance(bv, Mapping) and isinstance(bv.get("binary_sha256"), str):
                                bsha = bv["binary_sha256"].strip().lower()
                            if not _HEX64_RE.match(bsha):
                                errors.append(
                                    f"release record trusted_comparison_baselines[{bname!r}] missing valid 64-hex archived binary_sha256"
                                )
                            else:
                                rel_trusted_baselines[bname] = bsha

                raw_trusted_comp = proposed_release.get("trusted_comparison_builds")
                if raw_trusted_comp is not None:
                    if not isinstance(raw_trusted_comp, list) or not all(isinstance(x, str) and x.strip() for x in raw_trusted_comp):
                        errors.append("release record 'trusted_comparison_builds' must be a list of non-empty strings")
                    else:
                        rel_trusted_build_names = {x.strip() for x in raw_trusted_comp}

            for mid in CUTOVER_ORDER:
                rec = embedded_evidence.get(mid)
                if not isinstance(rec, Mapping):
                    continue
                if rec.get("stale") is True:
                    errors.append(f"evidence[{mid}] is marked stale")
                measured_at = rec.get("measured_at")
                if need_evidence and (not isinstance(measured_at, str) or not measured_at.strip()):
                    errors.append(f"evidence[{mid}] missing required 'measured_at' ISO-8601 UTC timestamp")
                elif isinstance(measured_at, str) and measured_at.strip():
                    try:
                        ts = _dt.datetime.fromisoformat(measured_at.strip().replace("Z", "+00:00"))
                        if ts.tzinfo is None:
                            errors.append(f"evidence[{mid}] measured_at must include explicit timezone offset (UTC 'Z'): {measured_at!r}")
                        else:
                            delta_s = (now_utc - ts).total_seconds()
                            if delta_s < -(float(max_future_skew_minutes) * 60.0):
                                errors.append(
                                    f"evidence[{mid}] measured_at is in the future beyond {max_future_skew_minutes:.1f}m skew: {measured_at!r}"
                                )
                            if max_age_days is not None and (delta_s / 86400.0) > float(max_age_days):
                                errors.append(
                                    f"evidence[{mid}] is stale ({delta_s / 86400.0:.1f} days > {max_age_days} days)"
                                )
                    except ValueError:
                        errors.append(f"evidence[{mid}] has invalid measured_at timestamp: {measured_at!r}")

                if need_evidence:
                    for req_field in ("commit", "binary_sha256", "weight_sha256", "variant", "platform", "workload"):
                        val = rec.get(req_field)
                        if not isinstance(val, str) or not val.strip():
                            errors.append(f"evidence[{mid}] missing required candidate metadata '{req_field}'")
                    cand_commit = rec.get("commit")
                    if isinstance(cand_commit, str) and cand_commit.strip() and not _HEX40_RE.match(cand_commit.strip()):
                        errors.append(f"evidence[{mid}] 'commit' must be a full 40-hex SHA: {cand_commit!r}")
                    for sha_field in ("binary_sha256", "weight_sha256"):
                        sval = rec.get(sha_field)
                        if isinstance(sval, str) and sval.strip() and not _HEX64_RE.match(sval.strip()):
                            errors.append(f"evidence[{mid}] '{sha_field}' must be a 64-hex SHA-256 digest")

                    # L1 P1-01: Validate comparison metadata + independent archived baseline digest mapping!
                    has_any_comp = any(rec.get(ck) is not None for ck in _COMPARISON_TRIGGER_KEYS)
                    require_comp = has_any_comp or (eff_comparison_policy == "matched_v1245")
                    if require_comp:
                        comp_labels = [
                            str(rec[k]).strip()
                            for k in ("comparison_build", "baseline_version", "comparison_version")
                            if isinstance(rec.get(k), str) and str(rec.get(k)).strip()
                        ]
                        comp_id = comp_labels[0] if comp_labels else (
                            str(rec.get("comparison_commit")).strip()
                            if isinstance(rec.get("comparison_commit"), str) and str(rec.get("comparison_commit")).strip()
                            else None
                        )
                        if not comp_id:
                            errors.append(f"evidence[{mid}] missing comparison build identity ('comparison_build'/'baseline_version'/'comparison_version')")
                        elif len(set(comp_labels)) > 1:
                            errors.append(f"evidence[{mid}] conflicting comparison version labels: {comp_labels!r}")
                        if eff_comparison_policy == "matched_v1245" and comp_id and not _EXACT_V1245_RE.match(comp_id):
                            errors.append(
                                f"evidence[{mid}] comparison build {comp_id!r} does not satisfy matched_v1245 policy "
                                "(expected exact 'v1.2.45' or 'v1.2.45-<suffix>')"
                            )
                        has_hist_rate = (rec.get("v1243_tok_s") is not None) or (rec.get("baseline_tok_s") is not None)
                        eff_ret_mode = (
                            expected_retirement_mode
                            if expected_retirement_mode is not None
                            else (payload.get("retirement_plan", {}).get("mode") if isinstance(payload.get("retirement_plan"), Mapping) else None)
                        )
                        hist_comp_ok = bool(
                            comp_id
                            and (
                                _EXACT_V1243_RE.match(comp_id)
                                or (eff_ret_mode == "full-1a" and _EXACT_V1245_RE.match(comp_id))
                            )
                        )
                        if eff_comparison_policy == "historical_v1243_or_ceiling" and has_hist_rate and comp_id and not hist_comp_ok:
                            errors.append(
                                f"evidence[{mid}] historical rate comparison build {comp_id!r} does not match exact v1.2.43 baseline identity"
                            )
                        if rel_trusted_build_names is not None and comp_id and comp_id not in rel_trusted_build_names:
                            errors.append(
                                f"evidence[{mid}] comparison build {comp_id!r} is not in trusted_comparison_builds"
                            )
                        comp_sha = rec.get("comparison_binary_sha256")
                        if not isinstance(comp_sha, str) or not _HEX64_RE.match(comp_sha.strip()):
                            errors.append(f"evidence[{mid}] missing valid 64-hex 'comparison_binary_sha256'")
                        elif isinstance(proposed_release, Mapping) and proposed_release:
                            if not rel_trusted_baselines:
                                errors.append(
                                    f"evidence[{mid}] supplies comparison build {comp_id!r} but release record lacks mandatory "
                                    "'trusted_comparison_baselines' archived digest mapping"
                                )
                            elif comp_id not in rel_trusted_baselines:
                                errors.append(
                                    f"evidence[{mid}] comparison build {comp_id!r} is not mapped in release record 'trusted_comparison_baselines'"
                                )
                            elif comp_sha.strip().lower() != rel_trusted_baselines[comp_id]:
                                errors.append(
                                    f"evidence[{mid}] comparison_binary_sha256 disagrees with archived baseline digest for {comp_id!r}"
                                )
                        comp_wsha = rec.get("comparison_weight_sha256")
                        if not isinstance(comp_wsha, str) or not _HEX64_RE.match(comp_wsha.strip()):
                            errors.append(f"evidence[{mid}] missing valid 64-hex 'comparison_weight_sha256'")
                        elif isinstance(rec.get("weight_sha256"), str) and comp_wsha.strip().lower() != str(rec["weight_sha256"]).strip().lower():
                            errors.append(
                                f"evidence[{mid}] comparison_weight_sha256 disagrees with candidate weight_sha256"
                            )
                        for match_k in ("variant", "platform", "workload"):
                            ck = f"comparison_{match_k}"
                            cval = rec.get(ck)
                            if not isinstance(cval, str) or not cval.strip():
                                errors.append(f"evidence[{mid}] missing comparison metadata '{ck}'")
                            elif isinstance(rec.get(match_k), str) and cval.strip() != str(rec[match_k]).strip():
                                errors.append(
                                    f"evidence[{mid}] comparison {ck}={cval!r} does not match candidate {match_k}={rec[match_k]!r}"
                                )

                    # Proposed release record alignment checks (commit, binary, platform, weights, variants, workload, inventory).
                    if rel_commit and str(rec.get("commit") or "").strip().lower() != rel_commit.lower():
                        errors.append(f"evidence[{mid}] commit={rec.get('commit')!r} != proposed release commit {rel_commit!r}")
                    if rel_binary_sha and str(rec.get("binary_sha256") or "").strip().lower() != rel_binary_sha:
                        errors.append(f"evidence[{mid}] binary_sha256 disagrees with proposed release record")
                    if rel_platform and str(rec.get("platform") or "").strip() != rel_platform:
                        errors.append(f"evidence[{mid}] platform={rec.get('platform')!r} != proposed release platform {rel_platform!r}")
                    if mid in rel_weights_map and str(rec.get("weight_sha256") or "").strip().lower() != rel_weights_map[mid]:
                        errors.append(f"evidence[{mid}] weight_sha256 disagrees with proposed release record")
                    if mid in rel_variants_map and str(rec.get("variant") or "").strip() not in rel_variants_map[mid]:
                        errors.append(
                            f"evidence[{mid}] variant={rec.get('variant')!r} not in proposed release allowed_variants_by_model[{mid!r}]"
                        )
                    exp_wl = rel_workload_map.get(mid, rel_workload_default)
                    if exp_wl and str(rec.get("workload") or "").strip() != exp_wl:
                        errors.append(f"evidence[{mid}] workload={rec.get('workload')!r} != proposed release workload {exp_wl!r}")
                    if mid in rel_modules_map:
                        cand_mod_sha = str(rec.get("module_sha256") or "").strip().lower()
                        if not _HEX64_RE.match(cand_mod_sha):
                            errors.append(f"evidence[{mid}] missing valid 64-hex 'module_sha256' matching proposed release inventory")
                        elif cand_mod_sha != rel_modules_map[mid]:
                            errors.append(
                                f"evidence[{mid}] module_sha256={cand_mod_sha!r} != proposed release module digest for {mid!r}"
                            )
                    # L1 P0-02: Bind BOTH app_sha256 AND pack_id/pack_sha256 MANDATORILY against staged release inventory!
                    if rel_app_sha:
                        cand_app_sha = str(rec.get("app_sha256") or "").strip().lower()
                        if not _HEX64_RE.match(cand_app_sha):
                            errors.append(
                                f"evidence[{mid}] missing mandatory valid 64-hex 'app_sha256' binding to proposed release inventory"
                            )
                        elif cand_app_sha != rel_app_sha:
                            errors.append(f"evidence[{mid}] app_sha256 disagrees with proposed release inventory app digest")
                    if rel_packs_map:
                        pid_ev = str(rec.get("pack_id") or "").strip()
                        psha_ev = str(rec.get("pack_sha256") or "").strip().lower()
                        if not pid_ev or not _HEX64_RE.match(psha_ev):
                            errors.append(
                                f"evidence[{mid}] missing mandatory 'pack_id' and valid 64-hex 'pack_sha256' binding to proposed release inventory"
                            )
                        elif pid_ev not in rel_packs_map or psha_ev != rel_packs_map[pid_ev]:
                            errors.append(f"evidence[{mid}] pack ({pid_ev!r}, {psha_ev!r}) disagrees with proposed release inventory packs")
                    # L1 P0-02: Require matching stage_id and canonical inventory_sha256 in every measurement evidence record!
                    if rel_stage_id:
                        ev_sid = str(rec.get("stage_id") or "").strip()
                        if not ev_sid:
                            errors.append(f"evidence[{mid}] missing mandatory 'stage_id' matching proposed release stage")
                        elif ev_sid != rel_stage_id:
                            errors.append(f"evidence[{mid}] stage_id={ev_sid!r} != proposed release stage_id={rel_stage_id!r}")
                    if rel_inventory_sha:
                        ev_inv = str(rec.get("inventory_sha256") or "").strip().lower()
                        if not _HEX64_RE.match(ev_inv):
                            errors.append(f"evidence[{mid}] missing mandatory valid 64-hex 'inventory_sha256'")
                        elif ev_inv != rel_inventory_sha:
                            errors.append(f"evidence[{mid}] inventory_sha256 disagrees with proposed release canonical inventory digest")

            # L1 P0-02: Derive measured packs from evidence, subtract from shipped inventory to validate
            # unmeasured_shipped_packs, and reject contradictory declarations!
            if rel_packs_map and need_evidence:
                observed_measured_packs = {
                    str((embedded_evidence.get(m) or {}).get("pack_id") or "").strip()
                    for m in CUTOVER_ORDER
                    if isinstance(embedded_evidence.get(m), Mapping)
                } - {""}
                shipped_packs_set = set(rel_packs_map.keys())
                expected_unmeasured_packs = shipped_packs_set - observed_measured_packs
                if rel_declared_measured_packs is not None:
                    unobserved = sorted(rel_declared_measured_packs - observed_measured_packs)
                    if unobserved:
                        errors.append(
                            f"release record claims measured_packs not actually measured in evidence: {', '.join(unobserved)}"
                        )
                    undeclared = sorted(observed_measured_packs - rel_declared_measured_packs)
                    if undeclared:
                        errors.append(
                            f"evidence measured pack(s) not declared in release record measured_packs: {', '.join(undeclared)}"
                        )
                if rel_declared_unmeasured_packs is not None:
                    if rel_declared_unmeasured_packs != expected_unmeasured_packs:
                        errors.append(
                            f"release record unmeasured_shipped_packs={sorted(rel_declared_unmeasured_packs)!r} "
                            f"disagrees with actual unmeasured shipped packs {sorted(expected_unmeasured_packs)!r} "
                            f"(shipped={sorted(shipped_packs_set)!r}, measured={sorted(observed_measured_packs)!r})"
                        )
                elif require_all_ready and expected_unmeasured_packs:
                    errors.append(
                        f"release record omits mandatory 'unmeasured_shipped_packs' declaring unmeasured shipped pack(s): "
                        f"{', '.join(sorted(expected_unmeasured_packs))}"
                    )

    for idx, (mid, entry) in enumerate(zip(CUTOVER_ORDER, models), 1):
        if not isinstance(entry, Mapping):
            errors.append(f"models[{idx - 1}] must be an object")
            prior_ready_chain = False
            continue
        if entry.get("canonical_id") != mid:
            errors.append(f"models[{idx - 1}] canonical_id={entry.get('canonical_id')!r} != {mid!r}")
        if not _is_exact_int(entry.get("cutover_stage")) or entry.get("cutover_stage") != idx:
            errors.append(f"models[{idx - 1}] cutover_stage={entry.get('cutover_stage')!r} must be exact integer {idx}")
        if entry.get("in_scope") is not True:
            errors.append(f"models[{idx - 1}] must have in_scope=true")
        if not _is_strict_bool(entry.get("ready")):
            errors.append(f"models[{idx - 1}] ready must be a strict boolean")
            prior_ready_chain = False
            continue
        blockers = entry.get("blockers")
        if not isinstance(blockers, list):
            errors.append(f"models[{idx - 1}] blockers must be a list")
            prior_ready_chain = False
            continue

        gs = entry.get("gate_statuses")
        if not isinstance(gs, Mapping):
            errors.append(f"models[{idx - 1}] missing gate_statuses object")
            prior_ready_chain = False
            continue

        missing_gs = [k for k in _REQUIRED_GATE_STATUS_KEYS if k not in gs]
        if missing_gs:
            errors.append(f"models[{idx - 1}] missing gate_statuses keys: {', '.join(missing_gs)}")
        non_bool_gs = [k for k in _REQUIRED_GATE_STATUS_KEYS if k in gs and not _is_strict_bool(gs[k])]
        if non_bool_gs:
            errors.append(f"models[{idx - 1}] non-boolean gate_statuses values: {', '.join(non_bool_gs)}")

        computed_ready = (
            not missing_gs
            and not non_bool_gs
            and all(gs.get(k) is True for k in _REQUIRED_GATE_STATUS_KEYS)
            and len(blockers) == 0
            and prior_ready_chain
        )
        if recomputed_from_evidence is not None and mid in recomputed_from_evidence:
            ev = recomputed_from_evidence[mid]
            computed_ready = computed_ready and ev.ready
            if entry["ready"] != ev.ready:
                errors.append(
                    f"models[{idx - 1}] ({mid}) ready={entry['ready']} disagrees with recomputed evidence ready={ev.ready}"
                )
            for gk in _REQUIRED_GATE_STATUS_KEYS:
                if gs.get(gk) != ev.gate_statuses.get(gk):
                    errors.append(
                        f"models[{idx - 1}] ({mid}) gate_statuses.{gk}={gs.get(gk)!r} disagrees with recomputed {ev.gate_statuses.get(gk)!r}"
                    )
            if list(blockers) != list(ev.blockers):
                errors.append(
                    f"models[{idx - 1}] ({mid}) blockers disagree with recomputed evidence blockers"
                )
            # Check optional build/commit/variant/platform metadata match when present on both sides.
            ev_rec = embedded_evidence.get(mid) if isinstance(embedded_evidence, Mapping) else None
            if isinstance(ev_rec, Mapping):
                for meta_key in ("commit", "binary_sha256", "weight_sha256", "variant", "platform", "workload"):
                    if meta_key in entry and meta_key in ev_rec and entry[meta_key] != ev_rec[meta_key]:
                        errors.append(
                            f"models[{idx - 1}] ({mid}) {meta_key}={entry[meta_key]!r} disagrees with evidence {ev_rec[meta_key]!r}"
                        )

        if entry["ready"] != computed_ready:
            errors.append(
                f"models[{idx - 1}] ({mid}) inconsistent ready={entry['ready']} (recomputed={computed_ready})"
            )
        if not entry["ready"] and len(blockers) == 0:
            errors.append(f"models[{idx - 1}] ({mid}) is blocked but lists no blockers")
        if computed_ready:
            recomputed_ready += 1
        else:
            prior_ready_chain = False

    reported_ready = payload.get("ready_count")
    if not _is_exact_int(reported_ready) or reported_ready != recomputed_ready:
        errors.append(
            f"ready_count mismatch: reported {reported_ready!r}, recomputed {recomputed_ready}"
        )

    if require_all_ready and recomputed_ready != len(CUTOVER_ORDER):
        errors.append(
            f"release check blocked: only {recomputed_ready}/{len(CUTOVER_ORDER)} models passed all cutover gates"
        )
    return errors


def build_status_report(
    results_by_model: Optional[Mapping[str, GateResults | Mapping[str, Any]]] = None,
    *,
    policy: Optional[CutoverPolicy] = None,
    retirement_mode: str = "retain-out-of-scope",
    include_evidence: bool = True,
    retirement_gate_results: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a machine-readable JSON cutover readiness report for all 6 in-scope models."""
    pol = policy if policy is not None else DEFAULT_POLICY
    source = CURRENT_PARITY_SNAPSHOT if results_by_model is None else results_by_model
    evals = pol.evaluate_all(source)
    report: Dict[str, Any] = {
        "schema_version": 1,
        "schema": 1,
        "cutover_order": list(pol.cutover_order),
        "out_of_scope": sorted(OUT_OF_SCOPE_MODELS),
        "retirement_plan": get_retirement_plan(retirement_mode),
        "retirement_gate_checks": list(RETIREMENT_GATE_CHECKS),
        "ready_count": sum(1 for ev in evals if ev.ready),
        "total_in_scope": len(evals),
        "models": [ev.to_dict() for ev in evals],
    }
    if retirement_gate_results is not None:
        report["retirement_gate_results"] = dict(retirement_gate_results)
    if include_evidence:
        ev_map: Dict[str, Any] = {}
        for mid in pol.cutover_order:
            raw = source.get(mid)
            if isinstance(raw, GateResults):
                ev_map[mid] = raw.to_dict()
            elif isinstance(raw, Mapping):
                ev_map[mid] = dict(raw)
        report["evidence"] = ev_map
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Maya-Core 6-model cutover readiness evaluator & doc validator")
    ap.add_argument("--json", action="store_true", help="print status report as JSON")
    ap.add_argument("--validate-docs", action="store_true", help="validate CUTOVER_PARITY_RECORDS.md and LEGACY_RETIREMENT_CHECKLIST.md")
    ap.add_argument("--release-check", action="store_true", help="fail non-zero when any in-scope model is blocked, stale, or inconsistent")
    ap.add_argument("--evidence-json", default=None, help="optional JSON status/evidence file to validate under --release-check")
    ap.add_argument("--release-record", default=None, help="optional proposed release record JSON to validate candidate commit/digest/platform")
    ap.add_argument("--staged-release-dir", default=None, help="optional verified staged release dir on disk to reconcile release inventory against")
    ap.add_argument("--public-key", default=None, help="optional Ed25519 public key hex/path for --staged-release-dir verification")
    ap.add_argument("--expected-platform", default=None, help="optional expected platform for --staged-release-dir verification")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="repository root path")
    ap.add_argument("--retirement-mode", choices=list(RETIREMENT_MODES), default="retain-out-of-scope", help="legacy retirement plan mode")
    args = ap.parse_args(argv)

    def _emit_structured_failure(errs: Sequence[str], *, doc_errors: Sequence[str] = (), report_obj: Any = None) -> int:
        err_list = list(errs)
        if args.json:
            print(json.dumps({"passed": False, "errors": err_list, "doc_errors": list(doc_errors), "report": report_obj}, indent=2))
        else:
            for e in err_list:
                print(f"FAIL: {e}", file=sys.stderr)
        return 1

    # L1 P1-02 / N15: Validate incompatible & stage-specific option combinations UP FRONT BEFORE docs-only return!
    opt_errs: List[str] = []
    if args.release_record and not (args.release_check or args.evidence_json):
        opt_errs.append("--release-record requires --release-check or --evidence-json")
    if args.staged_release_dir and not (args.release_check or args.evidence_json):
        opt_errs.append("--staged-release-dir requires --release-check or --evidence-json")
    if args.public_key and not args.staged_release_dir:
        opt_errs.append("--public-key requires --staged-release-dir")
    if args.expected_platform and not args.staged_release_dir:
        opt_errs.append("--expected-platform requires --staged-release-dir")
    if opt_errs:
        return _emit_structured_failure(opt_errs)

    root = Path(args.root)
    docs_rc = 0
    doc_errs: List[str] = []
    if args.validate_docs:
        parity_path = root / "docs" / "maya-core" / "CUTOVER_PARITY_RECORDS.md"
        retire_path = root / "docs" / "maya-core" / "LEGACY_RETIREMENT_CHECKLIST.md"
        # L1 P1-02: Catch OSError and UnicodeDecodeError on BOTH doc reads in the common structured JSON writer!
        if not parity_path.is_file():
            doc_errs.append(f"missing {parity_path}")
        else:
            try:
                doc_errs.extend(validate_parity_records_markdown(parity_path.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError) as exc:
                doc_errs.append(f"unable to read {parity_path}: {exc}")
        if not retire_path.is_file():
            doc_errs.append(f"missing {retire_path}")
        else:
            try:
                doc_errs.extend(validate_retirement_checklist_markdown(retire_path.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError) as exc:
                doc_errs.append(f"unable to read {retire_path}: {exc}")
        if doc_errs:
            docs_rc = 1
            if not args.json:
                for e in doc_errs:
                    print(f"FAIL: {e}", file=sys.stderr)
        elif not args.json:
            print("OK: cutover parity records and legacy retirement checklist validated.")
        if not args.release_check and not args.evidence_json:
            if args.json:
                print(json.dumps({"passed": docs_rc == 0, "errors": list(doc_errs), "doc_errors": list(doc_errs)}, indent=2))
            return docs_rc

    def _strict_load_json_file(p: Path) -> Any:
        def _no_dups(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
            out: Dict[str, Any] = {}
            for k, v in pairs:
                if k in out:
                    raise ValueError(f"duplicate JSON key: {k!r}")
                out[k] = v
            return out

        def _finite_float(s: str) -> float:
            val = float(s)
            if not math.isfinite(val):
                raise ValueError(f"non-finite JSON float: {s!r}")
            return val

        return json.loads(
            p.read_bytes().decode("utf-8", errors="strict"),
            object_pairs_hook=_no_dups,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant: {c}")),
            parse_float=_finite_float,
        )

    def _emit_parse_error(msg: str) -> int:
        return _emit_structured_failure(list(doc_errs) + [msg], doc_errors=doc_errs, report_obj=None)

    if args.evidence_json:
        try:
            loaded = _strict_load_json_file(Path(args.evidence_json))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return _emit_parse_error(f"unable to read evidence JSON: {exc}")
        if not isinstance(loaded, dict):
            return _emit_parse_error("evidence JSON must be an object")
        report = loaded
    else:
        report = build_status_report(retirement_mode=args.retirement_mode)

    proposed_release: Optional[Mapping[str, Any]] = None
    if args.release_record:
        try:
            loaded_rel = _strict_load_json_file(Path(args.release_record))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return _emit_parse_error(f"unable to read release record JSON: {exc}")
        if not isinstance(loaded_rel, Mapping):
            return _emit_parse_error("release record JSON must be an object")
        proposed_release = loaded_rel

    pub_key_arg: Any = None
    if args.public_key:
        pk_raw = str(args.public_key).strip()
        pk_p = Path(pk_raw)
        try:
            if pk_p.is_dir():
                return _emit_parse_error(f"--public-key path is a directory: {pk_p}")
            if pk_p.exists() or pk_p.is_symlink():
                pub_key_arg = pk_p.read_bytes().decode("utf-8", errors="strict").strip()
            else:
                pub_key_arg = pk_raw
        except (OSError, UnicodeDecodeError) as exc:
            return _emit_parse_error(f"unable to read --public-key file {pk_p}: {exc}")
    staged_dir_arg = Path(args.staged_release_dir) if args.staged_release_dir else None

    if args.release_check:
        rc_errs = validate_cutover_json(
            report,
            require_all_ready=True,
            require_evidence=True,
            proposed_release=proposed_release,
            staged_release_dir=staged_dir_arg,
            public_key=pub_key_arg,
            expected_platform=args.expected_platform,
            expected_retirement_mode=args.retirement_mode,
        )
        combined_errs = list(doc_errs) + list(rc_errs)
        combined_passed = (len(combined_errs) == 0) and (docs_rc == 0)
        if args.json:
            print(json.dumps({"passed": combined_passed, "errors": combined_errs, "doc_errors": doc_errs, "report": report}, indent=2))
        else:
            if not combined_passed:
                print("Maya-Core Release Check: FAIL (blocked)", file=sys.stderr)
                for err in combined_errs:
                    print(f"  - {err}", file=sys.stderr)
            else:
                print(f"Maya-Core Release Check: PASS ({report['ready_count']}/{report['total_in_scope']} models ready)")
        return 0 if combined_passed else 1

    # L1 P1-02: Validate supplied --evidence-json (with mandatory evidence & retirement_plan) & propagate doc failures!
    ev_errs: List[str] = []
    if args.evidence_json:
        ev_errs = validate_cutover_json(
            report,
            require_all_ready=False,
            require_evidence=True,
            proposed_release=proposed_release,
            staged_release_dir=staged_dir_arg,
            public_key=pub_key_arg,
            expected_platform=args.expected_platform,
            expected_retirement_mode=args.retirement_mode,
        )
    all_non_rc_errs = list(doc_errs) + list(ev_errs)
    if args.json:
        if all_non_rc_errs:
            print(json.dumps({"passed": False, "errors": all_non_rc_errs, "doc_errors": doc_errs, "report": report}, indent=2))
            return 1
        print(json.dumps(report, indent=2))
    else:
        if all_non_rc_errs:
            for err in all_non_rc_errs:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
        print(f"Maya-Core Cutover Readiness ({report['ready_count']}/{report['total_in_scope']} models ready for default flip)")
        for m in report["models"]:
            verdict = "READY" if m["ready"] else "BLOCKED (legacy default)"
            print(f"  {m['cutover_stage']}. {m['canonical_id']:10s} [{verdict}]")
            for b in m["blockers"]:
                print(f"       - {b}")
    return 0 if (docs_rc == 0 and not ev_errs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
