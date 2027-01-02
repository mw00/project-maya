# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/modules.md
"""Strict 6-model catalog, memory estimator, and retired-model v1.2.48 guidance.

Only the 6 approved MayaEngine v2.0.0 models are selectable:
  1. ``qwen4moe``   - Qwen4-35B-A3B MoE
  2. ``ik2``        - Inkling 2 Mini (26B looped; Inkling 2 Small stays on v1.2.48)
  3. ``nemochonk``  - Mistral 5 Nano (NemoChonk-Nano-95B-A7B)
  4. ``glm53``      - GLM-5.3-Flash (GLM-5.3 744B stays on v1.2.48)
  5. ``ds4``        - DeepSeek-V4.1-Flash
  6. ``hy4``        - Hy4-Flash / Hy4.1-Flash

Excluded legacy models (``mm3``, ``ling``, ``qwen38``, ``glm53-744b``,
``ik2-small``) are strictly rejected from v2.0.0 selection/import with an
actionable compatibility message pointing users to ``v1.2.48`` while leaving
existing user files untouched.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .manager import verify_sha256_any
from .release_index import IN_SCOPE_MODELS, OUT_OF_SCOPE_MODELS
from .repo_identity import LEGACY_V1245_RELEASE_URL, LEGACY_V1248_RELEASE_URL
from ..pricing import (
    CANONICAL_MODEL_SPECS,
    DEFAULT_API_PRICES,
    PRICES_AS_OF,
    SUPPORTED_QUANT_IDS,
    default_api_price_for,
)

V1248_TAG = "v1.2.48"
V1245_TAG = V1248_TAG


@dataclass(frozen=True)
class QuantOption:
    """One selectable quantisation entry for an in-scope model."""

    quant_id: str
    display_name: str
    format: str
    weights_gb: float
    drafter_gb: float = 0.0
    vision_gb: float = 0.0
    kv_per_32k_gb: float = 1.5
    min_vram_gb: float = 8.0
    min_ram_gb: float = 16.0
    recommended: bool = False
    size_bytes: Optional[int] = None
    quant_type: str = ""
    sha256: Optional[str] = None
    approved_shard_digests: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelCatalogEntry:
    """Catalog definition for one of the 6 approved v2.0.0 models."""

    model_id: str
    display_name: str
    variant_scope: str
    architecture_hints: Tuple[str, ...]
    aliases: Tuple[str, ...]
    supports_vision: bool
    drafter_kind: str
    default_context: int
    quants: Tuple[QuantOption, ...]
    description: str
    max_context: int = 262144
    api_price: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetiredModelNotice:
    """Compatibility redirect notice for models retired in v2.0.0."""

    model_id: str
    display_name: str
    reason: str
    recommended_release: str = V1248_TAG
    release_url: str = LEGACY_V1248_RELEASE_URL

    def format_message(self) -> str:
        return (
            f"{self.display_name} ({self.model_id}) is not included in MayaEngine v2.0.0: "
            f"{self.reason}. Your existing model files and settings are untouched. "
            f"Use Maya {self.recommended_release} ({self.release_url}) to run this model."
        )


class RetiredModelError(ValueError):
    """Raised when a user selects or imports a retired model or variant."""

    def __init__(self, notice: RetiredModelNotice) -> None:
        super().__init__(notice.format_message())
        self.notice = notice


RETIRED_MODELS: Mapping[str, RetiredModelNotice] = {
    "mm3": RetiredModelNotice(
        model_id="mm3",
        display_name="MiniMax-M3.1-Flash",
        reason="retired legacy engine family outside the 6-model v2.0.0 core scope",
    ),
    "ling": RetiredModelNotice(
        model_id="ling",
        display_name="Ling-3.2-Air",
        reason="retired legacy engine family outside the 6-model v2.0.0 core scope",
    ),
    "qwen38": RetiredModelNotice(
        model_id="qwen38",
        display_name="Qwen-3.8-Flash-Next",
        reason="retired legacy engine family outside the 6-model v2.0.0 core scope",
    ),
    "glm53-744b": RetiredModelNotice(
        model_id="glm53-744b",
        display_name="GLM-5.3-744B",
        reason="only GLM-5.3-Flash is supported in v2.0.0 (744B remains on legacy v1.2.48)",
    ),
    "ik2-small": RetiredModelNotice(
        model_id="ik2-small",
        display_name="Inkling 2 Small (594B)",
        reason="only Inkling 2 Mini (26B) is supported in v2.0.0 (Small 594B remains on legacy v1.2.48)",
    ),
}

_RETIRED_ALIAS_MAP: Dict[str, str] = {
    **{model_id: model_id for model_id in RETIRED_MODELS},
    "minimax": "mm3",
    "minimax_m3": "mm3",
    "minimax-m3": "mm3",
    "minimax-m3.1": "mm3",
    "minimax-m3.1-flash": "mm3",
    "ling3_2": "ling",
    "ling3.2": "ling",
    "ling-3.2-air": "ling",
    "qwen3.8": "qwen38",
    "qwen3_8": "qwen38",
    "qwen-3.8-flash-next": "qwen38",
    "cyber-frost": "qwen38",
    "glm-dsa": "glm53-744b",
    "glm53_744b": "glm53-744b",
    "glm-5.3-744b": "glm53-744b",
    "glm744b": "glm53-744b",
    "ik2_small": "ik2-small",
    "ik2-594b": "ik2-small",
    "inkling2-small": "ik2-small",
    "inkling-2-small": "ik2-small",
}

def _build_catalog_from_specs() -> Tuple[ModelCatalogEntry, ...]:
    entries: List[ModelCatalogEntry] = []
    for spec in CANONICAL_MODEL_SPECS:
        q_opts = tuple(
            QuantOption(
                quant_id=str(q["quant_id"]),
                display_name=str(q["display_name"]),
                format=str(q["format"]),
                weights_gb=float(q["weights_gb"]),
                drafter_gb=float(q["drafter_gb"]),
                vision_gb=float(q["vision_gb"]),
                kv_per_32k_gb=float(q["kv_per_32k_gb"]),
                min_vram_gb=float(q["min_vram_gb"]),
                min_ram_gb=float(q["min_ram_gb"]),
                recommended=bool(q.get("recommended", False)),
                size_bytes=(int(q["size_bytes"]) if q.get("size_bytes") is not None else None),
                quant_type=str(q.get("quant_type") or ""),
                sha256=(str(q["sha256"]).strip().lower() if q.get("sha256") else None),
                approved_shard_digests={
                    str(k): tuple(str(d) for d in v)
                    for k, v in (q.get("approved_shard_digests") or {}).items()
                    if isinstance(v, (list, tuple)) and v
                },
            )
            for q in spec["quants"]
        )
        entries.append(
            ModelCatalogEntry(
                model_id=str(spec["model_id"]),
                display_name=str(spec["display_name"]),
                variant_scope=str(spec["variant_scope"]),
                architecture_hints=tuple(spec["architecture_hints"]),
                aliases=tuple(spec["aliases"]),
                supports_vision=bool(spec["supports_vision"]),
                drafter_kind=str(spec["drafter_kind"]),
                default_context=int(spec["default_context"]),
                max_context=int(spec["max_context"]),
                description=str(spec["description"]),
                quants=q_opts,
                api_price=default_api_price_for(str(spec["model_id"])),
            )
        )
    return tuple(entries)


CATALOG: Tuple[ModelCatalogEntry, ...] = _build_catalog_from_specs()

CATALOG_BY_ID: Mapping[str, ModelCatalogEntry] = {entry.model_id: entry for entry in CATALOG}

_ACTIVE_ALIAS_MAP: Dict[str, str] = {}
for _entry in CATALOG:
    _ACTIVE_ALIAS_MAP[_entry.model_id] = _entry.model_id
    for _alias in _entry.aliases:
        _ACTIVE_ALIAS_MAP[_alias.lower()] = _entry.model_id


def list_catalog_models() -> Tuple[ModelCatalogEntry, ...]:
    """Return the exact 6 in-scope v2.0.0 catalog entries."""
    assert tuple(e.model_id for e in CATALOG) == IN_SCOPE_MODELS
    return CATALOG


def check_retired_model(
    model_key: Optional[str],
    *,
    architecture: Optional[str] = None,
    variant: Optional[str] = None,
    layers: Optional[int] = None,
    n_embd: Optional[int] = None,
    num_loops: Optional[int] = None,
) -> Optional[RetiredModelNotice]:
    """Return a ``RetiredModelNotice`` if the model or variant is retired from v2.0.0, else None.

    Enforces Inkling 2 Mini (24 layers, 2304 embd, 3 loops) vs Inkling 2 Small
    (48 layers, 4608 embd, 1 loop) and GLM-5.3-Flash vs GLM-5.3-744B (``glm-dsa``).
    """
    raw = (model_key or "").strip().lower()
    arch = (architecture or "").strip().lower()
    var = (variant or "").strip().lower()

    if arch == "glm-dsa" or "744b" in raw or "744b" in var:
        return RETIRED_MODELS["glm53-744b"]

    is_ik2_family = (
        raw in ("ik2", "inkling2", "inkling2_loop", "ik2-small", "inkling-2-small", "inkling2-small")
        or arch in ("inkling2", "inkling2_loop")
    )
    if is_ik2_family:
        if "small" in raw or "small" in var or "594b" in raw or "594b" in var:
            return RETIRED_MODELS["ik2-small"]
        if (layers is not None and layers >= 48) or (n_embd is not None and n_embd >= 4608) or (num_loops is not None and num_loops == 1):
            return RETIRED_MODELS["ik2-small"]

    for probe in (raw, arch, var):
        if probe in _RETIRED_ALIAS_MAP:
            return RETIRED_MODELS[_RETIRED_ALIAS_MAP[probe]]
    return None


def resolve_catalog_model(
    model_key: str,
    *,
    architecture: Optional[str] = None,
    variant: Optional[str] = None,
    layers: Optional[int] = None,
    n_embd: Optional[int] = None,
    num_loops: Optional[int] = None,
) -> ModelCatalogEntry:
    """Resolve a user model key to one of the 6 approved v2.0.0 models, raising ``RetiredModelError`` on excluded ones."""
    retired = check_retired_model(
        model_key,
        architecture=architecture,
        variant=variant,
        layers=layers,
        n_embd=n_embd,
        num_loops=num_loops,
    )
    if retired is not None:
        raise RetiredModelError(retired)

    raw = (model_key or "").strip().lower()
    if raw in _ACTIVE_ALIAS_MAP:
        return CATALOG_BY_ID[_ACTIVE_ALIAS_MAP[raw]]
    arch = (architecture or "").strip().lower()
    if arch in _ACTIVE_ALIAS_MAP:
        return CATALOG_BY_ID[_ACTIVE_ALIAS_MAP[arch]]
    raise ValueError(
        f"unknown model {model_key!r}; supported v2.0.0 models are: {', '.join(IN_SCOPE_MODELS)}"
    )


def canonicalize_quant_id(
    entry: Optional[ModelCatalogEntry],
    quant_id: Optional[str],
    *,
    local: bool = False,
) -> Optional[str]:
    """Canonicalise an explicit quantisation ID case-insensitively and reject unsupported values (L4)."""
    if quant_id is None:
        return None
    q_clean = str(quant_id).strip()
    if not q_clean:
        return None
    q_low = q_clean.lower()
    # S24 is a local Flash IQ2 variant. There is no pinned S24 download.
    if local and entry is not None and entry.model_id == "glm53" and q_low == "maya-s24":
        return "Maya-S"
    if entry is not None:
        for q in entry.quants:
            if q.quant_id.lower() == q_low:
                return q.quant_id
        raise ValueError(
            f"unsupported quantisation {quant_id!r} for {entry.model_id!r} "
            f"(supported: {', '.join(q.quant_id for q in entry.quants)})"
        )
    for cat_entry in CATALOG:
        for q in cat_entry.quants:
            if q.quant_id.lower() == q_low:
                return q.quant_id
    supported_all = sorted({q.quant_id for e in CATALOG for q in e.quants})
    raise ValueError(
        f"unsupported quantisation {quant_id!r} "
        f"(supported across v2.0.0 catalog: {', '.join(supported_all)})"
    )


def resolve_quant_option(
    entry: ModelCatalogEntry,
    quant_id: Optional[str] = None,
    *,
    saved_quant_id: Optional[str] = None,
) -> Optional[QuantOption]:
    """Resolve a quantisation choice on ``entry`` (explicit ID, else saved ID, else recommended, else first; L4)."""
    for candidate in (quant_id, saved_quant_id):
        if candidate:
            qlow = str(candidate).strip().lower()
            for q in entry.quants:
                if q.quant_id.lower() == qlow:
                    return q
    for q in entry.quants:
        if q.recommended:
            return q
    return entry.quants[0] if entry.quants else None


def estimate_memory_gb(
    quant: QuantOption,
    *,
    context_tokens: int = 32768,
    include_drafter: bool = True,
    include_vision: bool = True,
    overhead_gb: float = 1.5,
) -> Dict[str, Any]:
    """Estimate total memory footprint (weights + KV + drafter + optional on-demand vision mmproj + runtime overhead).

    ``vision_gb`` reflects the on-demand vision encoder (mmproj) file size, loaded only when image input is used.
    """
    ctx = max(1, int(context_tokens))
    ctx_scale = max(0.25, float(ctx) / 32768.0)
    kv_gb = round(quant.kv_per_32k_gb * ctx_scale, 2)
    drafter_gb = round(quant.drafter_gb if include_drafter else 0.0, 2)
    vision_gb = round(quant.vision_gb if include_vision else 0.0, 2)
    total_gb = round(quant.weights_gb + kv_gb + drafter_gb + vision_gb + overhead_gb, 2)
    total_without_vision_gb = round(total_gb - vision_gb, 2)
    vision_included = bool(include_vision and vision_gb > 0.0)
    return {
        "weights_gb": quant.weights_gb,
        "kv_gb": kv_gb,
        "drafter_gb": drafter_gb,
        "vision_gb": vision_gb,
        "overhead_gb": overhead_gb,
        "total_gb": total_gb,
        "total_without_vision_gb": total_without_vision_gb,
        "vision_included": vision_included,
        "vision_on_demand": vision_included,
        "context_tokens": ctx,
    }


def classify_hardware_fit(
    entry: ModelCatalogEntry,
    quant: Union[QuantOption, str, None] = None,
    *,
    vram_gb: Optional[float],
    ram_gb: float,
    context_tokens: Optional[int] = None,
    include_drafter: Optional[bool] = None,
    include_vision: Optional[bool] = None,
    overhead_gb: float = 1.5,
    translator: Optional[Any] = None,
    saved_quant_id: Optional[str] = None,
    vram_known: Optional[bool] = None,
    cpu_only: bool = False,
) -> Dict[str, Any]:
    """Single unified hardware-fit classifier shared across catalogue, bootstrap, and setup wizard (L4).

    Uses the resolved quantisation (explicit > saved > recommended), context size, optional on-demand
    vision projector allocation, GPU VRAM (distinguishing unavailable VRAM info from a confirmed
    CPU-only choice), and system RAM so all surfaces produce the exact same fit answer.
    """
    quant_opt = (
        quant
        if isinstance(quant, QuantOption)
        else resolve_quant_option(entry, quant, saved_quant_id=saved_quant_id)
    )
    if quant_opt is None:
        raise ValueError(f"model {entry.model_id!r} defines no quantisation options")

    eff_ctx = int(context_tokens if context_tokens is not None else entry.default_context)
    eff_drafter = bool(entry.drafter_kind) if include_drafter is None else bool(include_drafter and entry.drafter_kind)
    eff_vision = bool(entry.supports_vision) if include_vision is None else bool(include_vision and entry.supports_vision)
    est = estimate_memory_gb(
        quant_opt,
        context_tokens=eff_ctx,
        include_drafter=eff_drafter,
        include_vision=eff_vision,
        overhead_gb=overhead_gb,
    )
    ram = max(0.0, float(ram_gb))
    is_cpu_only = bool(cpu_only)
    if is_cpu_only:
        vram = 0.0
        eff_vram_known = True
        vram_status = "cpu_only"
    elif vram_gb is None or (vram_known is False and float(vram_gb) <= 0.0):
        vram = 0.0
        eff_vram_known = False
        vram_status = "unavailable"
    else:
        vram = max(0.0, float(vram_gb))
        eff_vram_known = True
        vram_status = "detected"

    total_pool = round(vram + ram, 2)
    if is_cpu_only:
        if ram >= est["total_gb"]:
            fit = "cpu_ram"
            label = translator.t("setup.cpu_ram") if translator is not None else "Runs in system RAM (CPU)"
        else:
            fit = "insufficient"
            if translator is not None:
                label = translator.t("setup.insufficient", gb=translator.format_number(est["total_gb"], decimals=1))
            else:
                label = f"Needs ~{est['total_gb']:.1f} GB total memory"
    elif not eff_vram_known:
        if ram >= est["total_gb"]:
            fit = "cpu_ram"
            label = translator.t("setup.cpu_ram") if translator is not None else "Runs in system RAM (CPU)"
        else:
            fit = "vram_unknown"
            need_vram = (
                max(float(quant_opt.min_vram_gb), round(float(est["total_gb"]) - ram, 2))
                if ram >= quant_opt.min_ram_gb
                else float(est["total_gb"])
            )
            if translator is not None:
                label = translator.t(
                    "setup.vram_unknown",
                    gb=translator.format_number(need_vram, decimals=1),
                )
            else:
                label = f"GPU VRAM unavailable (requires at least {need_vram:.1f} GB GPU VRAM)"
    elif vram >= est["total_gb"]:
        fit = "full_vram"
        label = translator.t("setup.full_vram") if translator is not None else "Fits fully in GPU VRAM"
    elif vram >= quant_opt.min_vram_gb and ram >= quant_opt.min_ram_gb and total_pool >= est["total_gb"]:
        fit = "hybrid_gpu_ram"
        label = translator.t("setup.hybrid_gpu_ram") if translator is not None else "Runs hybrid (GPU + RAM)"
    elif ram >= est["total_gb"]:
        fit = "cpu_ram"
        label = translator.t("setup.cpu_ram") if translator is not None else "Runs in system RAM (CPU)"
    else:
        fit = "insufficient"
        if translator is not None:
            label = translator.t("setup.insufficient", gb=translator.format_number(est["total_gb"], decimals=1))
        else:
            label = f"Needs ~{est['total_gb']:.1f} GB total memory"
    vision_gb = float(est["vision_gb"])
    vision_included = bool(est["vision_included"])
    vision_note = (
        f"includes optional {vision_gb:.1f} GB on-demand vision projector"
        if vision_included
        else ""
    )
    return {
        "model_id": entry.model_id,
        "quant_id": quant_opt.quant_id,
        "context_tokens": eff_ctx,
        "vram_gb": vram,
        "vram_known": eff_vram_known,
        "vram_status": vram_status,
        "cpu_only": is_cpu_only,
        "ram_gb": ram,
        "total_pool_gb": total_pool,
        "min_vram_gb": float(quant_opt.min_vram_gb),
        "min_ram_gb": float(quant_opt.min_ram_gb),
        "fit": fit,
        "label": label,
        "total_gb": float(est["total_gb"]),
        "estimate": est,
        "fits": fit != "insufficient",
        "vision_included": vision_included,
        "vision_gb": vision_gb,
        "vision_note": vision_note,
    }


evaluate_hardware_fit = classify_hardware_fit


def resolve_approved_revisions(
    entry: Optional[ModelCatalogEntry],
    quant_id: Optional[str] = None,
    *,
    explicit_override: Optional[Mapping[str, Sequence[str]]] = None,
) -> Optional[Dict[str, Tuple[str, ...]]]:
    """Resolve effective approved shard SHA-256 revision mapping for a catalog entry/quant (P1-08)."""
    if explicit_override is not None:
        return {str(k): tuple(str(d) for d in v) for k, v in explicit_override.items()}
    if entry is None:
        return None
    chosen: Optional[QuantOption] = None
    if quant_id:
        for q in entry.quants:
            if q.quant_id.lower() == quant_id.lower():
                chosen = q
                break
    if chosen is None:
        chosen = next((q for q in entry.quants if q.recommended), entry.quants[0] if entry.quants else None)
    if chosen is not None and chosen.approved_shard_digests:
        return {str(k): tuple(v) for k, v in chosen.approved_shard_digests.items()}
    return None


def verify_model_shard_file(
    shard_path: Union[str, os.PathLike[str]],
    approved_digests: Union[str, Sequence[str]],
) -> str:
    """Verify a downloaded or local model shard against one or multiple approved SHA-256 revisions (P1-08)."""
    if isinstance(approved_digests, str):
        digests: Sequence[str] = (approved_digests,)
    else:
        digests = tuple(approved_digests)
    return verify_sha256_any(shard_path, digests)


def verify_approved_shard_set(
    model_dir: Union[str, os.PathLike[str]],
    approved_shards: Mapping[str, Union[str, Sequence[str]]],
) -> Dict[str, str]:
    """Verify EVERY expected relative shard under ``model_dir`` against its approved SHA-256 revision set (P1-08).

    Fails closed if ``approved_shards`` is empty, any shard is missing, any path
    escapes or uses a symlink, or any file digest is not in the approved set.
    """
    if not approved_shards:
        raise ValueError("approved_shards must be a non-empty mapping of relative paths to approved digests")
    root_raw = Path(model_dir)
    if root_raw.is_symlink() or not root_raw.is_dir():
        raise ValueError(f"model directory is missing or symlink: {model_dir}")
    root = root_raw.resolve()
    verified: Dict[str, str] = {}
    for rel_path, expected in sorted(approved_shards.items()):
        rel_clean = str(rel_path).replace("\\", "/").strip()
        if not rel_clean or rel_clean.startswith("/") or ".." in rel_clean.split("/"):
            raise ValueError(f"unsafe relative shard path: {rel_path!r}")
        target = (root / rel_clean).resolve()
        if root not in target.parents:
            raise ValueError(f"shard path escapes model directory: {rel_path!r}")
        raw_target = root / rel_clean
        if raw_target.is_symlink() or not raw_target.is_file():
            raise FileNotFoundError(f"missing required approved shard {rel_clean!r} in {root}")
        verified[rel_clean] = verify_model_shard_file(raw_target, expected)
    return verified


__all__ = [
    "CATALOG",
    "DEFAULT_API_PRICES",
    "PRICES_AS_OF",
    "CATALOG_BY_ID",
    "IN_SCOPE_MODELS",
    "ModelCatalogEntry",
    "OUT_OF_SCOPE_MODELS",
    "QuantOption",
    "RETIRED_MODELS",
    "RetiredModelError",
    "RetiredModelNotice",
    "V1245_TAG",
    "V1248_TAG",
    "canonicalize_quant_id",
    "check_retired_model",
    "default_api_price_for",
    "classify_hardware_fit",
    "estimate_memory_gb",
    "evaluate_hardware_fit",
    "list_catalog_models",
    "resolve_approved_revisions",
    "resolve_catalog_model",
    "resolve_quant_option",
    "verify_approved_shard_set",
    "verify_model_shard_file",
]
