# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Models control API, round-trip settings, and locked Monitor snapshot for ``maya_app``.

Clean-room backend for the Web UI's Models page, Settings dialog, and Monitor:
- ``LiveRequestTracker``: lock-protected live request state and completed-request
  history producing deep-copied ``live.requests`` snapshots for ``GET /metrics``.
- ``ModelsController``: discovers canonical ``maya-<id>.json`` configs, validates
  and round-trips engine settings via ``config_store`` (with ``dry_run`` preview),
  handles ``POST /api/models/switch``, ``POST /models/unload``, ``POST /models/load``,
  and round-trips shared chat defaults on ``GET/POST /settings``.

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import collections
import copy
import hashlib
import json
import math
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

from .. import config_store, registry
from ..runtime_parity import redact_argv_secrets, redact_env_secrets, sanitize_crash_text

# Allowed engine settings keys in POST /api/models/settings (aligned strictly with maya-core/q4_main.cpp, A24).
_SETTINGS_KEY_MAP: Mapping[str, Tuple[str, str]] = {
    "context": ("ctx_max", "int_context"),
    "ctx_max": ("ctx_max", "int_context"),
    "parallel": ("parallel", "int_parallel"),
    "cpu_threads": ("cpu_threads", "int_cpu_threads"),
    "prefill": ("prefill_chunk", "int_or_auto"),
    "prefill_chunk": ("prefill_chunk", "int_pos"),
    "kv": ("kv", "enum_kv"),
    "kv_streaming": ("kv_streaming", "enum_on_off_auto"),
    "kv_resident": ("kv_resident", "int_kv_resident"),
    "drafting": ("drafting", "enum_drafting"),
    "draft": ("draft", "enum_draft"),
    "draft_model": ("draft_model", "file_path"),
    "expert_cache": ("expert_cache", "int_or_auto"),
    "reserve_gb": ("reserve_gb", "float_or_csv"),
    "reserve_mib": ("vram_reserve_mib", "int_or_csv"),
    "vram_reserve_mib": ("vram_reserve_mib", "int_or_csv"),
    "layer_split": ("layer_split", "layer_split_spec"),
    "spec_min_p": ("spec_min_p", "float_unit"),
    "ablate": ("ablate", "file_path"),
    "ablate_default": ("ablate_default", "enum_on_off"),
    "ablate_layer": ("ablate_layer", "int_pos"),
    "ablate_scale": ("ablate_scale", "float_pos"),
}

_SHARED_DEFAULTS_KEYS: Mapping[str, str] = {
    "reasoning_effort": "enum_reasoning",
    "temperature": "float_nonneg",
    "top_p": "float_unit",
    "top_k": "int_nonneg",
    "min_p": "float_unit",
    "repeat_penalty": "float_nonneg",
    "repetition_penalty": "float_nonneg",
    "frequency_penalty": "float_any",
    "presence_penalty": "float_any",
    "seed": "int_any",
    "max_tokens": "int_pos",
}

_ALLOWED_KV_VALUES = config_store.SUPPORTED_KV_VALUES
_ALLOWED_ON_OFF_AUTO_VALUES = frozenset({"auto", "on", "off"})
_ALLOWED_ON_OFF_VALUES = frozenset({"on", "off"})
_ALLOWED_DRAFTING_VALUES = frozenset({"auto", "on", "off", "mtp", "lookup", "mtp+lookup"})
_ALLOWED_DRAFT_VALUES = frozenset({"dflash2"})
_ALLOWED_REASONING_VALUES = frozenset({"none", "low", "medium", "high", "max", "auto"})
_LAYER_SPLIT_RE = re.compile(r"^(?:auto|[0-9]{1,6}(?:,[0-9]{1,6})*)$")
_STRICT_ASCII_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_INT32_MAX = 2147483647
_INT32_MIN = -(_INT32_MAX + 1)


class ModelsControlError(ValueError):
    """Raised on invalid model control or settings payloads with fixed allowlisted error codes (P1-06)."""

    def __init__(self, message: str, *, status: int = 400, code: str = "invalid_request") -> None:
        super().__init__(message)
        self.status = status
        self.code = code


def _reject_unsafe_scalar_string(raw: Any, key: str) -> str:
    if not isinstance(raw, str):
        raise ModelsControlError(f"setting '{key}' must be a string", code="invalid_setting_value")
    s = raw.strip()
    if not s:
        return ""
    if s.startswith("-") or any(ch.isspace() or ord(ch) < 0x20 or ch in ('"', "'", "=", ";", "`", "$", "\\") for ch in s):
        raise ModelsControlError(f"setting '{key}' has an invalid value", code="invalid_setting_value")
    return s


def _validate_exact_int_bounds(key: str, raw: Any, lo: int, hi: int, err_msg: str) -> int:
    """Validate an integer within ``[lo, hi]`` WITHOUT converting unbounded ints to ``float`` (N16)."""
    if isinstance(raw, bool):
        raise ModelsControlError(err_msg, code="invalid_setting_value")
    if isinstance(raw, int):
        if raw < lo or raw > hi:
            raise ModelsControlError(err_msg, code="invalid_setting_value")
        return raw
    if isinstance(raw, float):
        if not math.isfinite(raw) or int(raw) != raw:
            raise ModelsControlError(err_msg, code="invalid_setting_value")
        val_i = int(raw)
        if val_i < lo or val_i > hi:
            raise ModelsControlError(err_msg, code="invalid_setting_value")
        return val_i
    raise ModelsControlError(err_msg, code="invalid_setting_value")


def _safe_finite_float(key: str, raw: Any, err_msg: str) -> float:
    """Convert a numeric scalar to a finite float, bounding arbitrary-precision ints before ``float()`` (N16)."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ModelsControlError(err_msg, code="invalid_setting_value")
    if isinstance(raw, int) and raw.bit_length() > 1024:
        raise ModelsControlError(err_msg, code="invalid_setting_value")
    try:
        fv = float(raw)
    except OverflowError as exc:
        raise ModelsControlError(err_msg, code="invalid_setting_value") from exc
    if not math.isfinite(fv):
        raise ModelsControlError(err_msg, code="invalid_setting_value")
    return fv


def _validate_typed_value(key: str, kind: str, raw: Any) -> Any:
    if raw is None or raw == "":
        return None
    if kind == "enum_kv":
        s = _reject_unsafe_scalar_string(raw, key).lower()
        if s not in _ALLOWED_KV_VALUES:
            raise ModelsControlError(f"setting '{key}' must be one of the supported KV formats", code="invalid_setting_value")
        return s
    if kind == "enum_on_off_auto":
        s = _reject_unsafe_scalar_string(raw, key).lower()
        if s not in _ALLOWED_ON_OFF_AUTO_VALUES:
            raise ModelsControlError(f"setting '{key}' must be 'auto', 'on', or 'off'", code="invalid_setting_value")
        return s
    if kind == "file_path":
        if not isinstance(raw, str):
            raise ModelsControlError(f"setting '{key}' must be a file path string", code="invalid_setting_value")
        s = raw.strip()
        if not s:
            return None
        if s.startswith("-") or any(ord(ch) < 0x20 or ch in ("\n", "\r", "\x00") for ch in s):
            raise ModelsControlError(f"setting '{key}' contains invalid path characters", code="invalid_setting_value")
        if key == "ablate" and s.lower() in ("on", "off", "auto", "true", "false"):
            raise ModelsControlError(
                "setting 'ablate' must be an ablation file path (use 'ablate_default' for on/off)",
                code="invalid_setting_value",
            )
        return s
    if kind == "int_context":
        return _validate_exact_int_bounds(
            key, raw, 16, _INT32_MAX, f"setting '{key}' must be an integer between 16 and {_INT32_MAX}"
        )
    if kind == "int_parallel":
        return _validate_exact_int_bounds(
            key, raw, 1, 1024, f"setting '{key}' must be an integer between 1 and 1024"
        )
    if kind == "int_cpu_threads":
        return _validate_exact_int_bounds(
            key, raw, 1, 4096, f"setting '{key}' must be an integer between 1 and 4096"
        )
    if kind == "int_kv_resident":
        return _validate_exact_int_bounds(
            key, raw, 0, _INT32_MAX - 3, f"setting '{key}' must be an integer between 0 and {_INT32_MAX - 3}"
        )
    if kind == "enum_on_off":
        if isinstance(raw, bool):
            return "on" if raw else "off"
        s = _reject_unsafe_scalar_string(raw, key).lower()
        if s not in _ALLOWED_ON_OFF_VALUES:
            raise ModelsControlError(f"setting '{key}' must be 'on' or 'off'", code="invalid_setting_value")
        return s
    if kind == "enum_drafting":
        s = _reject_unsafe_scalar_string(raw, key).lower()
        if s not in _ALLOWED_DRAFTING_VALUES:
            raise ModelsControlError(f"setting '{key}' must be one of: auto, on, off, mtp, lookup, mtp+lookup", code="invalid_setting_value")
        return s
    if kind == "enum_draft":
        s = _reject_unsafe_scalar_string(raw, key).lower()
        if s not in _ALLOWED_DRAFT_VALUES:
            raise ModelsControlError(f"setting '{key}' must be 'dflash2'", code="invalid_setting_value")
        return s
    if kind == "enum_reasoning":
        s = _reject_unsafe_scalar_string(raw, key).lower()
        if s not in _ALLOWED_REASONING_VALUES:
            raise ModelsControlError(f"setting '{key}' must be a supported reasoning effort", code="invalid_setting_value")
        return s
    if kind == "layer_split_spec":
        s = _reject_unsafe_scalar_string(raw, key).lower()
        if not _LAYER_SPLIT_RE.match(s):
            raise ModelsControlError(
                f"setting '{key}' must be 'auto' or comma-separated integers of at most 6 digits each",
                code="invalid_setting_value",
            )
        return s
    if kind == "float_pos":
        fv = _safe_finite_float(key, raw, f"setting '{key}' must be a positive finite number")
        if fv <= 0:
            raise ModelsControlError(f"setting '{key}' must be a positive finite number", code="invalid_setting_value")
        return fv
    if kind == "str":
        s = _reject_unsafe_scalar_string(raw, key)
        if not s:
            return None
        return s
    if kind == "int_pos":
        return _validate_exact_int_bounds(
            key, raw, 1, _INT32_MAX, f"setting '{key}' must be a positive 32-bit integer (1..{_INT32_MAX})"
        )
    if kind == "int_nonneg":
        return _validate_exact_int_bounds(
            key, raw, 0, _INT32_MAX, f"setting '{key}' must be a non-negative 32-bit integer (0..{_INT32_MAX})"
        )
    if kind == "int_any":
        return _validate_exact_int_bounds(
            key, raw, _INT32_MIN, _INT32_MAX, f"setting '{key}' must be a signed 32-bit integer"
        )
    if kind == "int_or_auto":
        if isinstance(raw, str) and raw.strip().lower() == "auto":
            return "auto"
        return _validate_exact_int_bounds(
            key, raw, 1, _INT32_MAX, f"setting '{key}' must be a positive 32-bit integer (1..{_INT32_MAX}) or 'auto'"
        )
    if kind == "float_nonneg":
        fv = _safe_finite_float(key, raw, f"setting '{key}' must be a non-negative finite number")
        if fv < 0:
            raise ModelsControlError(f"setting '{key}' must be a non-negative finite number", code="invalid_setting_value")
        return fv
    if kind == "float_unit":
        val = _safe_finite_float(key, raw, f"setting '{key}' must be a finite number in [0, 1]")
        if val < 0.0 or val > 1.0:
            raise ModelsControlError(f"setting '{key}' must be in [0, 1]", code="invalid_setting_value")
        return val
    if kind == "float_any":
        return _safe_finite_float(key, raw, f"setting '{key}' must be a finite number")
    if kind == "int_or_csv":
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return _validate_exact_int_bounds(
                key, raw, 0, _INT32_MAX, f"setting '{key}' must be a non-negative 32-bit integer or comma-separated list"
            )
        if isinstance(raw, str):
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            if not parts:
                return None
            parsed_ints: List[int] = []
            for part in parts:
                if not _STRICT_ASCII_INT_RE.fullmatch(part):
                    raise ModelsControlError(f"setting '{key}' contains an invalid integer entry", code="invalid_setting_value")
                v = int(part)
                if v < 0 or v > _INT32_MAX:
                    raise ModelsControlError(f"setting '{key}' values must be between 0 and {_INT32_MAX}", code="invalid_setting_value")
                parsed_ints.append(v)
            return parsed_ints[0] if len(parsed_ints) == 1 else ",".join(str(v) for v in parsed_ints)
        raise ModelsControlError(f"setting '{key}' must be a non-negative 32-bit integer or comma-separated list", code="invalid_setting_value")
    if kind == "float_or_csv":
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            val = _safe_finite_float(key, raw, f"setting '{key}' must be non-negative")
            if val < 0:
                raise ModelsControlError(f"setting '{key}' must be non-negative", code="invalid_setting_value")
            return val
        if isinstance(raw, str):
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            if not parts:
                return None
            for p in parts:
                try:
                    fv = float(p)
                except (ValueError, OverflowError) as exc:
                    raise ModelsControlError(f"setting '{key}' contains an invalid numeric entry", code="invalid_setting_value") from exc
                if not math.isfinite(fv) or fv < 0:
                    raise ModelsControlError(f"setting '{key}' values must be non-negative", code="invalid_setting_value")
            return ",".join(parts)
        raise ModelsControlError(f"setting '{key}' must be a number or comma-separated per-GPU numbers", code="invalid_setting_value")
    raise ModelsControlError("unsupported setting validator", code="invalid_setting_value")


# ---------------------------------------------------------------------------
# Locked live.requests Monitor snapshot tracker
# ---------------------------------------------------------------------------


class LiveRequestTracker:
    """Thread-safe tracker producing atomic locked ``live.requests`` Monitor snapshots."""

    def __init__(self, *, max_history: int = 200) -> None:
        self._lock = threading.Lock()
        self._active: Dict[str, Dict[str, Any]] = {}
        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=max(1, int(max_history)))
        self._since = time.time()
        self._total_reused = 0
        self._peak_decode = None
        self._total_requests = 0
        self._total_prompt_tokens = 0
        self._total_output_tokens = 0
        self._queued = 0

    def begin_request(
        self,
        *,
        req_id: Optional[str] = None,
        prompt_tokens: int,
        max_tokens: int,
        phase: str = "answering",
        rid: Optional[int] = None,
        slot_id: Optional[int] = None,
    ) -> str:
        """Register a newly started request under lock and return its opaque ID."""
        key = req_id or f"req_{secrets.token_hex(6)}"
        now = time.monotonic()
        with self._lock:
            self._active[key] = {
                "id": key,
                "rid": rid,
                "slot_id": slot_id,
                "state": "reading",
                "phase": phase,
                "prompt_tokens": max(0, int(prompt_tokens)),
                "prompt_read": 0,
                "prompt_total": max(0, int(prompt_tokens)),
                "prompt_reused": 0,
                "generated": 0,
                "max_tokens": max(0, int(max_tokens)),
                "tok_s": 0.0,
                "prefill_tok_s_mean": 0.0,
                "started_at": now,
                "first_token_at": None,
            }
        return key

    def set_slot(self, req_id: str, *, rid: Optional[int], slot_id: Optional[int]) -> None:
        with self._lock:
            row = self._active.get(req_id)
            if row is not None:
                row["rid"] = rid
                row["slot_id"] = slot_id

    def update_prefill(
        self,
        req_id: str,
        *,
        prompt_read: Optional[int] = None,
        prompt_total: Optional[int] = None,
        prompt_reused: Optional[int] = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            row = self._active.get(req_id)
            if row is None:
                return
            row["state"] = "reading"
            if prompt_read is not None:
                row["prompt_read"] = max(0, int(prompt_read))
            if prompt_total is not None:
                row["prompt_total"] = max(0, int(prompt_total))
            if prompt_reused is not None:
                row["prompt_reused"] = max(0, int(prompt_reused))
            elapsed = max(1e-6, now - float(row["started_at"]))
            if row["prompt_read"] > 0:
                row["prefill_tok_s_mean"] = round(row["prompt_read"] / elapsed, 2)

    def update_token(self, req_id: str, *, generated: int, in_thinking: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            row = self._active.get(req_id)
            if row is None:
                return
            if row["first_token_at"] is None:
                row["first_token_at"] = now
                row["prompt_read"] = row["prompt_total"]
                prefill_s = max(1e-6, now - float(row["started_at"]))
                if row["prompt_total"] > 0:
                    row["prefill_tok_s_mean"] = round(row["prompt_total"] / prefill_s, 2)
            row["state"] = "generating"
            row["phase"] = "thinking" if in_thinking else "answering"
            row["generated"] = max(0, int(generated))
            decode_s = max(1e-6, now - float(row["first_token_at"]))
            row["tok_s"] = round(row["generated"] / decode_s, 2) if row["generated"] > 0 else 0.0
            if (row["generated"] >= 32 and decode_s >= 0.1
                    and (not self._peak_decode or row["tok_s"] > self._peak_decode["tok_s"])):
                self._peak_decode = {"tok_s": row["tok_s"], "time": time.time(), "tokens": row["generated"]}

    def finish_request(
        self,
        req_id: str,
        *,
        output_tokens: Optional[int] = None,
        finish_reason: str = "stop",
        reused: Optional[int] = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            row = self._active.pop(req_id, None)
            if row is None:
                return
            duration_s = max(0.0, now - float(row["started_at"]))
            out_toks = int(output_tokens) if output_tokens is not None else int(row["generated"])
            p_toks = int(row["prompt_tokens"])
            reused_toks = int(reused) if reused is not None else int(row["prompt_reused"])
            decode_start = row["first_token_at"] if row["first_token_at"] is not None else row["started_at"]
            decode_s = max(1e-6, now - float(decode_start))
            decode_tok_s = round(out_toks / decode_s, 2) if out_toks > 0 else 0.0
            self._total_requests += 1
            self._total_prompt_tokens += p_toks
            self._total_output_tokens += out_toks
            self._total_reused += reused_toks
            if out_toks >= 32 and (not self._peak_decode or decode_tok_s > self._peak_decode["tok_s"]):
                self._peak_decode = {"tok_s": decode_tok_s, "time": time.time(), "tokens": out_toks}
            self._history.appendleft({
                "id": row["id"],
                "prompt_tokens": p_toks,
                "output_tokens": out_toks,
                "reused": reused_toks,
                "duration_s": round(duration_s, 3),
                "decode_tok_s": decode_tok_s,
                "prefill_tok_s_mean": row["prefill_tok_s_mean"],
                "time": time.time(),
                "finish": finish_reason,
                "prefill_tok_s": row["prefill_tok_s_mean"],
                "finish_reason": finish_reason,
            })

    def snapshot(self, *, include_all: bool = False) -> Dict[str, Any]:
        """Return a consistent, deep-copied Monitor snapshot taken atomically under lock."""
        now = time.monotonic()
        with self._lock:
            rows: List[Dict[str, Any]] = []
            writing = 0
            reading = 0
            total_tok_s = 0.0
            for raw in self._active.values():
                elapsed_s = round(max(0.0, now - float(raw["started_at"])), 3)
                st = str(raw["state"])
                if st == "generating":
                    writing += 1
                    total_tok_s += float(raw["tok_s"])
                elif st == "reading":
                    reading += 1
                rows.append({
                    "id": raw["id"],
                    "rid": raw["rid"],
                    "slot_id": raw["slot_id"],
                    "state": st,
                    "phase": raw["phase"],
                    "prompt_tokens": raw["prompt_tokens"],
                    "prompt_read": raw["prompt_read"],
                    "prompt_total": raw["prompt_total"],
                    "prompt_reused": raw["prompt_reused"],
                    "generated": raw["generated"],
                    "max_tokens": raw["max_tokens"],
                    "tok_s": raw["tok_s"],
                    "prefill_tok_s_mean": raw["prefill_tok_s_mean"],
                    "elapsed_s": elapsed_s,
                })

            newest = rows[-1] if rows else None
            if writing > 0:
                agg_state = "generating"
            elif reading > 0:
                agg_state = "reading"
            else:
                agg_state = "idle"

            live: Dict[str, Any] = {
                "state": agg_state,
                "active": len(rows),
                "writing": writing,
                "reading": reading,
                "queued": self._queued,
                "tok_s": round(total_tok_s, 2) if writing > 0 else 0.0,
                "phase": newest["phase"] if newest else None,
                "prompt_tokens": newest["prompt_tokens"] if newest else 0,
                "prompt_read": newest["prompt_read"] if newest else 0,
                "prompt_total": newest["prompt_total"] if newest else 0,
                "prompt_reused": newest["prompt_reused"] if newest else 0,
                "generated": newest["generated"] if newest else 0,
                "max_tokens": newest["max_tokens"] if newest else 0,
                "prefill_tok_s_mean": newest["prefill_tok_s_mean"] if newest else 0.0,
                "elapsed_s": newest["elapsed_s"] if newest else 0.0,
                "requests": rows,
            }
            kept_total = len(self._history)
            hist_slice = list(self._history) if include_all else list(self._history)[:12]
            return {
                "live": live,
                "requests": copy.deepcopy(hist_slice),
                "requests_kept": kept_total,
                "totals": {
                    "requests": self._total_requests,
                    "since": self._since,
                    "peak_decode": copy.copy(self._peak_decode),
                    "reused": self._total_reused,
                    "prompt_tokens": self._total_prompt_tokens,
                    "output_tokens": self._total_output_tokens,
                },
            }


# ---------------------------------------------------------------------------
# Models control API + round-trip settings controller
# ---------------------------------------------------------------------------


_EXTERNAL = {"glm53": "dflash2", "ds4": "dspark", "ik2": "dspark", "hy4": "dfly2"}
_TP = {"glm53", "ds4", "hy4", "nemochonk"}
_MODES = {"auto", "off", "mtp", "lookup", "mtp+lookup"}
_TUNING = {"tp", "mmap", "fast_prefill", "dspark_conf", "ram_gb", "prompt_lookup", "images"}


def _file(path: Path) -> bool:
    try:
        return not path.is_symlink() and path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _asset(cfg: Mapping[str, Any], role: str) -> str | None:
    """Prefer recorded companions, then known catalog filenames in the same installation."""
    from ..install._hf_catalog import CATALOG

    model = cfg["model_id"]
    settings = cfg["settings"]
    vision = role == "vision"
    key = "mmproj" if vision else {"dspark": "dspark", "dfly2": "dfly2"}.get(_EXTERNAL.get(model), "draft_model")
    paths = [settings.get(key)]
    paths += [cfg.get(k) for k in (("mmproj_path", "vision_path") if vision else ("draft_model_path", "drafter_path"))]
    if cfg.get("model_path"):
        root = Path(cfg["model_path"])
        if not root.is_dir():
            root = root.parent
        table = CATALOG.get(model, {})
        for asset in table.get("common", ()) + table.get(cfg.get("quant"), ()):
            if asset.role != role or asset.filename.endswith(".bin"):
                continue
            if vision and not asset.filename.lower().startswith(("mmproj", "vision.json")):
                continue
            paths.append(root if asset.filename == "vision.json" else root / asset.filename)
        if vision and root.is_dir() and not root.is_symlink():
            try:
                for cand in sorted(root.iterdir()):
                    low_name = cand.name.lower()
                    if low_name.startswith("mmproj") and low_name.endswith(".gguf"):
                        paths.append(cand)
            except OSError:
                pass
    for raw in paths:
        if not raw:
            continue
        path = Path(raw)
        if vision and path.is_dir() and not path.is_symlink():
            if _file(path / "vision.json") and _file(path / "vision.bin"):
                return str(path)
        elif _file(path):
            if not vision:
                from ..cli import _validate_external_drafter_path
                try:
                    _validate_external_drafter_path("--" + key.replace("_", "-"), str(path), require_existing=True)
                except ValueError:
                    continue
            return str(path)
    return None


def _number(raw: Any, maximum: float) -> float | None:
    try:
        n = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if math.isfinite(n) and 0 <= n <= maximum else None


def _model_controls(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Return only bounded numbers, booleans and known mode names to the browser."""
    model, settings, env = cfg["model_id"], cfg["settings"], cfg["env"]
    external = _EXTERNAL.get(model)
    mode = settings.get("drafting", "auto")
    active = external and (settings.get("draft") == "dflash2" or settings.get(external))
    default = settings.get("ablate_default", "on") in (True, "on")
    projector = _asset(cfg, "vision")
    values: dict[str, Any] = {
        "images": bool(settings.get("mmproj") and projector),
        "projector": bool(projector),
        "ablate": {"available": bool(settings.get("ablate")), "default": default},
        "external_draft": external if external and _asset(cfg, "drafter") else None,
        "draft_mode": external if active and mode not in ("off", "lookup") else None,
        "prompt_lookup": mode in ("on", "lookup", "mtp+lookup"),
    }
    if model in _TP:
        values["tp"] = {"tp": "on", "pipeline": "off"}.get(env.get("MAYA_MULTI_GPU_MODE"), "auto")
    if model == "ds4":
        values["mmap"] = {"0": "on", "1": "off"}.get(env.get("MAYA_Q4_CPU_RAM_LANE"), "auto")
        values["fast_prefill"] = settings.get("prefill_chunk") != 1
    if external == "dspark":
        values["dspark_conf"] = _number(env.get("MAYA_DSPARK_MIN_P"), 1)
    cap = _number(env.get("MAYA_Q4_RAM_PIN_CAP_MIB"), 2**31 - 1)
    values["ram_gb"] = None if cap is None else cap / 1024
    if model == "ik2":
        from ..install.catalog import estimate_memory_gb, resolve_catalog_model, resolve_quant_option
        quant = resolve_quant_option(resolve_catalog_model(model), cfg.get("quant"))
        if quant:
            values["ik2_verdict"] = estimate_memory_gb(quant)
    return values


def _draft_patch(cfg: dict[str, Any], patch: dict[str, Any]) -> None:
    model, saved = cfg["model_id"], cfg["settings"]
    external = _EXTERNAL.get(model)
    chosen = patch.get("draft")
    lookup = patch.pop("prompt_lookup", None)
    if lookup is not None and (model != "ds4" or type(lookup) is not bool):
        raise ValueError("invalid prompt lookup setting")
    if chosen is None and lookup is None:
        return
    if chosen is None:
        chosen = _model_controls(cfg)["draft_mode"] or saved.get("drafting", "auto")
    if not isinstance(chosen, str) or chosen not in _MODES | {"dspark", "dfly2", "dflash2", "on"}:
        raise ValueError("unsupported draft mode")
    if chosen in ("dflash2", "dspark", "dfly2"):
        if chosen != external:
            raise ValueError("drafter is incompatible with this model")
        if chosen == "dflash2" and "draft_model" in patch:
            return  # Explicit file pairs still go through the native cross-field validator.
        path = _asset(cfg, "drafter")
        if not path:
            raise ValueError("Install this model's drafter before selecting it.")
        if chosen == "dflash2":
            patch.update(draft_model=path, drafting="auto")
        else:
            patch.pop("draft", None)
            patch[chosen] = path
            patch["drafting"] = "mtp+lookup" if lookup or (lookup is None and _model_controls(cfg)["prompt_lookup"]) else "mtp"
        return
    patch.pop("draft", None)
    if external:
        key = "draft_model" if external == "dflash2" else external
        if saved.get(key):
            cfg["draft_model_path"] = saved[key]
            patch[key] = None
        if external == "dflash2":
            patch["draft"] = None
    if lookup is not None:
        mtp = chosen in ("mtp", "mtp+lookup", "on")
        chosen = ("mtp+lookup" if mtp else "lookup") if lookup else ("mtp" if mtp else "off")
    patch["drafting"] = chosen


def _native_patch(cfg: dict[str, Any], request: Mapping[str, Any]) -> dict[str, Any]:
    """Produce a minimal patch for the same command and environment used by launch."""
    patch = dict(request)
    model = cfg["model_id"]
    if "images" in patch:
        enabled = patch.pop("images")
        projector = _asset(cfg, "vision")
        if type(enabled) is not bool or not projector:
            raise ValueError("An installed vision projector is required.")
        cfg["mmproj_path"] = projector
        patch["mmproj"] = projector if enabled else None
    if "prompt_lookup" in patch and type(patch["prompt_lookup"]) is not bool:
        raise ValueError("expected a boolean for prompt lookup")
    _draft_patch(cfg, patch)
    if not _TUNING.intersection(patch):
        return patch
    env = patch.get("env", {})
    if not isinstance(env, Mapping):
        raise ValueError("expected an environment object")
    env = dict(env)
    for key in _TUNING.intersection(patch):
        value = patch.pop(key)
        if key == "tp" and model in _TP and value in ("off", "on", "auto"):
            if value == "on" and cfg["settings"].get("layer_split") not in (None, "", "auto"):
                raise ValueError("Manual layer splits require pipeline mode.")
            env["MAYA_MULTI_GPU_MODE"] = {"off": "pipeline", "on": "tp", "auto": None}[value]
        elif key == "mmap" and model == "ds4" and value in ("on", "off", "auto"):
            env["MAYA_Q4_CPU_RAM_LANE"] = {"on": "0", "off": "1", "auto": None}[value]
            env["MAYA_DS4_EXL3_EAGER_COLD"] = env["MAYA_Q4_CPU_RAM_LANE"]
        elif key == "fast_prefill" and model == "ds4" and type(value) is bool:
            # Single-token prefill disables batching. Restore the previous chunk when enabled.
            old = cfg["settings"].get("prefill_chunk")
            if not value:
                if old != 1:
                    cfg["installer"]["batched_prefill_chunk"] = old
                patch["prefill_chunk"] = 1
            elif "prefill_chunk" not in patch and old == 1:
                patch["prefill"] = cfg["installer"].pop("batched_prefill_chunk", None)
        elif key == "dspark_conf" and model in ("ds4", "ik2"):
            if value is not None and (type(value) not in (float, int) or _number(value, 1) is None):
                raise ValueError("Draft confidence must be between zero and one.")
            env["MAYA_DSPARK_MIN_P"] = None if value is None else str(value)
        elif key == "ram_gb":
            if value is not None and (type(value) not in (float, int) or _number(value, 1048576) is None):
                raise ValueError("Invalid expert RAM budget.")
            env["MAYA_Q4_RAM_PIN_CAP_MIB"] = None if value is None else str(round(value * 1024))
        else:
            raise ValueError("unsupported control or invalid value for this model")
    if env:
        patch["env"] = env
    return patch


_QWEN4MOE_KV_BYTES: Mapping[str, int] = {"q8": 15488, "f16": 26048, "cpu": 47376}
_QWEN4MOE_CTX_STOPS: Tuple[int, ...] = (
    4096, 8192, 16384, 32768, 49152, 65536, 98304,
    131072, 196608, 262144, 393216, 524288, 786432, 1048576,
)


def _host_ram_gib() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return max(1.0, kb / float(1 << 20))
        except (OSError, ValueError, IndexError):
            pass
    return 64.0


def _qwen4moe_fit_data(cfg: Mapping[str, Any], weight_bytes: Optional[int]) -> Dict[str, Any]:
    """Compute clean-room Qwen4 fit estimates across CTX_STOPS and KV formats (q8/f16)."""
    if str(cfg.get("model_id") or "") != "qwen4moe":
        return {}
    from . import web_api

    gib = float(1 << 30)
    raw_gpus = cfg.get("gpus")
    picked = [int(g) for g in raw_gpus if isinstance(g, int) and not isinstance(g, bool)] if isinstance(raw_gpus, (list, tuple)) else []
    try:
        all_cards = list(web_api._gpu_readings() or ())
    except Exception:
        all_cards = []
    if picked and all_cards:
        sel_cards = [c for c in all_cards if c.get("index") in picked] or all_cards[:len(picked)]
    else:
        sel_cards = all_cards
    backend = str(cfg.get("backend") or "cpu").strip().lower()
    if backend == "cpu":
        sel_cards = []
    vram_gibs = [float(c.get("mem_total") or 0) / gib for c in sel_cards if float(c.get("mem_total") or 0) > 0]
    unified = any(bool(c.get("integrated")) for c in sel_cards)
    ram_gib = _host_ram_gib()
    os_margin_gib = max(8.0, ram_gib * 0.10)
    ram_avail_gib = max(0.0, ram_gib - os_margin_gib - 1.0)

    # Estimate model weight footprint (main weights + optional engram/MTP); default to ~24 GiB if size is unavailable.
    model_gib = (float(weight_bytes) / gib) if (weight_bytes and weight_bytes > 0) else 24.0
    # Dense trunk + shared tensors + head are roughly 4.2 GiB on Qwen4-35B-A3B.
    trunk_gib = min(model_gib, 4.2)
    gpu_overhead_gib = 1.5 * len(vram_gibs)
    vram_avail_gib = max(0.0, sum(vram_gibs) - gpu_overhead_gib)

    settings = cfg.get("settings") if isinstance(cfg.get("settings"), Mapping) else {}
    cur_ctx = settings.get("ctx_max")
    ctxs = sorted(
        {*_QWEN4MOE_CTX_STOPS, *(int(cur_ctx) for _ in (0,) if isinstance(cur_ctx, int) and cur_ctx > 0)}
    )
    fits: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for kv_key in ("q8", "f16"):
        per_tok = _QWEN4MOE_KV_BYTES[kv_key]
        kv_map: Dict[str, Dict[str, Any]] = {}
        for ctx in ctxs:
            cache_gb = round((per_tok * ctx) / gib + 0.15, 2)
            total_need = model_gib + cache_gb
            if unified and vram_gibs:
                pool_gib = max(vram_avail_gib, max(0.0, ram_gib - max(8.0, ram_gib * 0.08)))
                if total_need <= pool_gib:
                    mode, mode_name = "unified", "unified memory"
                    speed = "one pool of memory shared by the GPU and the CPU"
                    ssd_gib = 0.0
                else:
                    mode, mode_name = "drive", "drive"
                    ssd_gib = max(0.0, total_need - pool_gib)
                    speed = f"slower: {ssd_gib:.2f} GiB are read from the drive as they are used"
            elif vram_gibs:
                if total_need <= vram_avail_gib:
                    mode, mode_name = "gpu", "resident"
                    speed = "the fastest: every weight stays on the GPU" + ("s" if len(vram_gibs) > 1 else "")
                    ssd_gib = 0.0
                elif (trunk_gib + cache_gb) <= vram_avail_gib and total_need <= (vram_avail_gib + ram_avail_gib):
                    mode, mode_name = "gpu+ram", "hybrid"
                    speed = "experts read from RAM every token: slower than all in VRAM"
                    ssd_gib = 0.0
                elif total_need <= (vram_avail_gib + ram_avail_gib):
                    mode, mode_name = "gpu+ram", "hybrid"
                    speed = "experts and cache split across GPU and RAM: slower than all in VRAM"
                    ssd_gib = 0.0
                else:
                    mode, mode_name = "drive", "drive"
                    ssd_gib = max(0.0, total_need - (vram_avail_gib + ram_avail_gib))
                    speed = f"slower: {ssd_gib:.2f} GiB are read from the drive as they are used (the experts the memory cannot hold)"
            else:
                cpu_cache_gb = round((_QWEN4MOE_KV_BYTES["cpu"] * ctx) / gib + 0.15, 2)
                cpu_need = model_gib + cpu_cache_gb
                if cpu_need <= ram_avail_gib:
                    mode, mode_name = "cpu", "resident"
                    speed = "computed on the CPU from RAM"
                    ssd_gib = 0.0
                else:
                    mode, mode_name = "drive", "drive"
                    ssd_gib = max(0.0, cpu_need - ram_avail_gib)
                    speed = f"slower: {ssd_gib:.2f} GiB are read from the drive as they are used"
            kv_map[str(ctx)] = {
                "mode": mode,
                "mode_name": mode_name,
                "speed": speed,
                "cache_gb": cache_gb,
                "fits": ssd_gib <= 0.0,
                "runs": True,
            }
        fits[kv_key] = kv_map
    return {
        "qwen4moe_kv_bytes": dict(_QWEN4MOE_KV_BYTES),
        "qwen4moe_fit": fits,
    }


class ModelsController:
    """Manages Models page control endpoints and round-trip ``/settings`` state."""

    def __init__(
        self,
        *,
        active_model_id: str,
        configs_dir: Optional[Path] = None,
        settings_file: Optional[Path] = None,
        active_file: Optional[str] = None,
        on_switch: Optional[Callable[[Path, Dict[str, Any]], bool]] = None,
        on_unload: Optional[Callable[[], None]] = None,
        on_load: Optional[Callable[[], None]] = None,
        can_restart_fn: Optional[Callable[[], bool]] = None,
        on_settings_restart: Optional[Callable[[Path, Dict[str, Any]], bool]] = None,
        data_dir: Optional[Path] = None,
        context_override_fn: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.active_model_id = active_model_id
        self.configs_dir = Path(configs_dir) if configs_dir is not None else None
        self.settings_file = Path(settings_file) if settings_file is not None else None
        self._data_dir = Path(data_dir) if data_dir is not None else None
        self._context_override_fn = context_override_fn
        self._on_switch = on_switch
        self._on_unload = on_unload
        self._on_load = on_load
        self._can_restart_fn = can_restart_fn
        self._on_settings_restart = on_settings_restart
        self._active_file: Optional[str] = active_file
        self._loaded = True
        self._shared_defaults: Optional[Dict[str, Any]] = None
        self._load_persisted_shared_settings()
        if self._active_file is None:
            self._active_file = self._infer_initial_active_file()
        self._last_used: dict[str, str] = {}
        if self._active_file:
            self._last_used[self._active_file] = datetime.now(timezone.utc).isoformat()

    def _resolve_shared_install_lock_path(self) -> Optional[Path]:
        """Resolve the shared InstallManager .install.lock path so settings saves serialize with bootstrap/installer (A07)."""
        from ..install.manager import shared_install_lock_path

        if self._data_dir is not None and self._data_dir.exists():
            return shared_install_lock_path(self._data_dir)
        if self.configs_dir is not None:
            # Standard layout: <data_dir>/config/models -> <data_dir>/.install.lock
            if self.configs_dir.name == "models" and self.configs_dir.parent.name == "config":
                cand_dd = self.configs_dir.parent.parent
                if cand_dd.exists():
                    return shared_install_lock_path(cand_dd)
            if self.configs_dir.exists():
                return shared_install_lock_path(self.configs_dir)
        return None

    @property
    def active_file(self) -> Optional[str]:
        return self._active_file

    @active_file.setter
    def active_file(self, value: Optional[str]) -> None:
        self._active_file = value

    @property
    def loaded(self) -> bool:
        return bool(self._loaded)

    @loaded.setter
    def loaded(self, value: bool) -> None:
        self._loaded = bool(value)

    def _infer_initial_active_file(self) -> Optional[str]:
        """Bind initial active_file ONLY when there is a single unambiguous family match (P0-S2)."""
        if self.configs_dir is None or not self.configs_dir.is_dir() or self.configs_dir.is_symlink():
            return None
        want = registry.normalize_model_key(self.active_model_id)
        matches: List[str] = []
        for path in sorted(self.configs_dir.glob("*.json")):
            if path.is_symlink() or not path.is_file() or self._is_reserved_state_file(path):
                continue
            try:
                res = config_store.read_config(path, strict_scope=True)
                mid = registry.normalize_model_key(str(res.config.get("model_id") or ""))
                if mid and mid == want:
                    matches.append(path.name)
            except Exception:
                continue
        if len(matches) == 1:
            return matches[0]
        return None

    def _load_persisted_shared_settings(self) -> None:
        if self.settings_file is None or not self.settings_file.is_file():
            return
        try:
            raw = json.loads(self.settings_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("defaults"), dict):
                self._shared_defaults = copy.deepcopy(raw["defaults"])
        except Exception:
            pass

    def _save_persisted_shared_settings(self) -> None:
        if self.settings_file is None:
            return
        payload = {
            "shared": self._shared_defaults is not None,
            "defaults": self._shared_defaults,
        }
        rendered = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.settings_file.with_name(f".{self.settings_file.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
        try:
            with tmp.open("wb") as fh:
                fh.write(rendered)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.settings_file)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    # -- Shared chat defaults (GET/POST /settings) --------------------------

    def get_shared_settings(self, *, web_ui: bool = False) -> Dict[str, Any]:
        with self._lock:
            return {
                "shared": self._shared_defaults is not None,
                "defaults": copy.deepcopy(self._shared_defaults) if self._shared_defaults is not None else {},
                "engine": "maya-core",
                "model": self.active_model_id,
                "web_ui": bool(web_ui),
            }

    def set_shared_settings(self, body: Mapping[str, Any], *, web_ui: bool = False) -> Dict[str, Any]:
        if not isinstance(body, Mapping) or "defaults" not in body:
            raise ModelsControlError("request body must include 'defaults' (object or null)")
        raw_defaults = body["defaults"]
        with self._lock:
            if raw_defaults is None:
                self._shared_defaults = None
            else:
                if not isinstance(raw_defaults, Mapping):
                    raise ModelsControlError("'defaults' must be a JSON object or null")
                validated: Dict[str, Any] = {}
                for k, v in raw_defaults.items():
                    key = str(k)
                    kind = _SHARED_DEFAULTS_KEYS.get(key)
                    if kind is None:
                        raise ModelsControlError("unsupported shared setting", code="unsupported_setting")
                    val = _validate_typed_value(key, kind, v)
                    if val is not None:
                        validated[key] = val
                self._shared_defaults = validated
            self._save_persisted_shared_settings()
            return self.get_shared_settings(web_ui=web_ui)

    # -- Model config discovery & command preview ---------------------------

    _RESERVED_STATE_FILES = frozenset({
        "active_release.json",
        "library.json",
        "settings.json",
        "api_prices.json",
        "savings_prices.json",
        "server_settings.json",
        "selected_model.json",
        "blocked_selection.json",
        "v2_upgrade_notice.json",
        "v2_operational_retry.json",
        "v2_upgrade_import.json",
        "maya-instance.json",
        "current.json",
        "inventory.json",
        "release_manifest.json",
        "signed_index.json",
        "install_manifest.json",
    })

    _PUBLIC_SAFE_SETTING_KEYS = frozenset({
        "ctx_max",
        "kv",
        "kv_streaming",
        "kv_resident",
        "cpu_threads",
        "prefill_chunk",
        "parallel",
        "drafting",
        "draft",
        "expert_cache",
        "reserve_gb",
        "vram_reserve_mib",
        "layer_split",
        "spec_min_p",
        "ablate_default",
        "ablate_layer",
        "ablate_scale",
    })

    @staticmethod
    def _is_sensitive_key(key: str) -> bool:
        kl = key.lower()
        return any(tok in kl for tok in ("key", "token", "secret", "password", "passwd", "auth", "cookie", "credential", "env"))

    @classmethod
    def _sanitize_settings_view(cls, settings: Mapping[str, Any]) -> Dict[str, Any]:
        """Build a fresh public settings dict from explicit allowlisted safe fields validated against strict schemas (P1-06 [P0])."""
        out: Dict[str, Any] = {}
        for k in sorted(cls._PUBLIC_SAFE_SETTING_KEYS):
            if k in settings and settings[k] is not None:
                spec = _SETTINGS_KEY_MAP.get(k)
                if spec is not None:
                    try:
                        val = _validate_typed_value(k, spec[1], settings[k])
                    except (ModelsControlError, ValueError, TypeError, OverflowError):
                        continue
                    if val is not None:
                        out[k] = val
                elif isinstance(settings[k], (int, float, bool)):
                    out[k] = settings[k]
        return out

    @classmethod
    def _sanitize_diff_view(cls, diff_dict: Mapping[str, Any]) -> Dict[str, Any]:
        """Build a fresh public diff strictly from allowlisted field names + env change count ONLY (NEVER env key names or values, P1-06 [P0])."""
        changed_fields: List[str] = []
        env_changes_count = 0
        raw_changes = diff_dict.get("changes")
        if isinstance(raw_changes, list):
            for ch in raw_changes:
                if not isinstance(ch, Mapping):
                    continue
                path_name = str(ch.get("path") or "").strip()
                if not path_name:
                    continue
                if (
                    path_name == "env"
                    or path_name.startswith("env.")
                    or path_name == "user_overrides.env"
                    or path_name.startswith("user_overrides.env.")
                ):
                    if path_name.startswith("env."):
                        env_changes_count += 1
                    continue
                if path_name.startswith("settings."):
                    skey = path_name.split(".", 1)[1]
                    if skey in cls._PUBLIC_SAFE_SETTING_KEYS:
                        changed_fields.append(f"settings.{skey}")
                elif path_name.startswith("user_overrides.settings."):
                    skey = path_name.split(".", 2)[2]
                    if skey in cls._PUBLIC_SAFE_SETTING_KEYS:
                        changed_fields.append(f"settings.{skey}")
                elif path_name in ("backend", "gpus", "quant", "model_id"):
                    changed_fields.append(path_name)
        changed_fields = sorted(dict.fromkeys(changed_fields))
        if env_changes_count > 0:
            changed_fields.append("env")
        has_changes = bool(diff_dict.get("has_changes", bool(changed_fields or env_changes_count > 0)))
        parts: List[str] = []
        non_env = [f for f in changed_fields if f != "env"]
        if non_env:
            parts.append(f"{len(non_env)} setting field(s) updated: {', '.join(non_env)}")
        if env_changes_count > 0:
            parts.append(f"{env_changes_count} environment variable(s) changed")
        summary = "No changes." if not parts else "; ".join(parts)
        return {
            "has_changes": has_changes,
            "changed_fields": changed_fields,
            "env_changes_count": env_changes_count,
            "changes": [{"field": f, "changed": True} for f in changed_fields],
            "summary": summary,
        }

    def _resolve_config_path(self, file_name: Any) -> Path:
        if self.configs_dir is None:
            raise ModelsControlError("configs directory is not configured", status=404, code="configs_dir_missing")
        if not isinstance(file_name, str) or not file_name.strip():
            raise ModelsControlError("missing config file identifier", code="missing_file")
        cleaned = file_name.strip()
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned or "\x00" in cleaned:
            raise ModelsControlError("invalid config file identifier", code="invalid_file_name")
        if not cleaned.endswith(".json"):
            raise ModelsControlError("config file must have .json extension", code="invalid_file_name")
        if cleaned.lower() in self._RESERVED_STATE_FILES:
            raise ModelsControlError("access to reserved state file is forbidden", status=403, code="reserved_file")
        if self.configs_dir.is_symlink():
            raise ModelsControlError("configs directory must not be a symlink", status=403, code="symlink_forbidden")
        root = self.configs_dir.resolve()
        raw_candidate = root / cleaned
        if raw_candidate.is_symlink():
            raise ModelsControlError("symlinks are disallowed for model configs", status=403, code="symlink_forbidden")
        candidate = raw_candidate.resolve()
        if candidate.parent != root or not candidate.is_file():
            raise ModelsControlError("model config not found", status=404, code="config_not_found")
        return candidate

    @classmethod
    def _sanitize_public_scalar(cls, raw: Any, *, allowed_set: frozenset[str] | None = None, default: str = "") -> str:
        """Sanitize public scalar metadata fields (quant, backend) against strict patterns (P1-06 [P0])."""
        if not isinstance(raw, str):
            return default
        s = raw.strip()
        if not s or len(s) > 48:
            return default
        if s.startswith("-") or not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*$", s):
            return default
        if allowed_set is not None and s.lower() not in allowed_set:
            return default
        return s

    _PATH_VALUE_FLAGS = frozenset({
        "-m",
        "--model",
        "--gguf",
        "--draft-model",
        "--dspark",
        "--dfly2",
        "--mtp",
        "--ple",
        "--mmproj",
        "--ablate",
        "--engram-table",
        "--config",
        "--kv-cold-dir",
        "--vision",
    })

    @classmethod
    def _redact_preview_argv(cls, raw_argv: Sequence[str]) -> List[str]:
        """Redact secrets and local filesystem directories on the exact real LaunchSpec argv (A24)."""
        redacted = list(redact_argv_secrets(list(raw_argv)))
        out: List[str] = []
        idx = 0
        while idx < len(redacted):
            tok = str(redacted[idx])
            if tok in cls._PATH_VALUE_FLAGS and idx + 1 < len(redacted):
                val = str(redacted[idx + 1])
                out.append(tok)
                if "/" in val or "\\" in val:
                    out.append(Path(val).name or "<redacted-path>")
                else:
                    out.append(val)
                idx += 2
                continue
            matched_eq = False
            for pf in cls._PATH_VALUE_FLAGS:
                if tok.startswith(pf + "="):
                    val = tok.split("=", 1)[1]
                    safe_v = Path(val).name if ("/" in val or "\\" in val) else val
                    out.append(f"{pf}={safe_v}")
                    matched_eq = True
                    break
            if not matched_eq:
                out.append(tok)
            idx += 1
        return out

    def _build_command_preview(self, cfg: Mapping[str, Any]) -> Dict[str, Any]:
        """Build public command preview by redacting the EXACT real LaunchSpec with live context overrides (A24 / N16)."""
        from .. import cli as _cli

        exe = Path(str(cfg.get("exe") or "maya-core"))
        eff_cfg: Dict[str, Any] = copy.deepcopy(dict(cfg))
        raw_settings = eff_cfg.get("settings")
        if raw_settings is not None:
            if not isinstance(raw_settings, Mapping):
                raise ModelsControlError("settings must be a JSON object", code="invalid_setting_value")
            validated_settings: Dict[str, Any] = dict(raw_settings)
            for sk, sv in raw_settings.items():
                if sv is None:
                    continue
                spec = _SETTINGS_KEY_MAP.get(str(sk))
                if spec is not None:
                    vkind = "int_or_auto" if str(sk) == "prefill_chunk" else spec[1]
                    validated_settings[str(sk)] = _validate_typed_value(str(sk), vkind, sv)
            eff_cfg["settings"] = validated_settings
        live_ctx_ovr = self._context_override_fn() if self._context_override_fn is not None else None
        if isinstance(live_ctx_ovr, int) and live_ctx_ovr >= 16:
            s_map = dict(eff_cfg.get("settings") or {}) if isinstance(eff_cfg.get("settings"), Mapping) else {}
            s_map["ctx_max"] = int(live_ctx_ovr)
            eff_cfg["settings"] = s_map
        opts: Dict[str, Any] = {}
        extra_args = _cli._merge_saved_config_into_opts(opts, eff_cfg)
        raw_parallel = opts.get("parallel", 1)
        if raw_parallel is None or raw_parallel == "":
            par_val = 1
        else:
            par_val = _validate_typed_value("parallel", "int_parallel", raw_parallel)
            if par_val is None:
                par_val = 1
        try:
            spec = _cli.build_launch_spec(
                Path(exe.name),
                opts,
                extra_engine_args=extra_args,
                parallel=max(1, int(par_val)),
            )
        except (ValueError, TypeError) as exc:
            raise ModelsControlError(
                f"assembled engine command failed validation: {exc}",
                code="invalid_setting_combination",
            ) from exc
        safe_argv = self._redact_preview_argv(spec.command)
        env_map = eff_cfg.get("env") if isinstance(eff_cfg.get("env"), Mapping) else {}
        return {
            "exe": Path(safe_argv[0]).name if safe_argv else "maya-core",
            "args": safe_argv[1:] if len(safe_argv) > 1 else ["--serve"],
            "env_count": len(env_map),
        }

    def _entry_from_config(self, path: Path) -> Dict[str, Any]:
        running = (self._active_file is not None and path.name == self._active_file) and self._loaded
        try:
            raw_bytes = path.read_bytes()
        except OSError:
            return {
                "file": path.name,
                "ok": False,
                "error": "unreadable model config",
                "error_code": "config_read_error",
                "running": running,
                "loaded": running,
            }
        rev_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
        try:
            res = config_store.read_config_bytes(raw_bytes, strict_scope=True)
            cfg = res.config
        except Exception as exc:
            return {
                "file": path.name,
                "ok": False,
                "error": str(exc) or "invalid or unreadable model config",
                "error_code": getattr(exc, "code", "invalid_config"),
                "running": running,
                "loaded": running,
                "revision": rev_hash,
            }
        mid = str(cfg.get("model_id") or "")
        safe_settings: Dict[str, Any] = {}
        env_map: Mapping[str, Any] = {}
        safe_quant = ""
        safe_backend = "cpu"
        gpus_list: List[Any] = []
        try:
            raw_settings_v = cfg.get("settings")
            if isinstance(raw_settings_v, Mapping):
                safe_settings = self._sanitize_settings_view(raw_settings_v)
            env_map = cfg.get("env") if isinstance(cfg.get("env"), Mapping) else {}
            safe_quant = self._sanitize_public_scalar(cfg.get("quant"), default="")
            safe_backend = self._sanitize_public_scalar(
                cfg.get("backend"),
                allowed_set=frozenset({"auto", "cpu", "cuda", "rocm", "hip", "sycl", "metal", "vulkan"}),
                default="cpu",
            )
            raw_gpus = cfg.get("gpus")
            gpus_list = list(raw_gpus) if isinstance(raw_gpus, (list, tuple)) else []
            cmd_preview = self._build_command_preview(cfg)
            model_controls = _model_controls(cfg)
        except Exception as exc:
            # N16: Isolate ALL per-entry sanitisation, preview, conversion, overflow, and file errors
            # so sibling models still list cleanly while preserving running status and revision!
            return {
                "id": path.stem,
                "file": path.name,
                "ok": False,
                "model": mid,
                "family": mid,
                "quant": safe_quant,
                "backend": safe_backend,
                "gpus": gpus_list,
                "running": running,
                "loaded": running,
                "revision": rev_hash,
                "settings": safe_settings,
                "env_count": len(env_map),
                "error": str(exc) or "invalid model config",
                "error_code": getattr(exc, "code", "invalid_setting_combination"),
            }
        weight = Path(str(cfg.get("model_path") or ""))
        try:
            size = weight.stat().st_size if weight.is_file() else None
            written = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        except OSError:
            size = written = None
        q4_extra = _qwen4moe_fit_data(cfg, size) if mid == "qwen4moe" else {}
        return {
            "id": path.stem,
            "file": path.name,
            "ok": True,
            "model": mid,
            "family": mid,
            "quant": safe_quant,
            "backend": safe_backend,
            "gpus": gpus_list,
            "running": running,
            "loaded": running,
            "revision": rev_hash,
            "settings": safe_settings,
            "env_count": len(env_map),
            "command": cmd_preview,
            "size": size,
            "written": written,
            "folder": weight.parent.name or None,
            **model_controls,
            **q4_extra,
            "last_used": self._last_used.get(path.name),
            "context_range": {"min": 4096, "max": 1048576, "tested": 1048576},
        }

    def _is_reserved_state_file(self, path: Path) -> bool:
        nl = path.name.lower()
        if nl in self._RESERVED_STATE_FILES:
            return True
        if self.settings_file is not None and nl == self.settings_file.name.lower():
            return True
        return False

    def list_models(self) -> Dict[str, Any]:
        with self._lock:
            models: List[Dict[str, Any]] = []
            if self.configs_dir is not None and self.configs_dir.is_dir() and not self.configs_dir.is_symlink():
                for path in sorted(self.configs_dir.glob("*.json")):
                    running = (self._active_file is not None and path.name == self._active_file) and self._loaded
                    try:
                        if path.is_symlink() or not path.is_file():
                            continue
                    except OSError:
                        models.append({
                            "file": path.name,
                            "ok": False,
                            "error": "unreadable model config",
                            "error_code": "config_read_error",
                            "running": running,
                            "loaded": running,
                        })
                        continue
                    if self._is_reserved_state_file(path):
                        continue
                    try:
                        models.append(self._entry_from_config(path))
                    except Exception as exc:
                        # N16: Final per-entry error isolation barrier in list_models() so no bad config ever drops siblings!
                        rev_fb = ""
                        try:
                            rev_fb = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
                        except OSError:
                            pass
                        err_entry: Dict[str, Any] = {
                            "id": path.stem,
                            "file": path.name,
                            "ok": False,
                            "error": str(exc) or "invalid model config",
                            "error_code": getattr(exc, "code", "invalid_config"),
                            "running": running,
                            "loaded": running,
                        }
                        if rev_fb:
                            err_entry["revision"] = rev_fb
                        models.append(err_entry)
            can_restart = bool(self._can_restart_fn()) if self._can_restart_fn is not None else False
            return {
                "models": models,
                "restarts": self._on_switch is not None,
                "settings_restart": can_restart,
                "context_reload": can_restart,
                "loaded": self._loaded,
                "active_model": self.active_model_id,
                "active_file": self._active_file,
            }

    def list_registered_config_paths(self, *, strict_readable: bool = False) -> List[Path]:
        """Return all verified non-symlink registered model config paths (fails closed on symlinks/unreadable when ``strict_readable=True``)."""
        with self._lock:
            out: List[Path] = []
            if self.configs_dir is None:
                return out
            if self.configs_dir.is_symlink():
                if strict_readable:
                    raise ModelsControlError(
                        "refusing deletion: configs directory is a symlink",
                        status=409,
                        code="deletion_reference_uncertain",
                    )
                return out
            if self.configs_dir.is_dir():
                try:
                    entries = sorted(self.configs_dir.glob("*.json"))
                except OSError as exc:
                    if strict_readable:
                        raise ModelsControlError(
                            "refusing deletion: unable to enumerate model configs",
                            status=409,
                            code="deletion_reference_uncertain",
                        ) from exc
                    return out
                for path in entries:
                    if self._is_reserved_state_file(path):
                        continue
                    if path.is_symlink():
                        if strict_readable:
                            raise ModelsControlError(
                                "refusing deletion: symlinked config prevents complete reference verification",
                                status=409,
                                code="deletion_reference_uncertain",
                            )
                        continue
                    if not path.is_file():
                        continue
                    try:
                        res = config_store.read_config(path, strict_scope=True)
                        if not res.config.get("model_id") or not res.config.get("model_path"):
                            if strict_readable:
                                raise ModelsControlError(
                                    "refusing deletion: incomplete config prevents reference verification",
                                    status=409,
                                    code="deletion_reference_uncertain",
                                )
                            continue
                        out.append(path)
                    except ModelsControlError:
                        raise
                    except Exception as exc:
                        if strict_readable:
                            raise ModelsControlError(
                                "refusing deletion: unreadable model config prevents reference verification",
                                status=409,
                                code="deletion_reference_uncertain",
                            ) from exc
                        continue
            return out

    _SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<tot>\d{5})\.(?P<ext>gguf|gguf_file)$", re.I)

    @staticmethod
    def _is_reparse_or_link(p: Path) -> bool:
        if p.is_symlink():
            return True
        try:
            st = p.lstat()
            if getattr(st, "st_file_attributes", 0) & 0x0400:
                return True
        except OSError:
            return False
        return False

    @classmethod
    def _expand_related_model_paths(
        cls,
        raw_path: Path,
        *,
        strict: bool = False,
        expand_dir_all: bool = True,
        allow_symlink: bool = False,
    ) -> set[Path]:
        """Expand a model path using EXACT shard membership and pre-resolution link validation (P0-S2)."""
        out: set[Path] = set()
        # Check raw path and existing ancestors for symlinks/reparse points BEFORE resolve() (P0-S2).
        if not allow_symlink:
            check_cur = raw_path
            for _ in range(len(raw_path.parts) + 1):
                if cls._is_reparse_or_link(check_cur):
                    if strict:
                        raise ModelsControlError(
                            "symlink or reparse point in referenced model path",
                            status=409,
                            code="deletion_reference_uncertain",
                        )
                    return out
                if check_cur.parent == check_cur:
                    break
                check_cur = check_cur.parent
        try:
            res = raw_path.resolve()
        except OSError as exc:
            if strict:
                raise ModelsControlError("unable to resolve referenced model path", status=409, code="deletion_reference_uncertain") from exc
            return out
        out.add(res)
        if res.is_dir():
            if not expand_dir_all:
                return out
            try:
                for child in res.rglob("*"):
                    if cls._is_reparse_or_link(child):
                        if strict:
                            raise ModelsControlError("symlink inside referenced model directory", status=409, code="deletion_reference_uncertain")
                        continue
                    if child.is_file():
                        out.add(child.resolve())
            except ModelsControlError:
                raise
            except OSError as exc:
                if strict:
                    raise ModelsControlError("unable to traverse referenced model directory", status=409, code="deletion_reference_uncertain") from exc
            return out
        # A29: Expand exact multi-shard GGUF sibling set via ONE unified resolver shared with import, bootstrap, and reuse!
        shard_m = cls._SHARD_RE.match(res.name)
        if shard_m and res.parent.is_dir():
            from ..install.manager import ModelImportError, resolve_model_shard_group

            try:
                resolved_grp = resolve_model_shard_group(res, allow_hy41_engram=True, strict=strict)
            except ModelImportError as exc:
                if strict:
                    raise ModelsControlError(str(exc), status=409, code="deletion_reference_uncertain") from exc
                resolved_grp = None
            except OSError as exc:
                if strict:
                    raise ModelsControlError("unable to enumerate model shard siblings", status=409, code="deletion_reference_uncertain") from exc
                resolved_grp = None
            if resolved_grp is not None:
                if strict and (not resolved_grp.get("complete") or resolved_grp.get("duplicate_indices")):
                    raise ModelsControlError(
                        f"incomplete or duplicate shard group for {res.name!r} prevents safe deletion",
                        status=409,
                        code="deletion_reference_uncertain",
                    )
                for fp in resolved_grp["files"]:
                    out.add(Path(fp).resolve())
            elif strict:
                raise ModelsControlError(
                    f"unable to resolve shard group for {res.name!r} for safe deletion",
                    status=409,
                    code="deletion_reference_uncertain",
                )
        return out

    @classmethod
    def _extract_all_raw_paths(cls, doc: Mapping[str, Any], *, strict: bool = False) -> set[Path]:
        """Extract ALL model, companion, and shard paths from BOTH raw and normalized config objects (fails closed on malformed entries when strict=True, P0-S2)."""
        refs: set[Path] = set()
        for key in ("model_path", "draft_model_path", "drafter_path", "mtp_path", "mmproj_path", "vision_path", "engram_path"):
            raw_p = doc.get(key)
            if raw_p is None:
                continue
            if not isinstance(raw_p, str):
                if strict:
                    raise ModelsControlError(f"malformed path field '{key}' prevents reference verification", status=409, code="deletion_reference_uncertain")
                continue
            if raw_p.strip():
                refs.update(cls._expand_related_model_paths(Path(raw_p.strip()), strict=strict))
        for list_key in ("companion_files", "shards"):
            raw_list = doc.get(list_key)
            if raw_list is None:
                continue
            if not isinstance(raw_list, list):
                if strict:
                    raise ModelsControlError(f"malformed list field '{list_key}' prevents reference verification", status=409, code="deletion_reference_uncertain")
                continue
            for item in raw_list:
                if isinstance(item, str) and item.strip():
                    refs.update(cls._expand_related_model_paths(Path(item.strip()), strict=strict))
                elif isinstance(item, Mapping) and isinstance(item.get("path"), str) and item["path"].strip():
                    refs.update(cls._expand_related_model_paths(Path(item["path"].strip()), strict=strict))
                elif strict:
                    raise ModelsControlError(
                        f"malformed entry in '{list_key}' prevents reference verification",
                        status=409,
                        code="deletion_reference_uncertain",
                    )
        settings = doc.get("settings") if isinstance(doc.get("settings"), Mapping) else {}
        for key in ("draft_model", "dspark", "dfly2", "mtp", "mmproj", "vision_projector", "engram_table", "ple", "vision"):
            raw_p = settings.get(key)
            if isinstance(raw_p, str) and raw_p.strip() and raw_p.strip().lower() not in ("auto", "on", "off", "true", "false"):
                refs.update(cls._expand_related_model_paths(Path(raw_p.strip()), strict=strict))
        return refs

    @staticmethod
    def file_identities_for_paths(paths_in: Sequence[Path] | set[Path]) -> set[tuple[int, int]]:
        """Collect ``(st_dev, st_ino)`` file identities for hardlink-aware reference deduplication (P0-S2)."""
        idents: set[tuple[int, int]] = set()
        for p in paths_in:
            try:
                st = p.lstat()
                idents.add((int(st.st_dev), int(st.st_ino)))
            except OSError:
                continue
        return idents

    def referenced_weight_paths(
        self,
        *,
        exclude_file: Optional[str] = None,
        strict_readable: bool = False,
        extra_paths: Sequence[str | Path] = (),
        library_file: Optional[Path] = None,
    ) -> set[Path]:
        """Collect ALL weight, shard, directory, drafter, engram, and vision paths across raw+normalized configs, library.json, and live model (P0-S2)."""
        refs: set[Path] = set()
        for ep in extra_paths:
            if ep:
                refs.update(self._expand_related_model_paths(Path(ep), strict=strict_readable))

        for path in self.list_registered_config_paths(strict_readable=strict_readable):
            if exclude_file is not None and path.name == exclude_file:
                continue
            # Read BOTH raw JSON and normalized config so zero companion/shard fields are dropped (P0-S2).
            try:
                raw_doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                if strict_readable:
                    raise ModelsControlError(
                        "refusing deletion: unreadable raw config prevents reference verification",
                        status=409,
                        code="deletion_reference_uncertain",
                    ) from exc
                raw_doc = {}
            if isinstance(raw_doc, Mapping):
                refs.update(self._extract_all_raw_paths(raw_doc, strict=strict_readable))
            res = config_store.read_config(path, strict_scope=True)
            refs.update(self._extract_all_raw_paths(res.config, strict=strict_readable))

        if library_file is not None:
            if library_file.is_symlink():
                if strict_readable:
                    raise ModelsControlError(
                        "refusing deletion: symlinked library.json prevents reference verification",
                        status=409,
                        code="deletion_reference_uncertain",
                    )
            elif library_file.is_file():
                try:
                    lib_doc = json.loads(library_file.read_text(encoding="utf-8"))
                    if not isinstance(lib_doc, Mapping) or not isinstance(lib_doc.get("models"), Mapping):
                        raise ValueError("malformed library.json")
                    models_map = lib_doc["models"]
                    for entry in models_map.values():
                        if not isinstance(entry, Mapping):
                            raise ValueError("malformed library model entry")
                        raw_dir = entry.get("path")
                        if not isinstance(raw_dir, str) or not raw_dir.strip():
                            raise ValueError("library model entry missing path")
                        root_p = Path(raw_dir.strip())
                        refs.update(self._expand_related_model_paths(root_p, strict=strict_readable))
                        for list_k in ("gguf_files", "fitq_files", "safetensors_files", "companion_files"):
                            flist = entry.get(list_k)
                            if flist is None:
                                continue
                            if not isinstance(flist, list):
                                raise ValueError(f"malformed library list '{list_k}'")
                            for frec in flist:
                                if isinstance(frec, Mapping) and isinstance(frec.get("path"), str) and frec["path"].strip():
                                    fp = Path(frec["path"].strip())
                                    full_fp = fp if fp.is_absolute() else (root_p / fp)
                                    refs.update(self._expand_related_model_paths(full_fp, strict=strict_readable))
                                elif isinstance(frec, str) and frec.strip():
                                    fp = Path(frec.strip())
                                    full_fp = fp if fp.is_absolute() else (root_p / fp)
                                    refs.update(self._expand_related_model_paths(full_fp, strict=strict_readable))
                                else:
                                    raise ValueError(f"malformed entry in library list '{list_k}'")
                except ModelsControlError:
                    raise
                except Exception as exc:
                    if strict_readable:
                        raise ModelsControlError(
                            "refusing deletion: unreadable or malformed library.json prevents reference verification",
                            status=409,
                            code="deletion_reference_uncertain",
                        ) from exc
        return refs

    def _expand_config_weight_paths(
        self,
        cfg: Mapping[str, Any],
        *,
        raw_cfg: Optional[Mapping[str, Any]] = None,
        strict: bool = False,
    ) -> set[Path]:
        """Expand explicitly registered weight, shard, and companion files for a single config (A29 / P0-S2).

        - Validates the primary ``model_path`` shard group via the shared resolver (enforcing
          completeness and zero duplicate indices when ``strict=True``).
        - Validates any declared ``shards`` list strictly AGAINST the selected model's own group
          (NEVER unioning unrelated foreign shard groups from stale shard list entries, and
          refusing empty, stale, or inconsistent declared shard lists when ``strict=True``).
        """
        from ..install.manager import ModelImportError, resolve_model_shard_group

        refs: set[Path] = set()
        # 1. Resolve primary model_path and its authoritative shard group FIRST.
        primary_mp: Optional[Path] = None
        for src in (raw_cfg, cfg):
            if not isinstance(src, Mapping):
                continue
            raw_mp = src.get("model_path")
            if raw_mp is None:
                continue
            if not isinstance(raw_mp, str):
                if strict:
                    raise ModelsControlError(
                        "malformed path field 'model_path' prevents safe target expansion",
                        status=409,
                        code="deletion_reference_uncertain",
                    )
                continue
            if raw_mp.strip():
                cand_mp = Path(raw_mp.strip())
                if self._is_reparse_or_link(cand_mp):
                    if strict:
                        raise ModelsControlError("symlink or reparse point in model weight path", status=403, code="symlink_forbidden")
                    continue
                if primary_mp is None:
                    primary_mp = cand_mp
                elif cand_mp.is_file() and primary_mp.is_file() and cand_mp.resolve() != primary_mp.resolve():
                    if strict:
                        raise ModelsControlError(
                            "conflicting raw vs normalized model_path prevents safe deletion",
                            status=409,
                            code="deletion_reference_uncertain",
                        )

        primary_group_resolved: set[Path] = set()
        primary_is_sharded = False
        if primary_mp is not None and primary_mp.is_file():
            mp_res = primary_mp.resolve()
            if self._SHARD_RE.match(mp_res.name):
                primary_is_sharded = True
                try:
                    resolved_grp = resolve_model_shard_group(mp_res, allow_hy41_engram=True, strict=strict)
                except (ModelImportError, OSError) as exc:
                    if strict:
                        raise ModelsControlError(str(exc), status=409, code="deletion_reference_uncertain") from exc
                    resolved_grp = None
                if resolved_grp is None or (strict and (not resolved_grp.get("complete") or resolved_grp.get("duplicate_indices"))):
                    if strict:
                        raise ModelsControlError(
                            f"incomplete, duplicate, or unresolvable shard group for {mp_res.name!r}",
                            status=409,
                            code="deletion_reference_uncertain",
                        )
                else:
                    primary_group_resolved = {Path(fp).resolve() for fp in resolved_grp["files"]}
            else:
                primary_group_resolved = {mp_res}
            refs.update(primary_group_resolved)

        # 2. Validate declared `shards` lists strictly against primary_group_resolved (NEVER union foreign groups!).
        for src in (raw_cfg, cfg):
            if not isinstance(src, Mapping):
                continue
            raw_shards = src.get("shards")
            if raw_shards is None:
                continue
            if not isinstance(raw_shards, list):
                if strict:
                    raise ModelsControlError(
                        "malformed list field 'shards' prevents safe target expansion",
                        status=409,
                        code="deletion_reference_uncertain",
                    )
                continue
            has_sg = isinstance(src.get("shard_group"), Mapping)
            if len(raw_shards) == 0:
                if strict and (primary_is_sharded or has_sg):
                    raise ModelsControlError(
                        "empty declared 'shards' list on sharded model prevents safe deletion",
                        status=409,
                        code="deletion_reference_uncertain",
                    )
                continue
            declared_resolved: List[Path] = []
            for item in raw_shards:
                raw_item = item.get("path") if isinstance(item, Mapping) else item
                if not isinstance(raw_item, str) or not raw_item.strip():
                    if strict:
                        raise ModelsControlError(
                            "malformed entry in 'shards' prevents safe target expansion",
                            status=409,
                            code="deletion_reference_uncertain",
                        )
                    continue
                p = Path(raw_item.strip())
                if self._is_reparse_or_link(p):
                    if strict:
                        raise ModelsControlError("symlink or reparse point in shard path", status=403, code="symlink_forbidden")
                    continue
                if not p.is_file():
                    if strict:
                        raise ModelsControlError(
                            f"stale or missing declared shard {p.name!r} prevents safe deletion",
                            status=409,
                            code="deletion_reference_uncertain",
                        )
                    continue
                p_res = p.resolve()
                if primary_group_resolved and p_res not in primary_group_resolved:
                    if strict:
                        raise ModelsControlError(
                            f"declared shard {p.name!r} belongs to an unrelated/foreign shard group; refusing deletion",
                            status=409,
                            code="deletion_reference_uncertain",
                        )
                    continue
                declared_resolved.append(p_res)
            if strict and primary_group_resolved:
                if len(declared_resolved) != len(set(declared_resolved)) or set(declared_resolved) != primary_group_resolved:
                    raise ModelsControlError(
                        "declared 'shards' list is incomplete, duplicated, or inconsistent with primary shard group",
                        status=409,
                        code="deletion_reference_uncertain",
                    )

        # 3. Expand non-shard companion paths (drafter, mmproj, vision, engram, companion_files).
        for src in (raw_cfg, cfg):
            if not isinstance(src, Mapping):
                continue
            for key in ("draft_model_path", "drafter_path", "mtp_path", "mmproj_path", "vision_path", "engram_path"):
                raw_p = src.get(key)
                if raw_p is None:
                    continue
                if not isinstance(raw_p, str):
                    if strict:
                        raise ModelsControlError(
                            f"malformed path field '{key}' prevents safe target expansion",
                            status=409,
                            code="deletion_reference_uncertain",
                        )
                    continue
                if raw_p.strip():
                    p = Path(raw_p.strip())
                    if self._is_reparse_or_link(p):
                        if strict:
                            raise ModelsControlError("symlink or reparse point in model weight path", status=403, code="symlink_forbidden")
                        continue
                    if p.is_file():
                        refs.add(p.resolve())
            raw_comp = src.get("companion_files")
            if raw_comp is not None:
                if not isinstance(raw_comp, list):
                    if strict:
                        raise ModelsControlError(
                            "malformed list field 'companion_files' prevents safe target expansion",
                            status=409,
                            code="deletion_reference_uncertain",
                        )
                else:
                    for item in raw_comp:
                        raw_item = item.get("path") if isinstance(item, Mapping) else item
                        if not isinstance(raw_item, str) or not raw_item.strip():
                            if strict:
                                raise ModelsControlError(
                                    "malformed entry in 'companion_files' prevents safe target expansion",
                                    status=409,
                                    code="deletion_reference_uncertain",
                                )
                            continue
                        p = Path(raw_item.strip())
                        if self._is_reparse_or_link(p):
                            if strict:
                                raise ModelsControlError("symlink or reparse point in companion path", status=403, code="symlink_forbidden")
                            continue
                        if p.is_file():
                            refs.add(p.resolve())
            settings = src.get("settings") if isinstance(src.get("settings"), Mapping) else {}
            for key in ("draft_model", "dspark", "dfly2", "mtp", "mmproj", "vision_projector", "engram_table", "ple", "vision"):
                raw_p = settings.get(key)
                if isinstance(raw_p, str) and raw_p.strip() and raw_p.strip().lower() not in ("auto", "on", "off", "true", "false"):
                    p = Path(raw_p.strip())
                    if self._is_reparse_or_link(p):
                        if strict:
                            raise ModelsControlError("symlink or reparse point in companion setting path", status=403, code="symlink_forbidden")
                        continue
                    if p.is_file():
                        refs.add(p.resolve())
        return refs

    def update_model_settings(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ModelsControlError("request body must be a JSON object")
        path = self._resolve_config_path(body.get("file"))
        raw_settings = body.get("settings")
        if not isinstance(raw_settings, Mapping):
            raise ModelsControlError("'settings' must be a JSON object")
        dry_run = bool(body.get("dry_run", False))

        from contextlib import nullcontext
        from ..install.manager import _exclusive_install_lock, reconcile_pending_commit_under_lock

        shared_lock_p = self._resolve_shared_install_lock_path()
        # A06 / A07: Serialize revision checks & saves under .install.lock AND reconcile any pending commit journal first!
        ext_lock_ctx: Any = _exclusive_install_lock(shared_lock_p) if shared_lock_p is not None else nullcontext()
        with ext_lock_ctx, self._lock:
            if shared_lock_p is not None:
                try:
                    reconcile_pending_commit_under_lock(shared_lock_p.parent)
                except Exception as exc:
                    raise ModelsControlError(
                        "pending install transaction requires recovery before modifying model settings",
                        status=409,
                        code="pending_transaction_conflict",
                    ) from exc
            cur_rev = hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else ""
            expected_rev = body.get("expected_revision")
            if not dry_run:
                if not isinstance(expected_rev, str) or not expected_rev.strip():
                    raise ModelsControlError(
                        "expected_revision is required to save model settings",
                        status=409,
                        code="revision_required",
                    )
                if cur_rev != expected_rev.strip():
                    raise ModelsControlError(
                        "model config changed concurrently; reload settings and retry",
                        status=409,
                        code="revision_conflict",
                    )
            elif isinstance(expected_rev, str) and expected_rev.strip() and cur_rev != expected_rev.strip():
                raise ModelsControlError(
                    "model config changed concurrently; reload settings and retry",
                    status=409,
                    code="revision_conflict",
                )
            try:
                existing_res = config_store.read_config(path, strict_scope=True)
            except (config_store.ConfigStoreError, registry.OutOfScopeModelError) as exc:
                raise ModelsControlError("invalid model configuration", status=400, code="invalid_model_config") from exc

            updated = copy.deepcopy(existing_res.config)
            updated.setdefault("settings", {})
            updated.setdefault("env", {})
            updated.setdefault("user_overrides", {"settings": {}, "env": {}, "args": []})
            if "gpus" in body:
                selected = body["gpus"]
                if (not isinstance(selected, list) or not 1 <= len(selected) <= 64
                        or any(type(i) is not int or i < 0 or i > 255 for i in selected)
                        or len(set(selected)) != len(selected)):
                    raise ModelsControlError("expected a list of distinct GPU indices", code="invalid_setting_value")
                updated["gpus"] = selected.copy()
                updated["user_overrides"]["gpus"] = selected.copy()
            removed_settings: set[str] = set()
            removed_env: set[str] = set()

            raw_remove_settings = body.get("remove_settings")
            if isinstance(raw_remove_settings, list):
                for rk in raw_remove_settings:
                    spec = _SETTINGS_KEY_MAP.get(str(rk))
                    if spec is not None:
                        ck, _ = spec
                        updated["settings"].pop(ck, None)
                        updated["user_overrides"]["settings"].pop(ck, None)
                        removed_settings.add(ck)

            # Default to "patch" so omitted env keys are preserved unless replace is explicitly requested (P1-02).
            env_mode = str(body.get("env_mode") or "patch").strip().lower()
            if env_mode not in ("patch", "replace"):
                raise ModelsControlError("unsupported env_mode (expected 'patch' or 'replace')")

            raw_remove_env = body.get("remove_env")
            if isinstance(raw_remove_env, list):
                for rek in raw_remove_env:
                    rek_s = str(rek).strip()
                    if rek_s:
                        updated["env"].pop(rek_s, None)
                        updated["user_overrides"]["env"].pop(rek_s, None)
                        removed_env.add(rek_s)

            raw_env_patch = body.get("env_patch")
            if isinstance(raw_env_patch, Mapping):
                merged_env: Dict[str, str] = dict(updated.get("env") or {})
                merged_ovr_env: Dict[str, str] = dict(updated["user_overrides"].get("env") or {})
                for ek, ev in raw_env_patch.items():
                    ek_s = str(ek).strip()
                    if not ek_s:
                        continue
                    if ev is None or ev == "":
                        merged_env.pop(ek_s, None)
                        merged_ovr_env.pop(ek_s, None)
                        removed_env.add(ek_s)
                    else:
                        merged_env[ek_s] = str(ev)
                        merged_ovr_env[ek_s] = str(ev)
                        removed_env.discard(ek_s)
                updated["env"] = merged_env
                updated["user_overrides"]["env"] = merged_ovr_env

            # File-bearing controls are resolved under the revision/install lock.
            # The browser can select an installed companion, never supply its path.
            if {"dspark", "dfly2", "mmproj"}.intersection(raw_settings):
                raise ModelsControlError("unsupported engine setting", code="unsupported_setting")
            try:
                raw_settings = _native_patch(updated, raw_settings)
            except ValueError as exc:
                raise ModelsControlError(str(exc), code="invalid_setting_value") from exc
            for raw_key, raw_val in raw_settings.items():
                key = str(raw_key)
                if key == "env":
                    if raw_val is None:
                        continue
                    if not isinstance(raw_val, Mapping):
                        raise ModelsControlError("settings.env must be an object")
                    if env_mode == "patch":
                        merged_env = dict(updated.get("env") or {})
                        merged_ovr_env = dict(updated["user_overrides"].get("env") or {})
                        for ek, ev in raw_val.items():
                            ek_s = str(ek).strip()
                            if not ek_s:
                                continue
                            if ev is None or ev == "":
                                merged_env.pop(ek_s, None)
                                merged_ovr_env.pop(ek_s, None)
                                removed_env.add(ek_s)
                            else:
                                merged_env[ek_s] = str(ev)
                                merged_ovr_env[ek_s] = str(ev)
                                removed_env.discard(ek_s)
                        updated["env"] = merged_env
                        updated["user_overrides"]["env"] = merged_ovr_env
                    else:
                        old_env_keys = set((existing_res.config.get("env") or {}).keys())
                        new_env: Dict[str, str] = {}
                        for ek, ev in raw_val.items():
                            ek_s = str(ek).strip()
                            if not ek_s:
                                continue
                            if ev is None or ev == "":
                                removed_env.add(ek_s)
                                continue
                            new_env[ek_s] = str(ev)
                        removed_env.update(old_env_keys - set(new_env.keys()))
                        updated["env"] = new_env
                        updated["user_overrides"]["env"] = dict(new_env)
                    continue
                spec = (key, "file_path") if key in ("dspark", "dfly2", "mmproj") else _SETTINGS_KEY_MAP.get(key)
                if spec is None:
                    raise ModelsControlError("unsupported engine setting", code="unsupported_setting")
                canonical_key, kind = spec
                val = _validate_typed_value(key, kind, raw_val)
                if val is None:
                    updated["settings"].pop(canonical_key, None)
                    updated["user_overrides"]["settings"].pop(canonical_key, None)
                    removed_settings.add(canonical_key)
                else:
                    updated["settings"][canonical_key] = val
                    updated["user_overrides"]["settings"][canonical_key] = val
                    removed_settings.discard(canonical_key)

            # A24: Cross-field & model-specific validation aligned strictly with maya-core/q4_main.cpp:
            # --draft dflash2 MUST be paired with --draft-model, is permitted ONLY on glm53, and cannot combine with MTP!
            eff_settings = updated.get("settings") or {}
            eff_model_canon = registry.normalize_model_key(str(updated.get("model_id") or ""))
            eff_draft = str(eff_settings.get("draft") or updated.get("draft") or "").strip().lower()
            eff_draft_model = str(eff_settings.get("draft_model") or updated.get("draft_model") or "").strip()
            eff_drafting = str(eff_settings.get("drafting") or updated.get("drafting") or "auto").strip().lower()
            if bool(eff_draft == "dflash2") != bool(eff_draft_model):
                raise ModelsControlError(
                    "setting 'draft=dflash2' and 'draft_model' must be provided together",
                    code="invalid_setting_combination",
                )
            if eff_draft == "dflash2" and eff_model_canon != "glm53":
                raise ModelsControlError(
                    f"setting 'draft=dflash2' is supported only for model 'glm53' (not {eff_model_canon or updated.get('model_id')!r})",
                    code="invalid_setting_combination",
                )
            if eff_draft == "dflash2" and eff_drafting not in ("", "auto", "off", "lookup"):
                raise ModelsControlError(
                    f"setting 'draft=dflash2' is incompatible with drafting='{eff_drafting}' (allowed: auto, off, lookup)",
                    code="invalid_setting_combination",
                )

            preview = self._build_command_preview(updated)
            diff = config_store.diff_config(existing_res.config, updated)
            if dry_run:
                return {
                    "ok": True,
                    "dry_run": True,
                    "file": path.name,
                    "revision": cur_rev,
                    "changed": diff.has_changes,
                    "diff": self._sanitize_diff_view(diff.to_dict()),
                    "settings": self._sanitize_settings_view(updated["settings"]),
                    "env_count": len(updated.get("env") or {}),
                    "command": preview,
                    "controls": _model_controls(updated),
                }

            save_res = config_store.save_config(
                path,
                updated,
                strict_scope=True,
                preserve_overrides=True,
                removed_settings=removed_settings,
                removed_env=removed_env,
            )
            new_rev = hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.is_file() else ""
            is_running_target = (self._active_file is not None and path.name == self._active_file) and self._loaded
            can_restart = bool(self._can_restart_fn()) if self._can_restart_fn is not None else False
            restarts = False
            if is_running_target and save_res.changed and can_restart and self._on_settings_restart is not None:
                restarts = bool(self._on_settings_restart(path, dict(save_res.config)))
            return {
                "ok": True,
                "dry_run": False,
                "file": path.name,
                "revision": new_rev,
                "changed": save_res.changed,
                "restarts": restarts,
                "diff": self._sanitize_diff_view(save_res.diff.to_dict()),
                "settings": self._sanitize_settings_view(save_res.config.get("settings") or {}),
                "env_count": len(save_res.config.get("env") or {}),
                "command": self._build_command_preview(save_res.config),
                "controls": _model_controls(save_res.config),
            }

    def switch_model(self, body: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ModelsControlError("request body must be a JSON object", code="invalid_request")
        path = self._resolve_config_path(body.get("file"))
        with self._lock:
            try:
                res = config_store.read_config(path, strict_scope=True)
            except (config_store.ConfigStoreError, registry.OutOfScopeModelError) as exc:
                raise ModelsControlError("invalid or unreadable model configuration", status=400, code="invalid_model_config") from exc
            target_model_id = str(res.config.get("model_id") or self.active_model_id)
            if self._on_switch is None:
                raise ModelsControlError("live model switching is not configured", status=503, code="switch_unavailable")
            sw_res = self._on_switch(path, res.config)
            if isinstance(sw_res, Mapping):
                if not sw_res.get("ok"):
                    raise ModelsControlError(
                        "model switch failed without committing",
                        status=500,
                        code="model_switch_failed",
                    )
                restarts = bool(sw_res.get("restarts", False))
            else:
                restarts = bool(sw_res)
                if not restarts:
                    raise ModelsControlError(
                        "model switch failed without committing",
                        status=500,
                        code="model_switch_failed",
                    )
            self._active_file = path.name
            self._last_used[path.name] = datetime.now(timezone.utc).isoformat()
            self.active_model_id = target_model_id
            # Restore loaded=True on EVERY successful switch (P0-S2).
            self._loaded = True
            return {
                "ok": True,
                "file": path.name,
                "model": self.active_model_id,
                "loaded": True,
                "restarts": restarts,
            }

    def unload_model(self) -> Dict[str, Any]:
        with self._lock:
            if self._on_unload is not None:
                self._on_unload()
            self._loaded = False
            return {"ok": True, "loaded": False, "model": self.active_model_id}

    def load_model(self) -> Dict[str, Any]:
        with self._lock:
            if self._on_load is not None:
                self._on_load()
            if self._active_file:
                self._last_used[self._active_file] = datetime.now(timezone.utc).isoformat()
            self._loaded = True
            return {"ok": True, "loaded": True, "model": self.active_model_id}


__all__ = [
    "LiveRequestTracker",
    "ModelsControlError",
    "ModelsController",
]
