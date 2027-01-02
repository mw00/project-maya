# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/modules.md
"""Clean-room host calibration store (``calibration.json``) and quick first-launch calibrator.

Ports v1.2.48's per-host calibration store (``CAL_STORE`` / ``calibration.json``) into V2
without running slow startup benchmarks or contending with GPU workloads:
  - Keys every record by a deterministic hardware + backend + engine + model/quant digest so
    CPU, RAM, GPU, driver, backend, engine version, or model changes automatically invalidate
    stale records.
  - Derives quick first-launch host settings (``tp`` / multi-GPU mode, ``cpu_threads``,
    CPU-lane vs PCIe-DMA split policy, ``prefill_chunk``, ``kv``, ``drafting``) directly from
    ``maya-core --probe --json`` and ``maya-core --plan <id> --json`` output.
  - Applies calibrated defaults to model configs without ever overwriting explicit
    ``user_overrides``.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from .. import registry as _reg
from .manager import _is_reparse_or_link_path, atomic_write_json, strict_json_loads

CALIBRATION_SCHEMA_VERSION = 1
CALIBRATION_FILENAME = "calibration.json"


def _utc_date_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")


def calibration_store_path(data_dir: Path | str) -> Path:
    """Return ``<data_dir>/calibration/calibration.json``."""
    return Path(data_dir) / "calibration" / CALIBRATION_FILENAME


def _gpu_vram_mib(gpu: Mapping[str, Any]) -> int:
    raw = gpu.get("vram_mib")
    if raw is None:
        raw = gpu.get("vram_total_mib")
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def compute_host_calibration_key(
    probe_doc: Mapping[str, Any],
    *,
    model_id: str,
    quant_id: str = "",
    backend: str = "auto",
    engine_version: str = "",
) -> str:
    """Compute a deterministic 24-hex host+model+backend+engine calibration cache key."""
    cpu = probe_doc.get("cpu") if isinstance(probe_doc.get("cpu"), Mapping) else {}
    ram = probe_doc.get("ram") if isinstance(probe_doc.get("ram"), Mapping) else {}
    gpus_raw = probe_doc.get("gpus") if isinstance(probe_doc.get("gpus"), Sequence) else ()
    gpu_sig = []
    for g in gpus_raw:
        if not isinstance(g, Mapping):
            continue
        gpu_sig.append({
            "vendor": str(g.get("vendor") or "").lower(),
            "name": str(g.get("name") or "").strip(),
            "arch": str(g.get("arch") or "").strip().lower(),
            "vram_mib": _gpu_vram_mib(g),
            "integrated": bool(g.get("integrated", False)),
        })
    payload = {
        "schema": CALIBRATION_SCHEMA_VERSION,
        "os": str(probe_doc.get("os") or "").lower(),
        "cpu_arch": str(cpu.get("arch") or "").lower(),
        "cpu_physical_cores": int(cpu.get("physical_cores") or 0),
        "ram_total_mib": int(ram.get("total_mib") or 0),
        "gpus": gpu_sig,
        "backend": _reg.normalize_backend(backend) or "auto",
        "engine_version": str(engine_version or "").strip(),
        "model_id": _reg.normalize_model_key(model_id),
        "quant_id": str(quant_id or "").strip().lower(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _pick_cpu_threads(physical_cores: int, logical_cores: int, backend: str) -> int:
    phys = max(1, int(physical_cores or 0))
    if phys <= 1 and logical_cores > 1:
        phys = max(1, int(logical_cores) // 2)
    if backend == "cpu":
        return phys
    # Leave 1 core for GPU driver / HTTP server when host has >= 6 physical cores.
    if phys >= 6:
        return phys - 1
    return phys


def _detect_homogeneous_tp(gpus: Sequence[Mapping[str, Any]], model_id: str, backend: str, quant_id: str) -> int:
    if backend in ("cpu", "sycl") or len(gpus) < 2:
        return 1
    if model_id == "ik2":
        # Inkling 2 Mini has no live intra-layer TP executor (pipeline/single only).
        return 1
    if model_id == "ds4" and "exl3" not in str(quant_id or "").lower():
        # V1 DS4 GGUF experts use 256-value blocks (n_ff=2304 -> 9 blocks); default TP=1 unless uneven TP opted in.
        return 1
    first = gpus[0]
    first_vram = _gpu_vram_mib(first)
    first_arch = str(first.get("arch") or "").lower()
    equal = 0
    for g in gpus:
        v = _gpu_vram_mib(g)
        a = str(g.get("arch") or "").lower()
        if a == first_arch and first_vram > 0 and abs(v - first_vram) * 10 <= first_vram:
            equal += 1
    if equal >= 4:
        return 4
    if equal >= 2:
        return 2
    return 1


def derive_quick_host_calibration(
    probe_doc: Mapping[str, Any],
    *,
    model_id: str,
    quant_id: str = "",
    backend: str = "auto",
    plan_doc: Optional[Mapping[str, Any]] = None,
    context_tokens: Optional[int] = None,
    engine_version: str = "",
) -> Dict[str, Any]:
    """Compute a fast, deterministic first-launch host calibration record from probe + plan data."""
    mid = _reg.normalize_model_key(model_id)
    cpu = probe_doc.get("cpu") if isinstance(probe_doc.get("cpu"), Mapping) else {}
    ram = probe_doc.get("ram") if isinstance(probe_doc.get("ram"), Mapping) else {}
    gpus_all = [g for g in (probe_doc.get("gpus") or ()) if isinstance(g, Mapping)]

    be = _reg.normalize_backend(backend) or "auto"
    if be == "auto":
        if gpus_all:
            be = _reg.normalize_backend(str(gpus_all[0].get("backend") or "cuda")) or "cuda"
        else:
            be = "cpu"

    matching_gpus = [
        g for g in gpus_all
        if be == "cpu" or (_reg.normalize_backend(str(g.get("backend") or "")) or be) == be
    ]
    if be == "cpu":
        matching_gpus = []

    total_vram_gb = sum(max(0.0, float(_gpu_vram_mib(g)) / 1024.0) for g in matching_gpus)
    min_vram_gb = (
        min(max(0.0, float(_gpu_vram_mib(g)) / 1024.0) for g in matching_gpus)
        if matching_gpus
        else 0.0
    )
    ram_gb = max(0.0, float(ram.get("total_mib") or 0) / 1024.0)
    integrated = any(bool(g.get("integrated", False)) for g in matching_gpus)

    defaults = _reg.resolve_model_defaults(
        mid,
        quant_id=quant_id,
        backend=be,
        context_tokens=context_tokens,
        vram_gb=(total_vram_gb if matching_gpus else None),
        ram_gb=(ram_gb if ram_gb > 0 else None),
        n_gpus=max(1, len(matching_gpus)),
    )

    phys_cores = int(cpu.get("physical_cores") or os.cpu_count() or 4)
    log_cores = int(cpu.get("logical_cores") or phys_cores)
    cpu_threads = _pick_cpu_threads(phys_cores, log_cores, be)
    tp_degree = _detect_homogeneous_tp(matching_gpus, mid, be, quant_id)

    # CPU-lane vs PCIe-DMA split policy matching runtime_policy.h compute_cpu_vs_pcie_split.
    if be == "cpu" or integrated:
        pcie_split_mode = "cpu_only"
    elif be == "sycl":
        pcie_split_mode = "dma_stage"
    else:
        pcie_split_mode = "auto_measured"

    # Prefill chunk: 512 on CPU or tight-VRAM offload (< 10 GiB single card with RAM spill), else 2048.
    offload_ram = bool(
        isinstance(plan_doc, Mapping) and int(plan_doc.get("overflow_experts_mib") or 0) > 0
    )
    if be == "cpu":
        prefill_chunk = 512
    elif min_vram_gb > 0.0 and min_vram_gb < 10.0 and offload_ram:
        prefill_chunk = 512
    else:
        prefill_chunk = 2048

    key = compute_host_calibration_key(
        probe_doc,
        model_id=mid,
        quant_id=quant_id,
        backend=be,
        engine_version=engine_version,
    )
    return {
        "schema": CALIBRATION_SCHEMA_VERSION,
        "key": key,
        "date": _utc_date_iso(),
        "model_id": mid,
        "quant_id": str(quant_id or ""),
        "backend": be,
        "engine_version": str(engine_version or ""),
        "settings": {
            "tp": tp_degree,
            "cpu_threads": cpu_threads,
            "prefill_chunk": prefill_chunk,
            "pcie_split_mode": pcie_split_mode,
            "kv": defaults["kv"],
            "kv_effective": defaults["kv_effective"],
            "ctx_max": defaults["ctx_default"],
            "drafting": defaults["drafting"],
        },
        "defaults": {
            "sampling": defaults["sampling"],
            "reasoning_effort": defaults["reasoning_effort"],
            "thinking_budget": defaults["thinking_budget"],
            "ablate_default": defaults["ablate_default"],
        },
    }


def load_calibration_store(data_dir: Path | str) -> Dict[str, Any]:
    """Read ``<data_dir>/calibration/calibration.json`` safely; returns empty store if absent/corrupt."""
    path = calibration_store_path(data_dir)
    if _is_reparse_or_link_path(path) or not path.is_file():
        return {"schema": CALIBRATION_SCHEMA_VERSION, "entries": {}}
    try:
        raw = strict_json_loads(path.read_bytes())
    except (OSError, ValueError):
        return {"schema": CALIBRATION_SCHEMA_VERSION, "entries": {}}
    if not isinstance(raw, dict):
        return {"schema": CALIBRATION_SCHEMA_VERSION, "entries": {}}
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return {"schema": CALIBRATION_SCHEMA_VERSION, "entries": {}}
    return {"schema": CALIBRATION_SCHEMA_VERSION, "entries": dict(entries)}


def save_calibration_entry(
    data_dir: Path | str,
    entry: Mapping[str, Any],
) -> Path:
    """Atomically persist one calibrated host record into ``calibration.json``."""
    key = str(entry.get("key") or "").strip()
    if not key:
        raise ValueError("calibration entry requires a non-empty 'key'")
    path = calibration_store_path(data_dir)
    if _is_reparse_or_link_path(path.parent) or _is_reparse_or_link_path(path):
        raise OSError(f"refusing symlinked calibration path: {path}")
    store = load_calibration_store(data_dir)
    store["entries"][key] = copy.deepcopy(dict(entry))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, store)
    return path


def lookup_calibration_entry(
    data_dir: Path | str,
    probe_doc: Mapping[str, Any],
    *,
    model_id: str,
    quant_id: str = "",
    backend: str = "auto",
    engine_version: str = "",
) -> Optional[Dict[str, Any]]:
    """Return the fresh calibration entry matching this exact host+model+backend+engine, or None."""
    key = compute_host_calibration_key(
        probe_doc,
        model_id=model_id,
        quant_id=quant_id,
        backend=backend,
        engine_version=engine_version,
    )
    store = load_calibration_store(data_dir)
    rec = store["entries"].get(key)
    return copy.deepcopy(rec) if isinstance(rec, dict) else None


def apply_calibration_to_config(
    cfg_doc: Mapping[str, Any],
    cal_entry: Mapping[str, Any],
) -> Dict[str, Any]:
    """Return a copy of ``cfg_doc`` with non-overridden calibrated host defaults applied."""
    out = copy.deepcopy(dict(cfg_doc))
    settings = dict(out.get("settings") or {})
    server = dict(out.get("server") or {})
    env = dict(out.get("env") or {})
    user_ov = set(str(k) for k in (out.get("user_overrides") or ()))

    def _overridden(key: str) -> bool:
        return key in user_ov or f"settings.{key}" in user_ov or f"server.{key}" in user_ov

    cal_s = cal_entry.get("settings") if isinstance(cal_entry.get("settings"), Mapping) else {}
    cal_d = cal_entry.get("defaults") if isinstance(cal_entry.get("defaults"), Mapping) else {}

    for key in ("kv", "drafting", "cpu_threads", "prefill_chunk", "ctx_max"):
        if key in cal_s and cal_s[key] is not None and not _overridden(key) and key not in settings:
            settings[key] = cal_s[key]

    if "ablate_default" in cal_d and not _overridden("ablate_default") and "ablate_default" not in settings:
        settings["ablate_default"] = str(cal_d["ablate_default"])

    sampling = cal_d.get("sampling") if isinstance(cal_d.get("sampling"), Mapping) else {}
    for sk in ("temperature", "top_p", "top_k", "min_p"):
        if sk in sampling and sampling[sk] is not None and not _overridden(sk) and sk not in settings:
            settings[sk] = sampling[sk]

    if "reasoning_effort" in cal_d and not _overridden("reasoning_effort") and "reasoning_effort" not in settings:
        settings["reasoning_effort"] = str(cal_d["reasoning_effort"])

    if "thinking_budget" in cal_d and not _overridden("thinking_budget") and "thinking_budget" not in server:
        server["thinking_budget"] = int(cal_d["thinking_budget"])

    tp_val = cal_s.get("tp")
    if isinstance(tp_val, int) and tp_val >= 2 and "MAYA_MULTI_GPU_MODE" not in env:
        env["MAYA_MULTI_GPU_MODE"] = "tp"

    out["settings"] = settings
    if server:
        out["server"] = server
    if env:
        out["env"] = env
    return out


__all__ = [
    "CALIBRATION_FILENAME",
    "CALIBRATION_SCHEMA_VERSION",
    "apply_calibration_to_config",
    "calibration_store_path",
    "compute_host_calibration_key",
    "derive_quick_host_calibration",
    "load_calibration_store",
    "lookup_calibration_entry",
    "save_calibration_entry",
]
