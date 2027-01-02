# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""First-run bootstrap orchestrator for online, offline, repair, and rollback setup.

Shared between the Maya dark-violet Tkinter GUI (``maya_app/install/gui.py``)
and the headless CLI fallback (``maya launch --headless`` or environments
without a graphical display).
"""

from __future__ import annotations

import copy
import os
import platform as _platform
import shutil
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..paths import MayaPaths, append_utf8_log, resolve_paths
from .catalog import (
    CATALOG,
    ModelCatalogEntry,
    RetiredModelError,
    canonicalize_quant_id,
    check_retired_model,
    classify_hardware_fit,
    list_catalog_models,
    resolve_approved_revisions,
    resolve_catalog_model,
    resolve_quant_option,
)
from .crypto import PublicKeyInput
from .downloader import DownloadCancelController, DownloadCancelledError, DownloadConfig, fetch_json
from .local_gguf import detect_quant, is_gguf
from .manager import (
    ABSENT,
    BundleInstallResult,
    InstallError,
    InstallManager,
    ReleaseSetResult,
    RollbackError,
    atomic_write_json,
    create_official_install_manager,
    bind_probed_devices,
)
from .release_index import (
    CORE_BUILD_MODE_BUILTIN,
    CORE_BUILD_MODE_MODULAR,
    IN_SCOPE_MODELS,
    available_model_families,
    current_platform_id,
    extract_core_build_mode,
)
from .repo_identity import (
    CANONICAL_REPO_SLUG,
    OFFICIAL_RELEASES_API_URL,
    REPO_ID_API_URL,
    get_trusted_public_keys,
    make_official_redirect_validator,
    validate_official_url,
    verify_official_release_payload,
    verify_official_repo_payload,
)

ProgressHook = Callable[[str, float, str], None]  # (stage, fraction_0_to_1, detail_message)


@dataclass(frozen=True)
class SystemPreflight:
    """Host hardware and storage preflight report."""

    platform_id: str
    os_name: str
    arch: str
    cpu_count: int
    ram_gb: float
    free_disk_gb: float
    data_dir: Path
    writable: bool
    warnings: Tuple[str, ...] = ()
    vram_gb: float = 0.0
    vram_detected: bool = False


DEFAULT_OFFICIAL_RELEASE_SOURCE = OFFICIAL_RELEASES_API_URL


def resolve_effective_hardware_inputs(
    opts: "BootstrapOptions",
    pf: SystemPreflight,
    *,
    saved_config: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve consistent VRAM/RAM/CPU-only inputs, distinguishing unavailable VRAM from confirmed CPU-only (L4)."""
    req_backend = str(opts.backend or "").strip().lower()
    saved_backend = (
        str(saved_config.get("backend") or "").strip().lower()
        if isinstance(saved_config, Mapping)
        else ""
    )
    cpu_only = bool(
        opts.allow_cpu
        or req_backend == "cpu"
        or (not req_backend and saved_backend == "cpu")
    )
    if opts.vram_gb is not None:
        vram_gb: Optional[float] = max(0.0, float(opts.vram_gb))
        vram_known = True
    elif cpu_only:
        vram_gb = 0.0
        vram_known = True
    elif pf.vram_detected or float(pf.vram_gb) > 0.0:
        vram_gb = max(0.0, float(pf.vram_gb))
        vram_known = True
    else:
        vram_gb = None
        vram_known = False
    return {
        "vram_gb": vram_gb,
        "vram_known": vram_known,
        "cpu_only": cpu_only,
        "ram_gb": float(pf.ram_gb),
    }


def estimate_model_requirements(
    entry: ModelCatalogEntry,
    *,
    quant_id: Optional[str] = None,
    saved_quant_id: Optional[str] = None,
    context_tokens: Optional[int] = None,
    include_draft: bool = True,
    include_vision: bool = True,
    vram_gb: Optional[float] = 0.0,
    vram_known: Optional[bool] = None,
    cpu_only: bool = False,
    ram_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute real disk and memory requirements using the unified ``classify_hardware_fit`` helper (L4)."""
    chosen = resolve_quant_option(entry, quant_id, saved_quant_id=saved_quant_id)
    if chosen is None:
        return {
            "weights_gb": 0.0,
            "drafter_gb": 0.0,
            "vision_gb": 0.0,
            "kv_context_gb": 0.0,
            "required_disk_gb": 0.5,
            "required_memory_gb": 16.0,
            "total_gb": 16.0,
            "vision_included": False,
            "vision_note": "",
            "fit": "cpu_ram",
            "fits": True,
        }
    fit_info = classify_hardware_fit(
        entry,
        chosen,
        vram_gb=(float(vram_gb) if vram_gb is not None else None),
        ram_gb=(float(ram_gb) if ram_gb is not None else 0.0),
        context_tokens=context_tokens,
        include_drafter=include_draft,
        include_vision=include_vision,
        vram_known=vram_known,
        cpu_only=cpu_only,
    )
    est = fit_info["estimate"]
    weights_gb = float(est["weights_gb"])
    drafter_gb = float(est["drafter_gb"])
    vision_gb = float(est["vision_gb"])
    kv_gb = float(est["kv_gb"])
    # Disk: weights + draft + vision + 15% download/staging/rollback headroom (minimum 1.0 GB).
    payload_gb = weights_gb + drafter_gb + vision_gb
    required_disk_gb = round(max(1.0, payload_gb * 1.15 + 0.5), 2)
    return {
        "weights_gb": round(weights_gb, 2),
        "drafter_gb": round(drafter_gb, 2),
        "vision_gb": round(vision_gb, 2),
        "kv_context_gb": kv_gb,
        "required_disk_gb": required_disk_gb,
        "required_memory_gb": float(est["total_gb"]),
        "total_gb": float(est["total_gb"]),
        "total_without_vision_gb": float(est["total_without_vision_gb"]),
        "vision_included": bool(fit_info["vision_included"]),
        "vision_note": str(fit_info["vision_note"]),
        "context_tokens": int(fit_info["context_tokens"]),
        "quant_id": str(fit_info["quant_id"]),
        "vram_known": bool(fit_info["vram_known"]),
        "vram_status": str(fit_info["vram_status"]),
        "cpu_only": bool(fit_info["cpu_only"]),
        "fit": str(fit_info["fit"]),
        "fits": bool(fit_info["fits"]),
        "estimate": dict(est),
    }


class _ConfirmedSelectionChangedError(InstallError):
    """Raised when a wizard-confirmed saved configuration changed before worker staging."""


@dataclass(frozen=True)
class BootstrapOptions:
    """Configuration for a first-run, offline, repair, or rollback bootstrap run."""

    data_dir: Optional[Path] = None
    paths: Optional[MayaPaths] = None
    index_url: Optional[str] = None
    from_bundle: Optional[Path] = None
    model_dir: Optional[Path] = None
    model_id: Optional[str] = None
    quant_id: Optional[str] = None
    packs: Optional[Tuple[str, ...]] = None
    modules: Optional[Tuple[str, ...]] = None
    version: Optional[str] = None
    public_key: Optional[PublicKeyInput] = None
    expected_repo: Optional[str] = CANONICAL_REPO_SLUG
    production: bool = True
    allow_loopback_urls: bool = False
    probe_binary: bool = True
    min_free_disk_gb: float = 0.25
    approved_revisions: Optional[Mapping[str, Sequence[str]]] = None
    discover_official_if_unset: bool = False
    repo_api_url: str = REPO_ID_API_URL
    releases_api_url: str = OFFICIAL_RELEASES_API_URL
    dry_run: bool = False
    require_model_selection: Optional[bool] = None
    backend: Optional[str] = None
    allow_cpu: bool = False
    vram_gb: Optional[float] = None
    context_tokens: Optional[int] = None
    include_vision: Optional[bool] = None
    download_weights: bool = False
    include_drafter: Optional[bool] = None
    confirmed_saved_config: Optional[Tuple[str, str, Optional[str]]] = None
    saved_cpu_consent_scope: Optional[Tuple[str, str]] = None
    defer_selection_until_loaded: bool = False
    gpus: Optional[Tuple[int, ...]] = None
    model_settings: Mapping[str, Any] = field(default_factory=dict)
    tokenizer_path: Optional[Path] = None


@dataclass(frozen=True)
class BootstrapResult:
    """Structured outcome of a bootstrap operation."""

    ok: bool
    mode: str
    data_dir: Path
    active_version: Optional[str] = None
    core_binary: Optional[Path] = None
    packs: Tuple[str, ...] = ()
    modules: Tuple[str, ...] = ()
    imported_model: Optional[Dict[str, Any]] = None
    selected_model_id: Optional[str] = None
    managed_config_path: Optional[Path] = None
    cancelled: bool = False
    error: str = ""
    recovery_hint: str = ""
    builtin_models: Tuple[str, ...] = ()
    core_build_mode: str = CORE_BUILD_MODE_MODULAR
    pending_selection: Optional[Mapping[str, Any]] = field(default=None, repr=False)


def _detect_ram_gb() -> float:
    try:
        if os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemStatus()
            ms.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return round(ms.ullTotalPhys / (1024 ** 3), 1)
        elif hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024 ** 3), 1)
    except Exception:
        pass
    return 16.0


def _detect_vram_gb() -> float:
    """Lightweight non-invasive GPU VRAM detection (sysfs on Linux, 0.0 fallback; zero GPU init, L4)."""
    try:
        if os.name == "posix":
            drm_root = Path("/sys/class/drm")
            if drm_root.is_dir():
                total_bytes = 0
                for vram_file in sorted(drm_root.glob("card*/device/mem_info_vram_total")):
                    try:
                        val = int(vram_file.read_text(encoding="ascii").strip())
                        if val > 0:
                            total_bytes += val
                    except (OSError, ValueError):
                        continue
                if total_bytes > 0:
                    return round(total_bytes / (1024 ** 3), 1)
    except Exception:
        pass
    return 0.0


def run_preflight(paths: MayaPaths, *, min_free_disk_gb: float = 0.25) -> SystemPreflight:
    """Inspect host platform, RAM, GPU VRAM, writability, and free disk space."""
    warnings: List[str] = []
    writable = True
    try:
        paths.ensure_dirs()
        probe = paths.data_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        writable = False
        warnings.append(f"Install folder is not writable ({paths.data_dir}): {exc}")

    free_gb = 0.0
    try:
        usage_target = paths.data_dir if paths.data_dir.exists() else paths.data_dir.parent
        usage = shutil.disk_usage(usage_target)
        free_gb = round(usage.free / (1024 ** 3), 2)
        if free_gb < min_free_disk_gb:
            warnings.append(
                f"Low disk space in {paths.data_dir}: {free_gb:.2f} GB free (need at least {min_free_disk_gb:.2f} GB)"
            )
    except OSError as exc:
        warnings.append(f"Could not inspect disk space: {exc}")

    detected_vram = _detect_vram_gb()
    return SystemPreflight(
        platform_id=current_platform_id(),
        os_name=_platform.system(),
        arch=_platform.machine(),
        cpu_count=os.cpu_count() or 1,
        ram_gb=_detect_ram_gb(),
        free_disk_gb=free_gb,
        data_dir=paths.data_dir,
        writable=writable,
        warnings=tuple(warnings),
        vram_gb=detected_vram,
        vram_detected=(detected_vram > 0.0),
    )


class ProgressMessage(str):
    """String-compatible structured progress payload carrying a locale key and literal values (L3)."""

    key: str
    params: Dict[str, Any]

    def __new__(
        cls,
        fallback: str,
        *,
        key: str,
        params: Optional[Mapping[str, Any]] = None,
    ) -> "ProgressMessage":
        obj = super().__new__(cls, fallback)
        obj.key = str(key)
        obj.params = dict(params or {})
        return obj

    def localize(self, translator: Optional[Any]) -> str:
        if translator is None or not self.key:
            return str(self)
        rendered = translator.t(self.key, **self.params)
        return rendered if rendered != self.key else str(self)


def format_progress_message(translator: Optional[Any], msg: Any) -> str:
    """Translate a structured ``ProgressMessage`` while keeping plain strings/diagnostics literal (L3)."""
    if isinstance(msg, ProgressMessage):
        return msg.localize(translator)
    return str(msg or "")


def _emit(
    cb: Optional[ProgressHook],
    stage: str,
    frac: float,
    msg: str,
    *,
    key: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> None:
    if cb is not None:
        payload: str = ProgressMessage(msg, key=key or "", params=params) if key or params else msg
        try:
            cb(stage, max(0.0, min(1.0, float(frac))), payload)
        except Exception:
            pass


class BootstrapRunner:
    """Executes online install, offline bundle install, model import, repair, and rollback."""

    def __init__(
        self,
        paths: Optional[MayaPaths] = None,
        *,
        cancel_controller: Optional[DownloadCancelController] = None,
    ) -> None:
        self.paths = paths or resolve_paths()
        self.cancel_controller = cancel_controller or DownloadCancelController()

    def cancel(self) -> int:
        """Cancel an in-flight bootstrap download/probe cleanly."""
        return self.cancel_controller.cancel(wait=False)

    def _build_manager(self, opts: BootstrapOptions, *, purpose: str = "asset") -> InstallManager:
        return create_official_install_manager(
            self.paths.data_dir,
            public_key=opts.public_key,
            expected_repo=opts.expected_repo,
            production=opts.production,
            expected_platform=current_platform_id() if opts.production else None,
            allow_loopback_urls=opts.allow_loopback_urls,
            cancel_controller=self.cancel_controller,
            purpose=purpose,
            repo_api_url=opts.repo_api_url,
            require_repo_discovery=(opts.production and not opts.allow_loopback_urls),
        )

    def discover_official_index_url(
        self,
        opts: BootstrapOptions,
        *,
        opener: Optional[Any] = None,
        platform_id: Optional[str] = None,
    ) -> str:
        """Discover the platform's signed index after verifying the official repository."""
        api_mgr = self._build_manager(opts, purpose="api")
        repo_payload, _ = fetch_json(
            opts.repo_api_url,
            config=api_mgr.download_config,
            opener=opener,
            controller=self.cancel_controller,
        )
        verify_official_repo_payload(repo_payload)
        rel_payload, _ = fetch_json(
            opts.releases_api_url,
            config=api_mgr.download_config,
            opener=opener,
            controller=self.cancel_controller,
        )
        rel_info = verify_official_release_payload(
            rel_payload,
            repo_payload=repo_payload,
            allow_loopback_urls=opts.allow_loopback_urls,
            platform_id=current_platform_id() if platform_id is None else platform_id,
        )
        return str(rel_info["index_asset_url"])

    @staticmethod
    def _filename_matches_exact_quant(
        path_or_rel: str,
        quant_id: str,
        *,
        selected_entry: Optional[ModelCatalogEntry] = None,
    ) -> bool:
        """Match quant ID strictly as the exact trailing quant/variant token suffix of the basename (A22 / L4).

        NEVER uses a finite exclusion list or matches prefix substrings (e.g. ``Maya-S``
        never matches ``Maya-S-12GB.gguf``, ``Maya-S-8GB.gguf``, or ``Maya-Small.gguf``).
        When ``selected_entry`` is supplied, also recognises that quant's exact declared
        ``approved_shard_digests`` basenames and exact ``<quant_id>-<quant_type>`` trailing tokens
        (e.g. ``Mistral-5-Nano-Maya-XS-IQ2_XXS.gguf`` for NemoChonk ``Maya-XS``).
        """
        import re as _re

        q_clean = str(quant_id or "").strip().lower()
        if not q_clean:
            return False
        # Saved configurations can point at renamed files or cache links.
        weight = Path(path_or_rel)
        if selected_entry and weight.is_absolute() and is_gguf(weight):
            detected = detect_quant(weight, selected_entry.model_id)
            if detected:
                if detected.lower() == q_clean:
                    return True
                catalog_qids = {q.quant_id.lower() for q in selected_entry.quants}
                if q_clean in catalog_qids:
                    return False
        name = Path(str(path_or_rel).replace("\\", "/")).name.lower()
        if q_clean == "fitq" and name.endswith((".fitq", ".fitq.bin")):
            return True
        stem = name
        for ext in (".gguf_file", ".gguf", ".fitq.bin", ".fitq", ".safetensors"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        # Strip trailing shard suffix -00001-of-00002 before matching exact trailing quant tokens.
        stem = _re.sub(r"-\d{5}-of-\d{5}$", "", stem)
        q_tokens = [tok for tok in _re.split(r"[^a-z0-9]+", q_clean) if tok]
        s_tokens = [tok for tok in _re.split(r"[^a-z0-9]+", stem) if tok]
        if not q_tokens or len(q_tokens) > len(s_tokens):
            return False
        # Require exact trailing token match (no extra unrecognised modifier suffix after the quant tag!).
        if s_tokens[-len(q_tokens) :] == q_tokens:
            return True
        if selected_entry is not None:
            for q_opt in selected_entry.quants:
                if q_opt.quant_id.lower() != q_clean:
                    continue
                for approved_rel in q_opt.approved_shard_digests.keys():
                    if Path(str(approved_rel).replace("\\", "/")).name.lower() == name:
                        return True
                if q_opt.quant_type:
                    qt_tokens = [tok for tok in _re.split(r"[^a-z0-9]+", q_opt.quant_type.strip().lower()) if tok]
                    combined = q_tokens + qt_tokens
                    if qt_tokens and len(combined) <= len(s_tokens) and s_tokens[-len(combined) :] == combined:
                        return True
        return False

    @classmethod
    def _select_weight_path_for_quant(
        cls,
        imported: Mapping[str, Any],
        *,
        quant_id: Optional[str] = None,
        selected_entry: Optional[ModelCatalogEntry] = None,
    ) -> str:
        """Select exact unambiguous weight file from an imported folder using token-boundary quant matching (A22)."""
        root_p = Path(str(imported.get("path") or ""))
        candidates: List[str] = []
        for key in ("gguf_files", "fitq_files", "safetensors_files"):
            files = imported.get(key)
            if isinstance(files, list):
                for item in files:
                    if isinstance(item, Mapping):
                        rel = str(item.get("path") or "").strip()
                        # For sharded sets, keep shard 1 (or non-sharded files) as primary entry.
                        s_idx = item.get("shard_index")
                        if rel and (s_idx is None or int(s_idx) == 1):
                            candidates.append(rel)

        q_clean = str(quant_id or "").strip().lower()
        if q_clean:
            if selected_entry is not None:
                valid_qids = {q.quant_id.lower() for q in selected_entry.quants}
                if valid_qids and q_clean not in valid_qids:
                    raise InstallError(
                        f"requested quantisation {quant_id!r} is not supported for {selected_entry.model_id!r} "
                        f"(supported: {', '.join(q.quant_id for q in selected_entry.quants)})"
                    )
            detected = {r["path"]: r["quant_id"].lower() for r in imported.get("gguf_files", ())
                        if r.get("quant_id")}
            exact_matches = [
                rel
                for rel in candidates
                if (detected[rel] == q_clean if rel in detected else
                    cls._filename_matches_exact_quant(rel, q_clean, selected_entry=selected_entry))
            ]
            if len(exact_matches) == 1:
                return str(root_p / exact_matches[0])
            if len(exact_matches) > 1:
                raise InstallError(
                    f"ambiguous model folder: multiple weight files match quantisation {quant_id!r} ({', '.join(exact_matches[:5])})"
                )
            # Fail closed when an explicit quant_id was requested and NO candidate matches it exactly.
            raise InstallError(
                f"imported model folder contains no weight file matching exact quantisation {quant_id!r}"
            )

        ptr = imported.get("gguf_file_pointer")
        if isinstance(ptr, str) and ptr:
            cand = (root_p / ptr) if not Path(ptr).is_absolute() else Path(ptr)
            if cand.is_file():
                return str(cand)
        if len(candidates) == 1:
            return str(root_p / candidates[0])
        if candidates:
            return str(root_p / candidates[0])
        return ""

    @classmethod
    def _load_existing_config_once_full(
        cls,
        cfg_file: Path,
        selected_entry: Optional[ModelCatalogEntry],
        *,
        quant_id: Optional[str] = None,
    ) -> Optional[Tuple[Dict[str, Any], str, Dict[str, Any]]]:
        """Read reused config bytes ONCE, parse/validate, hash those exact bytes, and preserve raw top-level MCP sections (A07 / A22 / R6-4)."""
        if not cfg_file.is_file() or cfg_file.is_symlink():
            return None
        from .. import config_store as _cs, registry as _reg
        from .crypto import sha256_bytes

        try:
            raw_bytes = cfg_file.read_bytes()
            cfg_sha = sha256_bytes(raw_bytes)
            res = _cs.read_config_bytes(raw_bytes, strict_scope=True)
            preserved_mcp = _cs.extract_raw_mcp_top_sections(raw_bytes)
        except Exception:
            return None
        cfg = res.config
        if selected_entry is not None and str(cfg.get("model_id") or "") != selected_entry.model_id:
            return None
        mp_str = str(cfg.get("model_path") or "").strip()
        if not mp_str:
            return None
        mp = Path(mp_str)
        if (mp.is_symlink() and not is_gguf(mp)) or not mp.is_file() or mp.stat().st_size <= 0:
            return None
        cfg_q = str(cfg.get("quant") or "").strip().lower()
        if quant_id:
            q_want = quant_id.strip().lower()
            # A22: Require BOTH stored quant (when present) AND filename quant agreement!
            if cfg_q and cfg_q != q_want:
                return None
            if not cls._filename_matches_exact_quant(str(mp), q_want, selected_entry=selected_entry):
                return None
        elif cfg_q:
            # A22: Stored quant must not contradict the weight filename!
            if not cls._filename_matches_exact_quant(str(mp), cfg_q, selected_entry=selected_entry):
                return None
        if mp.suffix.lower() in (".gguf", ".gguf_file"):
            hdr = _reg.inspect_gguf_header_metadata(mp)
            if not hdr:
                return None
            try:
                _reg.validate_model_variant(
                    model_id=str(cfg.get("model_id") or ""),
                    metadata=hdr,
                    file_path=mp,
                    require_positive_evidence=True,
                )
            except Exception:
                return None
        return dict(cfg), cfg_sha, preserved_mcp

    @classmethod
    def _load_existing_config_once(
        cls,
        cfg_file: Path,
        selected_entry: Optional[ModelCatalogEntry],
        *,
        quant_id: Optional[str] = None,
    ) -> Optional[Tuple[Dict[str, Any], str]]:
        """Read reused config bytes ONCE, parse/validate AND hash those exact bytes (A07 / A22 / P0-08)."""
        loaded = cls._load_existing_config_once_full(cfg_file, selected_entry, quant_id=quant_id)
        if loaded is None:
            return None
        return loaded[0], loaded[1]

    @classmethod
    def _is_existing_config_usable(
        cls,
        cfg_file: Path,
        selected_entry: Optional[ModelCatalogEntry],
        *,
        quant_id: Optional[str] = None,
    ) -> bool:
        """Verify an existing managed config is readable, valid in-scope, matches exact quant_id, and points to a runnable file (A07 / A22 / P0-08)."""
        return cls._load_existing_config_once(cfg_file, selected_entry, quant_id=quant_id) is not None

    @classmethod
    def _resolve_saved_quant_id(
        cls,
        selected_entry: Optional[ModelCatalogEntry],
        saved_cfg: Optional[Mapping[str, Any]],
    ) -> Optional[str]:
        """Resolve the canonical quantisation ID from a validated saved model config (L4)."""
        if selected_entry is None or not isinstance(saved_cfg, Mapping):
            return None
        raw_q = str(saved_cfg.get("quant") or "").strip()
        if raw_q:
            qlow = raw_q.lower()
            for q in selected_entry.quants:
                if q.quant_id.lower() == qlow:
                    return q.quant_id
        mp_str = str(saved_cfg.get("model_path") or "").strip()
        if mp_str:
            fname = Path(mp_str).name
            matched = [
                q.quant_id
                for q in selected_entry.quants
                if cls._filename_matches_exact_quant(fname, q.quant_id, selected_entry=selected_entry)
            ]
            if len(matched) == 1:
                return matched[0]
        return None

    @staticmethod
    def _resolve_saved_context_tokens(saved_cfg: Optional[Mapping[str, Any]]) -> Optional[int]:
        """Resolve saved ``settings.ctx_max`` from a validated saved config when present (L4)."""
        if not isinstance(saved_cfg, Mapping):
            return None
        settings = saved_cfg.get("settings")
        if isinstance(settings, Mapping):
            raw_ctx = settings.get("ctx_max")
            if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx >= 16:
                return int(raw_ctx)
        return None

    @staticmethod
    def _select_shard_group_for_model(
        imported: Mapping[str, Any],
        model_path: Path,
    ) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        """Bind ONLY the chosen model's unified shard group (including 1:1 Hy4.1 Engram partner) to the config (A29)."""
        from .manager import _QWEN4_MISSING_FINAL_SHARD_MSG, resolve_model_shard_group

        root_p = Path(str(imported.get("path") or "")).resolve()
        try:
            chosen_rel = model_path.absolute().relative_to(root_p).as_posix()
        except ValueError:
            return None, []
        mid_low = str(imported.get("id") or "").strip().lower()
        ident_fam_low = (
            str(imported.get("model_identity", {}).get("canonical_family") or "").strip().lower()
            if isinstance(imported.get("model_identity"), Mapping)
            else ""
        )
        allow_hy41 = (
            mid_low in ("hy4", "hy4-flash", "hy4.1", "hy4.1-flash", "hy41")
            or mid_low.startswith("hy41-")
            or mid_low.startswith("hy4.1-")
            or ident_fam_low == "hy4"
            or bool(imported.get("verified_revisions"))
        )
        is_qwen4 = ident_fam_low == "qwen4moe" or mid_low == "qwen4moe"
        resolved = resolve_model_shard_group(
            model_path,
            allow_hy41_engram=allow_hy41,
            strict=True,
        )
        if resolved is None:
            return None, []
        if not resolved["complete"]:
            tot = int(resolved.get("total") or 0)
            missing_idx = sorted(set(range(1, tot + 1)) - set(resolved.get("indices") or ()))
            if is_qwen4 and tot >= 2 and not resolved.get("duplicate_indices") and missing_idx == [tot]:
                raise InstallError(
                    f"selected sharded model {model_path.name!r} is missing shard {tot} of {tot}. "
                    f"{_QWEN4_MISSING_FINAL_SHARD_MSG}"
                )
            raise InstallError(
                f"selected sharded model {model_path.name!r} has an incomplete or duplicate shard group"
            )
        selected_rels: List[str] = []
        for fp in resolved["files"]:
            try:
                selected_rels.append(Path(fp).absolute().relative_to(root_p).as_posix())
            except ValueError:
                raise InstallError(f"shard file {fp} escapes model import root {root_p}")
        selected_rels = sorted(dict.fromkeys(selected_rels))
        chosen_dir = Path(chosen_rel).parent.as_posix()
        group_meta = {
            "dir": chosen_dir if chosen_dir else ".",
            "prefix": str(resolved["prefix"]),
            "total": int(resolved["total"]),
            "files": selected_rels,
        }
        return group_meta, selected_rels

    @staticmethod
    def _available_vendors_from_packs(pack_ids: Sequence[str]) -> set[str]:
        """Resolve the set of concrete GPU vendors available in a target pack set (A17)."""
        from . import release_index as _ri

        vendors: set[str] = set()
        for pid in pack_ids:
            low = str(pid or "").strip().lower()
            if not low:
                continue
            try:
                vendors.add(_ri.backend_vendor_for(low))
            except _ri.ReleaseIndexError:
                if low.startswith("cuda"):
                    vendors.add("cuda")
                elif low == "hip" or low == "hip-win" or low.startswith("hip-rocm") or low.startswith("rocm"):
                    vendors.add("hip")
                elif low == "sycl":
                    vendors.add("sycl")
                elif low == "metal":
                    vendors.add("metal")
        return vendors

    @classmethod
    def _resolve_concrete_backend_from_packs(cls, pack_ids: Sequence[str]) -> Optional[str]:
        """Without a device probe, only a single vendor is unambiguous."""
        vendors = cls._available_vendors_from_packs(pack_ids)
        if len(vendors) > 1:
            raise InstallError("multiple GPU vendors and no device probe; specify --backend or --cpu")
        return next(iter(vendors), None)

    @staticmethod
    def _backend_vendor_for_request(req_backend: str) -> str:
        """Map a vendor or versioned backend pack ID (e.g. cuda13, hip-rocm7) to its canonical vendor (L4)."""
        from . import release_index as _ri

        low = str(req_backend or "").strip().lower()
        if low in ("", "auto", "cpu"):
            return low
        try:
            return _ri.backend_vendor_for(low)
        except _ri.ReleaseIndexError:
            if low.startswith("cuda"):
                return "cuda"
            if low == "hip" or low == "hip-win" or low.startswith("hip-rocm") or low.startswith("rocm"):
                return "hip"
            if low == "sycl":
                return "sycl"
            if low == "metal":
                return "metal"
            return low

    def _stage_managed_config_payload(
        self,
        paths: MayaPaths,
        selected_entry: Optional[ModelCatalogEntry],
        imported: Optional[Dict[str, Any]],
        *,
        quant_id: Optional[str] = None,
        backend: Optional[str] = None,
        allow_cpu: bool = False,
        available_packs: Sequence[str] = (),
        enforce_pack_membership: bool = False,
        probe_devices: bool = False,
        context_tokens: Optional[int] = None,
        update_preferences: bool = False,
        confirmed_saved_config: Optional[Tuple[str, str, Optional[str]]] = None,
        saved_cpu_consent_scope: Optional[Tuple[str, str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Build private staged commit data (library_entry, config_doc, selection_doc) WITHOUT touching live disk (A07 / A13 / A17 / A29 / L4 / R5-3 / R6-7)."""
        from .. import registry as _reg
        from .crypto import canonical_json_bytes, sha256_bytes, strict_json_loads

        sel_file = paths.config_dir / "selected_model.json"
        expected_sel_sha: Any = sha256_bytes(sel_file.read_bytes()) if sel_file.is_file() else ABSENT

        # A17 / L4: Resolve ONE target pack inventory and vendor set; compare versioned pack names
        # (cuda12, cuda13, hip-win, hip-rocm<N>) against installed packs first, then map to vendor!
        available_pack_set = {str(p or "").strip().lower() for p in available_packs if str(p or "").strip()}
        available_vendors = self._available_vendors_from_packs(available_packs)
        eff_backend = str(backend or "").strip().lower()
        required_backend_pack: Optional[str] = None
        if eff_backend and eff_backend not in ("auto", "cpu"):
            req_be_vendor = self._backend_vendor_for_request(eff_backend)
            if eff_backend != req_be_vendor:
                required_backend_pack = eff_backend
        eff_gpus: Optional[List[int]] = None
        has_cli_allow_cpu = bool(allow_cpu and saved_cpu_consent_scope is None)
        if eff_backend == "cpu" and not (has_cli_allow_cpu or saved_cpu_consent_scope is not None):
            raise InstallError("CPU-only backend requires explicit opt-in (--cpu / allow_cpu=True)")

        def _resolve_gpu_backend(req_be: str, *, context_label: str) -> str:
            low = str(req_be or "").strip().lower()
            if low == "cpu":
                return "cpu"
            vendor = self._backend_vendor_for_request(low)
            if low != vendor:
                if (enforce_pack_membership or bool(available_pack_set)) and low not in available_pack_set:
                    raise InstallError(
                        f"{context_label} requests GPU backend pack {low!r}, which is unavailable in target pack set "
                        f"{list(available_packs)!r}; select a matching pack or pass --cpu to explicitly opt into CPU execution"
                    )
                return vendor
            if (enforce_pack_membership or bool(available_packs)) and vendor not in available_vendors:
                raise InstallError(
                    f"{context_label} requests GPU backend {vendor!r}, which is unavailable in target pack set "
                    f"{list(available_packs)!r} (available vendors: {sorted(available_vendors)!r}); "
                    "select a matching pack or pass --cpu to explicitly opt into CPU execution"
                )
            return vendor

        if imported is not None:
            if saved_cpu_consent_scope is not None and not has_cli_allow_cpu:
                raise _ConfirmedSelectionChangedError(
                    "saved-CPU checkbox consent cannot apply to a fresh model folder import; "
                    "confirm the folder backend or pass --cpu explicitly"
                )
            if not eff_backend or eff_backend == "auto":
                if probe_devices and available_packs:
                    eff_backend = "auto"
                elif has_cli_allow_cpu and not available_packs:
                    eff_backend = "cpu"
                else:
                    concrete_gpu = self._resolve_concrete_backend_from_packs(available_packs)
                    if concrete_gpu is not None:
                        eff_backend = concrete_gpu
                        eff_gpus = [0]
                    elif has_cli_allow_cpu:
                        eff_backend = "cpu"
                    else:
                        raise InstallError(
                            "no GPU backend pack is selected or installed; specify --backend <cuda|hip|sycl|metal> "
                            "or --pack <id>, or pass --cpu to explicitly opt into CPU execution"
                        )
            elif eff_backend != "cpu":
                eff_backend = _resolve_gpu_backend(eff_backend, context_label="new model configuration")
                eff_gpus = None if probe_devices else [0]
            verified_family = self._extract_imported_canonical_family(imported)
            eff_entry = selected_entry
            if eff_entry is None and verified_family is not None:
                eff_entry = resolve_catalog_model(verified_family)
            # R5-2: Use verified canonical_family for managed identity when --model is omitted,
            # keeping the enclosing directory label strictly for presentation/library bookkeeping.
            mid = str(
                (eff_entry.model_id if eff_entry is not None else None)
                or verified_family
                or (imported.get("id") if isinstance(imported, Mapping) and imported.get("id") else None)
                or "model"
            )
            lib_id = str(imported.get("id") or "").strip() or mid
            model_path = self._select_weight_path_for_quant(
                imported,
                quant_id=quant_id,
                selected_entry=eff_entry,
            )
            if not model_path:
                raise InstallError("imported model folder produced no usable weight file")
            mp = Path(model_path)
            if (mp.is_symlink() and not is_gguf(mp)) or not mp.is_file() or mp.stat().st_size <= 0:
                raise InstallError(f"selected model file is missing or empty: {mp}")
            # A13: Unified positive format-specific identity validation BEFORE committing.
            fmt_kind, inspected_meta = _reg.inspect_model_file_identity(mp)
            ident = dict(imported.get("model_identity") or {})
            if fmt_kind == "gguf":
                if not inspected_meta:
                    raise InstallError(f"imported GGUF file lacks readable GGUF header metadata: {mp.name}")
                _reg.validate_model_variant(
                    model_id=mid,
                    metadata=inspected_meta,
                    file_path=mp,
                    require_positive_evidence=True,
                )
                ident["format"] = "gguf"
                if inspected_meta.get("general.architecture"):
                    ident["architecture"] = str(inspected_meta["general.architecture"])
            elif fmt_kind == "fitq":
                if not inspected_meta:
                    raise InstallError(f"imported FITQ model lacks trusted format identity: {mp.name}")
                ident.update(inspected_meta)
                _reg.validate_model_variant(
                    model_id=mid,
                    metadata=ident,
                    file_path=mp,
                    require_positive_evidence=True,
                )
            elif fmt_kind == "safetensors":
                if not inspected_meta:
                    raise InstallError(f"imported safetensors/EXL3 model lacks trusted format identity: {mp.name}")
                ident.update(inspected_meta)
                _reg.validate_model_variant(
                    model_id=mid,
                    metadata=ident,
                    file_path=mp,
                    require_positive_evidence=True,
                )
            else:
                raise InstallError(f"unsupported model weight format: {mp.name}")

            cfg_file = paths.managed_configs_dir / f"{mid}.json"
            expected_cfg_sha: Any = ABSENT
            preserved_import_mcp: Dict[str, Any] = {}
            if cfg_file.is_file() and not cfg_file.is_symlink():
                from .. import config_store as _cs

                prior_cfg_bytes = cfg_file.read_bytes()
                expected_cfg_sha = sha256_bytes(prior_cfg_bytes)
                try:
                    preserved_import_mcp = _cs.extract_raw_mcp_top_sections(prior_cfg_bytes)
                except Exception:
                    preserved_import_mcp = {}

            # A07 / R5-2 / R7-1: Read library.json consistently (no 1 MiB cap, propagating read/corrupt errors),
            # re-resolve lib_id against current models so an interleaved import never gets clobbered, and
            # preserve the original ABSENT/digest expectation when the key did not change!
            mgr_lib_check = InstallManager(paths.data_dir)
            lib_doc_stage, _ = mgr_lib_check._load_library_doc(allow_missing=True)
            key_meta = (
                imported.get("_library_key_meta")
                if isinstance(imported.get("_library_key_meta"), Mapping)
                else None
            )
            orig_imported_id = str(imported.get("id") or "").strip() or mid
            orig_expected_sha = key_meta.get("expected_entry_sha") if key_meta else None
            base_lib_id = str((key_meta.get("base_id") if key_meta else "") or orig_imported_id).strip() or orig_imported_id
            exp_cat_id = (
                str(key_meta.get("explicit_catalog_id")).strip()
                if (key_meta and key_meta.get("explicit_catalog_id"))
                else None
            )
            canon_lib_fam = str(
                (key_meta.get("canonical_family") if key_meta else "")
                or verified_family
                or ident.get("canonical_family")
                or ""
            ).strip().lower()
            import_root_path = Path(str(imported["path"])).resolve()
            if lib_doc_stage is not None:
                lib_id = InstallManager._resolve_stable_library_id_from_models(
                    lib_doc_stage["models"],
                    base_id=base_lib_id,
                    explicit_catalog_id=exp_cat_id,
                    root=import_root_path,
                    canonical_family=canon_lib_fam,
                )
            else:
                lib_id = orig_imported_id

            if lib_id == orig_imported_id and orig_expected_sha is not None:
                expected_lib_entry_sha: Any = orig_expected_sha
            elif lib_doc_stage is not None and lib_id in lib_doc_stage["models"]:
                expected_lib_entry_sha = sha256_bytes(canonical_json_bytes(lib_doc_stage["models"][lib_id]))
            else:
                expected_lib_entry_sha = ABSENT

            staged_imported = dict(imported)
            staged_imported["id"] = lib_id

            # A29 / R6-2: Persist selected shard group, import_root, exact library_id, and verified revision evidence TOGETHER!
            import_root_str = str(import_root_path)
            shard_group_meta, selected_shard_rels = self._select_shard_group_for_model(imported, mp)
            from .. import registry as _reg

            v1_defs: Dict[str, Any] = {}
            try:
                v1_defs = _reg.resolve_model_defaults(
                    mid,
                    quant_id=quant_id,
                    backend=eff_backend,
                    context_tokens=context_tokens,
                )
            except Exception:
                v1_defs = {}
            eff_ctx = context_tokens or (
                int(v1_defs["ctx_default"])
                if v1_defs.get("ctx_default")
                else (eff_entry.default_context if eff_entry else 32768)
            )
            init_settings: Dict[str, Any] = {"ctx_max": eff_ctx}
            if v1_defs:
                if v1_defs.get("kv"):
                    init_settings["kv"] = str(v1_defs["kv"])
                if v1_defs.get("drafting"):
                    init_settings["drafting"] = str(v1_defs["drafting"])
                if v1_defs.get("ablate_default"):
                    init_settings["ablate_default"] = str(v1_defs["ablate_default"])
                if v1_defs.get("reasoning_effort"):
                    init_settings["reasoning_effort"] = str(v1_defs["reasoning_effort"])
                for sk, sv in (v1_defs.get("sampling") or {}).items():
                    if sv is not None:
                        init_settings[sk] = sv
            cfg_doc: Dict[str, Any] = {
                "schema": 1,
                "model_id": mid,
                "library_id": lib_id,
                "display_name": (eff_entry.display_name if eff_entry else mid),
                "model_path": model_path,
                "import_root": import_root_str,
                "backend": eff_backend,
                "format": ident.get("format") or fmt_kind or "gguf",
                "model_identity": ident,
                "quant": quant_id or "",
                "settings": init_settings,
            }
            if v1_defs and "thinking_budget" in v1_defs:
                cfg_doc["server"] = {"thinking_budget": int(v1_defs["thinking_budget"])}
            if eff_gpus is not None:
                cfg_doc["gpus"] = list(eff_gpus)
            if shard_group_meta is not None and selected_shard_rels:
                cfg_doc["shard_group"] = shard_group_meta
                cfg_doc["shards"] = [str(Path(import_root_str) / rel) for rel in selected_shard_rels]
            if imported.get("verified_revisions"):
                all_revs = dict(imported["verified_revisions"])
                try:
                    chosen_rel = mp.absolute().relative_to(Path(import_root_str)).as_posix()
                except ValueError:
                    chosen_rel = ""
                wanted_rev_keys = set(selected_shard_rels) if selected_shard_rels else ({chosen_rel} if chosen_rel else set())
                scoped_revs = {k: v for k, v in all_revs.items() if k in wanted_rev_keys}
                cfg_doc["verified_revisions"] = scoped_revs if scoped_revs else all_revs
                cfg_doc["require_verified_revisions"] = True
            for mcp_k, mcp_v in preserved_import_mcp.items():
                if mcp_k not in cfg_doc:
                    cfg_doc[mcp_k] = copy.deepcopy(mcp_v)
            sel_doc = {
                "schema": 1,
                "model_id": mid,
                "library_id": lib_id,
                "config_file": cfg_file.name,
                "quant_id": quant_id or "",
            }
            staged_payload: Dict[str, Any] = {
                "library_entry": staged_imported,
                "expected_library_entry_sha": expected_lib_entry_sha,
                "config_path": cfg_file,
                "config_doc": cfg_doc,
                "expected_config_sha": expected_cfg_sha,
                "selection_path": sel_file,
                "selection_doc": sel_doc,
                "expected_selection_sha": expected_sel_sha,
            }
            if required_backend_pack is not None:
                staged_payload["required_backend_pack"] = required_backend_pack
            return staged_payload

        if selected_entry is not None:
            existing_cfg = paths.managed_configs_dir / f"{selected_entry.model_id}.json"
            loaded_once = self._load_existing_config_once_full(existing_cfg, selected_entry, quant_id=quant_id)
            if loaded_once is None:
                if saved_cpu_consent_scope is not None and not has_cli_allow_cpu:
                    raise _ConfirmedSelectionChangedError(
                        f"saved CPU configuration for {selected_entry.model_id!r} changed or is no longer usable; "
                        "checkbox CPU consent cannot be reused"
                    )
                if confirmed_saved_config is not None:
                    raise _ConfirmedSelectionChangedError(
                        f"confirmed saved configuration for {selected_entry.model_id!r} changed or disappeared before staging; "
                        "review the refreshed estimate and confirm again"
                    )
            if loaded_once is not None:
                # A07 / R5-3 / R6-4 / R6-7: Reused config was read, validated, hashed, AND raw top-level MCP sections extracted
                # from the EXACT same bytes checked against expected_config_sha under the writer lock!
                reused_cfg, reused_cfg_sha, preserved_mcp_sections = loaded_once
                # A17: Enforce concrete GPU selection or explicit --cpu consent on reused configs
                # AND explicit backend requests (never preserving silent backend="auto" with empty GPUs!).
                reused_backend = str(reused_cfg.get("backend") or "").strip().lower()
                # R6-7: Verify saved-CPU checkbox consent digest scope on EVERY staging and retry pass!
                checkbox_cpu_allowed = False
                if saved_cpu_consent_scope is not None:
                    scope_mid, scope_sha = str(saved_cpu_consent_scope[0]), str(saved_cpu_consent_scope[1])
                    if (
                        selected_entry.model_id == scope_mid
                        and reused_cfg_sha == scope_sha
                        and reused_backend == "cpu"
                    ):
                        checkbox_cpu_allowed = True
                    elif not has_cli_allow_cpu:
                        raise _ConfirmedSelectionChangedError(
                            f"saved CPU configuration for {selected_entry.model_id!r} changed after confirmation "
                            f"(observed backend={reused_backend or 'auto'!r}); checkbox CPU consent rejected"
                        )
                # R5-3: Verify wizard-confirmed saved configuration digest and quantisation on EVERY staging and retry pass!
                if confirmed_saved_config is not None:
                    conf_mid, conf_sha, conf_quant = (
                        str(confirmed_saved_config[0]),
                        str(confirmed_saved_config[1]),
                        (str(confirmed_saved_config[2]) if confirmed_saved_config[2] else None),
                    )
                    obs_saved_quant = self._resolve_saved_quant_id(selected_entry, reused_cfg)
                    if (
                        selected_entry.model_id != conf_mid
                        or reused_cfg_sha != conf_sha
                        or (quant_id is None and conf_quant and obs_saved_quant and obs_saved_quant != conf_quant)
                    ):
                        raise _ConfirmedSelectionChangedError(
                            f"saved configuration for {selected_entry.model_id!r} changed after confirmation "
                            f"({conf_quant or 'confirmed'} -> {obs_saved_quant or 'updated'}); "
                            "review the refreshed estimate and confirm again"
                        )
                eff_allow_cpu_here = bool(has_cli_allow_cpu or checkbox_cpu_allowed)
                raw_reused_gpus = reused_cfg.get("gpus")
                has_concrete_gpus = bool(
                    (isinstance(raw_reused_gpus, list) and len(raw_reused_gpus) > 0)
                    or (isinstance(raw_reused_gpus, str) and raw_reused_gpus.strip())
                )
                target_backend = reused_backend
                target_gpus = raw_reused_gpus
                need_cfg_update = False

                if eff_backend and eff_backend != "auto":
                    if eff_backend == "cpu":
                        if not eff_allow_cpu_here:
                            raise InstallError("CPU-only backend requires explicit opt-in (--cpu / allow_cpu=True)")
                        target_backend = "cpu"
                        target_gpus = None
                    else:
                        target_backend = _resolve_gpu_backend(
                            eff_backend,
                            context_label=f"explicit backend for {existing_cfg.name!r}",
                        )
                        if not has_concrete_gpus or target_backend != reused_backend:
                            target_gpus = None if probe_devices else [0]
                    if target_backend != reused_backend or target_gpus != raw_reused_gpus:
                        need_cfg_update = True
                elif target_backend in ("", "auto"):
                    concrete_gpu = "auto" if probe_devices and available_packs else self._resolve_concrete_backend_from_packs(available_packs)
                    if concrete_gpu is not None:
                        target_backend = concrete_gpu
                        target_gpus = raw_reused_gpus if has_concrete_gpus else (None if probe_devices else [0])
                        need_cfg_update = True
                    elif eff_allow_cpu_here:
                        target_backend = "cpu"
                        target_gpus = None
                        need_cfg_update = True
                    else:
                        raise InstallError(
                            f"reused config {existing_cfg.name!r} uses backend={reused_backend or 'auto'!r} "
                            "without concrete GPU selection; specify --backend <cuda|hip|sycl|metal> or --pack <id>, "
                            "or pass --cpu to explicitly opt into CPU execution"
                        )
                elif target_backend == "cpu":
                    if not eff_allow_cpu_here:
                        raise InstallError(
                            f"reused config {existing_cfg.name!r} targets CPU without explicit --cpu opt-in"
                        )
                else:
                    # A17 / L4: Reconcile already-concrete reused GPU backend against target pack set!
                    resolved_reused_be = _resolve_gpu_backend(
                        target_backend,
                        context_label=f"reused config {existing_cfg.name!r}",
                    )
                    if resolved_reused_be != target_backend:
                        target_backend = resolved_reused_be
                        need_cfg_update = True
                    if not has_concrete_gpus:
                        target_gpus = None if probe_devices else [0]
                        need_cfg_update = True

                sel_payload = {
                    "schema": 1,
                    "model_id": selected_entry.model_id,
                    "config_file": existing_cfg.name,
                    "quant_id": quant_id or str(reused_cfg.get("quant") or ""),
                }
                if update_preferences or need_cfg_update or (
                    context_tokens and context_tokens != self._resolve_saved_context_tokens(reused_cfg)
                ):
                    updated_cfg = dict(reused_cfg)
                    if context_tokens:
                        updated_cfg["settings"] = {**updated_cfg.get("settings", {}), "ctx_max": context_tokens}
                    updated_cfg["backend"] = target_backend
                    if target_backend == "cpu" or target_gpus is None:
                        updated_cfg.pop("gpus", None)
                    else:
                        updated_cfg["gpus"] = list(target_gpus) if isinstance(target_gpus, list) else (target_gpus if target_gpus else [0])
                    # R6-4 / 1A: Round-trip user-owned top-level MCP sections from the exact bytes verified by expected_config_sha.
                    for mcp_k, mcp_v in preserved_mcp_sections.items():
                        if mcp_k not in updated_cfg:
                            updated_cfg[mcp_k] = copy.deepcopy(mcp_v)
                    res_upd: Dict[str, Any] = {
                        "config_path": existing_cfg,
                        "config_doc": updated_cfg,
                        "expected_config_sha": reused_cfg_sha,
                        "selection_path": sel_file,
                        "selection_doc": sel_payload,
                        "expected_selection_sha": expected_sel_sha,
                    }
                    if required_backend_pack is not None:
                        res_upd["required_backend_pack"] = required_backend_pack
                    return res_upd
                res_ver: Dict[str, Any] = {
                    "verify_config_path": existing_cfg,
                    "verify_devices": {"backend": target_backend, "gpus": target_gpus},
                    "expected_config_sha": reused_cfg_sha,
                    "selection_path": sel_file,
                    "selection_doc": sel_payload,
                    "expected_selection_sha": expected_sel_sha,
                }
                if required_backend_pack is not None:
                    res_ver["required_backend_pack"] = required_backend_pack
                return res_ver
        if eff_backend and eff_backend not in ("auto", "cpu"):
            vendor = _resolve_gpu_backend(eff_backend, context_label="setup")
            if probe_devices:
                return {"verify_devices": {"backend": vendor}}
        return None

    def run(
        self,
        opts: BootstrapOptions,
        *,
        progress: Optional[ProgressHook] = None,
        reset_cancel: bool = True,
    ) -> BootstrapResult:
        """Run bootstrap workflow with structured error handling, atomic selection commit, and recovery hints."""
        if reset_cancel:
            self.cancel_controller.reset()
        # Resolve paths ONCE: never double-resolve a default MayaPaths via opts.data_dir (P0-01).
        if opts.paths is not None:
            paths = opts.paths
        elif opts.data_dir is not None and opts.data_dir != self.paths.data_dir:
            paths = resolve_paths(data_dir=opts.data_dir)
        else:
            paths = self.paths
        self.paths = paths

        # R6-5: Honor cancellation already set before runner entry (e.g. between GUI validation and runner start).
        if self.cancel_controller.is_cancelled:
            append_utf8_log(paths.launch_log_file, "bootstrap cancelled before start")
            return BootstrapResult(
                ok=False,
                mode="cancelled",
                data_dir=paths.data_dir,
                cancelled=True,
                error="Installation was cancelled by the user.",
                recovery_hint="Partial downloads are preserved for resume. Click Retry to continue.",
            )

        # P0-05: Reject conflicting bundle + index inputs before changing any state.
        if opts.from_bundle is not None and opts.index_url:
            return BootstrapResult(
                ok=False,
                mode="config",
                data_dir=paths.data_dir,
                error="conflicting installation sources: supply either --from <bundle.zip> or --index <url>, not both",
                recovery_hint="Use --from for offline installs or --index for online installs.",
            )

        # Validate selected model and explicit quantisation against the strict 6-model catalog BEFORE disk/space preflight (L4).
        selected_entry: Optional[ModelCatalogEntry] = None
        if opts.model_id:
            try:
                selected_entry = resolve_catalog_model(opts.model_id)
            except RetiredModelError as exc:
                return BootstrapResult(
                    ok=False,
                    mode="catalog",
                    data_dir=paths.data_dir,
                    error=str(exc),
                    recovery_hint="Select one of the 6 supported v2.0.0 models or use Maya v1.2.48.",
                )
            except ValueError as exc:
                return BootstrapResult(
                    ok=False,
                    mode="catalog",
                    data_dir=paths.data_dir,
                    error=str(exc),
                    recovery_hint=f"Supported models: {', '.join(IN_SCOPE_MODELS)}.",
                )

        canonical_explicit_quant: Optional[str] = None
        if opts.quant_id is not None and str(opts.quant_id).strip():
            # L4: Reject standalone --quant when no applicable model or folder is selected.
            if selected_entry is None and opts.model_dir is None:
                return BootstrapResult(
                    ok=False,
                    mode="catalog",
                    data_dir=paths.data_dir,
                    error=(
                        f"explicit --quant {opts.quant_id!r} requires a compatible --model or --model-dir "
                        "(cannot apply a quantisation with no target model selected)"
                    ),
                    recovery_hint="Specify --model <id> or --model-dir <folder> alongside --quant.",
                )
            try:
                canonical_explicit_quant = canonicalize_quant_id(
                    selected_entry, opts.quant_id, local=opts.model_dir is not None and not opts.download_weights
                )
            except ValueError as exc:
                return BootstrapResult(
                    ok=False,
                    mode="catalog",
                    data_dir=paths.data_dir,
                    error=str(exc),
                    recovery_hint="Specify a supported quantisation identifier for the selected model.",
                )

        req_be_clean = str(opts.backend or "").strip().lower()
        if opts.allow_cpu and req_be_clean and req_be_clean not in ("cpu", "auto"):
            return BootstrapResult(
                ok=False,
                mode="config",
                data_dir=paths.data_dir,
                error=f"conflicting backend options: --cpu cannot be combined with --backend {opts.backend!r}",
                recovery_hint="Use either --cpu or a GPU --backend, not both.",
            )
        target_backend = "cpu" if opts.allow_cpu else opts.backend
        if (opts.allow_cpu or req_be_clean == "cpu") and opts.packs:
            return BootstrapResult(
                ok=False, mode="config", data_dir=paths.data_dir,
                error="conflicting backend options: --cpu cannot be combined with GPU packs",
            )
        target_packs = () if opts.allow_cpu else opts.packs

        # R3-06 / P0-05 / M1: Carry exact external module requests/pins separately from required model families
        # (external OR built-in) while modular production installs still stage all 6 production modules.
        effective_modules: Optional[Tuple[str, ...]] = opts.modules
        required_modules: Optional[Tuple[str, ...]] = None
        required_external_modules: Optional[Tuple[str, ...]] = None
        if effective_modules is not None and len(effective_modules) > 0:
            seen_eff_mids: set[str] = set()
            norm_ext_specs: List[str] = []
            for raw_spec in effective_modules:
                spec_s = str(raw_spec).strip()
                if not spec_s:
                    return BootstrapResult(
                        ok=False,
                        mode="config",
                        data_dir=paths.data_dir,
                        error="empty module entry in --module selection",
                        recovery_hint="Specify valid module IDs or module@version pins.",
                    )
                if "@" in spec_s:
                    sp_mid, sp_ver = [p.strip() for p in spec_s.split("@", 1)]
                    if not sp_mid or not sp_ver:
                        return BootstrapResult(
                            ok=False,
                            mode="config",
                            data_dir=paths.data_dir,
                            error=f"invalid module version pin {spec_s!r}",
                            recovery_hint="Use module@version with non-empty module ID and version.",
                        )
                    norm_spec = f"{sp_mid}@{sp_ver}"
                else:
                    sp_mid = spec_s
                    norm_spec = sp_mid
                if sp_mid in seen_eff_mids:
                    return BootstrapResult(
                        ok=False,
                        mode="config",
                        data_dir=paths.data_dir,
                        error=f"duplicate module {sp_mid!r} in explicit --module selection",
                        recovery_hint="Specify each module ID at most once.",
                    )
                seen_eff_mids.add(sp_mid)
                norm_ext_specs.append(norm_spec)
            effective_modules = tuple(norm_ext_specs)
            required_external_modules = effective_modules
        if selected_entry is not None:
            required_modules = (selected_entry.model_id,)
            if effective_modules is not None and len(effective_modules) > 0:
                mod_ids = {m.split("@", 1)[0].strip() for m in effective_modules}
                if selected_entry.model_id not in mod_ids:
                    return BootstrapResult(
                        ok=False,
                        mode="config",
                        data_dir=paths.data_dir,
                        error=(
                            f"selected model {selected_entry.model_id!r} conflicts with explicit modules "
                            f"{list(effective_modules)!r}"
                        ),
                        recovery_hint="Include the selected model in --module or omit --module.",
                    )
        if opts.production and effective_modules is not None and len(effective_modules) > 0:
            explicit_ids = {m.split("@", 1)[0].strip() for m in effective_modules}
            missing_prod = sorted(set(IN_SCOPE_MODELS) - explicit_ids)
            if missing_prod:
                return BootstrapResult(
                    ok=False,
                    mode="config",
                    data_dir=paths.data_dir,
                    error=(
                        "modular production installation requires all 6 production modules; "
                        f"explicit --module selection is missing: {', '.join(missing_prod)}"
                    ),
                    recovery_hint="Omit --module to install all 6 production modules or specify all 6 module IDs.",
                )

        # P0-08 / L4: Validate existing managed config ONCE and retain its saved quantisation/context for preflight & setup!
        need_usable_model = (
            bool(opts.require_model_selection)
            if opts.require_model_selection is not None
            else (selected_entry is not None)
        )
        existing_usable_cfg = (
            paths.managed_configs_dir / f"{selected_entry.model_id}.json"
            if selected_entry is not None
            else None
        )
        loaded_existing = (
            self._load_existing_config_once(existing_usable_cfg, selected_entry, quant_id=canonical_explicit_quant)
            if existing_usable_cfg is not None
            else None
        )
        reused_cfg_preflight: Optional[Dict[str, Any]] = loaded_existing[0] if loaded_existing is not None else None
        reused_cfg_sha_preflight: Optional[str] = loaded_existing[1] if loaded_existing is not None else None
        has_existing_usable = reused_cfg_preflight is not None
        # A confirmed local selection uses the same generation-checked transaction
        # as a local import. Explicit bundle and index installs still take priority.
        reuse_local = bool(
            opts.confirmed_saved_config and has_existing_usable and not opts.download_weights
            and opts.model_dir is None and opts.from_bundle is None and not opts.index_url
        )

        # R6-7: Enforce saved-CPU checkbox consent digest scope BEFORE preflight/staging (independent of CLI --cpu).
        if opts.saved_cpu_consent_scope is not None:
            scope_mid, scope_sha = str(opts.saved_cpu_consent_scope[0]), str(opts.saved_cpu_consent_scope[1])
            obs_pf_be = str((reused_cfg_preflight or {}).get("backend") or "").strip().lower()
            if (
                opts.model_dir is not None
                or selected_entry is None
                or selected_entry.model_id != scope_mid
                or reused_cfg_sha_preflight != scope_sha
                or obs_pf_be != "cpu"
            ):
                return BootstrapResult(
                    ok=False,
                    mode="confirm_changed",
                    data_dir=paths.data_dir,
                    error=(
                        f"saved CPU configuration for {scope_mid!r} changed after confirmation "
                        f"(observed backend={obs_pf_be or 'none'!r}); checkbox CPU consent rejected"
                    ),
                    recovery_hint="Review the updated configuration and confirm again before installing.",
                )

        # R5-3: Enforce wizard-confirmed saved configuration digest and quantisation BEFORE preflight/staging.
        if opts.confirmed_saved_config is not None and opts.model_dir is None:
            from .crypto import sha256_bytes as _sha256_b

            conf_mid, conf_sha, conf_quant = (
                str(opts.confirmed_saved_config[0]),
                str(opts.confirmed_saved_config[1]),
                (str(opts.confirmed_saved_config[2]) if opts.confirmed_saved_config[2] else None),
            )
            raw_on_disk_sha: Optional[str] = None
            if existing_usable_cfg is not None and existing_usable_cfg.is_file() and not existing_usable_cfg.is_symlink():
                try:
                    raw_on_disk_sha = _sha256_b(existing_usable_cfg.read_bytes())
                except OSError:
                    raw_on_disk_sha = None
            obs_pf_quant = (
                self._resolve_saved_quant_id(selected_entry, reused_cfg_preflight)
                if selected_entry is not None and reused_cfg_preflight is not None
                else None
            )
            if (
                selected_entry is None
                or selected_entry.model_id != conf_mid
                or raw_on_disk_sha != conf_sha
                or (canonical_explicit_quant is None and conf_quant and obs_pf_quant and obs_pf_quant != conf_quant)
            ):
                return BootstrapResult(
                    ok=False,
                    mode="confirm_changed",
                    data_dir=paths.data_dir,
                    error=(
                        f"saved configuration for {conf_mid!r} changed after confirmation "
                        f"({conf_quant or 'confirmed'} -> {obs_pf_quant or 'updated'}); "
                        "review the refreshed estimate and confirm again"
                    ),
                    recovery_hint="Confirm the updated quantisation and memory estimate before installing.",
                )

        if opts.download_weights and (not selected_entry or opts.model_dir or opts.from_bundle):
            return BootstrapResult(ok=False, mode="config", data_dir=paths.data_dir,
                                   error="Select one model and an online source to download weights.")
        if need_usable_model and opts.model_dir is None and not has_existing_usable and not opts.download_weights:
            return BootstrapResult(
                ok=False,
                mode="model_required",
                data_dir=paths.data_dir,
                error=(
                    f"no usable local model weights provided for {selected_entry.model_id if selected_entry else 'selected model'}: "
                    "pass --model-dir <folder> with verified model weights so first launch has a usable selection"
                ),
                recovery_hint="Select an existing local model folder via --model-dir or import weights before finishing setup.",
            )

        # L4: Resolve effective quantisation and context consistently (explicit override > validated saved config > catalog default).
        saved_quant_id = (
            self._resolve_saved_quant_id(selected_entry, reused_cfg_preflight)
            if opts.model_dir is None
            else None
        )
        effective_quant_id: Optional[str] = canonical_explicit_quant if canonical_explicit_quant else saved_quant_id
        effective_context_tokens: Optional[int] = (
            int(opts.context_tokens)
            if opts.context_tokens is not None
            else (self._resolve_saved_context_tokens(reused_cfg_preflight) if opts.model_dir is None else None)
        )

        required_disk_gb = float(opts.min_free_disk_gb)
        check_hw_fit = bool(selected_entry is not None and opts.model_dir is None)
        if check_hw_fit and selected_entry is not None and not opts.download_weights:
            est = estimate_model_requirements(
                selected_entry,
                quant_id=effective_quant_id,
                saved_quant_id=saved_quant_id,
                context_tokens=effective_context_tokens,
                include_vision=(True if opts.include_vision is None else bool(opts.include_vision)),
            )
            if not reuse_local:
                required_disk_gb = max(required_disk_gb, float(est["required_disk_gb"]))

        # P0-08: Strictly inspection-only dry-run (no directories created, no files written, no probes).
        if opts.dry_run:
            return BootstrapResult(
                ok=True,
                mode="dry_run",
                data_dir=paths.data_dir,
                active_version=opts.version,
                packs=tuple(opts.packs or ()),
                modules=tuple(
                    effective_modules
                    if effective_modules is not None
                    else (IN_SCOPE_MODELS if opts.production else (required_modules or ()))
                ),
            )

        _emit(
            progress,
            "preflight",
            0.05,
            "Checking system requirements, disk space, and memory...",
            key="bootstrap.checkMemory",
        )
        pf = run_preflight(paths, min_free_disk_gb=required_disk_gb)
        if not pf.writable:
            return BootstrapResult(
                ok=False,
                mode="preflight",
                data_dir=paths.data_dir,
                error=pf.warnings[0] if pf.warnings else f"Directory not writable: {paths.data_dir}",
                recovery_hint="Choose a writable user folder via --data-dir or check folder permissions.",
            )
        if pf.free_disk_gb < required_disk_gb:
            return BootstrapResult(
                ok=False,
                mode="preflight",
                data_dir=paths.data_dir,
                error=f"Insufficient disk space ({pf.free_disk_gb:.2f} GB free, need {required_disk_gb:.2f} GB).",
                recovery_hint="Free disk space or set MAYA_DATA_DIR to another drive, then click Retry.",
            )
        if check_hw_fit and selected_entry is not None:
            hw_inputs = resolve_effective_hardware_inputs(
                opts,
                pf,
                saved_config=reused_cfg_preflight,
            )
            fit_res = classify_hardware_fit(
                selected_entry,
                effective_quant_id,
                saved_quant_id=saved_quant_id,
                vram_gb=hw_inputs["vram_gb"],
                vram_known=hw_inputs["vram_known"],
                cpu_only=hw_inputs["cpu_only"],
                ram_gb=hw_inputs["ram_gb"],
                context_tokens=effective_context_tokens,
                include_vision=opts.include_vision,
                include_drafter=opts.include_drafter,
            )
            if not fit_res["fits"]:
                req_gb = float(fit_res["estimate"]["total_gb"])
                vis_note = f" ({fit_res['vision_note']})" if fit_res.get("vision_note") else ""
                if fit_res.get("cpu_only"):
                    hw_desc = f"CPU-only, {pf.ram_gb:.1f} GB RAM detected"
                else:
                    eff_vram_disp = float(fit_res["vram_gb"])
                    hw_desc = f"{eff_vram_disp:.1f} GB GPU + {pf.ram_gb:.1f} GB RAM detected"
                return BootstrapResult(
                    ok=False,
                    mode="preflight",
                    data_dir=paths.data_dir,
                    error=(
                        f"Insufficient memory for {selected_entry.display_name} ({fit_res['quant_id']}) "
                        f"({hw_desc}, need {req_gb:.1f} GB total{vis_note})."
                    ),
                    recovery_hint="Choose a smaller quantisation or model that fits your GPU VRAM and system memory.",
                )

        # R3-04: NEVER snapshot-and-clobber live files on failure/cancellation!
        # Stage all private bootstrap edits in memory first and publish atomically alongside release
        # activation under the shared InstallManager writer lock so concurrent writers are never erased.
        mgr = self._build_manager(opts, purpose="asset")
        explicit_approved = (
            resolve_approved_revisions(None, None, explicit_override=opts.approved_revisions)
            if opts.approved_revisions is not None
            else None
        )
        imported: Optional[Dict[str, Any]] = None
        staged_commit: Optional[Dict[str, Any]] = None

        try:
            def _check_cancel() -> None:
                if self.cancel_controller.is_cancelled:
                    raise DownloadCancelledError("bootstrap cancelled by user")

            _check_cancel()
            effective_entry: Optional[ModelCatalogEntry] = selected_entry
            required_family: Optional[str] = selected_entry.model_id if selected_entry is not None else None
            receipt = None
            if opts.download_weights and selected_entry:
                from .hf_models import download_model, plan_download

                plan = plan_download(selected_entry.model_id, effective_quant_id,
                                     vision=opts.include_vision is not False, drafter=opts.include_drafter)

                def _download_progress(done: int, total: int, filename: str) -> None:
                    _emit(progress, "download", done / total, f"{filename}  {done / 1e9:.2f}/{total / 1e9:.2f} GB",
                          params={"filename": filename, "done": done, "total": total})

                receipt = download_model(plan, paths.models_dir, controller=self.cancel_controller,
                                         progress=_download_progress)
                opts = replace(opts, model_dir=receipt.directory)
                effective_quant_id = plan.quant
                _check_cancel()
            # Stage & verify local model folder WITHOUT writing any live files yet (R3-04/P0-08/P1-08)!
            if opts.model_dir is not None:
                _emit(
                    progress,
                    "import",
                    0.15,
                    f"Verifying local model folder {opts.model_dir}...",
                    key="bootstrap.verifyModelDir",
                    params={"path": str(opts.model_dir)},
                )
                _check_cancel()
                imported = self._import_local_model(
                    mgr,
                    opts.model_dir,
                    selected_entry,
                    approved_revisions=explicit_approved,
                    commit=False,
                )
                # M1 / R5-2: Derive the required model family from the verified import's canonical_family
                # even when --model was omitted, reconcile any explicit selection or --module pins,
                # and enforce both exact external pins and required family across all flows!
                imported_family = self._extract_imported_canonical_family(imported)
                if not imported_family:
                    raise InstallError(
                        f"imported local model folder {opts.model_dir} lacks verified canonical_family identity"
                    )
                if selected_entry is not None and imported_family != selected_entry.model_id:
                    raise InstallError(
                        f"selected model {selected_entry.model_id!r} conflicts with verified local model family "
                        f"{imported_family!r}"
                    )
                effective_entry = selected_entry if selected_entry is not None else resolve_catalog_model(imported_family)
                if effective_quant_id:
                    try:
                        effective_quant_id = canonicalize_quant_id(effective_entry, effective_quant_id)
                    except ValueError as exc:
                        raise InstallError(str(exc)) from exc
                # Download pins describe the transferred files. User-selected GGUFs
                # are identified by their headers, with explicit manifests enforced above.
                if receipt is not None:
                    receipt.bind_import(imported)
                chosen_weight_path = self._select_weight_path_for_quant(
                    imported,
                    quant_id=effective_quant_id,
                    selected_entry=effective_entry,
                )
                if effective_quant_id is None and chosen_weight_path:
                    chosen = Path(chosen_weight_path)
                    effective_quant_id = next(
                        (r.get("quant_id") for r in imported.get("gguf_files", ())
                         if Path(imported["path"]) / r["path"] == chosen), None
                    )
                if effective_quant_id is None and chosen_weight_path:
                    chosen_fname = Path(chosen_weight_path).name
                    inferred_quants = [
                        q.quant_id
                        for q in effective_entry.quants
                        if self._filename_matches_exact_quant(
                            chosen_fname, q.quant_id, selected_entry=effective_entry
                        )
                    ]
                    if len(inferred_quants) == 1:
                        effective_quant_id = inferred_quants[0]
                required_family = effective_entry.model_id
                if required_modules is None:
                    required_modules = (required_family,)
                elif required_family not in required_modules:
                    required_modules = (*required_modules, required_family)
                if effective_modules is not None and len(effective_modules) > 0:
                    mod_ids = {m.split("@", 1)[0].strip() for m in effective_modules}
                    if required_family not in mod_ids:
                        raise InstallError(
                            f"verified local model family {required_family!r} conflicts with explicit modules "
                            f"{list(effective_modules)!r}"
                        )
            _check_cancel()
            # A17: Resolve the target release index FIRST for online installs so backend packs are
            # ALWAYS resolved against the SELECTED target release (not stale active or arbitrary bundle packs!).
            eff_index_url: Optional[str] = None
            verified_online_index: Optional[Dict[str, Any]] = None
            if opts.from_bundle is None:
                eff_index_url = opts.index_url
                if not eff_index_url and opts.discover_official_if_unset and opts.model_dir is None and not reuse_local:
                    _emit(
                        progress,
                        "discover",
                        0.15,
                        "Verifying official repository 1407997858 and discovering release...",
                        key="bootstrap.discoverRelease",
                        params={"repo_id": "1407997858"},
                    )
                    eff_index_url = self.discover_official_index_url(opts)
                if eff_index_url:
                    if eff_index_url.strip() == DEFAULT_OFFICIAL_RELEASE_SOURCE:
                        _emit(
                            progress,
                            "discover",
                            0.15,
                            "Verifying official repository 1407997858 and discovering release...",
                            key="bootstrap.discoverRelease",
                            params={"repo_id": "1407997858"},
                        )
                        eff_index_url = self.discover_official_index_url(opts)
                    elif opts.production and not opts.allow_loopback_urls:
                        _emit(
                            progress,
                            "discover",
                            0.15,
                            "Verifying official repository 1407997858 before fetching index...",
                            key="bootstrap.discoverBeforeIndex",
                            params={"repo_id": "1407997858"},
                        )
                        mgr.verify_official_repo_discovery()
                    _emit(
                        progress,
                        "download",
                        0.22,
                        "Fetching signed release index and verifying repository identity...",
                        key="bootstrap.index",
                    )
                    verified_online_index, _idx_src = mgr.fetch_and_verify_index(eff_index_url)

            # A17: Resolve the EXACT final target pack set for every path:
            # - Offline bundle: from verified bundle membership (ZIP only)
            # - Online install: deferred into InstallManager.install_release_set AFTER active-state
            #   merging AND on EVERY rebase retry via staged_model_commit_builder!
            # - Local-only import: from verified active installed inventory (NEVER trusting un-installed opts.packs!).
            def _build_staged_for_packs(
                avail_packs: Sequence[str],
                *,
                enforce: bool,
            ) -> Optional[Dict[str, Any]]:
                if not (imported is not None or effective_entry is not None or opts.backend is not None or opts.allow_cpu):
                    return None
                res_stage = self._stage_managed_config_payload(
                    paths,
                    effective_entry,
                    imported,
                    quant_id=effective_quant_id,
                    backend=target_backend,
                    allow_cpu=opts.allow_cpu,
                    available_packs=avail_packs,
                    enforce_pack_membership=enforce,
                    probe_devices=opts.probe_binary,
                    context_tokens=opts.context_tokens,
                    update_preferences=bool(opts.gpus or opts.model_settings or opts.tokenizer_path),
                    confirmed_saved_config=(opts.confirmed_saved_config if imported is None else None),
                    saved_cpu_consent_scope=opts.saved_cpu_consent_scope,
                )
                if res_stage and res_stage.get("config_doc"):
                    from .. import config_store

                    cfg = res_stage["config_doc"]
                    if opts.gpus:
                        if cfg["backend"] == "cpu":
                            raise InstallError("GPU selection cannot be used with the CPU backend")
                        cfg["gpus"] = list(opts.gpus)
                    if receipt:
                        cfg["settings"].update(receipt.settings())
                    config_store.apply_setup_settings(cfg, opts.model_settings)
                    if opts.tokenizer_path is not None and str(opts.tokenizer_path).strip():
                        cfg.setdefault("settings", {})["tokenizer"] = str(Path(opts.tokenizer_path).expanduser().resolve())
                if need_usable_model and not (res_stage and res_stage.get("selection_doc")):
                    raise InstallError("setup cannot complete without a verified usable model selection")
                if res_stage and res_stage.get("selection_doc") and opts.defer_selection_until_loaded:
                    res_stage["defer_selection_until_loaded"] = True
                return res_stage

            def _pending_selection() -> Optional[Mapping[str, Any]]:
                return staged_commit if staged_commit and staged_commit.get("defer_selection_until_loaded") else None

            def _committed_selection_fields() -> Tuple[Optional[str], Optional[Path], Optional[Dict[str, Any]]]:
                clean_imp: Optional[Dict[str, Any]] = None
                if isinstance(imported, Mapping):
                    clean_imp = {
                        k: v
                        for k, v in imported.items()
                        if k not in ("_staged_identities", "_library_key_meta")
                    }
                if isinstance(staged_commit, Mapping):
                    committed_lib_id = staged_commit.get("_committed_library_id")
                    if committed_lib_id:
                        if isinstance(imported, dict):
                            imported["id"] = str(committed_lib_id)
                        if clean_imp is not None:
                            clean_imp["id"] = str(committed_lib_id)
                    sdoc = staged_commit.get("selection_doc")
                    cpath = staged_commit.get("config_path") or staged_commit.get("verify_config_path")
                    sel_mid = str(sdoc.get("model_id") or "") if isinstance(sdoc, Mapping) else ""
                    if not sel_mid and effective_entry is not None:
                        sel_mid = effective_entry.model_id
                    if not sel_mid and isinstance(clean_imp, Mapping):
                        sel_mid = str(clean_imp.get("id") or "")
                    return (sel_mid or None), (Path(cpath) if cpath is not None else None), clean_imp
                return (effective_entry.model_id if effective_entry else None), None, clean_imp

            # 1. Offline bundle installation (--from <bundle.zip>)
            if opts.from_bundle is not None:
                bundle_plan = mgr.inspect_bundle_release_plan(
                    opts.from_bundle,
                    public_key=get_trusted_public_keys(opts.public_key),
                    core_version=opts.version,
                    packs=target_packs,
                    preferred_pack=target_backend,
                    modules=effective_modules,
                    required_modules=required_modules,
                    required_external_modules=required_external_modules,
                    verify_member_digests=False,
                )
                resolved_avail_packs = list(bundle_plan.get("packs") or [])
                staged_commit = _build_staged_for_packs(resolved_avail_packs, enforce=True)
                _emit(
                    progress,
                    "offline_bundle",
                    0.30,
                    f"Verifying offline bundle {opts.from_bundle.name}...",
                    key="bootstrap.bundle",
                    params={"file": opts.from_bundle.name},
                )
                _check_cancel()
                bres: BundleInstallResult = mgr.install_from_bundle(
                    opts.from_bundle,
                    public_key=get_trusted_public_keys(opts.public_key),
                    core_version=opts.version,
                    packs=target_packs,
                    preferred_pack=target_backend,
                    modules=effective_modules,
                    required_modules=required_modules,
                    required_external_modules=required_external_modules,
                    probe_binary=opts.probe_binary,
                    run_native_module_check=(opts.production and opts.probe_binary),
                    staged_model_commit=staged_commit,
                    expected_index_sha256=bundle_plan.get("index_canon_sha256"),
                    expected_packs=resolved_avail_packs,
                )
                _emit(
                    progress,
                    "verify",
                    0.85,
                    "Verifying active offline installation...",
                    key="bootstrap.verify",
                )
                core_bin = mgr.active_core_binary()
                sel_mid_out, cfg_p_out, imported_out = _committed_selection_fields()
                _emit(
                    progress,
                    "done",
                    1.0,
                    "Offline installation complete.",
                    key="bootstrap.offline",
                )
                append_utf8_log(paths.launch_log_file, f"bootstrap offline ok version={bres.release_version}")
                return BootstrapResult(
                    ok=True,
                    mode="offline",
                    data_dir=paths.data_dir,
                    active_version=bres.core.version if bres.core else bres.release_version,
                    core_binary=core_bin,
                    packs=tuple(p.item_id for p in bres.packs),
                    modules=tuple(m.item_id for m in bres.modules),
                    imported_model=imported_out,
                    selected_model_id=sel_mid_out,
                    managed_config_path=cfg_p_out,
                    pending_selection=_pending_selection(),
                    builtin_models=bres.builtin_models,
                    core_build_mode=bres.core_build_mode,
                )

            # 2. Online signed release-set installation (A17: build & validate config against final merged/rebased packs!)
            if verified_online_index is not None:
                online_eff_modules = effective_modules
                if (
                    online_eff_modules is None
                    and required_family is not None
                    and not opts.production
                ):
                    # Non-production test fixtures may narrow modular online installs to the required model family,
                    # unless the signed core is positively declared built-in (M1).
                    core_sec_on = verified_online_index.get("core")
                    cand_ver_on = opts.version or (
                        str(core_sec_on.get("latest") or "")
                        if isinstance(core_sec_on, Mapping)
                        else ""
                    )
                    if not cand_ver_on and isinstance(core_sec_on, Mapping):
                        cands_on = sorted(k for k, v in core_sec_on.items() if k != "latest" and isinstance(v, Mapping))
                        cand_ver_on = cands_on[-1] if cands_on else ""
                    is_bi_on = False
                    if cand_ver_on:
                        try:
                            is_bi_on = extract_core_build_mode(verified_online_index, cand_ver_on) == CORE_BUILD_MODE_BUILTIN
                        except Exception:
                            is_bi_on = False
                    if not is_bi_on:
                        online_eff_modules = (required_family,)

                def _online_stage_builder(final_packs: Sequence[str]) -> Optional[Dict[str, Any]]:
                    nonlocal staged_commit
                    staged_commit = _build_staged_for_packs(final_packs, enforce=True)
                    return staged_commit

                _emit(
                    progress,
                    "download",
                    0.30,
                    "Installing signed release set...",
                    key="bootstrap.installRelease",
                )
                rres: ReleaseSetResult = mgr.install_release_set(
                    verified_online_index,
                    version=opts.version,
                    packs=target_packs,
                    preferred_pack=target_backend,
                    modules=online_eff_modules,
                    required_modules=required_modules,
                    required_external_modules=required_external_modules,
                    probe_binary=opts.probe_binary,
                    run_native_module_check=(opts.production and opts.probe_binary),
                    staged_model_commit_builder=_online_stage_builder,
                )
                _emit(
                    progress,
                    "verify",
                    0.85,
                    "Native binary and backend pack probe succeeded.",
                    key="bootstrap.probe",
                )
                sel_mid_out, cfg_p_out, imported_out = _committed_selection_fields()
                _emit(
                    progress,
                    "done",
                    1.0,
                    f"Installed MayaEngine {rres.version}.",
                    key="bootstrap.installed",
                    params={"version": str(rres.version)},
                )
                append_utf8_log(paths.launch_log_file, f"bootstrap online ok version={rres.version}")
                return BootstrapResult(
                    ok=True,
                    mode="online",
                    data_dir=paths.data_dir,
                    active_version=rres.version,
                    core_binary=rres.core_binary,
                    packs=rres.packs,
                    modules=rres.modules,
                    imported_model=imported_out,
                    selected_model_id=sel_mid_out,
                    managed_config_path=cfg_p_out,
                    pending_selection=_pending_selection(),
                    builtin_models=rres.builtin_models,
                    core_build_mode=rres.core_build_mode,
                )

            # 3. Local import or confirmed reuse (A17 / M1: require a verified non-empty active generation,
            #    enforce requested core version opts.version, validate BOTH exact external module pins and
            #    required family against the verified version map on every attempt and under the writer lock,
            #    and stop cleanly if the pointer vanishes or switches!)
            if imported is not None or reuse_local:
                from .manager import _ConcurrentActiveReleaseError

                req_local_core_ver = (
                    str(opts.version).strip()
                    if opts.version is not None and str(opts.version).strip()
                    else None
                )
                for local_attempt in range(2):
                    active_snap = mgr._snapshot_active_generation()
                    if not (active_snap[0] and active_snap[1] and active_snap[2]):
                        raise InstallError(
                            "release-backed local setup requires a verified active release "
                            "(active_release.json is missing or has an empty release_key); "
                            "install a signed release via --from or --index first"
                        )
                    active_info_ver = mgr.verify_active_release(probe_binary=opts.probe_binary, run_native_module_check=False)
                    active_snap = (
                        str(active_info_ver.get("release_key") or "").strip(),
                        str(active_info_ver.get("meta_sha256") or "").strip(),
                        str(active_info_ver.get("inventory_sha256") or "").strip(),
                    )
                    if not (active_snap[0] and active_snap[1] and active_snap[2]):
                        raise InstallError(
                            "verified active release returned an empty generation key; refusing local commit"
                        )
                    active_packs_verified = [
                        str(p) for p in (active_info_ver.get("packs") or ()) if isinstance(p, str)
                    ]
                    active_version_snap = str(active_info_ver.get("version") or "").strip() or None
                    if req_local_core_ver is not None and active_version_snap != req_local_core_ver:
                        raise InstallError(
                            f"local-only import cannot satisfy requested core version {req_local_core_ver!r}: "
                            f"active verified release is {active_version_snap!r}; "
                            "install the requested release via --from or --index first"
                        )
                    cb_raw = active_info_ver.get("core_binary")
                    active_core_bin_snap = Path(cb_raw) if cb_raw else None
                    active_mods_map = {
                        str(k): str(v)
                        for k, v in (active_info_ver.get("modules") or {}).items()
                    }
                    active_mods_snap = tuple(sorted(active_mods_map.keys()))
                    active_bm_snap = tuple(active_info_ver.get("builtin_models") or ())
                    active_mode_snap = str(active_info_ver.get("core_build_mode") or CORE_BUILD_MODE_MODULAR)
                    mgr._validate_required_families_against_inventory(
                        required_modules=required_modules,
                        required_external_modules=required_external_modules,
                        staged_model_commit=None,
                        external_modules=active_mods_map,
                        builtin_models=active_bm_snap,
                        rel_ver=str(active_version_snap or ""),
                        core_build_mode=active_mode_snap,
                        error_cls=InstallError,
                    )
                    if opts.packs is not None:
                        mgr._select_target_packs(
                            active_packs_verified, current_platform_id(), packs=opts.packs,
                            preferred=target_backend, select_for_host=False,
                        )
                    staged_commit = _build_staged_for_packs(active_packs_verified, enforce=True)
                    if staged_commit is None:
                        break
                    if opts.probe_binary:
                        cfg = staged_commit.get("config_doc") or staged_commit.get("verify_devices")
                        if isinstance(cfg, dict):
                            bind_probed_devices(cfg, active_packs_verified, active_info_ver["probe_output"])
                    try:
                        mgr.commit_staged_bootstrap_state(
                            staged_commit,
                            expected_active_snapshot=active_snap,
                            expected_core_version=req_local_core_ver,
                            required_modules=required_modules,
                            required_external_modules=required_external_modules,
                            require_active_release=True,
                        )
                    except _ConcurrentActiveReleaseError as exc:
                        if local_attempt == 0:
                            continue
                        raise InstallError(
                            f"local-only import aborted after repeated concurrent active release switch: {exc}"
                        ) from exc
                    sel_mid_out, cfg_p_out, imported_out = _committed_selection_fields()
                    if imported is None:
                        _emit(progress, "done", 1.0, f"Reused saved model {sel_mid_out}.")
                    else:
                        _emit(progress, "done", 1.0, f"Imported local model {imported['id']}.",
                              key="bootstrap.imported", params={"model": str(imported["id"])})
                    return BootstrapResult(
                        ok=True,
                        mode="reuse" if reuse_local else "import",
                        data_dir=paths.data_dir,
                        active_version=active_version_snap,
                        core_binary=active_core_bin_snap,
                        packs=tuple(active_packs_verified),
                        modules=active_mods_snap,
                        imported_model=imported_out,
                        selected_model_id=sel_mid_out,
                        managed_config_path=cfg_p_out,
                        pending_selection=_pending_selection(),
                        builtin_models=active_bm_snap,
                        core_build_mode=active_mode_snap,
                    )

            return BootstrapResult(
                ok=False,
                mode="config",
                data_dir=paths.data_dir,
                error="No installation source provided (supply an online release index URL or offline bundle --from).",
                recovery_hint="Provide an offline bundle .zip via --from or configure the official release index URL.",
            )

        except DownloadCancelledError as exc:
            append_utf8_log(paths.launch_log_file, f"bootstrap cancelled: {exc}")
            return BootstrapResult(
                ok=False,
                mode="cancelled",
                data_dir=paths.data_dir,
                cancelled=True,
                error="Installation was cancelled by the user.",
                recovery_hint="Partial downloads are preserved for resume. Click Retry to continue.",
            )
        except _ConfirmedSelectionChangedError as exc:
            append_utf8_log(paths.launch_log_file, f"bootstrap confirmation changed: {exc}")
            return BootstrapResult(
                ok=False,
                mode="confirm_changed",
                data_dir=paths.data_dir,
                error=str(exc),
                recovery_hint="Review the refreshed selection and memory estimate, then click Install again to confirm.",
            )
        except RetiredModelError as exc:
            return BootstrapResult(
                ok=False,
                mode="catalog",
                data_dir=paths.data_dir,
                error=str(exc),
                recovery_hint="Your files were left untouched. Use Maya v1.2.48 for retired models.",
            )
        except Exception as exc:
            append_utf8_log(paths.launch_log_file, f"bootstrap error: {exc}")
            return BootstrapResult(
                ok=False,
                mode="error",
                data_dir=paths.data_dir,
                error=str(exc),
                recovery_hint="Check network/signature/disk status, or use Retry, Offline Bundle, or Rollback.",
            )

    @staticmethod
    def _restore_selection_snapshot(sel_file: Path, prev_bytes: Optional[bytes]) -> None:
        try:
            if prev_bytes is not None:
                sel_file.parent.mkdir(parents=True, exist_ok=True)
                sel_file.write_bytes(prev_bytes)
            elif sel_file.exists():
                sel_file.unlink()
        except OSError:
            pass

    @staticmethod
    def _extract_imported_canonical_family(imported: Optional[Mapping[str, Any]]) -> Optional[str]:
        """Extract the verified canonical 6-model family ID from an import result's ``model_identity`` (M1)."""
        if not isinstance(imported, Mapping):
            return None
        ident = imported.get("model_identity")
        if not isinstance(ident, Mapping):
            return None
        raw_fam = str(ident.get("canonical_family") or "").strip()
        if not raw_fam:
            return None
        return resolve_catalog_model(raw_fam).model_id

    def _import_local_model(
        self,
        mgr: InstallManager,
        model_dir: Path,
        selected_entry: Optional[ModelCatalogEntry],
        *,
        approved_revisions: Optional[Mapping[str, Sequence[str]]] = None,
        commit: bool = True,
    ) -> Dict[str, Any]:
        # Guard against importing retired models by folder name or declared id.
        retired = check_retired_model(model_dir.name)
        if retired is not None:
            raise RetiredModelError(retired)
        return mgr.import_model_dir(
            model_dir,
            model_id=selected_entry.model_id if selected_entry else None,
            approved_revisions=approved_revisions,
            require_complete_shards=True,
            commit=commit,
            cancel_event=self.cancel_controller.event,
        )

    def rollback(self, *, probe_binary: bool = True) -> BootstrapResult:
        """Roll back the active installation to the previous verified release."""
        mgr = create_official_install_manager(self.paths.data_dir, production=True)
        try:
            res = mgr.rollback_release(probe_binary=probe_binary)
            append_utf8_log(self.paths.launch_log_file, f"bootstrap rollback ok version={res.version}")
            return BootstrapResult(
                ok=True,
                mode="rollback",
                data_dir=self.paths.data_dir,
                active_version=res.version,
                core_binary=res.core_binary,
                packs=res.packs,
                modules=res.modules,
                builtin_models=res.builtin_models,
                core_build_mode=res.core_build_mode,
            )
        except (RollbackError, InstallError) as exc:
            return BootstrapResult(
                ok=False,
                mode="rollback",
                data_dir=self.paths.data_dir,
                error=str(exc),
                recovery_hint="Reinstall from a signed release or offline bundle to repair.",
            )


def run_headless_bootstrap(
    opts: BootstrapOptions,
    *,
    stream: Optional[Any] = None,
    translator: Optional[Any] = None,
) -> BootstrapResult:
    """Run first-run bootstrap without a GUI, printing concise progress lines."""
    out = stream

    def _cb(stage: str, frac: float, msg: str) -> None:
        if out is not None:
            try:
                stage_lbl = stage
                if translator is not None:
                    st_key = f"stage.{stage}"
                    st_val = translator.t(st_key)
                    if st_val != st_key:
                        stage_lbl = st_val
                rendered_msg = format_progress_message(translator, msg)
                out.write(f"[{int(frac * 100):3d}%] {stage_lbl}: {rendered_msg}\n")
                out.flush()
            except OSError:
                pass

    resolved = opts.paths if opts.paths is not None else resolve_paths(data_dir=opts.data_dir)
    runner = BootstrapRunner(resolved)
    return runner.run(opts, progress=_cb)


__all__ = [
    "DEFAULT_OFFICIAL_RELEASE_SOURCE",
    "BootstrapOptions",
    "estimate_model_requirements",
    "BootstrapResult",
    "BootstrapRunner",
    "ProgressHook",
    "ProgressMessage",
    "SystemPreflight",
    "format_progress_message",
    "list_catalog_models",
    "resolve_effective_hardware_inputs",
    "run_headless_bootstrap",
    "run_preflight",
]
