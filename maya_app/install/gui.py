# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Maya dark-violet Tkinter zero-terminal first-run wizard with headless fallback.

Design rules:
  - Dark-violet Maya palette ONLY (no green):
      background ``#0D0B14``, surface ``#171326``, card ``#221C38``,
      accent ``#7C3AED`` / ``#A78BFA``, foreground ``#F3F0FF``,
      muted ``#B8B0D4``, warning ``#F59E0B``, error ``#F43F5E``.
  - Supports online signed install, offline ``--from <bundle.zip>``, local
    ``--model-dir`` import, strict 6-model catalog picker with retired-model
    v1.2.48 guidance, live progress, Cancel, Retry, Repair, Rollback, and
    6-language runtime switching (3A).
  - Falls back cleanly to ``run_headless_bootstrap`` when Tkinter is absent
    or when no display server is available (e.g. SSH / WSL2 headless).
"""

from __future__ import annotations

from dataclasses import replace
import collections
import copy
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ..i18n import (
    LOCALE_AUTONYMS,
    SUPPORTED_LOCALES,
    Translator,
    get_translator,
    save_locale_preference,
)
from ..paths import MayaPaths, resolve_paths
from .bootstrap import (
    DEFAULT_OFFICIAL_RELEASE_SOURCE,
    BootstrapOptions,
    BootstrapResult,
    BootstrapRunner,
    format_progress_message,
    resolve_effective_hardware_inputs,
    run_headless_bootstrap,
    run_preflight,
)
from .catalog import (
    CATALOG,
    RETIRED_MODELS,
    RetiredModelError,
    V1248_TAG,
    canonicalize_quant_id,
    classify_hardware_fit,
    resolve_catalog_model,
    resolve_quant_option,
)
from .downloader import DownloadCancelController
from .hf_models import plan_download
from .local_gguf import companion_kind, detect_quant, is_gguf, selected_files
from .manager import InstallManager, ModelImportError, PendingTransactionError

DEFAULT_WINDOW_TITLE: str = "MayaEngine v2.0.4 Setup"

# Maya dark-violet theme tokens (strictly no green).
THEME: Dict[str, str] = {
    "bg": "#0D0B14",
    "surface": "#171326",
    "card": "#221C38",
    "border": "#362B5A",
    "accent": "#7C3AED",
    "accent_hover": "#9333EA",
    "accent_soft": "#A78BFA",
    "fg": "#F3F0FF",
    "muted": "#B8B0D4",
    "warn": "#F59E0B",
    "error": "#F43F5E",
}


def has_gui_display() -> bool:
    """Return True when Tkinter is importable and a graphical display is likely available."""
    if os.environ.get("MAYA_HEADLESS", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.name == "nt":
        # Services and SSH logins in session 0 can import Tk but cannot show a window.
        import ctypes

        session = ctypes.c_ulong()
        if ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session)) and not session.value:
            return False
    if os.name != "nt" and sys.platform != "darwin":
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            return False
    try:
        import tkinter  # noqa: F401

        return True
    except Exception:
        return False


def show_error_dialog(
    title: str,
    message: str,
    *,
    log_path: Optional[Path] = None,
    translator: Optional[Translator] = None,
) -> None:
    """Show a dark-violet error dialog if GUI is available, else write safely to stderr."""
    tr = translator or get_translator()
    detail = message
    if log_path is not None:
        detail = tr.t("setup.log", message=message, path=str(log_path))
    if has_gui_display():
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(title, detail, parent=root)
            root.destroy()
            return
        except Exception:
            pass
    if sys.stderr is not None:
        try:
            sys.stderr.write(f"{title}: {detail}\n")
            sys.stderr.flush()
        except OSError:
            pass


def compute_wizard_entry_fit(
    entry: Any,
    *,
    quant_id: Optional[str] = None,
    saved_quant_id: Optional[str] = None,
    vram_gb: Optional[float],
    ram_gb: float,
    context_tokens: Optional[int] = None,
    include_vision: Optional[bool] = None,
    translator: Optional[Any] = None,
    vram_known: Optional[bool] = None,
    cpu_only: bool = False,
) -> Dict[str, Any]:
    """Compute setup-wizard row fit via the single unified ``classify_hardware_fit`` helper (L4)."""
    chosen_quant = resolve_quant_option(entry, quant_id, saved_quant_id=saved_quant_id)
    fit = classify_hardware_fit(
        entry,
        chosen_quant,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        context_tokens=context_tokens,
        include_vision=include_vision,
        translator=translator,
        vram_known=vram_known,
        cpu_only=cpu_only,
    )
    fit_label = str(fit["label"])
    if fit.get("vision_included") and float(fit.get("vision_gb") or 0.0) > 0.0:
        fit_label = f"{fit_label} ({fit['vision_note']})"
    out = dict(fit)
    out["display_fit_label"] = fit_label
    return out


def _translate_stage(tr: Translator, stage: str) -> str:
    key = f"stage.{stage}"
    val = tr.t(key)
    return val if val != key else stage


def _is_transient_root_or_system_parent(root: Path) -> bool:
    """Return True for filesystem roots, user home, temp root, or broad OS parent directories (R6-5)."""
    try:
        resolved = root.resolve()
    except OSError:
        return True
    if resolved == resolved.parent:
        return True
    try:
        home_res = Path.home().resolve()
        if resolved == home_res or resolved in home_res.parents:
            return True
    except OSError:
        pass
    try:
        tmp_res = Path(tempfile.gettempdir()).resolve()
        if resolved == tmp_res:
            return True
    except OSError:
        pass
    if os.name == "nt":
        norm_win = str(resolved).rstrip("\\/").lower()
        drv = resolved.drive.rstrip(":").lower()
        if drv and norm_win in {
            f"{drv}:\\users",
            f"{drv}:\\windows",
            f"{drv}:\\program files",
            f"{drv}:\\program files (x86)",
            f"{drv}:\\programdata",
        }:
            return True
    else:
        if str(resolved) in {
            "/usr",
            "/var",
            "/etc",
            "/opt",
            "/proc",
            "/sys",
            "/dev",
            "/run",
            "/mnt",
            "/media",
            "/srv",
            "/boot",
            "/lib",
            "/lib64",
            "/bin",
            "/sbin",
            "/root",
            "/home",
            "/Users",
        }:
            return True
    return False


def normalize_wizard_options(opts: BootstrapOptions) -> BootstrapOptions:
    """Apply ONE shared source-selection and explicit-choice canonicalisation policy for Tk and headless setup (L4 / R7-4).

    - Resolves supported model aliases and case-insensitive quantisation names once.
    - Raises ``RetiredModelError`` or ``ValueError`` for retired or unsupported explicit choices,
      including standalone ``--quant`` with neither ``--model`` nor ``--model-dir``.
    - Supplies ``DEFAULT_OFFICIAL_RELEASE_SOURCE`` + ``discover_official_if_unset=True`` whenever
      no explicit bundle or index URL was supplied (except when a fresh ``model_dir`` can reuse an
      already-active verified release locally without network).
    - During ``dry_run``, NEVER calls mutating ``get_active_release()`` or runs transaction recovery;
      uses strictly read-only ``verify_active_release_readonly(probe_binary=False, run_native_module_check=False)``
      and propagates ``PendingTransactionError`` so pending journals are reported as incomplete with zero writes.
    """
    selected_entry = resolve_catalog_model(opts.model_id) if (opts.model_id and str(opts.model_id).strip()) else None
    canon_model_id = selected_entry.model_id if selected_entry is not None else None
    if opts.quant_id is not None and str(opts.quant_id).strip():
        if selected_entry is None and opts.model_dir is None:
            raise ValueError(
                f"explicit --quant {opts.quant_id!r} requires a compatible --model or --model-dir "
                "(cannot apply a quantisation with no target model selected)"
            )
    canon_quant_id = (
        canonicalize_quant_id(
            selected_entry, opts.quant_id, local=opts.model_dir is not None and not opts.download_weights
        )
        if (opts.quant_id is not None and str(opts.quant_id).strip())
        else None
    )

    eff_index_url = opts.index_url.strip() if isinstance(opts.index_url, str) and opts.index_url.strip() else None
    eff_discover = bool(opts.discover_official_if_unset)
    if opts.from_bundle is None and eff_index_url is None:
        use_local_active = False
        if opts.model_dir is not None or opts.download_weights or opts.confirmed_saved_config:
            eff_paths = opts.paths if opts.paths is not None else resolve_paths(data_dir=opts.data_dir)
            mgr_probe = InstallManager(eff_paths.data_dir, production=opts.production)
            if opts.dry_run:
                # R7-4: Strictly read-only snapshot check during dry-run; NEVER lock or reconcile journals!
                try:
                    active_rel = mgr_probe.verify_active_release_readonly(
                        probe_binary=False,
                        run_native_module_check=False,
                    )
                    if active_rel is not None and str(active_rel.get("release_key") or "").strip():
                        use_local_active = True
                except PendingTransactionError:
                    raise
                except Exception:
                    use_local_active = False
            else:
                try:
                    active_rel = mgr_probe.get_active_release()
                    if active_rel is not None and str(active_rel.get("release_key") or "").strip():
                        use_local_active = True
                        if selected_entry and opts.production:
                            info = mgr_probe.verify_active_release_readonly(probe_binary=False, run_native_module_check=False)
                            installed = set(info.get("modules", ())) | set(info.get("builtin_models", ()))
                            packs = info.get("packs", ())
                            backend = opts.backend or "auto"
                            available = BootstrapRunner._available_vendors_from_packs(packs)
                            use_local_active = selected_entry.model_id in installed and (
                                backend == "cpu" or (backend == "auto" and bool(packs)) or
                                backend in packs or backend in available
                            )
                except Exception:
                    use_local_active = False
        if not use_local_active:
            eff_index_url = DEFAULT_OFFICIAL_RELEASE_SOURCE
            eff_discover = True

    return replace(
        opts,
        model_id=canon_model_id,
        quant_id=canon_quant_id,
        index_url=eff_index_url,
        discover_official_if_unset=eff_discover,
    )


class MayaSetupWizard:
    """Zero-terminal MayaEngine Tkinter first-run setup, repair, and rollback wizard."""

    _FOLDER_DEBOUNCE_MS: int = 250

    def __init__(
        self,
        opts: BootstrapOptions,
        *,
        paths: Optional[MayaPaths] = None,
        translator: Optional[Translator] = None,
    ) -> None:
        self.opts = opts
        self.paths = paths or opts.paths or resolve_paths(data_dir=opts.data_dir)
        self.translator: Translator = translator or get_translator(data_dir=self.paths.data_dir)
        self.runner = BootstrapRunner(self.paths)
        self.result: Optional[BootstrapResult] = None
        self._worker: Optional[threading.Thread] = None
        self._event_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self._closing: bool = False
        self._scan_lock = threading.Lock()
        self._scan_generation: int = 0
        self._scan_cancel_event: Optional[threading.Event] = None
        self._scan_thread: Optional[threading.Thread] = None
        self._install_lock = threading.Lock()
        self._install_generation: int = 0
        self._last_install_generation: int = 0
        self._install_cancel_event: Optional[threading.Event] = None

    @staticmethod
    def _empty_folder_scan(
        raw_path: str = "",
        *,
        skipped_broad_path: bool = False,
        cancelled: bool = False,
        incomplete: bool = False,
        unreadable_subtree: bool = False,
        scanned: bool = False,
    ) -> Dict[str, Any]:
        return {
            "raw_path": raw_path,
            "path": "",
            "pointer_rel": None,
            "pointer_error": None,
            "pointer_resolved": False,
            "scanned": scanned,
            "cancelled": cancelled,
            "truncated": incomplete,
            "incomplete": incomplete,
            "depth_pruned": False,
            "entry_capped": False,
            "unreadable_subtree": unreadable_subtree,
            "skipped_broad_path": skipped_broad_path,
            "detected_families": (),
            "by_model": {entry.model_id: (None, ()) for entry in CATALOG},
        }

    @classmethod
    def scan_model_dir_once(
        cls,
        model_dir: Optional[Path],
        *,
        cancel_event: Optional[threading.Event] = None,
        max_depth: Optional[int] = 3,
        max_entries: int = 2000,
        allow_broad_path: bool = False,
    ) -> Dict[str, Any]:
        """Scan a local model folder ONCE with bounded depth/entries (counting dirs + files), direct .gguf_file pointer resolution, root-path protection, and controlled pointer handling (R5-3 / R6-5 / R6-6 / R7-2)."""
        raw_str = str(model_dir) if model_dir is not None else ""
        if model_dir is None or not raw_str.strip():
            return cls._empty_folder_scan(raw_str)
        if cancel_event is not None and cancel_event.is_set():
            return cls._empty_folder_scan(raw_str, cancelled=True)
        try:
            root, selected = selected_files(model_dir)
        except (OSError, ModelImportError) as exc:
            return dict(cls._empty_folder_scan(raw_str), pointer_error=str(exc))

        if selected is None and not allow_broad_path and _is_transient_root_or_system_parent(root):
            return cls._empty_folder_scan(raw_str, skipped_broad_path=True)

        from .. import registry as _reg
        from .manager import _GGUF_SHARD_RE

        by_family_candidates: Dict[str, List[str]] = {entry.model_id: [] for entry in CATALOG}
        untyped_candidates: List[str] = []
        inspected_rels: set[str] = set()
        detected_quants: Dict[str, str] = {}

        def _inspect_candidate_file(p: Path, rel: str, *, allow_non_shard1: bool = False) -> bool:
            if rel in inspected_rels:
                return True
            if not p.is_file() or (p.is_symlink() and not is_gguf(p)):
                return False
            fname = p.name
            lname = fname.lower()
            if lname == ".gguf_file" or lname.endswith(".fitq.json") or lname.endswith(".dfly2"):
                return False
            if lname.endswith((".gguf", ".gguf_file")):
                if companion_kind(lname):
                    return False
                sm = _GGUF_SHARD_RE.match(fname)
                if not allow_non_shard1 and sm is not None and int(sm.group("index")) != 1:
                    return False
                inspected_rels.add(rel)
                hdr = _reg.inspect_gguf_header_metadata(p)
                if hdr:
                    try:
                        fam_id = _reg.validate_model_variant(
                            metadata=hdr,
                            file_path=p,
                            require_positive_evidence=True,
                        )
                        if fam_id in by_family_candidates:
                            by_family_candidates[fam_id].append(rel)
                            quant = detect_quant(p, fam_id, hdr)
                            if quant:
                                detected_quants[rel] = quant
                            return True
                    except Exception:
                        return False
                else:
                    untyped_candidates.append(rel)
                    return True
                return False
            if lname.endswith((".fitq", ".fitq.bin", ".safetensors")):
                inspected_rels.add(rel)
                fmt_kind, ident_meta = _reg.inspect_model_file_identity(p)
                if ident_meta:
                    try:
                        fam_id = _reg.validate_model_variant(
                            metadata=ident_meta,
                            file_path=p,
                            require_positive_evidence=True,
                        )
                        if fam_id in by_family_candidates:
                            by_family_candidates[fam_id].append(rel)
                            return True
                        return False
                    except Exception:
                        return False
                if fmt_kind in ("fitq", "safetensors"):
                    untyped_candidates.append(rel)
                    return True
            return False

        pointer_rel: Optional[str] = None
        pointer_error: Optional[str] = None
        pointer_resolved: bool = False
        ptr_file = root / ".gguf_file"
        if selected is not None:
            for name in sorted(selected):
                _inspect_candidate_file(root / name, name)
        elif ptr_file.is_symlink():
            pointer_error = f"Invalid .gguf_file pointer in {root}: symlink pointers are not allowed"
        elif ptr_file.is_file():
            try:
                raw_ptr_text = ptr_file.read_bytes().decode("utf-8")
                lines = raw_ptr_text.splitlines()
                if lines and lines[0].strip():
                    cand_p = Path(lines[0].strip())
                    cand_res = Path(os.path.abspath(root / cand_p))
                    if root not in cand_res.parents and cand_res != root:
                        pointer_error = f"Invalid .gguf_file pointer in {root}: target escapes model folder"
                    elif cand_res.is_symlink() and not is_gguf(cand_res):
                        pointer_error = f"Invalid .gguf_file pointer in {root}: symlink targets are not allowed"
                    elif cand_res.is_file():
                        pointer_rel = cand_res.relative_to(root).as_posix()
                        # R7-2: Resolve a valid .gguf_file pointer directly within root even when nested deeper than max_depth!
                        pointer_resolved = _inspect_candidate_file(cand_res, pointer_rel, allow_non_shard1=True)
            except UnicodeDecodeError as exc:
                pointer_error = f"Invalid UTF-8 in .gguf_file pointer ({ptr_file.name}): {exc}"
            except OSError as exc:
                pointer_error = f"Unable to read .gguf_file pointer ({ptr_file.name}): {exc}"

        visited_entries = 0
        truncated = False
        depth_pruned = False
        entry_capped = False
        unreadable_subtree = False
        cancelled = False

        # R6-5 / R7-2: Iterate incrementally via os.scandir in BFS order using ONE unified discovery
        # policy with import_model_dir (no silent dot-dir or named-dir skips), charging EVERY child
        # (including depth-boundary children and symlinks) to max_entries immediately and marking any
        # unreadable directory or subtree incomplete!
        pending_dirs: collections.deque[Tuple[Path, int]] = collections.deque([] if selected else [(root, 0)])
        while pending_dirs:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            cur_dir, depth = pending_dirs.popleft()
            try:
                with os.scandir(cur_dir) as it:
                    for dirent in it:
                        if cancel_event is not None and cancel_event.is_set():
                            cancelled = True
                            break
                        visited_entries += 1
                        if visited_entries > max_entries:
                            entry_capped = True
                            truncated = True
                            break
                        try:
                            is_sym = dirent.is_symlink()
                            is_dir = (not is_sym) and dirent.is_dir(follow_symlinks=False)
                            is_file = dirent.is_file() and (not is_sym or is_gguf(Path(dirent.path)))
                        except OSError:
                            unreadable_subtree = True
                            truncated = True
                            continue
                        if is_sym and not is_file:
                            continue
                        if is_dir:
                            if max_depth is not None and depth >= max_depth:
                                depth_pruned = True
                                truncated = True
                            else:
                                pending_dirs.append((Path(dirent.path), depth + 1))
                            continue
                        if is_file:
                            p = Path(dirent.path)
                            try:
                                rel = p.relative_to(root).as_posix()
                            except ValueError:
                                continue
                            _inspect_candidate_file(p, rel)
            except OSError:
                unreadable_subtree = True
                truncated = True
            if cancelled or entry_capped:
                break

        if cancelled:
            return cls._empty_folder_scan(raw_str, cancelled=True)

        for fam_k in by_family_candidates:
            by_family_candidates[fam_k].sort()
        untyped_candidates.sort()
        detected_families = tuple(sorted(fam for fam, cands in by_family_candidates.items() if cands))

        by_model: Dict[str, Tuple[Optional[str], Tuple[str, ...]]] = {}
        for entry in CATALOG:
            cands = by_family_candidates.get(entry.model_id, []) + untyped_candidates
            if not cands:
                by_model[entry.model_id] = (None, ())
                continue
            detected_set: set[str] = set()
            pointer_quant: Optional[str] = None
            for rel in cands:
                matched_for_file = [detected_quants[rel]] if rel in detected_quants else [
                    q.quant_id
                    for q in entry.quants
                    if BootstrapRunner._filename_matches_exact_quant(rel, q.quant_id, selected_entry=entry)
                ]
                for qid in matched_for_file:
                    detected_set.add(qid)
                if pointer_rel is not None and rel == pointer_rel and len(matched_for_file) == 1:
                    pointer_quant = matched_for_file[0]
            detected_ordered = tuple(q.quant_id for q in entry.quants if q.quant_id in detected_set)
            if not detected_ordered:
                by_model[entry.model_id] = (None, ())
            elif pointer_quant is not None and pointer_quant in detected_set:
                by_model[entry.model_id] = (pointer_quant, detected_ordered)
            elif len(detected_ordered) == 1:
                by_model[entry.model_id] = (detected_ordered[0], detected_ordered)
            else:
                rec = next((q.quant_id for q in entry.quants if q.recommended and q.quant_id in detected_set), None)
                by_model[entry.model_id] = ((rec or detected_ordered[0]), detected_ordered)

        incomplete_flag = bool(truncated or unreadable_subtree)
        return {
            "raw_path": raw_str,
            "path": str(model_dir) if selected else str(root),
            "pointer_rel": pointer_rel,
            "pointer_error": pointer_error,
            "pointer_resolved": pointer_resolved,
            "scanned": True,
            "cancelled": False,
            "truncated": incomplete_flag,
            "incomplete": incomplete_flag,
            "depth_pruned": depth_pruned,
            "entry_capped": entry_capped,
            "unreadable_subtree": unreadable_subtree,
            "skipped_broad_path": False,
            "detected_families": detected_families,
            "by_model": by_model,
        }

    @classmethod
    def inspect_model_dir_quant_candidates(
        cls,
        entry: Any,
        model_dir: Optional[Path],
    ) -> Tuple[Optional[str], Tuple[str, ...]]:
        """Inspect a fresh ``--model-dir`` read-only and resolve matching catalog quant candidates (R5-3 / R6-5)."""
        if entry is None or model_dir is None:
            return None, ()
        scan = cls.scan_model_dir_once(model_dir, allow_broad_path=True)
        return scan["by_model"].get(entry.model_id, (None, ()))

    def cancel_folder_scan(self) -> int:
        """Invalidate and cancel any in-flight background folder scan (R6-5)."""
        with self._scan_lock:
            self._scan_generation += 1
            if self._scan_cancel_event is not None:
                self._scan_cancel_event.set()
            self._scan_cancel_event = None
            return self._scan_generation

    def invalidate_pending_install(self) -> int:
        """Advance install validation generation and cancel any in-flight install validation (R8-1 / R6-5)."""
        with self._install_lock:
            self._install_generation += 1
            gen = self._install_generation
            ev = self._install_cancel_event
        if ev is not None:
            ev.set()
        return gen

    def request_folder_scan(
        self,
        raw_dir: str,
        *,
        on_complete: Optional[Callable[[int, str, Dict[str, Any]], None]] = None,
    ) -> int:
        """Start ONE off-thread bounded folder scan, cancelling any prior stale scan (R6-5 / R8-1)."""
        clean_dir = str(raw_dir or "").strip()
        self.invalidate_pending_install()
        with self._scan_lock:
            self._scan_generation += 1
            gen = self._scan_generation
            if self._scan_cancel_event is not None:
                self._scan_cancel_event.set()
            if not clean_dir:
                self._scan_cancel_event = None
                empty_res = self._empty_folder_scan("")
            else:
                ev = threading.Event()
                self._scan_cancel_event = ev
                empty_res = None

        if empty_res is not None:
            if on_complete is not None:
                on_complete(gen, "", empty_res)
            else:
                self._event_queue.put(("folder_scan", (gen, "", empty_res)))
            return gen

        def _scan_worker() -> None:
            scan_res = self.scan_model_dir_once(Path(clean_dir), cancel_event=ev)
            with self._scan_lock:
                is_current = (gen == self._scan_generation) and (not ev.is_set())
            if not is_current or scan_res.get("cancelled"):
                return
            if on_complete is not None:
                on_complete(gen, clean_dir, scan_res)
            else:
                self._event_queue.put(("folder_scan", (gen, clean_dir, scan_res)))

        th = threading.Thread(target=_scan_worker, name="maya-gui-folder-scan", daemon=True)
        self._scan_thread = th
        th.start()
        return gen

    def accept_folder_scan_result(
        self,
        state: Dict[str, Any],
        pf: Any,
        *,
        generation: int,
        raw_dir: str,
        scan_result: Mapping[str, Any],
        translator: Optional[Translator] = None,
    ) -> bool:
        """Apply an off-thread folder scan result ONLY if it still matches the active generation and path (R6-5)."""
        with self._scan_lock:
            if generation != self._scan_generation:
                return False
        if scan_result.get("cancelled"):
            return False
        if str(raw_dir or "").strip() != str(state.get("model_dir") or "").strip():
            return False
        return self.sync_wizard_state(
            state,
            pf,
            translator=translator,
            folder_scan=scan_result,
            defer_quant_errors=True,
        )

    def inspect_saved_model_state(
        self,
        entry: Any,
        *,
        model_dir: Optional[Path] = None,
        folder_scan: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Resolve validated saved config state or shared folder scan candidate for ``entry`` (L4 / R5-3 / R6-5)."""
        saved_cfg: Optional[Dict[str, Any]] = None
        saved_sha: Optional[str] = None
        folder_quant_id: Optional[str] = None
        folder_quants: Tuple[str, ...] = ()
        if entry is not None and model_dir is None:
            cfg_file = self.paths.managed_configs_dir / f"{entry.model_id}.json"
            loaded = BootstrapRunner._load_existing_config_once(cfg_file, entry, quant_id=None)
            if loaded is not None:
                saved_cfg, saved_sha = loaded
        elif entry is not None and model_dir is not None:
            if folder_scan is not None:
                by_mod = folder_scan.get("by_model")
                if isinstance(by_mod, Mapping) and entry.model_id in by_mod:
                    folder_quant_id, folder_quants = by_mod[entry.model_id]
            else:
                folder_quant_id, folder_quants = self.inspect_model_dir_quant_candidates(entry, model_dir)
        saved_quant_id = BootstrapRunner._resolve_saved_quant_id(entry, saved_cfg)
        saved_context_tokens = BootstrapRunner._resolve_saved_context_tokens(saved_cfg)
        saved_backend = (
            str(saved_cfg.get("backend") or "").strip().lower() or None
            if isinstance(saved_cfg, Mapping)
            else None
        )
        saved_allow_cpu = bool(saved_backend == "cpu")
        effective_context_tokens = (
            int(self.opts.context_tokens)
            if self.opts.context_tokens is not None
            else saved_context_tokens
        )
        effective_backend = (
            str(self.opts.backend).strip().lower()
            if self.opts.backend
            else saved_backend
        )
        effective_allow_cpu = bool(
            self.opts.allow_cpu
            or (not self.opts.backend and saved_allow_cpu)
        )
        default_q = resolve_quant_option(entry, folder_quant_id, saved_quant_id=saved_quant_id)
        default_quant_id = default_q.quant_id if default_q is not None else ""
        return {
            "saved_config": saved_cfg,
            "saved_config_sha": saved_sha,
            "saved_quant_id": saved_quant_id,
            "folder_quant_id": folder_quant_id,
            "folder_quants": folder_quants,
            "saved_context_tokens": saved_context_tokens,
            "saved_backend": saved_backend,
            "saved_allow_cpu": saved_allow_cpu,
            "effective_context_tokens": effective_context_tokens,
            "effective_backend": effective_backend,
            "effective_allow_cpu": effective_allow_cpu,
            "default_quant_id": default_quant_id,
        }

    def resolve_effective_backend_options(self, state: Mapping[str, Any]) -> Tuple[Optional[str], bool]:
        """Resolve ONE backend/allow_cpu pair shared identically by wizard display and submission (L4 / A17 / R6-7).

        Explicit CLI ``--cpu`` persists across source switches, whereas the saved-CPU checkbox
        consent applies strictly to the saved CPU configuration it describes.
        """
        if bool(self.opts.allow_cpu):
            return "cpu", True
        opt_backend = str(self.opts.backend or "").strip().lower() or None
        if bool(state.get("saved_cpu_selected", False)) and bool(state.get("cpu_consent_granted", False)):
            return "cpu", True
        if opt_backend == "cpu":
            return None, False
        return opt_backend, False

    def _saved_config_stat_snapshot(self) -> Dict[str, Tuple[bool, int, int]]:
        snap: Dict[str, Tuple[bool, int, int]] = {}
        for entry in CATALOG:
            cfg_file = self.paths.managed_configs_dir / f"{entry.model_id}.json"
            try:
                if cfg_file.is_file() and not cfg_file.is_symlink():
                    st = cfg_file.stat()
                    snap[entry.model_id] = (True, int(st.st_mtime_ns), int(st.st_size))
                else:
                    snap[entry.model_id] = (False, 0, 0)
            except OSError:
                snap[entry.model_id] = (False, 0, 0)
        return snap

    @staticmethod
    def _folder_pointer_stat(model_dir_raw: str) -> Tuple[str, bool, int, int]:
        clean = str(model_dir_raw or "").strip()
        if not clean:
            return ("", False, 0, 0)
        ptr_p = Path(clean) / ".gguf_file"
        try:
            if ptr_p.is_file() and not ptr_p.is_symlink():
                st = ptr_p.stat()
                return (clean, True, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            pass
        return (clean, False, 0, 0)

    def init_wizard_state(
        self,
        pf: Any,
        *,
        translator: Optional[Translator] = None,
        skip_folder_scan: bool = False,
    ) -> Dict[str, Any]:
        """Initialise wizard model/quant/saved-state/CPU-consent model with canonicalised explicit choices (L4 / R5-3 / R6-7)."""
        norm_opts = normalize_wizard_options(self.opts)
        init_mid = norm_opts.model_id or CATALOG[0].model_id
        explicit_q = norm_opts.quant_id
        state: Dict[str, Any] = {
            "mode": "offline" if norm_opts.from_bundle else "online",
            "index_url": norm_opts.index_url or "",
            "bundle_path": str(norm_opts.from_bundle) if norm_opts.from_bundle else "",
            "model_dir": str(norm_opts.model_dir) if norm_opts.model_dir else "",
            "selected_model_id": init_mid,
            "model_explicit": bool(norm_opts.model_id),
            "folder_family_resolved": False,
            "selected_quant_id": explicit_q or "",
            "explicit_quant_id": explicit_q,
            "quant_overridden": bool(explicit_q),
            "quant_error": None,
            "cli_allow_cpu": bool(norm_opts.allow_cpu),
            "saved_cpu_consent_scope": None,
            "cpu_consent_granted": bool(norm_opts.allow_cpu),
            "saved_cpu_selected": False,
            "cpu_consent_required": False,
            "resolved_backend": None,
            "resolved_allow_cpu": bool(norm_opts.allow_cpu),
            "folder_scan": None,
            "folder_error": None,
            "saved_fingerprints": {},
            "saved_states": {},
            "row_fits": {},
        }
        self.sync_wizard_state(
            state,
            pf,
            translator=translator or self.translator,
            skip_folder_scan=skip_folder_scan,
        )
        return state

    def sync_wizard_state(
        self,
        state: Dict[str, Any],
        pf: Any,
        *,
        translator: Optional[Translator] = None,
        folder_scan: Optional[Mapping[str, Any]] = None,
        skip_folder_scan: bool = False,
        allow_broad_path: bool = False,
        cancel_event: Optional[threading.Event] = None,
        max_depth: Optional[int] = 3,
        defer_quant_errors: bool = False,
    ) -> bool:
        """Refresh saved config or shared single-pass folder quant state, scoped CPU consent, and unified fit estimates (L4 / R5-3 / R6-5 / R6-6 / R6-7 / R7-2)."""
        tr = translator or self.translator
        mdir_raw = str(state.get("model_dir") or "").strip()
        eff_model_dir = Path(mdir_raw) if mdir_raw else None
        raw_mid = str(state.get("selected_model_id") or "").strip()
        cur_entry = resolve_catalog_model(raw_mid) if raw_mid else CATALOG[0]
        state["selected_model_id"] = cur_entry.model_id
        cur_mid = cur_entry.model_id

        prev_mid = cur_mid
        prev_fps = dict(state.get("saved_fingerprints") or {})
        prev_quant = str(state.get("selected_quant_id") or "")
        prev_fits = dict(state.get("row_fits") or {})
        prev_cpu_req = bool(state.get("cpu_consent_required", False))
        prev_cpu_grant = bool(state.get("cpu_consent_granted", False))
        prev_folder_err = state.get("folder_error")
        prev_quant_err = state.get("quant_error")

        # R6-5: Scan a given folder AT MOST ONCE and share results across all 6 catalogue rows!
        eff_scan: Optional[Dict[str, Any]] = None
        if eff_model_dir is not None:
            if folder_scan is not None:
                eff_scan = dict(folder_scan)
            elif skip_folder_scan:
                cached = state.get("folder_scan")
                if isinstance(cached, Mapping) and str(cached.get("raw_path") or "").strip() == mdir_raw:
                    eff_scan = dict(cached)
                else:
                    eff_scan = self._empty_folder_scan(mdir_raw)
            else:
                eff_scan = self.scan_model_dir_once(
                    eff_model_dir,
                    cancel_event=cancel_event,
                    max_depth=max_depth,
                    allow_broad_path=allow_broad_path,
                )
            state["folder_scan"] = eff_scan
            state["folder_error"] = eff_scan.get("pointer_error")
            # L4: When --model was omitted and a folder scan establishes one unambiguous family, adopt it
            # BEFORE checking an explicit --quant override so e.g. a NemoChonk folder + --quant Maya-L
            # never fails prematurely against CATALOG[0] (Qwen)!
            if (
                not state.get("model_explicit", True)
                and eff_scan.get("scanned")
                and not eff_scan.get("cancelled")
            ):
                det_fams = tuple(eff_scan.get("detected_families") or ())
                if len(det_fams) == 1:
                    cur_entry = resolve_catalog_model(det_fams[0])
                    cur_mid = cur_entry.model_id
                    state["selected_model_id"] = cur_mid
                    state["folder_family_resolved"] = True
                else:
                    state["folder_family_resolved"] = False
        else:
            state["folder_scan"] = None
            state["folder_error"] = None
            state["folder_family_resolved"] = False

        new_fps: Dict[str, Tuple[Any, ...]] = {}
        new_states: Dict[str, Dict[str, Any]] = {}
        for entry in CATALOG:
            st = self.inspect_saved_model_state(
                entry,
                model_dir=eff_model_dir,
                folder_scan=eff_scan,
            )
            new_states[entry.model_id] = st
            new_fps[entry.model_id] = (
                st["saved_config_sha"],
                st["saved_quant_id"],
                st["folder_quant_id"],
                st["folder_quants"],
                st["saved_context_tokens"],
                st["saved_backend"],
                st["effective_allow_cpu"],
            )

        cur_st = new_states[cur_mid]
        state["quant_error"] = None
        if not state.get("quant_overridden"):
            state["selected_quant_id"] = cur_st["default_quant_id"]
            state["explicit_quant_id"] = None
        else:
            raw_exp_q = str(state.get("explicit_quant_id") or state.get("selected_quant_id") or "").strip()
            if not raw_exp_q:
                state["quant_overridden"] = False
                state["explicit_quant_id"] = None
                state["selected_quant_id"] = cur_st["default_quant_id"]
            else:
                try:
                    canon_exp_q = canonicalize_quant_id(cur_entry, raw_exp_q)
                    state["selected_quant_id"] = canon_exp_q or cur_st["default_quant_id"]
                    state["explicit_quant_id"] = canon_exp_q
                except ValueError as exc:
                    if eff_model_dir is not None and not state.get("model_explicit", True):
                        if not state.get("folder_family_resolved", False):
                            # L4: Defer family-specific quantisation validation until the supplied folder
                            # establishes its family (preview or final validation).
                            state["explicit_quant_id"] = raw_exp_q
                            state["selected_quant_id"] = raw_exp_q
                        elif defer_quant_errors:
                            state["quant_error"] = str(exc)
                            state["explicit_quant_id"] = raw_exp_q
                            state["selected_quant_id"] = raw_exp_q
                        else:
                            raise
                    else:
                        raise

        # L4 / A17 / R6-7: Scope checkbox consent strictly to the saved CPU configuration (model + config bytes)
        # and source it describes; clear it when switching to a fresh folder or when the saved config changes,
        # while preserving an explicit CLI --cpu opt-in independently!
        opt_backend_clean = str(self.opts.backend or "").strip().lower() or None
        explicit_gpu_override = bool(opt_backend_clean and opt_backend_clean not in ("cpu", "auto"))
        saved_cpu_selected = bool(
            eff_model_dir is None
            and cur_st["saved_allow_cpu"]
            and not explicit_gpu_override
        )
        expected_scope = (
            (cur_mid, cur_st["saved_config_sha"])
            if (saved_cpu_selected and cur_st.get("saved_config_sha"))
            else None
        )
        if expected_scope is None or state.get("saved_cpu_consent_scope") != expected_scope:
            state["saved_cpu_consent_scope"] = None
        cli_allow_cpu = bool(self.opts.allow_cpu)
        state["cli_allow_cpu"] = cli_allow_cpu
        state["saved_cpu_selected"] = saved_cpu_selected
        state["cpu_consent_granted"] = bool(
            cli_allow_cpu
            or (expected_scope is not None and state.get("saved_cpu_consent_scope") == expected_scope)
        )
        eff_backend, eff_allow_cpu = self.resolve_effective_backend_options(state)
        state["cpu_consent_required"] = bool(saved_cpu_selected and not eff_allow_cpu)
        state["resolved_backend"] = eff_backend
        state["resolved_allow_cpu"] = eff_allow_cpu

        fit_opts = BootstrapOptions(
            data_dir=self.paths.data_dir,
            paths=self.paths,
            backend=eff_backend,
            allow_cpu=eff_allow_cpu,
            vram_gb=self.opts.vram_gb,
            context_tokens=self.opts.context_tokens,
            include_vision=self.opts.include_vision,
        )

        new_fits: Dict[str, Dict[str, Any]] = {}
        for entry in CATALOG:
            st = new_states[entry.model_id]
            hw_inputs = resolve_effective_hardware_inputs(
                fit_opts,
                pf,
                saved_config=st["saved_config"],
            )
            if entry.model_id == cur_mid and state.get("quant_overridden"):
                cand_row_q = state["explicit_quant_id"]
                try:
                    row_quant_q = canonicalize_quant_id(entry, cand_row_q) if cand_row_q else st["folder_quant_id"]
                except ValueError:
                    row_quant_q = st["folder_quant_id"]
            else:
                row_quant_q = st["folder_quant_id"]
            new_fits[entry.model_id] = compute_wizard_entry_fit(
                entry,
                quant_id=row_quant_q,
                saved_quant_id=st["saved_quant_id"],
                vram_gb=hw_inputs["vram_gb"],
                vram_known=hw_inputs["vram_known"],
                cpu_only=hw_inputs["cpu_only"],
                ram_gb=hw_inputs["ram_gb"],
                context_tokens=st["effective_context_tokens"],
                include_vision=self.opts.include_vision,
                translator=tr,
            )

        state["saved_fingerprints"] = new_fps
        state["saved_states"] = new_states
        state["row_fits"] = new_fits

        changed = (
            cur_mid != prev_mid
            or new_fps != prev_fps
            or str(state.get("selected_quant_id") or "") != prev_quant
            or new_fits != prev_fits
            or bool(state.get("cpu_consent_required", False)) != prev_cpu_req
            or bool(state.get("cpu_consent_granted", False)) != prev_cpu_grant
            or state.get("folder_error") != prev_folder_err
            or state.get("quant_error") != prev_quant_err
        )
        return changed

    def set_model_dir(
        self,
        state: Dict[str, Any],
        model_dir: Optional[Any],
        pf: Any,
        *,
        translator: Optional[Translator] = None,
        skip_folder_scan: bool = False,
    ) -> bool:
        """Update the folder path, clearing stale scan data, invalidating pending validation, and clearing saved-CPU consent (R6-5 / R6-7 / R8-1)."""
        new_dir = str(model_dir or "").strip()
        if new_dir != str(state.get("model_dir") or "").strip():
            self.invalidate_pending_install()
            state["folder_scan"] = None
            state["folder_error"] = None
            state["folder_family_resolved"] = False
            state["quant_error"] = None
        state["model_dir"] = new_dir
        if new_dir:
            state["saved_cpu_consent_scope"] = None
        return self.sync_wizard_state(
            state,
            pf,
            translator=translator,
            skip_folder_scan=skip_folder_scan,
        )

    def select_model(
        self,
        state: Dict[str, Any],
        model_id: str,
        pf: Any,
        *,
        translator: Optional[Translator] = None,
        skip_folder_scan: bool = False,
    ) -> bool:
        """Select a catalog model (canonicalising aliases), clear quant override, and reset saved-CPU checkbox consent."""
        self.invalidate_pending_install()
        entry = resolve_catalog_model(model_id)
        state["selected_model_id"] = entry.model_id
        state["model_explicit"] = True
        state["folder_family_resolved"] = False
        state["quant_overridden"] = False
        state["explicit_quant_id"] = None
        state["quant_error"] = None
        state["saved_cpu_consent_scope"] = None
        state["cpu_consent_granted"] = bool(self.opts.allow_cpu)
        return self.sync_wizard_state(
            state,
            pf,
            translator=translator,
            folder_scan=(state.get("folder_scan") if state.get("model_dir") else None),
            skip_folder_scan=skip_folder_scan,
        )

    def select_quant(
        self,
        state: Dict[str, Any],
        quant_id: str,
        pf: Any,
        *,
        translator: Optional[Translator] = None,
    ) -> bool:
        """Record a canonicalised explicit user quantisation choice and refresh the hardware fit estimate (L4 / R5-3)."""
        self.invalidate_pending_install()
        cur_mid = str(state.get("selected_model_id") or CATALOG[0].model_id)
        cur_entry = resolve_catalog_model(cur_mid)
        q_clean = str(quant_id or "").strip()
        canon_q = canonicalize_quant_id(cur_entry, q_clean) if q_clean else None
        state["model_explicit"] = True
        state["quant_overridden"] = bool(canon_q)
        state["explicit_quant_id"] = canon_q
        state["selected_quant_id"] = canon_q or ""
        state["quant_error"] = None
        return self.sync_wizard_state(
            state,
            pf,
            translator=translator,
            folder_scan=(state.get("folder_scan") if state.get("model_dir") else None),
        )

    def set_cpu_consent(
        self,
        state: Dict[str, Any],
        granted: bool,
        pf: Any,
        *,
        translator: Optional[Translator] = None,
    ) -> bool:
        """Record explicit checkbox consent scoped strictly to the current saved CPU config (L4 / A17 / R6-7)."""
        self.invalidate_pending_install()
        cur_mid = str(state.get("selected_model_id") or CATALOG[0].model_id)
        mdir_raw = str(state.get("model_dir") or "").strip()
        cur_st = (state.get("saved_states") or {}).get(cur_mid) or {}
        if granted and not mdir_raw and cur_st.get("saved_allow_cpu") and cur_st.get("saved_config_sha"):
            state["saved_cpu_consent_scope"] = (cur_mid, cur_st["saved_config_sha"])
        else:
            state["saved_cpu_consent_scope"] = None
        return self.sync_wizard_state(
            state,
            pf,
            translator=translator,
            folder_scan=(state.get("folder_scan") if mdir_raw else None),
        )

    @staticmethod
    def snapshot_displayed_confirmation(state: Mapping[str, Any]) -> Dict[str, Any]:
        """Capture the exact model, folder, quantisation, memory estimate, backend, and saved-config digest shown to the user (R5-3 / R8-1)."""
        cur_mid = str(state.get("selected_model_id") or CATALOG[0].model_id)
        row_fit = (state.get("row_fits") or {}).get(cur_mid) or {}
        cur_st = (state.get("saved_states") or {}).get(cur_mid) or {}
        saved_cfg = cur_st.get("saved_config") if isinstance(cur_st.get("saved_config"), Mapping) else None
        return {
            "model_id": cur_mid,
            "model_dir": str(state.get("model_dir") or "").strip(),
            "quant_id": str(state.get("selected_quant_id") or ""),
            "fit_quant_id": str(row_fit.get("quant_id") or ""),
            "total_gb": row_fit.get("total_gb"),
            "fit": str(row_fit.get("fit") or ""),
            "cpu_only": bool(row_fit.get("cpu_only", False)),
            "resolved_backend": state.get("resolved_backend"),
            "resolved_allow_cpu": bool(state.get("resolved_allow_cpu", False)),
            "saved_config_sha": cur_st.get("saved_config_sha"),
            "saved_model_path": str(saved_cfg.get("model_path") or "").strip() if saved_cfg is not None else "",
            "saved_quant_id": cur_st.get("saved_quant_id"),
            "folder_quant_id": cur_st.get("folder_quant_id"),
            "folder_quants": tuple(cur_st.get("folder_quants") or ()),
        }

    def build_submit_options(self, state: Mapping[str, Any]) -> BootstrapOptions:
        """Build ``BootstrapOptions`` using the exact resolved quant, backend, source, confirmed saved digest, scoped CPU consent, and explicit pins (M1 / L4 / R5-3 / R6-7 / R7-2)."""
        is_off = str(state.get("mode") or "online") == "offline"
        idx_raw = str(state.get("index_url") or "").strip()
        bundle_raw = str(state.get("bundle_path") or "").strip()
        mdir_raw = str(state.get("model_dir") or "").strip()
        cur_mid = resolve_catalog_model(str(state.get("selected_model_id") or self.opts.model_id or CATALOG[0].model_id)).model_id
        cur_st = (state.get("saved_states") or {}).get(cur_mid) or {}
        # L4: Keep model_id=None when a folder target was supplied without --model and family is not yet resolved.
        submit_model_id: Optional[str] = (
            None
            if (mdir_raw and not state.get("model_explicit", True) and not state.get("folder_family_resolved", False))
            else cur_mid
        )
        # R5-3 / R7-2: Omit quant_id for untouched validated saved-state reuse AND require a positive
        # folder match before binding a quantisation for an existing folder (never turning an unconfirmed
        # catalog recommendation into a binding exact filter!).
        has_validated_saved_reuse = bool(not mdir_raw and cur_st.get("saved_config") is not None)
        submitted_quant: Optional[str] = None
        if state.get("quant_overridden"):
            q_val = str(state.get("explicit_quant_id") or state.get("selected_quant_id") or "").strip()
            submitted_quant = q_val or None
        elif has_validated_saved_reuse:
            submitted_quant = None
        elif mdir_raw:
            f_quant = str(cur_st.get("folder_quant_id") or "").strip()
            submitted_quant = f_quant or None
        else:
            q_val = str(state.get("selected_quant_id") or "").strip()
            submitted_quant = q_val or None
        eff_backend, eff_allow_cpu = self.resolve_effective_backend_options(state)

        # R5-3: Bind confirmed (model_id, saved_config_sha, effective_quant_id) whenever a validated saved
        # config is being reused (including when saved quantisation was automatic).
        confirmed_saved: Optional[Tuple[str, str, Optional[str]]] = None
        if (
            has_validated_saved_reuse
            and cur_st.get("saved_config_sha")
            and (not state.get("quant_overridden") or submitted_quant == cur_st.get("saved_quant_id"))
        ):
            eff_conf_q = (
                str(state.get("selected_quant_id") or cur_st.get("saved_quant_id") or cur_st.get("default_quant_id") or "").strip()
                or None
            )
            confirmed_saved = (cur_mid, str(cur_st["saved_config_sha"]), eff_conf_q)

        # R6-7: Carry saved_cpu_consent_scope = (model_id, saved_config_sha) independently from explicit CLI --cpu!
        cpu_consent_scope: Optional[Tuple[str, str]] = None
        if (
            not bool(self.opts.allow_cpu)
            and bool(state.get("saved_cpu_selected", False))
            and isinstance(state.get("saved_cpu_consent_scope"), tuple)
            and len(state["saved_cpu_consent_scope"]) == 2
        ):
            cpu_consent_scope = (
                str(state["saved_cpu_consent_scope"][0]),
                str(state["saved_cpu_consent_scope"][1]),
            )

        raw_opts = BootstrapOptions(
            data_dir=self.paths.data_dir,
            paths=self.paths,
            index_url=None if is_off else (idx_raw or self.opts.index_url),
            from_bundle=Path(bundle_raw) if is_off and bundle_raw else None,
            model_dir=Path(mdir_raw) if mdir_raw else None,
            model_id=submit_model_id,
            quant_id=submitted_quant,
            packs=self.opts.packs,
            modules=self.opts.modules,
            version=self.opts.version,
            public_key=self.opts.public_key,
            expected_repo=self.opts.expected_repo,
            production=self.opts.production,
            allow_loopback_urls=self.opts.allow_loopback_urls,
            probe_binary=self.opts.probe_binary,
            min_free_disk_gb=self.opts.min_free_disk_gb,
            approved_revisions=self.opts.approved_revisions,
            discover_official_if_unset=(False if is_off else self.opts.discover_official_if_unset),
            repo_api_url=self.opts.repo_api_url,
            releases_api_url=self.opts.releases_api_url,
            dry_run=self.opts.dry_run,
            require_model_selection=self.opts.require_model_selection,
            defer_selection_until_loaded=self.opts.defer_selection_until_loaded,
            backend=eff_backend,
            allow_cpu=eff_allow_cpu,
            vram_gb=self.opts.vram_gb,
            context_tokens=self.opts.context_tokens,
            gpus=self.opts.gpus,
            model_settings=self.opts.model_settings,
            include_vision=self.opts.include_vision,
            download_weights=bool(not is_off and not mdir_raw and not confirmed_saved),
            include_drafter=state.get("include_drafter"),
            confirmed_saved_config=confirmed_saved,
            saved_cpu_consent_scope=cpu_consent_scope,
        )
        return raw_opts if is_off else normalize_wizard_options(raw_opts)

    def prepare_submission(
        self,
        state: Dict[str, Any],
        pf: Any,
        *,
        confirmed_snapshot: Optional[Mapping[str, Any]] = None,
        translator: Optional[Translator] = None,
        cancel_event: Optional[threading.Event] = None,
        allow_broad_path: bool = False,
        complete_incomplete_scan: bool = True,
    ) -> Tuple[Optional[BootstrapOptions], Optional[BootstrapResult]]:
        """Revalidate the confirmed folder/config against the displayed snapshot (R5-3 / R6-5 / R6-6 / R7-2).

        - Preserves the broad-path guard (filesystem root / home / system dirs) by default.
        - Returns ``(None, BootstrapResult(mode="cancelled", ...))`` if cancelled during validation.
        - Returns ``(None, BootstrapResult(mode="config", ...))`` for controlled pointer, broad-path,
          or unresolved incomplete-scan errors (never binding a fallback quantisation from an incomplete scan).
        - Returns ``(None, BootstrapResult(mode="confirm_changed", ...))`` if the folder or saved
          configuration changed the displayed quantisation, memory estimate, or backend so the user
          must confirm the updated selection rather than silently installing a different quantisation.
        """
        tr = translator or self.translator
        before = dict(confirmed_snapshot) if confirmed_snapshot is not None else self.snapshot_displayed_confirmation(state)
        try:
            self.sync_wizard_state(
                state,
                pf,
                translator=tr,
                folder_scan=None,
                skip_folder_scan=False,
                allow_broad_path=allow_broad_path,
                cancel_event=cancel_event,
            )
            # R7-2: If depth pruning hid deeper weights without a resolving pointer, finish cancellable
            # discovery (still enforcing max_entries and broad-path guard) before making any default binding.
            cur_scan_chk = state.get("folder_scan") if isinstance(state.get("folder_scan"), Mapping) else {}
            cur_mid_chk = str(state.get("selected_model_id") or CATALOG[0].model_id)
            cur_st_chk = (state.get("saved_states") or {}).get(cur_mid_chk) or {}
            if (
                complete_incomplete_scan
                and str(state.get("model_dir") or "").strip()
                and cur_scan_chk.get("depth_pruned")
                and not cur_scan_chk.get("entry_capped")
                and not cur_scan_chk.get("unreadable_subtree")
                and not cur_scan_chk.get("cancelled")
                and not cur_st_chk.get("folder_quant_id")
                and not state.get("quant_overridden")
            ):
                self.sync_wizard_state(
                    state,
                    pf,
                    translator=tr,
                    folder_scan=None,
                    skip_folder_scan=False,
                    allow_broad_path=allow_broad_path,
                    cancel_event=cancel_event,
                    max_depth=None,
                )
        except (RetiredModelError, ValueError) as exc:
            return None, BootstrapResult(
                ok=False,
                mode="catalog",
                data_dir=self.paths.data_dir,
                error=str(exc),
                recovery_hint="Select a supported model and quantisation, then click Install again.",
            )
        except Exception as exc:
            return None, BootstrapResult(
                ok=False,
                mode="config",
                data_dir=self.paths.data_dir,
                error=str(exc),
                recovery_hint="Fix the model folder or configuration and click Install again.",
            )

        cur_scan = state.get("folder_scan") if isinstance(state.get("folder_scan"), Mapping) else {}
        if (cancel_event is not None and cancel_event.is_set()) or cur_scan.get("cancelled"):
            return None, BootstrapResult(
                ok=False,
                mode="cancelled",
                data_dir=self.paths.data_dir,
                cancelled=True,
                error="Installation validation was cancelled by the user.",
                recovery_hint="Click Install again when ready.",
            )

        if state.get("quant_error"):
            return None, BootstrapResult(
                ok=False,
                mode="catalog",
                data_dir=self.paths.data_dir,
                error=str(state["quant_error"]),
                recovery_hint="Select a supported model and quantisation, then click Install again.",
            )

        if cur_scan.get("skipped_broad_path"):
            return None, BootstrapResult(
                ok=False,
                mode="config",
                data_dir=self.paths.data_dir,
                error=(
                    f"Selected model folder {state.get('model_dir')!r} is too broad "
                    "(filesystem root, user home, or system directory); choose a specific model folder."
                ),
                recovery_hint="Select the folder that directly contains your model weights.",
            )

        folder_err = state.get("folder_error")
        if folder_err:
            return None, BootstrapResult(
                ok=False,
                mode="config",
                data_dir=self.paths.data_dir,
                error=str(folder_err),
                recovery_hint="Fix or remove the invalid .gguf_file pointer, then click Install again.",
            )

        cur_mid = str(state.get("selected_model_id") or CATALOG[0].model_id)
        cur_st = (state.get("saved_states") or {}).get(cur_mid) or {}
        if (
            str(state.get("model_dir") or "").strip()
            and (cur_scan.get("incomplete") or cur_scan.get("truncated"))
            and not cur_st.get("folder_quant_id")
            and not state.get("quant_overridden")
        ):
            return None, BootstrapResult(
                ok=False,
                mode="config",
                data_dir=self.paths.data_dir,
                error=(
                    f"Model folder scan for {state.get('model_dir')!r} was incomplete (unreadable subtree, too many entries, "
                    "or nested directories) and did not confirm an available quantisation; choose a narrower readable model folder."
                ),
                recovery_hint="Select the specific folder containing the model weight file(s) or choose a quantisation explicitly.",
            )

        after = self.snapshot_displayed_confirmation(state)
        target_changed = (
            before.get("model_id") != after.get("model_id")
            or before.get("model_dir") != after.get("model_dir")
        )
        saved_file_changed = (
            not str(state.get("model_dir") or "").strip()
            and (
                before.get("saved_config_sha") != after.get("saved_config_sha")
                or before.get("saved_model_path") != after.get("saved_model_path")
                or before.get("saved_quant_id") != after.get("saved_quant_id")
            )
        )
        changed_keys = (
            before.get("quant_id") != after.get("quant_id")
            or before.get("fit_quant_id") != after.get("fit_quant_id")
            or before.get("total_gb") != after.get("total_gb")
            or before.get("fit") != after.get("fit")
            or before.get("cpu_only") != after.get("cpu_only")
            or before.get("resolved_backend") != after.get("resolved_backend")
            or before.get("resolved_allow_cpu") != after.get("resolved_allow_cpu")
        )
        if target_changed or saved_file_changed or changed_keys:
            old_q = before.get("quant_id") or before.get("fit_quant_id") or "default"
            new_q = after.get("quant_id") or after.get("fit_quant_id") or "default"
            return None, BootstrapResult(
                ok=False,
                mode="confirm_changed",
                data_dir=self.paths.data_dir,
                error=(
                    f"Displayed selection, saved configuration, or estimate changed before install ({old_q} -> {new_q}); "
                    "review the updated selection and click Install again to confirm."
                ),
                recovery_hint="Confirm the updated selection and memory estimate before installing.",
            )

        try:
            run_opts = self.build_submit_options(state)
        except (RetiredModelError, ValueError) as exc:
            return None, BootstrapResult(
                ok=False,
                mode="catalog",
                data_dir=self.paths.data_dir,
                error=str(exc),
                recovery_hint="Select a supported model and quantisation, then click Install again.",
            )
        return run_opts, None

    def cancel_active_install(self) -> None:
        """Cancel any active off-thread Install validation or bootstrap execution (R6-5 / R8-1)."""
        self.invalidate_pending_install()
        self.runner.cancel()

    def accept_install_validation_failure(
        self,
        state: Dict[str, Any],
        pf: Any,
        *,
        generation: int,
        updated_state: Mapping[str, Any],
        error_result: Optional[BootstrapResult],
        translator: Optional[Translator] = None,
    ) -> bool:
        """Apply an off-thread Install validation failure ONLY if generation and target still match current state (R8-1)."""
        _ = (pf, error_result, translator)
        with self._install_lock:
            if generation != self._install_generation:
                return False
        cur_dir = str(state.get("model_dir") or "").strip()
        upd_dir = str(updated_state.get("model_dir") or "").strip()
        cur_mode = str(state.get("mode") or "").strip()
        upd_mode = str(updated_state.get("mode") or "").strip()
        if upd_dir != cur_dir or upd_mode != cur_mode:
            return False
        cur_mid = str(state.get("selected_model_id") or "").strip()
        upd_mid = str(updated_state.get("selected_model_id") or "").strip()
        if upd_mid != cur_mid:
            # Permit accepting an inferred folder family update only when the user had not chosen an explicit model.
            if state.get("model_explicit", True) or not updated_state.get("folder_family_resolved", False):
                return False
        state.clear()
        state.update(copy.deepcopy(dict(updated_state)))
        return True

    def start_install_async(
        self,
        state: Mapping[str, Any],
        pf: Any,
        *,
        confirmed_snapshot: Optional[Mapping[str, Any]] = None,
        on_progress: Optional[Callable[[str, float, str], None]] = None,
        on_validation_failed: Optional[Callable[[Dict[str, Any], BootstrapResult], None]] = None,
        on_done: Optional[Callable[[BootstrapResult], None]] = None,
        translator: Optional[Translator] = None,
    ) -> threading.Thread:
        """Run final Install folder validation AND bootstrap strictly OFF the Tk event thread (R6-5 / R8-1).

        Zero synchronous folder walks occur on the caller thread. Initializes ONE shared cancellation
        controller before starting the worker and keeps it active through runner execution (no reset gap),
        tagged with a monotonic validation generation so late results can never overwrite a newer selection.
        """
        tr = translator or self.translator
        before_snap = dict(confirmed_snapshot) if confirmed_snapshot is not None else self.snapshot_displayed_confirmation(state)
        work_state: Dict[str, Any] = copy.deepcopy(dict(state))
        op_cancel = DownloadCancelController()
        if self._closing:
            op_cancel.cancel(wait=False)
        with self._install_lock:
            self._install_generation += 1
            install_gen = self._install_generation
            self._last_install_generation = install_gen
            self._install_cancel_event = op_cancel.event
            self.runner.cancel_controller = op_cancel

        def _is_superseded() -> bool:
            with self._install_lock:
                return install_gen != self._install_generation

        def _work() -> None:
            try:
                run_opts, pre_err = self.prepare_submission(
                    work_state,
                    pf,
                    confirmed_snapshot=before_snap,
                    translator=tr,
                    cancel_event=op_cancel.event,
                    allow_broad_path=False,
                    complete_incomplete_scan=True,
                )
            except Exception as exc:
                run_opts = None
                pre_err = BootstrapResult(
                    ok=False,
                    mode="config",
                    data_dir=self.paths.data_dir,
                    error=str(exc),
                    recovery_hint="Check the selected folder or configuration and try again.",
                )

            if (op_cancel.is_cancelled or _is_superseded()) and (pre_err is None or not pre_err.cancelled):
                pre_err = BootstrapResult(
                    ok=False,
                    mode="cancelled",
                    data_dir=self.paths.data_dir,
                    cancelled=True,
                    error="Installation was cancelled by the user.",
                    recovery_hint="Click Install again when ready.",
                )
                run_opts = None

            if pre_err is not None or run_opts is None:
                err_res = pre_err or BootstrapResult(
                    ok=False,
                    mode="config",
                    data_dir=self.paths.data_dir,
                    error="Setup validation failed.",
                )
                if on_validation_failed is not None:
                    on_validation_failed(work_state, err_res)
                else:
                    self._event_queue.put(("validation_failed", (install_gen, work_state, err_res)))
                return

            try:
                res = self.runner.run(run_opts, progress=on_progress, reset_cancel=False)
            except Exception as exc:
                res = BootstrapResult(
                    ok=False,
                    mode="error",
                    data_dir=self.paths.data_dir,
                    error=str(exc),
                    recovery_hint="Check settings or folder state and click Retry.",
                )
            if on_done is not None:
                on_done(res)
            else:
                self._event_queue.put(("done", (install_gen, res)))

        th = threading.Thread(target=_work, name="maya-gui-bootstrap", daemon=False)
        self._worker = th
        th.start()
        return th

    def submit_wizard(
        self,
        state: Dict[str, Any],
        pf: Optional[Any] = None,
        *,
        progress: Optional[Any] = None,
    ) -> BootstrapResult:
        """Revalidate confirmed state and execute bootstrap using the exact wizard submission options (L4 / R5-3 / R6-5 / R6-6)."""
        eff_pf = pf if pf is not None else run_preflight(self.paths, min_free_disk_gb=self.opts.min_free_disk_gb)
        op_cancel = DownloadCancelController()
        with self._install_lock:
            self._install_generation += 1
            self._last_install_generation = self._install_generation
            self._install_cancel_event = op_cancel.event
            self.runner.cancel_controller = op_cancel
        run_opts, pre_err = self.prepare_submission(
            state,
            eff_pf,
            translator=self.translator,
            cancel_event=op_cancel.event,
        )
        if pre_err is not None or run_opts is None:
            self.result = pre_err or BootstrapResult(
                ok=False,
                mode="config",
                data_dir=self.paths.data_dir,
                error="Setup validation did not produce runnable options.",
            )
            return self.result
        self.result = self.runner.run(run_opts, progress=progress, reset_cancel=False)
        if not self.result.ok and self.result.mode == "confirm_changed" and not str(state.get("model_dir") or "").strip():
            self.sync_wizard_state(state, eff_pf, translator=self.translator, skip_folder_scan=True)
        return self.result

    def run_tk(self) -> BootstrapResult:
        import tkinter as tk
        from tkinter import filedialog, ttk

        tr_holder: Dict[str, Translator] = {"tr": self.translator}

        def _t(key: str, **kw: Any) -> str:
            return tr_holder["tr"].t(key, **kw)

        root = tk.Tk()
        root.title(_t("setup.title"))
        root.geometry("920x780")
        root.minsize(780, 620)
        root.configure(bg=THEME["bg"])
        btn_row = tk.Frame(root, name="actions", bg=THEME["bg"], padx=20, pady=12)
        btn_row.pack(side="bottom", fill="x")
        footer = tk.Frame(root, bg=THEME["bg"], padx=20)
        footer.pack(side="bottom", fill="x")

        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Maya.Horizontal.TProgressbar",
            troughcolor=THEME["surface"],
            background=THEME["accent"],
            bordercolor=THEME["border"],
            lightcolor=THEME["accent_soft"],
            darkcolor=THEME["accent"],
        )

        pf = run_preflight(self.paths, min_free_disk_gb=self.opts.min_free_disk_gb)

        # Header with live language selector (3A)
        header = tk.Frame(root, bg=THEME["surface"], padx=20, pady=14)
        header.pack(fill="x")
        header_top = tk.Frame(header, bg=THEME["surface"])
        header_top.pack(fill="x")
        tk.Label(
            header_top,
            text="MayaEngine v2.0.4",
            font=("Segoe UI", 16, "bold"),
            fg=THEME["fg"],
            bg=THEME["surface"],
        ).pack(side="left", anchor="w")

        lang_frame = tk.Frame(header_top, bg=THEME["surface"])
        lang_frame.pack(side="right", anchor="e")
        lang_lbl_var = tk.StringVar(value=_t("setup.language"))
        tk.Label(
            lang_frame,
            textvariable=lang_lbl_var,
            font=("Segoe UI", 9),
            fg=THEME["muted"],
            bg=THEME["surface"],
        ).pack(side="left", padx=(0, 6))
        lang_labels = [LOCALE_AUTONYMS[tag] for tag in SUPPORTED_LOCALES]
        label_to_tag = {LOCALE_AUTONYMS[tag]: tag for tag in SUPPORTED_LOCALES}
        lang_choice_var = tk.StringVar(value=LOCALE_AUTONYMS.get(self.translator.tag, LOCALE_AUTONYMS["en"]))
        lang_combo = ttk.Combobox(
            lang_frame,
            textvariable=lang_choice_var,
            values=lang_labels,
            state="readonly",
            width=20,
        )
        lang_combo.pack(side="left")

        hw_var = tk.StringVar()
        tk.Label(
            header,
            textvariable=hw_var,
            font=("Segoe UI", 9),
            fg=THEME["muted"],
            bg=THEME["surface"],
            wraplength=740,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        middle = tk.Frame(root, bg=THEME["bg"])
        middle.pack(fill="both", expand=True)
        canvas = tk.Canvas(middle, bg=THEME["bg"], highlightthickness=0, yscrollincrement=24)
        scrollbar = ttk.Scrollbar(middle, orient="vertical", command=canvas.yview)
        scrollbar.pack(side="right", fill="y")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(canvas, bg=THEME["bg"], padx=20, pady=12)
        window = canvas.create_window(0, 0, anchor="nw", window=body)
        body.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda ev: canvas.itemconfigure(window, width=ev.width))

        def _scroll(event: Any) -> None:
            if isinstance(event.widget, ttk.Combobox) or body.winfo_reqheight() <= canvas.winfo_height():
                return
            direction = -1 if event.num == 4 or (event.num != 5 and event.delta > 0) else 1
            canvas.yview_scroll(direction * 3, "units")

        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind(sequence, _scroll, add="+")

        # Source mode (Online / Offline bundle / Local model folder)
        src_card = tk.Frame(body, bg=THEME["card"], padx=14, pady=10, highlightbackground=THEME["border"], highlightthickness=1)
        src_card.pack(fill="x", pady=(0, 10))
        src_title_var = tk.StringVar()
        tk.Label(
            src_card,
            textvariable=src_title_var,
            font=("Segoe UI", 10, "bold"),
            fg=THEME["accent_soft"],
            bg=THEME["card"],
        ).pack(anchor="w")

        norm_init_opts = normalize_wizard_options(self.opts)
        mode_var = tk.StringVar(value="offline" if norm_init_opts.from_bundle else "online")
        index_var = tk.StringVar(value=norm_init_opts.index_url or "")
        bundle_var = tk.StringVar(value=str(norm_init_opts.from_bundle) if norm_init_opts.from_bundle else "")
        model_dir_var = tk.StringVar(value=str(norm_init_opts.model_dir) if norm_init_opts.model_dir else "")

        mode_row = tk.Frame(src_card, bg=THEME["card"])
        mode_row.pack(fill="x", pady=(6, 4))
        online_radio_var = tk.StringVar()
        offline_radio_var = tk.StringVar()
        mode_radios: List[tk.Radiobutton] = []
        for val, tvar in (("online", online_radio_var), ("offline", offline_radio_var)):
            rb_mode = tk.Radiobutton(
                mode_row,
                textvariable=tvar,
                variable=mode_var,
                value=val,
                fg=THEME["fg"],
                bg=THEME["card"],
                selectcolor=THEME["surface"],
                activebackground=THEME["card"],
                activeforeground=THEME["accent_soft"],
            )
            rb_mode.pack(side="left", padx=(0, 16))
            mode_radios.append(rb_mode)

        def _browse_bundle() -> None:
            chosen = filedialog.askopenfilename(
                title=_t("setup.select"),
                filetypes=[(_t("setup.bundleType"), "*.zip"), (_t("setup.files"), "*.*")],
            )
            if chosen:
                bundle_var.set(chosen)
                mode_var.set("offline")

        def _browse_model_dir() -> None:
            chosen = filedialog.askdirectory(title=_t("setup.selectFolder"))
            if chosen:
                model_dir_var.set(chosen)
                _trigger_async_folder_scan()

        def _browse_gguf() -> None:
            chosen = filedialog.askopenfilename(parent=root, title="GGUF", filetypes=[("GGUF", "*.gguf")])
            if chosen:
                model_dir_var.set(chosen)
                _trigger_async_folder_scan()

        # Grid layout replaces fixed width=14 columns so longer translated labels never clip!
        src_grid = tk.Frame(src_card, bg=THEME["card"])
        src_grid.pack(fill="x", pady=(2, 0))
        src_grid.columnconfigure(1, weight=1)

        bundle_lbl_var = tk.StringVar()
        browse_btn_var = tk.StringVar()
        mdir_lbl_var = tk.StringVar()
        folder_btn_var = tk.StringVar()

        tk.Label(src_grid, textvariable=bundle_lbl_var, anchor="w", fg=THEME["muted"], bg=THEME["card"]).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=2
        )
        src_entry = tk.Entry(
            src_grid,
            textvariable=bundle_var if mode_var.get() == "offline" else index_var,
            bg=THEME["surface"],
            fg=THEME["fg"],
            insertbackground=THEME["fg"],
            relief="flat",
        )
        src_entry.grid(row=0, column=1, sticky="ew", padx=(0, 6), pady=2)
        browse_bundle_btn = tk.Button(
            src_grid,
            textvariable=browse_btn_var,
            command=_browse_bundle,
            bg=THEME["surface"],
            fg=THEME["fg"],
            activebackground=THEME["accent"],
            relief="flat",
            padx=8,
        )
        browse_bundle_btn.grid(row=0, column=2, sticky="e", pady=2)

        def _sync_entry(*_: Any) -> None:
            src_entry.configure(textvariable=bundle_var if mode_var.get() == "offline" else index_var)

        mode_var.trace_add("write", _sync_entry)

        tk.Label(src_grid, textvariable=mdir_lbl_var, anchor="w", fg=THEME["muted"], bg=THEME["card"]).grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=(4, 0)
        )
        mdir_entry = tk.Entry(
            src_grid,
            textvariable=model_dir_var,
            bg=THEME["surface"],
            fg=THEME["fg"],
            insertbackground=THEME["fg"],
            relief="flat",
        )
        mdir_entry.grid(row=1, column=1, sticky="ew", padx=(0, 6), pady=(4, 0))
        browse_folder_btn = tk.Button(
            src_grid,
            textvariable=folder_btn_var,
            command=_browse_model_dir,
            bg=THEME["surface"],
            fg=THEME["fg"],
            activebackground=THEME["accent"],
            relief="flat",
            padx=8,
        )
        browse_folder_btn.grid(row=1, column=2, sticky="e", pady=(4, 0))
        browse_file_btn = tk.Button(src_grid, text=".gguf", command=_browse_gguf, bg=THEME["surface"],
                                    fg=THEME["fg"], activebackground=THEME["accent"], relief="flat", padx=8)
        browse_file_btn.grid(row=1, column=3, sticky="e", padx=(6, 0), pady=(4, 0))

        # Strict 6-model catalog selector
        cat_card = tk.Frame(body, bg=THEME["card"], padx=14, pady=10, highlightbackground=THEME["border"], highlightthickness=1)
        cat_card.pack(fill="both", expand=True, pady=(0, 10))
        models_title_var = tk.StringVar()
        tk.Label(
            cat_card,
            textvariable=models_title_var,
            font=("Segoe UI", 10, "bold"),
            fg=THEME["accent_soft"],
            bg=THEME["card"],
        ).pack(anchor="w")

        wiz_state = self.init_wizard_state(pf, translator=tr_holder["tr"], skip_folder_scan=True)
        selected_model = tk.StringVar(value=wiz_state["selected_model_id"])
        selected_quant = tk.StringVar(value=wiz_state["selected_quant_id"])
        model_row_vars: List[Tuple[Any, tk.StringVar]] = []
        model_radios: List[tk.Radiobutton] = []
        for entry in CATALOG:
            m_var = tk.StringVar()
            model_row_vars.append((entry, m_var))
            rb_mod = tk.Radiobutton(
                cat_card,
                textvariable=m_var,
                variable=selected_model,
                value=entry.model_id,
                fg=THEME["fg"],
                bg=THEME["card"],
                selectcolor=THEME["surface"],
                activebackground=THEME["card"],
                activeforeground=THEME["accent_soft"],
                anchor="w",
                justify="left",
                wraplength=710,
            )
            rb_mod.pack(fill="x", pady=1)
            model_radios.append(rb_mod)

        quant_row = tk.Frame(cat_card, bg=THEME["card"])
        quant_row.pack(fill="x", pady=(4, 2))
        quant_lbl_var = tk.StringVar()
        tk.Label(quant_row, textvariable=quant_lbl_var, anchor="w", fg=THEME["muted"], bg=THEME["card"]).pack(side="left", padx=(0, 8))
        quant_menu = ttk.Combobox(quant_row, textvariable=selected_quant, state="readonly", width=26)
        quant_menu.pack(side="left")
        source_summary = tk.StringVar()
        tk.Label(cat_card, textvariable=source_summary, fg=THEME["accent_soft"], bg=THEME["card"],
                 wraplength=690, justify="left").pack(anchor="w", pady=3)
        dflash_var = tk.BooleanVar(value=False)
        dflash_chk = tk.Checkbutton(cat_card, text="DFlash2 (CC BY-NC-ND 4.0)", variable=dflash_var,
                                    bg=THEME["card"], fg=THEME["fg"], selectcolor=THEME["surface"])

        def _show_source(*_: Any) -> None:
            mid = wiz_state["selected_model_id"]
            cur = wiz_state["saved_states"][mid]
            quant = wiz_state["selected_quant_id"]
            dflash_chk.pack_forget()
            if model_dir_var.get().strip():
                source_summary.set(_t("setup.localWeights"))
            elif mode_var.get() == "offline" or (cur.get("saved_config") and
                    (not wiz_state["quant_overridden"] or quant == cur.get("saved_quant_id"))):
                source_summary.set("")
            elif not wiz_state.get("quant_error"):
                if mid == "glm53":
                    dflash_chk.pack(anchor="w")
                plan = plan_download(mid, quant, vision=self.opts.include_vision is not False,
                                     drafter=dflash_var.get() if mid == "glm53" else None)
                source_summary.set(_t("setup.downloadWeights", gb=f"{plan.size / 1e9:.2f}"))

        mode_var.trace_add("write", _show_source)
        dflash_var.trace_add("write", _show_source)

        cpu_consent_row = tk.Frame(cat_card, bg=THEME["card"])
        cpu_consent_var = tk.BooleanVar(value=bool(wiz_state["cpu_consent_granted"]))
        cpu_consent_lbl_var = tk.StringVar()
        cpu_consent_chk = tk.Checkbutton(
            cpu_consent_row,
            textvariable=cpu_consent_lbl_var,
            variable=cpu_consent_var,
            fg=THEME["warn"],
            bg=THEME["card"],
            selectcolor=THEME["surface"],
            activebackground=THEME["card"],
            activeforeground=THEME["fg"],
            anchor="w",
            justify="left",
        )
        cpu_consent_chk.pack(side="left", anchor="w")

        _syncing_ui = {"active": False}
        _folder_debounce: Dict[str, Any] = {"after_id": None}
        _saved_stat_cache: Dict[str, Any] = {
            "last_check": time.monotonic(),
            "snap": self._saved_config_stat_snapshot(),
            "ptr_snap": self._folder_pointer_stat(model_dir_var.get().strip()),
        }

        def _render_model_rows() -> None:
            tr = tr_holder["tr"]
            for entry, m_var in model_row_vars:
                fit = wiz_state["row_fits"][entry.model_id]
                m_var.set(
                    tr.t(
                        "setup.entry",
                        model=entry.display_name,
                        quant=fit["quant_id"],
                        gb=tr.format_number(fit["estimate"]["total_gb"], decimals=1),
                        fit=fit["display_fit_label"],
                    )
                )

        def _apply_wiz_state_to_controls() -> None:
            entry = next((e for e in CATALOG if e.model_id == wiz_state["selected_model_id"]), CATALOG[0])
            qids = [q.quant_id for q in entry.quants]
            cur_q_disp = str(wiz_state.get("selected_quant_id") or "")
            if cur_q_disp and cur_q_disp not in qids:
                quant_menu["values"] = qids + [cur_q_disp]
            else:
                quant_menu["values"] = qids
            _syncing_ui["active"] = True
            try:
                if selected_model.get() != wiz_state["selected_model_id"]:
                    selected_model.set(wiz_state["selected_model_id"])
                if selected_quant.get() != cur_q_disp:
                    selected_quant.set(cur_q_disp)
                if bool(cpu_consent_var.get()) != bool(wiz_state.get("cpu_consent_granted", False)):
                    cpu_consent_var.set(bool(wiz_state.get("cpu_consent_granted", False)))
            finally:
                _syncing_ui["active"] = False
            # R6-7: Show the saved-CPU checkbox strictly when a saved CPU configuration is active!
            show_cpu_consent = bool(wiz_state.get("saved_cpu_selected"))
            if show_cpu_consent:
                if not cpu_consent_row.winfo_ismapped():
                    cpu_consent_row.pack(fill="x", pady=(2, 2), after=quant_row)
            elif cpu_consent_row.winfo_ismapped():
                cpu_consent_row.pack_forget()
            _render_model_rows()
            _show_source()

        def _cancel_folder_debounce() -> None:
            aid = _folder_debounce.get("after_id")
            if aid is not None:
                _folder_debounce["after_id"] = None
                try:
                    root.after_cancel(aid)
                except Exception:
                    pass

        def _trigger_async_folder_scan(*_: Any) -> None:
            if self._worker is not None and self._worker.is_alive():
                return
            _cancel_folder_debounce()
            raw_d = model_dir_var.get().strip()
            wiz_state["model_dir"] = raw_d
            _saved_stat_cache["ptr_snap"] = self._folder_pointer_stat(raw_d)
            if not raw_d:
                self.cancel_folder_scan()
                self.set_model_dir(wiz_state, "", pf, translator=tr_holder["tr"], skip_folder_scan=True)
                _apply_wiz_state_to_controls()
                return
            self.request_folder_scan(raw_d)

        def _on_model_dir_edited(*_: Any) -> None:
            # R6-5 / R6-7 / R8-1: Never run recursive directory walks on keystrokes on the Tk thread!
            # Ignore edits while syncing UI or running an active install; otherwise clear saved-CPU
            # consent immediately, cancel stale work, and schedule a single debounced off-thread scan.
            if _syncing_ui["active"] or (self._worker is not None and self._worker.is_alive()):
                return
            raw_d = model_dir_var.get().strip()
            self.cancel_folder_scan()
            _cancel_folder_debounce()
            self.set_model_dir(wiz_state, raw_d, pf, translator=tr_holder["tr"], skip_folder_scan=True)
            _apply_wiz_state_to_controls()
            if raw_d:
                _folder_debounce["after_id"] = root.after(
                    self._FOLDER_DEBOUNCE_MS,
                    _trigger_async_folder_scan,
                )

        def _refresh_model_rows(*_: Any) -> None:
            wiz_state["model_dir"] = model_dir_var.get().strip()
            self.sync_wizard_state(
                wiz_state,
                pf,
                translator=tr_holder["tr"],
                skip_folder_scan=True,
                defer_quant_errors=True,
            )
            _apply_wiz_state_to_controls()

        def _on_model_changed(*_: Any) -> None:
            if _syncing_ui["active"]:
                return
            wiz_state["model_dir"] = model_dir_var.get().strip()
            self.select_model(
                wiz_state,
                selected_model.get(),
                pf,
                translator=tr_holder["tr"],
                skip_folder_scan=True,
            )
            _apply_wiz_state_to_controls()

        def _on_quant_user_changed(*_: Any) -> None:
            if _syncing_ui["active"]:
                return
            wiz_state["model_dir"] = model_dir_var.get().strip()
            self.select_quant(wiz_state, selected_quant.get(), pf, translator=tr_holder["tr"])
            _apply_wiz_state_to_controls()

        def _on_cpu_consent_changed(*_: Any) -> None:
            if _syncing_ui["active"]:
                return
            wiz_state["model_dir"] = model_dir_var.get().strip()
            self.set_cpu_consent(wiz_state, bool(cpu_consent_var.get()), pf, translator=tr_holder["tr"])
            _apply_wiz_state_to_controls()

        selected_model.trace_add("write", _on_model_changed)
        selected_quant.trace_add("write", _on_quant_user_changed)
        cpu_consent_var.trace_add("write", _on_cpu_consent_changed)
        model_dir_var.trace_add("write", _on_model_dir_edited)
        mdir_entry.bind("<FocusOut>", _trigger_async_folder_scan)
        mdir_entry.bind("<Return>", _trigger_async_folder_scan)
        quant_menu.bind("<<ComboboxSelected>>", _on_quant_user_changed)
        _apply_wiz_state_to_controls()
        if model_dir_var.get().strip():
            root.after(0, _trigger_async_folder_scan)

        retired_names = ", ".join(r.display_name for r in RETIRED_MODELS.values())
        legacy_var = tk.StringVar()
        tk.Label(
            cat_card,
            textvariable=legacy_var,
            font=("Segoe UI", 8),
            fg=THEME["muted"],
            bg=THEME["card"],
            wraplength=720,
            justify="left",
        ).pack(anchor="w", pady=(6, 0))

        # Progress and status
        status_state: Dict[str, Any] = {"kind": "ready", "args": {}}
        status_var = tk.StringVar()
        tk.Label(
            footer,
            textvariable=status_var,
            fg=THEME["fg"],
            bg=THEME["bg"],
            anchor="w",
            wraplength=740,
            justify="left",
        ).pack(fill="x")
        pbar = ttk.Progressbar(footer, style="Maya.Horizontal.TProgressbar", maximum=100, mode="determinate")
        pbar.pack(fill="x", pady=(4, 10))

        # Action buttons
        install_btn_var = tk.StringVar()
        cancel_btn_var = tk.StringVar()
        rollback_btn_var = tk.StringVar()
        retry_mode = {"flag": False}

        install_btn = tk.Button(
            btn_row,
            textvariable=install_btn_var,
            bg=THEME["accent"],
            fg=THEME["fg"],
            activebackground=THEME["accent_hover"],
            relief="flat",
            padx=16,
            pady=6,
        )
        cancel_btn = tk.Button(
            btn_row,
            textvariable=cancel_btn_var,
            bg=THEME["surface"],
            fg=THEME["fg"],
            relief="flat",
            padx=12,
            pady=6,
            state="disabled",
        )
        rollback_btn = tk.Button(
            btn_row,
            textvariable=rollback_btn_var,
            bg=THEME["surface"],
            fg=THEME["warn"],
            relief="flat",
            padx=12,
            pady=6,
        )

        def _render_status() -> None:
            tr = tr_holder["tr"]
            kind = status_state["kind"]
            args = status_state["args"]
            if kind == "ready":
                status_var.set(tr.t("setup.ready", path=str(self.paths.data_dir)))
            elif kind == "progress":
                st = _translate_stage(tr, str(args.get("stage") or ""))
                rendered_msg = format_progress_message(tr, args.get("msg"))
                status_var.set(tr.t("setup.progress", stage=st, message=rendered_msg))
            elif kind == "complete":
                ver = args.get("version")
                if ver:
                    status_var.set(tr.t("setup.complete", version=str(ver)))
                else:
                    status_var.set(tr.t("setup.completeReady"))
            elif kind == "failure":
                status_var.set(tr.t("setup.failure", error=str(args.get("error") or ""), hint=str(args.get("hint") or "")).strip())
            elif kind == "cancelling":
                status_var.set(tr.t("setup.cancelling"))
            elif kind == "cancelling_close":
                status_var.set(tr.t("setup.cancellingClose"))

        def _apply_language() -> None:
            tr = tr_holder["tr"]
            root.title(tr.t("setup.title"))
            lang_lbl_var.set(tr.t("setup.language"))
            hw_var.set(
                tr.t(
                    "setup.hardware",
                    platform=pf.platform_id,
                    ram=tr.format_number(pf.ram_gb, decimals=0),
                    free=tr.format_number(pf.free_disk_gb, decimals=1),
                )
            )
            src_title_var.set(tr.t("setup.source"))
            online_radio_var.set(tr.t("setup.online"))
            offline_radio_var.set(tr.t("setup.offline"))
            bundle_lbl_var.set(tr.t("setup.bundle"))
            browse_btn_var.set(tr.t("setup.browse"))
            mdir_lbl_var.set(tr.t("setup.dir"))
            folder_btn_var.set(tr.t("setup.folder"))
            models_title_var.set(tr.t("setup.models"))
            quant_lbl_var.set(tr.t("setup.quant"))
            cpu_consent_lbl_var.set(tr.t("setup.cpuConsent"))
            _refresh_model_rows()
            legacy_var.set(tr.t("setup.legacy", models=retired_names, version=V1248_TAG))
            install_btn_var.set(tr.t("setup.retry") if retry_mode["flag"] else tr.t("setup.launch"))
            cancel_btn_var.set(tr.t("common.cancel"))
            rollback_btn_var.set(tr.t("setup.rollback"))
            _render_status()

        def _on_lang_selected(_ev: Any = None) -> None:
            chosen_tag = label_to_tag.get(lang_choice_var.get())
            if not chosen_tag or chosen_tag == tr_holder["tr"].tag:
                return
            tr_holder["tr"] = Translator(chosen_tag)
            self.translator = tr_holder["tr"]
            try:
                save_locale_preference(chosen_tag, data_dir=self.paths.data_dir)
            except OSError:
                pass
            root.after(0, _apply_language)

        lang_combo.bind("<<ComboboxSelected>>", _on_lang_selected)
        _apply_language()

        def _set_running(running: bool) -> None:
            ctl_state = "disabled" if running else "normal"
            install_btn.configure(state=ctl_state)
            rollback_btn.configure(state=ctl_state)
            cancel_btn.configure(state="normal" if running else "disabled")
            # R8-1: Prevent source and selection edits while Install validation or bootstrap is running.
            for rb in mode_radios:
                rb.configure(state=ctl_state)
            src_entry.configure(state=ctl_state)
            browse_bundle_btn.configure(state=ctl_state)
            mdir_entry.configure(state=ctl_state)
            browse_folder_btn.configure(state=ctl_state)
            browse_file_btn.configure(state=ctl_state)
            dflash_chk.configure(state=ctl_state)
            for rb in model_radios:
                rb.configure(state=ctl_state)
            quant_menu.configure(state="disabled" if running else "readonly")
            cpu_consent_chk.configure(state=ctl_state)

        def _on_progress(stage: str, frac: float, msg: str) -> None:
            # Never call root.after from worker threads (R3-07): push to thread-safe queue polled by Tk.
            self._event_queue.put(("progress", (stage, frac, msg)))

        prev_model = wiz_state["selected_model_id"]
        prev_quant = wiz_state["selected_quant_id"]
        prev_overridden = bool(wiz_state["quant_overridden"])
        prev_explicit_q = wiz_state["explicit_quant_id"]
        prev_cpu_scope = wiz_state.get("saved_cpu_consent_scope")

        def _finish(res: BootstrapResult) -> None:
            nonlocal prev_model, prev_quant, prev_overridden, prev_explicit_q, prev_cpu_scope
            self.result = res
            _set_running(False)
            if self._closing:
                return
            if res.ok:
                prev_model = wiz_state["selected_model_id"]
                prev_quant = wiz_state["selected_quant_id"]
                prev_overridden = bool(wiz_state["quant_overridden"])
                prev_explicit_q = wiz_state["explicit_quant_id"]
                prev_cpu_scope = wiz_state.get("saved_cpu_consent_scope")
                pbar["value"] = 100
                status_state["kind"] = "complete"
                status_state["args"] = {"version": res.active_version}
                _render_status()
                root.after(300, root.destroy)
            else:
                if res.mode != "confirm_changed":
                    wiz_state["selected_model_id"] = prev_model
                    wiz_state["selected_quant_id"] = prev_quant
                    wiz_state["quant_overridden"] = prev_overridden
                    wiz_state["explicit_quant_id"] = prev_explicit_q
                    wiz_state["saved_cpu_consent_scope"] = prev_cpu_scope
                self.sync_wizard_state(
                    wiz_state,
                    pf,
                    translator=tr_holder["tr"],
                    skip_folder_scan=True,
                    defer_quant_errors=True,
                )
                _apply_wiz_state_to_controls()
                retry_mode["flag"] = True
                install_btn_var.set(tr_holder["tr"].t("setup.retry"))
                status_state["kind"] = "failure"
                status_state["args"] = {"error": res.error, "hint": res.recovery_hint or ""}
                _render_status()

        def _poll_events() -> None:
            while True:
                try:
                    kind, payload = self._event_queue.get_nowait()
                except queue.Empty:
                    break
                if kind == "progress":
                    stage, frac, msg = payload
                    pbar["value"] = int(max(0.0, min(1.0, float(frac))) * 100)
                    status_state["kind"] = "progress"
                    status_state["args"] = {"stage": stage, "msg": msg}
                    _render_status()
                elif kind == "folder_scan":
                    gen_id, scan_raw_dir, scan_res = payload
                    if self.accept_folder_scan_result(
                        wiz_state,
                        pf,
                        generation=gen_id,
                        raw_dir=scan_raw_dir,
                        scan_result=scan_res,
                        translator=tr_holder["tr"],
                    ):
                        _apply_wiz_state_to_controls()
                        err_txt = wiz_state.get("folder_error") or wiz_state.get("quant_error")
                        if err_txt:
                            status_state["kind"] = "failure"
                            status_state["args"] = {
                                "error": str(err_txt),
                                "hint": "",
                            }
                            _render_status()
                elif kind == "validation_failed":
                    install_gen, updated_state, pre_err = payload
                    applied = self.accept_install_validation_failure(
                        wiz_state,
                        pf,
                        generation=install_gen,
                        updated_state=updated_state,
                        error_result=pre_err,
                        translator=tr_holder["tr"],
                    )
                    if self._worker is None or not self._worker.is_alive():
                        _set_running(False)
                    if applied:
                        _apply_wiz_state_to_controls()
                        self.result = pre_err
                        if not self._closing:
                            status_state["kind"] = "failure"
                            status_state["args"] = {
                                "error": (pre_err.error if pre_err is not None else "Setup validation failed."),
                                "hint": (pre_err.recovery_hint if pre_err is not None else ""),
                            }
                            _render_status()
                elif kind == "done":
                    if isinstance(payload, tuple) and len(payload) == 2:
                        _done_gen, done_res = payload
                    else:
                        done_res = payload
                    _finish(done_res)
            if not self._closing and (self._worker is None or not self._worker.is_alive()):
                now_mono = time.monotonic()
                if now_mono - _saved_stat_cache["last_check"] >= 0.5:
                    _saved_stat_cache["last_check"] = now_mono
                    cur_stat_snap = self._saved_config_stat_snapshot()
                    if cur_stat_snap != _saved_stat_cache["snap"]:
                        _saved_stat_cache["snap"] = cur_stat_snap
                        wiz_state["model_dir"] = model_dir_var.get().strip()
                        if self.sync_wizard_state(
                            wiz_state,
                            pf,
                            translator=tr_holder["tr"],
                            skip_folder_scan=True,
                        ):
                            _apply_wiz_state_to_controls()
                    cur_dir_txt = model_dir_var.get().strip()
                    cur_ptr_snap = self._folder_pointer_stat(cur_dir_txt)
                    if cur_dir_txt and cur_ptr_snap != _saved_stat_cache["ptr_snap"]:
                        _saved_stat_cache["ptr_snap"] = cur_ptr_snap
                        self.request_folder_scan(cur_dir_txt)
            if self._closing:
                if self._worker is None or not self._worker.is_alive():
                    if self._worker is not None:
                        self._worker.join(timeout=0.0)
                    if self.result is None:
                        self.result = BootstrapResult(
                            ok=False,
                            mode="cancelled",
                            data_dir=self.paths.data_dir,
                            cancelled=True,
                            error=tr_holder["tr"].t("setup.closed"),
                        )
                    root.destroy()
                    return
                self.runner.cancel()
            root.after(40, _poll_events)

        def _start_install() -> None:
            if self._worker is not None and self._worker.is_alive():
                return
            _cancel_folder_debounce()
            self.cancel_folder_scan()
            before_snap = self.snapshot_displayed_confirmation(wiz_state)
            wiz_state["mode"] = mode_var.get()
            wiz_state["index_url"] = index_var.get().strip()
            wiz_state["bundle_path"] = bundle_var.get().strip()
            wiz_state["include_drafter"] = dflash_var.get() if wiz_state["selected_model_id"] == "glm53" else None
            wiz_state["model_dir"] = model_dir_var.get().strip()
            # R6-5 / R5-3 / R6-6: Run final folder validation strictly OFF the Tk event thread against the
            # displayed snapshot, keeping the broad-path guard intact and returning to Tk for re-confirmation
            # before publishing if anything changed!
            _set_running(True)
            try:
                self.start_install_async(
                    wiz_state,
                    pf,
                    confirmed_snapshot=before_snap,
                    on_progress=_on_progress,
                    translator=tr_holder["tr"],
                )
            except Exception as exc:
                self._worker = None
                _set_running(False)
                status_state["kind"] = "failure"
                status_state["args"] = {"error": str(exc), "hint": ""}
                _render_status()

        def _do_cancel() -> None:
            cancel_btn.configure(state="disabled")
            self.cancel_active_install()
            status_state["kind"] = "cancelling"
            status_state["args"] = {}
            _render_status()

        def _do_rollback() -> None:
            if self._worker is not None and self._worker.is_alive():
                return
            _set_running(True)

            def _work() -> None:
                try:
                    res = self.runner.rollback(probe_binary=self.opts.probe_binary)
                except Exception as exc:
                    res = BootstrapResult(
                        ok=False,
                        mode="rollback",
                        data_dir=self.paths.data_dir,
                        error=str(exc),
                    )
                self._event_queue.put(("done", res))

            try:
                self._worker = threading.Thread(target=_work, name="maya-gui-rollback", daemon=False)
                self._worker.start()
            except Exception as exc:
                self._worker = None
                _set_running(False)
                status_state["kind"] = "failure"
                status_state["args"] = {"error": str(exc), "hint": ""}
                _render_status()

        def _on_close() -> None:
            # Never block-join the worker on the Tk event thread (R3-07): cancel and let _poll_events close once stopped.
            self._closing = True
            _cancel_folder_debounce()
            self.cancel_folder_scan()
            self.cancel_active_install()
            if self._worker is not None and self._worker.is_alive():
                install_btn.configure(state="disabled")
                rollback_btn.configure(state="disabled")
                cancel_btn.configure(state="disabled")
                status_state["kind"] = "cancelling_close"
                status_state["args"] = {}
                _render_status()
                return
            if self.result is None:
                self.result = BootstrapResult(
                    ok=False,
                    mode="cancelled",
                    data_dir=self.paths.data_dir,
                    cancelled=True,
                    error=tr_holder["tr"].t("setup.closed"),
                )
            root.destroy()

        install_btn.configure(command=_start_install)
        cancel_btn.configure(command=_do_cancel)
        rollback_btn.configure(command=_do_rollback)
        for col, button in enumerate((install_btn, cancel_btn, rollback_btn)):
            btn_row.columnconfigure(col, weight=1, uniform="actions")
            button.configure(wraplength=196)
            button.grid(row=0, column=col, sticky="nsew", padx=4)

        root.protocol("WM_DELETE_WINDOW", _on_close)
        root.after(40, _poll_events)
        root.mainloop()
        # Drain/join after mainloop exits cleanly (worker is already stopped or stopping).
        if self._worker is not None:
            while self._worker.is_alive():
                self.runner.cancel()
                self._worker.join(timeout=0.5)
        while True:
            try:
                kind, payload = self._event_queue.get_nowait()
                if kind == "done" and self.result is None:
                    self.result = payload[1] if (isinstance(payload, tuple) and len(payload) == 2) else payload
            except queue.Empty:
                break

        return self.result or BootstrapResult(
            ok=False,
            mode="cancelled",
            data_dir=self.paths.data_dir,
            cancelled=True,
            error=tr_holder["tr"].t("setup.cancelled"),
        )


def run_wizard(
    opts: BootstrapOptions,
    *,
    headless: bool = False,
    stream: Optional[Any] = None,
    translator: Optional[Translator] = None,
) -> BootstrapResult:
    """Run the Maya dark-violet Tkinter wizard, sharing ONE source-selection and validation policy with headless fallback (L4)."""
    eff_paths = opts.paths if opts.paths is not None else resolve_paths(data_dir=opts.data_dir)
    tr = translator or get_translator(data_dir=eff_paths.data_dir)
    try:
        eff_opts = normalize_wizard_options(opts)
    except PendingTransactionError as exc:
        return BootstrapResult(
            ok=False,
            mode="dry_run" if opts.dry_run else "error",
            data_dir=eff_paths.data_dir,
            error=str(exc),
            recovery_hint="Complete or roll back the pending transaction with a non-dry-run setup or repair.",
        )
    except RetiredModelError as exc:
        return BootstrapResult(
            ok=False,
            mode="catalog",
            data_dir=eff_paths.data_dir,
            error=str(exc),
            recovery_hint="Select one of the 6 supported v2.0.0 models or use Maya v1.2.48.",
        )
    except ValueError as exc:
        return BootstrapResult(
            ok=False,
            mode="catalog",
            data_dir=eff_paths.data_dir,
            error=str(exc),
            recovery_hint="Specify a supported v2.0.0 model and quantisation identifier.",
        )
    if eff_opts.dry_run or headless or not has_gui_display():
        return run_headless_bootstrap(eff_opts, stream=stream or sys.stderr, translator=tr)
    try:
        wizard = MayaSetupWizard(eff_opts, paths=eff_opts.paths, translator=tr)
        return wizard.run_tk()
    except PendingTransactionError as exc:
        return BootstrapResult(
            ok=False,
            mode="error",
            data_dir=eff_paths.data_dir,
            error=str(exc),
            recovery_hint="Complete or roll back the pending transaction before retrying.",
        )
    except (RetiredModelError, ValueError) as exc:
        # L4: Never swallow validation errors into automatic headless fallback.
        return BootstrapResult(
            ok=False,
            mode="catalog",
            data_dir=eff_paths.data_dir,
            error=str(exc),
            recovery_hint="Specify a supported v2.0.0 model and quantisation identifier.",
        )
    except Exception:
        return run_headless_bootstrap(eff_opts, stream=stream or sys.stderr, translator=tr)


__all__ = [
    "MayaSetupWizard",
    "THEME",
    "compute_wizard_entry_fit",
    "has_gui_display",
    "normalize_wizard_options",
    "run_wizard",
    "show_error_dialog",
]
