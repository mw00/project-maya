# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Clean-room engine lifecycle supervisor for ``maya_app.serve``.

Coordinates engine startup, draining, shutdown, GPU memory release waiting,
verified model switching with rollback, real load-phase progress reporting,
and ``--lazy-load`` start-on-first-request while keeping the HTTP server alive
across unloads, switches, and crashes on both Linux and Windows.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .engine_process import EngineBusyError, EngineError, EngineProcess, EngineStartupError, ReadyHandshake


_PROGRESS_PATTERNS: tuple[tuple[re.Pattern[str], str, float], ...] = (
    (re.compile(r"ready\b|listening\b", re.I), "ready", 1.0),
    (re.compile(r"calibrat|draft.*cal", re.I), "calibrating", 0.90),
    (re.compile(r"warm|kv.?cache|allocat.*kv", re.I), "warming_up", 0.80),
    (re.compile(r"upload|vram|expert.*pool|placement", re.I), "uploading_weights", 0.55),
    (re.compile(r"layer\s+(\d+)\s*/\s*(\d+)", re.I), "loading_layers", 0.40),
    (re.compile(r"open|load|gguf|fitq|inspect|manifest", re.I), "loading_model", 0.20),
)


def wait_gpu_release(
    pid: int | None = None,
    *,
    timeout: float = 10.0,
    poll_interval: float = 0.15,
    probe: Callable[[int | None], bool] | None = None,
) -> bool:
    """Wait until GPU resources owned by ``pid`` are released, even if ``pid`` already exited.

    Returns True when GPU release is confirmed (or no GPU probe reports ``pid``
    still holding allocations), False on timeout.
    """
    deadline = time.monotonic() + max(0.0, float(timeout))
    check_fn = probe or _default_gpu_pid_released
    while True:
        try:
            if check_fn(pid):
                return True
        except Exception:
            # Fail closed on probe exception: never treat a broken release probe as confirmed release (P1-01).
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(max(0.01, float(poll_interval)))


def _default_gpu_pid_released(pid: int | None) -> bool:
    """OS/driver verification that ``pid`` has exited and no longer holds GPU memory (P1-01)."""
    if pid is None or pid <= 0:
        return True
    # Check OS process liveness first; if process still exists, it has not released yet.
    if os.name == "posix":
        proc_dir = Path(f"/proc/{pid}")
        if proc_dir.exists():
            try:
                stat_txt = (proc_dir / "stat").read_text(encoding="utf-8", errors="ignore")
                if ") Z " not in stat_txt:
                    return False
            except OSError:
                return False
        else:
            # Verify via kill(pid, 0) when /proc is absent or restricted.
            try:
                os.kill(pid, 0)
                return False
            except ProcessLookupError:
                pass
            except PermissionError:
                return False
            except OSError:
                return False
        # Check AMD KFD / DRI fd cleanup if visible.
        kfd_proc = Path(f"/sys/class/kfd/kfd/proc/{pid}")
        if kfd_proc.exists():
            return False
    elif os.name == "nt":
        # Verify process exit on Windows via Kernel32 OpenProcess + GetExitCodeProcess (P1-01).
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if handle:
                try:
                    exit_code = ctypes.c_ulong(0)
                    if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                        if int(exit_code.value) == STILL_ACTIVE:
                            return False
                    else:
                        return False
                finally:
                    kernel32.CloseHandle(handle)
        except Exception:
            return False
    # Optional quick nvidia-smi check when present.
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0:
            active_pids = {line.strip() for line in res.stdout.splitlines() if line.strip()}
            if str(pid) in active_pids:
                return False
    except (OSError, subprocess.SubprocessError):
        pass
    return True


@dataclass(frozen=True)
class ModelRuntimeSpec:
    """Complete immutable specification for running one model under the supervisor."""

    model_id: str
    model_path: str = ""
    config_file: str = ""
    command: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    max_context: int = 0
    images: bool = False
    expected_arch: str = ""
    config: Mapping[str, Any] = field(default_factory=dict)
    effective_backend: str = ""


@dataclass
class SupervisorStatus:
    """Snapshot of the supervisor's current lifecycle and load progress."""

    phase: str = "unloaded"  # unloaded, draining, stopping, waiting_gpu_release, starting, verifying, loading_tokenizer, ready, error
    progress: float = 0.0
    detail: str = ""
    loaded: bool = False
    loading: bool = False
    lazy_load: bool = False
    model_id: str = ""
    model_path: str = ""
    config_file: str = ""
    pid: int | None = None
    last_load_s: float | None = None
    started_at: float | None = None
    last_error: str | None = None
    switch_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "progress": round(float(self.progress), 3),
            "detail": self.detail,
            "loaded": bool(self.loaded),
            "loading": bool(self.loading),
            "lazy_load": bool(self.lazy_load),
            "model_id": self.model_id,
            "model_path": self.model_path,
            "config_file": self.config_file,
            "pid": self.pid,
            "load_s": self.last_load_s,
            "last_error": self.last_error,
            "switch_count": self.switch_count,
        }


class SwitchError(EngineError):
    """Raised when switching or loading a model fails."""

    def __init__(self, message: str, *, rolled_back: bool = False) -> None:
        super().__init__(message)
        self.rolled_back = rolled_back


class AdmissionGate:
    """Unified leaf transition guard shared by request admission, freeze, and drain (A09).

    Lock hierarchy (strictly leaf):
      ``supervisor._lock`` -> ``server._runtime_lock`` -> ``admission_gate._lock``
    ``wait_drained()`` releases ``_lock`` while waiting on ``_cond``, so freezing
    and request admission execute atomically under the same guard without blocking
    or inverting lock order.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frozen = False
        self._in_flight = 0

    @property
    def is_frozen(self) -> bool:
        with self._lock:
            return self._frozen

    @property
    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def freeze(self) -> None:
        with self._lock:
            self._frozen = True

    def freeze_if_idle(self) -> bool:
        """Never pulse the barrier closed over already admitted work."""
        with self._lock:
            if self._in_flight:
                return False
            self._frozen = True
            return True

    def unfreeze(self) -> None:
        with self._lock:
            self._frozen = False
            self._cond.notify_all()

    def try_admit(self) -> bool:
        with self._lock:
            if self._frozen:
                return False
            self._in_flight += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._in_flight = max(0, self._in_flight - 1)
            if self._in_flight == 0:
                self._cond.notify_all()

    def wait_drained(self, timeout: float) -> bool:
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._cond.wait(timeout=min(remaining, 0.05))
            return True


class EngineSupervisor:
    """Owns the engine child lifecycle for ``MayaHTTPServer``.

    Guarantees:
    - Active requests are drained before stopping the owned engine child.
    - GPU release is awaited even when the child already exited.
    - Model switch starts the new engine, verifies actual identity, loads its
      tokenizer/template, and only then commits state (rolling back on failure).
    - Real load phase and progress are published for ``/health`` and ``/api/models``.
    - ``lazy_load`` starts the engine on the first inference request safely.
    - The HTTP server stays alive across unload, switch failures, and child crashes.
    """

    def __init__(
        self,
        engine: EngineProcess,
        *,
        initial_spec: ModelRuntimeSpec | None = None,
        lazy_load: bool = False,
        engine_factory: Callable[[ModelRuntimeSpec], EngineProcess] | None = None,
        tokenizer_loader: Callable[[ModelRuntimeSpec, ReadyHandshake | None], tuple[Any, Any]] | None = None,
        identity_verifier: Callable[[ModelRuntimeSpec, ReadyHandshake | None], tuple[bool, str]] | None = None,
        active_request_count: Callable[[], int] | None = None,
        admission_gate: AdmissionGate | None = None,
        gpu_release_probe: Callable[[int | None], bool] | None = None,
        on_commit: Callable[[ModelRuntimeSpec, EngineProcess, Any, Any, ReadyHandshake | None], None] | None = None,
        drain_timeout: float = 15.0,
        gpu_release_timeout: float = 10.0,
        enable_cuda_sleep: bool = False,
        checkpoint_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._enable_cuda_sleep = bool(enable_cuda_sleep)
        self._checkpoint_factory = checkpoint_factory
        self._checkpoint = None
        self._checkpoint_owner = None
        self._checkpoint_state = "unavailable"
        # N04: Dedicated leaf lock for live progress & status snapshots so stderr reader threads
        # calling update_progress_from_log() NEVER deadlock behind self._lock while engine.start() waits for READY!
        self._progress_lock = threading.Lock()
        self._engine: EngineProcess = engine
        self._spec: ModelRuntimeSpec = self._spec_with_engine_runtime(
            initial_spec or ModelRuntimeSpec(model_id="maya-core"),
            engine,
        )
        self._lazy_load = bool(lazy_load)
        self._engine_factory = engine_factory
        self._tokenizer_loader = tokenizer_loader
        self._identity_verifier = identity_verifier
        self._active_request_count = active_request_count
        self.admission_gate: AdmissionGate = admission_gate if admission_gate is not None else AdmissionGate()
        self._gpu_release_probe = gpu_release_probe
        self._on_commit = on_commit
        self._drain_timeout = max(0.05, float(drain_timeout))
        self._gpu_release_timeout = max(0.05, float(gpu_release_timeout))
        self._admissions_frozen: bool = False
        self._last_pid: int | None = self._probe_pid(engine)
        running = bool(engine.is_running)
        self._status = SupervisorStatus(
            phase="ready" if running else "unloaded",
            progress=1.0 if running else 0.0,
            detail="ready" if running else ("waiting for first request (lazy-load)" if lazy_load else "unloaded"),
            loaded=running,
            loading=False,
            lazy_load=bool(lazy_load),
            model_id=self._spec.model_id,
            model_path=self._spec.model_path,
            config_file=self._spec.config_file,
            pid=self._last_pid if running else None,
        )

    @staticmethod
    def _extract_engine_command(engine: Any) -> tuple[str, ...]:
        """Extract the final constructed engine argv from a live or fake engine object (R6-1)."""
        if engine is None:
            return ()
        build_fn = getattr(engine, "build_command", None)
        if callable(build_fn):
            try:
                built = build_fn()
                if built:
                    return tuple(str(x) for x in built)
            except Exception:
                pass
        for attr in ("cmd", "command", "_base_command", "_command"):
            val = getattr(engine, attr, None)
            if isinstance(val, (list, tuple)) and val:
                return tuple(str(x) for x in val)
        spec_obj = getattr(engine, "spec", None)
        spec_cmd = getattr(spec_obj, "command", None) if spec_obj is not None else None
        if isinstance(spec_cmd, (list, tuple)) and spec_cmd:
            return tuple(str(x) for x in spec_cmd)
        return ()

    @staticmethod
    def _extract_effective_backend(
        command: Sequence[str],
        config: Mapping[str, Any] | None = None,
    ) -> str:
        """Resolve the real running backend from final command tokens (last --backend wins, R6-1)."""
        last_be = ""
        cmd_toks = tuple(str(x) for x in (command or ()))
        for idx, tok in enumerate(cmd_toks):
            if tok == "--backend" and idx + 1 < len(cmd_toks):
                last_be = str(cmd_toks[idx + 1]).strip().lower()
            elif tok.startswith("--backend="):
                last_be = str(tok.split("=", 1)[1]).strip().lower()
        if last_be:
            return last_be
        if isinstance(config, Mapping):
            return str(config.get("backend") or "").strip().lower()
        return ""

    @classmethod
    def _spec_with_engine_runtime(
        cls,
        spec: ModelRuntimeSpec,
        engine: Any,
    ) -> ModelRuntimeSpec:
        """Bind the final constructed engine command and effective backend onto ``spec`` (R6-1)."""
        actual_cmd = cls._extract_engine_command(engine)
        final_cmd = actual_cmd if actual_cmd else tuple(str(x) for x in (spec.command or ()))
        eff_be = cls._extract_effective_backend(
            final_cmd,
            spec.config if isinstance(spec.config, Mapping) else None,
        )
        if final_cmd == spec.command and eff_be == spec.effective_backend:
            return spec
        return replace(spec, command=final_cmd, effective_backend=eff_be)

    @staticmethod
    def _probe_pid(engine: EngineProcess | None) -> int | None:
        if engine is None:
            return None
        proc = getattr(engine, "_proc", None)
        pid = getattr(proc, "pid", None)
        return int(pid) if isinstance(pid, int) and pid > 0 else None

    @property
    def engine(self) -> EngineProcess:
        with self._lock:
            return self._engine

    @property
    def has_engine_factory(self) -> bool:
        return self._engine_factory is not None

    def set_engine_factory(self, factory: Callable[[ModelRuntimeSpec], EngineProcess] | None) -> None:
        with self._lock:
            self._engine_factory = factory

    def set_tokenizer_loader(
        self,
        loader: Callable[[ModelRuntimeSpec, ReadyHandshake | None], tuple[Any, Any]] | None,
    ) -> None:
        with self._lock:
            self._tokenizer_loader = loader

    @property
    def admissions_frozen(self) -> bool:
        return bool(self.admission_gate.is_frozen or self._admissions_frozen)

    @staticmethod
    def _handshake_with_engine_info(
        hs: ReadyHandshake | None,
        engine: EngineProcess | None,
    ) -> ReadyHandshake | None:
        """Bind the target engine's actual ``INFO`` onto its handshake before calling tokenizer loaders (A10)."""
        eng_info = getattr(engine, "info", None)
        merged: dict[str, Any] = {}
        if isinstance(eng_info, Mapping):
            merged.update(eng_info)
        if hs is not None and isinstance(getattr(hs, "info", None), Mapping):
            merged.update(getattr(hs, "info"))
        if hs is None:
            if not merged:
                return None
            return ReadyHandshake(max_context=1, info=merged)
        if isinstance(hs, ReadyHandshake):
            if dict(hs.info) == merged:
                return hs
            return ReadyHandshake(
                max_context=hs.max_context,
                can_stop=hs.can_stop,
                can_pause=hs.can_pause,
                parallel=hs.parallel,
                raw=hs.raw,
                info=merged,
            )
        return hs

    @property
    def active_spec(self) -> ModelRuntimeSpec:
        with self._lock:
            return self._spec

    @property
    def lazy_load(self) -> bool:
        return self._lazy_load

    def status(self) -> SupervisorStatus:
        with self._progress_lock:
            eng = self._engine
            spec = self._spec
            phase = self._status.phase
            progress = self._status.progress
            detail = self._status.detail
            loading = self._status.loading
            last_load_s = self._status.last_load_s
            started_at = self._status.started_at
            last_error = self._status.last_error
            switch_count = self._status.switch_count
        # N04: NEVER invoke eng.is_running (or any method that may acquire lifecycle_lock) while holding _progress_lock!
        running = False if loading else bool(eng is not None and eng.is_running)
        pid = self._probe_pid(eng) if (running and eng is not None) else None
        st = SupervisorStatus(
            phase=phase,
            progress=progress,
            detail=detail,
            loaded=running and phase == "ready",
            loading=loading,
            lazy_load=self._lazy_load,
            model_id=spec.model_id,
            model_path=spec.model_path,
            config_file=spec.config_file,
            pid=pid,
            last_load_s=last_load_s,
            started_at=started_at,
            last_error=last_error,
            switch_count=switch_count,
        )
        owner_error = self._checkpoint_owner_error(eng)
        if st.phase in ("sleeping", "sleep_error") and (not running or owner_error):
            st.phase = "sleep_error"
            st.loaded = False
            st.pid = None
            st.detail = "checkpoint owner exited or changed; explicit unload/load required"
            st.last_error = owner_error or "owner_exited"
        if not running and not st.loading and st.phase == "ready":
            # Engine exited unexpectedly (crash or external stop); keep HTTP server alive.
            st.loaded = False
            last_crash = getattr(eng, "last_crash", None) if eng is not None else None
            if last_crash is not None:
                st.phase = "error"
                st.detail = "engine exited unexpectedly"
                st.last_error = str(last_crash.summary if hasattr(last_crash, "summary") else "engine crashed")
            else:
                st.phase = "unloaded"
                st.detail = "engine stopped"
        return st

    def update_progress_from_log(self, line: str) -> None:
        """Update real load phase and progress from engine stderr/stdout lines without acquiring self._lock (N04)."""
        text = str(line or "").strip()
        if not text:
            return
        with self._progress_lock:
            if not self._status.loading:
                return
            for rx, phase, base_prog in _PROGRESS_PATTERNS:
                m = rx.search(text)
                if m is not None:
                    prog = base_prog
                    if phase == "loading_layers" and m.lastindex and m.lastindex >= 2:
                        try:
                            cur = max(0, int(m.group(1)))
                            tot = max(1, int(m.group(2)))
                            prog = 0.25 + 0.45 * min(1.0, cur / tot)
                        except ValueError:
                            pass
                    if prog >= self._status.progress:
                        self._status.phase = phase
                        self._status.progress = min(0.99 if phase != "ready" else 1.0, prog)
                    self._status.detail = text[:160]
                    return
            self._status.detail = text[:160]

    def _set_phase(
        self,
        phase: str,
        progress: float,
        detail: str,
        *,
        loading: bool | None = None,
        loaded: bool | None = None,
        last_error: str | None = None,
    ) -> None:
        with self._progress_lock:
            self._status.phase = phase
            self._status.progress = max(0.0, min(1.0, float(progress)))
            self._status.detail = detail
            if loading is not None:
                self._status.loading = loading
            if loaded is not None:
                self._status.loaded = loaded
            if last_error is not None:
                self._status.last_error = last_error

    def _drain_active_requests(self) -> bool:
        """Wait up to ``drain_timeout`` for both gate-admitted and external active requests to finish (A09)."""
        deadline = time.monotonic() + self._drain_timeout
        if not self.admission_gate.wait_drained(self._drain_timeout):
            return False
        if self._active_request_count is None:
            return True
        while True:
            try:
                active = int(self._active_request_count())
            except Exception:
                return False
            if active <= 0 and self.admission_gate.in_flight <= 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)

    def _stop_and_release_locked(self, engine: EngineProcess | None, known_pid: int | None) -> bool:
        """Stop owned engine child and require positive PID/GPU release verification (P1-01)."""
        pid = self._probe_pid(engine) or known_pid
        had_real_proc = bool(pid is not None and pid > 0) or (
            engine is not None and getattr(engine, "_proc", None) is not None
        )
        self._set_phase("stopping", 0.10, "stopping active engine", loading=True, loaded=False)
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
        if had_real_proc and (pid is None or pid <= 0):
            # Real child existed but PID could not be observed -> fail closed rather than claiming release!
            return False
        self._set_phase("waiting_gpu_release", 0.20, "waiting for GPU memory release", loading=True, loaded=False)
        if not had_real_proc and self._gpu_release_probe is None:
            return True
        return wait_gpu_release(
            pid,
            timeout=self._gpu_release_timeout,
            probe=self._gpu_release_probe,
        )

    def _verify_identity(
        self,
        spec: ModelRuntimeSpec,
        hs: ReadyHandshake | None,
        engine: EngineProcess | None = None,
    ) -> tuple[bool, str]:
        if self._identity_verifier is not None:
            return self._identity_verifier(spec, hs)
        info: dict[str, Any] = {}
        if engine is not None and isinstance(getattr(engine, "info", None), Mapping):
            info.update(engine.info)
        if hs is not None and isinstance(getattr(hs, "info", None), Mapping):
            info.update(getattr(hs, "info"))
        from .. import registry as _reg

        canon_exp = _reg.normalize_model_key(spec.model_id) if spec.model_id else ""
        require_exact = canon_exp in _reg.IN_SCOPE_MODEL_IDS
        if not info:
            if require_exact:
                return False, f"engine returned no identity metadata for expected model {spec.model_id!r}"
            return True, ""
        if spec.expected_arch:
            reported_arch = str(info.get("arch") or info.get("architecture") or "").strip().lower()
            if not reported_arch:
                return False, f"engine omitted arch metadata, expected {spec.expected_arch!r}"
            if reported_arch != spec.expected_arch.strip().lower():
                return False, f"engine reported arch {reported_arch!r}, expected {spec.expected_arch!r}"
        reported_model = str(info.get("model") or info.get("model_id") or info.get("module") or "").strip().lower()
        if require_exact:
            if not reported_model or reported_model == "maya-core":
                return False, f"engine reported generic or absent model identity {reported_model!r} for expected {spec.model_id!r}"
            canon_rep = _reg.normalize_model_key(reported_model)
            if canon_rep != canon_exp:
                return False, f"engine reported model {reported_model!r} (canonical {canon_rep!r}), expected {spec.model_id!r} (canonical {canon_exp!r})"
        elif reported_model and spec.model_id and reported_model not in (spec.model_id.lower(), "maya-core"):
            canon_rep = _reg.normalize_model_key(reported_model)
            if canon_rep != canon_exp:
                return False, f"engine reported model {reported_model!r} (canonical {canon_rep!r}), expected {spec.model_id!r} (canonical {canon_exp!r})"
        return True, ""

    def _checkpoint_owner_error(self, engine: EngineProcess | None) -> str | None:
        owner = self._checkpoint_owner
        if owner is None:
            return None
        proc, generation = owner
        if engine is None or engine._proc is not proc or engine.process_generation != generation:
            return "owner_changed"
        if proc.poll() is not None:
            return "owner_exited"
        return None

    def _require_awake(self) -> None:
        if self._enable_cuda_sleep and self._checkpoint_owner is not None:
            proc, generation = self._checkpoint_owner
            if proc.poll() is not None or self._engine._proc is not proc or self._engine.process_generation != generation:
                # No retained state can be restored into a different child. Explicit
                # unload/load is the recovery route; inference never silently reloads.
                self._checkpoint_owner = None
                self._set_checkpoint_state("owner_exited")
                self._engine.resume_cuda_admissions()
                self.admission_gate.unfreeze()
                self._set_phase("unloaded", 0.0, "checkpoint owner exited", loading=False, loaded=False)
            else:
                raise EngineBusyError("wake the checkpointed engine before changing models")

    def _set_checkpoint_state(self, value: str) -> None:
        with self._progress_lock:
            self._checkpoint_state = value

    def sleep_status(self) -> dict[str, Any]:
        # Never wait behind a potentially slow driver/lifecycle call. Read all
        # transition fields together so a stale phase cannot mix with new state.
        with self._progress_lock:
            phase = self._status.phase
            state = self._checkpoint_state
            error = self._status.last_error
            engine = self._engine
        running = bool(engine is not None and engine.is_running)
        pid = self._probe_pid(engine) if running else None
        owner_error = self._checkpoint_owner_error(engine)
        if phase in ("sleeping", "sleep_error") and (not running or owner_error):
            phase, error = "sleep_error", owner_error or "owner_exited"
            state, pid = error, None
        return {"enabled": self._enable_cuda_sleep, "sleeping": phase == "sleeping" and running,
                "state": state, "phase": phase, "pid": pid, "last_error": error}

    def cuda_sleep(self, *, wake: bool = False) -> dict[str, Any]:
        """Freeze admissions, reject busy work, checkpoint/restore the owned child.

        Busy is non-destructive: requests (including queued slot waiters) finish
        normally. Driver failures are reconciled from actual state; uncertain or
        checkpointed state keeps both admission barriers closed for a later wake.
        """
        from .cuda_checkpoint import CheckpointError, CudaCheckpoint

        if not self._enable_cuda_sleep:
            raise CheckpointError("CUDA sleep is disabled")
        if not self._lock.acquire(blocking=False):
            raise EngineBusyError("engine lifecycle operation in progress")
        gate_was_frozen = self.admission_gate.is_frozen
        keep_frozen = gate_was_frozen
        try:
            if not self.admission_gate.freeze_if_idle():
                raise EngineBusyError("active or queued requests")
            try:
                external_active = self._active_request_count() if self._active_request_count else 0
            except Exception as exc:
                raise CheckpointError("cannot verify idle engine") from exc
            if external_active:
                raise EngineBusyError("active requests")
            engine = self._engine
            if self._spec.effective_backend not in ("cuda", "cuda12", "cuda13"):
                raise CheckpointError("CUDA sleep requires an explicit CUDA backend")
            with engine.cuda_checkpoint_guard() as proc:
                called_driver = False
                running = True  # No checkpoint call yet: safe to reopen on setup failure.
                try:
                    if proc is None or proc.poll() is not None:
                        # Nothing to checkpoint, and no CUDA call was attempted.
                        self._checkpoint_owner = None
                        self._set_checkpoint_state("owner_exited" if proc else "unloaded")
                        raise CheckpointError("owned engine child is not running")
                    # Popen identity + generation pins the child, not a remembered PID.
                    owner = (proc, engine.process_generation)
                    if self._checkpoint_owner is not None and owner != self._checkpoint_owner:
                        running = False
                        raise CheckpointError("checkpoint owner changed; unload and reload required")
                    if self._checkpoint is None:
                        factory = self._checkpoint_factory or CudaCheckpoint
                        self._checkpoint = factory()
                    driver = self._checkpoint
                    pid = proc.pid
                    def state():
                        if proc.poll() is not None or engine._proc is not proc:
                            raise CheckpointError("checkpoint owner exited")
                        return driver.state(pid)
                    # Even a failed first query leaves this child's CUDA state
                    # unknown, so model load/unload must not bypass recovery.
                    self._checkpoint_owner = owner
                    called_driver = True
                    running = False
                    actual = state()
                    self._set_phase("waking" if wake else "suspending", 0.0,
                                    "restoring CUDA state" if wake else "checkpointing CUDA state",
                                    loading=False, loaded=False)
                    if wake:
                        if actual == driver.CHECKPOINTED:
                            state()  # Revalidate child identity immediately before mutation.
                            driver.restore(pid)
                            actual = state()
                        if actual == driver.LOCKED:
                            state()  # Revalidate child identity immediately before mutation.
                            driver.unlock(pid)
                    else:
                        if actual == driver.RUNNING:
                            state()  # Revalidate child identity immediately before mutation.
                            driver.lock(pid)
                            actual = state()
                        if actual == driver.LOCKED:
                            state()  # Revalidate child identity immediately before mutation.
                            driver.checkpoint(pid)
                    actual = state()
                    self._set_checkpoint_state(driver.NAMES[actual])
                    running = actual == driver.RUNNING
                    expected = driver.RUNNING if wake else driver.CHECKPOINTED
                    if actual != expected:
                        raise CheckpointError("CUDA driver did not reach requested state")
                    self._set_phase("ready" if running else "sleeping", 1.0,
                                    "ready" if running else "CUDA state retained in host RAM",
                                    loading=False, loaded=running)
                    with self._progress_lock:
                        self._status.last_error = None
                except Exception as exc:
                    if called_driver:
                        # A failed lock/checkpoint can leave the driver LOCKED. Unlock
                        # that state, but NEVER cold-load over a retained checkpoint.
                        try:
                            actual = state()
                            if actual == driver.LOCKED:
                                state()  # Revalidate child identity immediately before mutation.
                                driver.unlock(pid)
                                actual = state()
                            self._set_checkpoint_state(driver.NAMES[actual])
                            running = actual == driver.RUNNING
                        except Exception:
                            self._set_checkpoint_state("unknown")
                            running = False
                    live = bool(proc is not None and proc.poll() is None)
                    self._set_phase(("ready" if live else "unloaded") if running else "sleep_error", 1.0 if running and live else 0.0,
                                    "CUDA sleep/wake failed", loading=False, loaded=running and live,
                                    last_error=str(exc))
                    raise
                finally:
                    keep_frozen = not running
                    if running:
                        self._checkpoint_owner = None
                        engine.resume_cuda_admissions()
            return {"ok": True, **self.sleep_status()}
        finally:
            if not keep_frozen:
                self.admission_gate.unfreeze()
            self._lock.release()

    def ensure_started(self) -> ReadyHandshake | None:
        """Ensure the active engine is running and positively verified (used by ``--lazy-load`` and auto-recovery, P1-01)."""
        with self._lock:
            self._require_awake()
            if self._engine is not None and self._engine.is_running:
                if self._status.phase != "ready":
                    hs = self._engine.handshake
                    ok_id, why = self._verify_identity(self._spec, hs, self._engine)
                    if not ok_id:
                        self._stop_and_release_locked(self._engine, self._probe_pid(self._engine))
                        self._set_phase("unloaded", 0.0, f"unverified running engine rejected: {why}", loading=False, loaded=False, last_error=why)
                        raise SwitchError(f"running engine identity verification failed: {why}")
                    self._set_phase("ready", 1.0, "ready", loading=False, loaded=True)
                return self._engine.handshake
            return self.load()

    def unload(self) -> dict[str, Any]:
        """Freeze admission, drain active requests, stop the owned child, verify GPU release (A09/P1-01)."""
        with self._lock:
            self._require_awake()
            if self._enable_cuda_sleep and not self.admission_gate.freeze_if_idle():
                raise EngineBusyError("active or queued requests")
            self.admission_gate.freeze()
            self._admissions_frozen = True
            try:
                self._set_phase("draining", 0.05, "draining active requests", loading=True, loaded=False)
                drained = self._drain_active_requests()
                if not drained:
                    msg = "timed out draining active requests during unload"
                    still_running = bool(self._engine is not None and self._engine.is_running)
                    self._set_phase(
                        "ready" if still_running else "error",
                        1.0 if still_running else 0.0,
                        msg,
                        loading=False,
                        loaded=still_running,
                        last_error=msg,
                    )
                    raise SwitchError(msg, rolled_back=still_running)
                released = self._stop_and_release_locked(self._engine, self._last_pid)
                if not released:
                    msg = "timed out waiting for GPU resource release during unload"
                    self._set_phase("error", 0.0, msg, loading=False, loaded=False, last_error=msg)
                    raise SwitchError(msg, rolled_back=False)
                self._last_pid = None
                self._set_phase("unloaded", 0.0, "unloaded", loading=False, loaded=False)
                return {
                    "ok": True,
                    "unloaded": True,
                    "drained": True,
                    "gpu_released": True,
                    "model_id": self._spec.model_id,
                    "status": self.status().to_dict(),
                }
            finally:
                self._admissions_frozen = False
                self.admission_gate.unfreeze()

    def load(self) -> ReadyHandshake | None:
        """Start the currently selected model, verify identity, and commit ready state.

        Lock hierarchy (R3-08): ``supervisor._lock`` ALWAYS precedes ``server._runtime_lock``.
        """
        with self._lock:
            self._require_awake()
            if self._engine is not None and self._engine.is_running:
                hs = self._handshake_with_engine_info(self._engine.handshake, self._engine)
                ok_id, why = self._verify_identity(self._spec, hs, self._engine)
                if not ok_id:
                    self._stop_and_release_locked(self._engine, self._probe_pid(self._engine))
                    self._set_phase("unloaded", 0.0, f"unverified running engine rejected: {why}", loading=False, loaded=False, last_error=why)
                    raise SwitchError(f"running engine identity verification failed: {why}")
                self._set_phase("ready", 1.0, "ready", loading=False, loaded=True)
                return hs
            t0 = time.monotonic()
            self._status.started_at = time.time()
            self._status.last_error = None
            self._set_phase("starting", 0.15, f"starting {self._spec.model_id}", loading=True, loaded=False)
            try:
                hs = self._handshake_with_engine_info(self._engine.start(), self._engine)
                self._set_phase("verifying", 0.85, "verifying engine identity", loading=True, loaded=False)
                ok_id, why = self._verify_identity(self._spec, hs, self._engine)
                if not ok_id:
                    self._stop_and_release_locked(self._engine, self._probe_pid(self._engine))
                    raise SwitchError(f"model identity verification failed: {why}")
                tok_obj, dialect_obj = (None, None)
                if self._tokenizer_loader is not None:
                    self._set_phase("loading_tokenizer", 0.92, "loading tokenizer and template", loading=True, loaded=False)
                    tok_obj, dialect_obj = self._tokenizer_loader(self._spec, hs)
                committed_load_spec = self._spec_with_engine_runtime(self._spec, self._engine)
                self._spec = committed_load_spec
                if self._on_commit is not None:
                    self._on_commit(committed_load_spec, self._engine, tok_obj, dialect_obj, hs)
                self._last_pid = self._probe_pid(self._engine)
                self._status.last_load_s = round(time.monotonic() - t0, 3)
                self._set_phase("ready", 1.0, "ready", loading=False, loaded=True)
                return hs
            except Exception as exc:
                self._stop_and_release_locked(self._engine, self._probe_pid(self._engine))
                self._set_phase("error", 0.0, str(exc), loading=False, loaded=False, last_error=str(exc))
                raise

    def switch(self, target: ModelRuntimeSpec) -> dict[str, Any]:
        """Atomically switch to ``target``: freeze -> drain -> stop -> GPU release -> start -> verify -> load tok -> commit.

        On failure, confirms failed candidate released resources before rolling back
        to the previous running model with equally strong identity verification.
        """
        with self._lock:
            self._require_awake()
            if self._enable_cuda_sleep and not self.admission_gate.freeze_if_idle():
                raise EngineBusyError("active or queued requests")
            prev_spec = self._spec
            prev_engine = self._engine
            prev_was_running = bool(prev_engine is not None and prev_engine.is_running)
            prev_pid = self._probe_pid(prev_engine) or self._last_pid

            t0 = time.monotonic()
            self.admission_gate.freeze()
            self._admissions_frozen = True
            try:
                self._status.started_at = time.time()
                self._status.last_error = None
                self._set_phase("draining", 0.05, f"draining before switching to {target.model_id}", loading=True, loaded=False)
                drained = self._drain_active_requests()
                if not drained:
                    msg = f"timed out draining active requests before switching to {target.model_id}"
                    self._set_phase(
                        "ready" if prev_was_running else "unloaded",
                        1.0 if prev_was_running else 0.0,
                        msg,
                        loading=False,
                        loaded=prev_was_running,
                        last_error=msg,
                    )
                    raise SwitchError(msg, rolled_back=prev_was_running)
                released = self._stop_and_release_locked(prev_engine, prev_pid)
                if not released:
                    msg = f"timed out waiting for resource release before switching to {target.model_id}"
                    self._set_phase("error", 0.0, msg, loading=False, loaded=False, last_error=msg)
                    raise SwitchError(msg, rolled_back=False)

                new_engine: EngineProcess | None = None
                try:
                    self._set_phase("starting", 0.30, f"starting {target.model_id}", loading=True, loaded=False)
                    if self._engine_factory is not None:
                        new_engine = self._engine_factory(target)
                    else:
                        new_engine = prev_engine
                        if target.command and hasattr(new_engine, "_command"):
                            new_engine._command = list(target.command)
                    hs = self._handshake_with_engine_info(new_engine.start(), new_engine)
                    self._set_phase("verifying", 0.80, f"verifying {target.model_id}", loading=True, loaded=False)
                    ok_id, why = self._verify_identity(target, hs, new_engine)
                    if not ok_id:
                        raise SwitchError(f"model identity mismatch for {target.model_id}: {why}")

                    tok_obj, dialect_obj = (None, None)
                    if self._tokenizer_loader is not None:
                        self._set_phase("loading_tokenizer", 0.90, f"loading tokenizer for {target.model_id}", loading=True, loaded=False)
                        tok_obj, dialect_obj = self._tokenizer_loader(target, hs)

                    # Commit new runtime state ONLY after all checks succeed, retaining final engine command & backend (R6-1).
                    committed_spec = self._spec_with_engine_runtime(target, new_engine)
                    self._engine = new_engine
                    self._spec = committed_spec
                    self._last_pid = self._probe_pid(new_engine)
                    self._status.switch_count += 1
                    self._status.last_load_s = round(time.monotonic() - t0, 3)
                    if self._on_commit is not None:
                        self._on_commit(committed_spec, new_engine, tok_obj, dialect_obj, hs)
                    self._set_phase("ready", 1.0, "ready", loading=False, loaded=True)
                    return {
                        "ok": True,
                        "switched": True,
                        "active_model": target.model_id,
                        "active_file": target.config_file,
                        "model_path": target.model_path,
                        "load_s": self._status.last_load_s,
                        "status": self.status().to_dict(),
                    }
                except Exception as exc:
                    err_msg = str(exc)
                    # Confirm failed candidate released resources BEFORE attempting recovery (P1-01).
                    failed_released = True
                    if new_engine is not None:
                        failed_released = self._stop_and_release_locked(new_engine, self._probe_pid(new_engine))

                    rolled_back = False
                    if prev_was_running and prev_engine is not None and failed_released:
                        self._set_phase("starting", 0.50, f"rolling back to {prev_spec.model_id}", loading=True, loaded=False)
                        rb_engine: EngineProcess | None = None
                        try:
                            rb_engine = self._engine_factory(prev_spec) if self._engine_factory is not None else prev_engine
                            rb_hs = self._handshake_with_engine_info(rb_engine.start(), rb_engine)
                            ok_rb, why_rb = self._verify_identity(prev_spec, rb_hs, rb_engine)
                            if not ok_rb:
                                raise SwitchError(f"rollback identity verification failed for {prev_spec.model_id}: {why_rb}")
                            rb_tok, rb_dialect = (
                                self._tokenizer_loader(prev_spec, rb_hs) if self._tokenizer_loader is not None else (None, None)
                            )
                            committed_rb_spec = self._spec_with_engine_runtime(prev_spec, rb_engine)
                            self._engine = rb_engine
                            self._spec = committed_rb_spec
                            self._last_pid = self._probe_pid(rb_engine)
                            if self._on_commit is not None:
                                self._on_commit(committed_rb_spec, rb_engine, rb_tok, rb_dialect, rb_hs)
                            self._set_phase("ready", 1.0, f"rolled back to {prev_spec.model_id}", loading=False, loaded=True, last_error=err_msg)
                            rolled_back = True
                        except Exception:
                            if rb_engine is not None and rb_engine is not prev_engine:
                                self._stop_and_release_locked(rb_engine, self._probe_pid(rb_engine))
                            self._engine = prev_engine
                            self._spec = prev_spec
                            self._last_pid = None
                            self._set_phase("unloaded", 0.0, "model switch and recovery failed; engine unloaded", loading=False, loaded=False, last_error="model_switch_recovery_failed")
                    else:
                        self._engine = prev_engine
                        self._spec = prev_spec
                        self._last_pid = None
                        self._set_phase("unloaded", 0.0, "model switch failed; engine unloaded", loading=False, loaded=False, last_error="model_switch_failed")

                    raise SwitchError(err_msg, rolled_back=rolled_back) from exc
            finally:
                self._admissions_frozen = False
                self.admission_gate.unfreeze()


__all__ = [
    "AdmissionGate",
    "EngineSupervisor",
    "ModelRuntimeSpec",
    "SupervisorStatus",
    "SwitchError",
    "wait_gpu_release",
]
