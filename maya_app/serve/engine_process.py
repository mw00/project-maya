# Spec: docs/maya-core/spec/grammar.md
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Clean-room engine process manager and stdio line-protocol client.

Manages ``maya-core --serve`` and legacy ``maya-*`` engine subprocesses over
their line-oriented stdin/stdout protocol (``READY``, ``INFO``, ``STAT``,
``GEN``, ``TOK`` / ``T``, ``PP``, ``LP``, ``DP``, ``DONE``, ``STOP``,
``PAUSE``, ``QUIT``, ``ERR``, ``NOTE``, ``SLOT``), with ``--parallel N`` slot
multiplexing, isolated per-slot cancellation, and crash/EOF recovery reporting.
"""

from __future__ import annotations

import collections
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from ..paths import ENV_DATA_DIR, ENV_LOG_DIR, resolve_paths
from ..runtime_parity import classify_exit_code, sanitize_crash_text, utf8_subprocess_env


# ---------------------------------------------------------------------------
# Bounded rotating persistence for maya-core --serve stderr logs
# ---------------------------------------------------------------------------

ENGINE_LOG_FILENAME = "engine.log"
ENGINE_LOG_MAX_BYTES = 5 * 1024 * 1024  # 5 MiB
ENGINE_LOG_BACKUP_COUNT = 1


class _RotatingEngineLog:
    """Best-effort bounded rotating UTF-8 log writer for engine stderr lines.

    Keeps ``engine.log`` capped at ``max_bytes`` with up to ``backup_count``
    rotated backup (``engine.log.1``). All I/O errors are non-fatal so a
    read-only or unwritable log directory never interrupts serving. Handles
    are closed before rotation and on ``close()`` so Windows ``os.remove``
    never encounters sharing violations.
    """

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = ENGINE_LOG_MAX_BYTES,
        backup_count: int = ENGINE_LOG_BACKUP_COUNT,
    ) -> None:
        self._path = Path(path)
        self._max_bytes = max(1, int(max_bytes))
        self._backup_count = max(0, int(backup_count))
        self._lock = threading.Lock()
        self._fh: Any = None
        self._bytes_written = 0
        self._disabled = False

    @property
    def path(self) -> Path:
        return self._path

    def _open_locked(self, *, truncate: bool = False) -> bool:
        if self._disabled:
            return False
        if self._fh is not None:
            return True
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            mode = "wb" if truncate else "ab"
            existing = 0 if truncate else (self._path.stat().st_size if self._path.exists() else 0)
            self._fh = self._path.open(mode)
            self._bytes_written = existing
            return True
        except OSError:
            self._fh = None
            self._disabled = True
            return False

    def _close_locked(self) -> None:
        fh = self._fh
        self._fh = None
        if fh is not None:
            try:
                fh.flush()
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass

    def _rotate_locked(self) -> bool:
        self._close_locked()
        try:
            if self._backup_count >= 1 and self._path.exists():
                backup = self._path.with_name(f"{self._path.name}.1")
                os.replace(self._path, backup)
            elif self._path.exists():
                self._path.unlink(missing_ok=True)
        except OSError:
            self._disabled = True
            return False
        return self._open_locked(truncate=True)

    def write_line(self, line: str) -> None:
        payload = (line + "\n").encode("utf-8", errors="replace")
        with self._lock:
            if self._disabled:
                return
            if self._fh is None and not self._open_locked(truncate=False):
                return
            if self._bytes_written > 0 and (self._bytes_written + len(payload)) > self._max_bytes:
                if not self._rotate_locked():
                    return
            try:
                self._fh.write(payload)
                self._fh.flush()
                self._bytes_written += len(payload)
            except OSError:
                self._close_locked()
                self._disabled = True

    def close(self) -> None:
        with self._lock:
            self._close_locked()


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EngineError(RuntimeError):
    """Base error raised by EngineProcess operations."""

    reason_code: str | None = None

    def __init__(self, message: str = "", *, reason_code: str | None = None) -> None:
        super().__init__(message)
        if reason_code is not None:
            self.reason_code = reason_code


class EngineStartupError(EngineError):
    """Raised when the engine process fails to start or complete READY."""


class EngineProtocolError(EngineError):
    """Raised on malformed protocol responses or invalid request state."""


class EngineBusyError(EngineError):
    """Raised when no parallel generation slot is available before timeout."""

    reason_code = "slot_busy_timeout"


class EngineRefusalError(EngineError):
    """Raised when a live engine refuses a request via ERR."""

    reason_code = "engine_refusal"


class EngineInactivityTimeoutError(EngineError):
    """Raised when an active generation stops making progress before timeout."""

    reason_code = "generation_inactivity_timeout"


class EngineModelTransitionError(EngineError):
    """Raised when admission is rejected because a model switch/transition is active."""

    reason_code = "model_transition"


@dataclass
class EngineCrashReport:
    """Structured diagnostic report produced on unexpected engine EOF/exit."""

    timestamp: float
    exit_code: int | None
    reason: str
    stderr_tail: str = ""
    active_rids: list[int] = field(default_factory=list)
    recovered: bool = False
    restart_count: int = 0
    exit_diagnosis: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.reason = sanitize_crash_text(self.reason, max_chars=1024)
        self.stderr_tail = sanitize_crash_text(self.stderr_tail, max_chars=4096)
        if not self.exit_diagnosis:
            self.exit_diagnosis = classify_exit_code(self.exit_code)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "exit_code": self.exit_code,
            "exit_diagnosis": dict(self.exit_diagnosis),
            "reason": self.reason,
            "stderr_tail": self.stderr_tail,
            "active_rids": list(self.active_rids),
            "recovered": self.recovered,
            "restart_count": self.restart_count,
        }


class EngineCrashError(EngineError):
    """Raised when the engine exits unexpectedly during an active request."""

    reason_code = "engine_child_exit"

    def __init__(self, report: EngineCrashReport) -> None:
        self.report = report
        super().__init__(
            f"engine crashed (exit_code={report.exit_code}): {report.reason}",
            reason_code="engine_child_exit",
        )


# ---------------------------------------------------------------------------
# Protocol data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReadyHandshake:
    """Capabilities parsed from the engine's ``READY`` handshake line (carries startup ``INFO`` map, A10)."""

    max_context: int
    can_stop: bool = False
    can_pause: bool = False
    parallel: int = 1
    raw: str = ""
    info: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DoneStats:
    """Summary fields parsed from a ``DONE`` completion line."""

    generated: int = 0
    prompt_tokens: int = 0
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    finish: str = "stop"
    drafts_accepted: int = 0
    drafts_offered: int = 0
    reused: int = 0
    hits: int = 0
    lookups: int = 0


@dataclass
class EngineEvent:
    """One decoded protocol event routed to a generation slot."""

    kind: str  # "tok", "pp", "lp", "dp", "stat", "done", "err", "note", "crash"
    slot_id: int = 0
    rid: int | None = None
    token_id: int | None = None
    text: str | None = None
    logprob: float | None = None
    top_logprobs: list[tuple[int, float]] | None = None
    done: DoneStats | None = None
    error: str | None = None
    crash: EngineCrashReport | None = None
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationRequest:
    """Parameters for one ``GEN`` request line."""

    prompt_ids: Sequence[int]
    max_new: int = 256
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    seed: int | None = None
    penalty_repeat: float | None = None
    penalty_freq: float | None = None
    penalty_present: float | None = None
    penalty_last_n: int | None = None
    think_budget: int | None = None
    think_end: int | None = None
    think_end_also: int | None = None
    stop_ids: Sequence[int] = ()
    logprobs: int | None = None
    pictures_path: str | None = None
    id_slot: int | None = None
    keep: bool | None = None
    extra_params: dict[str, str | int | float] = field(default_factory=dict)


# Pre-allocation MMI1 bounds matching q4_vision.h (H41b).
MMI1_MAX_PICTURES = 1024
MMI1_MAX_BYTES = 1024 * 1024 * 1024
MMI1_MAX_SIDE = 16384
MMI1_MAX_PIXELS = 64_000_000


def write_mmi1_file(
    pictures: Sequence[tuple[int, int, int, bytes]],
    path: str | Path,
    *,
    exclusive: bool = False,
) -> Path:
    """Write a bounded MMI1 picture file: ``(start, width, height, rgb_bytes)`` tuples."""
    import struct

    if len(pictures) > MMI1_MAX_PICTURES:
        raise ValueError(f"MMI1 picture count {len(pictures)} exceeds limit {MMI1_MAX_PICTURES}")
    total = 8
    chunks: list[bytes] = [b"MMI1", struct.pack("<i", len(pictures))]
    for idx, (start, width, height, rgb) in enumerate(pictures):
        if start < 0 or width <= 0 or height <= 0:
            raise ValueError(f"MMI1 picture {idx}: invalid start/dimensions ({start}, {width}x{height})")
        if width > MMI1_MAX_SIDE or height > MMI1_MAX_SIDE:
            raise ValueError(f"MMI1 picture {idx}: side {width}x{height} exceeds limit {MMI1_MAX_SIDE}")
        pixels = width * height
        if pixels > MMI1_MAX_PIXELS:
            raise ValueError(f"MMI1 picture {idx}: pixels {pixels} exceeds limit {MMI1_MAX_PIXELS}")
        nb = pixels * 3
        if len(rgb) != nb:
            raise ValueError(f"MMI1 picture {idx}: rgb length {len(rgb)} != expected {nb}")
        total += 16 + nb
        if total > MMI1_MAX_BYTES:
            raise ValueError(f"MMI1 total size exceeds {MMI1_MAX_BYTES // (1024 * 1024)} MiB")
        chunks.append(struct.pack("<qii", int(start), int(width), int(height)))
        chunks.append(bytes(rgb))
    payload = b"".join(chunks)
    out_path = Path(path)
    if exclusive:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(out_path), flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
        except BaseException:
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    else:
        out_path.write_bytes(payload)
    return out_path


def _windows_short_path(path: Path) -> str | None:
    if os.name != "nt":
        return None
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
        if n and n < len(buf) and not any(ch.isspace() for ch in buf.value):
            return buf.value
    except Exception:
        return None
    return None


class StagedMMI1File:
    """Context manager writing a bounded MMI1 file at a guaranteed whitespace-free wire path.

    Works on both Windows (8.3 short path or no-space temp dir fallback) and POSIX
    (no-space symlink or /tmp fallback) even when ``temp_dir`` or the user's profile
    path contains spaces.
    """

    def __init__(
        self,
        pictures: Sequence[tuple[int, int, int, bytes]],
        *,
        temp_dir: str | Path | None = None,
    ) -> None:
        self._pictures = list(pictures)
        self._temp_dir = Path(temp_dir) if temp_dir is not None else None
        self._private_dirs: list[Path] = []
        self._real_path: Path | None = None
        self._alias_path: Path | None = None
        self.wire_path: str = ""

    def __enter__(self) -> "StagedMMI1File":
        import secrets
        import tempfile

        token = f"maya_mmi1_{os.getpid()}_{secrets.token_hex(8)}.mmi1"
        base_parent = self._temp_dir if self._temp_dir is not None else Path(tempfile.gettempdir())
        base_parent.mkdir(parents=True, exist_ok=True)
        priv_dir = Path(tempfile.mkdtemp(prefix="maya_mmi1_", dir=str(base_parent)))
        try:
            os.chmod(priv_dir, 0o700)
        except OSError:
            pass
        self._private_dirs.append(priv_dir)

        try:
            real_path = (priv_dir / token).resolve()
            write_mmi1_file(self._pictures, real_path, exclusive=True)
            self._real_path = real_path

            real_str = str(real_path)
            if not any(ch.isspace() for ch in real_str):
                self.wire_path = real_str
                return self

            # Try Windows 8.3 short path first.
            short = _windows_short_path(real_path)
            if short:
                self.wire_path = short
                return self

            # Create a fresh private 0o700 whitespace-free temp directory (never write to shared predictable path).
            fallback_roots: list[Path] = []
            if os.name == "nt":
                sys_drive = os.environ.get("SystemDrive", "C:").rstrip("\\/")
                fallback_roots.append(Path(f"{sys_drive}\\Temp"))
            else:
                fallback_roots.extend([Path("/tmp"), Path("/var/tmp")])

            for fb_root in fallback_roots:
                if any(ch.isspace() for ch in str(fb_root)):
                    continue
                try:
                    fb_root.mkdir(parents=True, exist_ok=True)
                    fb_priv = Path(tempfile.mkdtemp(prefix="maya_mmi1_", dir=str(fb_root)))
                    try:
                        os.chmod(fb_priv, 0o700)
                    except OSError:
                        pass
                    self._private_dirs.append(fb_priv)
                    alias = (fb_priv / token).resolve()
                    write_mmi1_file(self._pictures, alias, exclusive=True)
                    self._alias_path = alias
                    self.wire_path = str(alias)
                    return self
                except OSError:
                    continue

            raise ValueError(f"cannot stage whitespace-free private MMI1 path for {real_str!r}")
        except BaseException:
            self.cleanup()
            raise

    def cleanup(self) -> None:
        import shutil

        for p in (self._alias_path, self._real_path):
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        self._alias_path = None
        self._real_path = None
        for d in reversed(self._private_dirs):
            try:
                shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass
        self._private_dirs.clear()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()


def stage_mmi1_temp_file(
    pictures: Sequence[tuple[int, int, int, bytes]],
    *,
    temp_dir: str | Path | None = None,
) -> StagedMMI1File:
    """Return a context manager staging ``pictures`` to a whitespace-free MMI1 wire path."""
    return StagedMMI1File(pictures, temp_dir=temp_dir)


# ---------------------------------------------------------------------------
# Protocol parsing and formatting helpers
# ---------------------------------------------------------------------------


def _parse_scalar(raw: str) -> int | float | str:
    """Parse an INFO/STAT scalar into int, float, or str."""
    if raw and (raw.isdigit() or (raw[0] == "-" and raw[1:].isdigit())):
        return int(raw)
    try:
        val = float(raw)
        if val == val and abs(val) != float("inf"):
            return val
    except ValueError:
        pass
    return raw


def parse_kv_tokens(tokens: Sequence[str]) -> dict[str, int | float | str]:
    """Parse whitespace-delimited ``key=value`` pairs, skipping bare words."""
    out: dict[str, int | float | str] = {}
    for tok in tokens:
        if "=" not in tok:
            continue
        key, val = tok.split("=", 1)
        if key:
            out[key] = _parse_scalar(val)
    return out


def parse_info_line(line: str) -> dict[str, int | float | str]:
    """Parse an ``INFO key=value ...`` line."""
    parts = line.strip().split()
    if not parts or parts[0] != "INFO":
        return {}
    return parse_kv_tokens(parts[1:])


def parse_stat_line(line: str) -> dict[str, int | float | str]:
    """Parse a ``STAT key=value ...`` line."""
    parts = line.strip().split()
    if not parts or parts[0] != "STAT":
        return {}
    return parse_kv_tokens(parts[1:])


def parse_ready_line(line: str) -> ReadyHandshake:
    """Parse ``READY <context> [stop] [pause] [multi=<n>] [slots=<n>]``."""
    parts = line.strip().split()
    if len(parts) < 2 or parts[0] != "READY":
        raise EngineProtocolError(f"invalid READY line: {line!r}")
    try:
        max_context = int(parts[1])
    except ValueError as exc:
        raise EngineProtocolError(f"invalid READY context: {line!r}") from exc
    if max_context <= 0:
        raise EngineProtocolError(f"READY context must be positive: {line!r}")

    can_stop = False
    can_pause = False
    parallel = 1
    for tok in parts[2:]:
        if tok == "stop":
            can_stop = True
        elif tok == "pause":
            can_pause = True
        elif tok.startswith("multi="):
            parallel = max(1, int(tok.split("=", 1)[1]))
        elif tok.startswith("slots="):
            parallel = max(1, int(tok.split("=", 1)[1]))
    return ReadyHandshake(
        max_context=max_context,
        can_stop=can_stop,
        can_pause=can_pause,
        parallel=parallel,
        raw=line.strip(),
    )


def parse_done_fields(fields: Sequence[str]) -> DoneStats:
    """Parse fields following ``DONE`` (or ``DONE <rid>``)."""
    if not fields:
        return DoneStats()
    if len(fields) == 1:
        return DoneStats(finish=fields[0])
    if len(fields) == 2 and not fields[1].lstrip("-").isdigit():
        return DoneStats(generated=int(fields[0]), finish=fields[1])

    def _i(idx: int, default: int = 0) -> int:
        if idx >= len(fields):
            return default
        try:
            return int(fields[idx])
        except ValueError:
            return default

    def _f(idx: int, default: float = 0.0) -> float:
        if idx >= len(fields):
            return default
        try:
            return float(fields[idx])
        except ValueError:
            return default

    finish = fields[4] if len(fields) > 4 else "stop"
    return DoneStats(
        generated=_i(0, 0),
        prompt_tokens=_i(1, 0),
        prompt_ms=_f(2, 0.0),
        decode_ms=_f(3, 0.0),
        finish=finish,
        drafts_accepted=_i(5, 0),
        drafts_offered=_i(6, 0),
        reused=_i(7, 0),
        hits=_i(8, 0),
        lookups=_i(9, 0),
    )


def format_gen_line(
    req: GenerationRequest,
    *,
    rid: int | None = None,
    slot_id: int | None = None,
    emit_slot_prefix: bool = False,
    allowed_extra_keys: set[str] | None = None,
) -> str:
    """Format a ``GEN`` or ``GENI`` request line according to the Maya stdio protocol."""
    if req.max_new < 1:
        raise ValueError("max_new must be >= 1")
    if not req.prompt_ids:
        raise ValueError("prompt_ids must be non-empty")

    is_geni = bool(req.pictures_path)
    if is_geni and any(ch.isspace() for ch in str(req.pictures_path)):
        raise ValueError("GENI pictures_path must not contain whitespace")

    tokens: list[str] = []
    if emit_slot_prefix and slot_id is not None:
        tokens.extend(["SLOT", str(slot_id)])
    tokens.extend(["GENI" if is_geni else "GEN", str(int(req.max_new))])

    if rid is not None:
        tokens.append(f"rid={int(rid)}")
    if req.id_slot is not None:
        if isinstance(req.id_slot, bool) or int(req.id_slot) < -1:
            raise ValueError("id_slot must be an integer >= -1")
        if int(req.id_slot) >= 0:
            tokens.append(f"slot={int(req.id_slot)}")

    if req.temperature <= 0.0:
        tokens.append("temperature=0")
    else:
        tokens.append(f"temperature={float(req.temperature)!r}")
        if req.top_p is not None and req.top_p < 1.0:
            tokens.append(f"top_p={float(req.top_p)!r}")
        if req.top_k is not None and req.top_k > 0:
            tokens.append(f"top_k={int(req.top_k)}")
        if req.min_p is not None and 0.0 < req.min_p <= 1.0:
            tokens.append(f"min_p={float(req.min_p)!r}")
        if req.seed is not None and req.seed >= 0:
            tokens.append(f"seed={int(req.seed)}")

    has_penalty = False
    if req.penalty_repeat is not None and req.penalty_repeat != 1.0:
        tokens.append(f"penalty_repeat={float(req.penalty_repeat)!r}")
        has_penalty = True
    if req.penalty_freq is not None and req.penalty_freq != 0.0:
        tokens.append(f"penalty_freq={float(req.penalty_freq)!r}")
        has_penalty = True
    if req.penalty_present is not None and req.penalty_present != 0.0:
        tokens.append(f"penalty_present={float(req.penalty_present)!r}")
        has_penalty = True
    if has_penalty and req.penalty_last_n is not None:
        tokens.append(f"penalty_last_n={int(req.penalty_last_n)}")

    if req.think_budget is not None and req.think_budget > 0 and req.think_end is not None:
        tokens.append(f"think_budget={int(req.think_budget)}")
        tokens.append(f"think_end={int(req.think_end)}")
        if req.think_end_also is not None:
            tokens.append(f"think_end_also={int(req.think_end_also)}")

    if req.stop_ids:
        tokens.append("stop_ids=" + ",".join(str(int(i)) for i in req.stop_ids))

    if req.logprobs is not None:
        tokens.append(f"logprobs={int(req.logprobs)}")

    if req.keep is False:
        tokens.append("keep=0")

    for k, v in req.extra_params.items():
        if allowed_extra_keys is not None and k not in allowed_extra_keys:
            continue
        if k in ("slot", "id_slot") and req.id_slot is not None and int(req.id_slot) >= 0:
            continue
        tokens.append(f"{k}={v}")

    if is_geni:
        tokens.append(str(req.pictures_path))
    tokens.append(",".join(str(int(i)) for i in req.prompt_ids))
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Slot handle for concurrent --parallel N multiplexing
# ---------------------------------------------------------------------------


class SlotHandle:
    """Per-request handle owning a dedicated event queue and cancellation hooks."""

    def __init__(
        self,
        engine: EngineProcess,
        slot_id: int,
        rid: int,
        prompt_tokens: int,
        *,
        generation: int = 0,
    ) -> None:
        self._engine = engine
        self.slot_id = slot_id
        self.rid = rid
        self.prompt_tokens = prompt_tokens
        self.generation = int(generation)
        self.created_at = time.monotonic()
        self.events: queue.Queue[EngineEvent] = queue.Queue()
        self.cancelled = threading.Event()
        self.paused = threading.Event()
        self.finished = threading.Event()
        self.done_stats: DoneStats | None = None
        self.error: str | None = None
        self.crash: EngineCrashReport | None = None
        self.generated_tokens: int = 0
        self.first_progress_timeout: float | None = None
        self.terminal_kind: str | None = None
        self.terminal_generation: int | None = None

    def stop(self) -> bool:
        """Cancel only this slot without disturbing sibling slots."""
        self.cancelled.set()
        cur_gen = getattr(self._engine, "process_generation", None)
        if cur_gen is not None and self.generation and cur_gen != self.generation:
            return False
        try:
            return self._engine.stop(rid=self.rid, generation=self.generation)
        except TypeError:
            return self._engine.stop(rid=self.rid)

    def pause(self, *, keep: bool = False) -> bool:
        """Pause only this slot."""
        self.paused.set()
        cur_gen = getattr(self._engine, "process_generation", None)
        if cur_gen is not None and self.generation and cur_gen != self.generation:
            return False
        try:
            return self._engine.pause(rid=self.rid, keep=keep, generation=self.generation)
        except TypeError:
            return self._engine.pause(rid=self.rid, keep=keep)

    def iter_events(self, *, timeout: float | None = None) -> Iterator[EngineEvent]:
        """Limit inactivity between progress events, allowing a longer silent prefill."""
        initial = self.first_progress_timeout if self.first_progress_timeout is not None else timeout
        deadline = None if initial is None else time.monotonic() + initial
        prompt_read = 0
        while True:
            wait = None
            if deadline is not None:
                wait = max(0.0, deadline - time.monotonic())
                if wait == 0.0 and self.events.empty():
                    self.stop()
                    raise TimeoutError(
                        f"slot {self.slot_id} (rid={self.rid}) timed out waiting for engine"
                    )
            try:
                ev = self.events.get(timeout=0.25 if wait is None else min(0.25, wait))
            except queue.Empty:
                if self.finished.is_set() and self.events.empty():
                    break
                continue
            advanced = ev.kind == "tok" and ev.token_id is not None
            if ev.kind == "pp":
                read = (ev.data or {}).get("read", 0)
                if read > prompt_read:
                    prompt_read = read
                    advanced = True
            if advanced and timeout is not None:
                deadline = time.monotonic() + timeout
            yield ev
            if ev.kind in ("done", "crash"):
                break
            if ev.kind == "err" and self.finished.is_set() and self.events.empty():
                break


# ---------------------------------------------------------------------------
# EngineProcess: maya-core --serve process & slot multiplexer
# ---------------------------------------------------------------------------


class EngineProcess:
    """Manages a ``maya-core --serve`` child process over stdin/stdout lines.

    Features:
      - Handshake parsing for ``INFO``, ``NOTE``, ``STAT``, and ``READY``.
      - ``--parallel N`` slot multiplexing via ``rid=<id>`` and/or ``SLOT <id>``.
      - Clean per-slot ``STOP`` / ``PAUSE`` cancellation isolated from sibling slots.
      - Unexpected crash/EOF detection with ``EngineCrashReport`` and optional
        automatic restart recovery.
      - Deterministic pipe/thread cleanup so zero ``ResourceWarning``s occur.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        parallel: int = 1,
        auto_serve_flag: bool = True,
        ready_timeout: float = 600.0,
        ready_max_timeout: float | None = None,
        quit_timeout: float = 5.0,
        auto_restart: bool = False,
        max_restarts: int = 3,
        slot_prefix_wire: bool = False,
        vision_gpu: int | str | None = None,
        on_crash: Callable[[EngineCrashReport], None] | None = None,
        on_stat: Callable[[dict[str, int | float | str]], None] | None = None,
        on_note: Callable[[str], None] | None = None,
        on_stderr_line: Callable[[str], None] | None = None,
        wait_gpu_release_fn: Callable[[int | None], bool] | None = None,
        log_path: str | Path | None = None,
        log_max_bytes: int = ENGINE_LOG_MAX_BYTES,
    ) -> None:
        if not command:
            raise ValueError("command must be a non-empty argv sequence")
        self._base_command = list(command)
        self._cwd = str(cwd) if cwd is not None else None
        self._env = dict(env) if env is not None else None
        self._vision_gpu = str(vision_gpu) if vision_gpu is not None else None
        self._requested_parallel = max(1, int(parallel))
        self._auto_serve_flag = auto_serve_flag
        self._ready_timeout = float(ready_timeout)
        self._ready_max_timeout = float(ready_max_timeout) if ready_max_timeout is not None else None
        self._quit_timeout = float(quit_timeout)
        self._auto_restart = bool(auto_restart)
        self._max_restarts = max(0, int(max_restarts))
        self._slot_prefix_wire = bool(slot_prefix_wire)
        self._on_crash = on_crash
        self._on_stat = on_stat
        self._on_note = on_note
        self._on_stderr_line = on_stderr_line
        self._wait_gpu_release_fn = wait_gpu_release_fn
        self._log_max_bytes = max(1, int(log_max_bytes))
        self._log_path: Path | None = self._resolve_engine_log_path(log_path)
        self._engine_log: _RotatingEngineLog | None = None
        self._last_pid: int | None = None

        self._proc: subprocess.Popen[str] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=200)

        self._lifecycle_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._slot_lock = threading.Lock()
        self._slot_cond = threading.Condition(self._slot_lock)
        self._startup_activity_lock = threading.Lock()
        self._last_startup_activity: float = 0.0

        self._closing = False
        self._started = False
        self._crashed = False
        self._process_generation = 0
        self._next_rid = 1
        self._free_slots: collections.deque[int] = collections.deque()
        self._slots_by_rid: dict[int, SlotHandle] = {}
        self._slots_by_id: dict[int, SlotHandle] = {}
        self._sticky_slot: int | None = None
        self._single_active_rid: int | None = None

        self.handshake: ReadyHandshake | None = None
        self.info: dict[str, int | float | str] = {}
        self.stats: dict[str, int | float | str] = {}
        self.last_crash: EngineCrashReport | None = None
        self.restart_count: int = 0

    # -- Properties ---------------------------------------------------------

    @property
    def log_path(self) -> Path | None:
        return self._log_path

    def _resolve_engine_log_path(self, explicit: str | Path | None) -> Path | None:
        if explicit is not None:
            raw = os.fspath(explicit).strip()
            return Path(raw) if raw else None
        eff_env: dict[str, str] = dict(os.environ)
        if self._env:
            eff_env.update(self._env)
        if not (eff_env.get(ENV_DATA_DIR) or eff_env.get(ENV_LOG_DIR)):
            return None
        try:
            resolved = resolve_paths(env=eff_env)
            log_dir = getattr(resolved, "logs_dir", None) or resolved.log_dir
            return Path(log_dir) / ENGINE_LOG_FILENAME
        except (OSError, ValueError):
            return None

    def _close_engine_log(self) -> None:
        log = self._engine_log
        self._engine_log = None
        if log is not None:
            log.close()

    @property
    def process_generation(self) -> int:
        return self._process_generation

    @property
    def parallel(self) -> int:
        if self.handshake is not None:
            return self.handshake.parallel
        return self._requested_parallel

    @property
    def max_context(self) -> int:
        return self.handshake.max_context if self.handshake is not None else 0

    @property
    def can_stop(self) -> bool:
        return self.handshake.can_stop if self.handshake is not None else False

    @property
    def can_pause(self) -> bool:
        return self.handshake.can_pause if self.handshake is not None else False

    @property
    def is_running(self) -> bool:
        # N04: Lock-free atomic state snapshot so status readers NEVER block on _lifecycle_lock during startup!
        started = self._started
        crashed = self._crashed
        proc = self._proc
        return bool(started and not crashed and proc is not None and proc.poll() is None)

    @property
    def active_slot_count(self) -> int:
        with self._slot_lock:
            return len(self._slots_by_rid)

    def build_command(self) -> list[str]:
        """Construct the final argv passed to ``subprocess.Popen``."""
        cmd = list(self._base_command)
        if self._auto_serve_flag and "--serve" not in cmd:
            cmd.append("--serve")
        if (
            self._auto_serve_flag
            and self._requested_parallel > 1
            and "--parallel" not in cmd
        ):
            cmd.extend(["--parallel", str(self._requested_parallel)])
        return cmd

    # -- Context manager ----------------------------------------------------

    def __enter__(self) -> EngineProcess:
        if not self._started:
            self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- Startup & shutdown -------------------------------------------------

    def start(self) -> ReadyHandshake:
        """Spawn the engine subprocess and complete the ``INFO``/``READY`` handshake."""
        with self._lifecycle_lock:
            if self.is_running and self.handshake is not None:
                return self.handshake

            self._cleanup_process_locked()
            self._closing = False
            self._crashed = False
            self._stderr_lines.clear()
            self.info = {}
            self.stats = {}
            self._sticky_slot = None
            self._single_active_rid = None

            cmd = self.build_command()
            proc_env = utf8_subprocess_env(overrides=self._env)
            vision_gpu_env = self._vision_gpu
            if vision_gpu_env is None and (
                self._env is None or "MAYA_VISION_GPU" not in self._env
            ):
                vision_gpu_env = os.environ.get("MAYA_VISION_GPU")
            if vision_gpu_env is not None and "MAYA_VISION_GPU" not in (self._env or {}):
                proc_env["MAYA_VISION_GPU"] = str(vision_gpu_env)

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self._cwd,
                    env=proc_env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
            except OSError as exc:
                raise EngineStartupError(f"failed to spawn engine {cmd!r}: {exc}") from exc

            self._proc = proc
            self._last_pid = int(proc.pid) if getattr(proc, 'pid', None) else None
            self._close_engine_log()
            if self._log_path is not None:
                self._engine_log = _RotatingEngineLog(
                    self._log_path,
                    max_bytes=self._log_max_bytes,
                    backup_count=ENGINE_LOG_BACKUP_COUNT,
                )
            self._stderr_thread = threading.Thread(
                target=self._stderr_loop,
                args=(proc.stderr, self._engine_log),
                name="maya-engine-stderr",
                daemon=True,
            )
            self._stderr_thread.start()

            handshake = self._await_ready(proc)
            self.handshake = handshake
            with self._slot_lock:
                self._process_generation += 1
                gen = self._process_generation
                self._free_slots = collections.deque(range(handshake.parallel))
                self._slots_by_rid.clear()
                self._slots_by_id.clear()
            self._started = True

            self._stdout_thread = threading.Thread(
                target=self._stdout_loop,
                args=(proc, gen),
                name="maya-engine-stdout",
                daemon=True,
            )
            self._stdout_thread.start()
            return handshake

    def _mark_startup_activity(self, ts: float | None = None) -> None:
        now = time.monotonic() if ts is None else float(ts)
        with self._startup_activity_lock:
            if now > self._last_startup_activity:
                self._last_startup_activity = now

    def _get_startup_activity(self) -> float:
        with self._startup_activity_lock:
            return self._last_startup_activity

    def _await_ready(self, proc: subprocess.Popen[str]) -> ReadyHandshake:
        """Read startup stdout lines until ``READY`` with progress-aware stall timeout."""
        assert proc.stdout is not None
        result_box: list[ReadyHandshake | BaseException] = []
        done_evt = threading.Event()
        start_ts = time.monotonic()
        with self._startup_activity_lock:
            self._last_startup_activity = start_ts

        def _reader() -> None:
            try:
                while True:
                    line = proc.stdout.readline()  # type: ignore[union-attr]
                    if line == "":
                        rc = proc.poll()
                        tail = self._stderr_tail()
                        raise EngineStartupError(
                            f"engine exited before READY (rc={rc}): {tail or 'EOF'}"
                        )
                    stripped = line.rstrip("\r\n")
                    if not stripped:
                        continue
                    self._mark_startup_activity()
                    if stripped.startswith("INFO ") or stripped == "INFO":
                        self.info.update(parse_info_line(stripped))
                    elif stripped.startswith("STAT "):
                        parsed = parse_stat_line(stripped)
                        self.stats.update(parsed)
                        if self._on_stat is not None:
                            self._on_stat(parsed)
                    elif stripped.startswith("NOTE "):
                        if self._on_note is not None:
                            self._on_note(stripped[5:])
                    elif stripped.startswith("READY "):
                        parsed_hs = parse_ready_line(stripped)
                        result_box.append(
                            ReadyHandshake(
                                max_context=parsed_hs.max_context,
                                can_stop=parsed_hs.can_stop,
                                can_pause=parsed_hs.can_pause,
                                parallel=parsed_hs.parallel,
                                raw=parsed_hs.raw,
                                info=dict(self.info),
                            )
                        )
                        return
            except BaseException as exc:  # noqa: BLE001
                result_box.append(exc)
            finally:
                done_evt.set()

        t = threading.Thread(target=_reader, name="maya-engine-ready", daemon=True)
        t.start()
        stall_timeout = max(0.01, float(self._ready_timeout))
        max_timeout = (
            max(stall_timeout, float(self._ready_max_timeout))
            if self._ready_max_timeout is not None
            else max(stall_timeout, stall_timeout * 6.0)
        )
        hard_deadline = start_ts + max_timeout
        hit_hard_cap = False
        while not done_evt.is_set():
            now = time.monotonic()
            last_act = self._get_startup_activity()
            stall_deadline = min(last_act + stall_timeout, hard_deadline)
            remaining = stall_deadline - now
            if remaining <= 0.0:
                hit_hard_cap = now >= hard_deadline
                break
            done_evt.wait(timeout=min(remaining, 0.25))
        if not done_evt.is_set() and t.is_alive():
            elapsed = max(0.0, time.monotonic() - start_ts)
            self._cleanup_process_locked()
            t.join(timeout=1.0)
            if hit_hard_cap:
                raise EngineStartupError(
                    f"timed out after {elapsed:.1f}s waiting for READY (max startup cap {max_timeout:.1f}s reached)"
                )
            raise EngineStartupError(
                f"timed out after {self._ready_timeout:.1f}s waiting for READY"
            )
        t.join(timeout=1.0)
        if not result_box:
            self._cleanup_process_locked()
            raise EngineStartupError("engine startup aborted without READY")
        item = result_box[0]
        if isinstance(item, BaseException):
            self._cleanup_process_locked()
            if isinstance(item, EngineStartupError):
                raise item
            raise EngineStartupError(str(item)) from item
        return item

    def restart(self) -> ReadyHandshake:
        """Cleanly close any existing process and start a fresh one."""
        with self._lifecycle_lock:
            self.close()
            self.restart_count += 1
            hs = self.start()
            if self.last_crash is not None:
                self.last_crash.recovered = True
                self.last_crash.restart_count = self.restart_count
            return hs

    def quit(self) -> None:
        """Send ``QUIT`` and cleanly close the engine process."""
        self.close()

    def close(self) -> None:
        """Stop active work, send ``QUIT``, close all pipes, and join threads."""
        with self._lifecycle_lock:
            self._closing = True
            proc = self._proc
            if proc is not None and proc.poll() is None:
                try:
                    if self.active_slot_count > 0 and self.can_stop:
                        self._write_line("STOP")
                    self._write_line("QUIT")
                except OSError:
                    pass
                try:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=self._quit_timeout)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)

            self._cleanup_process_locked()
            self._started = False

    def _cleanup_process_locked(self) -> None:
        """Close all stdio handles and join background threads deterministically."""
        proc = self._proc
        self._proc = None
        pid_to_release = int(proc.pid) if (proc is not None and getattr(proc, "pid", None)) else self._last_pid
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

        cur = threading.current_thread()
        if self._stdout_thread is not None and self._stdout_thread is not cur:
            self._stdout_thread.join(timeout=2.0)
        self._stdout_thread = None
        if self._stderr_thread is not None and self._stderr_thread is not cur:
            self._stderr_thread.join(timeout=2.0)
        self._stderr_thread = None
        self._close_engine_log()

        if pid_to_release is not None and self._wait_gpu_release_fn is not None:
            try:
                self._wait_gpu_release_fn(pid_to_release)
            except Exception:
                pass
        self._last_pid = None

        with self._slot_cond:
            for handle in list(self._slots_by_rid.values()):
                if not handle.finished.is_set():
                    handle.finished.set()
                    handle.events.put(
                        EngineEvent(
                            kind="done",
                            slot_id=handle.slot_id,
                            rid=handle.rid,
                            done=DoneStats(
                                generated=handle.generated_tokens,
                                prompt_tokens=handle.prompt_tokens,
                                finish="cancel",
                            ),
                        )
                    )
            self._slots_by_rid.clear()
            self._slots_by_id.clear()
            self._slot_cond.notify_all()

    # -- Request submission & slot control ----------------------------------

    def generate(
        self,
        req: GenerationRequest,
        *,
        slot_timeout: float | None = 30.0,
    ) -> SlotHandle:
        """Acquire a free slot, send ``GEN``, and return its ``SlotHandle``."""
        if not self.is_running:
            if self._crashed and self._auto_restart and self.restart_count < self._max_restarts:
                self.restart()
            elif self.last_crash is not None and self._crashed:
                raise EngineCrashError(self.last_crash)
            else:
                raise EngineError("engine is not running", reason_code="engine_child_exit")

        pinned_slot: int | None = None
        if req.id_slot is not None:
            if isinstance(req.id_slot, bool) or int(req.id_slot) < -1:
                raise ValueError("id_slot must be an integer >= -1")
            if int(req.id_slot) >= 0:
                pinned_slot = int(req.id_slot)
                if pinned_slot >= self.parallel:
                    raise EngineError(
                        f"requested slot {pinned_slot} is out of range (0..{self.parallel - 1})"
                    )

        slot_id, rid, handle = self._acquire_slot(
            len(req.prompt_ids), timeout=slot_timeout, pinned_slot=pinned_slot
        )
        use_rid = rid if self.parallel > 1 else None
        line = self._format_request_line(req, rid=use_rid, slot_id=slot_id)
        try:
            self._write_line(line)
        except OSError as exc:
            self._release_slot(rid, generation=handle.generation)
            if self.last_crash is not None:
                raise EngineCrashError(self.last_crash) from exc
            raise EngineError(f"failed writing GEN line: {exc}", reason_code="engine_child_exit") from exc
        return handle

    def _format_request_line(
        self,
        req: GenerationRequest,
        *,
        rid: int | None,
        slot_id: int,
    ) -> str:
        return format_gen_line(
            req,
            rid=rid,
            slot_id=slot_id,
            emit_slot_prefix=self._slot_prefix_wire and self.parallel > 1,
        )

    def stop(
        self,
        *,
        rid: int | None = None,
        slot_id: int | None = None,
        generation: int | None = None,
    ) -> bool:
        """Send ``STOP`` for a specific ``rid``/``slot_id``, or all active slots."""
        target_handle: SlotHandle | None = None
        with self._slot_lock:
            if generation is not None and generation != self._process_generation:
                return False
            if rid is not None:
                target_handle = self._slots_by_rid.get(rid)
            elif slot_id is not None:
                target_handle = self._slots_by_id.get(slot_id)
            elif self.parallel == 1 and self._single_active_rid is not None:
                target_handle = self._slots_by_rid.get(self._single_active_rid)

            if rid is not None or slot_id is not None:
                if target_handle is None or (generation is not None and target_handle.generation != generation):
                    return False
                target_handle.cancelled.set()
            else:
                for h in self._slots_by_rid.values():
                    h.cancelled.set()

        if not self.can_stop:
            return True

        if target_handle is not None and self.parallel > 1:
            if self._slot_prefix_wire:
                cmd = f"SLOT {target_handle.slot_id} STOP {target_handle.rid}"
            else:
                cmd = f"STOP {target_handle.rid}"
        else:
            cmd = "STOP"
        try:
            return self._write_line(cmd, target=target_handle)
        except OSError:
            return False

    def pause(
        self,
        *,
        rid: int | None = None,
        slot_id: int | None = None,
        keep: bool = False,
        generation: int | None = None,
    ) -> bool:
        """Send ``PAUSE`` (optionally with ``keep``) for one slot or all slots."""
        target_handle: SlotHandle | None = None
        with self._slot_lock:
            if generation is not None and generation != self._process_generation:
                return False
            if rid is not None:
                target_handle = self._slots_by_rid.get(rid)
            elif slot_id is not None:
                target_handle = self._slots_by_id.get(slot_id)
            elif self.parallel == 1 and self._single_active_rid is not None:
                target_handle = self._slots_by_rid.get(self._single_active_rid)
            if rid is not None or slot_id is not None:
                if target_handle is None or (generation is not None and target_handle.generation != generation):
                    return False
            if target_handle is not None:
                target_handle.paused.set()

        if not self.can_pause:
            return False

        suffix = " keep" if keep else ""
        if target_handle is not None and self.parallel > 1:
            if self._slot_prefix_wire:
                cmd = f"SLOT {target_handle.slot_id} PAUSE {target_handle.rid}{suffix}"
            else:
                cmd = f"PAUSE {target_handle.rid}{suffix}"
        else:
            cmd = f"PAUSE{suffix}"
        try:
            return self._write_line(cmd, target=target_handle)
        except OSError:
            return False

    def validate_grammar(self, source: str) -> None:
        """Use the same CPU-only parser as decode, before HTTP headers or GEN."""
        if self.info.get("grammar") != 1:
            raise ValueError("native grammar unavailable; enable MAYA_DS4_GRAMMAR=1 on a supported DS4 engine")
        try:
            result = subprocess.run(
                [self._base_command[0], "--grammar-check"], input=source,
                text=True, encoding="utf-8", capture_output=True, timeout=10,
                cwd=self._cwd, env={**os.environ, **(self._env or {})},
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("native grammar preflight failed") from exc
        if result.returncode:
            raise ValueError(result.stderr.strip()[:1024] or "invalid native grammar")

    def health(self) -> dict[str, Any]:
        """Return a sanitized structured health & telemetry snapshot (P1-06)."""
        from ..runtime_parity import sanitize_crash_text

        safe_info: dict[str, Any] = {}
        for k, v in self.info.items():
            kl = str(k).lower()
            if any(tok in kl for tok in ("key", "token", "secret", "password", "auth", "cookie", "env", "cmd", "command", "prompt", "path")):
                continue
            safe_info[str(k)] = sanitize_crash_text(v) if isinstance(v, str) else v

        safe_crash: dict[str, Any] | None = None
        if self.last_crash is not None:
            raw_c = self.last_crash.to_dict()
            safe_crash = {
                "exit_code": raw_c.get("exit_code"),
                "signal": raw_c.get("signal"),
                "category": raw_c.get("category"),
                "summary": sanitize_crash_text(str(raw_c.get("summary") or raw_c.get("message") or "")),
            }

        return {
            "status": "ok" if self.is_running else ("crashed" if self._crashed else "stopped"),
            "running": self.is_running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": self.active_slot_count,
            "can_stop": self.can_stop,
            "can_pause": self.can_pause,
            "info": safe_info,
            "stats": dict(self.stats),
            "restart_count": self.restart_count,
            "last_crash": safe_crash,
        }

    # -- Internal slot allocation & I/O -------------------------------------

    def _acquire_slot(
        self,
        prompt_tokens: int,
        *,
        timeout: float | None,
        pinned_slot: int | None = None,
    ) -> tuple[int, int, SlotHandle]:
        deadline = None if timeout is None else (time.monotonic() + timeout)
        with self._slot_cond:
            while (
                (pinned_slot is not None and pinned_slot not in self._free_slots)
                or (pinned_slot is None and not self._free_slots)
            ):
                if self._crashed or self._closing:
                    if self.last_crash is not None:
                        raise EngineCrashError(self.last_crash)
                    raise EngineError("engine stopped while waiting for a slot", reason_code="engine_child_exit")
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        if pinned_slot is not None:
                            raise EngineBusyError(f"engine slot {pinned_slot} is busy")
                        raise EngineBusyError(
                            f"all {self.parallel} engine slots are busy"
                        )
                    self._slot_cond.wait(timeout=rem)
                else:
                    self._slot_cond.wait(timeout=0.25)

            if pinned_slot is not None:
                self._free_slots.remove(pinned_slot)
                slot_id = pinned_slot
            else:
                slot_id = self._free_slots.popleft()
            rid = self._next_rid
            self._next_rid += 1
            handle = SlotHandle(
                self,
                slot_id=slot_id,
                rid=rid,
                prompt_tokens=prompt_tokens,
                generation=self._process_generation,
            )
            self._slots_by_rid[rid] = handle
            self._slots_by_id[slot_id] = handle
            if self.parallel == 1:
                self._single_active_rid = rid
            return slot_id, rid, handle

    def _release_slot(self, rid: int, *, generation: int | None = None) -> None:
        with self._slot_cond:
            if generation is not None and generation != self._process_generation:
                return
            existing = self._slots_by_rid.get(rid)
            if existing is not None and generation is not None and existing.generation != generation:
                return
            handle = self._slots_by_rid.pop(rid, None)
            if handle is not None:
                if self._slots_by_id.get(handle.slot_id) is handle:
                    self._slots_by_id.pop(handle.slot_id, None)
                if handle.slot_id not in self._free_slots:
                    self._free_slots.append(handle.slot_id)
                if self._single_active_rid == rid:
                    self._single_active_rid = None
                handle.finished.set()
            self._slot_cond.notify_all()

    def _write_line(self, line: str, *, target: SlotHandle | None = None) -> bool:
        with self._write_lock:
            proc = self._proc
            # Recheck slot ownership and generation under the write lock that orders
            # GEN, STOP, and PAUSE. _resolve_handle releases _slot_lock before pipe I/O.
            if target is not None and (
                target.finished.is_set()
                or self._resolve_handle(rid=target.rid, generation=target.generation) is not target
            ):
                return False
            if proc is None or proc.stdin is None or proc.stdin.closed:
                raise OSError("engine stdin is closed")
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            return True

    def _stderr_loop(self, stream: Any, engine_log: _RotatingEngineLog | None = None) -> None:
        if stream is None:
            if engine_log is not None:
                engine_log.close()
            return
        try:
            for raw in stream:
                cleaned_line = raw.rstrip("\r\n")
                if cleaned_line:
                    self._mark_startup_activity()
                self._stderr_lines.append(cleaned_line)
                if engine_log is not None:
                    engine_log.write_line(cleaned_line)
                if self._on_stderr_line is not None:
                    try:
                        self._on_stderr_line(cleaned_line)
                    except Exception:
                        pass
        except (OSError, ValueError):
            pass
        finally:
            if engine_log is not None:
                engine_log.close()

    def _stderr_tail(self, max_lines: int = 20) -> str:
        lines = list(self._stderr_lines)[-max_lines:]
        return "\n".join(lines)

    # -- Stdout protocol multiplexer ----------------------------------------

    def _stdout_loop(
        self,
        proc: subprocess.Popen[str],
        generation: int | None = None,
    ) -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        try:
            for raw in stdout:
                line = raw.rstrip("\r\n")
                if not line:
                    continue
                self._dispatch_line(line, generation=generation)
        except (OSError, ValueError):
            pass
        finally:
            if not self._closing:
                self._handle_unexpected_eof(proc, generation=generation)

    def _resolve_handle(
        self,
        *,
        rid: int | None = None,
        slot_id: int | None = None,
        generation: int | None = None,
    ) -> SlotHandle | None:
        with self._slot_lock:
            if generation is not None and generation != self._process_generation:
                return None
            # Fail closed on explicit rid: never fall through to another live slot.
            if rid is not None:
                handle = self._slots_by_rid.get(rid)
                if handle is None:
                    return None
                if generation is not None and handle.generation != generation:
                    return None
                return handle
            # Fail closed on explicit slot_id: never fall through to another live slot.
            if slot_id is not None:
                handle = self._slots_by_id.get(slot_id)
                if handle is None:
                    return None
                if generation is not None and handle.generation != generation:
                    return None
                return handle
            if self._sticky_slot is not None and self._sticky_slot in self._slots_by_id:
                handle = self._slots_by_id[self._sticky_slot]
                if generation is None or handle.generation == generation:
                    return handle
                return None
            if self._single_active_rid is not None:
                handle = self._slots_by_rid.get(self._single_active_rid)
                if handle is not None and (generation is None or handle.generation == generation):
                    return handle
                return None
            if len(self._slots_by_rid) == 1:
                handle = next(iter(self._slots_by_rid.values()))
                if generation is None or handle.generation == generation:
                    return handle
                return None
            return None

    def _dispatch_line(self, line: str, *, generation: int | None = None) -> None:
        if generation is not None and generation != self._process_generation:
            return
        parts = line.split()
        if not parts:
            return

        explicit_slot: int | None = None
        if parts[0] == "SLOT":
            if len(parts) < 2:
                return
            try:
                slot_num = int(parts[1])
            except ValueError:
                return
            if len(parts) == 2:
                self._sticky_slot = slot_num
                return
            explicit_slot = slot_num
            parts = parts[2:]
            line = " ".join(parts)

        verb = parts[0]

        if verb == "STAT":
            parsed = parse_stat_line(line)
            self.stats.update(parsed)
            if self._on_stat is not None:
                self._on_stat(parsed)
            return

        if verb == "NOTE":
            note_text = line[5:] if len(line) > 5 else ""
            if self._on_note is not None:
                self._on_note(note_text)
            return

        if verb == "INFO":
            self.info.update(parse_info_line(line))
            return

        multi = self.parallel > 1 and explicit_slot is None and self._sticky_slot is None
        effective_slot = explicit_slot if explicit_slot is not None else self._sticky_slot

        if verb in ("TOK", "T"):
            rest = parts[1:]
            rid: int | None = None
            if multi and len(rest) >= 2:
                try:
                    rid = int(rest[0])
                    rest = rest[1:]
                except ValueError:
                    return
            if not rest:
                return
            try:
                tok_id = int(rest[0])
            except ValueError:
                return
            tok_text = " ".join(rest[1:]) if len(rest) > 1 else None
            handle = self._resolve_handle(rid=rid, slot_id=effective_slot, generation=generation)
            if handle is not None:
                handle.generated_tokens += 1
                handle.events.put(
                    EngineEvent(
                        kind="tok",
                        slot_id=handle.slot_id,
                        rid=handle.rid,
                        token_id=tok_id,
                        text=tok_text,
                    )
                )
            return

        if verb == "PP":
            rest = parts[1:]
            rid = None
            if multi and len(rest) >= 3:
                try:
                    rid = int(rest[0])
                    rest = rest[1:]
                except ValueError:
                    return
            handle = self._resolve_handle(rid=rid, slot_id=effective_slot, generation=generation)
            if handle is not None and len(rest) >= 2:
                data: dict[str, Any] = {}
                try:
                    data["read"] = int(rest[0])
                    data["total"] = int(rest[1])
                    if len(rest) > 2:
                        data["ms"] = float(rest[2])
                    if len(rest) > 3:
                        data["tok_s"] = float(rest[3])
                    if len(rest) > 4:
                        data["reused"] = int(rest[4])
                except ValueError:
                    pass
                handle.events.put(
                    EngineEvent(kind="pp", slot_id=handle.slot_id, rid=handle.rid, data=data)
                )
            return

        if verb == "LP":
            rest = parts[1:]
            rid = None
            if multi and len(rest) >= 3:
                try:
                    rid = int(rest[0])
                    rest = rest[1:]
                except ValueError:
                    return
            handle = self._resolve_handle(rid=rid, slot_id=effective_slot, generation=generation)
            if handle is not None and len(rest) >= 2:
                try:
                    tok_id = int(rest[0])
                    lp = float(rest[1])
                    alts: list[tuple[int, float]] = []
                    for item in rest[2:]:
                        if ":" in item:
                            aid, alp = item.split(":", 1)
                            alts.append((int(aid), float(alp)))
                    handle.events.put(
                        EngineEvent(
                            kind="lp",
                            slot_id=handle.slot_id,
                            rid=handle.rid,
                            token_id=tok_id,
                            logprob=lp,
                            top_logprobs=alts,
                        )
                    )
                except ValueError:
                    pass
            return

        if verb == "DP":
            rest = parts[1:]
            rid = None
            if multi and rest and rest[0].isdigit():
                rid = int(rest[0])
                rest = rest[1:]
            handle = self._resolve_handle(rid=rid, slot_id=effective_slot, generation=generation)
            if handle is not None:
                handle.events.put(
                    EngineEvent(
                        kind="dp",
                        slot_id=handle.slot_id,
                        rid=handle.rid,
                        data=parse_kv_tokens(rest),
                    )
                )
            return

        if verb == "ERR":
            rest = parts[1:]
            rid = None
            if multi and rest and rest[0].isdigit():
                rid = int(rest[0])
                rest = rest[1:]
            msg = " ".join(rest) if rest else "engine error"
            handle = self._resolve_handle(rid=rid, slot_id=effective_slot, generation=generation)
            if handle is not None:
                handle.error = msg
                handle.events.put(
                    EngineEvent(
                        kind="err",
                        slot_id=handle.slot_id,
                        rid=handle.rid,
                        error=msg,
                    )
                )
            return

        if verb == "DONE":
            rest = parts[1:]
            rid = None
            if multi and rest and rest[0].isdigit():
                rid = int(rest[0])
                rest = rest[1:]
            stats = parse_done_fields(rest)
            handle = self._resolve_handle(rid=rid, slot_id=effective_slot, generation=generation)
            if handle is not None:
                if generation is not None and handle.generation != generation:
                    return
                handle.done_stats = stats
                handle.terminal_kind = "done"
                handle.terminal_generation = handle.generation
                handle.events.put(
                    EngineEvent(
                        kind="done",
                        slot_id=handle.slot_id,
                        rid=handle.rid,
                        done=stats,
                    )
                )
                if self._sticky_slot == handle.slot_id:
                    self._sticky_slot = None
                self._release_slot(handle.rid, generation=handle.generation)
            return

    def _handle_unexpected_eof(
        self,
        proc: subprocess.Popen[str],
        generation: int | None = None,
    ) -> None:
        """Record an unexpected engine exit/EOF and fail all in-flight slots."""
        if generation is not None and generation != self._process_generation:
            return
        try:
            exit_code = proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            exit_code = proc.poll()

        with self._slot_cond:
            if generation is not None and generation != self._process_generation:
                return
            if self._proc is not None and self._proc is not proc:
                return
            active_handles = [
                h
                for h in self._slots_by_rid.values()
                if generation is None or h.generation == generation
            ]
            active_rids = [h.rid for h in active_handles]
            tail = sanitize_crash_text(self._stderr_tail())
            diag = classify_exit_code(exit_code)
            if exit_code is not None:
                diag_tag = (
                    f"{diag['name']} ({diag['hex']})"
                    if diag.get("category") in ("ntstatus", "signal")
                    else f"exit_code={exit_code}"
                )
                reason = f"unexpected EOF on engine stdout ({diag_tag})"
            else:
                reason = "unexpected EOF on engine stdout"
            report = EngineCrashReport(
                timestamp=time.time(),
                exit_code=exit_code,
                reason=reason,
                stderr_tail=tail,
                active_rids=active_rids,
                recovered=False,
                restart_count=self.restart_count,
                exit_diagnosis=diag,
            )
            self._crashed = True
            self.last_crash = report
            for handle in active_handles:
                handle.crash = report
                handle.error = report.reason
                handle.terminal_kind = "eof"
                handle.terminal_generation = handle.generation
                handle.finished.set()
                handle.events.put(
                    EngineEvent(
                        kind="crash",
                        slot_id=handle.slot_id,
                        rid=handle.rid,
                        error=report.reason,
                        crash=report,
                    )
                )
            self._slots_by_rid.clear()
            self._slots_by_id.clear()
            self._free_slots.clear()
            self._single_active_rid = None
            self._slot_cond.notify_all()

        if self._on_crash is not None:
            try:
                self._on_crash(report)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# LegacyEngineAdapter: compatibility layer for legacy maya-* engines
# ---------------------------------------------------------------------------


LEGACY_ENGINE_KINDS: tuple[str, ...] = (
    "maya-ds4",
    "maya-glm",
    "maya-hy4",
    "maya-ik2",
    "maya-ling",
    "maya-mm3",
    "maya-nemochonk",
)


def detect_legacy_kind(executable: str | Path, info: Mapping[str, Any] | None = None) -> str:
    """Identify the legacy engine family from INFO or executable basename."""
    if info and isinstance(info.get("engine_kind"), str) and info["engine_kind"]:
        return str(info["engine_kind"])
    stem = Path(executable).stem.lower()
    for prefix in LEGACY_ENGINE_KINDS:
        if stem.startswith(prefix):
            return prefix.removeprefix("maya-")
    return stem or "legacy"


class LegacyEngineAdapter(EngineProcess):
    """Adapter wrapping legacy ``maya-*`` binaries behind the ``EngineProcess`` API.

    Translates legacy CLI flags (such as ``--max-context`` -> ``--ctx`` for
    ``maya-ling``), strips ``maya-core``-only ``GEN`` keys unless advertised in
    ``INFO``, and gracefully degrades ``STOP`` on engines that omit ``stop``
    from ``READY``.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        legacy_kind: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(command, **kwargs)
        self._explicit_kind = legacy_kind

    @property
    def legacy_kind(self) -> str:
        if self._explicit_kind:
            return self._explicit_kind
        return detect_legacy_kind(self._base_command[0], self.info)

    def build_command(self) -> list[str]:
        cmd = super().build_command()
        kind = self.legacy_kind
        if kind == "ling":
            translated: list[str] = []
            for arg in cmd:
                translated.append("--ctx" if arg == "--max-context" else arg)
            return translated
        return cmd

    def _format_request_line(
        self,
        req: GenerationRequest,
        *,
        rid: int | None,
        slot_id: int,
    ) -> str:
        # Filter maya-core-only keys when not advertised in legacy INFO.
        allowed: set[str] = set()
        if self.info.get("cvec"):
            allowed.add("cvec")
        if self.info.get("ablate"):
            allowed.add("ablate")
        if self.info.get("think_soft"):
            allowed.update({"think_soft", "think_stop", "think_weak", "think_dig"})

        filtered = GenerationRequest(
            prompt_ids=req.prompt_ids,
            max_new=req.max_new,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            seed=req.seed,
            penalty_repeat=req.penalty_repeat,
            penalty_freq=req.penalty_freq,
            penalty_present=req.penalty_present,
            penalty_last_n=req.penalty_last_n,
            think_budget=req.think_budget,
            think_end=req.think_end,
            think_end_also=req.think_end_also if self.info.get("think_soft") else None,
            stop_ids=req.stop_ids,
            logprobs=req.logprobs if self.info.get("logprobs") else None,
            extra_params=dict(req.extra_params),
        )
        return format_gen_line(
            filtered,
            rid=rid,
            slot_id=slot_id,
            emit_slot_prefix=self._slot_prefix_wire and self.parallel > 1,
            allowed_extra_keys=allowed,
        )
