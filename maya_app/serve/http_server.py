# Spec: docs/maya-core/spec/model-template.md
# Image reference contract: docs/app/image-references.md
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Clean-room HTTP/1.1 chunked keep-alive server for Maya-Core.

Exposes:
  - ``GET  /health``
  - ``GET  /v1/models``
  - ``POST /apply-template`` (llama.cpp-compatible, issue ``#2015``)
  - ``POST /v1/chat/completions`` (OpenAI streaming SSE + non-streaming)
  - ``POST /v1/messages`` (Anthropic streaming SSE + non-streaming)

Uses ``ThreadingHTTPServer`` with ``protocol_version = "HTTP/1.1"``,
``Transfer-Encoding: chunked`` for streaming SSE, and exact ``Content-Length``
for JSON responses so persistent HTTP/1.1 connections can be reused seamlessly
across mixed streaming and non-streaming requests.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import hmac
import html as _html
import inspect
import ipaddress
import json
import re
import secrets
import shutil
import socket
import stat
import math
import os
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence
from urllib.parse import parse_qs, unquote, urlsplit

def _supports_dir_fd_quarantine() -> bool:
    """Return True when the host supports dir_fd + O_DIRECTORY + O_NOFOLLOW quarantine operations."""
    return hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW")


from .. import registry
from ..install.crypto import strict_json_loads
from ..chat.dialects import (
    ChatDialect,
    StreamParser,
    ToolCall,
    extract_prompt_images,
    repair_late_close_thinking,
)
from ..chat.renderer import TemplateRenderError
from .engine_process import (
    DoneStats,
    EngineBusyError,
    EngineCrashError,
    EngineError,
    EngineInactivityTimeoutError,
    EngineModelTransitionError,
    EngineProcess,
    EngineRefusalError,
    GenerationRequest,
    SlotHandle,
    stage_mmi1_temp_file,
)
from .mcp import (
    MAX_TURN_TOOL_BYTES,
    MAX_TURN_TOOL_CALLS,
    MCPConfigError,
    ServerMCPManager,
)
from .supervisor import EngineSupervisor, ModelRuntimeSpec, SwitchError
from .web_api import (
    MAX_REQUEST_DECODED_IMAGE_BYTES,
    MAX_REQUEST_ENCODED_IMAGE_BYTES,
    PullManager,
    SavingsTracker,
    VisionProtocolSpec,
    VisionTokenCounter,
    _is_reparse_or_symlink,
    _open_verified_parent_dir_fd,
    ablation_status,
    build_in_scope_catalog,
    format_report,
    build_sanitized_report,
    delete_leftover_file,
    extract_image_bytes,
    parse_vision_protocol_info,
    probe_nvme_temps,
    scan_leftover_files,
)
from .image_refs import ImageReferenceMiss, ImageReferences
from .loop_guard import (
    ACTION_CLOSE_THINKING,
    ACTION_PENALTY,
    ACTION_STOP,
    LoopGuard,
    detect_tool_loop,
)
from .. import config_store
from .models_control import (
    LiveRequestTracker,
    ModelsControlError,
    ModelsController,
)

MAYA_MAX_BODY_MIB_ENV = "MAYA_MAX_BODY_MIB"
DEFAULT_MAX_BODY_MIB = 64.0


class RequestBodyTooLargeError(ValueError):
    """Raised when a request body (including chunk framing/trailers) exceeds the limit."""


class BadRequestError(ValueError):
    """Raised on malformed request payloads or invalid sampling/budget parameters."""


class UnsupportedMediaTypeError(Exception):
    """Raised when a JSON mutation omits or supplies a non-JSON Content-Type (P0-S1)."""


def resolve_max_body_bytes(
    *,
    max_body_mib: float | None = None,
    max_body_bytes: int | None = None,
) -> int:
    """Resolve cumulative HTTP request body limit in bytes."""
    if max_body_bytes is not None:
        return max(1, int(max_body_bytes))
    mib = max_body_mib
    if mib is None:
        raw = os.environ.get(MAYA_MAX_BODY_MIB_ENV)
        if raw is not None and raw.strip():
            try:
                parsed = float(raw.strip())
                if math.isfinite(parsed) and parsed > 0.0:
                    mib = parsed
            except ValueError:
                pass
    if mib is None or not math.isfinite(mib) or mib <= 0.0:
        mib = DEFAULT_MAX_BODY_MIB
    return max(1, int(mib * 1024.0 * 1024.0))


class StreamRegistryError(RuntimeError):
    """Raised on resumable stream capacity, cursor, ownership, or eviction errors (P1-S5)."""

    def __init__(self, message: str, *, status: int = 400, code: str = "stream_error") -> None:
        super().__init__(message)
        self.status = status
        self.code = code


_STREAM_TERMINAL_RESERVE_BYTES = 256


def _capture_engine_info(engine: Any) -> dict[str, Any]:
    """Capture a shallow copy of ready INFO metadata from an engine object."""
    merged: dict[str, Any] = {}
    hs = getattr(engine, "handshake", None)
    hs_info = getattr(hs, "info", None)
    if isinstance(hs_info, Mapping):
        merged.update(hs_info)
    eng_info = getattr(engine, "info", None)
    if isinstance(eng_info, Mapping):
        merged.update(eng_info)
    return merged


class _RuntimeSnapshot(tuple):
    """5-tuple ``(engine, tokenizer, dialect, renderer, model_id)`` carrying runtime generation metadata (R3-08)."""

    generation: int
    was_running: bool
    engine_info: dict[str, Any]

    def __new__(
        cls,
        items: tuple[Any, Any, Any, Callable[..., str], str],
        *,
        generation: int = 0,
        was_running: bool = True,
        engine_info: Mapping[str, Any] | None = None,
    ) -> _RuntimeSnapshot:
        inst = super().__new__(cls, items)
        inst.generation = int(generation)
        inst.was_running = bool(was_running)
        inst.engine_info = dict(engine_info) if isinstance(engine_info, Mapping) else _capture_engine_info(items[0])
        return inst


class _ResumableStreamJob:
    """Owner-bound, byte- and reader-bounded SSE buffer for resumable Maya streams (P1-S5 / R3-09 / A11).

    Shares the registry's ``RLock`` through ``self._cond`` so there is a single
    lock hierarchy across registry pruning, timer expiry, appends, and active
    readers (eliminating AB-BA lock-order inversion deadlocks).
    """

    def __init__(
        self,
        job_id: str,
        *,
        owner_id: str = "local",
        max_bytes: int = 8 * 1024 * 1024,
        max_readers: int = 8,
        reserve_fn: Callable[[int], bool] | None = None,
        reserve_job_locked_fn: Callable[[_ResumableStreamJob, int], tuple[bool, list[SlotHandle]]] | None = None,
        release_fn: Callable[[int], None] | None = None,
        on_expire_fn: Callable[[str], None] | None = None,
        on_expire_self_locked_fn: Callable[[str], SlotHandle | None] | None = None,
        on_finish_fn: Callable[[str], None] | None = None,
        shared_lock: threading.RLock | None = None,
        terminal_reserve_bytes: int = _STREAM_TERMINAL_RESERVE_BYTES,
        max_live_ttl_s: float = 86400.0,
    ) -> None:
        self.job_id = job_id
        self.owner_id = owner_id
        self.created_at = time.monotonic()
        self.finished_at: float | None = None
        self.chunks: list[str | Mapping[str, Any]] = []
        self.buffered_bytes: int = 0
        self.reserved_allowance: int = max(0, int(terminal_reserve_bytes))
        self.accounted_bytes: int = self.reserved_allowance
        self.max_bytes = max(1024, int(max_bytes))
        self.max_readers = max(1, int(max_readers))
        self.max_live_ttl_s = max(0.01, float(max_live_ttl_s))
        self.active_readers: int = 0
        self.truncated = False
        self.done = False
        self.closed = False
        self.detached = False
        self.bytes_released = False
        self.cancelled = False
        self.expired = False
        self.cancel_event = threading.Event()
        self._reserve_fn = reserve_fn
        self._reserve_job_locked_fn = reserve_job_locked_fn
        self._release_fn = release_fn
        self._on_expire_fn = on_expire_fn
        self._on_expire_self_locked_fn = on_expire_self_locked_fn
        self._on_finish_fn = on_finish_fn
        self._handle: SlotHandle | None = None
        self._cond = threading.Condition(shared_lock if shared_lock is not None else threading.RLock())

    def is_live_expired(self, now: float | None = None) -> bool:
        if self.done:
            return False
        t = time.monotonic() if now is None else now
        return (t - self.created_at) > self.max_live_ttl_s

    def _maybe_release_bytes_locked(self) -> None:
        """Release this job's exact accounted byte reservation ONCE when detached and zero readers remain (R3-09)."""
        if self.detached and self.active_readers == 0 and not self.bytes_released:
            self.bytes_released = True
            amt = int(self.accounted_bytes)
            self.accounted_bytes = 0
            self.reserved_allowance = 0
            self.buffered_bytes = 0
            self.chunks.clear()
            if self._release_fn is not None and amt > 0:
                self._release_fn(amt)

    def _close_for_detach_locked(self, *, mark_expired: bool = False) -> SlotHandle | None:
        """Close further writes and mark detached under the unified lock; caller stops handle outside lock."""
        self.closed = True
        self.detached = True
        if mark_expired and not self.done:
            self.expired = True
            self.cancelled = True
            self.cancel_event.set()
            self.done = True
            self.finished_at = time.monotonic()
        elif not self.done:
            self.done = True
            self.finished_at = time.monotonic()
        handle = self._handle
        self._cond.notify_all()
        self._maybe_release_bytes_locked()
        return handle

    def expire_now(self) -> None:
        if self._on_expire_fn is not None:
            self._on_expire_fn(self.job_id)
            return
        with self._cond:
            if self.done and self.closed:
                return
            self.closed = True
            self.expired = True
            self.cancelled = True
            self.cancel_event.set()
            self.done = True
            self.finished_at = time.monotonic()
            handle = self._handle
            self._cond.notify_all()
        if handle is not None:
            try:
                handle.stop()
            except Exception:
                pass

    def attach_handle(self, handle: SlotHandle) -> None:
        with self._cond:
            self._handle = handle
            should_stop = self.cancelled or self.closed or self.expired
        if should_stop:
            try:
                handle.stop()
            except Exception:
                pass

    def _reserve_extra_locked(self, extra: int, handles_to_stop: list[SlotHandle]) -> bool:
        """Reserve extra bytes for this attached live job without stopping handles while locked (A11)."""
        if self.closed or self.detached or self.done or self.expired:
            return False
        if self._reserve_job_locked_fn is not None:
            ok, hs = self._reserve_job_locked_fn(self, extra)
            if hs:
                handles_to_stop.extend(hs)
            return bool(ok) and not (self.closed or self.detached or self.done or self.expired)
        if self._reserve_fn is not None:
            ok = bool(self._reserve_fn(extra))
            return ok and not (self.closed or self.detached or self.done or self.expired)
        return True

    def _append_from_allowance_locked(
        self,
        payload: str | Mapping[str, Any],
        sz: int,
        handles_to_stop: list[SlotHandle],
    ) -> bool:
        """Pay terminal/overflow error frames strictly out of pre-reserved bounded allowance (exact byte accounting, R3-09 / A11)."""
        if self.closed or self.detached or self.done or self.expired:
            return False
        if sz <= self.reserved_allowance:
            self.reserved_allowance -= sz
            self.chunks.append(payload)
            self.buffered_bytes += sz
            return True
        extra = sz - self.reserved_allowance
        if (self._reserve_job_locked_fn is not None or self._reserve_fn is not None) and self._reserve_extra_locked(extra, handles_to_stop):
            self.reserved_allowance = 0
            self.accounted_bytes += extra
            self.chunks.append(payload)
            self.buffered_bytes += sz
            return True
        if self.closed or self.detached or self.done or self.expired:
            return False
        compact: str | Mapping[str, Any] = "[DONE]" if payload == "[DONE]" else {"error": {"code": "stream_truncated"}}
        csz = len(compact.encode("utf-8")) if isinstance(compact, str) else len(json.dumps(compact, separators=(",", ":")).encode("utf-8"))
        if csz <= self.reserved_allowance:
            self.reserved_allowance -= csz
            self.chunks.append(compact)
            self.buffered_bytes += csz
            return True
        return False

    def append(self, payload: str | Mapping[str, Any]) -> bool:
        if isinstance(payload, str):
            sz = len(payload.encode("utf-8"))
        else:
            sz = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        is_terminal = payload == "[DONE]"
        handles_to_stop: list[SlotHandle] = []
        result = False
        try:
            with self._cond:
                # A11: Reject closed, detached, expired, or finished jobs BEFORE charging any bytes!
                if self.closed or self.detached or self.done or self.expired:
                    return False
                if self.is_live_expired():
                    if self._on_expire_self_locked_fn is not None:
                        h = self._on_expire_self_locked_fn(self.job_id)
                        if h is not None:
                            handles_to_stop.append(h)
                    else:
                        h = self._close_for_detach_locked(mark_expired=True)
                        if h is not None:
                            handles_to_stop.append(h)
                    return False
                if not is_terminal:
                    if self.truncated:
                        return False
                    if (self.buffered_bytes + sz + self.reserved_allowance) > self.max_bytes:
                        self.truncated = True
                        err_frame = {"error": {"message": "stream buffer limit exceeded", "type": "server_error", "code": "stream_truncated"}}
                        esz = len(json.dumps(err_frame, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                        self._append_from_allowance_locked(err_frame, esz, handles_to_stop)
                        self.cancel_event.set()
                        self._cond.notify_all()
                        return False
                    if not self._reserve_extra_locked(sz, handles_to_stop):
                        if not (self.closed or self.detached or self.done or self.expired):
                            self.truncated = True
                            err_frame = {"error": {"message": "stream buffer capacity exhausted", "type": "server_error", "code": "stream_truncated"}}
                            esz = len(json.dumps(err_frame, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                            self._append_from_allowance_locked(err_frame, esz, handles_to_stop)
                            self.cancel_event.set()
                            self._cond.notify_all()
                        return False
                    self.accounted_bytes += sz
                    self.chunks.append(payload)
                    self.buffered_bytes += sz
                    self._cond.notify_all()
                    result = True
                else:
                    ok = self._append_from_allowance_locked(payload, sz, handles_to_stop)
                    self.closed = True
                    self._cond.notify_all()
                    result = ok
        finally:
            # A11: Always defer handle.stop() callbacks until AFTER outermost lock release!
            if handles_to_stop:
                _ResumableStreamRegistry._stop_handles(handles_to_stop)
        return result

    def finish(self) -> None:
        with self._cond:
            self.closed = True
            self.done = True
            if self.finished_at is None:
                self.finished_at = time.monotonic()
            self._cond.notify_all()
            if self._on_finish_fn is not None:
                self._on_finish_fn(self.job_id)

    def cancel(self) -> bool:
        with self._cond:
            was_running = not self.done
            self.cancelled = True
            self.cancel_event.set()
            handle = self._handle
            self._cond.notify_all()
        if handle is not None:
            try:
                handle.stop()
            except Exception:
                pass
        return was_running

    def iter_from(self, start_index: int = 0):
        idx = int(start_index)
        if idx < 0:
            raise StreamRegistryError("'from' cursor must be non-negative", status=400, code="invalid_cursor")
        with self._cond:
            if self.bytes_released or (self.detached and self.expired):
                raise StreamRegistryError(
                    f"stream job {self.job_id} expired or was evicted",
                    status=410,
                    code="stream_evicted",
                )
            if idx > len(self.chunks):
                raise StreamRegistryError(
                    f"stream cursor {idx} is ahead of available frames ({len(self.chunks)})",
                    status=400,
                    code="cursor_out_of_range",
                )
            if self.active_readers >= self.max_readers:
                raise StreamRegistryError(
                    f"too many concurrent readers for stream {self.job_id}",
                    status=429,
                    code="too_many_readers",
                )
            self.active_readers += 1
        try:
            trigger_expire = False
            while True:
                with self._cond:
                    while idx >= len(self.chunks) and not self.done:
                        if self.is_live_expired():
                            trigger_expire = True
                            break
                        self._cond.wait(timeout=0.5)
                    if idx < len(self.chunks):
                        item = self.chunks[idx]
                        idx += 1
                    elif self.done:
                        return
                    elif trigger_expire or self.is_live_expired():
                        trigger_expire = True
                        break
                    else:
                        continue
                yield item
            if trigger_expire:
                self.expire_now()
        finally:
            with self._cond:
                self.active_readers = max(0, self.active_readers - 1)
                self._maybe_release_bytes_locked()


class _ResumableStreamRegistry:
    """Owner-bound, bounded thread-safe registry of active and finished resumable stream jobs (P1-S5 / R3-09 / A11).

    Uses a single ``RLock`` shared with every child ``_ResumableStreamJob`` so
    pruning, timer expiry, job-aware append reservation, and active-reader cleanup
    share one atomic state machine with zero lock-order inversion, deferred handle
    callbacks after unlock, and exact zero-leak byte release.
    """

    def __init__(
        self,
        *,
        max_jobs: int = 64,
        max_live_jobs: int = 32,
        max_total_bytes: int = 64 * 1024 * 1024,
        max_job_bytes: int = 8 * 1024 * 1024,
        max_readers_per_job: int = 8,
        ttl_s: float = 86400.0,
        max_live_ttl_s: float = 86400.0,
    ) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, _ResumableStreamJob] = {}
        self._evicted: set[str] = set()
        self._reserved_bytes: int = 0
        self._max_jobs = max(1, int(max_jobs))
        self._max_live_jobs = max(1, int(max_live_jobs))
        self._max_total_bytes = max(4096, int(max_total_bytes))
        self._max_job_bytes = max(1024, int(max_job_bytes))
        self._max_readers_per_job = max(1, int(max_readers_per_job))
        self._ttl_s = max(0.01, float(ttl_s))
        self._max_live_ttl_s = max(0.05, float(max_live_ttl_s))
        self._expiry_timers: dict[str, threading.Timer] = {}

    def _release_bytes_locked(self, nbytes: int) -> None:
        self._reserved_bytes = max(0, self._reserved_bytes - max(0, int(nbytes)))

    def _cancel_timer_locked(self, jid: str) -> None:
        timer = self._expiry_timers.pop(jid, None)
        if timer is not None:
            timer.cancel()

    def _evict_id_locked(self, jid: str, *, mark_expired: bool = False) -> SlotHandle | None:
        """Close writes FIRST, detach from registry, and release bytes if no active reader holds data (R3-09)."""
        self._cancel_timer_locked(jid)
        job = self._jobs.pop(jid, None)
        handle: SlotHandle | None = None
        if job is not None:
            handle = job._close_for_detach_locked(mark_expired=mark_expired)
        self._evicted.add(jid)
        if len(self._evicted) > 1024:
            self._evicted.pop()
        return handle

    @staticmethod
    def _stop_handles(handles: Sequence[SlotHandle | None]) -> None:
        for h in handles:
            if h is not None:
                try:
                    h.stop()
                except Exception:
                    pass

    def _expire_live_job_locked(self, jid: str) -> SlotHandle | None:
        self._cancel_timer_locked(jid)
        job = self._jobs.get(jid)
        if job is not None and not job.done and job.is_live_expired():
            return self._evict_id_locked(jid, mark_expired=True)
        return None

    def _expire_live_job_callback(self, jid: str) -> None:
        """Unified expiry handler for BOTH timer callbacks and reader-triggered live expiry (R3-09)."""
        handle: SlotHandle | None = None
        with self._lock:
            handle = self._expire_live_job_locked(jid)
        if handle is not None:
            self._stop_handles((handle,))

    def _prune_locked(
        self,
        *,
        exclude_job_id: str | None = None,
        reclaim_for_insert: bool = True,
    ) -> list[SlotHandle]:
        """Prune expired jobs and (ONLY on insertion/reservation) reclaim finished jobs under capacity (A11)."""
        now = time.monotonic()
        handles_to_stop: list[SlotHandle] = []
        for jid, job in list(self._jobs.items()):
            if exclude_job_id is not None and jid == exclude_job_id:
                continue
            if job.done and job.finished_at is not None and (now - job.finished_at) > self._ttl_s:
                h = self._evict_id_locked(jid, mark_expired=False)
                if h is not None:
                    handles_to_stop.append(h)
            elif not job.done and job.is_live_expired(now):
                h = self._evict_id_locked(jid, mark_expired=True)
                if h is not None:
                    handles_to_stop.append(h)
        if reclaim_for_insert:
            while len(self._jobs) >= self._max_jobs or self._reserved_bytes > self._max_total_bytes:
                finished_items = [
                    (job.finished_at or job.created_at, jid)
                    for jid, job in self._jobs.items()
                    if job.done and (exclude_job_id is None or jid != exclude_job_id)
                ]
                if not finished_items:
                    break
                finished_items.sort()
                h = self._evict_id_locked(finished_items[0][1], mark_expired=False)
                if h is not None:
                    handles_to_stop.append(h)
        return handles_to_stop

    def _reserve_bytes_for_job_locked(
        self,
        owner_job: _ResumableStreamJob | None,
        need: int,
    ) -> tuple[bool, list[SlotHandle]]:
        """Job-aware byte reservation: never self-prunes calling job and rejects detached/expired owners BEFORE charging (A11)."""
        need = max(0, int(need))
        handles: list[SlotHandle] = []
        exclude_id: str | None = None
        if owner_job is not None:
            exclude_id = owner_job.job_id
            if (
                owner_job.closed
                or owner_job.detached
                or owner_job.done
                or owner_job.expired
                or self._jobs.get(owner_job.job_id) is not owner_job
            ):
                return False, handles
            if owner_job.is_live_expired():
                h = self._evict_id_locked(owner_job.job_id, mark_expired=True)
                if h is not None:
                    handles.append(h)
                return False, handles

        if self._reserved_bytes + need > self._max_total_bytes:
            handles.extend(self._prune_locked(exclude_job_id=exclude_id, reclaim_for_insert=True))
        if self._reserved_bytes + need > self._max_total_bytes:
            finished_items = sorted(
                (job.finished_at or job.created_at, jid)
                for jid, job in self._jobs.items()
                if job.done and (exclude_id is None or jid != exclude_id)
            )
            for _ts, jid in finished_items:
                h = self._evict_id_locked(jid, mark_expired=False)
                if h is not None:
                    handles.append(h)
                if self._reserved_bytes + need <= self._max_total_bytes:
                    break

        if owner_job is not None:
            if (
                owner_job.closed
                or owner_job.detached
                or owner_job.done
                or owner_job.expired
                or self._jobs.get(owner_job.job_id) is not owner_job
            ):
                return False, handles

        if self._reserved_bytes + need > self._max_total_bytes:
            return False, handles
        self._reserved_bytes += need
        return True, handles

    def _reserve_bytes_locked(self, need: int) -> tuple[bool, list[SlotHandle]]:
        return self._reserve_bytes_for_job_locked(None, need)

    def reserve_bytes(
        self,
        nbytes: int,
        *,
        owner_job: _ResumableStreamJob | None = None,
    ) -> bool:
        """Atomically reserve aggregate stream bytes paired with a required owner_job so every reserve has one release (A11 / N05)."""
        if owner_job is None:
            raise ValueError("reserve_bytes requires an explicit owner_job so aggregate bytes are never leaked")
        need = max(0, int(nbytes))
        with self._lock:
            ok, handles = self._reserve_bytes_for_job_locked(owner_job, need)
            if ok and need > 0:
                owner_job.accounted_bytes += need
        if handles:
            self._stop_handles(handles)
        return ok

    @property
    def total_reserved_bytes(self) -> int:
        with self._lock:
            return self._reserved_bytes

    def create(self, *, owner_id: str = "local") -> _ResumableStreamJob:
        handles: list[SlotHandle] = []
        try:
            with self._lock:
                handles.extend(self._prune_locked(reclaim_for_insert=True))
                live_count = sum(1 for j in self._jobs.values() if not j.done)
                if live_count >= self._max_live_jobs:
                    raise StreamRegistryError(
                        f"maximum concurrent resumable streams reached ({self._max_live_jobs})",
                        status=429,
                        code="too_many_streams",
                    )
                # N05: Enforce total_cap alongside live_cap on insertion (honouring caps down to 1!).
                if len(self._jobs) >= self._max_jobs:
                    raise StreamRegistryError(
                        f"maximum total resumable streams reached ({self._max_jobs})",
                        status=429,
                        code="too_many_streams",
                    )
                reserve_amt = min(_STREAM_TERMINAL_RESERVE_BYTES, self._max_job_bytes, self._max_total_bytes)
                ok_res, res_handles = self._reserve_bytes_for_job_locked(None, reserve_amt)
                handles.extend(res_handles)
                if not ok_res:
                    raise StreamRegistryError(
                        "resumable stream buffer capacity exhausted",
                        status=429,
                        code="stream_memory_exhausted",
                    )
                # N05: Protect the ENTIRE reservation -> job creation -> registration -> timer creation -> timer start sequence!
                job_id: str | None = None
                job: _ResumableStreamJob | None = None
                try:
                    job_id = f"maya-{secrets.token_urlsafe(24)}"
                    job = _ResumableStreamJob(
                        job_id,
                        owner_id=owner_id,
                        max_bytes=self._max_job_bytes,
                        max_readers=self._max_readers_per_job,
                        reserve_job_locked_fn=self._reserve_bytes_for_job_locked,
                        release_fn=self._release_bytes_locked,
                        on_expire_fn=self._expire_live_job_callback,
                        on_expire_self_locked_fn=self._expire_live_job_locked,
                        on_finish_fn=self._cancel_timer_locked,
                        shared_lock=self._lock,
                        terminal_reserve_bytes=reserve_amt,
                        max_live_ttl_s=self._max_live_ttl_s,
                    )
                    timer = threading.Timer(self._max_live_ttl_s + 0.02, self._expire_live_job_callback, args=(job_id,))
                    timer.daemon = True
                    self._jobs[job_id] = job
                    self._expiry_timers[job_id] = timer
                    timer.start()
                except BaseException:
                    if job_id is not None:
                        old_t = self._expiry_timers.pop(job_id, None)
                        if old_t is not None:
                            try:
                                old_t.cancel()
                            except Exception:
                                pass
                        self._jobs.pop(job_id, None)
                    if job is not None:
                        job.detached = True
                        job.closed = True
                        job.done = True
                        job._maybe_release_bytes_locked()
                    else:
                        self._release_bytes_locked(reserve_amt)
                    raise
                return job
        finally:
            if handles:
                self._stop_handles(handles)

    def get(self, job_id: str, *, owner_id: str | None = None) -> _ResumableStreamJob | None:
        handles: list[SlotHandle] = []
        try:
            with self._lock:
                # A11: Retrieval only expires TTL-past jobs; never evicts live/non-expired finished jobs for insertion capacity!
                handles.extend(self._prune_locked(reclaim_for_insert=False))
                job = self._jobs.get(job_id)
                if job is None:
                    if job_id in self._evicted:
                        raise StreamRegistryError(
                            f"stream job {job_id} expired or was evicted",
                            status=410,
                            code="stream_evicted",
                        )
                    return None
                if owner_id is not None and job.owner_id != owner_id:
                    raise StreamRegistryError(
                        "stream job belongs to another session",
                        status=403,
                        code="forbidden",
                    )
                return job
        finally:
            if handles:
                self._stop_handles(handles)

    def cancel(self, job_id: str, *, owner_id: str | None = None) -> bool:
        handles: list[SlotHandle] = []
        job: _ResumableStreamJob | None = None
        try:
            with self._lock:
                handles.extend(self._prune_locked(reclaim_for_insert=False))
                job = self._jobs.get(job_id)
                if job is None:
                    return False
                if owner_id is not None and job.owner_id != owner_id:
                    raise StreamRegistryError(
                        "cannot cancel stream belonging to another session",
                        status=403,
                        code="forbidden",
                    )
        finally:
            if handles:
                self._stop_handles(handles)
        return job.cancel()

    def cancel_all(self) -> None:
        with self._lock:
            timers = list(self._expiry_timers.values())
            self._expiry_timers.clear()
            jobs = list(self._jobs.values())
        for t in timers:
            t.cancel()
        for job in jobs:
            job.cancel()


class _CallbackStreamDecoder:
    """Lightweight per-request decoder wrapper for tokenizers without byte-streaming."""

    def __init__(self, decode_fn: Callable[[int], str]) -> None:
        self._decode_fn = decode_fn

    def decode_token(self, token_id: int) -> str:
        return self._decode_fn(int(token_id))

    def flush(self) -> str:
        return ""


class _StopSequenceFilter:
    """Single-pass stop-sequence matcher with prefix holdback buffering.

    Holds back any suffix that is a strict prefix of a configured stop sequence
    so partial stop markers never leak to streaming clients before a full match.
    """

    def __init__(self, stop_sequences: Sequence[str]) -> None:
        self._stops: tuple[str, ...] = tuple(dict.fromkeys(s for s in stop_sequences if s))
        self._max_len: int = max((len(s) for s in self._stops), default=0)
        self._buf: str = ""
        self.matched: str | None = None

    @property
    def active(self) -> bool:
        return bool(self._stops)

    def feed(self, text: str) -> tuple[str, str | None]:
        if self.matched is not None:
            return "", self.matched
        if not text:
            return "", None
        if not self._stops:
            return text, None

        self._buf += text
        best_pos = -1
        best_seq: str | None = None
        for seq in self._stops:
            idx = self._buf.find(seq)
            if idx >= 0:
                if best_pos < 0 or idx < best_pos or (idx == best_pos and len(seq) > len(best_seq or "")):
                    best_pos = idx
                    best_seq = seq
        if best_seq is not None:
            emit = self._buf[:best_pos]
            self._buf = ""
            self.matched = best_seq
            return emit, best_seq

        hold = 0
        max_check = min(len(self._buf), self._max_len - 1)
        for k in range(max_check, 0, -1):
            suffix = self._buf[-k:]
            if any(seq.startswith(suffix) for seq in self._stops):
                hold = k
                break

        emit_len = len(self._buf) - hold
        if emit_len > 0:
            emit = self._buf[:emit_len]
            self._buf = self._buf[emit_len:]
            return emit, None
        return "", None

    def flush(self) -> str:
        if self.matched is not None or not self._buf:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def _parse_int_field(
    body: Mapping[str, Any],
    key: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int | None:
    if key not in body or body[key] is None:
        return default
    raw = body[key]
    if isinstance(raw, bool):
        raise BadRequestError(f"'{key}' must be an integer, not boolean")
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise BadRequestError(f"'{key}' must be an integer")
        val = int(raw)
    elif isinstance(raw, int):
        val = int(raw)
    elif isinstance(raw, str):
        s = raw.strip()
        try:
            val = int(s)
        except ValueError as exc:
            raise BadRequestError(f"'{key}' must be an integer") from exc
    else:
        raise BadRequestError(f"'{key}' must be an integer")
    if min_val is not None and val < min_val:
        raise BadRequestError(f"'{key}' must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise BadRequestError(f"'{key}' must be <= {max_val}")
    return val


def _parse_float_field(
    body: Mapping[str, Any],
    key: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    exclusive_min: float | None = None,
    max_val: float | None = None,
) -> float | None:
    if key not in body or body[key] is None:
        return default
    raw = body[key]
    if isinstance(raw, bool):
        raise BadRequestError(f"'{key}' must be a number, not boolean")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise BadRequestError(f"'{key}' must be a finite number") from exc
    if not math.isfinite(val):
        raise BadRequestError(f"'{key}' must be a finite number")
    if min_val is not None and val < min_val:
        raise BadRequestError(f"'{key}' must be >= {min_val}")
    if exclusive_min is not None and val <= exclusive_min:
        raise BadRequestError(f"'{key}' must be > {exclusive_min}")
    if max_val is not None and val > max_val:
        raise BadRequestError(f"'{key}' must be <= {max_val}")
    return val


def _parse_stop_sequences(raw_stop: Any, field_name: str = "stop") -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        out: list[str] = []
        for item in raw_stop:
            if not isinstance(item, str):
                raise BadRequestError(f"'{field_name}' entries must be strings")
            if item:
                out.append(item)
        return out
    raise BadRequestError(f"'{field_name}' must be a string or list of strings")


def _apply_budget_and_reserve(
    *,
    in_thinking: bool,
    raw_budget: int | None,
    answer_reserve: int,
    max_new: int,
) -> tuple[bool, int | None]:
    """Normalize reasoning_budget (0 = uncapped) and answer_reserve against max_new."""
    # 0 means uncapped thinking budget (None sent to engine).
    effective_budget: int | None = None if (raw_budget is None or raw_budget == 0) else int(raw_budget)
    if not in_thinking:
        return False, None
    if answer_reserve > 0:
        if answer_reserve >= max_new:
            return False, None
        reserve_cap = max_new - answer_reserve
        if effective_budget is None or effective_budget > reserve_cap:
            effective_budget = reserve_cap
    return True, effective_budget


def _inject_tool_loop_note(
    messages: Sequence[Mapping[str, Any]],
    note: str,
) -> list[dict[str, Any]]:
    """Return a shallow copy of messages with a loop-breaker guidance system note."""
    out = [dict(m) for m in messages]
    out.append({"role": "system", "content": note})
    return out


# ---------------------------------------------------------------------------
# Tokenizer adapter & clean-room default tokenizer
# ---------------------------------------------------------------------------


class TokenizerAdapter(Protocol):
    """Minimal tokenizer contract required by ``MayaHTTPServer``."""

    eos_ids: set[int]
    think_end_id: int | None

    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...
    def decode_token(self, token_id: int) -> str: ...


class SimpleTokenizer:
    """Clean-room reversible token codec for standalone/mock serving."""

    def __init__(
        self,
        vocab: Mapping[int, str] | None = None,
        *,
        eos_ids: Sequence[int] = (2,),
        think_end_id: int | None = 4,
    ) -> None:
        self._id_to_text: dict[int, str] = {
            0: "<pad>",
            1: "<bos>",
            2: "<|im_end|>",
            3: "<think>",
            4: "</think>",
        }
        if vocab:
            self._id_to_text.update(vocab)
        self._text_to_id: dict[str, int] = {v: k for k, v in self._id_to_text.items()}
        self._next_id = max(self._id_to_text.keys(), default=4) + 1
        self._lock = threading.Lock()
        self.eos_ids: set[int] = set(eos_ids)
        self.think_end_id: int | None = think_end_id

    def register(self, text: str, token_id: int | None = None) -> int:
        with self._lock:
            if text in self._text_to_id:
                return self._text_to_id[text]
            tid = self._next_id if token_id is None else int(token_id)
            self._id_to_text[tid] = text
            self._text_to_id[text] = tid
            if tid >= self._next_id:
                self._next_id = tid + 1
            return tid

    def encode(self, text: str) -> list[int]:
        if not text:
            return [1]
        tokens: list[int] = []
        with self._lock:
            for piece in text.split(" "):
                if not piece:
                    continue
                tid = self._text_to_id.get(piece)
                if tid is None:
                    tid = self._next_id
                    self._next_id += 1
                    self._id_to_text[tid] = piece
                    self._text_to_id[piece] = tid
                tokens.append(tid)
        return tokens or [1]

    def decode_token(self, token_id: int) -> str:
        with self._lock:
            return self._id_to_text.get(token_id, f"<tok:{token_id}>")

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self.decode_token(t) for t in token_ids)

    def create_stream_decoder(self) -> Any:
        return _CallbackStreamDecoder(self.decode_token)


class TokAdapter:
    """Adapts a ``maya_app.tok.BaseTokenizer`` to ``TokenizerAdapter``."""

    _COMMON_EOS = (
        "<|im_end|>",
        "<|endoftext|>",
        "</s>",
        "<|eot_id|>",
        "<｜end▁of▁sentence｜>",
        "<｜hy_end:opensource｜>",
        "<|user|>",
    )
    _COMMON_THINK_END = (
        "</think>",
        "[/THINK]",
        "</think:opensource>",
    )

    def __init__(
        self,
        tokenizer: Any,
        *,
        eos_ids: Sequence[int] | None = None,
        think_end_id: int | None = None,
    ) -> None:
        self._tok = tokenizer
        resolved_eos: set[int] = set(int(i) for i in (eos_ids or ()))
        if getattr(tokenizer, "eos_token_id", None) is not None:
            resolved_eos.add(int(tokenizer.eos_token_id))
        token_to_id = getattr(tokenizer, "token_to_id", None)
        if callable(token_to_id):
            for name in self._COMMON_EOS:
                tid = token_to_id(name)
                if tid is not None:
                    resolved_eos.add(int(tid))
        self.eos_ids: set[int] = resolved_eos

        resolved_think_end = think_end_id
        if resolved_think_end is None and callable(token_to_id):
            for name in self._COMMON_THINK_END:
                tid = token_to_id(name)
                if tid is not None:
                    resolved_think_end = int(tid)
                    break
        self.think_end_id: int | None = resolved_think_end

    def encode(self, text: str) -> list[int]:
        ids = list(self._tok.encode(text, add_special_tokens=False, parse_special=True))
        if not ids:
            bos = getattr(self._tok, "bos_token_id", None)
            return [int(bos) if bos is not None else 1]
        return ids

    def decode_token(self, token_id: int) -> str:
        return str(self._tok.decode([int(token_id)], skip_special_tokens=False))

    def decode(self, token_ids: Sequence[int]) -> str:
        return str(self._tok.decode([int(t) for t in token_ids], skip_special_tokens=False))

    def create_stream_decoder(self) -> Any:
        """Create a fresh per-request incremental UTF-8 decoder."""
        factory = getattr(self._tok, "create_stream_decoder", None)
        if callable(factory):
            return factory(skip_special_tokens=False)
        return _CallbackStreamDecoder(self.decode_token)


_WEB_MIME_TYPES: Mapping[str, str] = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".webmanifest": "application/manifest+json",
    ".json": "application/json; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}


def default_web_dir() -> Path | None:
    """Locate packaged ``maya_app/web`` (legacy ``serve/web`` fallback strictly gated behind MAYA_DEV_LEGACY_WEB=1)."""
    packaged = Path(__file__).resolve().parents[1] / "web"
    if (packaged / "index.html").is_file() and not (packaged / "index.html").is_symlink():
        return packaged
    if os.environ.get("MAYA_DEV_LEGACY_WEB") == "1":
        legacy = Path(__file__).resolve().parents[2] / "serve" / "web"
        if (legacy / "index.html").is_file() and not (legacy / "index.html").is_symlink():
            return legacy
    return None


# ---------------------------------------------------------------------------
# Chat template rendering (POST /apply-template, issue #2015)
# ---------------------------------------------------------------------------


def _flatten_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for block in content:
            if isinstance(block, str):
                pieces.append(block)
            elif isinstance(block, Mapping):
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    pieces.append(block["text"])
                elif btype == "thinking" and isinstance(block.get("thinking"), str):
                    pieces.append(f"<think>\n{block['thinking']}\n</think>")
                elif btype == "tool_result":
                    pieces.append(_flatten_content(block.get("content")))
                elif btype == "tool_use":
                    payload = json.dumps(
                        {"name": block.get("name", ""), "arguments": block.get("input", {})},
                        ensure_ascii=False,
                    )
                    pieces.append(f"<tool_call>\n{payload}\n</tool_call>")
        return "\n".join(p for p in pieces if p)
    return str(content)


def apply_chat_template(
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = True,
    tools: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    chat_template: str | None = None,
) -> str:
    """Render a conversation to a ChatML prompt string (llama.cpp ``/apply-template``)."""
    _ = (chat_template, reasoning_effort)  # reserved for custom template / dialect hooks
    chunks: list[str] = []
    tool_block = ""
    if tools:
        serialized = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        tool_block = f"\n<tools>\n{serialized}\n</tools>"

    injected_tools = False
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "user"))
        body = _flatten_content(msg.get("content", ""))

        reasoning = msg.get("reasoning_content")
        if role == "assistant" and isinstance(reasoning, str) and reasoning:
            body = f"<think>\n{reasoning}\n</think>\n{body}" if body else f"<think>\n{reasoning}\n</think>"

        tool_calls = msg.get("tool_calls")
        if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
            rendered_calls: list[str] = []
            for tc in tool_calls:
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                rendered_calls.append(
                    "<tool_call>\n"
                    + json.dumps(
                        {"name": fn.get("name", ""), "arguments": fn.get("arguments", {})},
                        ensure_ascii=False,
                    )
                    + "\n</tool_call>"
                )
            if rendered_calls:
                body = (body + "\n" if body else "") + "\n".join(rendered_calls)

        if idx == 0 and role == "system" and tool_block:
            body = body + tool_block
            injected_tools = True

        chunks.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")

    if tool_block and not injected_tools:
        chunks.insert(0, f"<|im_start|>system\n{tool_block.lstrip()}<|im_end|>\n")

    if add_generation_prompt:
        gen_prefix = "<|im_start|>assistant\n"
        if enable_thinking is True:
            gen_prefix += "<think>\n"
        elif enable_thinking is False:
            gen_prefix += "<think></think>\n"
        chunks.append(gen_prefix)

    return "".join(chunks)


def _call_template_renderer(
    renderer: Callable[..., str],
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = True,
    tools: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    chat_template: str | None = None,
) -> str:
    """Invoke ``renderer`` forwarding ``reasoning_effort`` when supported by the target callable."""
    kw: dict[str, Any] = {
        "add_generation_prompt": add_generation_prompt,
        "tools": tools,
        "enable_thinking": enable_thinking,
    }
    if chat_template is not None:
        kw["chat_template"] = chat_template
    if reasoning_effort is not None:
        try:
            params = inspect.signature(renderer).parameters
            if "reasoning_effort" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                kw["reasoning_effort"] = reasoning_effort
        except (TypeError, ValueError):
            pass
    return renderer(messages, **kw)


_VALID_REASONING_EFFORTS: frozenset[str] = frozenset(
    {
        "none",
        "off",
        "disabled",
        "no_think",
        "false",
        "minimal",
        "low",
        "medium",
        "high",
        "auto",
        "default",
        "xhigh",
        "max",
        "maximum",
    }
)

_NEMOCHONK_VALID_REASONING_EFFORTS: frozenset[str] = frozenset(
    {
        "none",
        "off",
        "disabled",
        "no_think",
        "false",
        "low",
        "medium",
        "high",
        "auto",
        "default",
        "xhigh",
        "max",
        "maximum",
    }
)


def _parse_reasoning_effort_field(
    body: Mapping[str, Any],
    *,
    dialect: Any = None,
) -> str | None:
    """Shared validation and normalisation for optional ``reasoning_effort`` across chat, tokenize, and template endpoints (R5-6)."""
    if "reasoning_effort" not in body or body["reasoning_effort"] is None:
        return None
    raw = body["reasoning_effort"]
    if not isinstance(raw, str):
        raise BadRequestError("'reasoning_effort' must be a string")
    val = raw.strip().lower()
    if not val:
        return None
    dialect_name = str(getattr(dialect, "name", "") or "").strip().lower()
    if dialect_name == "nemochonk":
        if val not in _NEMOCHONK_VALID_REASONING_EFFORTS:
            raise BadRequestError(
                f"invalid 'reasoning_effort': {raw!r} (expected one of: low, high, max)"
            )
    elif val not in _VALID_REASONING_EFFORTS:
        raise BadRequestError(
            f"invalid 'reasoning_effort': {raw!r} (unsupported reasoning_effort value)"
        )
    # Legacy clients pair a binary switch with a nominal high/medium.
    # That combination historically selected the model's native default.
    if body.get("enable_thinking") is False and val in ("none", "no_think", "off", "disabled", "false"):
        return None
    if body.get("enable_thinking") is True and dialect_name in ("glm53", "qwen4moe") and val in ("medium", "high"):
        return None
    return val


# ---------------------------------------------------------------------------
# Server configuration & runtime container
# ---------------------------------------------------------------------------


@dataclass
class ServeConfig:
    """Configuration for ``MayaHTTPServer``."""

    host: str = "127.0.0.1"
    port: int = 8080
    model_id: str = "maya-core"
    default_max_tokens: int | None = None
    enable_loop_guard: bool = True
    request_timeout: float = 120.0  # Idle time between generation progress events.
    created_ts: int = 1700000000
    web_dir: str | Path | None = None
    enable_web_ui: bool = True
    api_key: str | None = None
    max_body_mib: float | None = None
    max_body_bytes: int | None = None
    configs_dir: str | Path | None = None
    settings_file: str | Path | None = None
    models_dir: str | Path | None = None
    library_file: str | Path | None = None
    data_dir: str | Path | None = None
    signed_web_hashes: Mapping[str, str] | None = None
    signed_app_public_key: Any = None
    production: bool = True
    explicit_cli_context: int | None = None
    control_api_key: str | None = None
    lazy_load: bool = False
    mcp_config_path: str | Path | None = None
    mcp_config: Any = None
    instance_token: str | None = None
    release_key: str | None = None
    active_config_file: str | None = None
    maya_version: str = "2.0.4"
    require_control_session: bool = True
    session_ttl_s: float = 3600.0
    slot_timeout: float = 120.0
    first_progress_timeout: float = 600.0

    def __post_init__(self) -> None:
        if not str(self.maya_version or "").strip():
            from .. import __version__ as _app_ver

            self.maya_version = str(_app_ver or "2.0.4").strip() or "2.0.4"


@dataclass
class GenerationOutcome:
    """Collected output of a single generation (streaming or non-streaming)."""

    answer_text: str
    thinking_text: str
    finish_reason: str  # "stop", "length", "stop_sequence", "tool_calls"
    stop_sequence: str | None
    prompt_tokens: int
    completion_tokens: int
    done_stats: DoneStats | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning_tokens: int = 0
    logprobs_content: list[dict[str, Any]] = field(default_factory=list)
    late_close_repaired: bool = False
    mcp_results: list[dict[str, Any]] = field(default_factory=list)


def _usage_cache_fields(prompt_tokens: int, done_stats: DoneStats | None) -> tuple[int, int]:
    reused = int(done_stats.reused) if (done_stats is not None and done_stats.reused) else 0
    cached = max(0, min(int(prompt_tokens), reused))
    cache_write = max(0, int(prompt_tokens) - cached)
    return cached, cache_write


def _build_openai_usage(outcome: GenerationOutcome) -> dict[str, Any]:
    cached, cache_write = _usage_cache_fields(outcome.prompt_tokens, outcome.done_stats)
    return {
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.completion_tokens,
        "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached,
            "cache_write_tokens": cache_write,
        },
        "output_tokens_details": {
            "reasoning_tokens": int(outcome.reasoning_tokens),
        },
    }


def _parse_openai_tool_choice(
    raw: Any,
    tools: list[dict[str, Any]] | None,
) -> tuple[str, str | None, list[dict[str, Any]] | None]:
    """Parse OpenAI ``tool_choice`` -> ``(mode, forced_name, effective_tools)`` (#1171)."""
    if raw is None:
        return "auto", None, tools
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "none":
            return "none", None, None
        if low in ("auto", "required"):
            return low, None, tools
        raise BadRequestError(f"unsupported tool_choice string: {raw!r}")
    if isinstance(raw, Mapping):
        ctype = str(raw.get("type") or "").strip().lower()
        if ctype == "none":
            return "none", None, None
        if ctype in ("auto", "required"):
            return ctype, None, tools
        if ctype == "function":
            fn = raw.get("function")
            fname = str(fn.get("name") or "").strip() if isinstance(fn, Mapping) else str(raw.get("name") or "").strip()
            if not fname:
                raise BadRequestError("tool_choice function requires 'function.name'")
            filtered = None
            if tools:
                filtered = [
                    t for t in tools
                    if (isinstance(t.get("function"), Mapping) and t["function"].get("name") == fname)
                    or t.get("name") == fname
                ]
                if not filtered:
                    raise BadRequestError(f"tool_choice requested unknown function {fname!r}")
            return "named", fname, filtered
    raise BadRequestError("invalid 'tool_choice' value")


def _parse_anthropic_tool_choice(
    raw: Any,
    tools: list[dict[str, Any]] | None,
) -> tuple[str, str | None, list[dict[str, Any]] | None]:
    """Parse Anthropic ``tool_choice`` -> ``(mode, forced_name, effective_tools)`` (#1171)."""
    if raw is None:
        return "auto", None, tools
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "none":
            return "none", None, None
        if low in ("auto", "any", "required"):
            return ("required" if low in ("any", "required") else "auto"), None, tools
        raise BadRequestError(f"unsupported tool_choice: {raw!r}")
    if isinstance(raw, Mapping):
        ctype = str(raw.get("type") or "").strip().lower()
        if ctype == "none":
            return "none", None, None
        if ctype == "auto":
            return "auto", None, tools
        if ctype in ("any", "required"):
            return "required", None, tools
        if ctype == "tool":
            fname = str(raw.get("name") or "").strip()
            if not fname:
                raise BadRequestError("tool_choice type 'tool' requires 'name'")
            filtered = None
            if tools:
                filtered = [
                    t for t in tools
                    if (isinstance(t.get("function"), Mapping) and t["function"].get("name") == fname)
                    or t.get("name") == fname
                ]
                if not filtered:
                    raise BadRequestError(f"tool_choice requested unknown tool {fname!r}")
            return "named", fname, filtered
    raise BadRequestError("invalid 'tool_choice' value")


def _apply_tool_choice_filter(
    outcome: GenerationOutcome,
    mode: str,
    forced_name: str | None,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> None:
    """Bind only complete, directly emitted argument objects to a forced name."""
    if mode == "none":
        outcome.tool_calls = []
    elif mode == "named" and forced_name:
        if outcome.tool_calls:
            outcome.tool_calls = [tc for tc in outcome.tool_calls if tc.name == forced_name]
        elif outcome.finish_reason in ("stop", "stop_sequence"):
            try:
                args = strict_json_loads(outcome.answer_text or "")
            except (ValueError, RecursionError):
                return
            if not isinstance(args, dict):
                return
            for tool in tools or ():
                if not isinstance(tool, Mapping):
                    continue
                fn = tool.get("function", tool)
                if not isinstance(fn, Mapping) or fn.get("name") != forced_name:
                    continue
                schema = fn.get("parameters")
                if schema is None:
                    schema = fn.get("input_schema")
                if schema is not None:
                    if not isinstance(schema, Mapping):
                        return
                    required = schema.get("required", [])
                    if not isinstance(required, list) or any(not isinstance(k, str) or k not in args for k in required):
                        return
            outcome.tool_calls = [ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=forced_name, arguments=args)]
    if mode in ("named", "required") and outcome.tool_calls:
        outcome.finish_reason = "tool_calls"
    elif not outcome.tool_calls and outcome.finish_reason == "tool_calls":
        outcome.finish_reason = "stop"


# ---------------------------------------------------------------------------
# HTTP/1.1 chunked keep-alive request handler
# ---------------------------------------------------------------------------


class _LocalSessionManager:
    """Short-lived server-minted browser session & CSRF tokens with server-assigned scope and stable HttpOnly owner identity (P0-S1 / P1-S3 / P1-S5)."""

    def __init__(self, *, ttl_s: float = 3600.0, max_sessions: int = 128) -> None:
        self._lock = threading.Lock()
        self._ttl_s = max(30.0, float(ttl_s))
        self._max_sessions = max(8, int(max_sessions))
        # session_token -> (expires_at, owner_id, csrf_token, scope)
        self._sessions: dict[str, tuple[float, str, str, str]] = {}
        # owner_cookie_handle -> (expires_at, owner_id)
        self._owners: dict[str, tuple[float, str]] = {}
        self._owner_ttl_s = max(self._ttl_s * 6.0, 86400.0)

    def _prune_locked(self, now: float) -> None:
        expired = [tok for tok, (exp, _, _, _) in self._sessions.items() if exp <= now]
        for tok in expired:
            self._sessions.pop(tok, None)
        while len(self._sessions) >= self._max_sessions:
            oldest = min(self._sessions.items(), key=lambda kv: kv[1][0])[0]
            self._sessions.pop(oldest, None)
        exp_owners = [h for h, (exp, _) in self._owners.items() if exp <= now]
        for h in exp_owners:
            self._owners.pop(h, None)
        while len(self._owners) >= self._max_sessions * 2:
            oldest_h = min(self._owners.items(), key=lambda kv: kv[1][0])[0]
            self._owners.pop(oldest_h, None)

    def owner_for_cookie(self, cookie_handle: str | None) -> str | None:
        """Return authenticated owner_id for an active HttpOnly ``maya_owner`` cookie handle, or None."""
        if not isinstance(cookie_handle, str) or not cookie_handle.strip():
            return None
        cand = cookie_handle.strip()
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            for stored, (exp, oid) in self._owners.items():
                if hmac.compare_digest(stored, cand) and exp > now:
                    return oid
        return None

    def resolve_or_create_owner(self, cookie_handle: str | None = None, *, fallback_owner_id: str | None = None) -> tuple[str, str, bool]:
        """Return ``(owner_handle, owner_id, is_new)`` preserving owner across refresh & renewal (P1-S5)."""
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            if isinstance(cookie_handle, str) and cookie_handle.strip():
                cand = cookie_handle.strip()
                for stored, (exp, oid) in self._owners.items():
                    if hmac.compare_digest(stored, cand) and exp > now:
                        self._owners[stored] = (now + self._owner_ttl_s, oid)
                        return stored, oid, False
            owner_id = fallback_owner_id or f"sess-{secrets.token_hex(12)}"
            handle = secrets.token_urlsafe(24)
            self._owners[handle] = (now + self._owner_ttl_s, owner_id)
            return handle, owner_id, True

    def issue(self, *, owner_id: str | None = None, scope: str = "control") -> tuple[str, str, str, float]:
        """Issue ``(session_token, csrf_token, owner_id, ttl_s)`` with server-assigned scope ('control' or 'inference')."""
        norm_scope = "control" if scope == "control" else "inference"
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            tok = secrets.token_urlsafe(32)
            csrf = secrets.token_urlsafe(24)
            owner = owner_id or f"sess-{secrets.token_hex(12)}"
            exp = now + self._ttl_s
            self._sessions[tok] = (exp, owner, csrf, norm_scope)
            return tok, csrf, owner, self._ttl_s

    def validate(
        self,
        token: str | None,
        *,
        csrf_token: str | None = None,
        required_scope: str | None = None,
    ) -> str | None:
        """Return authenticated owner_id if token (and optional bound CSRF / server-assigned scope) is valid and non-expired."""
        if not isinstance(token, str) or not token.strip():
            return None
        cand = token.strip()
        cand_csrf = csrf_token.strip() if isinstance(csrf_token, str) and csrf_token.strip() else None
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            for stored, (exp, owner, expected_csrf, sess_scope) in self._sessions.items():
                if hmac.compare_digest(stored, cand) and exp > now:
                    if cand_csrf is not None and not hmac.compare_digest(expected_csrf, cand_csrf):
                        return None
                    if required_scope == "control" and sess_scope != "control":
                        return None
                    return owner
        return None


_STRICT_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data: blob:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

_PREVIEW_CSP_HEADER = (
    "sandbox allow-scripts allow-pointer-lock allow-modals; "
    "default-src * data: blob: 'unsafe-inline' 'unsafe-eval'; "
    "frame-ancestors 'self'"
)

_PREVIEW_FRAME_ASSETS = frozenset({"preview-frame.html", "preview-frame.js"})


class MayaRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 handler supporting keep-alive and chunked SSE streaming."""

    protocol_version = "HTTP/1.1"
    server: MayaHTTPServer  # type: ignore[assignment]

    def handle_one_request(self) -> None:
        self._image_scope = None
        self._image_session_token = None
        super().handle_one_request()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if self.server.log_callback is not None:
            self.server.log_callback(format % args)

    # -- Request body reading (Content-Length & chunked) --------------------

    def _max_body_bytes(self) -> int:
        return resolve_max_body_bytes(
            max_body_mib=self.server.config.max_body_mib,
            max_body_bytes=self.server.config.max_body_bytes,
        )

    def _read_request_body(self, *, cap: int | None = None) -> bytes:
        limit = self._max_body_bytes()
        if cap is not None:
            limit = min(limit, cap)
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            buf = bytearray()
            total_wire = 0

            def _read_bounded_line() -> bytes:
                nonlocal total_wire
                rem = limit - total_wire
                if rem < 0:
                    self.close_connection = True
                    raise RequestBodyTooLargeError(f"request body exceeds limit of {limit} bytes")
                # Read up to rem + 1 bytes so we detect overflow without unbounded allocation.
                line = self.rfile.readline(rem + 1)
                total_wire += len(line)
                if total_wire > limit:
                    self.close_connection = True
                    raise RequestBodyTooLargeError(f"request body exceeds limit of {limit} bytes")
                return line

            while True:
                size_line = _read_bounded_line()
                if not size_line:
                    break
                size_str = size_line.split(b";", 1)[0].strip()
                if not size_str:
                    raise BadRequestError("malformed chunked encoding: empty chunk size")
                try:
                    chunk_len = int(size_str, 16)
                except ValueError as exc:
                    raise BadRequestError("malformed chunked encoding: invalid chunk size") from exc
                if chunk_len < 0:
                    raise BadRequestError("malformed chunked encoding: negative chunk size")
                if chunk_len == 0:
                    # Consume trailing headers / final CRLF under the same cumulative byte budget.
                    while True:
                        trailer = _read_bounded_line()
                        if trailer in (b"", b"\r\n", b"\n"):
                            break
                    break
                if total_wire + chunk_len > limit:
                    self.close_connection = True
                    raise RequestBodyTooLargeError(f"request body exceeds limit of {limit} bytes")
                data = self.rfile.read(chunk_len)
                total_wire += len(data)
                if len(data) < chunk_len:
                    raise BadRequestError("truncated chunked request body")
                buf.extend(data)
                # Consume trailing CRLF after chunk payload under cumulative budget.
                _read_bounded_line()
            return bytes(buf)

        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len.strip())
        except ValueError as exc:
            raise BadRequestError("invalid Content-Length header") from exc
        if length < 0:
            raise BadRequestError("negative Content-Length header")
        if length > limit:
            self.close_connection = True
            raise RequestBodyTooLargeError(f"request body exceeds limit of {limit} bytes")
        return self.rfile.read(length) if length > 0 else b""

    def _is_json_content_type(self) -> bool:
        ct = (self.headers.get("Content-Type") or "").strip().lower()
        if not ct:
            return False
        media = ct.split(";", 1)[0].strip()
        return media == "application/json" or (media.startswith("application/") and media.endswith("+json"))

    def _read_json_body(self, *, require_content_type: bool = True) -> dict[str, Any]:
        if require_content_type and not self._is_json_content_type():
            raise UnsupportedMediaTypeError("Content-Type must be application/json")
        raw = self._read_request_body()
        if not raw:
            raise BadRequestError("request body is empty")
        try:
            obj = strict_json_loads(raw)
        except (UnicodeDecodeError, ValueError) as exc:
            raise BadRequestError("invalid JSON body") from exc
        if not isinstance(obj, dict):
            raise BadRequestError("JSON body must be an object")
        return obj

    # -- Connection keep-alive & response framing ---------------------------

    def _client_wants_close(self) -> bool:
        conn = (self.headers.get("Connection") or "").lower()
        if "close" in conn:
            return True
        if self.request_version < "HTTP/1.1" and "keep-alive" not in conn:
            return True
        return False

    def _read_bodyless_action(self) -> None:
        """Enforce strict zero-byte empty body on bodyless POST actions BEFORE changing state (P0-S1)."""
        raw_ct = (self.headers.get("Content-Type") or "").strip()
        if raw_ct and not self._is_json_content_type():
            raise UnsupportedMediaTypeError("Content-Type must be application/json")
        raw = self._read_request_body()
        if len(raw) != 0:
            raise BadRequestError("bodyless action requires an empty zero-byte request body")

    def _read_cookie(self, name: str) -> str | None:
        raw = self.headers.get("Cookie")
        if not raw:
            return None
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:
            return None
        morsel = jar.get(name)
        return str(morsel.value).strip() if morsel is not None and morsel.value else None

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        *,
        cache_control: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        omit_x_frame_options: bool = False,
        csp_header: str | None = None,
    ) -> None:
        close = self._client_wants_close()
        self.close_connection = close
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        if not omit_x_frame_options:
            self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if csp_header is not None:
            self.send_header("Content-Security-Policy", csp_header)
        elif content_type.startswith("text/html"):
            self.send_header("Content-Security-Policy", _STRICT_CSP_HEADER)
        if cache_control is not None:
            self.send_header("Cache-Control", cache_control)
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close" if close else "keep-alive")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def end_headers(self) -> None:
        token = getattr(self, "_image_session_token", None)
        if token:
            self.send_header("X-Maya-Image-Session", token)
            self.send_header("Access-Control-Expose-Headers", "X-Maya-Image-Session")
        super().end_headers()

    def _image_request_scope(self) -> str:
        # Only identities accepted by the existing authorization gate are usable.
        owner = self._request_session_owner()
        if owner:
            return "session:" + owner
        credential = self._accepted_api_credential()
        if credential is not None:
            return "key:" + hashlib.sha256(credential.encode()).hexdigest()
        token = (self.headers.get("X-Maya-Image-Session") or "").strip()
        if not re.fullmatch(r"[0-9a-f]{64}", token):
            token = secrets.token_hex(32)
        self._image_session_token = token
        return "anonymous:" + token

    def _is_loopback_client(self) -> bool:
        addr = getattr(self, "client_address", None)
        if not addr:
            return True
        host = str(addr[0] or "").strip().lower()
        return host in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost")

    def _accepted_api_credential(self) -> str | None:
        """Return the accepted credential using the inference gate's matching priority."""
        expected = self.server.config.api_key
        ctrl_key = self.server.config.control_api_key
        auth = self.headers.get("Authorization") or ""
        token = ""
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        else:
            token = (self.headers.get("X-API-Key") or "").strip()
        if expected and token and hmac.compare_digest(token, expected):
            return expected
        if ctrl_key:
            ctrl_tok = (self.headers.get("X-Maya-Control-Key") or "").strip() or token
            if ctrl_tok and hmac.compare_digest(ctrl_tok, ctrl_key):
                return ctrl_key
        return None

    def _is_authorized(self) -> bool:
        if not self.server.config.api_key and not self.server.config.control_api_key:
            return True
        return self._accepted_api_credential() is not None

    def _is_wildcard_bind(self) -> bool:
        cfg_host = str(self.server.config.host or "127.0.0.1").strip().lower()
        return cfg_host in ("0.0.0.0", "::")

    def _is_loopback_bind(self) -> bool:
        cfg_host = str(self.server.config.host or "127.0.0.1").strip().lower()
        return cfg_host in ("", "127.0.0.1", "localhost", "::1")

    def _bound_authority(self) -> str:
        """Return the SINGLE exact bound authority (exact bound host + effective port) (P0-S1)."""
        port = int(getattr(self.server, "bound_port", self.server.config.port))
        cfg_host = str(self.server.config.host or "127.0.0.1").strip().lower()
        if cfg_host in ("", "0.0.0.0"):
            cfg_host = "127.0.0.1"
        elif cfg_host == "::":
            cfg_host = "::1"
        host_fmt = f"[{cfg_host}]" if (":" in cfg_host and not cfg_host.startswith("[")) else cfg_host
        return f"{host_fmt}:{port}"

    def _allowed_hosts(self) -> set[str]:
        port = int(getattr(self.server, "bound_port", self.server.config.port))
        auth = self._bound_authority()
        hosts = {auth}
        if port == 80:
            hosts.add(auth[:-3])
        return hosts

    def _allowed_origins(self) -> set[str]:
        return {f"http://{h}" for h in self._allowed_hosts()}

    def _is_valid_host_header(self) -> bool:
        host_vals = self.headers.get_all("Host") or []
        if len(host_vals) != 1:
            return False
        raw_host = str(host_vals[0] or "").strip().lower()
        if not raw_host:
            return False
        if raw_host in self._allowed_hosts():
            return True
        if not self.server.config.api_key and not self.server.config.control_api_key:
            return self._is_valid_network_service_host_header()
        return False

    def _has_sec_fetch_header(self) -> bool:
        """Return True if ANY non-empty ``Sec-Fetch-*`` browser fetch header is present (P0-2)."""
        for name, val in self.headers.items():
            if str(name or "").lower().startswith("sec-fetch-") and str(val or "").strip():
                return True
        return False

    def _has_browser_fetch_headers(self) -> bool:
        return bool(
            (self.headers.get("Origin") or "").strip()
            or (self.headers.get("Referer") or "").strip()
            or self._has_sec_fetch_header()
        )

    def _is_valid_network_service_host_header(self) -> bool:
        """Validate a network service / reverse-proxy Host authority on non-loopback (0.0.0.0 / :: / LAN) binds.

        Strictly validates syntax (no CR/LF, control bytes, whitespace, userinfo,
        path/query/fragment, duplicate Host headers, unspecified/multicast IPs, or
        malformed IP/hostname) while allowing either no ``:port`` or any valid TCP
        port ``1..65535`` so reverse proxies (Nginx/Caddy/Traefik/Cloudflare/Tailscale)
        forwarding port 80/443 or an external port work without rewriting ``Host``.
        """
        if self._is_loopback_bind():
            return False
        host_vals = self.headers.get_all("Host") or []
        if len(host_vals) != 1:
            return False
        raw = host_vals[0]
        if not isinstance(raw, str):
            return False
        # Reject any leading/trailing/internal whitespace, control chars, CR/LF, or non-ASCII.
        if not raw or any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in raw):
            return False
        if any(bad in raw for bad in ("@", "/", "\\", "?", "#", ";", "%")):
            return False
        if raw.startswith("["):
            close_idx = raw.find("]")
            if close_idx <= 1:
                return False
            ip_part = raw[1:close_idx]
            rest = raw[close_idx + 1:]
            if rest == "":
                pass
            elif rest.startswith(":"):
                port_str = rest[1:]
                if not re.fullmatch(r"[1-9][0-9]{0,4}", port_str) or not (1 <= int(port_str) <= 65535):
                    return False
            else:
                return False
            try:
                v6 = ipaddress.IPv6Address(ip_part)
            except ValueError:
                return False
            return not (v6.is_unspecified or v6.is_multicast)

        if "[" in raw or "]" in raw:
            return False
        if ":" in raw:
            if raw.count(":") != 1:
                return False
            host_part, port_str = raw.split(":", 1)
            if not re.fullmatch(r"[1-9][0-9]{0,4}", port_str) or not (1 <= int(port_str) <= 65535):
                return False
        else:
            host_part = raw

        host_low = host_part.lower()
        if not host_low or len(host_low) > 253:
            return False
        try:
            v4 = ipaddress.IPv4Address(host_low)
            return not (v4.is_unspecified or v4.is_multicast)
        except ValueError:
            pass
        if host_low.startswith(".") or host_low.endswith("."):
            return False
        labels = host_low.split(".")
        for lbl in labels:
            if not (1 <= len(lbl) <= 63):
                return False
            if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", lbl):
                return False
        # Reject purely numeric final labels (e.g. malformed IPv4 literals like 999.999.999.999).
        if labels[-1].isdigit():
            return False
        return True

    def _is_network_service_request(self) -> bool:
        """Return True ONLY for non-browser, non-session requests using a validated wildcard service Host."""
        if not self._is_wildcard_bind():
            return False
        if self._has_browser_fetch_headers():
            return False
        if (self.headers.get("X-Maya-Session") or "").strip():
            return False
        return self._is_valid_network_service_host_header()

    def _is_same_origin_browser_request(self) -> tuple[bool, bool]:
        """Return ``(is_browser_request, same_origin_ok)`` comparing Origin/Referer strictly against single bound authority (P0-S1 / P0-2)."""
        raw_host = (self.headers.get("Host") or "").strip().lower()
        origin = (self.headers.get("Origin") or "").strip().lower()
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        referer = (self.headers.get("Referer") or "").strip().lower()
        is_browser = self._has_browser_fetch_headers()
        if not is_browser:
            return False, True
        if not raw_host or not self._is_valid_host_header():
            return True, False
        expected_origins = (f"http://{raw_host}", f"https://{raw_host}")
        if sfs and sfs not in ("same-origin", "none"):
            return True, False
        if origin and origin not in expected_origins:
            return True, False
        if referer:
            rp = urlsplit(referer)
            ref_origin = f"{rp.scheme}://{rp.netloc}".lower() if rp.scheme and rp.netloc else ""
            if ref_origin not in expected_origins:
                return True, False
        return True, True

    def _request_session_owner(
        self,
        *,
        require_csrf: bool = False,
        require_csrf_if_present: bool = True,
        required_scope: str | None = None,
    ) -> str | None:
        tok = (self.headers.get("X-Maya-Session") or "").strip()
        if not tok:
            return None
        csrf = (self.headers.get("X-Maya-CSRF") or "").strip()
        if require_csrf:
            if not csrf:
                return None
            return self.server.session_manager.validate(tok, csrf_token=csrf, required_scope=required_scope)
        if not require_csrf_if_present:
            return self.server.session_manager.validate(tok, csrf_token=None, required_scope=required_scope)
        return self.server.session_manager.validate(tok, csrf_token=(csrf or None), required_scope=required_scope)

    def _current_owner_id(self) -> str:
        sess_owner = self._request_session_owner()
        if sess_owner:
            return sess_owner
        cookie_owner = self.server.session_manager.owner_for_cookie(self._read_cookie("maya_owner"))
        if cookie_owner:
            return cookie_owner
        if self.server.config.control_api_key and self._is_control_scoped_client():
            return "control-key"
        if self.server.config.api_key and self._is_authorized():
            return "api-key"
        addr = getattr(self, "client_address", None)
        return f"local:{addr[0]}" if addr else "local"

    def _is_control_scoped_client(self) -> bool:
        """Check dedicated server-configured control credentials ONLY (zero caller-declared X-Maya-Scope escalation, P0-S1)."""
        ctrl_key = self.server.config.control_api_key
        if not ctrl_key:
            return False
        got = (self.headers.get("X-Maya-Control-Key") or "").strip()
        if not got:
            auth = self.headers.get("Authorization") or ""
            if auth.lower().startswith("bearer "):
                got = auth[7:].strip()
        return bool(got) and hmac.compare_digest(got, ctrl_key)

    def _is_control_authorized(self) -> bool:
        """Unified control policy: single bound Host+port + same-origin + server-assigned control scope + mandatory CSRF (P0-S1)."""
        if not self._is_valid_host_header():
            return False
        is_browser, same_origin = self._is_same_origin_browser_request()
        if is_browser:
            if not same_origin:
                return False
            return self._request_session_owner(require_csrf=True, required_scope="control") is not None
        if (self.headers.get("X-Maya-Session") or "").strip():
            return self._request_session_owner(require_csrf=True, required_scope="control") is not None
        if self._is_control_scoped_client():
            return True
        if self.server.config.require_control_session or self.server.config.api_key or self.server.config.control_api_key:
            return False
        return self._is_loopback_client()

    def _is_upgrade_notice_authorized(self, *, require_csrf: bool) -> bool:
        """Authorize ONLY /api/upgrade-notice GET and POST dismiss.

        Allows standard control authorization AND, for v1.2.48 migrated loopback
        servers configured with ONLY api_key (no separate control_api_key), allows
        an authenticated loopback 'inference' session (valid Host/Origin + session
        token, plus bound CSRF token on POST) while preserving strict P0-S1
        control-scope isolation on all other control endpoints and all non-loopback
        clients.
        """
        if self._is_control_authorized():
            return True
        if not self._is_valid_host_header():
            return False
        if not self._is_loopback_client():
            return False
        if not (self.server.config.api_key and not self.server.config.control_api_key):
            return False
        is_browser, same_origin = self._is_same_origin_browser_request()
        if is_browser and not same_origin:
            return False
        return (
            self._request_session_owner(
                require_csrf=require_csrf,
                required_scope="inference",
            )
            is not None
        )

    def _send_json(
        self,
        status: int,
        payload: Mapping[str, Any],
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        close = self._client_wants_close()
        self.close_connection = close
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        has_cc = bool(extra_headers and any(k.lower() == "cache-control" for k in extra_headers))
        if not has_cc:
            self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close" if close else "keep-alive")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _classify_engine_error(self, exc: BaseException) -> tuple[str, str]:
        """Classify an engine error into a sanitised ``(reason_code, message)`` pair with zero raw leaks."""
        raw = str(exc).lower()
        explicit = getattr(exc, "reason_code", None)
        if isinstance(exc, EngineBusyError) or explicit == "slot_busy_timeout":
            return ("slot_busy_timeout", "engine is busy; retry shortly")
        if (
            isinstance(exc, EngineInactivityTimeoutError)
            or explicit == "generation_inactivity_timeout"
            or isinstance(exc.__cause__, TimeoutError)
            or "generation timed out" in raw
        ):
            return ("generation_inactivity_timeout", "engine timed out waiting for generation progress")
        if (
            isinstance(exc, EngineModelTransitionError)
            or explicit == "model_transition"
            or "model transition" in raw
            or "model changed" in raw
        ):
            if "model changed" in raw:
                return ("model_transition", "model changed before request admission; retry")
            return ("model_transition", "model transition in progress; retry shortly")
        if (
            isinstance(exc, EngineCrashError)
            or explicit == "engine_child_exit"
            or "engine crashed" in raw
            or "unexpected eof" in raw
            or "engine is not running" in raw
            or "engine stopped while waiting" in raw
            or "failed writing gen" in raw
        ):
            return ("engine_child_exit", "engine process exited unexpectedly; retry shortly")
        if "vram headroom" in raw:
            return ("engine_refusal", "out of VRAM headroom during KV cache growth; reduce --max-context or --parallel")
        if "vram" in raw or "out of memory" in raw or "oom" in raw:
            return ("engine_refusal", "insufficient VRAM budget; reduce --max-context, lower --parallel, or enable --kv q8_0")
        if "context" in raw or "prompt exceeds" in raw or "too long" in raw or "n_ctx" in raw:
            max_ctx = getattr(self.server.engine, "max_context", None)
            if isinstance(max_ctx, int) and max_ctx > 0:
                return ("engine_refusal", f"prompt exceeds maximum context length ({max_ctx})")
            return ("engine_refusal", "prompt exceeds maximum context length")
        if "invalid token" in raw or "outside vocabulary" in raw or "outside the vocabulary" in raw:
            return ("engine_refusal", "invalid token id outside model vocabulary")
        if "backend fault" in raw or "device error" in raw:
            return ("backend_fault", "backend fault during generation")
        if isinstance(exc, EngineRefusalError) or explicit == "engine_refusal" or "geni:" in raw or "engine returned err" in raw:
            if any(tok in raw for tok in ("geni:", "picture", "vision", "mmproj", "image")):
                return ("engine_refusal", "engine refused multimodal image request")
            return ("engine_refusal", "engine refused the request")
        return ("engine_unavailable", "engine unavailable during generation")

    def _safe_engine_error_code(self, exc: BaseException) -> str:
        return self._classify_engine_error(exc)[0]

    def _safe_engine_error_message(self, exc: BaseException) -> str:
        """Map engine errors to fixed allowlisted capacity/availability messages (ZERO raw exception/path/secret leaks, P1-06)."""
        return self._classify_engine_error(exc)[1]

    def _send_openai_error(
        self,
        status: int,
        message: str,
        err_type: str = "invalid_request_error",
        code: str | None = None,
    ) -> None:
        err_obj: dict[str, Any] = {"message": message, "type": err_type, "code": code}
        extra_headers: dict[str, str] | None = None
        if code is not None:
            err_obj["reason"] = code
            if status == 503:
                extra_headers = {"X-Maya-Error-Reason": code}
        self._send_json(status, {"error": err_obj}, extra_headers=extra_headers)

    def _send_anthropic_error(
        self,
        status: int,
        message: str,
        err_type: str = "invalid_request_error",
        code: str | None = None,
    ) -> None:
        err_obj: dict[str, Any] = {"type": err_type, "message": message}
        extra_headers: dict[str, str] | None = None
        if code is not None:
            err_obj["code"] = code
            err_obj["reason"] = code
            if status == 503:
                extra_headers = {"X-Maya-Error-Reason": code}
        self._send_json(
            status,
            {"type": "error", "error": err_obj},
            extra_headers=extra_headers,
        )

    def _send_image_bad_request(self, exc: ValueError, *, prefix: str = "") -> None:
        if isinstance(exc, ImageReferenceMiss):
            self._send_json(400, {"error": {
                "message": str(exc), "type": "BadRequestError", "param": None, "code": 400,
            }})
        else:
            self._send_openai_error(400, prefix + str(exc))

    def _begin_chunked_sse(self, extra_headers: Mapping[str, str] | None = None) -> None:
        is_http10 = self.request_version < "HTTP/1.1"
        self._use_chunked_sse = not is_http10
        close = True if is_http10 else self._client_wants_close()
        self.close_connection = close
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store, no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Accel-Buffering", "no")
        if extra_headers:
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
        if self._use_chunked_sse:
            self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close" if close else "keep-alive")
        self.end_headers()

    def _write_chunk(self, data: bytes) -> None:
        if not data:
            return
        if getattr(self, "_use_chunked_sse", True):
            header = f"{len(data):x}\r\n".encode("ascii")
            self.wfile.write(header)
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
        else:
            self.wfile.write(data)
        self.wfile.flush()

    def _end_chunked(self) -> None:
        if getattr(self, "_use_chunked_sse", True):
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _write_sse_data(self, payload: str | Mapping[str, Any]) -> None:
        if isinstance(payload, str):
            text = f"data: {payload}\n\n"
        else:
            text = f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"
        self._write_chunk(text.encode("utf-8"))

    def _write_sse_event(self, event_name: str, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        text = f"event: {event_name}\ndata: {body}\n\n"
        self._write_chunk(text.encode("utf-8"))

    # -- HTTP verbs ---------------------------------------------------------

    def do_OPTIONS(self) -> None:  # noqa: N802
        close = self._client_wants_close()
        self.close_connection = close
        if not (self._is_valid_host_header() or self._is_valid_network_service_host_header()):
            self._send_openai_error(403, "invalid Host header", "forbidden")
            return
        raw_host = (self.headers.get("Host") or "").strip().lower()
        origin = (self.headers.get("Origin") or "").strip()
        expected_origins = (f"http://{raw_host}", f"https://{raw_host}")
        if origin and origin.lower() not in expected_origins:
            self.send_response(403)
            self.send_header("Vary", "Origin")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close" if close else "keep-alive")
            self.end_headers()
            return
        self.send_response(204)
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Authorization, X-API-Key, X-Maya-Control-Key, X-Maya-Session, X-Maya-CSRF, X-Maya-Requested-With, X-Maya-Image-Session, anthropic-version",
        )
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close" if close else "keep-alive")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        local_host_ok = self._is_valid_host_header()
        network_host_ok = False
        if not local_host_ok:
            if path in ("/health", "/v1/models", "/v1/maya/stream") and self._is_network_service_request():
                network_host_ok = True
            else:
                self._send_openai_error(403, "invalid Host header", "forbidden")
                return
        if path == "/health":
            self._handle_health()
        elif path in ("/", "/index.html"):
            self._handle_web_index()
        elif path in ("/web", "/web/"):
            self._handle_web_redirect(path)
        elif path.startswith("/web/locales/"):
            self._handle_web_locale(path[len("/web/locales/"):])
        elif path.startswith("/web/"):
            self._handle_web_asset(path[len("/web/"):])
        elif path.startswith("/fonts/"):
            self._handle_web_font(path[len("/fonts/"):])
        else:
            control_get_paths = {
                "/settings",
                "/api/models",
                "/api/models/leftovers",
                "/api/catalog",
                "/api/context",
                "/api/port",
                "/api/pull/status",
                "/api/models/download/status",
                "/api/report",
                "/api/savings",
                "/api/usage",
                "/api/thinking-budget",
                "/api/update",
                "/api/upgrade-notice",
                "/api/mcp",
                "/metrics",
            }
            api_get_handlers = {
                "/v1/models": self._handle_models,
                "/v1/maya/stream": self._handle_maya_stream_get,
                "/settings": self._handle_settings_get,
                "/api/models": self._handle_api_models_get,
                "/api/models/leftovers": self._handle_api_models_leftovers_get,
                "/api/catalog": self._handle_api_catalog_get,
                "/api/context": self._handle_api_context_get,
                "/api/port": self._handle_api_port_get,
                "/api/pull/status": self._handle_api_pull_status_get,
                "/api/models/download/status": self._handle_api_pull_status_get,
                "/api/report": self._handle_api_report_get,
                "/api/savings": self._handle_api_savings_get,
                "/api/usage": self._handle_api_usage_get,
                "/api/thinking-budget": self._handle_api_thinking_budget_get,
                "/api/update": self._handle_api_update_get,
                "/api/upgrade-notice": self._handle_api_upgrade_notice_get,
                "/api/mcp": self._handle_api_mcp_get,
                "/metrics": self._handle_metrics,
            }
            handler = api_get_handlers.get(path)
            if handler is None:
                self._send_openai_error(404, f"unknown endpoint: {path}", "not_found")
                return
            if path in control_get_paths:
                auth_ok = (
                    self._is_upgrade_notice_authorized(require_csrf=False)
                    if path == "/api/upgrade-notice"
                    else self._is_control_authorized()
                )
                if not auth_ok:
                    has_key_gate = bool(self.server.config.api_key or self.server.config.control_api_key)
                    if self._is_authorized() or self._request_session_owner() is not None:
                        status = 403
                        msg = "control scope required for this endpoint"
                    else:
                        status = 401 if has_key_gate else 403
                        msg = "control read requires authenticated local session or control API key"
                    self._send_openai_error(status, msg, "authentication_error")
                    return
            elif network_host_ok:
                has_key_gate = bool(self.server.config.api_key or self.server.config.control_api_key)
                if has_key_gate and not self._is_authorized():
                    self._send_openai_error(401, "unauthorized", "authentication_error")
                    return
            else:
                if not (self._is_authorized() or self._request_session_owner() is not None):
                    self._send_openai_error(401, "unauthorized", "authentication_error")
                    return
            handler()

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        control_paths = {
            "/attach",
            "/settings",
            "/api/models/settings",
            "/api/models/switch",
            "/api/models/delete",
            "/api/models/leftovers",
            "/api/context",
            "/api/port",
            "/api/pull",
            "/api/pull/cancel",
            "/api/models/download",
            "/api/models/download/cancel",
            "/api/savings/reset",
            "/api/savings/prices",
            "/api/usage/reset",
            "/api/thinking-budget",
            "/api/update",
            "/api/upgrade-notice/dismiss",
            "/models/unload",
            "/models/load",
        }
        inference_paths = {
            "/apply-template",
            "/v1/chat/completions",
            "/v1/maya/cancel",
            "/v1/messages",
            "/v1/responses",
            "/api/tokens",
            "/api/count",
            "/tokenize",
            "/detokenize",
        }
        local_host_ok = self._is_valid_host_header()
        network_host_ok = False
        if not local_host_ok:
            if path in inference_paths and self._is_network_service_request():
                network_host_ok = True
            else:
                self._send_openai_error(403, "invalid Host header", "forbidden")
                return
        if path == "/api/session":
            self._handle_api_session_post()
            return
        if path in control_paths or path in inference_paths:
            if path in control_paths:
                ok_auth = (
                    self._is_upgrade_notice_authorized(require_csrf=True)
                    if path == "/api/upgrade-notice/dismiss"
                    else self._is_control_authorized()
                )
            elif network_host_ok:
                has_key_gate = bool(self.server.config.api_key or self.server.config.control_api_key)
                ok_auth = self._is_authorized() if has_key_gate else True
            else:
                is_browser, same_origin = self._is_same_origin_browser_request()
                if is_browser and not same_origin:
                    ok_auth = False
                elif path == "/v1/maya/cancel" and (is_browser or (self.headers.get("X-Maya-Session") or "").strip()):
                    ok_auth = self._request_session_owner(require_csrf=True) is not None
                else:
                    ok_auth = self._is_authorized() or (self._request_session_owner() is not None)
            if not ok_auth:
                try:
                    if path == "/attach":
                        self.close_connection = True
                    else:
                        self._read_request_body()
                except RequestBodyTooLargeError:
                    self.close_connection = True
                except ValueError:
                    pass
                has_key_gate = bool(self.server.config.api_key or self.server.config.control_api_key)
                if path in control_paths and (self._is_authorized() or self._request_session_owner() is not None):
                    status = 403
                    msg = "control scope required for this endpoint"
                else:
                    status = 401 if has_key_gate else 403
                    msg = "unauthorized" if status == 401 else "control endpoint requires loopback or API key"
                if path == "/v1/messages":
                    self._send_anthropic_error(status, msg, "authentication_error")
                else:
                    self._send_openai_error(status, msg, "authentication_error")
                return

        if path in inference_paths:
            self._image_scope = self._image_request_scope()

        post_handlers = {
            "/apply-template": self._handle_apply_template,
            "/v1/chat/completions": self._handle_chat_completions,
            "/v1/maya/cancel": self._handle_maya_cancel_post,
            "/v1/messages": self._handle_anthropic_messages,
            "/v1/responses": self._handle_v1_responses,
            "/attach": self._handle_attach_post,
            "/settings": self._handle_settings_post,
            "/api/models/settings": self._handle_api_models_settings_post,
            "/api/models/switch": self._handle_api_models_switch_post,
            "/api/models/delete": self._handle_api_models_delete_post,
            "/api/models/leftovers": self._handle_api_models_leftovers_post,
            "/api/context": self._handle_api_context_post,
            "/api/port": self._handle_api_port_post,
            "/api/pull": self._handle_api_pull_post,
            "/api/pull/cancel": self._handle_api_pull_cancel_post,
            "/api/models/download": self._handle_api_pull_post,
            "/api/models/download/cancel": self._handle_api_pull_cancel_post,
            "/api/savings/reset": self._handle_api_savings_reset_post,
            "/api/savings/prices": self._handle_api_savings_prices_post,
            "/api/usage/reset": self._handle_api_usage_reset_post,
            "/api/thinking-budget": self._handle_api_thinking_budget_post,
            "/api/tokens": self._handle_api_tokens_post,
            "/api/count": self._handle_api_tokens_post,
            "/api/update": self._handle_api_update_post,
            "/api/upgrade-notice/dismiss": self._handle_api_upgrade_notice_dismiss_post,
            "/tokenize": self._handle_tokenize_post,
            "/detokenize": self._handle_detokenize_post,
            "/models/unload": self._handle_models_unload_post,
            "/models/load": self._handle_models_load_post,
        }
        handler = post_handlers.get(path)
        if handler is not None:
            try:
                handler()
            except UnsupportedMediaTypeError as exc:
                self._send_openai_error(415, str(exc), "unsupported_media_type")
        else:
            try:
                self._read_request_body()
            except ValueError:
                self.close_connection = True
            self._send_openai_error(404, f"unknown endpoint: {path}", "not_found")

    # -- Web UI static asset serving (installed asset inventory + verified open, P1-S4) --

    def _read_inventory_asset(self, rel_key: str) -> bytes | None:
        """Open a static asset ONLY from the verified inventory via pinned parent+leaf identity & signed SHA-256 (A18 / P1-S4)."""
        web_dir = self.server.web_dir
        if web_dir is None:
            return None
        inv = self.server.web_asset_inventory
        if rel_key not in inv:
            return None
        expected_sha = self.server._web_asset_hashes.get(rel_key)
        expected_idents = self.server._web_asset_identities.get(rel_key)
        rel_parts = tuple(p for p in rel_key.split("/") if p)
        if not rel_parts or any(p in (".", "..") or "\x00" in p or "\\" in p for p in rel_parts):
            return None
        if _is_reparse_or_symlink(web_dir):
            return None
        data: bytes | None = None
        if hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
            dir_fd = _open_verified_parent_dir_fd(web_dir, rel_parts[:-1])
            if dir_fd is None:
                return None
            try:
                if expected_idents is not None:
                    dst_parent = os.fstat(dir_fd)
                    if (int(dst_parent.st_dev), int(dst_parent.st_ino)) != expected_idents[0]:
                        return None
                fd = os.open(rel_parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
            except OSError:
                return None
            finally:
                os.close(dir_fd)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    os.close(fd)
                    return None
                if expected_idents is not None and (int(st.st_dev), int(st.st_ino)) != expected_idents[1]:
                    os.close(fd)
                    return None
                with os.fdopen(fd, "rb") as fh:
                    data = fh.read()
            except OSError:
                try:
                    os.close(fd)
                except OSError:
                    pass
                return None
        else:
            # Windows/non-O_DIRECTORY path: verify every segment non-reparse, parent+leaf identity, handle identity, and SHA-256 (A18 / P1-S4).
            cur = web_dir.resolve()
            for part in rel_parts:
                cur = cur / part
                if _is_reparse_or_symlink(cur):
                    return None
            try:
                if expected_idents is not None:
                    pst_cur = cur.parent.lstat()
                    if (int(pst_cur.st_dev), int(pst_cur.st_ino)) != expected_idents[0]:
                        return None
                st_pre = cur.lstat()
                if not stat.S_ISREG(st_pre.st_mode) or _is_reparse_or_symlink(cur):
                    return None
                if expected_idents is not None and (int(st_pre.st_dev), int(st_pre.st_ino)) != expected_idents[1]:
                    return None
                flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                fd = os.open(str(cur), flags)
                try:
                    st_fd = os.fstat(fd)
                    if not stat.S_ISREG(st_fd.st_mode) or st_fd.st_ino != st_pre.st_ino or st_fd.st_dev != st_pre.st_dev:
                        os.close(fd)
                        return None
                    with os.fdopen(fd, "rb") as fh:
                        data = fh.read()
                except BaseException:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    return None
            except OSError:
                return None
        if data is None:
            return None
        if expected_sha and not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_sha):
            return None
        return data

    def _handle_api_session_post(self) -> None:
        """Mint/renew a short-lived local browser session + bound CSRF token with server-assigned scope (P0-S1/P1-S3/P1-S5)."""
        is_browser, same_origin = self._is_same_origin_browser_request()
        if is_browser and not same_origin:
            self._send_openai_error(403, "cross-origin session bootstrap forbidden", "forbidden")
            return
        raw_ct = (self.headers.get("Content-Type") or "").strip()
        raw_cl = (self.headers.get("Content-Length") or "").strip()
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        has_body = ("chunked" in te) or (raw_cl not in ("", "0"))
        body: dict[str, Any] = {}
        if has_body or raw_ct:
            if not self._is_json_content_type():
                self._send_openai_error(415, "Content-Type must be application/json", "unsupported_media_type")
                return
            if has_body:
                try:
                    body = self._read_json_body(require_content_type=True)
                except RequestBodyTooLargeError as exc:
                    self._send_openai_error(413, str(exc), "request_too_large")
                    return
                except ValueError as exc:
                    self._send_openai_error(400, str(exc))
                    return
        else:
            try:
                self._read_request_body()
            except ValueError:
                pass

        cfg_ctrl_key = self.server.config.control_api_key
        cfg_api_key = self.server.config.api_key
        assigned_scope: str | None = None

        if cfg_ctrl_key or cfg_api_key:
            supplied_ctrl = (
                str(body.get("control_api_key") or "").strip()
                or (self.headers.get("X-Maya-Control-Key") or "").strip()
                or str(body.get("api_key") or "").strip()
            )
            if not supplied_ctrl:
                auth_h = self.headers.get("Authorization") or ""
                if auth_h.lower().startswith("bearer "):
                    supplied_ctrl = auth_h[7:].strip()
            supplied_inf = str(body.get("api_key") or "").strip()
            if not supplied_inf:
                auth_h = self.headers.get("Authorization") or ""
                if auth_h.lower().startswith("bearer "):
                    supplied_inf = auth_h[7:].strip()
                else:
                    supplied_inf = (self.headers.get("X-API-Key") or "").strip()

            if cfg_ctrl_key and supplied_ctrl and hmac.compare_digest(supplied_ctrl, cfg_ctrl_key):
                assigned_scope = "control"
            elif cfg_api_key and supplied_inf and hmac.compare_digest(supplied_inf, cfg_api_key):
                # Inference API key mints ONLY an inference-scoped session (never control, P0-S1).
                assigned_scope = "inference"
            else:
                self._send_openai_error(401, "valid API key required to establish session", "authentication_error")
                return
        else:
            assigned_scope = "control"

        existing_owner = self._request_session_owner(require_csrf_if_present=False)
        cookie_handle = self._read_cookie("maya_owner")
        handle, owner_id, _is_new = self.server.session_manager.resolve_or_create_owner(
            cookie_handle,
            fallback_owner_id=existing_owner,
        )
        tok, csrf, _owner, ttl_s = self.server.session_manager.issue(owner_id=owner_id, scope=assigned_scope)
        extra_hdrs = {
            "Set-Cookie": f"maya_owner={handle}; HttpOnly; SameSite=Strict; Path=/; Max-Age=86400",
            "Cache-Control": "no-store",
        }
        self._send_json(
            200,
            {"ok": True, "session_token": tok, "csrf_token": csrf, "scope": assigned_scope, "expires_in": int(ttl_s)},
            extra_headers=extra_hdrs,
        )

    def _read_locale_asset(self, filename: str) -> bytes | None:
        """Open a verified allowlisted locale JSON strictly via pinned parent+leaf identity & SHA-256 (3A)."""
        locales_dir = self.server.locales_dir
        if locales_dir is None:
            return None
        inv = self.server.locale_inventory
        if filename not in inv:
            return None
        if "/" in filename or "\\" in filename or "\x00" in filename or "%" in filename or filename in (".", ".."):
            return None
        expected_sha = self.server._locale_hashes.get(filename)
        expected_idents = self.server._locale_identities.get(filename)
        if _is_reparse_or_symlink(locales_dir):
            return None
        data: bytes | None = None
        if hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
            dir_fd = _open_verified_parent_dir_fd(locales_dir, ())
            if dir_fd is None:
                return None
            try:
                if expected_idents is not None:
                    dst_parent = os.fstat(dir_fd)
                    if (int(dst_parent.st_dev), int(dst_parent.st_ino)) != expected_idents[0]:
                        return None
                fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
            except OSError:
                return None
            finally:
                os.close(dir_fd)
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    os.close(fd)
                    return None
                if expected_idents is not None and (int(st.st_dev), int(st.st_ino)) != expected_idents[1]:
                    os.close(fd)
                    return None
                with os.fdopen(fd, "rb") as fh:
                    data = fh.read()
            except OSError:
                try:
                    os.close(fd)
                except OSError:
                    pass
                return None
        else:
            cur = locales_dir.resolve() / filename
            if _is_reparse_or_symlink(cur):
                return None
            try:
                if expected_idents is not None:
                    pst_cur = cur.parent.lstat()
                    if (int(pst_cur.st_dev), int(pst_cur.st_ino)) != expected_idents[0]:
                        return None
                st_pre = cur.lstat()
                if not stat.S_ISREG(st_pre.st_mode) or _is_reparse_or_symlink(cur):
                    return None
                if expected_idents is not None and (int(st_pre.st_dev), int(st_pre.st_ino)) != expected_idents[1]:
                    return None
                flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                fd = os.open(str(cur), flags)
                try:
                    st_fd = os.fstat(fd)
                    if not stat.S_ISREG(st_fd.st_mode) or st_fd.st_ino != st_pre.st_ino or st_fd.st_dev != st_pre.st_dev:
                        os.close(fd)
                        return None
                    with os.fdopen(fd, "rb") as fh:
                        data = fh.read()
                except BaseException:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    return None
            except OSError:
                return None
        if data is None:
            return None
        if expected_sha and not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_sha):
            return None
        return data

    def _resolve_request_locale(self, *, allow_query: bool = False) -> str:
        from ..i18n import normalize_exact_locale, parse_accept_language

        if allow_query:
            qs = parse_qs(urlsplit(self.path).query, keep_blank_values=False)
            raw_q = (qs.get("lang") or [None])[0]
            if isinstance(raw_q, str) and raw_q.strip():
                exact = normalize_exact_locale(raw_q)
                if exact is not None:
                    return exact
        return parse_accept_language(self.headers.get("Accept-Language"))

    def _locale_string(self, tag: str, key: str, default: str) -> str:
        raw = self._read_locale_asset(f"{tag}.json")
        if raw is not None:
            try:
                parsed = json.loads(raw.decode("utf-8", errors="strict"))
                if isinstance(parsed, dict) and isinstance(parsed.get(key), str) and parsed[key].strip():
                    return parsed[key]
            except (UnicodeDecodeError, ValueError):
                pass
        try:
            from ..i18n import Translator

            val = Translator(tag).t(key)
            if val and val != key:
                return val
        except Exception:
            pass
        return default

    def _handle_web_locale(self, leaf: str) -> None:
        from ..resources import REQUIRED_LOCALE_FILES

        if not self.server.config.enable_web_ui or self.server.web_dir is None or self.server.locales_dir is None:
            self._send_openai_error(404, "web UI is not enabled", "not_found")
            return
        if leaf not in REQUIRED_LOCALE_FILES:
            self._send_openai_error(404, "locale not found", "not_found")
            return
        data = self._read_locale_asset(leaf)
        if data is None:
            self._send_openai_error(404, "locale not found", "not_found")
            return
        self._send_bytes(200, data, "application/json; charset=utf-8", cache_control="no-cache")

    def _handle_web_index(self) -> None:
        web_dir = self.server.web_dir
        if not self.server.config.enable_web_ui or web_dir is None:
            self._send_openai_error(404, "web UI is not enabled", "not_found")
            return
        raw = self._read_inventory_asset("index.html")
        if raw is None:
            self._send_openai_error(404, "web UI index.html not found", "not_found")
            return
        req_lang = self._resolve_request_locale(allow_query=False)
        html_text = raw.decode("utf-8", errors="replace")
        if '<html lang="en"' in html_text:
            html_text = html_text.replace('<html lang="en"', f'<html lang="{req_lang}"', 1)
        default_no_js = "Enable JavaScript to use the MayaEngine dashboard. The HTTP API endpoints remain active."
        loc_no_js = self._locale_string(req_lang, "shell.noJs", default_no_js)
        if default_no_js in html_text:
            html_text = html_text.replace(default_no_js, _html.escape(loc_no_js, quote=False), 1)
        extra_hdrs: dict[str, str] = {"Vary": "Accept-Language"}
        # Inject short-lived session + bound CSRF meta tags when no external API key gate is active.
        if not self.server.config.api_key and not self.server.config.control_api_key:
            cookie_handle = self._read_cookie("maya_owner")
            handle, owner_id, _is_new = self.server.session_manager.resolve_or_create_owner(cookie_handle)
            tok, csrf, _owner, _ttl = self.server.session_manager.issue(owner_id=owner_id)
            extra_hdrs["Set-Cookie"] = f"maya_owner={handle}; HttpOnly; SameSite=Strict; Path=/; Max-Age=86400"
            meta = (
                f'  <meta name="maya-session-token" content="{tok}">\n'
                f'  <meta name="maya-csrf-token" content="{csrf}">\n'
                "</head>"
            )
            if "</head>" in html_text:
                html_text = html_text.replace("</head>", meta, 1)
        raw = html_text.encode("utf-8")
        self._send_bytes(
            200,
            raw,
            "text/html; charset=utf-8",
            cache_control="no-store",
            extra_headers=extra_hdrs,
        )

    def _handle_web_redirect(self, raw_path: str) -> None:
        if not self.server.config.enable_web_ui or self.server.web_dir is None:
            self._send_openai_error(404, "web UI is not enabled", "not_found")
            return
        parsed = urlsplit(self.path)
        query = f"?{parsed.query}" if parsed.query else ""
        location = ("../" if raw_path.endswith("/") else "./") + query
        close = self._client_wants_close()
        self.close_connection = close
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close" if close else "keep-alive")
        self.end_headers()

    def _read_preview_asset(self, name: str) -> bytes | None:
        """Read allowlisted preview-frame asset safely without symlinks."""
        if name not in _PREVIEW_FRAME_ASSETS:
            return None
        data = self._read_inventory_asset(name)
        if data is not None:
            return data
        web_dir = self.server.web_dir
        if web_dir is None or _is_reparse_or_symlink(web_dir):
            return None
        cand = web_dir.resolve() / name
        if _is_reparse_or_symlink(cand) or not cand.is_file():
            return None
        try:
            return cand.read_bytes()
        except OSError:
            return None

    def _handle_web_asset(self, name: str) -> None:
        web_dir = self.server.web_dir
        if not self.server.config.enable_web_ui or web_dir is None:
            self._send_openai_error(404, "web UI is not enabled", "not_found")
            return
        ext = os.path.splitext(name)[1].lower()
        mime = _WEB_MIME_TYPES.get(ext)
        if mime is None or "/" in name or "\\" in name:
            self._send_openai_error(404, f"unknown asset: /web/{name}", "not_found")
            return
        if name in _PREVIEW_FRAME_ASSETS:
            data = self._read_preview_asset(name)
            if data is None:
                self._send_openai_error(404, f"asset not found: /web/{name}", "not_found")
                return
            if name == "preview-frame.html":
                self._send_bytes(
                    200,
                    data,
                    mime,
                    cache_control="no-cache",
                    omit_x_frame_options=True,
                    csp_header=_PREVIEW_CSP_HEADER,
                )
            else:
                self._send_bytes(200, data, mime, cache_control="no-cache")
            return
        data = self._read_inventory_asset(name)
        if data is None:
            self._send_openai_error(404, f"asset not found: /web/{name}", "not_found")
            return
        if name == "manifest.webmanifest":
            req_lang = self._resolve_request_locale(allow_query=True)
            try:
                manifest = json.loads(data.decode("utf-8", errors="strict"))
                if isinstance(manifest, dict):
                    manifest["lang"] = req_lang
                    manifest["description"] = self._locale_string(
                        req_lang,
                        "shell.description",
                        str(manifest.get("description") or "Local AI inference dashboard powered by MayaEngine"),
                    )
                    data = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            except (UnicodeDecodeError, ValueError):
                pass
            self._send_bytes(
                200,
                data,
                "application/manifest+json; charset=utf-8",
                cache_control="no-cache",
                extra_headers={"Vary": "Accept-Language"},
            )
            return
        self._send_bytes(200, data, mime, cache_control="no-cache")

    def _handle_web_font(self, name: str) -> None:
        web_dir = self.server.web_dir
        if not self.server.config.enable_web_ui or web_dir is None:
            self._send_openai_error(404, "web UI is not enabled", "not_found")
            return
        if not name.lower().endswith(".woff2") or "/" in name or "\\" in name:
            self._send_openai_error(404, f"font not found: /fonts/{name}", "not_found")
            return
        data = self._read_inventory_asset(f"fonts/{name}")
        if data is None:
            self._send_openai_error(404, f"font not found: /fonts/{name}", "not_found")
            return
        self._send_bytes(200, data, "font/woff2", cache_control="max-age=86400")

    def _handle_attach_post(self) -> None:
        from . import attach

        if self.headers.get_content_type() != "application/octet-stream":
            self.close_connection = True
            self._send_openai_error(415, "attachments require application/octet-stream")
            return
        try:
            data = self._read_request_body(cap=attach.MAX_BYTES)
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except BadRequestError:
            self.close_connection = True
            self._send_openai_error(400, "invalid attachment body")
            return
        if not data:
            self._send_openai_error(400, "empty attachment")
            return
        name = unquote(self.headers.get("X-File-Name") or "file").replace("\\", "/").split("/")[-1][:255]
        try:
            result = attach.extract(name, data, **self._attachment_options())
        except Exception:
            self._send_openai_error(400, "the attachment could not be read")
            return
        self._send_json(400 if "error" in result else 200, result)

    def _attachment_options(self) -> dict[str, Any]:
        info = getattr(self.server.engine, "info", {}) or {}
        cfg = self.server.supervisor.active_spec.config or {}
        images = info.get("vision", info.get("images", (cfg.get("settings") or {}).get("vision")))
        return {
            "want_images": str(images).lower() not in ("none", "false", "0", "off", ""),
            "text_limit": min(4 << 20, 3 * int(self.server.engine.max_context or 32768)),
        }

    def _handle_settings_get(self) -> None:
        cfg = self.server.config
        payload = self.server.models_controller.get_shared_settings(
            web_ui=bool(cfg.enable_web_ui and self.server.web_dir is not None),
        )
        self._send_json(200, payload)

    @staticmethod
    def _contains_forbidden_mcp_mutation(obj: Any) -> bool:
        """Reject any nested MCP configuration blocks or paths submitted over HTTP write routes (1A)."""
        forbidden = {"mcp", "mcp_servers", "mcpServers", "mcp_config", "mcp_config_path"}
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if str(k) in forbidden or MayaRequestHandler._contains_forbidden_mcp_mutation(v):
                    return True
        elif isinstance(obj, list):
            return any(MayaRequestHandler._contains_forbidden_mcp_mutation(it) for it in obj)
        return False

    def _handle_settings_post(self) -> None:
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return
        if self._contains_forbidden_mcp_mutation(body):
            self._send_openai_error(400, "MCP server configuration cannot be modified over HTTP", "invalid_request_error")
            return
        cfg = self.server.config
        try:
            payload = self.server.models_controller.set_shared_settings(
                body,
                web_ui=bool(cfg.enable_web_ui and self.server.web_dir is not None),
            )
        except ModelsControlError as exc:
            self._send_openai_error(exc.status, str(exc))
            return
        self._send_json(200, payload)

    def _safe_supervisor_public_status(self) -> dict[str, Any]:
        """Build a fresh public supervisor status dict without raw internal paths or exceptions (P1-06)."""
        sup = self.server.supervisor.status()
        return {
            "phase": str(sup.phase),
            "progress": round(float(sup.progress), 3),
            "loading": bool(sup.loading),
            "loaded": bool(sup.loaded),
            "load_s": sup.last_load_s,
            "lazy_load": bool(sup.lazy_load),
            "model_id": str(sup.model_id or self.server.config.model_id),
        }

    def _handle_api_models_get(self) -> None:
        payload = self.server.models_controller.list_models()
        sup = self._safe_supervisor_public_status()
        payload["load_phase"] = sup["phase"]
        payload["load_progress"] = sup["progress"]
        payload["loading"] = sup["loading"]
        payload["loaded"] = sup["loaded"]
        if not sup["loaded"]:
            payload["settings_restart"] = False
            payload["context_reload"] = False
        payload["load_detail"] = sup["phase"]
        payload["load_s"] = sup["load_s"]
        payload["lazy_load"] = sup["lazy_load"]
        payload["active_model"] = sup["model_id"]
        payload["can_unload"] = True
        payload["port"] = self.server.bound_port
        payload["defaults"] = self.server.models_controller.get_shared_settings()["defaults"]
        payload["pull"] = self.server.pull_manager.status()
        opts = self._attachment_options()
        payload["ablate"] = ablation_status(self.server.engine.health())
        payload["images"] = opts["want_images"]
        payload["max_text_file"] = opts["text_limit"]
        payload["max_context"] = self.server.engine.max_context
        for row in payload["models"]:
            if row.get("ok"):
                row["port"] = self.server.bound_port
                if row["running"] and payload["ablate"]["available"] and not row["ablate"]["available"]:
                    row["ablate"] = {**payload["ablate"], "default": row["settings"].get(
                        "ablate_default", "on" if payload["ablate"]["default"] else "off") == "on"}
        self._send_json(200, payload)

    def _handle_api_models_settings_post(self) -> None:
        try:
            body = self._read_json_body()
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        except ValueError:
            self._send_openai_error(400, "invalid JSON request body")
            return
        if self._contains_forbidden_mcp_mutation(body):
            self._send_openai_error(400, "MCP server configuration cannot be modified over HTTP", "invalid_request_error")
            return
        try:
            out = self.server.models_controller.update_model_settings(body)
        except ModelsControlError as exc:
            self._send_json(
                exc.status,
                {"error": {"message": str(exc), "type": "invalid_request_error", "code": exc.code}},
            )
            return
        raw_s = body.get("settings") if isinstance(body, Mapping) else None
        ctx_edited = isinstance(raw_s, Mapping) and any(
            isinstance(raw_s.get(k), int) and not isinstance(raw_s.get(k), bool) and int(raw_s[k]) >= 16
            for k in ("ctx_max", "context", "max_context")
        )
        if (
            not bool(body.get("dry_run", False))
            and out.get("ok")
            and ctx_edited
            and out.get("file") == self.server.models_controller.active_file
        ):
            self.server._explicit_cli_context = None
            if self.server._context_override is not None:
                self.server._context_override = None
                self.server._save_server_settings()
            try:
                cfg_p = self.server.models_controller._resolve_config_path(out["file"])
                cfg_r = config_store.read_config(cfg_p, strict_scope=True)
                out["command"] = self.server.models_controller._build_command_preview(cfg_r.config)
            except Exception:
                pass
        self._send_json(200, out)

    def _handle_api_models_switch_post(self) -> None:
        try:
            body = self._read_json_body()
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        except ValueError:
            self._send_openai_error(400, "invalid JSON request body")
            return
        try:
            out = self.server.models_controller.switch_model(body)
        except ModelsControlError as exc:
            self._send_json(
                exc.status,
                {"error": {"message": str(exc), "type": "invalid_request_error", "code": exc.code}},
            )
            return
        except SwitchError as exc:
            self._send_json(
                503,
                {
                    "ok": False,
                    "error": {
                        "message": "model switch failed; previous runtime restored" if exc.rolled_back else "model switch failed",
                        "type": "server_error",
                        "code": "switch_failed",
                    },
                    "rolled_back": bool(exc.rolled_back),
                    "status": self._safe_supervisor_public_status(),
                },
            )
            return
        except EngineError as exc:
            self._send_openai_error(503, "engine unavailable during model switch", "server_error", code=self._safe_engine_error_code(exc))
            return
        self._send_json(200, out)

    def _handle_models_unload_post(self) -> None:
        try:
            self._read_bodyless_action()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        try:
            out = self.server.models_controller.unload_model()
        except (ModelsControlError, EngineError):
            self._send_openai_error(500, "failed to unload active model", "server_error")
            return
        self._send_json(200, out)

    def _handle_models_load_post(self) -> None:
        try:
            self._read_bodyless_action()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        try:
            out = self.server.models_controller.load_model()
        except (ModelsControlError, EngineError):
            self._send_openai_error(500, "failed to load model", "server_error")
            return
        self._send_json(200, out)

    def _handle_api_catalog_get(self) -> None:
        catalog = build_in_scope_catalog()
        catalog["pull"] = self.server.pull_manager.status()
        self._send_json(200, catalog)

    def _handle_api_context_get(self) -> None:
        sup = self.server.supervisor.status()
        eff_ovr = self.server.effective_context_override()
        engine_ctx = int(self.server.engine.max_context or 0)
        spec_ctx = int(getattr(self.server.supervisor.active_spec, "max_context", 0) or 0)
        # A25: Report true effective context (explicit CLI > live engine > saved override > spec > 32768).
        if self.server._explicit_cli_context is not None:
            eff_ctx = int(self.server._explicit_cli_context)
        elif engine_ctx >= 16:
            eff_ctx = engine_ctx
        elif eff_ovr is not None and int(eff_ovr) >= 16:
            eff_ctx = int(eff_ovr)
        elif spec_ctx >= 16:
            eff_ctx = spec_ctx
        else:
            eff_ctx = 32768
        max_ctx = engine_ctx if engine_ctx >= 16 else eff_ctx
        active_model_id = str(self.server.config.model_id or "")
        catalog_max_ctx = 0
        try:
            cat = build_in_scope_catalog()
            for entry in cat.get("models", ()):
                if entry.get("id") == active_model_id or active_model_id in (entry.get("aliases") or ()):
                    catalog_max_ctx = int(entry.get("max_context") or 0)
                    break
        except Exception:
            catalog_max_ctx = 0
        range_max = max(int(max_ctx), catalog_max_ctx if catalog_max_ctx >= 4096 else 1048576)
        self._send_json(
            200,
            {
                "context": int(eff_ctx),
                "max_context": int(max_ctx),
                "model_max_context": int(catalog_max_ctx or range_max),
                "range": {"min": 4096, "max": int(range_max)},
                "min": 4096, "max": min(1048576, int(range_max)),
                "tested": int(catalog_max_ctx or range_max),
                "saved_context": eff_ovr,
                "load_s": sup.last_load_s,
                "model": self.server.config.model_id,
                "reloads": bool(self.server.supervisor.has_engine_factory and self.server.config.enable_web_ui),
                "reload": self.server.get_reload_state(),
            },
        )

    def _handle_api_context_post(self) -> None:
        try:
            body = self._read_json_body()
            key = "context" if "context" in body else "max_context"
            ctx = _parse_int_field(body, key, min_val=512, max_val=4194304)
            if ctx is None:
                raise BadRequestError("'context' is required")
        except (ValueError, BadRequestError) as exc:
            self._send_openai_error(400, str(exc))
            return
        self.server._explicit_cli_context = None
        self.server._context_override = int(ctx)
        self.server._save_server_settings()
        self.server.persist_active_model_context(int(ctx))
        reloading = False
        want_reload = bool(body.get("reload", self.server.config.enable_web_ui))
        if self.server.supervisor.has_engine_factory and want_reload:
            try:
                reloading = self.server.trigger_context_reload(int(ctx))
            except ModelsControlError as exc:
                self._send_openai_error(exc.status, str(exc), exc.code)
                return
        self._send_json(200, {"ok": True, "context": int(ctx), "persisted": True, "reloading": reloading})

    def _resolved_library_file(self) -> Path | None:
        """Resolve authoritative library.json path from explicit ServeConfig (never guessing parent dir, P0-S2)."""
        if self.server.config.library_file is not None:
            return Path(self.server.config.library_file)
        return None

    @contextlib.contextmanager
    def _shared_library_lock(self, lib_file: Path | None):
        """Serialize model deletion and leftover scans with InstallManager via .install.lock AND reconcile pending journal (A01 / A06)."""
        from ..install import manager as _inst_mgr

        lock_root: Path | None = None
        if lib_file is not None and lib_file.parent.exists():
            lock_root = lib_file.parent
        elif self.server.config.data_dir is not None and Path(self.server.config.data_dir).exists():
            lock_root = Path(self.server.config.data_dir)
        if lock_root is None:
            yield
            return
        lock_path = _inst_mgr.shared_install_lock_path(lock_root)
        with _inst_mgr._exclusive_install_lock(lock_path):
            _inst_mgr.reconcile_pending_commit_under_lock(lock_root)
            yield

    def _handle_api_models_delete_post(self) -> None:
        try:
            body = self._read_json_body()
        except UnsupportedMediaTypeError:
            raise
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        except ValueError:
            self._send_openai_error(400, "invalid JSON request body")
            return
        raw_ref = str(body.get("id") or body.get("file") or "").strip()
        dry_run = bool(body.get("dry_run", False))
        delete_weights_req = bool(body.get("files", False))
        if not raw_ref:
            self._send_openai_error(400, "'file' or 'id' is required")
            return
        if self.server.config.configs_dir is None:
            self._send_openai_error(400, "configs_dir is not configured")
            return
        ctrl = self.server.models_controller
        lib_file = self._resolved_library_file()
        with self._shared_library_lock(lib_file), ctrl._lock:
            cand_name = raw_ref if raw_ref.endswith(".json") else f"{raw_ref}.json"
            try:
                target = ctrl._resolve_config_path(cand_name)
            except ModelsControlError as exc:
                self._send_openai_error(exc.status, str(exc), "forbidden" if exc.status == 403 else "not_found")
                return
            if _is_reparse_or_symlink(target.parent) or _is_reparse_or_symlink(target):
                self._send_openai_error(403, "symlinks or reparse points are disallowed", "forbidden")
                return
            try:
                raw_cfg_doc = strict_json_loads(target.read_bytes())
                cfg_res = config_store.read_config(target, strict_scope=True)
                cfg = cfg_res.config
            except Exception:
                self._send_openai_error(403, "file is not a valid registered model config", "forbidden")
                return
            if not cfg.get("model_id") or not cfg.get("model_path"):
                self._send_openai_error(403, "file is not a valid registered model config", "forbidden")
                return
            # Refuse deleting currently active/loaded model config using authoritative supervisor snapshot + loaded state (P0-S2).
            sup_spec = self.server.supervisor.active_spec
            sup_st = self.server.supervisor.status()
            is_live_loaded = bool(ctrl.loaded or sup_st.loaded or sup_st.loading)
            active_file = sup_spec.config_file or ctrl.active_file
            active_live_path = str(sup_spec.model_path or "").strip()
            if is_live_loaded and (
                active_file == target.name
                or (active_live_path and str(cfg.get("model_path") or "").strip() == active_live_path)
            ):
                self._send_openai_error(409, "cannot delete active loaded model config; unload first", "conflict")
                return

            st = target.lstat()
            cfg_ident = (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
            plan_names: list[str] = [target.name]
            planned_bytes = int(st.st_size)

            # Build full reference set across all other configs, resolved library.json, and live model (P0-S2).
            weight_targets: list[tuple[Path, tuple[int, int, int, int]]] = []  # (path, (dev, ino, size, mtime_ns))
            if delete_weights_req and self.server.config.models_dir is not None:
                models_root_raw = Path(self.server.config.models_dir)
                if _is_reparse_or_symlink(models_root_raw) or not models_root_raw.is_dir():
                    self._send_openai_error(403, "models_dir is unavailable or unsafe", "forbidden")
                    return
                models_root = models_root_raw.resolve()
                extra_live = [active_live_path] if active_live_path else []
                try:
                    other_refs = ctrl.referenced_weight_paths(
                        exclude_file=target.name,
                        extra_paths=extra_live,
                        library_file=lib_file,
                        strict_readable=True,
                    )
                    other_ref_idents = ctrl.file_identities_for_paths(other_refs)
                    candidate_paths = ctrl._expand_config_weight_paths(
                        cfg,
                        raw_cfg=(raw_cfg_doc if isinstance(raw_cfg_doc, Mapping) else None),
                        strict=True,
                    )
                except ModelsControlError as exc:
                    self._send_openai_error(exc.status, str(exc), "conflict" if exc.status == 409 else "forbidden")
                    return
                seen_weight_idents: set[tuple[int, int]] = set()
                for cand_w in sorted(candidate_paths, key=lambda p: str(p)):
                    if _is_reparse_or_symlink(cand_w) or not cand_w.is_file():
                        continue
                    try:
                        w_res = cand_w.resolve()
                    except OSError:
                        continue
                    if models_root not in w_res.parents:
                        continue
                    rel_parts = w_res.relative_to(models_root).parts
                    cur_seg = models_root
                    seg_ok = True
                    for part in rel_parts:
                        cur_seg = cur_seg / part
                        if _is_reparse_or_symlink(cur_seg):
                            seg_ok = False
                            break
                    if not seg_ok or w_res in other_refs:
                        continue
                    wst = w_res.lstat()
                    w_dev_ino = (int(wst.st_dev), int(wst.st_ino))
                    if w_dev_ino in other_ref_idents or w_dev_ino in seen_weight_idents:
                        continue
                    seen_weight_idents.add(w_dev_ino)
                    weight_targets.append((w_res, (int(wst.st_dev), int(wst.st_ino), int(wst.st_size), int(wst.st_mtime_ns))))
                    plan_names.append(w_res.name)
                    planned_bytes += int(wst.st_size)

            if dry_run:
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "dry_run": True,
                        "deleted": False,
                        "file": target.name,
                        "delete_weights": bool(weight_targets),
                        "weights_deleted": False,
                        "freed_bytes": planned_bytes,
                        "files": plan_names,
                        "items": [{"path": path.name, "bytes": ident[2], "what": "gguf"}
                                  for path, ident in weight_targets],
                        "bytes": planned_bytes,
                    },
                )
                return

            # R3-01 / P0-S2: Same-filesystem quarantine per source, immediate move recording BEFORE inspection,
            # full pinned-handle identity verification, checked non-overwriting restore, and retriable post-commit cleanup.
            use_dir_fd = _supports_dir_fd_quarantine()
            quarantines: dict[int, tuple[Path, int]] = {}  # st_dev -> (q_dir, q_dfd)
            preserve_q_dirs: set[Path] = set()
            # Each moved record: (orig_path, orig_root, orig_rel_parts, q_dir, q_name, size, full_ident)
            moved: list[tuple[Path, Path, tuple[str, ...], Path, str, int, tuple[int, int, int, int]]] = []
            completed_names: list[str] = []
            freed_bytes = 0
            pending_cleanup_bytes = 0
            logical_removed_bytes = 0
            weights_actually_deleted = False
            cleanup_pending: list[dict[str, Any]] = []
            cleanup_pending_files: list[str] = []
            cleanup_pending_write_errors: list[dict[str, str]] = []
            committed = False

            def _get_quarantine(parent_dir: Path, src_dev: int) -> tuple[Path, int]:
                existing = quarantines.get(src_dev)
                if existing is not None:
                    return existing
                qd = Path(tempfile.mkdtemp(prefix=".maya-del-q-", dir=str(parent_dir)))
                try:
                    os.chmod(qd, 0o700)
                except OSError:
                    pass
                qst = qd.lstat()
                if int(qst.st_dev) != src_dev:
                    try:
                        qd.rmdir()
                    except OSError:
                        pass
                    raise ModelsControlError(
                        "unable to create same-filesystem quarantine for source file",
                        status=409,
                    )
                q_dfd = os.open(str(qd), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW) if use_dir_fd else -1
                quarantines[src_dev] = (qd, q_dfd)
                return qd, q_dfd

            def _verify_quarantined_handle(q_dir: Path, q_dfd: int, q_name: str, expected_ident: tuple[int, int, int, int]) -> bool:
                """Verify full (st_dev, st_ino, st_size, st_mtime_ns) via pinned open handle (R3-01)."""
                if use_dir_fd and q_dfd >= 0:
                    fd = os.open(q_name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=q_dfd)
                    try:
                        st_fd = os.fstat(fd)
                        return (
                            stat.S_ISREG(st_fd.st_mode)
                            and (int(st_fd.st_dev), int(st_fd.st_ino), int(st_fd.st_size), int(st_fd.st_mtime_ns)) == expected_ident
                        )
                    finally:
                        os.close(fd)
                q_path = q_dir / q_name
                if _is_reparse_or_symlink(q_path):
                    return False
                flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                fd = os.open(str(q_path), flags)
                try:
                    st_fd = os.fstat(fd)
                    return (
                        stat.S_ISREG(st_fd.st_mode)
                        and (int(st_fd.st_dev), int(st_fd.st_ino), int(st_fd.st_size), int(st_fd.st_mtime_ns)) == expected_ident
                    )
                finally:
                    os.close(fd)

            def _stream_sha256_path(fp: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
                h = hashlib.sha256()
                flags_r = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                if hasattr(os, "O_NOFOLLOW"):
                    flags_r |= os.O_NOFOLLOW
                fd_r = os.open(str(fp), flags_r)
                try:
                    st_r = os.fstat(fd_r)
                    if not stat.S_ISREG(st_r.st_mode):
                        raise OSError("not a regular file")
                    with os.fdopen(fd_r, "rb", closefd=True) as fh_r:
                        fd_r = -1
                        while True:
                            buf = fh_r.read(chunk_bytes)
                            if not buf:
                                break
                            h.update(buf)
                finally:
                    if fd_r >= 0:
                        os.close(fd_r)
                return h.hexdigest()

            def _fsync_dir_fd(dfd: int) -> None:
                import errno as _errno

                _ign = {
                    _errno.EINVAL,
                    getattr(_errno, "ENOTSUP", _errno.EINVAL),
                    getattr(_errno, "EOPNOTSUPP", _errno.EINVAL),
                }
                try:
                    os.fsync(dfd)
                except OSError as exc:
                    if exc.errno not in _ign:
                        raise

            def _renameat2_noreplace(src_dfd: int, src_name: str, dst_dfd: int, dst_name: str) -> None:
                import ctypes
                import errno as _errno

                libc = ctypes.CDLL(None, use_errno=True)
                fn = getattr(libc, "renameat2", None)
                if fn is None:
                    raise OSError(_errno.ENOSYS, "renameat2 unavailable")
                fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
                fn.restype = ctypes.c_int
                rc = fn(int(src_dfd), os.fsencode(src_name), int(dst_dfd), os.fsencode(dst_name), 1)
                if rc != 0:
                    err = ctypes.get_errno()
                    if err == _errno.EEXIST:
                        raise FileExistsError(err, os.strerror(err), dst_name)
                    raise OSError(err, os.strerror(err), dst_name)

            def _move_file_no_replace_fallback(src_p: Path, dst_p: Path) -> None:
                """Atomically move src_p -> dst_p WITHOUT replacing an existing file (Win32 MoveFileW / POSIX link / renameat2)."""
                import errno as _errno

                if os.name == "nt":
                    import ctypes
                    from ctypes import wintypes

                    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel32.MoveFileW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
                    kernel32.MoveFileW.restype = wintypes.BOOL
                    if not kernel32.MoveFileW(str(src_p), str(dst_p)):
                        err = ctypes.get_last_error()
                        if err in (80, 183):
                            raise FileExistsError(_errno.EEXIST, "destination already occupied", str(dst_p))
                        raise ctypes.WinError(err)
                    return
                try:
                    os.link(str(src_p), str(dst_p))
                    src_p.unlink()
                    return
                except OSError as exc:
                    if getattr(exc, "errno", None) == _errno.EEXIST:
                        raise FileExistsError(_errno.EEXIST, "destination already occupied", str(dst_p)) from exc
                    if getattr(exc, "errno", None) not in (
                        _errno.EXDEV,
                        _errno.EPERM,
                        getattr(_errno, "ENOTSUP", _errno.EOPNOTSUPP),
                        _errno.EOPNOTSUPP,
                        _errno.ENOSYS,
                    ):
                        raise
                if sys.platform.startswith("linux"):
                    _renameat2_noreplace(-100, str(src_p), -100, str(dst_p))
                    return
                raise OSError(_errno.ENOTSUP, "atomic no-replace publish unavailable")

            def _open_win_shared_read_handle(fp: Path) -> int:
                """Open a read handle on Windows with FILE_SHARE_READ|WRITE|DELETE so handle stays pinned across hard-link unlink (A02)."""
                import ctypes
                from ctypes import wintypes

                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CreateFileW.argtypes = [
                    wintypes.LPCWSTR,
                    wintypes.DWORD,
                    wintypes.DWORD,
                    wintypes.LPVOID,
                    wintypes.DWORD,
                    wintypes.DWORD,
                    wintypes.HANDLE,
                ]
                kernel32.CreateFileW.restype = wintypes.HANDLE
                GENERIC_READ = 0x80000000
                FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004
                OPEN_EXISTING = 3
                FILE_FLAG_OPEN_REPARSE_POINT = 0x00200000
                INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
                h = kernel32.CreateFileW(
                    str(fp),
                    GENERIC_READ,
                    FILE_SHARE_ALL,
                    None,
                    OPEN_EXISTING,
                    FILE_FLAG_OPEN_REPARSE_POINT,
                    None,
                )
                if h == INVALID_HANDLE_VALUE or not h:
                    raise ctypes.WinError(ctypes.get_last_error())
                import msvcrt as _msvcrt

                try:
                    return _msvcrt.open_osfhandle(int(h), os.O_RDONLY | getattr(os, "O_BINARY", 0))
                except BaseException:
                    kernel32.CloseHandle(h)
                    raise

            def _rescue_from_open_fd(
                open_fd: int,
                q_dir: Path,
                q_name: str,
                q_dfd: int,
                expected_size: int,
                *,
                link_src_path: Path | None = None,
                link_src_dfd: int = -1,
                link_src_name: str | None = None,
            ) -> tuple[Path, str | None]:
                """Rescue verified bytes from a still-open original fd into quarantine (A02).

                Returns ``(rescued_path, dir_fsync_error_or_None)``.
                - Before AND after any hard-link attempt, verifies inode identity (``sameopenfile`` / ``(st_dev, st_ino)``)
                  against ``open_fd`` so a concurrent same-size replacement at the destination can NEVER be mistaken
                  for the original bytes!
                - Falls back to streaming exact original bytes from ``open_fd`` and file-fsyncing the rescued copy.
                - Deletes partial/corrupt files on write/size failure, but RETAINS complete file-synced rescue copies
                  if only the quarantine directory flush fails (returning ``dir_fsync_error`` so durability uncertainty
                  is reported honestly without discarding the rescued bytes!).
                """
                rescue_name = f"{q_name}.rescued-{secrets.token_hex(4)}"
                rescue_p = q_dir / rescue_name
                orig_st = os.fstat(open_fd)
                orig_dev_ino = (int(orig_st.st_dev), int(orig_st.st_ino))
                can_trust_ino = orig_dev_ino[1] != 0

                def _fd_matches_orig(check_fd: int) -> bool:
                    c_st = os.fstat(check_fd)
                    if not stat.S_ISREG(c_st.st_mode):
                        return False
                    if (int(c_st.st_dev), int(c_st.st_ino)) != orig_dev_ino:
                        return False
                    if int(c_st.st_size) != expected_size or int(c_st.st_mtime_ns) != int(orig_st.st_mtime_ns):
                        return False
                    try:
                        return os.path.sameopenfile(open_fd, check_fd)
                    except OSError:
                        return False

                # Fast zero-copy path ONLY when link source is verified to be the EXACT same inode as open_fd!
                if can_trust_ino and link_src_dfd >= 0 and link_src_name and use_dir_fd and q_dfd >= 0:
                    try:
                        pre_st = os.stat(link_src_name, dir_fd=link_src_dfd, follow_symlinks=False)
                        if (
                            stat.S_ISREG(pre_st.st_mode)
                            and (int(pre_st.st_dev), int(pre_st.st_ino)) == orig_dev_ino
                            and int(pre_st.st_size) == expected_size
                        ):
                            os.link(link_src_name, rescue_name, src_dir_fd=link_src_dfd, dst_dir_fd=q_dfd)
                            rchk_fd = -1
                            matched = False
                            try:
                                rchk_fd = os.open(rescue_name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=q_dfd)
                                matched = _fd_matches_orig(rchk_fd)
                            finally:
                                if rchk_fd >= 0:
                                    try:
                                        os.close(rchk_fd)
                                    except OSError:
                                        pass
                            if matched:
                                try:
                                    _fsync_dir_fd(q_dfd)
                                    return rescue_p, None
                                except OSError as dexc:
                                    return rescue_p, f"rescue link verified at {rescue_p} but directory flush failed: {dexc}"
                            # Raced with concurrent replacement between stat and link -> unlink wrong link & stream from open_fd!
                            try:
                                os.unlink(rescue_name, dir_fd=q_dfd)
                            except OSError:
                                pass
                    except OSError:
                        pass
                elif can_trust_ino and link_src_path is not None:
                    try:
                        pre_st = os.lstat(str(link_src_path))
                        if (
                            stat.S_ISREG(pre_st.st_mode)
                            and (int(pre_st.st_dev), int(pre_st.st_ino)) == orig_dev_ino
                            and int(pre_st.st_size) == expected_size
                        ):
                            os.link(str(link_src_path), str(rescue_p))
                            rchk_fd = -1
                            matched = False
                            try:
                                r_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                                if hasattr(os, "O_NOFOLLOW"):
                                    r_flags |= os.O_NOFOLLOW
                                rchk_fd = os.open(str(rescue_p), r_flags)
                                matched = _fd_matches_orig(rchk_fd)
                            finally:
                                if rchk_fd >= 0:
                                    try:
                                        os.close(rchk_fd)
                                    except OSError:
                                        pass
                            if matched:
                                try:
                                    from ..install.manager import _fsync_dir as _mgr_fsync_dir_inner
                                    _mgr_fsync_dir_inner(q_dir)
                                    return rescue_p, None
                                except OSError as dexc:
                                    return rescue_p, f"rescue link verified at {rescue_p} but directory flush failed: {dexc}"
                            try:
                                rescue_p.unlink()
                            except OSError:
                                pass
                    except OSError:
                        pass

                os.lseek(open_fd, 0, os.SEEK_SET)
                wflags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
                if hasattr(os, "O_NOFOLLOW"):
                    wflags |= os.O_NOFOLLOW
                if use_dir_fd and q_dfd >= 0:
                    rfd = os.open(rescue_name, wflags, 0o600, dir_fd=q_dfd)
                else:
                    rfd = os.open(str(rescue_p), wflags, 0o600)
                copied = 0
                file_synced = False
                try:
                    with os.fdopen(rfd, "wb", closefd=True) as rfh:
                        rfd = -1
                        while True:
                            buf = os.read(open_fd, 1024 * 1024)
                            if not buf:
                                break
                            rfh.write(buf)
                            copied += len(buf)
                        rfh.flush()
                        os.fsync(rfh.fileno())
                    if copied != expected_size:
                        raise OSError(f"rescued file size mismatch ({copied} != {expected_size})")
                    # Complete original bytes are now file-synced on disk -> NEVER delete even if dir flush fails!
                    file_synced = True
                finally:
                    if rfd >= 0:
                        try:
                            os.close(rfd)
                        except OSError:
                            pass
                    if not file_synced:
                        try:
                            if use_dir_fd and q_dfd >= 0:
                                os.unlink(rescue_name, dir_fd=q_dfd)
                            elif rescue_p.exists() or rescue_p.is_symlink():
                                rescue_p.unlink()
                        except OSError:
                            pass
                try:
                    if use_dir_fd and q_dfd >= 0:
                        _fsync_dir_fd(q_dfd)
                    else:
                        from ..install.manager import _fsync_dir as _mgr_fsync_dir_inner
                        _mgr_fsync_dir_inner(q_dir)
                except OSError as dexc:
                    return rescue_p, f"rescue file synced at {rescue_p} but directory flush failed: {dexc}"
                return rescue_p, None

            def _confirm_parent_and_dest_dir_fd(
                orig_root_p: Path,
                orig_root_ident: tuple[int, int],
                orig_rel_parts_t: tuple[str, ...],
                expected_parent_ident: tuple[int, int],
                dest_fd: int,
                expected_dest_dev_ino: tuple[int, int],
                expected_size: int,
                expected_mtime_ns: int,
                min_nlink: int,
            ) -> None:
                """Re-traverse original root + parent dir and verify live pathname + open fd match identically (A02)."""
                if _is_reparse_or_symlink(orig_root_p):
                    raise OSError("original root became symlink during restore verification")
                root_now = orig_root_p.lstat()
                if (int(root_now.st_dev), int(root_now.st_ino)) != orig_root_ident:
                    raise OSError("original root directory changed identity during restore verification")
                fresh_parent_dfd = _open_verified_parent_dir_fd(orig_root_p, orig_rel_parts_t[:-1])
                if fresh_parent_dfd is None:
                    raise OSError("original parent directory unavailable or renamed during restore verification")
                try:
                    fp_st = os.fstat(fresh_parent_dfd)
                    if (int(fp_st.st_dev), int(fp_st.st_ino)) != expected_parent_ident:
                        raise OSError("original parent directory was renamed or replaced during restore verification")
                    fd_st = os.fstat(dest_fd)
                    if (
                        not stat.S_ISREG(fd_st.st_mode)
                        or (int(fd_st.st_dev), int(fd_st.st_ino)) != expected_dest_dev_ino
                        or int(fd_st.st_size) != expected_size
                        or int(fd_st.st_mtime_ns) != expected_mtime_ns
                        or int(fd_st.st_nlink) < min_nlink
                    ):
                        raise OSError("restored destination handle state changed before/during quarantine retirement")
                    live_st = os.stat(orig_rel_parts_t[-1], dir_fd=fresh_parent_dfd, follow_symlinks=False)
                    if (
                        not stat.S_ISREG(live_st.st_mode)
                        or (int(live_st.st_dev), int(live_st.st_ino), int(live_st.st_size), int(live_st.st_mtime_ns))
                        != (int(fd_st.st_dev), int(fd_st.st_ino), int(fd_st.st_size), int(fd_st.st_mtime_ns))
                    ):
                        raise OSError("restored live destination name changed or unlinked")
                finally:
                    os.close(fresh_parent_dfd)

            def _confirm_parent_and_dest_path(
                orig_root_p: Path,
                orig_root_ident: tuple[int, int],
                orig_rel_parts_t: tuple[str, ...],
                orig_p_val: Path,
                expected_parent_ident: tuple[int, int],
                dest_fd: int,
                expected_dest_dev_ino: tuple[int, int],
                expected_size: int,
                expected_mtime_ns: int,
                min_nlink: int,
            ) -> None:
                """Non-dir_fd verification of original root, parent chain, live pathname, and pinned open fd (A02)."""
                if _is_reparse_or_symlink(orig_root_p):
                    raise OSError("original root became symlink during restore verification")
                root_now = orig_root_p.lstat()
                if (int(root_now.st_dev), int(root_now.st_ino)) != orig_root_ident:
                    raise OSError("original root directory changed identity during restore verification")
                cur_seg = orig_root_p
                for seg in orig_rel_parts_t[:-1]:
                    cur_seg = cur_seg / seg
                    if _is_reparse_or_symlink(cur_seg) or not cur_seg.is_dir():
                        raise OSError("original parent directory unavailable or unsafe during restore verification")
                par_st = cur_seg.lstat()
                if (int(par_st.st_dev), int(par_st.st_ino)) != expected_parent_ident:
                    raise OSError("original parent directory was renamed or replaced during restore verification")
                if _is_reparse_or_symlink(orig_p_val):
                    raise OSError("restored live destination became symlink")
                fd_st = os.fstat(dest_fd)
                if (
                    not stat.S_ISREG(fd_st.st_mode)
                    or (int(fd_st.st_dev), int(fd_st.st_ino)) != expected_dest_dev_ino
                    or int(fd_st.st_size) != expected_size
                    or int(fd_st.st_mtime_ns) != expected_mtime_ns
                    or int(fd_st.st_nlink) < min_nlink
                ):
                    raise OSError("restored destination handle state changed before/during quarantine retirement")
                live_st = os.lstat(str(orig_p_val))
                if (
                    not stat.S_ISREG(live_st.st_mode)
                    or (int(live_st.st_dev), int(live_st.st_ino), int(live_st.st_size), int(live_st.st_mtime_ns))
                    != (int(fd_st.st_dev), int(fd_st.st_ino), int(fd_st.st_size), int(fd_st.st_mtime_ns))
                ):
                    raise OSError("restored live destination name changed or unlinked")

            def _restore_all() -> tuple[bool, list[dict[str, Any]], list[str], list[dict[str, str]], list[dict[str, Any]]]:
                """Non-overwriting checked restore via private sibling temp file, atomic no-replace publish,
                quarantine verification BEFORE final parent+destination re-confirmation, pinned destination handle
                kept open with a verified private copy alive THROUGH the very last fallible flush and destination
                verification on ALL FOUR routes, separating post-certification best-effort cleanup and reporting
                any surviving private copy path (A02)."""
                import errno as _errno
                from ..install.manager import _fsync_dir as _mgr_fsync_dir

                all_restored = True
                unresolved: list[dict[str, Any]] = []
                recovery_files: list[str] = []
                recovery_write_errors: list[dict[str, str]] = []
                restore_cleanup_pending: list[dict[str, Any]] = []
                chunk_size = 4 * 1024 * 1024
                for orig_p, orig_root, orig_rel_parts, q_dir, q_name, _sz, expected_ident in reversed(moved):
                    q_p = q_dir / q_name
                    q_dfd = quarantines.get(expected_ident[0], (q_dir, -1))[1]
                    if not q_p.exists():
                        all_restored = False
                        preserve_q_dirs.add(q_dir)
                        d_exists = orig_p.exists() or _is_reparse_or_symlink(orig_p)
                        dest_matches = False
                        dest_role = "absent"
                        if d_exists and not _is_reparse_or_symlink(orig_p) and orig_p.is_file():
                            try:
                                dst_st = orig_p.lstat()
                                dest_matches = (
                                    int(dst_st.st_dev),
                                    int(dst_st.st_ino),
                                    int(dst_st.st_size),
                                    int(dst_st.st_mtime_ns),
                                ) == expected_ident
                                dest_role = "restored_copy" if dest_matches else "uncertain"
                            except OSError:
                                dest_role = "uncertain"
                        elif d_exists:
                            dest_role = "uncertain"
                        unresolved.append(
                            {
                                "original": str(orig_p),
                                "quarantine": str(q_p),
                                "quarantine_exists": False,
                                "destination_exists": d_exists,
                                "destination_matches_expected_identity": dest_matches,
                                "destination_role": dest_role,
                                "surviving_paths": ([str(orig_p)] if d_exists else []),
                                "reason": "missing_quarantine_entry",
                            }
                        )
                        continue

                    published_ours = False
                    failed_final_check = False
                    eexist_conflict = False
                    published_dev_ino: tuple[int, int] | None = None
                    expected_stream_sha: str | None = None
                    rescued_path: Path | None = None
                    surviving_private_path: Path | None = None
                    restore_certified = False
                    rescue_attempted = False
                    rescue_succeeded = False
                    rescue_error: str | None = None
                    try:
                        if _is_reparse_or_symlink(orig_root) or not orig_root.is_dir():
                            raise OSError("original root directory unavailable or unsafe")
                        orig_root_st0 = orig_root.lstat()
                        orig_root_ident = (int(orig_root_st0.st_dev), int(orig_root_st0.st_ino))

                        if use_dir_fd and q_dfd >= 0:
                            dst_dfd = _open_verified_parent_dir_fd(orig_root, orig_rel_parts[:-1])
                            if dst_dfd is None:
                                raise OSError("original parent directory unavailable or unsafe")
                            dst_par_st0 = os.fstat(dst_dfd)
                            orig_parent_ident = (int(dst_par_st0.st_dev), int(dst_par_st0.st_ino))
                            tmp_name: str | None = None
                            try:
                                # Route 1: Atomic non-overwriting hard-link FIRST.
                                linked_dfd = False
                                try:
                                    os.link(q_name, orig_rel_parts[-1], src_dir_fd=q_dfd, dst_dir_fd=dst_dfd)
                                    linked_dfd = True
                                except OSError as link_exc:
                                    if getattr(link_exc, "errno", None) == _errno.EEXIST:
                                        eexist_conflict = True
                                        raise
                                if linked_dfd:
                                    published_ours = True
                                    published_dev_ino = (expected_ident[0], expected_ident[1])
                                    rst_fd = -1
                                    keep_name: str | None = None
                                    keep_preserved = False
                                    try:
                                        try:
                                            rst_fd = os.open(orig_rel_parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dst_dfd)
                                            rst = os.fstat(rst_fd)
                                            if (
                                                not stat.S_ISREG(rst.st_mode)
                                                or (int(rst.st_dev), int(rst.st_ino), int(rst.st_size), int(rst.st_mtime_ns)) != expected_ident
                                            ):
                                                raise OSError("restored hard-link identity mismatch")
                                            # A02: Sync parent, verify quarantine source FIRST, create a zero-copy private
                                            # hard-link in q_dir BEFORE retiring q_name, then confirm original parent +
                                            # destination identity as the FINAL pre-unlink step!
                                            _fsync_dir_fd(dst_dfd)
                                            if not _verify_quarantined_handle(q_dir, q_dfd, q_name, expected_ident):
                                                raise OSError("quarantined source identity mismatch before final check")
                                            cand_keep = f".maya-keep-{secrets.token_hex(6)}"
                                            os.link(q_name, cand_keep, src_dir_fd=q_dfd, dst_dir_fd=q_dfd)
                                            keep_name = cand_keep
                                            _fsync_dir_fd(q_dfd)
                                            _confirm_parent_and_dest_dir_fd(
                                                orig_root,
                                                orig_root_ident,
                                                orig_rel_parts,
                                                orig_parent_ident,
                                                rst_fd,
                                                published_dev_ino,
                                                expected_ident[2],
                                                expected_ident[3],
                                                min_nlink=3,
                                            )
                                        except OSError:
                                            failed_final_check = True
                                            raise
                                        # Phase 1 (FINAL fallible flush & destination check while verified private keep_name
                                        # stays alive and synced on disk, 0 extra bytes, immune to ENOSPC!):
                                        try:
                                            os.unlink(q_name, dir_fd=q_dfd)
                                            _fsync_dir_fd(q_dfd)
                                            _fsync_dir_fd(dst_dfd)
                                            _confirm_parent_and_dest_dir_fd(
                                                orig_root,
                                                orig_root_ident,
                                                orig_rel_parts,
                                                orig_parent_ident,
                                                rst_fd,
                                                published_dev_ino,
                                                expected_ident[2],
                                                expected_ident[3],
                                                min_nlink=2,
                                            )
                                        except OSError:
                                            failed_final_check = True
                                            rescue_attempted = True
                                            if keep_name is not None and (q_dir / keep_name).exists():
                                                rescue_nm = f"{q_name}.rescued-{secrets.token_hex(4)}"
                                                try:
                                                    os.rename(keep_name, rescue_nm, src_dir_fd=q_dfd, dst_dir_fd=q_dfd)
                                                    rescued_path = q_dir / rescue_nm
                                                    keep_name = None
                                                    keep_preserved = True
                                                    rescue_succeeded = True
                                                    try:
                                                        _fsync_dir_fd(q_dfd)
                                                    except OSError:
                                                        pass
                                                except OSError:
                                                    rescued_path = q_dir / keep_name
                                                    keep_preserved = True
                                                    rescue_succeeded = True
                                            else:
                                                link_dfd = dst_dfd if (orig_p.exists() and not _is_reparse_or_symlink(orig_p)) else -1
                                                try:
                                                    rescued_path, r_dir_err = _rescue_from_open_fd(
                                                        rst_fd,
                                                        q_dir,
                                                        q_name,
                                                        q_dfd,
                                                        expected_ident[2],
                                                        link_src_dfd=link_dfd,
                                                        link_src_name=(orig_rel_parts[-1] if link_dfd >= 0 else None),
                                                    )
                                                    if r_dir_err is None:
                                                        rescue_succeeded = True
                                                    else:
                                                        rescue_error = r_dir_err
                                                except OSError as rexc:
                                                    rescue_error = str(rexc)
                                            raise
                                        # Restore is now DEFINITIVELY CERTIFIED SUCCEEDED!
                                        # Phase 2: Separate post-certification best-effort cleanup of keep_name ONLY
                                        # (no fallible restore check after unlinking the last private name, A02).
                                        restore_certified = True
                                        if keep_name is not None:
                                            try:
                                                os.unlink(keep_name, dir_fd=q_dfd)
                                                keep_name = None
                                                try:
                                                    _fsync_dir_fd(q_dfd)
                                                except OSError:
                                                    pass
                                            except OSError as cexc:
                                                keep_preserved = True
                                                preserve_q_dirs.add(q_dir)
                                                restore_cleanup_pending.append(
                                                    {
                                                        "original": str(orig_p),
                                                        "surviving_path": str(q_dir / keep_name),
                                                        "error": str(cexc),
                                                    }
                                                )
                                    finally:
                                        if keep_name is not None and not keep_preserved:
                                            if restore_certified or q_p.exists():
                                                try:
                                                    os.unlink(keep_name, dir_fd=q_dfd)
                                                    keep_name = None
                                                except OSError:
                                                    surviving_private_path = q_dir / keep_name
                                                    preserve_q_dirs.add(q_dir)
                                            else:
                                                surviving_private_path = q_dir / keep_name
                                                preserve_q_dirs.add(q_dir)
                                        if rst_fd >= 0:
                                            os.close(rst_fd)
                                else:
                                    # Route 2 (A02): Stream + checksum-verify PRIVATE sibling temp file,
                                    # publish atomically WITHOUT replacement, confirm published identity + final read + parent fsync,
                                    # verify quarantine source BEFORE final parent+destination check, keep pub_fd open across unlink!
                                    src_fd = os.open(q_name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=q_dfd)
                                    tmp_fd = -1
                                    tmp_dev_ino: tuple[int, int] | None = None
                                    try:
                                        src_st = os.fstat(src_fd)
                                        if not stat.S_ISREG(src_st.st_mode) or (
                                            int(src_st.st_dev),
                                            int(src_st.st_ino),
                                            int(src_st.st_size),
                                            int(src_st.st_mtime_ns),
                                        ) != expected_ident:
                                            raise OSError("quarantined source identity mismatch before copy restore")
                                        cand_tmp = f".maya-restore-{secrets.token_hex(8)}.tmp"
                                        tmp_fd = os.open(
                                            cand_tmp,
                                            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                            0o600,
                                            dir_fd=dst_dfd,
                                        )
                                        tmp_name = cand_tmp
                                        t_st = os.fstat(tmp_fd)
                                        tmp_dev_ino = (int(t_st.st_dev), int(t_st.st_ino))
                                        src_hasher = hashlib.sha256()
                                        bytes_copied = 0
                                        with os.fdopen(src_fd, "rb", closefd=True) as sfh:
                                            src_fd = -1
                                            with os.fdopen(tmp_fd, "wb", closefd=True) as dfh:
                                                tmp_fd = -1
                                                while True:
                                                    chunk = sfh.read(chunk_size)
                                                    if not chunk:
                                                        break
                                                    src_hasher.update(chunk)
                                                    dfh.write(chunk)
                                                    bytes_copied += len(chunk)
                                                dfh.flush()
                                                os.fsync(dfh.fileno())
                                            src_end_st = os.fstat(sfh.fileno())
                                            if (
                                                not stat.S_ISREG(src_end_st.st_mode)
                                                or bytes_copied != expected_ident[2]
                                                or (
                                                    int(src_end_st.st_dev),
                                                    int(src_end_st.st_ino),
                                                    int(src_end_st.st_size),
                                                    int(src_end_st.st_mtime_ns),
                                                ) != expected_ident
                                            ):
                                                raise OSError("quarantined source identity changed during streaming restore")
                                        expected_stream_sha = src_hasher.hexdigest()
                                    finally:
                                        if src_fd >= 0:
                                            try:
                                                os.close(src_fd)
                                            except OSError:
                                                pass
                                        if tmp_fd >= 0:
                                            try:
                                                os.close(tmp_fd)
                                            except OSError:
                                                pass

                                    # Verify checksum of private sibling temp file BEFORE publishing!
                                    assert tmp_name is not None and tmp_dev_ino is not None and expected_stream_sha is not None
                                    tv_fd = os.open(tmp_name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dst_dfd)
                                    try:
                                        tv_st = os.fstat(tv_fd)
                                        if not stat.S_ISREG(tv_st.st_mode) or (int(tv_st.st_dev), int(tv_st.st_ino)) != tmp_dev_ino:
                                            raise OSError("private restore temp file changed identity before verification")
                                        tv_hasher = hashlib.sha256()
                                        with os.fdopen(tv_fd, "rb", closefd=False) as tfh:
                                            while True:
                                                vchunk = tfh.read(chunk_size)
                                                if not vchunk:
                                                    break
                                                tv_hasher.update(vchunk)
                                        if tv_hasher.hexdigest() != expected_stream_sha:
                                            raise OSError("private restore temp file checksum mismatch")
                                        tv_end_st = os.fstat(tv_fd)
                                        tv_live_st = os.stat(tmp_name, dir_fd=dst_dfd, follow_symlinks=False)
                                        if (
                                            not stat.S_ISREG(tv_live_st.st_mode)
                                            or (int(tv_live_st.st_dev), int(tv_live_st.st_ino)) != (int(tv_end_st.st_dev), int(tv_end_st.st_ino))
                                            or (int(tv_end_st.st_dev), int(tv_end_st.st_ino)) != tmp_dev_ino
                                            or int(tv_end_st.st_size) != expected_ident[2]
                                        ):
                                            raise OSError("private restore temp file changed identity during verification")
                                    finally:
                                        os.close(tv_fd)

                                    # Publish atomically WITHOUT replacement via os.link(tmp -> orig) (or Linux renameat2 RENAME_NOREPLACE)!
                                    linked_tmp_pub = False
                                    try:
                                        os.link(tmp_name, orig_rel_parts[-1], src_dir_fd=dst_dfd, dst_dir_fd=dst_dfd)
                                        linked_tmp_pub = True
                                    except OSError as pub_exc:
                                        pub_err = getattr(pub_exc, "errno", None)
                                        if pub_err == _errno.EEXIST:
                                            eexist_conflict = True
                                            raise
                                        if sys.platform.startswith("linux") and pub_err in (
                                            _errno.EXDEV,
                                            _errno.EPERM,
                                            getattr(_errno, "ENOTSUP", _errno.EOPNOTSUPP),
                                            _errno.EOPNOTSUPP,
                                            _errno.ENOSYS,
                                        ):
                                            try:
                                                _renameat2_noreplace(dst_dfd, tmp_name, dst_dfd, orig_rel_parts[-1])
                                            except FileExistsError:
                                                eexist_conflict = True
                                                raise
                                        else:
                                            raise
                                    published_ours = True
                                    published_dev_ino = tmp_dev_ino
                                    # A02: Keep tmp_name (when hard-linked to orig_p) linked through the initial
                                    # published-file checksum and destination check; retire it while q_name is still
                                    # alive in quarantine, then keep keep_q_name (or q_name on no-link fallback) alive
                                    # in quarantine through the final flush and certification.
                                    if not linked_tmp_pub:
                                        tmp_name = None

                                    # A02: Keep pub_fd OPEN across final checksum read, parent fsync, quarantine verification,
                                    # FINAL pre-unlink parent+destination check, quarantine unlink + flush, AND post-unlink check!
                                    pub_fd = -1
                                    try:
                                        try:
                                            pub_fd = os.open(orig_rel_parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dst_dfd)
                                            pub_st = os.fstat(pub_fd)
                                            if (
                                                not stat.S_ISREG(pub_st.st_mode)
                                                or (int(pub_st.st_dev), int(pub_st.st_ino)) != published_dev_ino
                                                or int(pub_st.st_size) != expected_ident[2]
                                            ):
                                                raise OSError("published restored file identity mismatch after link")
                                            pub_hasher = hashlib.sha256()
                                            bytes_verified = 0
                                            with os.fdopen(pub_fd, "rb", closefd=False) as pfh:
                                                while True:
                                                    pchunk = pfh.read(chunk_size)
                                                    if not pchunk:
                                                        break
                                                    pub_hasher.update(pchunk)
                                                    bytes_verified += len(pchunk)
                                            if bytes_verified != expected_ident[2] or pub_hasher.hexdigest() != expected_stream_sha:
                                                raise OSError("published restored file checksum mismatch")
                                            _fsync_dir_fd(dst_dfd)
                                            if not _verify_quarantined_handle(q_dir, q_dfd, q_name, expected_ident):
                                                raise OSError("quarantined source identity mismatch before final check")
                                            _confirm_parent_and_dest_dir_fd(
                                                orig_root,
                                                orig_root_ident,
                                                orig_rel_parts,
                                                orig_parent_ident,
                                                pub_fd,
                                                published_dev_ino,
                                                expected_ident[2],
                                                int(pub_st.st_mtime_ns),
                                                min_nlink=(2 if linked_tmp_pub else 1),
                                            )
                                        except OSError:
                                            failed_final_check = True
                                            raise
                                        # A02: Retire private tmp_name FIRST while verified q_name is STILL ALIVE in q_dir!
                                        # That way dst_dfd final flush and destination verification ALWAYS run while q_name survives untouched!
                                        if linked_tmp_pub and tmp_name is not None:
                                            try:
                                                os.unlink(tmp_name, dir_fd=dst_dfd)
                                                tmp_name = None
                                                _fsync_dir_fd(dst_dfd)
                                                if not _verify_quarantined_handle(q_dir, q_dfd, q_name, expected_ident):
                                                    raise OSError("quarantined source identity mismatch after temp retirement")
                                                _confirm_parent_and_dest_dir_fd(
                                                    orig_root,
                                                    orig_root_ident,
                                                    orig_rel_parts,
                                                    orig_parent_ident,
                                                    pub_fd,
                                                    published_dev_ino,
                                                    expected_ident[2],
                                                    int(pub_st.st_mtime_ns),
                                                    min_nlink=1,
                                                )
                                            except OSError:
                                                failed_final_check = True
                                                raise
                                        # Keep a verified private copy alive THROUGH the very last fallible flush and
                                        # destination verification (A02). Separate os.link from _fsync_dir_fd so a flush
                                        # error after link NEVER clears keep_q_name!
                                        keep_q_name: str | None = None
                                        keep_q_preserved = False
                                        try:
                                            cand_kq = f".maya-keep-{secrets.token_hex(6)}"
                                            try:
                                                os.link(q_name, cand_kq, src_dir_fd=q_dfd, dst_dir_fd=q_dfd)
                                                keep_q_name = cand_kq
                                            except OSError:
                                                keep_q_name = None

                                            if keep_q_name is not None:
                                                # Flush q_dfd AFTER recording keep_q_name (NEVER clear keep_q_name on flush failure!).
                                                try:
                                                    _fsync_dir_fd(q_dfd)
                                                except OSError:
                                                    failed_final_check = True
                                                    raise
                                                # Phase 1: Retire q_name + flush q_dfd + flush dst_dfd + FINAL confirm while keep_q_name is alive!
                                                try:
                                                    os.unlink(q_name, dir_fd=q_dfd)
                                                    _fsync_dir_fd(q_dfd)
                                                    _fsync_dir_fd(dst_dfd)
                                                    _confirm_parent_and_dest_dir_fd(
                                                        orig_root,
                                                        orig_root_ident,
                                                        orig_rel_parts,
                                                        orig_parent_ident,
                                                        pub_fd,
                                                        published_dev_ino,
                                                        expected_ident[2],
                                                        int(pub_st.st_mtime_ns),
                                                        min_nlink=1,
                                                    )
                                                except OSError:
                                                    failed_final_check = True
                                                    rescue_attempted = True
                                                    if keep_q_name is not None and (q_dir / keep_q_name).exists():
                                                        rescue_nm = f"{q_name}.rescued-{secrets.token_hex(4)}"
                                                        try:
                                                            os.rename(keep_q_name, rescue_nm, src_dir_fd=q_dfd, dst_dir_fd=q_dfd)
                                                            rescued_path = q_dir / rescue_nm
                                                            keep_q_name = None
                                                            keep_q_preserved = True
                                                            rescue_succeeded = True
                                                            try:
                                                                _fsync_dir_fd(q_dfd)
                                                            except OSError:
                                                                pass
                                                        except OSError:
                                                            rescued_path = q_dir / keep_q_name
                                                            keep_q_preserved = True
                                                            rescue_succeeded = True
                                                    else:
                                                        link_dfd = dst_dfd if (orig_p.exists() and not _is_reparse_or_symlink(orig_p)) else -1
                                                        try:
                                                            rescued_path, r_dir_err = _rescue_from_open_fd(
                                                                pub_fd,
                                                                q_dir,
                                                                q_name,
                                                                q_dfd,
                                                                expected_ident[2],
                                                                link_src_dfd=link_dfd,
                                                                link_src_name=(orig_rel_parts[-1] if link_dfd >= 0 else None),
                                                            )
                                                            if r_dir_err is None:
                                                                rescue_succeeded = True
                                                            else:
                                                                rescue_error = r_dir_err
                                                        except OSError as rexc:
                                                            rescue_error = str(rexc)
                                                    raise
                                                # Restore is now DEFINITIVELY CERTIFIED SUCCEEDED!
                                                # Phase 2: Separate post-certification best-effort cleanup of keep_q_name ONLY.
                                                restore_certified = True
                                                try:
                                                    os.unlink(keep_q_name, dir_fd=q_dfd)
                                                    keep_q_name = None
                                                    try:
                                                        _fsync_dir_fd(q_dfd)
                                                    except OSError:
                                                        pass
                                                except OSError as cexc:
                                                    keep_q_preserved = True
                                                    preserve_q_dirs.add(q_dir)
                                                    restore_cleanup_pending.append(
                                                        {
                                                            "original": str(orig_p),
                                                            "surviving_path": str(q_dir / keep_q_name),
                                                            "error": str(cexc),
                                                        }
                                                    )
                                            else:
                                                # Hard links in q_dir unavailable: keep q_name ITSELF alive through
                                                # the VERY LAST fallible flush and destination check!
                                                try:
                                                    _fsync_dir_fd(dst_dfd)
                                                    _confirm_parent_and_dest_dir_fd(
                                                        orig_root,
                                                        orig_root_ident,
                                                        orig_rel_parts,
                                                        orig_parent_ident,
                                                        pub_fd,
                                                        published_dev_ino,
                                                        expected_ident[2],
                                                        int(pub_st.st_mtime_ns),
                                                        min_nlink=1,
                                                    )
                                                except OSError:
                                                    failed_final_check = True
                                                    raise
                                                # Restore is now DEFINITIVELY CERTIFIED SUCCEEDED!
                                                restore_certified = True
                                                try:
                                                    os.unlink(q_name, dir_fd=q_dfd)
                                                    try:
                                                        _fsync_dir_fd(q_dfd)
                                                    except OSError:
                                                        pass
                                                except OSError as cexc:
                                                    preserve_q_dirs.add(q_dir)
                                                    restore_cleanup_pending.append(
                                                        {
                                                            "original": str(orig_p),
                                                            "surviving_path": str(q_p),
                                                            "error": str(cexc),
                                                        }
                                                    )
                                        finally:
                                            if keep_q_name is not None and not keep_q_preserved:
                                                if restore_certified or q_p.exists():
                                                    try:
                                                        os.unlink(keep_q_name, dir_fd=q_dfd)
                                                        keep_q_name = None
                                                    except OSError:
                                                        surviving_private_path = q_dir / keep_q_name
                                                        preserve_q_dirs.add(q_dir)
                                                else:
                                                    surviving_private_path = q_dir / keep_q_name
                                                    preserve_q_dirs.add(q_dir)
                                    finally:
                                        if pub_fd >= 0:
                                            os.close(pub_fd)
                            finally:
                                # A02: Clean up ONLY our private sibling temp file (NEVER unlink destination by name!).
                                if tmp_name is not None:
                                    try:
                                        os.unlink(tmp_name, dir_fd=dst_dfd)
                                    except OSError:
                                        pass
                                os.close(dst_dfd)
                        else:
                            if _is_reparse_or_symlink(orig_p.parent) or not orig_p.parent.is_dir():
                                raise OSError("original parent directory unavailable or unsafe")
                            par_st0 = orig_p.parent.lstat()
                            orig_parent_ident = (int(par_st0.st_dev), int(par_st0.st_ino))
                            if orig_p.exists() or _is_reparse_or_symlink(orig_p):
                                eexist_conflict = True
                                raise FileExistsError("destination already occupied")
                            linked = False
                            try:
                                os.link(q_p, orig_p)
                                linked = True
                            except OSError as link_exc:
                                if getattr(link_exc, "errno", None) == _errno.EEXIST:
                                    eexist_conflict = True
                                    raise
                            if linked:
                                published_ours = True
                                published_dev_ino = (expected_ident[0], expected_ident[1])
                                rst_fd = -1
                                keep_p: Path | None = None
                                keep_preserved = False
                                try:
                                    try:
                                        if os.name == "nt":
                                            rst_fd = _open_win_shared_read_handle(orig_p)
                                        else:
                                            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                                            if hasattr(os, "O_NOFOLLOW"):
                                                flags |= os.O_NOFOLLOW
                                            rst_fd = os.open(str(orig_p), flags)
                                        rst = os.fstat(rst_fd)
                                        if (
                                            not stat.S_ISREG(rst.st_mode)
                                            or (int(rst.st_dev), int(rst.st_ino), int(rst.st_size), int(rst.st_mtime_ns)) != expected_ident
                                        ):
                                            raise OSError("restored hard-link identity mismatch")
                                        # A02: Keep rst_fd OPEN and create a zero-copy private hard-link in q_dir BEFORE
                                        # retiring q_p so reconciliation never requires a full second copy when space is tight!
                                        _mgr_fsync_dir(orig_p.parent)
                                        if not _verify_quarantined_handle(q_dir, q_dfd, q_name, expected_ident):
                                            raise OSError("quarantined source identity mismatch before final check")
                                        cand_keep_p = q_dir / f".maya-keep-{secrets.token_hex(6)}"
                                        os.link(str(q_p), str(cand_keep_p))
                                        keep_p = cand_keep_p
                                        _mgr_fsync_dir(q_dir)
                                        _confirm_parent_and_dest_path(
                                            orig_root,
                                            orig_root_ident,
                                            orig_rel_parts,
                                            orig_p,
                                            orig_parent_ident,
                                            rst_fd,
                                            published_dev_ino,
                                            expected_ident[2],
                                            expected_ident[3],
                                            min_nlink=3,
                                        )
                                    except OSError:
                                        failed_final_check = True
                                        raise
                                    # Phase 1 (FINAL fallible flush & destination check while verified private keep_p
                                    # stays alive and synced on disk, 0 extra bytes, immune to ENOSPC!):
                                    try:
                                        q_p.unlink()
                                        _mgr_fsync_dir(q_dir)
                                        _mgr_fsync_dir(orig_p.parent)
                                        _confirm_parent_and_dest_path(
                                            orig_root,
                                            orig_root_ident,
                                            orig_rel_parts,
                                            orig_p,
                                            orig_parent_ident,
                                            rst_fd,
                                            published_dev_ino,
                                            expected_ident[2],
                                            expected_ident[3],
                                            min_nlink=2,
                                        )
                                    except OSError:
                                        failed_final_check = True
                                        rescue_attempted = True
                                        if keep_p is not None and keep_p.exists():
                                            rescue_dst = q_dir / f"{q_name}.rescued-{secrets.token_hex(4)}"
                                            try:
                                                os.rename(str(keep_p), str(rescue_dst))
                                                rescued_path = rescue_dst
                                                keep_p = None
                                                keep_preserved = True
                                                rescue_succeeded = True
                                                try:
                                                    _mgr_fsync_dir(q_dir)
                                                except OSError:
                                                    pass
                                            except OSError:
                                                rescued_path = keep_p
                                                keep_preserved = True
                                                rescue_succeeded = True
                                        else:
                                            link_src = orig_p if (orig_p.exists() and not _is_reparse_or_symlink(orig_p)) else None
                                            try:
                                                rescued_path, r_dir_err = _rescue_from_open_fd(
                                                    rst_fd, q_dir, q_name, q_dfd, expected_ident[2], link_src_path=link_src
                                                )
                                                if r_dir_err is None:
                                                    rescue_succeeded = True
                                                else:
                                                    rescue_error = r_dir_err
                                            except OSError as rexc:
                                                rescue_error = str(rexc)
                                        raise
                                    # Restore is now DEFINITIVELY CERTIFIED SUCCEEDED!
                                    # Phase 2: Separate post-certification best-effort cleanup of keep_p ONLY (A02).
                                    restore_certified = True
                                    if keep_p is not None:
                                        try:
                                            keep_p.unlink()
                                            keep_p = None
                                            try:
                                                _mgr_fsync_dir(q_dir)
                                            except OSError:
                                                pass
                                        except OSError as cexc:
                                            keep_preserved = True
                                            preserve_q_dirs.add(q_dir)
                                            restore_cleanup_pending.append(
                                                {
                                                    "original": str(orig_p),
                                                    "surviving_path": str(keep_p),
                                                    "error": str(cexc),
                                                }
                                            )
                                finally:
                                    if keep_p is not None and not keep_preserved:
                                        if restore_certified or q_p.exists():
                                            try:
                                                keep_p.unlink()
                                                keep_p = None
                                            except OSError:
                                                surviving_private_path = keep_p
                                                preserve_q_dirs.add(q_dir)
                                        else:
                                            surviving_private_path = keep_p
                                            preserve_q_dirs.add(q_dir)
                                    if rst_fd >= 0:
                                        os.close(rst_fd)
                            else:
                                # Route 2 non-dir_fd (A02): Private sibling temp file -> verify checksum -> atomic no-replace publish!
                                tmp_p = orig_p.parent / f".maya-restore-{secrets.token_hex(8)}.tmp"
                                tmp_created = False
                                tmp_dev_ino_p: tuple[int, int] | None = None
                                src_flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
                                if hasattr(os, "O_NOFOLLOW"):
                                    src_flags |= os.O_NOFOLLOW
                                src_fd = os.open(str(q_p), src_flags)
                                tmp_fd = -1
                                try:
                                    try:
                                        src_st = os.fstat(src_fd)
                                        if not stat.S_ISREG(src_st.st_mode) or (
                                            int(src_st.st_dev),
                                            int(src_st.st_ino),
                                            int(src_st.st_size),
                                            int(src_st.st_mtime_ns),
                                        ) != expected_ident:
                                            raise OSError("quarantined source identity mismatch before copy restore")
                                        tmp_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
                                        if hasattr(os, "O_NOFOLLOW"):
                                            tmp_flags |= os.O_NOFOLLOW
                                        tmp_fd = os.open(str(tmp_p), tmp_flags, 0o600)
                                        tmp_created = True
                                        t_st = os.fstat(tmp_fd)
                                        tmp_dev_ino_p = (int(t_st.st_dev), int(t_st.st_ino))
                                        src_hasher = hashlib.sha256()
                                        bytes_copied = 0
                                        with os.fdopen(src_fd, "rb", closefd=True) as sfh:
                                            src_fd = -1
                                            with os.fdopen(tmp_fd, "wb", closefd=True) as dfh:
                                                tmp_fd = -1
                                                while True:
                                                    chunk = sfh.read(chunk_size)
                                                    if not chunk:
                                                        break
                                                    src_hasher.update(chunk)
                                                    dfh.write(chunk)
                                                    bytes_copied += len(chunk)
                                                dfh.flush()
                                                os.fsync(dfh.fileno())
                                            src_end_st = os.fstat(sfh.fileno())
                                            if (
                                                not stat.S_ISREG(src_end_st.st_mode)
                                                or bytes_copied != expected_ident[2]
                                                or (
                                                    int(src_end_st.st_dev),
                                                    int(src_end_st.st_ino),
                                                    int(src_end_st.st_size),
                                                    int(src_end_st.st_mtime_ns),
                                                ) != expected_ident
                                            ):
                                                raise OSError("quarantined source identity changed during streaming restore")
                                        expected_stream_sha = src_hasher.hexdigest()
                                    finally:
                                        if src_fd >= 0:
                                            try:
                                                os.close(src_fd)
                                            except OSError:
                                                pass
                                        if tmp_fd >= 0:
                                            try:
                                                os.close(tmp_fd)
                                            except OSError:
                                                pass

                                    # Verify private sibling temp file identity & checksum via single pinned handle BEFORE publishing!
                                    tv_fd = os.open(str(tmp_p), src_flags)
                                    try:
                                        tv_st = os.fstat(tv_fd)
                                        if not stat.S_ISREG(tv_st.st_mode) or (int(tv_st.st_dev), int(tv_st.st_ino)) != tmp_dev_ino_p:
                                            raise OSError("private restore temp file verification identity mismatch")
                                        tv_hasher = hashlib.sha256()
                                        with os.fdopen(tv_fd, "rb", closefd=False) as tfh:
                                            while True:
                                                vchunk = tfh.read(chunk_size)
                                                if not vchunk:
                                                    break
                                                tv_hasher.update(vchunk)
                                        if tv_hasher.hexdigest() != expected_stream_sha:
                                            raise OSError("private restore temp file checksum mismatch")
                                        tv_end_st = os.fstat(tv_fd)
                                        tv_live_st = os.lstat(str(tmp_p))
                                        if (
                                            not stat.S_ISREG(tv_live_st.st_mode)
                                            or (int(tv_live_st.st_dev), int(tv_live_st.st_ino)) != (int(tv_end_st.st_dev), int(tv_end_st.st_ino))
                                            or (int(tv_end_st.st_dev), int(tv_end_st.st_ino)) != tmp_dev_ino_p
                                            or int(tv_end_st.st_size) != expected_ident[2]
                                        ):
                                            raise OSError("private restore temp file changed identity during verification")
                                    finally:
                                        os.close(tv_fd)

                                    # Publish atomically WITHOUT replacement. Keep tmp_p linked (when linked_pub=True)
                                    # through the initial published-file checksum and destination check; retire it while
                                    # q_p is still alive in quarantine, then keep keep_qp (or q_p on no-link fallback)
                                    # alive in quarantine through the final flush and certification (A02).
                                    linked_pub = False
                                    try:
                                        os.link(str(tmp_p), str(orig_p))
                                        linked_pub = True
                                    except OSError as pub_exc:
                                        if getattr(pub_exc, "errno", None) == _errno.EEXIST:
                                            eexist_conflict = True
                                            raise
                                    if not linked_pub:
                                        try:
                                            _move_file_no_replace_fallback(tmp_p, orig_p)
                                        except FileExistsError:
                                            eexist_conflict = True
                                            raise
                                        tmp_created = False

                                    published_ours = True
                                    published_dev_ino = tmp_dev_ino_p

                                    # A02: Keep pub_fd OPEN across final checksum read, parent fsync, quarantine verification,
                                    # FINAL pre-unlink parent+destination check, quarantine unlink + flush, AND post-unlink check!
                                    pub_fd = -1
                                    try:
                                        try:
                                            pub_fd = _open_win_shared_read_handle(orig_p) if os.name == "nt" else os.open(str(orig_p), src_flags)
                                            pub_st = os.fstat(pub_fd)
                                            if (
                                                not stat.S_ISREG(pub_st.st_mode)
                                                or (int(pub_st.st_dev), int(pub_st.st_ino)) != published_dev_ino
                                                or int(pub_st.st_size) != expected_ident[2]
                                            ):
                                                raise OSError("published restored file identity mismatch")
                                            pub_hasher = hashlib.sha256()
                                            bytes_verified = 0
                                            with os.fdopen(pub_fd, "rb", closefd=False) as pfh:
                                                while True:
                                                    pchunk = pfh.read(chunk_size)
                                                    if not pchunk:
                                                        break
                                                    pub_hasher.update(pchunk)
                                                    bytes_verified += len(pchunk)
                                            if bytes_verified != expected_ident[2] or pub_hasher.hexdigest() != expected_stream_sha:
                                                raise OSError("published restored file checksum mismatch")
                                            _mgr_fsync_dir(orig_p.parent)
                                            if not _verify_quarantined_handle(q_dir, q_dfd, q_name, expected_ident):
                                                raise OSError("quarantined source identity mismatch before final check")
                                            _confirm_parent_and_dest_path(
                                                orig_root,
                                                orig_root_ident,
                                                orig_rel_parts,
                                                orig_p,
                                                orig_parent_ident,
                                                pub_fd,
                                                published_dev_ino,
                                                expected_ident[2],
                                                int(pub_st.st_mtime_ns),
                                                min_nlink=(2 if linked_pub else 1),
                                            )
                                        except OSError:
                                            failed_final_check = True
                                            raise
                                        # A02: Retire private tmp_p FIRST while verified q_p is STILL ALIVE in q_dir!
                                        if linked_pub and tmp_created:
                                            try:
                                                tmp_p.unlink()
                                                tmp_created = False
                                                _mgr_fsync_dir(orig_p.parent)
                                                if not _verify_quarantined_handle(q_dir, q_dfd, q_name, expected_ident):
                                                    raise OSError("quarantined source identity mismatch after temp retirement")
                                                _confirm_parent_and_dest_path(
                                                    orig_root,
                                                    orig_root_ident,
                                                    orig_rel_parts,
                                                    orig_p,
                                                    orig_parent_ident,
                                                    pub_fd,
                                                    published_dev_ino,
                                                    expected_ident[2],
                                                    int(pub_st.st_mtime_ns),
                                                    min_nlink=1,
                                                )
                                            except OSError:
                                                failed_final_check = True
                                                raise
                                        # Keep a verified private copy alive THROUGH the very last fallible flush and
                                        # destination verification (A02). Separate os.link from _mgr_fsync_dir so a flush
                                        # error after link NEVER clears keep_qp!
                                        keep_qp: Path | None = None
                                        keep_qp_preserved = False
                                        try:
                                            cand_kqp = q_dir / f".maya-keep-{secrets.token_hex(6)}"
                                            try:
                                                os.link(str(q_p), str(cand_kqp))
                                                keep_qp = cand_kqp
                                            except OSError:
                                                keep_qp = None

                                            if keep_qp is not None:
                                                # Flush q_dir AFTER recording keep_qp (NEVER clear keep_qp on flush failure!).
                                                try:
                                                    _mgr_fsync_dir(q_dir)
                                                except OSError:
                                                    failed_final_check = True
                                                    raise
                                                # Phase 1: Retire q_p + flush q_dir + flush dest parent + FINAL confirm while keep_qp is alive!
                                                try:
                                                    q_p.unlink()
                                                    _mgr_fsync_dir(q_dir)
                                                    _mgr_fsync_dir(orig_p.parent)
                                                    _confirm_parent_and_dest_path(
                                                        orig_root,
                                                        orig_root_ident,
                                                        orig_rel_parts,
                                                        orig_p,
                                                        orig_parent_ident,
                                                        pub_fd,
                                                        published_dev_ino,
                                                        expected_ident[2],
                                                        int(pub_st.st_mtime_ns),
                                                        min_nlink=1,
                                                    )
                                                except OSError:
                                                    failed_final_check = True
                                                    rescue_attempted = True
                                                    if keep_qp is not None and keep_qp.exists():
                                                        rescue_dst = q_dir / f"{q_name}.rescued-{secrets.token_hex(4)}"
                                                        try:
                                                            os.rename(str(keep_qp), str(rescue_dst))
                                                            rescued_path = rescue_dst
                                                            keep_qp = None
                                                            keep_qp_preserved = True
                                                            rescue_succeeded = True
                                                            try:
                                                                _mgr_fsync_dir(q_dir)
                                                            except OSError:
                                                                pass
                                                        except OSError:
                                                            rescued_path = keep_qp
                                                            keep_qp_preserved = True
                                                            rescue_succeeded = True
                                                    else:
                                                        link_src = orig_p if (orig_p.exists() and not _is_reparse_or_symlink(orig_p)) else None
                                                        try:
                                                            rescued_path, r_dir_err = _rescue_from_open_fd(
                                                                pub_fd, q_dir, q_name, q_dfd, expected_ident[2], link_src_path=link_src
                                                            )
                                                            if r_dir_err is None:
                                                                rescue_succeeded = True
                                                            else:
                                                                rescue_error = r_dir_err
                                                        except OSError as rexc:
                                                            rescue_error = str(rexc)
                                                    raise
                                                # Restore is now DEFINITIVELY CERTIFIED SUCCEEDED!
                                                # Phase 2: Separate post-certification best-effort cleanup of keep_qp ONLY.
                                                restore_certified = True
                                                try:
                                                    keep_qp.unlink()
                                                    keep_qp = None
                                                    try:
                                                        _mgr_fsync_dir(q_dir)
                                                    except OSError:
                                                        pass
                                                except OSError as cexc:
                                                    keep_qp_preserved = True
                                                    preserve_q_dirs.add(q_dir)
                                                    restore_cleanup_pending.append(
                                                        {
                                                            "original": str(orig_p),
                                                            "surviving_path": str(keep_qp),
                                                            "error": str(cexc),
                                                        }
                                                    )
                                            else:
                                                # Hard links in q_dir unavailable: keep q_p ITSELF alive through
                                                # the VERY LAST fallible flush and destination check!
                                                try:
                                                    _mgr_fsync_dir(orig_p.parent)
                                                    _confirm_parent_and_dest_path(
                                                        orig_root,
                                                        orig_root_ident,
                                                        orig_rel_parts,
                                                        orig_p,
                                                        orig_parent_ident,
                                                        pub_fd,
                                                        published_dev_ino,
                                                        expected_ident[2],
                                                        int(pub_st.st_mtime_ns),
                                                        min_nlink=1,
                                                    )
                                                except OSError:
                                                    failed_final_check = True
                                                    raise
                                                # Restore is now DEFINITIVELY CERTIFIED SUCCEEDED!
                                                restore_certified = True
                                                try:
                                                    q_p.unlink()
                                                    try:
                                                        _mgr_fsync_dir(q_dir)
                                                    except OSError:
                                                        pass
                                                except OSError as cexc:
                                                    preserve_q_dirs.add(q_dir)
                                                    restore_cleanup_pending.append(
                                                        {
                                                            "original": str(orig_p),
                                                            "surviving_path": str(q_p),
                                                            "error": str(cexc),
                                                        }
                                                    )
                                        finally:
                                            if keep_qp is not None and not keep_qp_preserved:
                                                if restore_certified or q_p.exists():
                                                    try:
                                                        keep_qp.unlink()
                                                        keep_qp = None
                                                    except OSError:
                                                        surviving_private_path = keep_qp
                                                        preserve_q_dirs.add(q_dir)
                                                else:
                                                    surviving_private_path = keep_qp
                                                    preserve_q_dirs.add(q_dir)
                                    finally:
                                        if pub_fd >= 0:
                                            os.close(pub_fd)
                                finally:
                                    # A02: Clean up ONLY our private sibling temp file (NEVER unlink orig_p by name!).
                                    if tmp_created and tmp_p.exists():
                                        try:
                                            tmp_p.unlink()
                                        except OSError:
                                            pass
                    except OSError as exc:
                        all_restored = False
                        preserve_q_dirs.add(q_dir)
                        q_exists = (
                            q_p.exists()
                            or (rescued_path is not None and rescued_path.exists())
                            or (surviving_private_path is not None and surviving_private_path.exists())
                        )
                        d_exists = orig_p.exists() or _is_reparse_or_symlink(orig_p)
                        dest_matches = False
                        if failed_final_check:
                            # A02: Failed final check -> preserve source/rescued copy and record uncertainty!
                            dest_role = "uncertain"
                        elif eexist_conflict and not published_ours:
                            dest_role = "preexisting_occupant" if d_exists else "absent"
                        elif not d_exists:
                            dest_role = "absent"
                        elif not _is_reparse_or_symlink(orig_p) and orig_p.is_file():
                            try:
                                dst_st = orig_p.lstat()
                                dst_dev_ino = (int(dst_st.st_dev), int(dst_st.st_ino))
                                if (
                                    dst_dev_ino[0],
                                    dst_dev_ino[1],
                                    int(dst_st.st_size),
                                    int(dst_st.st_mtime_ns),
                                ) == expected_ident:
                                    dest_matches = True
                                    dest_role = "restored_copy"
                                elif published_ours and published_dev_ino is not None and dst_dev_ino == published_dev_ino:
                                    if expected_stream_sha is not None and _stream_sha256_path(orig_p, chunk_bytes=chunk_size) == expected_stream_sha:
                                        dest_matches = True
                                        dest_role = "restored_copy"
                                    else:
                                        dest_role = "uncertain"
                                else:
                                    dest_role = "uncertain" if published_ours else "preexisting_occupant"
                            except OSError:
                                dest_role = "uncertain"
                        else:
                            dest_role = "uncertain" if published_ours else "preexisting_occupant"
                        surviving: list[str] = []
                        if q_p.exists():
                            surviving.append(str(q_p))
                        if rescued_path is not None and rescued_path.exists() and str(rescued_path) not in surviving:
                            surviving.append(str(rescued_path))
                        if surviving_private_path is not None and surviving_private_path.exists() and str(surviving_private_path) not in surviving:
                            surviving.append(str(surviving_private_path))
                        if d_exists and str(orig_p) not in surviving:
                            surviving.append(str(orig_p))
                        rep_q = (
                            rescued_path
                            if (rescued_path is not None and rescued_path.exists())
                            else (
                                surviving_private_path
                                if (surviving_private_path is not None and surviving_private_path.exists() and not q_p.exists())
                                else q_p
                            )
                        )
                        unres_item: dict[str, Any] = {
                            "original": str(orig_p),
                            "quarantine": str(rep_q),
                            "quarantine_exists": q_exists,
                            "destination_exists": d_exists,
                            "destination_matches_expected_identity": dest_matches,
                            "destination_role": dest_role,
                            "surviving_paths": surviving,
                            "rescue_attempted": rescue_attempted,
                            "rescue_succeeded": rescue_succeeded,
                            "reason": str(exc),
                        }
                        if rescue_error is not None:
                            unres_item["rescue_error"] = rescue_error
                        unresolved.append(unres_item)
                if not all_restored:
                    for q_dir in sorted(preserve_q_dirs, key=lambda p: str(p)):
                        rec_path = q_dir / "RECOVERY.json"
                        rec_doc: dict[str, Any] = {"status": "incomplete_restore", "unresolved": unresolved}
                        if restore_cleanup_pending:
                            rec_doc["restore_cleanup_pending"] = restore_cleanup_pending
                        try:
                            rec_path.write_text(
                                json.dumps(rec_doc, indent=2) + "\n",
                                encoding="utf-8",
                            )
                            recovery_files.append(str(rec_path))
                        except OSError as wexc:
                            recovery_write_errors.append({"path": str(rec_path), "error": str(wexc)})
                elif restore_cleanup_pending:
                    for q_dir in sorted(preserve_q_dirs, key=lambda p: str(p)):
                        cp_rec = q_dir / ".restore-cleanup-pending.json"
                        try:
                            cp_rec.write_text(
                                json.dumps(
                                    {"status": "restore_cleanup_pending", "pending": restore_cleanup_pending},
                                    indent=2,
                                )
                                + "\n",
                                encoding="utf-8",
                            )
                            recovery_files.append(str(cp_rec))
                        except OSError as wexc:
                            recovery_write_errors.append({"path": str(cp_rec), "error": str(wexc)})
                return all_restored, unresolved, recovery_files, recovery_write_errors, restore_cleanup_pending

            try:
                # 1. Quarantine config on its own filesystem; record move IMMEDIATELY BEFORE dir close or inspection (A02 / R3-01).
                q_cfg_dir, q_cfg_dfd = _get_quarantine(target.parent, cfg_ident[0])
                q_cfg_name = f"000-{target.name}"
                q_cfg = q_cfg_dir / q_cfg_name
                if use_dir_fd:
                    cfg_dfd = _open_verified_parent_dir_fd(target.parent, ())
                    if cfg_dfd is None:
                        raise ModelsControlError("configs_dir unsafe during deletion", status=403)
                    try:
                        st_now = os.lstat(target.name, dir_fd=cfg_dfd)
                        if not stat.S_ISREG(st_now.st_mode) or (int(st_now.st_dev), int(st_now.st_ino), int(st_now.st_size), int(st_now.st_mtime_ns)) != cfg_ident:
                            raise ModelsControlError("model config changed identity before deletion", status=409)
                        os.rename(target.name, q_cfg_name, src_dir_fd=cfg_dfd, dst_dir_fd=q_cfg_dfd)
                        # A02: Record move IMMEDIATELY BEFORE os.close(cfg_dfd) so even close error restores this file!
                        moved.append((target, target.parent, (target.name,), q_cfg_dir, q_cfg_name, int(st.st_size), cfg_ident))
                    finally:
                        os.close(cfg_dfd)
                else:
                    if _is_reparse_or_symlink(target.parent) or _is_reparse_or_symlink(target):
                        raise ModelsControlError("model config changed identity before deletion", status=409)
                    st_now = target.lstat()
                    if (int(st_now.st_dev), int(st_now.st_ino), int(st_now.st_size), int(st_now.st_mtime_ns)) != cfg_ident:
                        raise ModelsControlError("model config changed identity before deletion", status=409)
                    os.replace(target, q_cfg)
                    moved.append((target, target.parent, (target.name,), q_cfg_dir, q_cfg_name, int(st.st_size), cfg_ident))
                if not _verify_quarantined_handle(q_cfg_dir, q_cfg_dfd, q_cfg_name, cfg_ident):
                    raise ModelsControlError("quarantined model config identity mismatch", status=409)

                # 2. Quarantine every unshared weight file on its own filesystem (ZERO shutil.move fallback, A02 / R3-01).
                models_root = Path(self.server.config.models_dir).resolve() if self.server.config.models_dir else None
                for idx, (wt, w_ident) in enumerate(weight_targets, start=1):
                    if models_root is None:
                        raise ModelsControlError("models_dir missing", status=403)
                    rel_parts = wt.relative_to(models_root).parts
                    q_w_dir, q_w_dfd = _get_quarantine(wt.parent, w_ident[0])
                    q_w_name = f"{idx:03d}-{wt.name}"
                    q_w = q_w_dir / q_w_name
                    if use_dir_fd:
                        w_dfd = _open_verified_parent_dir_fd(models_root, rel_parts[:-1])
                        if w_dfd is None:
                            raise ModelsControlError("weight parent unsafe during deletion", status=403)
                        try:
                            wst_now = os.lstat(rel_parts[-1], dir_fd=w_dfd)
                            if not stat.S_ISREG(wst_now.st_mode) or (int(wst_now.st_dev), int(wst_now.st_ino), int(wst_now.st_size), int(wst_now.st_mtime_ns)) != w_ident:
                                raise ModelsControlError("weight file changed identity before deletion", status=409)
                            os.rename(rel_parts[-1], q_w_name, src_dir_fd=w_dfd, dst_dir_fd=q_w_dfd)
                            # A02: Record move IMMEDIATELY BEFORE os.close(w_dfd)!
                            moved.append((wt, models_root, rel_parts, q_w_dir, q_w_name, w_ident[2], w_ident))
                        finally:
                            os.close(w_dfd)
                    else:
                        if _is_reparse_or_symlink(wt):
                            raise ModelsControlError("weight file changed identity before deletion", status=409)
                        wst_now = wt.lstat()
                        if (int(wst_now.st_dev), int(wst_now.st_ino), int(wst_now.st_size), int(wst_now.st_mtime_ns)) != w_ident:
                            raise ModelsControlError("weight file changed identity before deletion", status=409)
                        os.replace(wt, q_w)
                        moved.append((wt, models_root, rel_parts, q_w_dir, q_w_name, w_ident[2], w_ident))
                    if not _verify_quarantined_handle(q_w_dir, q_w_dfd, q_w_name, w_ident):
                        raise ModelsControlError("quarantined weight identity mismatch", status=409)

                # 3. All files are safely quarantined & identity-verified -> COMMIT deletion!
                # A33: Separate freed_bytes (successfully unlinked) from pending_cleanup_bytes & logical_removed_bytes!
                committed = True
                for idx, (orig_p, _orig_root, _rel_parts, q_dir, q_name, fsz, ident) in enumerate(moved):
                    completed_names.append(orig_p.name)
                    logical_removed_bytes += fsz
                    if idx > 0:
                        weights_actually_deleted = True
                    q_dfd = quarantines.get(ident[0], (q_dir, -1))[1]
                    try:
                        if use_dir_fd and q_dfd >= 0:
                            os.unlink(q_name, dir_fd=q_dfd)
                        else:
                            (q_dir / q_name).unlink()
                        freed_bytes += fsz
                    except OSError as exc:
                        pending_cleanup_bytes += fsz
                        preserve_q_dirs.add(q_dir)
                        cleanup_pending.append(
                            {
                                "file": orig_p.name,
                                "bytes": fsz,
                                "quarantine": str(q_dir / q_name),
                                "error": str(exc),
                            }
                        )

                if cleanup_pending:
                    for q_dir in sorted(preserve_q_dirs, key=lambda p: str(p)):
                        cp_path = q_dir / ".cleanup-pending.json"
                        try:
                            cp_path.write_text(
                                json.dumps({"status": "committed_cleanup_pending", "pending": cleanup_pending}, indent=2) + "\n",
                                encoding="utf-8",
                            )
                            cleanup_pending_files.append(str(cp_path))
                        except OSError as wexc:
                            cleanup_pending_write_errors.append({"path": str(cp_path), "error": str(wexc)})
            except ModelsControlError as exc:
                restored_ok, unresolved, rec_files, rec_errs, rest_cleanup_pending = _restore_all()
                if not restored_ok:
                    err_body: dict[str, Any] = {
                        "error": {
                            "message": f"{exc}; restore incomplete (check surviving_paths and recovery records)",
                            "type": "conflict" if exc.status == 409 else "forbidden",
                            "code": "incomplete_restore",
                        },
                        "unresolved": unresolved,
                        "recovery_files": rec_files,
                        "recovery_write_errors": rec_errs,
                    }
                    if rest_cleanup_pending:
                        err_body["restore_cleanup_pending"] = rest_cleanup_pending
                        err_body["surviving_cleanup_paths"] = [x["surviving_path"] for x in rest_cleanup_pending]
                    self._send_json(exc.status, err_body)
                elif rest_cleanup_pending:
                    self._send_json(
                        exc.status,
                        {
                            "error": {
                                "message": f"{exc}; original files restored (private cleanup leftover reported)",
                                "type": "conflict" if exc.status == 409 else "forbidden",
                                "code": "restore_cleanup_pending",
                            },
                            "restore_cleanup_pending": rest_cleanup_pending,
                            "surviving_cleanup_paths": [x["surviving_path"] for x in rest_cleanup_pending],
                            "recovery_files": rec_files,
                            "recovery_write_errors": rec_errs,
                        },
                    )
                else:
                    self._send_openai_error(exc.status, str(exc), "conflict" if exc.status == 409 else "forbidden")
                return
            except OSError:
                restored_ok, unresolved, rec_files, rec_errs, rest_cleanup_pending = _restore_all()
                if not restored_ok:
                    err_body_io: dict[str, Any] = {
                        "error": {
                            "message": "deletion failed and restore was incomplete (check surviving_paths and recovery records)",
                            "type": "server_error",
                            "code": "incomplete_restore",
                        },
                        "unresolved": unresolved,
                        "recovery_files": rec_files,
                        "recovery_write_errors": rec_errs,
                    }
                    if rest_cleanup_pending:
                        err_body_io["restore_cleanup_pending"] = rest_cleanup_pending
                        err_body_io["surviving_cleanup_paths"] = [x["surviving_path"] for x in rest_cleanup_pending]
                    self._send_json(500, err_body_io)
                elif rest_cleanup_pending:
                    self._send_json(
                        500,
                        {
                            "error": {
                                "message": "failed to delete model files; original files restored (private cleanup leftover reported)",
                                "type": "server_error",
                                "code": "restore_cleanup_pending",
                            },
                            "restore_cleanup_pending": rest_cleanup_pending,
                            "surviving_cleanup_paths": [x["surviving_path"] for x in rest_cleanup_pending],
                            "recovery_files": rec_files,
                            "recovery_write_errors": rec_errs,
                        },
                    )
                else:
                    self._send_openai_error(500, "failed to delete model files; original files restored", "server_error")
                return
            finally:
                for q_dir, q_dfd in list(quarantines.values()):
                    if q_dfd >= 0:
                        try:
                            os.close(q_dfd)
                        except OSError:
                            pass
                for q_dir, _q_dfd in list(quarantines.values()):
                    if q_dir not in preserve_q_dirs:
                        # Remove ONLY empty completed quarantine directories (never blind rmtree over preserved recovery files!).
                        try:
                            q_dir.rmdir()
                        except OSError:
                            pass

        resp_payload: dict[str, Any] = {
            "ok": True,
            "dry_run": False,
            "deleted": bool(completed_names),
            "committed": committed,
            "file": target.name,
            "delete_weights": weights_actually_deleted,
            "weights_deleted": weights_actually_deleted,
            "freed_bytes": freed_bytes,
            "pending_cleanup_bytes": pending_cleanup_bytes,
            "logical_removed_bytes": logical_removed_bytes,
            "files": completed_names,
            "cleanup_pending": len(cleanup_pending),
            "cleanup_pending_files": cleanup_pending_files,
            "cleanup_pending_write_errors": cleanup_pending_write_errors,
        }
        self._send_json(200, resp_payload)

    def _handle_api_models_leftovers_get(self) -> None:
        models_dir = Path(self.server.config.models_dir) if self.server.config.models_dir else None
        ctrl = self.server.models_controller
        lib_file = self._resolved_library_file()
        with self._shared_library_lock(lib_file), ctrl._lock:
            active_live = [str(self.server.supervisor.active_spec.model_path)] if self.server.supervisor.active_spec.model_path else []
            try:
                referenced = list(
                    ctrl.referenced_weight_paths(
                        extra_paths=active_live,
                        library_file=lib_file,
                        strict_readable=True,
                    )
                )
            except ModelsControlError as exc:
                self._send_openai_error(exc.status, str(exc), "conflict")
                return
            items = scan_leftover_files(models_dir, referenced)
            public_items: list[dict[str, Any]] = []
            with self.server._leftover_lock:
                self.server._leftover_registry.clear()
                for item in items:
                    lid = str(item["id"])
                    rel_path = str(item["rel_path"])
                    ident = item["identity"]
                    self.server._leftover_registry[lid] = (rel_path, ident)
                    public_items.append(
                        {
                            "id": lid,
                            "name": str(item["name"]),
                            "rel_path": rel_path,
                            "bytes": int(item["bytes"]),
                            "mtime": float(item.get("mtime", 0.0)),
                        }
                    )
        self._send_json(200, {"leftovers": public_items, "total_bytes": sum(i["bytes"] for i in public_items)})

    def _handle_api_models_leftovers_post(self) -> None:
        try:
            body = self._read_json_body()
        except UnsupportedMediaTypeError:
            raise
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        except ValueError:
            self._send_openai_error(400, "invalid JSON request body")
            return
        if "path" in body and body.get("path") is not None:
            self._send_openai_error(400, "raw client paths are not accepted; supply a server-issued leftover id")
            return
        lid = str(body.get("id") or "").strip()
        if not lid:
            self._send_openai_error(400, "'id' is required")
            return
        models_dir = Path(self.server.config.models_dir) if self.server.config.models_dir else None
        ctrl = self.server.models_controller
        lib_file = self._resolved_library_file()
        with self._shared_library_lock(lib_file), ctrl._lock:
            with self.server._leftover_lock:
                entry = self.server._leftover_registry.get(lid)
            if not entry:
                self._send_openai_error(404, "unknown or expired leftover id; refresh leftovers first", "not_found")
                return
            rel_path, expected_ident = entry
            active_live = [str(self.server.supervisor.active_spec.model_path)] if self.server.supervisor.active_spec.model_path else []
            try:
                referenced = list(
                    ctrl.referenced_weight_paths(
                        extra_paths=active_live,
                        library_file=lib_file,
                        strict_readable=True,
                    )
                )
                res = delete_leftover_file(
                    models_dir,
                    rel_path,
                    referenced_paths=referenced,
                    expected_identity=expected_ident,
                )
            except ModelsControlError as exc:
                self._send_openai_error(exc.status, str(exc), "conflict")
                return
            except FileNotFoundError:
                self._send_openai_error(404, "leftover file no longer exists", "not_found")
                return
            except ValueError as exc:
                self._send_openai_error(400, str(exc))
                return
            with self.server._leftover_lock:
                self.server._leftover_registry.pop(lid, None)
        self._send_json(200, res)

    def _handle_api_port_get(self) -> None:
        self._send_json(
            200,
            {
                "port": self.server.bound_port,
                "saved_port": self.server._port_override or self.server.bound_port,
                "host": self.server.config.host,
                "restarts": False,
                "saved": self.server._server_settings_path is not None,
            },
        )

    def _handle_api_port_post(self) -> None:
        try:
            body = self._read_json_body()
            port = _parse_int_field(body, "port", min_val=1, max_val=65535)
            if port is None:
                raise BadRequestError("'port' is required")
        except (ValueError, BadRequestError) as exc:
            self._send_openai_error(400, str(exc))
            return
        self.server._port_override = int(port)
        self.server._save_server_settings()
        self._send_json(
            200,
            {
                "ok": True,
                "port": int(port),
                "persisted": True,
                "restart_required": port != self.server.bound_port,
            },
        )

    def _handle_api_pull_status_get(self) -> None:
        self._send_json(200, self.server.pull_manager.status())

    def _handle_api_pull_post(self) -> None:
        try:
            body = self._read_json_body()
            model = str(body.get("model") or body.get("model_id") or body.get("name") or "").strip()
            variant = str(body.get("variant") or body.get("quant") or body.get("quant_id") or "").strip() or None
            state = self.server.pull_manager.start(
                model, variant, vision=body.get("vision", True), drafter=body.get("drafter"),
            )
        except registry.OutOfScopeModelError as exc:
            self._send_openai_error(400, str(exc))
            return
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return
        self._send_json(200, state)

    def _handle_api_pull_cancel_post(self) -> None:
        try:
            self._read_bodyless_action()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        self._send_json(200, self.server.pull_manager.cancel())

    def _handle_api_report_get(self) -> None:
        sup = self._safe_supervisor_public_status()
        report = build_sanitized_report(
            model_id=self.server.config.model_id,
            supervisor_status=sup,
            max_context=self.server.engine.max_context or self.server.effective_context_override() or 0,
            parallel=self.server.engine.parallel,
            prefill_peak_tps=self.server.savings_tracker.prefill_peak_tps,
            decode_peak_tps=self.server.savings_tracker.decode_peak_tps,
            nvme_temps=probe_nvme_temps(),
        )
        fmt = parse_qs(urlsplit(self.path).query).get("format")
        # Keep the original JSON contract for API clients without a format preference.
        if fmt == ["json"] or (not fmt and not self.headers.get("X-Maya-Requested-With")
                                and "text/plain" not in self.headers.get("Accept", "")):
            self._send_json(200, report)
            return
        from .. import __version__
        text = format_report(report, self.server.config.maya_version or __version__)
        self._send_bytes(200, text.encode("utf-8"), "text/plain; charset=utf-8", cache_control="no-store")

    def _handle_api_savings_get(self) -> None:
        self._send_json(200, self.server.savings_tracker.savings_snapshot())

    def _handle_api_savings_reset_post(self) -> None:
        try:
            self._read_bodyless_action()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        self._send_json(200, self.server.savings_tracker.reset_savings())

    def _handle_api_savings_prices_post(self) -> None:
        try:
            body = self._read_json_body()
            res = self.server.savings_tracker.update_prices(body)
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return
        except OSError:
            self._send_json(
                500,
                {
                    "error": {
                        "message": "failed to persist price overrides safely",
                        "type": "server_error",
                        "code": "persistence_error",
                    }
                },
            )
            return
        self._send_json(200, res)

    def _handle_api_usage_get(self) -> None:
        qs = parse_qs(urlsplit(self.path).query)
        period = (qs.get("period") or ["all"])[0]
        self._send_json(200, self.server.savings_tracker.usage_snapshot(period=period))

    def _handle_api_usage_reset_post(self) -> None:
        try:
            self._read_bodyless_action()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        periods = parse_qs(urlsplit(self.path).query, keep_blank_values=True).get("period", ["all"])
        try:
            if len(periods) != 1:
                raise ValueError("expected one period")
            result = self.server.savings_tracker.reset_usage(periods[0])
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return
        self._send_json(200, result)

    def _thinking_budget_max_level(self) -> int | None:
        mid = str(self.server.config.model_id or "").strip().lower()
        if mid in ("glm53", "glm-5.3", "glm-5.3-flash") or mid.startswith("glm"):
            return 32768
        return None

    def _handle_api_thinking_budget_get(self) -> None:
        max_lvl = self._thinking_budget_max_level()
        payload: dict[str, Any] = {
            "budget": int(self.server._thinking_budget_default or 0),
            "supported": True,
            "saved": self.server._server_settings_path is not None,
        }
        if max_lvl is not None:
            payload["max_level"] = max_lvl
        self._send_json(200, payload)

    def _handle_api_thinking_budget_post(self) -> None:
        try:
            body = self._read_json_body()
            raw = body.get("budget")
            if raw is None or raw == "":
                self.server._thinking_budget_default = None
            else:
                val = _parse_int_field(body, "budget", min_val=0)
                assert val is not None
                if val != 0 and not (256 <= val <= 1048576):
                    raise BadRequestError("'budget' must be 0 or between 256 and 1048576")
                self.server._thinking_budget_default = val
        except (ValueError, BadRequestError) as exc:
            self._send_openai_error(400, str(exc))
            return
        self.server._save_server_settings()
        max_lvl = self._thinking_budget_max_level()
        payload: dict[str, Any] = {
            "ok": True,
            "budget": int(self.server._thinking_budget_default or 0),
            "supported": True,
            "persisted": True,
            "saved": self.server._server_settings_path is not None,
        }
        if max_lvl is not None:
            payload["max_level"] = max_lvl
        self._send_json(200, payload)

    def _handle_api_update_get(self) -> None:
        self._send_json(200, dict(self.server._update_status))

    def _handle_api_update_post(self) -> None:
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return
        action = str(body.get("action") or "check").strip().lower()
        self._send_json(
            501,
            {
                "ok": False,
                "action": action,
                "supported": False,
                "error": {
                    "message": "Online update check and apply are disabled in the web UI; use `maya update` CLI to apply signed releases safely",
                    "type": "not_implemented",
                    "code": "unsupported",
                },
                "status": dict(self.server._update_status),
            },
        )

    def _handle_api_mcp_get(self) -> None:
        self._send_json(200, self.server.mcp_manager.status_snapshot())

    def _resolved_upgrade_notice_dir(self) -> Path | None:
        if self.server.config.settings_file is not None:
            return Path(self.server.config.settings_file).parent
        if self.server.config.configs_dir is not None:
            cd = Path(self.server.config.configs_dir)
            return cd.parent if cd.name == "models" else cd
        if self.server.config.data_dir is not None:
            return Path(self.server.config.data_dir) / "config"
        return None

    def _handle_api_upgrade_notice_get(self) -> None:
        from .. import legacy_upgrade

        app_ver = legacy_upgrade._current_app_version()
        srv_ver = str(self.server.config.maya_version or "").strip()
        eff_ver = app_ver if not legacy_upgrade.is_upgrade_notice_version_eligible(app_ver) else (srv_ver or app_ver)
        notice = legacy_upgrade.load_upgrade_notice(
            self._resolved_upgrade_notice_dir(),
            maya_version=eff_ver,
        )
        self._send_json(200, notice)

    def _handle_api_upgrade_notice_dismiss_post(self) -> None:
        from .. import legacy_upgrade
        from ..install.manager import InstallError

        try:
            self._read_bodyless_action()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        try:
            res = legacy_upgrade.dismiss_upgrade_notice(
                self._resolved_upgrade_notice_dir(),
                data_dir=self.server.config.data_dir,
            )
        except (InstallError, config_store.ConfigStoreError, OSError) as exc:
            self._send_openai_error(503, str(exc), "service_unavailable")
            return
        self._send_json(200, res)

    def _prepare_multimodal_prompt(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        snapshot: tuple[Any, Any, Any, Callable[..., str], str] | None = None,
        image_scope: str | None = None,
    ) -> tuple[list[int], list[tuple[int, int, int, bytes]], list[dict[str, Any]], int, bool]:
        """Unified prompt rendering, pre-allocation image budget enforcement, and exact per-image prompt positions (P1-03 / P1-S4)."""
        if snapshot is not None:
            _eng, tokenizer, _dialect, renderer, _mid = snapshot
            captured_info = getattr(snapshot, "engine_info", None)
            if not isinstance(captured_info, Mapping):
                captured_info = _capture_engine_info(_eng)
        else:
            _eng = self.server.engine
            tokenizer = self.server.tokenizer
            renderer = self.server._template_renderer
            _mid = self.server.config.model_id
            captured_info = _capture_engine_info(_eng)

        raw_tok_vocab = getattr(getattr(tokenizer, "_tok", None), "vocab_size", None)
        tok_vocab = raw_tok_vocab if (isinstance(raw_tok_vocab, int) and not isinstance(raw_tok_vocab, bool) and raw_tok_vocab > 0) else None
        try:
            vision_spec: VisionProtocolSpec = parse_vision_protocol_info(
                captured_info,
                vocab_size=tok_vocab,
                model_id=_mid,
            )
        except ValueError as exc:
            raise EngineRefusalError(f"invalid vision token id in engine info: {exc}") from exc

        scope = image_scope if image_scope is not None else getattr(self, "_image_scope", None)
        imgs = extract_prompt_images(messages)
        raw_images: list[bytes] = []
        remaining_encoded = MAX_REQUEST_ENCODED_IMAGE_BYTES
        request_images: dict[str, bytes] = {}
        for index, img_spec in enumerate(imgs):
            image_id = img_spec.get("uuid")
            raw_bytes = request_images.get(image_id) if image_id and scope else None
            if raw_bytes is None and image_id:
                raw_bytes = self.server.image_references.get(scope, image_id)
            if raw_bytes is None:
                if img_spec["kind"] == "reference":
                    raise ImageReferenceMiss(f"Cache miss for image at index {index} but data is not provided.")
                raw_bytes = extract_image_bytes(img_spec, remaining_encoded_bytes=remaining_encoded)
            remaining_encoded -= len(raw_bytes)
            if remaining_encoded < 0:
                raise BadRequestError(
                    f"combined encoded image payload exceeds request limit ({MAX_REQUEST_ENCODED_IMAGE_BYTES} bytes)"
                )
            raw_images.append(raw_bytes)
            if image_id and scope:
                request_images.setdefault(image_id, raw_bytes)

        # Decode and count images passing remaining decoded RGB budget BEFORE allocation (P1-S4)!
        decoded_images: list[tuple[int, bool, tuple[int, int, bytes], tuple[int, int] | None]] = []
        remaining_decoded = MAX_REQUEST_DECODED_IMAGE_BYTES
        for img_spec, raw_bytes in zip(imgs, raw_images):
            cnt, is_exact, (w, h, rgb), grid = self.server.vision_counter.count_image_geometry(
                raw_bytes,
                max_decoded_bytes=remaining_decoded,
                vision_spec=vision_spec,
            )
            remaining_decoded -= len(rgb)
            if remaining_decoded < 0:
                raise BadRequestError(
                    f"combined decoded image payload exceeds request limit ({MAX_REQUEST_DECODED_IMAGE_BYTES} bytes)"
                )
            image_id = img_spec.get("uuid")
            if image_id and scope:
                bound = self.server.image_references.bind(scope, image_id, raw_bytes)
                if bound != raw_bytes:
                    # Concurrent first registration won. Charge its bytes as well.
                    if len(bound) > len(raw_bytes) + remaining_encoded:
                        raise BadRequestError("combined encoded image payload exceeds request limit")
                    remaining_encoded += len(raw_bytes) - len(bound)
                    remaining_decoded += len(rgb)
                    cnt, is_exact, (w, h, rgb), grid = self.server.vision_counter.count_image_geometry(
                        bound, max_decoded_bytes=remaining_decoded, vision_spec=vision_spec,
                    )
                    remaining_decoded -= len(rgb)
            decoded_images.append((int(cnt), bool(is_exact), (w, h, rgb), grid))

        # Replace each image content block in-place with a unique sentinel so we compute EXACT per-image prompt token positions (P1-03)!
        sentinel_prefix = f"__MAYA_IMG_SLOT_{secrets.token_hex(8)}_"
        img_counter = 0
        sentinels: list[str] = []
        marked_messages: list[dict[str, Any]] = []
        for msg in messages:
            m_copy = dict(msg)
            content = msg.get("content")
            if isinstance(content, list):
                new_parts: list[Any] = []
                for part in content:
                    if isinstance(part, Mapping) and part.get("type") in ("image_url", "image", "input_image"):
                        s_tok = f"{sentinel_prefix}{img_counter}__"
                        sentinels.append(s_tok)
                        img_counter += 1
                        new_parts.append({"type": "text", "text": s_tok})
                    else:
                        new_parts.append(part)
                m_copy["content"] = new_parts
            marked_messages.append(m_copy)

        rendered = _call_template_renderer(
            renderer,
            marked_messages if sentinels else messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )

        mmi_pics: list[tuple[int, int, int, bytes]] = []
        image_counts: list[dict[str, Any]] = []
        total_vision_tokens = 0
        vision_exact = True
        pad_tid = vision_spec.image_token

        if not decoded_images:
            return list(tokenizer.encode(rendered)), mmi_pics, image_counts, 0, True

        text_segments: list[str] = []
        cursor_str = rendered
        for idx in range(len(decoded_images)):
            s_tok = sentinels[idx] if idx < len(sentinels) else ""
            if s_tok and s_tok in cursor_str:
                before, cursor_str = cursor_str.split(s_tok, 1)
                text_segments.append(before)
            else:
                raise BadRequestError("chat template did not preserve image placeholder position")
        text_segments.append(cursor_str)

        # Encode non-empty text segments up front so start/end delimiters never duplicate template markers.
        encoded_segments: list[list[int]] = [
            list(tokenizer.encode(seg)) if seg else []
            for seg in text_segments
        ]

        prompt_ids: list[int] = []
        for idx, (cnt, is_exact, (w, h, rgb), grid) in enumerate(decoded_images):
            if encoded_segments[idx]:
                prompt_ids.extend(encoded_segments[idx])
            if vision_spec.image_start is not None:
                if not prompt_ids or prompt_ids[-1] != vision_spec.image_start:
                    prompt_ids.append(vision_spec.image_start)
            start_pos = len(prompt_ids)
            if vision_spec.image_break is not None and grid is not None and grid[1] > 1:
                nx, ny = grid
                for ry in range(ny):
                    prompt_ids.extend([pad_tid] * nx)
                    if ry + 1 < ny:
                        prompt_ids.append(vision_spec.image_break)
                span_len = ny * (nx + 1) - 1
            else:
                span_len = max(1, int(cnt))
                prompt_ids.extend([pad_tid] * span_len)
            if vision_spec.image_end is not None:
                next_seg_ids = encoded_segments[idx + 1]
                if not (next_seg_ids and next_seg_ids[0] == vision_spec.image_end):
                    prompt_ids.append(vision_spec.image_end)
            mmi_pics.append((start_pos, w, h, rgb))
            total_vision_tokens += span_len
            vision_exact = vision_exact and is_exact
            img_entry: dict[str, Any] = {
                "start_pos": start_pos,
                "span_tokens": span_len,
                "rows": int(cnt),
                "width": w,
                "height": h,
                "tokens": span_len,
                "exact": bool(is_exact),
                "approximate": not bool(is_exact),
                "mode": "exact" if is_exact else "approximate",
            }
            if grid is not None:
                img_entry["grid"] = [grid[0], grid[1]]
            image_counts.append(img_entry)
        if encoded_segments[-1]:
            prompt_ids.extend(encoded_segments[-1])

        return prompt_ids, mmi_pics, image_counts, total_vision_tokens, vision_exact

    def _count_prompt_and_vision_tokens(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Shared token + vision image token accounting explicitly reporting exact vs approximate counts (A25 / #2322)."""
        snapshot = self.server.snapshot_current_runtime()
        _eng, tokenizer, dialect, _renderer, _mid = snapshot
        messages = body.get("messages")
        tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        text_input = body.get("content", body.get("prompt", body.get("text")))
        enable_thinking = body.get("enable_thinking")
        if enable_thinking is None and "thinking" in body:
            tval = body["thinking"]
            if isinstance(tval, bool):
                enable_thinking = tval
            elif isinstance(tval, Mapping):
                enable_thinking = tval.get("type") == "enabled"
        effort_tok = _parse_reasoning_effort_field(body, dialect=dialect)
        if isinstance(messages, list):
            prompt_ids, _mmi, image_counts, vision_tokens, vision_exact = self._prepare_multimodal_prompt(
                messages,
                add_generation_prompt=bool(body.get("add_generation_prompt", True)),
                tools=tools,
                enable_thinking=enable_thinking,
                reasoning_effort=effort_tok,
                snapshot=snapshot,
            )
            text_tokens = max(0, len(prompt_ids) - vision_tokens)
            is_all_exact = (not image_counts) or bool(vision_exact)
            return {
                "tokens": prompt_ids,
                "count": len(prompt_ids),
                "text_tokens": text_tokens,
                "vision_tokens": vision_tokens,
                "images": image_counts,
                "exact": is_all_exact,
                "approx": not is_all_exact,
                "approximate": not is_all_exact,
                "vision_exact": bool(vision_exact) if image_counts else True,
                "mode": "exact" if is_all_exact else "approximate",
            }
        if isinstance(text_input, str):
            token_ids = list(tokenizer.encode(text_input))
            return {
                "tokens": token_ids,
                "count": len(token_ids),
                "text_tokens": len(token_ids),
                "vision_tokens": 0,
                "images": [],
                "exact": True,
                "approx": False,
                "approximate": False,
                "vision_exact": True,
                "mode": "exact",
            }
        raise BadRequestError("'messages' or 'content' is required")

    def _handle_api_tokens_post(self) -> None:
        try:
            body = self._read_json_body()
            res = self._count_prompt_and_vision_tokens(body)
        except EngineError as exc:
            self._send_openai_error(503, self._safe_engine_error_message(exc), "server_error", code=self._safe_engine_error_code(exc))
            return
        except (ValueError, BadRequestError) as exc:
            self._send_image_bad_request(exc)
            return
        self._send_json(
            200,
            {
                "tokens": res["count"],
                "text_tokens": res["text_tokens"],
                "vision_tokens": res["vision_tokens"],
                "images": res["images"],
                "exact": res["exact"],
                "approx": res["approx"],
                "approximate": res["approximate"],
                "vision_exact": res["vision_exact"],
                "mode": res["mode"],
            },
        )

    def _handle_tokenize_post(self) -> None:
        try:
            body = self._read_json_body()
            res = self._count_prompt_and_vision_tokens(body)
        except EngineError as exc:
            self._send_openai_error(503, self._safe_engine_error_message(exc), "server_error", code=self._safe_engine_error_code(exc))
            return
        except (ValueError, BadRequestError) as exc:
            self._send_image_bad_request(exc)
            return
        self._send_json(200, res)

    def _handle_detokenize_post(self) -> None:
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return
        raw_tokens = body.get("tokens")
        if not isinstance(raw_tokens, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in raw_tokens):
            self._send_openai_error(400, "'tokens' must be a list of integers")
            return
        text = self.server.tokenizer.decode(raw_tokens)
        self._send_json(200, {"content": text, "text": text})

    def _handle_v1_responses(self) -> None:
        """OpenAI Responses API endpoint (non-streaming and streaming SSE parity)."""
        try:
            body = self._read_json_body()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return

        try:
            snapshot = self.server.acquire_runtime_snapshot(body.get("model"))
        except EngineError as exc:
            self._send_openai_error(503, self._safe_engine_error_message(exc), "server_error", code=self._safe_engine_error_code(exc))
            return
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return

        cfg = self.server.config
        model = snapshot[4]
        stream = bool(body.get("stream", False))
        raw_input = body.get("input")
        messages: list[dict[str, Any]] = []
        instructions = body.get("instructions")
        if isinstance(instructions, str) and instructions.strip():
            messages.append({"role": "system", "content": instructions})
        if isinstance(raw_input, str):
            messages.append({"role": "user", "content": raw_input})
        elif isinstance(raw_input, list):
            for item in raw_input:
                if isinstance(item, str):
                    messages.append({"role": "user", "content": item})
                elif isinstance(item, Mapping):
                    itype = str(item.get("type") or "").strip().lower()
                    if itype in ("input_image", "image_url", "image"):
                        messages.append({"role": "user", "content": [dict(item)]})
                    else:
                        messages.append({"role": str(item.get("role") or "user"), "content": item.get("content", "")})
        elif isinstance(body.get("messages"), list):
            messages.extend(body["messages"])
        else:
            self._send_openai_error(400, "'input' is required")
            return

        shared_defaults = self._get_shared_defaults()
        try:
            explicit_max_new = _parse_int_field(body, "max_output_tokens", default=None, min_val=1)
            configured_max_new = self._resolve_configured_max_tokens(explicit_max_new)
            default_temp = shared_defaults.get("temperature")
            temperature = _parse_float_field(
                body,
                "temperature",
                default=float(default_temp) if isinstance(default_temp, (int, float)) and not isinstance(default_temp, bool) else 0.0,
                min_val=0.0,
            )
            assert temperature is not None
            top_p = _parse_float_field(
                body,
                "top_p",
                default=float(shared_defaults["top_p"]) if isinstance(shared_defaults.get("top_p"), (int, float)) and not isinstance(shared_defaults.get("top_p"), bool) else None,
                exclusive_min=0.0,
                max_val=1.0,
            )
            top_k = _parse_int_field(
                body,
                "top_k",
                default=int(shared_defaults["top_k"]) if isinstance(shared_defaults.get("top_k"), int) and not isinstance(shared_defaults.get("top_k"), bool) else None,
                min_val=0,
            )
            min_p = _parse_float_field(
                body,
                "min_p",
                default=float(shared_defaults["min_p"]) if isinstance(shared_defaults.get("min_p"), (int, float)) and not isinstance(shared_defaults.get("min_p"), bool) else None,
                min_val=0.0,
                max_val=1.0,
            )
            seed = _parse_int_field(
                body,
                "seed",
                default=int(shared_defaults["seed"]) if isinstance(shared_defaults.get("seed"), int) and not isinstance(shared_defaults.get("seed"), bool) else None,
            )
            shared_rep = shared_defaults.get("repetition_penalty", shared_defaults.get("repeat_penalty"))
            penalty_repeat = _parse_float_field(
                body,
                "repetition_penalty",
                default=float(shared_rep) if isinstance(shared_rep, (int, float)) and not isinstance(shared_rep, bool) and float(shared_rep) > 0 else None,
                exclusive_min=0.0,
            )
            penalty_freq = _parse_float_field(
                body,
                "frequency_penalty",
                default=float(shared_defaults["frequency_penalty"]) if isinstance(shared_defaults.get("frequency_penalty"), (int, float)) and not isinstance(shared_defaults.get("frequency_penalty"), bool) else None,
                min_val=-2.0,
                max_val=2.0,
            )
            penalty_present = _parse_float_field(
                body,
                "presence_penalty",
                default=float(shared_defaults["presence_penalty"]) if isinstance(shared_defaults.get("presence_penalty"), (int, float)) and not isinstance(shared_defaults.get("presence_penalty"), bool) else None,
                min_val=-2.0,
                max_val=2.0,
            )
            resp_reasoning_effort = _parse_reasoning_effort_field(body, dialect=snapshot[2])
            if resp_reasoning_effort is None and isinstance(shared_defaults.get("reasoning_effort"), str):
                resp_reasoning_effort = _parse_reasoning_effort_field(
                    {"reasoning_effort": shared_defaults["reasoning_effort"]},
                    dialect=snapshot[2],
                )
            resp_in_thinking = bool(
                resp_reasoning_effort and resp_reasoning_effort not in ("none", "off", "disabled", "no_think", "false")
            )
            prompt_ids, resp_pics, _img_counts, _vtok, _vexact = self._prepare_multimodal_prompt(
                messages,
                add_generation_prompt=True,
                enable_thinking=resp_in_thinking if resp_reasoning_effort is not None else None,
                reasoning_effort=resp_reasoning_effort,
                snapshot=snapshot,
            )
        except EngineError as exc:
            self._send_openai_error(503, self._safe_engine_error_message(exc), "server_error", code=self._safe_engine_error_code(exc))
            return
        except (BadRequestError, ValueError) as exc:
            self._send_image_bad_request(exc)
            return

        max_new, tracker_max_tokens = self._resolve_max_new(configured_max_new, len(prompt_ids), snapshot)
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        item_id = f"msg_{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        def _run_resp_gen(**kw: Any) -> GenerationOutcome:
            kw.setdefault("tracker_max_tokens", tracker_max_tokens)
            if resp_pics:
                with stage_mmi1_temp_file(resp_pics) as staged:
                    return self._run_generation(prompt_ids=prompt_ids, pictures_path=staged.wire_path, snapshot=snapshot, **kw)
            return self._run_generation(prompt_ids=prompt_ids, snapshot=snapshot, **kw)

        if not stream:
            try:
                outcome = _run_resp_gen(
                    max_new=max_new,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    seed=seed,
                    penalty_repeat=penalty_repeat,
                    penalty_freq=penalty_freq,
                    penalty_present=penalty_present,
                    penalty_last_n=None,
                    stop_sequences=[],
                    use_loop_guard=bool(body.get("loop_guard", cfg.enable_loop_guard)),
                    in_thinking=resp_in_thinking,
                    think_budget=None,
                )
            except EngineError as exc:
                self._send_openai_error(503, self._safe_engine_error_message(exc), "server_error", code=self._safe_engine_error_code(exc))
                return
            cached, cache_write = _usage_cache_fields(outcome.prompt_tokens, outcome.done_stats)
            self._send_json(
                200,
                {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": "completed",
                    "model": model,
                    "output_text": outcome.answer_text,
                    "output": [
                        {
                            "id": item_id,
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": outcome.answer_text}],
                        }
                    ],
                    "usage": {
                        "input_tokens": outcome.prompt_tokens,
                        "output_tokens": outcome.completion_tokens,
                        "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
                        "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": cache_write},
                        "output_tokens_details": {"reasoning_tokens": int(outcome.reasoning_tokens)},
                    },
                },
            )
            return

        self._begin_chunked_sse()
        try:
            self._write_sse_event(
                "response.created",
                {"type": "response.created", "response": {"id": resp_id, "object": "response", "status": "in_progress", "model": model}},
            )

            def _emit_resp_delta(text: str, is_thinking: bool) -> None:
                if not is_thinking and text:
                    self._write_sse_event(
                        "response.output_text.delta",
                        {"type": "response.output_text.delta", "item_id": item_id, "output_index": 0, "content_index": 0, "delta": text},
                    )

            outcome = _run_resp_gen(
                max_new=max_new,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                seed=seed,
                penalty_repeat=penalty_repeat,
                penalty_freq=penalty_freq,
                penalty_present=penalty_present,
                penalty_last_n=None,
                stop_sequences=[],
                use_loop_guard=bool(body.get("loop_guard", cfg.enable_loop_guard)),
                in_thinking=resp_in_thinking,
                think_budget=None,
                on_delta=_emit_resp_delta,
            )
            cached, cache_write = _usage_cache_fields(outcome.prompt_tokens, outcome.done_stats)
            self._write_sse_event(
                "response.output_text.done",
                {"type": "response.output_text.done", "item_id": item_id, "output_index": 0, "content_index": 0, "text": outcome.answer_text},
            )
            self._write_sse_event(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        "id": resp_id,
                        "object": "response",
                        "status": "completed",
                        "model": model,
                        "output_text": outcome.answer_text,
                        "usage": {
                            "input_tokens": outcome.prompt_tokens,
                            "output_tokens": outcome.completion_tokens,
                            "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
                            "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": cache_write},
                            "output_tokens_details": {"reasoning_tokens": int(outcome.reasoning_tokens)},
                        },
                    },
                },
            )
            self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except EngineError as exc:
            try:
                err_code, err_msg = self._classify_engine_error(exc)
                self._write_sse_event("error", {"type": "error", "code": "engine_error", "reason": err_code, "message": err_msg})
                self._end_chunked()
            except OSError:
                self.close_connection = True

    def _handle_metrics(self) -> None:
        from .web_api import monitor_readings

        qs = parse_qs(urlsplit(self.path).query)
        want_all = (qs.get("requests") or [""])[0].strip().lower() == "all"
        raw_snap = self.server.engine.health()
        monitor = self.server.live_tracker.snapshot(include_all=want_all)
        savings = self.server.savings_tracker.savings_snapshot()
        rl_state = self.server.get_reload_state()
        snap = {
            **monitor_readings(raw_snap, self.server.config.model_id),
            "status": (
                "reloading"
                if (rl_state and rl_state.get("state") in ("waiting", "running"))
                else str(raw_snap.get("status") or ("ok" if raw_snap.get("running") else "stopped"))
            ),
            "running": bool(raw_snap.get("running")),
            "max_context": raw_snap.get("max_context"),
            "parallel": raw_snap.get("parallel"),
            "active_slots": raw_snap.get("active_slots"),
            "model": self.server.config.model_id,
            "engine": "maya-core",
            "live": monitor["live"],
            "requests": monitor["requests"],
            "requests_kept": monitor["requests_kept"],
            "totals": monitor["totals"],
            "loop_guard": self.server.get_loop_guard_stats(),
            "prefill_peak": self.server.savings_tracker.prefill_peak_tps,
            "decode_peak": self.server.savings_tracker.decode_peak_tps,
            "nvme_temps": probe_nvme_temps(),
            "savings": {"total_usd": savings["total_usd"], "usd": savings["total_usd"], "priced": True},
            "load": self._safe_supervisor_public_status(),
            "reload": rl_state,
        }
        self._send_json(200, snap)

    # -- Endpoint implementations -------------------------------------------

    def _handle_health(self) -> None:
        raw_snap = self.server.engine.health()
        sup = self.server.supervisor.status()
        running = bool(raw_snap.get("running"))
        model_loaded = bool(sup.loaded and running)
        rl_state = self.server.get_reload_state()
        reloading = bool(rl_state and rl_state.get("state") in ("waiting", "running"))
        is_ok = running or (sup.lazy_load and sup.phase == "unloaded")
        # Public /health exposes ONLY minimal readiness + non-secret semver version + optional authenticated instance/release challenge (P1-06 / P0-08).
        from .. import __version__ as _app_ver

        snap: dict[str, Any] = {
            "service": "maya",
            "version": str(self.server.config.maya_version or _app_ver or "2.0.4"),
            "status": "reloading" if reloading else ("ok" if is_ok else str(raw_snap.get("status") or "stopped")),
            "running": running,
            "ui_ready": bool(self.server.ui_ready),
            "loaded": bool(sup.loaded),
            "model_loaded": model_loaded,
            "mcp_tools": bool(self.server.mcp_manager.has_tools()),
        }
        if self._request_session_owner() is not None or (self.server.config.api_key and self._is_authorized()):
            snap["ablate"] = ablation_status(raw_snap)
            if rl_state is not None:
                snap["reload"] = {
                    "state": rl_state.get("state"),
                    "to": rl_state.get("to"),
                    "error": rl_state.get("error"),
                }
        expected_inst_tok = self.server.config.instance_token
        extra_rel: str | None = None
        raw_host_health = (self.headers.get("Host") or "").strip().lower()
        if expected_inst_tok and self._is_loopback_client() and raw_host_health in self._allowed_hosts():
            # P0-08: NEVER accept or echo instance_token over the wire; respond ONLY to a local challenge with an HMAC proof!
            chal = (self.headers.get("X-Maya-Instance-Challenge") or "").strip()
            if chal and len(chal) <= 128:
                rel_key_val = str(self.server.config.release_key or "")
                snap["instance_pid"] = os.getpid()
                snap["release_key"] = rel_key_val
                snap["model_id"] = str(self.server.config.model_id or "")
                snap["active_config_file"] = str(self.server.models_controller.active_file or "")
                active_spec_cur = self.server.supervisor.active_spec
                snap["model_path"] = str(active_spec_cur.model_path or "")
                active_cfg_cur = active_spec_cur.config if isinstance(active_spec_cur.config, Mapping) else {}
                snap["quant"] = str(active_cfg_cur.get("quant") or "")
                cmd_toks = tuple(str(x) for x in (active_spec_cur.command or ()))
                if not cmd_toks:
                    cmd_toks = EngineSupervisor._extract_engine_command(self.server.engine)
                active_backend_cmd = EngineSupervisor._extract_effective_backend(cmd_toks, None)
                active_backend_spec = str(getattr(active_spec_cur, "effective_backend", "") or "").strip().lower()
                active_backend_cfg = str(active_cfg_cur.get("backend") or "").strip().lower()
                snap["backend"] = active_backend_cmd or active_backend_spec or active_backend_cfg
                if active_backend_cfg:
                    snap["backend_config"] = active_backend_cfg
                if rel_key_val:
                    extra_rel = rel_key_val
                msg = f"{os.getpid()}|{rel_key_val}|{chal}".encode("utf-8")
                snap["instance_proof"] = hmac.new(
                    expected_inst_tok.encode("utf-8"),
                    msg,
                    hashlib.sha256,
                ).hexdigest()
        status = 200 if is_ok else 503
        body = json.dumps(snap, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        close = self._client_wants_close()
        self.close_connection = close
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if extra_rel is not None:
            self.send_header("X-Maya-Release-Key", extra_rel)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close" if close else "keep-alive")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _handle_models(self) -> None:
        cfg = self.server.config
        self._send_json(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": cfg.model_id,
                        "object": "model",
                        "created": cfg.created_ts,
                        "owned_by": "maya-core",
                    }
                ],
            },
        )

    def _handle_apply_template(self) -> None:
        try:
            body = self._read_json_body()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return

        messages = body.get("messages")
        if not isinstance(messages, list):
            self._send_openai_error(400, "'messages' must be a list")
            return

        add_gen = bool(body.get("add_generation_prompt", True))
        tools = body.get("tools")
        if tools is not None and not isinstance(tools, list):
            self._send_openai_error(400, "'tools' must be a list when provided")
            return

        enable_thinking = body.get("enable_thinking")
        if enable_thinking is None and "thinking" in body:
            tval = body["thinking"]
            if isinstance(tval, bool):
                enable_thinking = tval
            elif isinstance(tval, Mapping):
                enable_thinking = tval.get("type") == "enabled"

        try:
            effort_tpl = _parse_reasoning_effort_field(body, dialect=self.server.dialect)
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return

        chat_template = body.get("chat_template")
        try:
            prompt = self.server.render_template(
                messages,
                add_generation_prompt=add_gen,
                tools=tools,
                enable_thinking=enable_thinking,
                reasoning_effort=effort_tpl,
                chat_template=chat_template if isinstance(chat_template, str) else None,
            )
        except (BadRequestError, TemplateRenderError, ValueError) as exc:
            self._send_openai_error(400, str(exc))
            return
        self._send_json(200, {"prompt": prompt})

    # -- Generation driver shared by OpenAI & Anthropic ---------------------

    def _get_shared_defaults(self) -> Mapping[str, Any]:
        """Return active shared API defaults when 'Share with other apps' is enabled."""
        try:
            shared = self.server.models_controller.get_shared_settings()
        except Exception:
            return {}
        if isinstance(shared, Mapping) and shared.get("shared"):
            defaults = shared.get("defaults")
            if isinstance(defaults, Mapping):
                return defaults
        return {}

    def _resolve_configured_max_tokens(self, explicit_max_new: int | None) -> int | None:
        """Resolve explicit, server-configured, or shared default max_tokens (None = open-ended)."""
        if explicit_max_new is not None:
            return int(explicit_max_new)
        cfg_default = self.server.config.default_max_tokens
        if cfg_default is not None:
            return int(cfg_default)
        shared = self.server.models_controller.get_shared_settings()
        if isinstance(shared, Mapping) and shared.get("shared"):
            defaults = shared.get("defaults")
            if isinstance(defaults, Mapping):
                shared_mt = defaults.get("max_tokens")
                if isinstance(shared_mt, int) and not isinstance(shared_mt, bool) and shared_mt > 0:
                    return int(shared_mt)
        return None

    def _resolve_effective_context(self, snapshot: Any = None) -> int:
        """Resolve active context size: engine.max_context > active_spec > explicit CLI > 32768."""
        engine = snapshot[0] if snapshot is not None else self.server.engine
        eng_ctx = int(getattr(engine, "max_context", 0) or 0)
        if eng_ctx > 0:
            return eng_ctx
        spec_ctx = int(getattr(self.server.supervisor.active_spec, "max_context", 0) or 0)
        if spec_ctx > 0:
            return spec_ctx
        cli_ctx = self.server._explicit_cli_context
        if cli_ctx is not None and int(cli_ctx) > 0:
            return int(cli_ctx)
        return 32768

    def _resolve_max_new(
        self,
        configured_max_new: int | None,
        prompt_len: int,
        snapshot: Any = None,
    ) -> tuple[int, int]:
        """Return (engine_max_new, tracker_max_tokens) for a generation pass.

        When max_tokens is omitted, fill remaining context room ``eff_ctx - 8 - prompt_len``
        (matching ``maya-core/q4_serve.cpp``) and report ``0`` to the live tracker so Monitor
        shows open-ended progress instead of a fake percentage.
        """
        if configured_max_new is not None:
            val = max(1, int(configured_max_new))
            return val, val
        eff_ctx = self._resolve_effective_context(snapshot)
        room = eff_ctx - 8 - int(prompt_len)
        return max(1, room), 0

    def _run_generation(
        self,
        *,
        prompt_ids: list[int],
        max_new: int,
        tracker_max_tokens: int | None = None,
        temperature: float,
        top_p: float | None,
        top_k: int | None,
        min_p: float | None,
        seed: int | None,
        penalty_repeat: float | None,
        penalty_freq: float | None,
        penalty_present: float | None,
        penalty_last_n: int | None,
        stop_sequences: list[str],
        use_loop_guard: bool,
        in_thinking: bool,
        think_budget: int | None,
        ablate: bool | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        id_slot: int | None = None,
        logprobs: int | None = None,
        pictures_path: str | None = None,
        keep: bool | None = None,
        on_delta: Callable[[str, bool], None] | None = None,
        on_tool_call: Callable[[ToolCall], None] | None = None,
        on_logprob: Callable[[dict[str, Any]], None] | None = None,
        on_handle: Callable[[SlotHandle], None] | None = None,
        monitor_id: str | None = None,
        cancel_event: threading.Event | None = None,
        snapshot: tuple[Any, Any, Any, Callable[..., str], str] | None = None,
    ) -> GenerationOutcome:
        """Drive ``EngineProcess`` + ``LoopGuard`` with single-pass dialect parsing & UTF-8 streaming."""
        # A09 / A10 / R3-08: Wait for committed ready runtime generation OUTSIDE _runtime_lock
        # (single lock order: supervisor._lock -> _runtime_lock -> admission_gate._lock), then
        # wrap EVERYTHING after AdmissionGate acquisition in try ... finally so NO exception
        # (tracker registration, logging, decoder, parser) can ever strand admitted work!
        tracker = self.server.live_tracker
        if self.server.supervisor.lazy_load:
            sup_st = self.server.supervisor.status()
            if not sup_st.loaded or sup_st.loading:
                self.server.supervisor.ensure_started()

        admitted = False
        live_req_id: str | None = None
        total_completion_tokens = 0
        finish_reason = "length"
        sum_done_reused = 0
        try:
            with self.server._runtime_lock:
                if snapshot is not None:
                    snap_gen = getattr(snapshot, "generation", None)
                    snap_was_running = bool(getattr(snapshot, "was_running", True))
                    engine, tokenizer, dialect, _renderer, snap_model_id = snapshot
                    if snap_gen is not None and snap_gen != self.server._runtime_generation:
                        # Allow ONLY a same-model, same-tokenizer lazy startup transition; reject stale switches!
                        if (
                            not snap_was_running
                            and self.server.config.model_id == snap_model_id
                            and self.server.tokenizer is tokenizer
                        ):
                            engine = self.server.engine
                            dialect = self.server.dialect
                        else:
                            raise EngineModelTransitionError("model changed before request admission; retry")
                else:
                    engine = self.server.engine
                    tokenizer = self.server.tokenizer
                    dialect = self.server.dialect
                    snap_model_id = self.server.config.model_id
                if self.server.supervisor.admissions_frozen or not self.server.supervisor.admission_gate.try_admit():
                    raise EngineModelTransitionError("model transition in progress; retry shortly")
                admitted = True
                remaining_new = max(1, int(max_new))
                currently_thinking = in_thinking
                eff_tracker_max = remaining_new if tracker_max_tokens is None else max(0, int(tracker_max_tokens))
                live_req_id = tracker.begin_request(
                    req_id=monitor_id,
                    prompt_tokens=len(prompt_ids),
                    max_tokens=eff_tracker_max,
                    phase="thinking" if currently_thinking else "answering",
                )
            if self.server.log_callback is not None:
                self.server.log_callback(
                    f"request model={snap_model_id} prompt_tokens={len(prompt_ids)} "
                    f"thinking_budget={think_budget if think_budget is not None else 'none'} "
                    f"images={1 if pictures_path else 0}"
                )
            think_end_id = tokenizer.think_end_id

            stream_decoder_factory = getattr(tokenizer, "create_stream_decoder", None)
            stream_decoder = (
                stream_decoder_factory()
                if callable(stream_decoder_factory)
                else _CallbackStreamDecoder(tokenizer.decode_token)
            )

            stream_parser: StreamParser | None = None
            if dialect is not None:
                stream_parser = dialect.create_stream_parser(
                    thinking=in_thinking,
                    tools=tools,
                )

            stop_filter = _StopSequenceFilter(stop_sequences)

            guard: LoopGuard | None = None
            if use_loop_guard:
                guard = LoopGuard(
                    think_end=think_end_id,
                    in_thinking=in_thinking,
                )

            current_prompt = list(prompt_ids)
            reasoning_tokens = 0
            answer_parts: list[str] = []
            thinking_parts: list[str] = []
            tool_calls: list[ToolCall] = []
            logprobs_content: list[dict[str, Any]] = []
            matched_stop: str | None = None

            # Summed DoneStats across all continuation segments / EOS.
            saw_done = False
            sum_done_generated = 0
            sum_done_prompt_ms = 0.0
            sum_done_decode_ms = 0.0
            sum_done_drafts_accepted = 0
            sum_done_drafts_offered = 0
            sum_done_hits = 0
            sum_done_lookups = 0
            last_done_finish = "length"

            cur_penalty_repeat = penalty_repeat
            cur_penalty_last_n = penalty_last_n
            max_continuations = 6

            def _emit_answer_text(text: str) -> bool:
                """Filter answer text through stop-prefix buffer; returns True on stop match."""
                nonlocal finish_reason, matched_stop
                if not text:
                    return False
                safe, hit = stop_filter.feed(text)
                if safe:
                    answer_parts.append(safe)
                    if on_delta is not None:
                        on_delta(safe, False)
                if hit is not None:
                    finish_reason = "stop_sequence"
                    matched_stop = hit
                    return True
                return False

            def _consume_parser_events(events: Sequence[Any]) -> bool:
                nonlocal currently_thinking
                for pev in events:
                    if pev.kind == "reasoning":
                        if pev.text:
                            thinking_parts.append(pev.text)
                            if on_delta is not None:
                                on_delta(pev.text, True)
                    elif pev.kind == "content":
                        currently_thinking = False
                        if _emit_answer_text(pev.text):
                            return True
                    elif pev.kind == "tool_call" and pev.tool_call is not None:
                        currently_thinking = False
                        tool_calls.append(pev.tool_call)
                        if on_tool_call is not None:
                            on_tool_call(pev.tool_call)
                return False

            def _emit_decoded_piece(piece: str) -> bool:
                if not piece:
                    return False
                if stream_parser is not None:
                    return _consume_parser_events(stream_parser.feed(piece))
                if currently_thinking:
                    thinking_parts.append(piece)
                    if on_delta is not None:
                        on_delta(piece, True)
                    return False
                return _emit_answer_text(piece)

            def _emit_token_id(tid: int) -> bool:
                """Emit one decoded token; returns True if EOS or a stop sequence matched."""
                nonlocal currently_thinking, finish_reason, reasoning_tokens
                if tid in tokenizer.eos_ids:
                    finish_reason = "stop"
                    return True
                if think_end_id is not None and tid == think_end_id and currently_thinking:
                    reasoning_tokens += 1
                    currently_thinking = False
                    if stream_parser is not None:
                        piece = stream_decoder.decode_token(tid)
                        return _emit_decoded_piece(piece)
                    return False
                if currently_thinking:
                    reasoning_tokens += 1

                piece = stream_decoder.decode_token(tid)
                return _emit_decoded_piece(piece)

            stopped_by_sequence = False

            for _ in range(max_continuations):
                if remaining_new <= 0:
                    finish_reason = "length"
                    break

                req = GenerationRequest(
                    prompt_ids=current_prompt,
                    extra_params={"ablate": int(ablate)} if ablate is not None else {},
                    max_new=remaining_new,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    seed=seed,
                    penalty_repeat=cur_penalty_repeat,
                    penalty_freq=penalty_freq,
                    penalty_present=penalty_present,
                    penalty_last_n=cur_penalty_last_n,
                    think_budget=think_budget if currently_thinking else None,
                    think_end=think_end_id if currently_thinking else None,
                    logprobs=logprobs,
                    pictures_path=pictures_path if current_prompt == list(prompt_ids) else None,
                    id_slot=id_slot,
                    keep=keep,
                )
                try:
                    handle: SlotHandle = engine.generate(req, slot_timeout=self.server.config.slot_timeout)
                except TimeoutError as exc:
                    finish_reason = "error"
                    raise EngineBusyError("timed out waiting for a free slot") from exc
                if isinstance(handle, SlotHandle):
                    handle.first_progress_timeout = self.server.config.first_progress_timeout
                if on_handle is not None:
                    on_handle(handle)
                if cancel_event is not None and cancel_event.is_set():
                    handle.stop()
                tracker.set_slot(live_req_id, rid=handle.rid, slot_id=handle.slot_id)
                need_restart_segment = False
                stop_requested = False
                saw_err = False
                seg_tok_events = 0
                seg_done: DoneStats | None = None

                try:
                    for ev in handle.iter_events(timeout=self.server.config.request_timeout):
                        if ev.kind == "crash":
                            if ev.crash is not None:
                                raise EngineCrashError(ev.crash)
                            raise EngineError(ev.error or "engine crashed", reason_code="engine_child_exit")
                        if ev.kind == "err":
                            saw_err = True
                            raise EngineRefusalError(ev.error or "engine returned ERR")
                        if ev.kind == "lp" and ev.token_id is not None and ev.logprob is not None:
                            tok_str = tokenizer.decode_token(int(ev.token_id))
                            top_list: list[dict[str, Any]] = []
                            for cand_tid, cand_lp in (ev.top_logprobs or ()):
                                cand_str = tokenizer.decode_token(int(cand_tid))
                                top_list.append(
                                    {
                                        "token": cand_str,
                                        "logprob": float(cand_lp),
                                        "bytes": list(cand_str.encode("utf-8")),
                                    }
                                )
                            lp_entry = {
                                "token": tok_str,
                                "logprob": float(ev.logprob),
                                "bytes": list(tok_str.encode("utf-8")),
                                "top_logprobs": top_list,
                            }
                            logprobs_content.append(lp_entry)
                            if on_logprob is not None:
                                on_logprob(lp_entry)
                            continue
                        if ev.kind == "pp":
                            tracker.update_prefill(
                                live_req_id,
                                prompt_read=int(ev.data.get("done", ev.data.get("read", 0))) if isinstance(ev.data, Mapping) else None,
                                prompt_total=int(ev.data.get("total", len(prompt_ids))) if isinstance(ev.data, Mapping) else None,
                            )
                            continue
                        if ev.kind == "done":
                            seg_done = ev.done
                            if ev.done is not None:
                                saw_done = True
                                sum_done_generated += max(0, int(ev.done.generated))
                                sum_done_prompt_ms += float(ev.done.prompt_ms)
                                sum_done_decode_ms += float(ev.done.decode_ms)
                                sum_done_drafts_accepted += int(ev.done.drafts_accepted)
                                sum_done_drafts_offered += int(ev.done.drafts_offered)
                                sum_done_reused += int(ev.done.reused)
                                sum_done_hits += int(ev.done.hits)
                                sum_done_lookups += int(ev.done.lookups)
                                last_done_finish = ev.done.finish
                            if not stop_requested and ev.done is not None:
                                if ev.done.finish == "stop":
                                    finish_reason = "stop"
                                elif ev.done.finish == "length":
                                    finish_reason = "length"
                            break
                        if ev.kind != "tok" or ev.token_id is None:
                            continue

                        tid = ev.token_id
                        if stop_requested:
                            continue

                        seg_tok_events += 1
                        remaining_new -= 1
                        tracker.update_token(
                            live_req_id,
                            generated=total_completion_tokens + seg_tok_events,
                            in_thinking=currently_thinking,
                        )

                        if tid in tokenizer.eos_ids:
                            if guard is not None:
                                for tail_tid in guard.flush():
                                    if _emit_token_id(tail_tid):
                                        if matched_stop is not None:
                                            stopped_by_sequence = True
                                        break
                            if not stopped_by_sequence:
                                finish_reason = "stop"
                            stop_requested = True
                            continue

                        if guard is None:
                            current_prompt.append(tid)
                            if _emit_token_id(tid):
                                if matched_stop is not None:
                                    stopped_by_sequence = True
                                stop_requested = True
                                handle.stop()
                            continue

                        res = guard.feed(tid)
                        for out_tid in res.emitted:
                            if _emit_token_id(out_tid):
                                if matched_stop is not None:
                                    stopped_by_sequence = True
                                stop_requested = True
                                handle.stop()
                                break

                        if stop_requested:
                            continue

                        if res.split_answer and (
                            res.penalty_cleared
                            or cur_penalty_repeat != penalty_repeat
                            or cur_penalty_last_n != penalty_last_n
                        ):
                            # #2155: thinking penalty ended at think_end; restart
                            # answer segment cleanly with original request sampling.
                            currently_thinking = False
                            cur_penalty_repeat = penalty_repeat
                            cur_penalty_last_n = penalty_last_n
                            current_prompt = list(prompt_ids) + guard.history
                            need_restart_segment = True
                            stop_requested = True
                            handle.stop()
                            continue

                        if res.action is not None:
                            self.server.record_loop_guard_action(res.action.kind)
                            if res.action.kind == ACTION_PENALTY and res.action.penalty is not None:
                                cur_penalty_repeat = res.action.penalty.penalty_repeat
                                cur_penalty_last_n = res.action.penalty.penalty_last_n
                                current_prompt = list(prompt_ids) + guard.history
                                need_restart_segment = True
                                stop_requested = True
                                handle.stop()
                            elif res.action.kind == ACTION_CLOSE_THINKING:
                                currently_thinking = False
                                cur_penalty_repeat = penalty_repeat
                                cur_penalty_last_n = penalty_last_n
                                if think_end_id is not None:
                                    current_prompt = list(prompt_ids) + guard.history + [think_end_id]
                                else:
                                    current_prompt = list(prompt_ids) + guard.history
                                need_restart_segment = True
                                stop_requested = True
                                handle.stop()
                            elif res.action.kind == ACTION_STOP:
                                finish_reason = "stop"
                                stop_requested = True
                                handle.stop()
                except TimeoutError as exc:
                    # A socket or callback may also time out inside the loop.
                    if not isinstance(handle, SlotHandle) or not handle.cancelled.is_set():
                        handle.stop()
                    stop_requested = True
                    finish_reason = "error"
                    total_completion_tokens += seg_tok_events
                    raise EngineInactivityTimeoutError("generation timed out") from exc
                except (BrokenPipeError, ConnectionResetError):
                    handle.stop()
                    stop_requested = True
                    raise
                finally:
                    if not handle.finished.is_set() and (stop_requested or saw_err):
                        # Wait briefly for terminal DONE/EOF without ever reusing an unretired slot.
                        handle.finished.wait(timeout=2.0)

                # Sum completion tokens accurately across continuation segments & EOS.
                if seg_done is not None and seg_done.generated > 0:
                    total_completion_tokens += max(seg_tok_events, int(seg_done.generated))
                else:
                    total_completion_tokens += seg_tok_events

                if not need_restart_segment:
                    break

            # Flush held LoopGuard tokens through the EXACT same decoder/parser/stop matcher!
            if guard is not None and not stopped_by_sequence:
                for tail_tid in guard.flush():
                    if _emit_token_id(tail_tid):
                        if matched_stop is not None:
                            stopped_by_sequence = True
                        break

            # Flush any pending multi-byte UTF-8 decoder tail.
            if not stopped_by_sequence:
                tail_utf8 = stream_decoder.flush()
                if tail_utf8 and _emit_decoded_piece(tail_utf8):
                    if matched_stop is not None:
                        stopped_by_sequence = True

            # Finalize dialect stream parser (commits EOF calls & #2143 DS4 reasoning salvage).
            if stream_parser is not None and not stopped_by_sequence:
                if _consume_parser_events(stream_parser.finish()):
                    if matched_stop is not None:
                        stopped_by_sequence = True

            # Flush any buffered non-matching stop-sequence prefix.
            if not stopped_by_sequence:
                rem_answer = stop_filter.flush()
                if rem_answer:
                    answer_parts.append(rem_answer)
                    if on_delta is not None:
                        on_delta(rem_answer, False)

            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"

            agg_done: DoneStats | None = None
            if saw_done:
                agg_done = DoneStats(
                    generated=max(sum_done_generated, total_completion_tokens),
                    prompt_tokens=len(prompt_ids),
                    prompt_ms=sum_done_prompt_ms,
                    decode_ms=sum_done_decode_ms,
                    finish=last_done_finish,
                    drafts_accepted=sum_done_drafts_accepted,
                    drafts_offered=sum_done_drafts_offered,
                    reused=sum_done_reused,
                    hits=sum_done_hits,
                    lookups=sum_done_lookups,
                )

            final_answer = "".join(answer_parts)
            final_thinking = "".join(thinking_parts)
            final_answer, final_thinking, late_repaired = repair_late_close_thinking(
                final_answer,
                final_thinking,
            )
            if late_repaired and final_thinking and reasoning_tokens == 0:
                reasoning_tokens = len(tokenizer.encode(final_thinking))
            elif final_thinking and reasoning_tokens == 0:
                reasoning_tokens = len(tokenizer.encode(final_thinking))

            cached_tok, _ = _usage_cache_fields(len(prompt_ids), agg_done)
            self.server.savings_tracker.record(
                model=self.server.config.model_id,
                prompt_tokens=len(prompt_ids),
                completion_tokens=total_completion_tokens,
                cached_tokens=cached_tok,
                source="web" if self.headers.get("X-Maya-Requested-With") == "MayaUI" else "api",
                reasoning_tokens=reasoning_tokens,
                prompt_ms=sum_done_prompt_ms,
                decode_ms=sum_done_decode_ms,
            )

            return GenerationOutcome(
                answer_text=final_answer,
                thinking_text=final_thinking,
                finish_reason=finish_reason,
                stop_sequence=matched_stop,
                prompt_tokens=len(prompt_ids),
                completion_tokens=total_completion_tokens,
                done_stats=agg_done,
                tool_calls=tool_calls,
                reasoning_tokens=reasoning_tokens,
                logprobs_content=logprobs_content,
                late_close_repaired=late_repaired,
            )
        finally:
            try:
                if live_req_id is not None:
                    tracker.finish_request(
                        live_req_id,
                        output_tokens=total_completion_tokens,
                        finish_reason=finish_reason,
                        reused=sum_done_reused,
                    )
            finally:
                if admitted:
                    self.server.supervisor.admission_gate.release()

    # -- OpenAI POST /v1/chat/completions -----------------------------------

    def _handle_chat_completions(self) -> None:
        try:
            body = self._read_json_body()
        except RequestBodyTooLargeError as exc:
            self._send_openai_error(413, str(exc), "request_too_large")
            return
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, Mapping) for m in messages):
            self._send_openai_error(400, "'messages' must be a non-empty list of objects")
            return

        try:
            snapshot = self.server.acquire_runtime_snapshot(body.get("model"))
        except EngineError as exc:
            self._send_openai_error(503, self._safe_engine_error_message(exc), "server_error", code=self._safe_engine_error_code(exc))
            return
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return

        cfg = self.server.config
        model = snapshot[4]
        stream = bool(body.get("stream", False))
        stream_opts = body.get("stream_options") if isinstance(body.get("stream_options"), Mapping) else {}
        include_usage = bool(stream_opts.get("include_usage", False))
        n_choices = _parse_int_field(body, "n", default=1, min_val=1)
        if n_choices is not None and n_choices > 1:
            self._send_openai_error(400, "multiple choices (n > 1) is not supported")
            return

        shared_defaults = self._get_shared_defaults()
        try:
            max_key = "max_completion_tokens" if "max_completion_tokens" in body and body["max_completion_tokens"] is not None else "max_tokens"
            explicit_max_new = _parse_int_field(body, max_key, default=None, min_val=1)
            configured_max_new = self._resolve_configured_max_tokens(explicit_max_new)
            default_temp = shared_defaults.get("temperature")
            temperature = _parse_float_field(
                body,
                "temperature",
                default=float(default_temp) if isinstance(default_temp, (int, float)) and not isinstance(default_temp, bool) else 0.0,
                min_val=0.0,
            )
            assert temperature is not None
            top_p = _parse_float_field(
                body,
                "top_p",
                default=float(shared_defaults["top_p"]) if isinstance(shared_defaults.get("top_p"), (int, float)) and not isinstance(shared_defaults.get("top_p"), bool) else None,
                exclusive_min=0.0,
                max_val=1.0,
            )
            top_k = _parse_int_field(
                body,
                "top_k",
                default=int(shared_defaults["top_k"]) if isinstance(shared_defaults.get("top_k"), int) and not isinstance(shared_defaults.get("top_k"), bool) else None,
                min_val=0,
            )
            min_p = _parse_float_field(
                body,
                "min_p",
                default=float(shared_defaults["min_p"]) if isinstance(shared_defaults.get("min_p"), (int, float)) and not isinstance(shared_defaults.get("min_p"), bool) else None,
                min_val=0.0,
                max_val=1.0,
            )
            seed = _parse_int_field(
                body,
                "seed",
                default=int(shared_defaults["seed"]) if isinstance(shared_defaults.get("seed"), int) and not isinstance(shared_defaults.get("seed"), bool) else None,
            )
            shared_rep = shared_defaults.get("repetition_penalty", shared_defaults.get("repeat_penalty"))
            rep_key = "repetition_penalty" if "repetition_penalty" in body else ("repeat_penalty" if "repeat_penalty" in body else "repetition_penalty")
            penalty_repeat = _parse_float_field(
                body,
                rep_key,
                default=float(shared_rep) if isinstance(shared_rep, (int, float)) and not isinstance(shared_rep, bool) and float(shared_rep) > 0 else None,
                exclusive_min=0.0,
            )
            penalty_freq = _parse_float_field(
                body,
                "frequency_penalty",
                default=float(shared_defaults["frequency_penalty"]) if isinstance(shared_defaults.get("frequency_penalty"), (int, float)) and not isinstance(shared_defaults.get("frequency_penalty"), bool) else None,
                min_val=-2.0,
                max_val=2.0,
            )
            penalty_present = _parse_float_field(
                body,
                "presence_penalty",
                default=float(shared_defaults["presence_penalty"]) if isinstance(shared_defaults.get("presence_penalty"), (int, float)) and not isinstance(shared_defaults.get("presence_penalty"), bool) else None,
                min_val=-2.0,
                max_val=2.0,
            )
            penalty_last_n = _parse_int_field(body, "penalty_last_n", default=None, min_val=0)
            stop_sequences = _parse_stop_sequences(body.get("stop"), "stop")

            enable_thinking = body.get("enable_thinking")
            if enable_thinking is not None and not isinstance(enable_thinking, bool):
                raise BadRequestError("'enable_thinking' must be a boolean")
            ablate = body.get("ablate")
            if ablate is not None and not isinstance(ablate, bool):
                raise BadRequestError("'ablate' must be a boolean")
            reasoning_effort_val = _parse_reasoning_effort_field(body, dialect=snapshot[2])
            if (
                reasoning_effort_val is None
                and enable_thinking is None
                and not isinstance(body.get("thinking"), Mapping)
                and isinstance(shared_defaults.get("reasoning_effort"), str)
            ):
                reasoning_effort_val = _parse_reasoning_effort_field(
                    {"reasoning_effort": shared_defaults["reasoning_effort"]},
                    dialect=snapshot[2],
                )
            in_thinking = bool(enable_thinking) if enable_thinking is not None else False
            if enable_thinking is None and reasoning_effort_val is not None:
                if reasoning_effort_val in ("none", "off", "disabled", "no_think", "false"):
                    in_thinking = False
                elif reasoning_effort_val:
                    in_thinking = True

            raw_budget: int | None = None
            if body.get("reasoning_budget") is not None:
                raw_budget = _parse_int_field(body, "reasoning_budget", min_val=0)
                if enable_thinking is None:
                    in_thinking = True
            elif body.get("thinking_budget") is not None:
                raw_budget = _parse_int_field(body, "thinking_budget", min_val=0)
                if enable_thinking is None:
                    in_thinking = True
            elif isinstance(body.get("thinking"), Mapping):
                tcfg = body["thinking"]
                if tcfg.get("type") == "enabled":
                    in_thinking = True
                    if tcfg.get("budget_tokens") is not None:
                        raw_budget = _parse_int_field(tcfg, "budget_tokens", min_val=0)

            answer_reserve = _parse_int_field(body, "answer_reserve", default=0, min_val=0)
            assert answer_reserve is not None
            budget_ref_max = (
                configured_max_new
                if configured_max_new is not None
                else max(1, self._resolve_effective_context(snapshot) - 8)
            )
            in_thinking, think_budget = _apply_budget_and_reserve(
                in_thinking=in_thinking,
                raw_budget=raw_budget,
                answer_reserve=answer_reserve,
                max_new=budget_ref_max,
            )
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return

        # Parse logprobs / top_logprobs (#1171), tool_choice (#1171), and keep=0 (#1619).
        want_logprobs = bool(body.get("logprobs", False))
        top_logprobs: int | None = None
        if want_logprobs:
            try:
                top_logprobs = _parse_int_field(body, "top_logprobs", default=0, min_val=0, max_val=20)
            except BadRequestError as exc:
                self._send_openai_error(400, str(exc))
                return
        keep_opt: bool | None = None
        if "keep" in body and body["keep"] is not None:
            if isinstance(body["keep"], bool):
                keep_opt = body["keep"]
            elif isinstance(body["keep"], int) and body["keep"] in (0, 1):
                keep_opt = bool(body["keep"])
            else:
                self._send_openai_error(400, "'keep' must be boolean or 0/1")
                return

        maya_resume = bool(body.get("maya_resume", False))
        maya_level_default = bool(body.get("maya_level_default", False))
        if think_budget is None and in_thinking:
            saved_tb = self.server._thinking_budget_default
            if saved_tb is not None and saved_tb > 0:
                think_budget = saved_tb
            elif saved_tb is None:
                max_lvl = self._thinking_budget_max_level()
                if max_lvl is not None and reasoning_effort_val in ("max", "xhigh", "maximum"):
                    # GLM-5.3 default-Max cap when user left Max at default vs explicitly picked Max.
                    think_budget = 16384 if maya_level_default else max_lvl

        use_loop_guard = bool(body.get("loop_guard", cfg.enable_loop_guard))
        maya_mcp_flag = body.get("maya_mcp")
        if maya_mcp_flag is not None and not isinstance(maya_mcp_flag, bool):
            self._send_openai_error(400, "'maya_mcp' must be a boolean")
            return
        is_loopback_peer = self._is_loopback_client()
        has_explicit_auth = bool(self._is_authorized() or self._request_session_owner() is not None)
        mcp_policy_ok = is_loopback_peer or (has_explicit_auth and maya_mcp_flag is True)
        allow_server_mcp = (
            self.server.mcp_manager.has_tools()
            and (maya_mcp_flag is not False)
            and mcp_policy_ok
        )
        client_tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        if allow_server_mcp:
            merged_tools, raw_offered_server_tools = self.server.mcp_manager.merge_tools_with_ownership(client_tools)
            offered_server_tools: frozenset[str] = frozenset(raw_offered_server_tools)
        else:
            merged_tools, offered_server_tools = client_tools, frozenset()
        try:
            tc_mode, tc_forced_name, tools = _parse_openai_tool_choice(body.get("tool_choice"), merged_tools)
        except BadRequestError as exc:
            self._send_openai_error(400, str(exc))
            return
        if tc_mode == "none":
            allow_server_mcp = False
            offered_server_tools = frozenset()

        render_messages: list[Mapping[str, Any]] = list(messages)
        if use_loop_guard:
            tool_loop = detect_tool_loop(messages)
            if tool_loop.detected:
                self.server.record_loop_guard_tool_repeat()
                render_messages = _inject_tool_loop_note(messages, tool_loop.note)

        raw_slot = body.get("id_slot", body.get("slot"))
        id_slot: int | None = None
        if raw_slot is not None:
            if isinstance(raw_slot, bool):
                self._send_openai_error(400, "'id_slot' must be an integer >= -1")
                return
            try:
                id_slot = int(raw_slot)
            except (TypeError, ValueError):
                self._send_openai_error(400, "'id_slot' must be an integer >= -1")
                return
            if id_slot < -1:
                self._send_openai_error(400, "'id_slot' must be an integer >= -1")
                return

        image_scope = getattr(self, "_image_scope", None)

        def _prepare_prompt_and_pictures(
            msgs: Sequence[Mapping[str, Any]],
            *,
            tools_override: list[dict[str, Any]] | None = None,
        ) -> tuple[list[int], list[tuple[int, int, int, bytes]]]:
            eff_tools_prompt = tools if tools_override is None else tools_override
            pids, mmi_pics, _img_counts, _vtok, _vexact = self._prepare_multimodal_prompt(
                msgs,
                add_generation_prompt=True,
                tools=eff_tools_prompt,
                enable_thinking=in_thinking if (enable_thinking is not None or in_thinking) else None,
                reasoning_effort=reasoning_effort_val,
                snapshot=snapshot,
                image_scope=image_scope,
            )
            return pids, mmi_pics

        try:
            prompt_ids, mmi_pictures = _prepare_prompt_and_pictures(render_messages)
        except TemplateRenderError as exc:
            self._send_openai_error(400, str(exc))
            return
        except EngineError as exc:
            self._send_openai_error(503, self._safe_engine_error_message(exc), "server_error", code=self._safe_engine_error_code(exc))
            return
        except (BadRequestError, ValueError) as exc:
            self._send_image_bad_request(exc, prefix="invalid prompt image: ")
            return

        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        def _oai_tool_call_dict(tc: ToolCall) -> dict[str, Any]:
            return {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.arguments, ensure_ascii=False, separators=(",", ":")),
                },
            }

        def _oai_finish_reason(outcome: GenerationOutcome) -> str:
            if outcome.tool_calls:
                return "tool_calls"
            if outcome.finish_reason in ("stop", "stop_sequence"):
                return "stop"
            return "length"

        _mcp_limit_note = "Stopped after reaching the server MCP tool limit."

        def _effective_tool_choice(*, forced_server_satisfied: bool) -> tuple[str, str | None]:
            """Unified post-server-tool tool_choice rule across non-streaming, OpenAI stream, and resumable stream (C5).

            Once a forced named server MCP tool S has executed, relax named-S filtering to ``auto`` so
            subsequent/final passes, streaming callbacks, and post-generation flushes do not suppress client calls C.
            """
            if (
                forced_server_satisfied
                and tc_mode == "named"
                and tc_forced_name
                and tc_forced_name in offered_server_tools
            ):
                return "auto", None
            return tc_mode, tc_forced_name

        def _strip_server_calls_for_exit(
            out: GenerationOutcome,
            *,
            mcp_mgr_ref: Any,
            hit_limit: bool,
            emit_delta_fn: Callable[[str, bool], None] | None = None,
        ) -> None:
            """Never return already-executed or over-budget server MCP calls to clients (C5)."""
            if allow_server_mcp and out.tool_calls:
                _, pending_cli = mcp_mgr_ref.partition_tool_calls(
                    out.tool_calls,
                    allowed_server_tools=offered_server_tools,
                )
                out.tool_calls = pending_cli
            if not out.tool_calls and out.finish_reason == "tool_calls":
                out.finish_reason = "stop"
                if hit_limit and not (out.answer_text or "").strip():
                    out.answer_text = _mcp_limit_note
                    if emit_delta_fn is not None:
                        emit_delta_fn(_mcp_limit_note, False)

        def _prepare_final_answer_prompt(
            msgs: Sequence[Mapping[str, Any]],
        ) -> tuple[list[int], list[tuple[int, int, int, bytes]]]:
            pids, mmi_pics, _img_counts, _vtok, _vexact = self._prepare_multimodal_prompt(
                msgs,
                add_generation_prompt=True,
                tools=client_tools,
                enable_thinking=in_thinking if (enable_thinking is not None or in_thinking) else None,
                reasoning_effort=reasoning_effort_val,
                snapshot=snapshot,
                image_scope=image_scope,
            )
            return pids, mmi_pics

        monitor_id = None

        def _run_with_vision(
            pids: Sequence[int],
            pics: Sequence[tuple[int, int, int, bytes]],
            **kwargs: Any,
        ) -> GenerationOutcome:
            nonlocal monitor_id
            round_max_new, tracker_max_tokens = self._resolve_max_new(configured_max_new, len(pids), snapshot)
            kwargs["max_new"] = round_max_new
            kwargs["tracker_max_tokens"] = tracker_max_tokens
            if configured_max_new is None and answer_reserve > 0 and kwargs.get("in_thinking"):
                r_in_think, r_budget = _apply_budget_and_reserve(
                    in_thinking=True,
                    raw_budget=kwargs.get("think_budget"),
                    answer_reserve=answer_reserve,
                    max_new=round_max_new,
                )
                kwargs["in_thinking"] = r_in_think
                kwargs["think_budget"] = r_budget
            kwargs["ablate"] = ablate
            if stream and maya_resume:
                # Each generation (including a tool follow-up) has its own
                # monitor row. Keep the same ID in live and replayed chunks.
                monitor_id = f"req_{uuid.uuid4().hex}"
                kwargs["monitor_id"] = monitor_id
            if pics:
                with stage_mmi1_temp_file(pics) as staged:
                    return self._run_generation(prompt_ids=pids, pictures_path=staged.wire_path, snapshot=snapshot, **kwargs)
            return self._run_generation(prompt_ids=pids, snapshot=snapshot, **kwargs)

        max_new = 0  # resolved per round inside _run_with_vision

        if not stream:
            try:
                cur_messages: list[Mapping[str, Any]] = list(render_messages)
                cur_pids = prompt_ids
                cur_pics = mmi_pictures
                all_mcp_results: list[dict[str, Any]] = []
                mcp_mgr = self.server.mcp_manager
                rounds = mcp_mgr.max_rounds if allow_server_mcp else 1
                calls_budget = MAX_TURN_TOOL_CALLS
                bytes_budget = MAX_TURN_TOOL_BYTES
                outcome: GenerationOutcome | None = None
                hit_mcp_limit = False
                forced_server_satisfied = False
                for round_idx in range(rounds):
                    round_tools = merged_tools if forced_server_satisfied else tools
                    outcome = _run_with_vision(
                        cur_pids,
                        cur_pics,
                        max_new=max_new,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        seed=seed,
                        penalty_repeat=penalty_repeat,
                        penalty_freq=penalty_freq,
                        penalty_present=penalty_present,
                        penalty_last_n=penalty_last_n,
                        stop_sequences=stop_sequences,
                        use_loop_guard=use_loop_guard,
                        in_thinking=in_thinking,
                        think_budget=think_budget,
                        tools=round_tools,
                        id_slot=id_slot,
                        logprobs=top_logprobs,
                        keep=keep_opt,
                    )
                    eff_tc_mode, eff_tc_name = _effective_tool_choice(
                        forced_server_satisfied=forced_server_satisfied
                    )
                    _apply_tool_choice_filter(outcome, eff_tc_mode, eff_tc_name, tools)
                    if not (allow_server_mcp and outcome.tool_calls):
                        break
                    srv_calls, cli_calls = mcp_mgr.partition_tool_calls(
                        outcome.tool_calls,
                        allowed_server_tools=offered_server_tools,
                    )
                    if not srv_calls:
                        outcome.tool_calls = cli_calls
                        break
                    if calls_budget <= 0 or bytes_budget <= 0:
                        hit_mcp_limit = True
                        outcome.tool_calls = cli_calls
                        break
                    # Execute server-configured MCP tool calls even when paired with client calls (#1044).
                    batch_res = mcp_mgr.execute_batch(
                        srv_calls,
                        allowed_server_tools=offered_server_tools,
                        remaining_calls=calls_budget,
                        remaining_bytes=bytes_budget,
                    )
                    if (
                        tc_mode == "named"
                        and tc_forced_name
                        and tc_forced_name in offered_server_tools
                        and any(tc.name == tc_forced_name for tc in srv_calls)
                    ):
                        forced_server_satisfied = True
                    calls_budget = max(0, calls_budget - len(batch_res))
                    bytes_budget = max(
                        0,
                        bytes_budget - sum(len((r.content if r.ok else (r.error or "")).encode("utf-8")) for r in batch_res),
                    )
                    all_mcp_results.extend(r.to_dict() for r in batch_res)
                    cur_messages.append(
                        {
                            "role": "assistant",
                            "content": outcome.answer_text or "",
                            "tool_calls": [_oai_tool_call_dict(tc) for tc in srv_calls],
                        }
                    )
                    for r in batch_res:
                        cur_messages.append(r.to_openai_tool_message())
                    if cli_calls:
                        # R4-1 / C5: Unify mixed server+client batch handling with both streaming modes:
                        # execute server MCP calls, retain the emitted client calls, and exit cleanly
                        # without starting an extra generation that could mutate client tool arguments.
                        outcome.tool_calls = cli_calls
                        outcome.finish_reason = "tool_calls"
                        break
                    if round_idx + 1 >= rounds:
                        # C5: Round limit reached after executing server MCP calls; run one final synthesis pass
                        # with server MCP tools excluded so the client never receives already-executed server calls.
                        hit_mcp_limit = True
                        cur_pids, cur_pics = _prepare_final_answer_prompt(cur_messages)
                        final_out = _run_with_vision(
                            cur_pids,
                            cur_pics,
                            max_new=max_new,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            seed=seed,
                            penalty_repeat=penalty_repeat,
                            penalty_freq=penalty_freq,
                            penalty_present=penalty_present,
                            penalty_last_n=penalty_last_n,
                            stop_sequences=stop_sequences,
                            use_loop_guard=use_loop_guard,
                            in_thinking=in_thinking,
                            think_budget=think_budget,
                            tools=client_tools,
                            id_slot=id_slot,
                            logprobs=top_logprobs,
                            keep=keep_opt,
                        )
                        eff_tc_mode, eff_tc_name = _effective_tool_choice(
                            forced_server_satisfied=forced_server_satisfied
                        )
                        _apply_tool_choice_filter(final_out, eff_tc_mode, eff_tc_name, tools)
                        outcome = final_out
                        break
                    next_tools = merged_tools if forced_server_satisfied else tools
                    cur_pids, cur_pics = _prepare_prompt_and_pictures(cur_messages, tools_override=next_tools)
                assert outcome is not None
                _strip_server_calls_for_exit(outcome, mcp_mgr_ref=mcp_mgr, hit_limit=hit_mcp_limit)
                outcome.mcp_results = all_mcp_results
            except EngineError as exc:
                self._send_openai_error(503, self._safe_engine_error_message(exc), "server_error", code=self._safe_engine_error_code(exc))
                return

            oai_finish = _oai_finish_reason(outcome)
            message_obj: dict[str, Any] = {
                "role": "assistant",
                "content": outcome.answer_text if (outcome.answer_text or not outcome.tool_calls) else None,
            }
            if outcome.thinking_text:
                message_obj["reasoning_content"] = outcome.thinking_text
            if outcome.tool_calls:
                message_obj["tool_calls"] = [_oai_tool_call_dict(tc) for tc in outcome.tool_calls]

            choice_obj: dict[str, Any] = {
                "index": 0,
                "message": message_obj,
                "finish_reason": oai_finish,
            }
            if want_logprobs:
                choice_obj["logprobs"] = {"content": outcome.logprobs_content}

            resp_body: dict[str, Any] = {
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [choice_obj],
                "usage": _build_openai_usage(outcome),
            }
            if outcome.mcp_results:
                resp_body["mcp_tool_results"] = outcome.mcp_results
            self._send_json(200, resp_body)
            return

        # Streaming SSE (chunked over HTTP/1.1, raw stream over HTTP/1.0).
        if maya_resume:
            try:
                job = self.server.stream_jobs.create(owner_id=self._current_owner_id())
            except StreamRegistryError as exc:
                self._send_openai_error(exc.status, str(exc), exc.code)
                return

            def _run_resumable_job() -> None:
                streamed_tc_idx = 0
                emitted_client_tc_keys: set[str] = set()
                forced_server_satisfied_r = False
                try:
                    job.append(
                        {
                            "id": cmpl_id,
                            "maya_job_id": job.job_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                            ],
                        }
                    )

                    def _job_delta(text: str, is_thinking: bool) -> None:
                        delta_obj = {"reasoning_content": text} if is_thinking else {"content": text}
                        job.append(
                            {
                                "id": cmpl_id,
                                "maya_request_id": monitor_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                        )

                    def _job_tool_call(tc: ToolCall) -> None:
                        nonlocal streamed_tc_idx
                        eff_tc_mode, eff_tc_name = _effective_tool_choice(
                            forced_server_satisfied=forced_server_satisfied_r
                        )
                        if eff_tc_mode == "none":
                            return
                        if allow_server_mcp and tc.name in offered_server_tools:
                            # 1A / C5: Never emit provisional server MCP calls as client tool_call deltas!
                            return
                        if eff_tc_mode == "named" and eff_tc_name and tc.name != eff_tc_name:
                            return
                        tc_key = str(tc.id) if tc.id else f"__obj_{id(tc)}"
                        if tc_key in emitted_client_tc_keys:
                            return
                        emitted_client_tc_keys.add(tc_key)
                        idx = streamed_tc_idx
                        streamed_tc_idx += 1
                        job.append(
                            {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [
                                                {
                                                    "index": idx,
                                                    "id": tc.id,
                                                    "type": "function",
                                                    "function": {
                                                        "name": tc.name,
                                                        "arguments": json.dumps(
                                                            tc.arguments,
                                                            ensure_ascii=False,
                                                            separators=(",", ":"),
                                                        ),
                                                    },
                                                }
                                            ]
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )

                    def _job_lp(lp_entry: dict[str, Any]) -> None:
                        if want_logprobs:
                            job.append(
                                {
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {},
                                            "logprobs": {"content": [lp_entry]},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )

                    cur_messages: list[Mapping[str, Any]] = list(render_messages)
                    cur_pids = prompt_ids
                    cur_pics = mmi_pictures
                    mcp_mgr = self.server.mcp_manager
                    rounds = mcp_mgr.max_rounds if allow_server_mcp else 1
                    calls_budget = MAX_TURN_TOOL_CALLS
                    bytes_budget = MAX_TURN_TOOL_BYTES
                    outcome: GenerationOutcome | None = None
                    hit_mcp_limit_r = False
                    for round_idx in range(rounds):
                        if job.cancel_event.is_set():
                            break
                        round_tools_r = merged_tools if forced_server_satisfied_r else tools
                        outcome = _run_with_vision(
                            cur_pids,
                            cur_pics,
                            max_new=max_new,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            min_p=min_p,
                            seed=seed,
                            penalty_repeat=penalty_repeat,
                            penalty_freq=penalty_freq,
                            penalty_present=penalty_present,
                            penalty_last_n=penalty_last_n,
                            stop_sequences=stop_sequences,
                            use_loop_guard=use_loop_guard,
                            in_thinking=in_thinking,
                            think_budget=think_budget,
                            tools=round_tools_r,
                            id_slot=id_slot,
                            logprobs=top_logprobs,
                            keep=keep_opt,
                            on_delta=_job_delta,
                            on_tool_call=_job_tool_call,
                            on_logprob=_job_lp if want_logprobs else None,
                            on_handle=job.attach_handle,
                            cancel_event=job.cancel_event,
                        )
                        eff_tc_mode_r, eff_tc_name_r = _effective_tool_choice(
                            forced_server_satisfied=forced_server_satisfied_r
                        )
                        _apply_tool_choice_filter(outcome, eff_tc_mode_r, eff_tc_name_r, tools)
                        if not (allow_server_mcp and outcome.tool_calls):
                            break
                        srv_calls, cli_calls = mcp_mgr.partition_tool_calls(
                            outcome.tool_calls,
                            allowed_server_tools=offered_server_tools,
                        )
                        if not srv_calls:
                            outcome.tool_calls = cli_calls
                            break
                        if calls_budget <= 0 or bytes_budget <= 0:
                            hit_mcp_limit_r = True
                            job.append({"id": cmpl_id, "maya_mcp": {"phase": "limit", "event": "limit", "round": round_idx + 1, "max_rounds": rounds}})
                            outcome.tool_calls = cli_calls
                            break
                        if job.cancel_event.is_set():
                            outcome.tool_calls = cli_calls
                            break
                        mcp_specs_r = getattr(mcp_mgr, "_specs", {}) or {}
                        for tc in srv_calls:
                            sp_r = mcp_specs_r.get(tc.name)
                            srv_n = sp_r.server if sp_r is not None else ""
                            tool_n = sp_r.name if sp_r is not None else tc.name
                            job.append({
                                "id": cmpl_id,
                                "maya_mcp": {
                                    "phase": "call",
                                    "event": "call",
                                    "round": round_idx + 1,
                                    "server": srv_n,
                                    "tool": tool_n,
                                    "id": tc.id,
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                },
                            })
                        if job.cancel_event.is_set():
                            outcome.tool_calls = cli_calls
                            break
                        batch_res = mcp_mgr.execute_batch(
                            srv_calls,
                            allowed_server_tools=offered_server_tools,
                            remaining_calls=calls_budget,
                            remaining_bytes=bytes_budget,
                        )
                        if (
                            tc_mode == "named"
                            and tc_forced_name
                            and tc_forced_name in offered_server_tools
                            and any(tc.name == tc_forced_name for tc in srv_calls)
                        ):
                            forced_server_satisfied_r = True
                        calls_budget = max(0, calls_budget - len(batch_res))
                        bytes_budget = max(
                            0,
                            bytes_budget - sum(len((r.content if r.ok else (r.error or "")).encode("utf-8")) for r in batch_res),
                        )
                        cur_messages.append(
                            {
                                "role": "assistant",
                                "content": outcome.answer_text or "",
                                "tool_calls": [_oai_tool_call_dict(tc) for tc in srv_calls],
                            }
                        )
                        for r in batch_res:
                            sp_r = mcp_specs_r.get(r.tool_name)
                            rd = r.to_dict()
                            res_txt = r.content if r.ok else (r.error or "")
                            job.append({
                                "id": cmpl_id,
                                "maya_mcp": {
                                    "phase": "result",
                                    "event": "result",
                                    "round": round_idx + 1,
                                    "tool": sp_r.name if sp_r is not None else r.tool_name,
                                    "chars": len(res_txt),
                                    "ms": rd.get("duration_ms"),
                                    **rd,
                                },
                            })
                            cur_messages.append(r.to_openai_tool_message())
                        if cli_calls:
                            outcome.tool_calls = cli_calls
                            break
                        if round_idx + 1 >= rounds:
                            hit_mcp_limit_r = True
                            job.append({"id": cmpl_id, "maya_mcp": {"phase": "limit", "event": "limit", "round": round_idx + 1, "max_rounds": rounds}})
                            if job.cancel_event.is_set():
                                outcome.tool_calls = []
                                break
                            cur_pids, cur_pics = _prepare_final_answer_prompt(cur_messages)
                            outcome = _run_with_vision(
                                cur_pids,
                                cur_pics,
                                max_new=max_new,
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                min_p=min_p,
                                seed=seed,
                                penalty_repeat=penalty_repeat,
                                penalty_freq=penalty_freq,
                                penalty_present=penalty_present,
                                penalty_last_n=penalty_last_n,
                                stop_sequences=stop_sequences,
                                use_loop_guard=use_loop_guard,
                                in_thinking=in_thinking,
                                think_budget=think_budget,
                                tools=client_tools,
                                id_slot=id_slot,
                                logprobs=top_logprobs,
                                keep=keep_opt,
                                on_delta=_job_delta,
                                on_tool_call=_job_tool_call,
                                on_logprob=_job_lp if want_logprobs else None,
                                on_handle=job.attach_handle,
                                cancel_event=job.cancel_event,
                            )
                            eff_tc_mode_r, eff_tc_name_r = _effective_tool_choice(
                                forced_server_satisfied=forced_server_satisfied_r
                            )
                            _apply_tool_choice_filter(outcome, eff_tc_mode_r, eff_tc_name_r, tools)
                            break
                        next_tools_r = merged_tools if forced_server_satisfied_r else tools
                        cur_pids, cur_pics = _prepare_prompt_and_pictures(cur_messages, tools_override=next_tools_r)

                    if outcome is not None:
                        _strip_server_calls_for_exit(
                            outcome,
                            mcp_mgr_ref=mcp_mgr,
                            hit_limit=hit_mcp_limit_r,
                            emit_delta_fn=_job_delta,
                        )
                        # C5: Emit any surviving client tool calls formed after streaming (e.g. forced tool_choice
                        # JSON-as-text fallback) once BEFORE emitting finish_reason="tool_calls"!
                        for pending_tc in outcome.tool_calls:
                            _job_tool_call(pending_tc)
                        if outcome.tool_calls and not emitted_client_tc_keys:
                            outcome.tool_calls = []
                            if outcome.finish_reason == "tool_calls":
                                outcome.finish_reason = "stop"
                    oai_finish = _oai_finish_reason(outcome) if outcome is not None else "stop"
                    job.append(
                        {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": oai_finish}],
                        }
                    )
                    if include_usage and outcome is not None:
                        job.append(
                            {
                                "id": cmpl_id,
                                "maya_request_id": monitor_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [],
                                "usage": _build_openai_usage(outcome),
                            }
                        )
                    job.append("[DONE]")
                except Exception as exc:
                    err_code, err_msg = self._classify_engine_error(exc)
                    job.append({"error": {"message": err_msg, "type": "server_error", "code": "engine_error", "reason": err_code}})
                    job.append("[DONE]")
                finally:
                    job.finish()

            worker = threading.Thread(target=_run_resumable_job, name=f"maya-stream-{job.job_id}", daemon=True)
            worker.start()

            self._begin_chunked_sse(extra_headers={"X-Maya-Job-Id": job.job_id})
            try:
                for chunk in job.iter_from(0):
                    self._write_sse_data(chunk)
                self._end_chunked()
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            return

        self._begin_chunked_sse()
        try:
            self._write_sse_data(
                {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                    ],
                }
            )

            streamed_tc_index = 0
            emitted_client_tc_keys_s: set[str] = set()
            forced_server_satisfied_s = False

            def _emit_delta(text: str, is_thinking: bool) -> None:
                delta_obj = {"reasoning_content": text} if is_thinking else {"content": text}
                self._write_sse_data(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                    }
                )

            def _emit_tool_call(tc: ToolCall) -> None:
                nonlocal streamed_tc_index
                eff_tc_mode, eff_tc_name = _effective_tool_choice(
                    forced_server_satisfied=forced_server_satisfied_s
                )
                if eff_tc_mode == "none":
                    return
                if allow_server_mcp and tc.name in offered_server_tools:
                    # 1A / C5: Never emit provisional server MCP calls as client tool_call deltas!
                    return
                if eff_tc_mode == "named" and eff_tc_name and tc.name != eff_tc_name:
                    return
                tc_key = str(tc.id) if tc.id else f"__obj_{id(tc)}"
                if tc_key in emitted_client_tc_keys_s:
                    return
                emitted_client_tc_keys_s.add(tc_key)
                idx = streamed_tc_index
                streamed_tc_index += 1
                self._write_sse_data(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": idx,
                                            "id": tc.id,
                                            "type": "function",
                                            "function": {
                                                "name": tc.name,
                                                "arguments": json.dumps(
                                                    tc.arguments,
                                                    ensure_ascii=False,
                                                    separators=(",", ":"),
                                                ),
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                    }
                )

            def _emit_lp(lp_entry: dict[str, Any]) -> None:
                if want_logprobs:
                    self._write_sse_data(
                        {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {},
                                    "logprobs": {"content": [lp_entry]},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )

            cur_messages_s: list[Mapping[str, Any]] = list(render_messages)
            cur_pids_s = prompt_ids
            cur_pics_s = mmi_pictures
            mcp_mgr_s = self.server.mcp_manager
            rounds_s = mcp_mgr_s.max_rounds if allow_server_mcp else 1
            calls_budget_s = MAX_TURN_TOOL_CALLS
            bytes_budget_s = MAX_TURN_TOOL_BYTES
            outcome: GenerationOutcome | None = None
            hit_mcp_limit_s = False
            for round_idx_s in range(rounds_s):
                round_tools_s = merged_tools if forced_server_satisfied_s else tools
                outcome = _run_with_vision(
                    cur_pids_s,
                    cur_pics_s,
                    max_new=max_new,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    seed=seed,
                    penalty_repeat=penalty_repeat,
                    penalty_freq=penalty_freq,
                    penalty_present=penalty_present,
                    penalty_last_n=penalty_last_n,
                    stop_sequences=stop_sequences,
                    use_loop_guard=use_loop_guard,
                    in_thinking=in_thinking,
                    think_budget=think_budget,
                    tools=round_tools_s,
                    id_slot=id_slot,
                    logprobs=top_logprobs,
                    keep=keep_opt,
                    on_delta=_emit_delta,
                    on_tool_call=_emit_tool_call,
                    on_logprob=_emit_lp if want_logprobs else None,
                )
                eff_tc_mode_s, eff_tc_name_s = _effective_tool_choice(
                    forced_server_satisfied=forced_server_satisfied_s
                )
                _apply_tool_choice_filter(outcome, eff_tc_mode_s, eff_tc_name_s, tools)
                if not (allow_server_mcp and outcome.tool_calls):
                    break
                srv_calls_s, cli_calls_s = mcp_mgr_s.partition_tool_calls(
                    outcome.tool_calls,
                    allowed_server_tools=offered_server_tools,
                )
                if not srv_calls_s:
                    outcome.tool_calls = cli_calls_s
                    break
                if calls_budget_s <= 0 or bytes_budget_s <= 0:
                    hit_mcp_limit_s = True
                    self._write_sse_data({"id": cmpl_id, "maya_mcp": {"phase": "limit", "event": "limit", "round": round_idx_s + 1, "max_rounds": rounds_s}})
                    outcome.tool_calls = cli_calls_s
                    break
                mcp_specs_s = getattr(mcp_mgr_s, "_specs", {}) or {}
                for tc in srv_calls_s:
                    sp_s = mcp_specs_s.get(tc.name)
                    srv_n = sp_s.server if sp_s is not None else ""
                    tool_n = sp_s.name if sp_s is not None else tc.name
                    self._write_sse_data({
                        "id": cmpl_id,
                        "maya_mcp": {
                            "phase": "call",
                            "event": "call",
                            "round": round_idx_s + 1,
                            "server": srv_n,
                            "tool": tool_n,
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    })
                batch_res_s = mcp_mgr_s.execute_batch(
                    srv_calls_s,
                    allowed_server_tools=offered_server_tools,
                    remaining_calls=calls_budget_s,
                    remaining_bytes=bytes_budget_s,
                )
                if (
                    tc_mode == "named"
                    and tc_forced_name
                    and tc_forced_name in offered_server_tools
                    and any(tc.name == tc_forced_name for tc in srv_calls_s)
                ):
                    forced_server_satisfied_s = True
                calls_budget_s = max(0, calls_budget_s - len(batch_res_s))
                bytes_budget_s = max(
                    0,
                    bytes_budget_s - sum(len((r.content if r.ok else (r.error or "")).encode("utf-8")) for r in batch_res_s),
                )
                cur_messages_s.append(
                    {
                        "role": "assistant",
                        "content": outcome.answer_text or "",
                        "tool_calls": [_oai_tool_call_dict(tc) for tc in srv_calls_s],
                    }
                )
                for r in batch_res_s:
                    sp_s = mcp_specs_s.get(r.tool_name)
                    rd = r.to_dict()
                    res_txt = r.content if r.ok else (r.error or "")
                    self._write_sse_data({
                        "id": cmpl_id,
                        "maya_mcp": {
                            "phase": "result",
                            "event": "result",
                            "round": round_idx_s + 1,
                            "tool": sp_s.name if sp_s is not None else r.tool_name,
                            "chars": len(res_txt),
                            "ms": rd.get("duration_ms"),
                            **rd,
                        },
                    })
                    cur_messages_s.append(r.to_openai_tool_message())
                if cli_calls_s:
                    outcome.tool_calls = cli_calls_s
                    break
                if round_idx_s + 1 >= rounds_s:
                    hit_mcp_limit_s = True
                    self._write_sse_data({"id": cmpl_id, "maya_mcp": {"phase": "limit", "event": "limit", "round": round_idx_s + 1, "max_rounds": rounds_s}})
                    cur_pids_s, cur_pics_s = _prepare_final_answer_prompt(cur_messages_s)
                    outcome = _run_with_vision(
                        cur_pids_s,
                        cur_pics_s,
                        max_new=max_new,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        seed=seed,
                        penalty_repeat=penalty_repeat,
                        penalty_freq=penalty_freq,
                        penalty_present=penalty_present,
                        penalty_last_n=penalty_last_n,
                        stop_sequences=stop_sequences,
                        use_loop_guard=use_loop_guard,
                        in_thinking=in_thinking,
                        think_budget=think_budget,
                        tools=client_tools,
                        id_slot=id_slot,
                        logprobs=top_logprobs,
                        keep=keep_opt,
                        on_delta=_emit_delta,
                        on_tool_call=_emit_tool_call,
                        on_logprob=_emit_lp if want_logprobs else None,
                    )
                    eff_tc_mode_s, eff_tc_name_s = _effective_tool_choice(
                        forced_server_satisfied=forced_server_satisfied_s
                    )
                    _apply_tool_choice_filter(outcome, eff_tc_mode_s, eff_tc_name_s, tools)
                    break
                next_tools_s = merged_tools if forced_server_satisfied_s else tools
                cur_pids_s, cur_pics_s = _prepare_prompt_and_pictures(cur_messages_s, tools_override=next_tools_s)
            assert outcome is not None
            _strip_server_calls_for_exit(
                outcome,
                mcp_mgr_ref=mcp_mgr_s,
                hit_limit=hit_mcp_limit_s,
                emit_delta_fn=_emit_delta,
            )
            # C5: Emit any surviving client tool calls formed after streaming once BEFORE finish_reason="tool_calls"!
            for pending_tc in outcome.tool_calls:
                _emit_tool_call(pending_tc)
            if outcome.tool_calls and not emitted_client_tc_keys_s:
                outcome.tool_calls = []
                if outcome.finish_reason == "tool_calls":
                    outcome.finish_reason = "stop"

            oai_finish = _oai_finish_reason(outcome)
            self._write_sse_data(
                {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": oai_finish}],
                }
            )
            if include_usage:
                self._write_sse_data(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": _build_openai_usage(outcome),
                    }
                )
            self._write_sse_data("[DONE]")
            self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except EngineError as exc:
            try:
                err_code, err_msg = self._classify_engine_error(exc)
                self._write_sse_data({"error": {"message": err_msg, "type": "server_error", "code": "engine_error", "reason": err_code}})
                self._write_sse_data("[DONE]")
                self._end_chunked()
            except OSError:
                self.close_connection = True

    def _handle_maya_stream_get(self) -> None:
        qs = parse_qs(urlsplit(self.path).query)
        job_id = (qs.get("id") or [""])[0].strip()
        raw_from = (qs.get("from") or ["0"])[0].strip()
        try:
            start_idx = int(raw_from)
        except ValueError:
            self._send_openai_error(400, "'from' must be a non-negative integer")
            return
        if start_idx < 0:
            self._send_openai_error(400, "'from' must be a non-negative integer")
            return
        if not job_id:
            self._send_openai_error(400, "'id' is required")
            return
        try:
            job = self.server.stream_jobs.get(job_id, owner_id=self._current_owner_id())
        except StreamRegistryError as exc:
            self._send_openai_error(exc.status, str(exc), exc.code)
            return
        if job is None:
            self._send_openai_error(404, f"unknown stream job: {job_id}", "not_found")
            return
        # Validate cursor & reader capacity BEFORE emitting HTTP 200 SSE headers!
        try:
            gen = job.iter_from(start_idx)
            first_item = None
            has_first = False
            try:
                first_item = next(gen)
                has_first = True
            except StopIteration:
                has_first = False
        except StreamRegistryError as exc:
            self._send_openai_error(exc.status, str(exc), exc.code)
            return
        self._begin_chunked_sse(extra_headers={"X-Maya-Job-Id": job.job_id})
        try:
            if has_first:
                self._write_sse_data(first_item)
                for chunk in gen:
                    self._write_sse_data(chunk)
            self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _handle_maya_cancel_post(self) -> None:
        try:
            body = self._read_json_body()
        except UnsupportedMediaTypeError:
            raise
        except ValueError as exc:
            self._send_openai_error(400, str(exc))
            return
        job_id = str(body.get("id") or "").strip()
        if not job_id:
            self._send_openai_error(400, "'id' is required")
            return
        try:
            cancelled = self.server.stream_jobs.cancel(job_id, owner_id=self._current_owner_id())
        except StreamRegistryError as exc:
            self._send_openai_error(exc.status, str(exc), exc.code)
            return
        self._send_json(200, {"ok": True, "id": job_id, "cancelled": cancelled})

    # -- Anthropic POST /v1/messages ----------------------------------------

    def _handle_anthropic_messages(self) -> None:
        try:
            body = self._read_json_body()
        except RequestBodyTooLargeError as exc:
            self._send_anthropic_error(413, str(exc), "request_too_large")
            return
        except ValueError as exc:
            self._send_anthropic_error(400, str(exc))
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(m, Mapping) for m in messages):
            self._send_anthropic_error(400, "'messages' must be a non-empty list of objects")
            return

        try:
            snapshot = self.server.acquire_runtime_snapshot(body.get("model"))
        except EngineError as exc:
            self._send_anthropic_error(503, self._safe_engine_error_message(exc), "api_error", code=self._safe_engine_error_code(exc))
            return
        except BadRequestError as exc:
            self._send_anthropic_error(400, str(exc))
            return

        cfg = self.server.config
        model = snapshot[4]
        stream = bool(body.get("stream", False))

        shared_defaults = self._get_shared_defaults()
        try:
            explicit_max_new = _parse_int_field(body, "max_tokens", default=None, min_val=1)
            configured_max_new = self._resolve_configured_max_tokens(explicit_max_new)
            default_temp = shared_defaults.get("temperature")
            temperature = _parse_float_field(
                body,
                "temperature",
                default=float(default_temp) if isinstance(default_temp, (int, float)) and not isinstance(default_temp, bool) else 0.0,
                min_val=0.0,
            )
            assert temperature is not None
            top_p = _parse_float_field(
                body,
                "top_p",
                default=float(shared_defaults["top_p"]) if isinstance(shared_defaults.get("top_p"), (int, float)) and not isinstance(shared_defaults.get("top_p"), bool) else None,
                exclusive_min=0.0,
                max_val=1.0,
            )
            top_k = _parse_int_field(
                body,
                "top_k",
                default=int(shared_defaults["top_k"]) if isinstance(shared_defaults.get("top_k"), int) and not isinstance(shared_defaults.get("top_k"), bool) else None,
                min_val=0,
            )
            min_p = _parse_float_field(
                body,
                "min_p",
                default=float(shared_defaults["min_p"]) if isinstance(shared_defaults.get("min_p"), (int, float)) and not isinstance(shared_defaults.get("min_p"), bool) else None,
                min_val=0.0,
                max_val=1.0,
            )
            seed = _parse_int_field(
                body,
                "seed",
                default=int(shared_defaults["seed"]) if isinstance(shared_defaults.get("seed"), int) and not isinstance(shared_defaults.get("seed"), bool) else None,
            )
            shared_rep = shared_defaults.get("repetition_penalty", shared_defaults.get("repeat_penalty"))
            rep_key = "repetition_penalty" if "repetition_penalty" in body else ("repeat_penalty" if "repeat_penalty" in body else "repetition_penalty")
            penalty_repeat = _parse_float_field(
                body,
                rep_key,
                default=float(shared_rep) if isinstance(shared_rep, (int, float)) and not isinstance(shared_rep, bool) and float(shared_rep) > 0 else None,
                exclusive_min=0.0,
            )
            penalty_freq = _parse_float_field(
                body,
                "frequency_penalty",
                default=float(shared_defaults["frequency_penalty"]) if isinstance(shared_defaults.get("frequency_penalty"), (int, float)) and not isinstance(shared_defaults.get("frequency_penalty"), bool) else None,
                min_val=-2.0,
                max_val=2.0,
            )
            penalty_present = _parse_float_field(
                body,
                "presence_penalty",
                default=float(shared_defaults["presence_penalty"]) if isinstance(shared_defaults.get("presence_penalty"), (int, float)) and not isinstance(shared_defaults.get("presence_penalty"), bool) else None,
                min_val=-2.0,
                max_val=2.0,
            )
            stop_sequences = _parse_stop_sequences(body.get("stop_sequences"), "stop_sequences")

            thinking_cfg = body.get("thinking")
            in_thinking = False
            anth_reasoning_effort: str | None = None
            raw_budget: int | None = None
            if thinking_cfg is not None:
                if not isinstance(thinking_cfg, Mapping):
                    raise BadRequestError("'thinking' must be an object")
                if thinking_cfg.get("type") == "enabled":
                    in_thinking = True
                    if thinking_cfg.get("budget_tokens") is not None:
                        raw_budget = _parse_int_field(thinking_cfg, "budget_tokens", min_val=0)
            elif isinstance(shared_defaults.get("reasoning_effort"), str):
                anth_reasoning_effort = _parse_reasoning_effort_field(
                    {"reasoning_effort": shared_defaults["reasoning_effort"]},
                    dialect=snapshot[2],
                )
                if anth_reasoning_effort and anth_reasoning_effort not in ("none", "off", "disabled", "no_think", "false"):
                    in_thinking = True
            if body.get("reasoning_budget") is not None:
                raw_budget = _parse_int_field(body, "reasoning_budget", min_val=0)
                in_thinking = True
            elif raw_budget is None and body.get("thinking_budget") is not None:
                raw_budget = _parse_int_field(body, "thinking_budget", min_val=0)
                in_thinking = True

            answer_reserve = _parse_int_field(body, "answer_reserve", default=0, min_val=0)
            assert answer_reserve is not None
            budget_ref_max = (
                configured_max_new
                if configured_max_new is not None
                else max(1, self._resolve_effective_context(snapshot) - 8)
            )
            in_thinking, think_budget = _apply_budget_and_reserve(
                in_thinking=in_thinking,
                raw_budget=raw_budget,
                answer_reserve=answer_reserve,
                max_new=budget_ref_max,
            )
            if think_budget is None and in_thinking and self.server._thinking_budget_default is not None and self.server._thinking_budget_default > 0:
                think_budget = self.server._thinking_budget_default
        except BadRequestError as exc:
            self._send_anthropic_error(400, str(exc))
            return

        full_messages: list[Mapping[str, Any]] = []
        system = body.get("system")
        if system is not None:
            full_messages.append({"role": "system", "content": _flatten_content(system)})
        full_messages.extend(messages)

        use_loop_guard = bool(body.get("loop_guard", cfg.enable_loop_guard))
        raw_tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        try:
            anth_tc_mode, anth_tc_name, tools = _parse_anthropic_tool_choice(body.get("tool_choice"), raw_tools)
        except BadRequestError as exc:
            self._send_anthropic_error(400, str(exc))
            return

        render_messages: Sequence[Mapping[str, Any]] = full_messages
        if use_loop_guard:
            tool_loop = detect_tool_loop(full_messages)
            if tool_loop.detected:
                self.server.record_loop_guard_tool_repeat()
                render_messages = _inject_tool_loop_note(full_messages, tool_loop.note)

        raw_slot = body.get("id_slot", body.get("slot"))
        id_slot: int | None = None
        if raw_slot is not None:
            if isinstance(raw_slot, bool):
                self._send_anthropic_error(400, "'id_slot' must be an integer >= -1")
                return
            try:
                id_slot = int(raw_slot)
            except (TypeError, ValueError):
                self._send_anthropic_error(400, "'id_slot' must be an integer >= -1")
                return
            if id_slot < -1:
                self._send_anthropic_error(400, "'id_slot' must be an integer >= -1")
                return

        try:
            prompt_ids, anth_pics, _img_counts, _vtok, _vexact = self._prepare_multimodal_prompt(
                render_messages,
                add_generation_prompt=True,
                tools=tools,
                enable_thinking=True if in_thinking else None,
                reasoning_effort=anth_reasoning_effort,
                snapshot=snapshot,
            )
        except EngineError as exc:
            self._send_anthropic_error(503, self._safe_engine_error_message(exc), "api_error", code=self._safe_engine_error_code(exc))
            return
        except (BadRequestError, ValueError) as exc:
            self._send_anthropic_error(400, f"invalid image block: {exc}")
            return
        max_new, tracker_max_tokens = self._resolve_max_new(configured_max_new, len(prompt_ids), snapshot)
        if configured_max_new is None and answer_reserve > 0 and in_thinking:
            in_thinking, think_budget = _apply_budget_and_reserve(
                in_thinking=True,
                raw_budget=think_budget,
                answer_reserve=answer_reserve,
                max_new=max_new,
            )
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"

        def _anthropic_stop_reason(outcome: GenerationOutcome) -> str:
            if outcome.tool_calls:
                return "tool_use"
            if outcome.finish_reason == "stop_sequence":
                return "stop_sequence"
            if outcome.finish_reason == "length":
                return "max_tokens"
            return "end_turn"

        def _run_anth_gen(**kw: Any) -> GenerationOutcome:
            kw.setdefault("tracker_max_tokens", tracker_max_tokens)
            if anth_pics:
                with stage_mmi1_temp_file(anth_pics) as staged:
                    return self._run_generation(prompt_ids=prompt_ids, pictures_path=staged.wire_path, snapshot=snapshot, **kw)
            return self._run_generation(prompt_ids=prompt_ids, snapshot=snapshot, **kw)

        if not stream:
            try:
                outcome = _run_anth_gen(
                    max_new=max_new,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    seed=seed,
                    penalty_repeat=penalty_repeat,
                    penalty_freq=penalty_freq,
                    penalty_present=penalty_present,
                    penalty_last_n=None,
                    stop_sequences=stop_sequences,
                    use_loop_guard=use_loop_guard,
                    in_thinking=in_thinking,
                    think_budget=think_budget,
                    tools=tools,
                    id_slot=id_slot,
                )
                _apply_tool_choice_filter(outcome, anth_tc_mode, anth_tc_name, tools)
            except EngineError as exc:
                self._send_anthropic_error(503, self._safe_engine_error_message(exc), "api_error", code=self._safe_engine_error_code(exc))
                return

            content_blocks: list[dict[str, Any]] = []
            if outcome.thinking_text:
                content_blocks.append({"type": "thinking", "thinking": outcome.thinking_text})
            if outcome.answer_text or not outcome.tool_calls:
                content_blocks.append({"type": "text", "text": outcome.answer_text})
            for tc in outcome.tool_calls:
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )

            self._send_json(
                200,
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": content_blocks,
                    "stop_reason": _anthropic_stop_reason(outcome),
                    "stop_sequence": outcome.stop_sequence,
                    "usage": {
                        "input_tokens": outcome.prompt_tokens,
                        "output_tokens": outcome.completion_tokens,
                        "cache_read_input_tokens": _usage_cache_fields(outcome.prompt_tokens, outcome.done_stats)[0],
                        "cache_creation_input_tokens": _usage_cache_fields(outcome.prompt_tokens, outcome.done_stats)[1],
                    },
                },
            )
            return

        # Anthropic SSE (chunked over HTTP/1.1, raw stream over HTTP/1.0).
        self._begin_chunked_sse()
        try:
            self._write_sse_event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                    },
                },
            )

            block_index = -1
            open_block_kind: str | None = None

            def _close_open_block() -> None:
                nonlocal open_block_kind
                if open_block_kind is not None:
                    self._write_sse_event(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": block_index},
                    )
                    open_block_kind = None

            def _ensure_block(kind: str) -> None:
                nonlocal block_index, open_block_kind
                if open_block_kind == kind:
                    return
                _close_open_block()
                block_index += 1
                open_block_kind = kind
                if kind == "thinking":
                    cb = {"type": "thinking", "thinking": ""}
                else:
                    cb = {"type": "text", "text": ""}
                self._write_sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": cb,
                    },
                )

            def _emit_delta(text: str, is_thinking: bool) -> None:
                if is_thinking:
                    _ensure_block("thinking")
                    self._write_sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "thinking_delta", "thinking": text},
                        },
                    )
                else:
                    _ensure_block("text")
                    self._write_sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": block_index,
                            "delta": {"type": "text_delta", "text": text},
                        },
                    )

            def _emit_tool_call(tc: ToolCall) -> None:
                nonlocal block_index
                _close_open_block()
                block_index += 1
                self._write_sse_event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": {},
                        },
                    },
                )
                self._write_sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(
                                tc.arguments,
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                        },
                    },
                )
                self._write_sse_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": block_index},
                )

            outcome = _run_anth_gen(
                max_new=max_new,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                seed=seed,
                penalty_repeat=penalty_repeat,
                penalty_freq=penalty_freq,
                penalty_present=penalty_present,
                penalty_last_n=None,
                stop_sequences=stop_sequences,
                use_loop_guard=use_loop_guard,
                in_thinking=in_thinking,
                think_budget=think_budget,
                tools=tools,
                id_slot=id_slot,
                on_delta=_emit_delta,
                on_tool_call=_emit_tool_call,
            )

            if open_block_kind is None and not outcome.tool_calls:
                _ensure_block("text")
            _close_open_block()
            self._write_sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": _anthropic_stop_reason(outcome),
                        "stop_sequence": outcome.stop_sequence,
                    },
                    "usage": {
                        "output_tokens": outcome.completion_tokens,
                        "cache_read_input_tokens": _usage_cache_fields(outcome.prompt_tokens, outcome.done_stats)[0],
                        "cache_creation_input_tokens": _usage_cache_fields(outcome.prompt_tokens, outcome.done_stats)[1],
                    },
                },
            )
            self._write_sse_event("message_stop", {"type": "message_stop"})
            self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except EngineError as exc:
            try:
                err_code, err_msg = self._classify_engine_error(exc)
                self._write_sse_event(
                    "error",
                    {"type": "error", "error": {"type": "api_error", "code": "engine_error", "reason": err_code, "message": err_msg}},
                )
                self._end_chunked()
            except OSError:
                self.close_connection = True


# ---------------------------------------------------------------------------
# MayaHTTPServer
# ---------------------------------------------------------------------------


class MayaHTTPServer(ThreadingHTTPServer):
    """Multi-threaded HTTP/1.1 server bound to ``EngineProcess``."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        engine: EngineProcess,
        *,
        config: ServeConfig | None = None,
        tokenizer: TokenizerAdapter | None = None,
        template_renderer: Callable[..., str] | None = None,
        dialect: ChatDialect | None = None,
        log_callback: Callable[[str], None] | None = None,
        initial_spec: ModelRuntimeSpec | None = None,
    ) -> None:
        self.config = config or ServeConfig()
        # Real IPv6 ThreadingHTTPServer support for IPv6 loopback binds (P0-08).
        self.address_family = socket.AF_INET6 if ":" in str(self.config.host or "") else socket.AF_INET
        self._runtime_lock = threading.RLock()
        self._runtime_generation: int = 0
        self.engine = engine
        self.tokenizer: TokenizerAdapter = tokenizer or SimpleTokenizer()
        self.dialect: ChatDialect | None = dialect
        self._custom_template_renderer = template_renderer
        self._template_renderer = self._build_template_renderer(dialect, custom_renderer=template_renderer)
        self.log_callback = log_callback
        signed_web_hashes: Mapping[str, str] | None = self.config.signed_web_hashes
        signed_locale_hashes: Mapping[str, str] | None = None
        active_rel_web_dir: Path | None = None
        signed_active_failed = False
        if signed_web_hashes is None and self.config.data_dir is not None:
            dd_path = Path(self.config.data_dir)
            # A18: Use ONE verified active-release app resolver distinguishing
            # verified_app vs app_free_release vs no_active_release vs verification_failed!
            # NEVER fall back to local web assets on corrupt/missing-key/symlink/malformed pointers.
            try:
                from ..install.manager import resolve_active_release_app_state

                app_state = resolve_active_release_app_state(
                    dd_path,
                    production=bool(self.config.production),
                    public_key=self.config.signed_app_public_key,
                )
            except Exception:
                app_state = {"status": "verification_failed", "info": None, "error": "active release resolver raised"}
            st_kind = app_state.get("status")
            if st_kind == "verified_app":
                app_info = app_state.get("info")
                if isinstance(app_info, Mapping):
                    wh = app_info.get("web_asset_hashes")
                    wd = app_info.get("web_dir")
                    lh = app_info.get("locale_asset_hashes")
                    if isinstance(wh, Mapping) and wh and wd is not None and Path(wd).is_dir() and not _is_reparse_or_symlink(Path(wd)):
                        signed_web_hashes = dict(wh)
                        active_rel_web_dir = Path(wd)
                        if isinstance(lh, Mapping) and lh:
                            signed_locale_hashes = dict(lh)
                    else:
                        signed_active_failed = True
                else:
                    signed_active_failed = True
            elif st_kind == "verification_failed":
                signed_active_failed = True
            # Only "no_active_release" and "app_free_release" permit local/static web assets.
        if not self.config.enable_web_ui or signed_active_failed:
            self.web_dir: Path | None = None
        elif self.config.web_dir is not None:
            cand = Path(self.config.web_dir)
            self.web_dir = cand if (cand.is_dir() and not _is_reparse_or_symlink(cand)) else None
        elif active_rel_web_dir is not None:
            self.web_dir = active_rel_web_dir
        else:
            self.web_dir = default_web_dir()
        if signed_active_failed or self.web_dir is None:
            self.locales_dir: Path | None = None
            self.web_asset_inventory, self._web_asset_hashes, self._web_asset_identities, self._web_signed_ok = (
                {},
                {},
                {},
                (not signed_active_failed),
            )
            self.locale_inventory, self._locale_hashes, self._locale_identities, self._locales_signed_ok = (
                {},
                {},
                {},
                (not signed_active_failed),
            )
        else:
            (
                self.web_asset_inventory,
                self._web_asset_hashes,
                self._web_asset_identities,
                self._web_signed_ok,
            ) = self._build_web_asset_inventory_with_hashes(
                self.web_dir,
                signed_web_hashes=signed_web_hashes,
            )
            cand_loc = self.web_dir.parent / "locales"
            if cand_loc.is_dir() and not _is_reparse_or_symlink(cand_loc):
                self.locales_dir = cand_loc
            elif signed_locale_hashes is None:
                from ..resources import packaged_locales_dir

                pkg_loc = packaged_locales_dir()
                self.locales_dir = pkg_loc if (pkg_loc.is_dir() and not _is_reparse_or_symlink(pkg_loc)) else None
            else:
                self.locales_dir = None
            (
                self.locale_inventory,
                self._locale_hashes,
                self._locale_identities,
                self._locales_signed_ok,
            ) = self._build_locale_inventory_with_hashes(
                self.locales_dir,
                signed_locale_hashes=signed_locale_hashes,
            )
        self.ui_ready: bool = bool(
            self._web_signed_ok
            and self._locales_signed_ok
            and self._check_ui_assets_ready(self.web_asset_inventory, locale_inventory=self.locale_inventory)
        )
        self.live_tracker = LiveRequestTracker()
        if self.config.mcp_config is not None and self.config.mcp_config_path is not None:
            raise MCPConfigError("mcp_config and mcp_config_path are mutually exclusive")
        validated_mcp_cfg = self.config.mcp_config
        if validated_mcp_cfg is None and self.config.mcp_config_path is not None:
            validated_mcp_cfg = config_store.load_mcp_config_file(self.config.mcp_config_path, dedicated=True)
        self.mcp_manager = ServerMCPManager()
        live_vision_probe = getattr(self.engine, "count_image_tokens", None)
        self.image_references = ImageReferences()
        self.vision_counter = VisionTokenCounter(
            exact_probe=(live_vision_probe if callable(live_vision_probe) else None),
            vision_info=_capture_engine_info(self.engine),
        )
        prices_store = (
            Path(self.config.settings_file).with_name("api_prices.json")
            if self.config.settings_file is not None
            else None
        )
        self._server_settings_path: Path | None = (
            Path(self.config.settings_file).with_name("server_settings.json")
            if self.config.settings_file is not None
            else None
        )
        self.savings_tracker = SavingsTracker(prices_path=prices_store)
        self.pull_manager = PullManager(models_dir=self.config.models_dir, data_dir=self.config.data_dir,
                                        configs_dir=self.config.configs_dir)
        self.session_manager = _LocalSessionManager(ttl_s=self.config.session_ttl_s)
        self.stream_jobs = _ResumableStreamRegistry()
        self._leftover_lock = threading.Lock()
        self._leftover_registry: dict[str, tuple[str, tuple[str, int, int, int, int]]] = {}
        self._context_override: int | None = None
        self._explicit_cli_context: int | None = (
            int(self.config.explicit_cli_context)
            if isinstance(self.config.explicit_cli_context, int) and self.config.explicit_cli_context >= 16
            else None
        )
        self._port_override: int | None = None
        self._thinking_budget_default: int | None = None
        self._reload_lock = threading.Lock()
        self._reload_state: dict[str, Any] | None = None
        self._reload_thread: threading.Thread | None = None
        self._loop_guard_lock = threading.Lock()
        self._loop_guard_stats: dict[str, Any] = {
            "on": bool(self.config.enable_loop_guard),
            "detected": 0,
            "penalised": 0,
            "thinking_closed": 0,
            "stopped": 0,
            "tool_repeats": 0,
            "tool_blocked": 0,
            "kept_going": 0,
            "collapsed": 0,
        }
        self._load_server_settings()
        self._update_status: dict[str, Any] = {
            "available": False,
            "busy": False,
            "supported": False,
            "current": f"v{self.config.maya_version}",
            "latest": None,
            "repo": "mw00/MayaEngine",
        }

        def _on_supervisor_commit(
            spec: ModelRuntimeSpec,
            new_engine: EngineProcess,
            new_tok: Any,
            new_dialect: Any,
            _hs: Any,
        ) -> None:
            with self._runtime_lock:
                self.engine = new_engine
                self.config.model_id = spec.model_id
                if new_tok is not None:
                    self.tokenizer = new_tok
                if new_dialect is not None:
                    self.dialect = new_dialect
                    self._template_renderer = self._build_template_renderer(new_dialect, custom_renderer=None)
                elif self._custom_template_renderer is None:
                    self._template_renderer = apply_chat_template
                self._runtime_generation += 1
            new_probe = getattr(new_engine, "count_image_tokens", None)
            self.vision_counter.invalidate_cache(
                exact_probe=(new_probe if callable(new_probe) else None),
                vision_info=_capture_engine_info(new_engine),
            )
            if isinstance(spec.config, Mapping):
                api_price = spec.config.get("api_price")
                if isinstance(api_price, Mapping):
                    self.savings_tracker.set_model_override(spec.model_id, api_price)
                else:
                    self.savings_tracker.set_model_override(spec.model_id, None)
            if hasattr(self, "models_controller"):
                self.models_controller.active_model_id = spec.model_id
                if spec.config_file:
                    self.models_controller.active_file = spec.config_file
                # Restore loaded=True on EVERY switch AND lazy supervisor commit (P0-S2).
                self.models_controller.loaded = True
            self._loaded_disk_ctx = self._read_disk_ctx(
                spec.config_file or (self.models_controller.active_file if hasattr(self, "models_controller") else None)
            )

        # Populate COMPLETE initial ModelRuntimeSpec so the very FIRST failed switch recovers cleanly (P1-01/P0-08/R6-1).
        if initial_spec is not None:
            eff_initial_spec = initial_spec
        else:
            raw_cmd = EngineSupervisor._extract_engine_command(self.engine)
            inferred_mp = ""
            for idx, tok in enumerate(raw_cmd):
                if tok in ("-m", "--model") and idx + 1 < len(raw_cmd):
                    inferred_mp = raw_cmd[idx + 1]
                    break
            raw_env = getattr(self.engine, "env", None)
            eff_initial_spec = ModelRuntimeSpec(
                model_id=self.config.model_id,
                model_path=inferred_mp,
                config_file=self.config.active_config_file or "",
                command=raw_cmd,
                env=dict(raw_env) if isinstance(raw_env, Mapping) else {},
                max_context=int(self.effective_context_override() or getattr(self.engine, "max_context", 0) or 0),
                effective_backend=EngineSupervisor._extract_effective_backend(raw_cmd, None),
            )

        self.supervisor = EngineSupervisor(
            self.engine,
            initial_spec=eff_initial_spec,
            lazy_load=bool(self.config.lazy_load),
            active_request_count=lambda: len(self.live_tracker.snapshot()["live"]["requests"]),
            on_commit=_on_supervisor_commit,
        )
        if getattr(self.engine, "_on_stderr_line", None) is None and hasattr(self.engine, "_on_stderr_line"):
            self.engine._on_stderr_line = self.supervisor.update_progress_from_log

        def _switch_via_supervisor(cfg_path: Path, cfg_data: Mapping[str, Any]) -> Any:
            target_id = str(cfg_data.get("model_id") or self.config.model_id)
            target_model_path = str(cfg_data.get("model_path") or "")
            if not self.supervisor.has_engine_factory:
                if self.config.require_control_session:
                    return False
                with self._runtime_lock:
                    self.config.model_id = target_id
                return {"ok": True, "restarts": False}
            eff_cfg = dict(cfg_data)
            eff_ctx_val = self.effective_context_override()
            if eff_ctx_val is not None:
                eff_settings = dict(eff_cfg.get("settings") or {}) if isinstance(eff_cfg.get("settings"), Mapping) else {}
                eff_settings["ctx_max"] = int(eff_ctx_val)
                eff_cfg["settings"] = eff_settings
            cfg_ctx_val: int | None = None
            raw_s = eff_cfg.get("settings")
            if isinstance(raw_s, Mapping):
                raw_c = raw_s.get("ctx_max")
                if isinstance(raw_c, int) and not isinstance(raw_c, bool) and raw_c >= 16:
                    cfg_ctx_val = int(raw_c)
            target_spec = ModelRuntimeSpec(
                model_id=target_id,
                model_path=target_model_path,
                config_file=cfg_path.name,
                env=dict(eff_cfg.get("env") or {}),
                max_context=int(eff_ctx_val or cfg_ctx_val or 0),
                config=eff_cfg,
            )
            res = self.supervisor.switch(target_spec)
            return bool(res.get("switched", True))

        def _restart_active_settings(cfg_path: Path, cfg_data: Mapping[str, Any]) -> bool:
            if not self.supervisor.has_engine_factory:
                return False
            s_map = cfg_data.get("settings") if isinstance(cfg_data.get("settings"), Mapping) else {}
            new_ctx = s_map.get("ctx_max")
            if isinstance(new_ctx, int) and not isinstance(new_ctx, bool) and new_ctx >= 16:
                if self._explicit_cli_context is not None and int(self._explicit_cli_context) != int(new_ctx):
                    self._explicit_cli_context = None
                    if self._context_override is not None:
                        self._context_override = None
                        self._save_server_settings()
                elif self._context_override is not None and int(self._context_override) != int(new_ctx):
                    self._context_override = None
                    self._save_server_settings()
            eff_ctx_val = self.effective_context_override()
            eff_cfg = dict(cfg_data)
            if eff_ctx_val is not None:
                eff_s = dict(eff_cfg.get("settings") or {}) if isinstance(eff_cfg.get("settings"), Mapping) else {}
                eff_s["ctx_max"] = int(eff_ctx_val)
                eff_cfg["settings"] = eff_s
            resolved_ctx = (
                int(eff_ctx_val)
                if eff_ctx_val is not None
                else (int(new_ctx) if isinstance(new_ctx, int) and not isinstance(new_ctx, bool) and new_ctx >= 16 else int(getattr(self.engine, "max_context", 0) or 0))
            )
            target_spec = ModelRuntimeSpec(
                model_id=str(eff_cfg.get("model_id") or self.config.model_id),
                model_path=str(eff_cfg.get("model_path") or self.supervisor.active_spec.model_path),
                config_file=cfg_path.name,
                env=dict(eff_cfg.get("env") or {}),
                max_context=resolved_ctx,
                config=eff_cfg,
            )
            return self.start_live_reload(
                target_spec,
                to_context=int(target_spec.max_context) if target_spec.max_context else None,
                reason="settings",
            )

        def _load_active_from_disk() -> Any:
            if not self.supervisor.has_engine_factory or (self.engine is not None and self.engine.is_running):
                return self.supervisor.load()
            prev_spec = self.supervisor.active_spec
            active_file = (
                (self.models_controller.active_file if hasattr(self, "models_controller") else None)
                or prev_spec.config_file
                or self.config.active_config_file
                or ""
            )
            if not active_file or self.config.configs_dir is None:
                return self.supervisor.load()
            try:
                cfg_path = self.models_controller._resolve_config_path(active_file)
                if not cfg_path.is_file() or _is_reparse_or_symlink(cfg_path):
                    return self.supervisor.load()
                cfg_data = copy.deepcopy(config_store.read_config(cfg_path, strict_scope=True).config)
            except Exception:
                return self.supervisor.load()
            s_map = cfg_data.get("settings") if isinstance(cfg_data.get("settings"), Mapping) else {}
            disk_ctx = s_map.get("ctx_max")
            if (
                isinstance(disk_ctx, int)
                and not isinstance(disk_ctx, bool)
                and disk_ctx >= 16
                and disk_ctx != self._loaded_disk_ctx
            ):
                self._explicit_cli_context = None
                if self._context_override is not None:
                    self._context_override = None
                    self._save_server_settings()
            eff_ctx_val = self.effective_context_override()
            eff_cfg = dict(cfg_data)
            if eff_ctx_val is not None:
                eff_s = dict(eff_cfg.get("settings") or {}) if isinstance(eff_cfg.get("settings"), Mapping) else {}
                eff_s["ctx_max"] = int(eff_ctx_val)
                eff_cfg["settings"] = eff_s
            resolved_ctx = (
                int(eff_ctx_val)
                if eff_ctx_val is not None
                else (int(disk_ctx) if isinstance(disk_ctx, int) and not isinstance(disk_ctx, bool) and disk_ctx >= 16 else int(prev_spec.max_context or 0))
            )
            target_spec = ModelRuntimeSpec(
                model_id=str(eff_cfg.get("model_id") or prev_spec.model_id or self.config.model_id),
                model_path=str(eff_cfg.get("model_path") or prev_spec.model_path),
                config_file=cfg_path.name,
                command=() if eff_cfg.get("model_path") else prev_spec.command,
                env=dict(eff_cfg.get("env") or {}),
                max_context=resolved_ctx,
                images=prev_spec.images,
                expected_arch=prev_spec.expected_arch,
                config=eff_cfg,
                effective_backend=prev_spec.effective_backend,
            )
            return self.supervisor.switch(target_spec)

        self._loaded_disk_ctx: int | None = self._read_disk_ctx(
            eff_initial_spec.config_file or self.config.active_config_file
        )
        self.models_controller = ModelsController(
            active_model_id=self.config.model_id,
            active_file=eff_initial_spec.config_file or self.config.active_config_file,
            configs_dir=Path(self.config.configs_dir) if self.config.configs_dir is not None else None,
            settings_file=Path(self.config.settings_file) if self.config.settings_file is not None else None,
            data_dir=Path(self.config.data_dir) if self.config.data_dir is not None else None,
            context_override_fn=self.effective_context_override,
            on_unload=self.supervisor.unload,
            on_load=_load_active_from_disk,
            on_switch=_switch_via_supervisor,
            can_restart_fn=lambda: bool(self.supervisor.has_engine_factory),
            on_settings_restart=_restart_active_settings,
        )
        self.models_controller.loaded = bool(self.supervisor.status().loaded)
        # Apply active model's per-model pricing override at startup if present (P1-C1).
        if self.models_controller.active_file and self.config.configs_dir is not None:
            try:
                cfg_p = Path(self.config.configs_dir) / self.models_controller.active_file
                if cfg_p.is_file() and not _is_reparse_or_symlink(cfg_p):
                    cfg_r = config_store.read_config(cfg_p, strict_scope=True)
                    ap = cfg_r.config.get("api_price")
                    if isinstance(ap, Mapping):
                        self.savings_tracker.set_model_override(self.config.model_id, ap)
            except Exception:
                pass
        self._serve_thread: threading.Thread | None = None
        self._handler_lock = threading.Lock()
        self._handler_threads: set[threading.Thread] = set()
        # R3-12: Bind the chosen port UNCHANGED (never silently override explicit 8080 with _port_override).
        # 1A: Bind socket BEFORE starting MCP clients, and close MCP manager cleanly on partial construction failure!
        bind_port = int(self.config.port)
        super().__init__((self.config.host, bind_port), MayaRequestHandler)
        if validated_mcp_cfg is not None:
            try:
                self.mcp_manager.load_mcp_config(
                    validated_mcp_cfg,
                    controller_port=self.bound_port,
                    client_version=self.config.maya_version,
                )
            except BaseException:
                try:
                    self.mcp_manager.close()
                finally:
                    super().server_close()
                raise

    def server_close(self) -> None:
        try:
            if hasattr(self, "pull_manager"):
                self.pull_manager.cancel()
            if hasattr(self, "mcp_manager") and self.mcp_manager is not None:
                self.mcp_manager.close()
        finally:
            super().server_close()

    @staticmethod
    def _build_template_renderer(
        dialect: ChatDialect | None,
        *,
        custom_renderer: Callable[..., str] | None = None,
    ) -> Callable[..., str]:
        # The launcher's built-in wrapper only forwards effort for NemoChonk.
        # Bind the server's dialect renderer on initial load just as on a switch.
        if custom_renderer is not None and (dialect is None or getattr(custom_renderer, "__module__", "") != "maya_app.cli"):
            return custom_renderer
        if dialect is not None:
            def _dialect_render(
                messages: Sequence[Mapping[str, Any]],
                *,
                add_generation_prompt: bool = True,
                tools: Sequence[Mapping[str, Any]] | None = None,
                enable_thinking: bool | None = None,
                reasoning_effort: str | None = None,
                chat_template: str | None = None,
            ) -> str:
                kw: dict[str, Any] = {}
                if enable_thinking is not None:
                    kw["enable_thinking"] = enable_thinking
                if reasoning_effort is not None:
                    level = reasoning_effort
                    if level in ("off", "disabled", "no_think", "false", "minimal"):
                        level = "none"
                    elif level in ("xhigh", "maximum"):
                        level = "max"
                    elif level in ("auto", "default"):
                        level = None
                    # Qwen's neutral thinking prompt is called medium in the v2
                    # dialect. Its high alias would select the xhigh instruction.
                    if dialect.name == "qwen4moe" and level == "high":
                        level = "medium"
                    if level is not None:
                        kw["reasoning_effort"] = level
                return dialect.render(
                    list(messages),
                    tools=list(tools) if tools is not None else None,
                    add_generation_prompt=add_generation_prompt,
                    template_source=chat_template,
                    **kw,
                )
            return _dialect_render
        return apply_chat_template

    @classmethod
    def _build_web_asset_inventory_with_hashes(
        cls,
        web_dir: Path | None,
        *,
        signed_web_hashes: Mapping[str, str] | None = None,
    ) -> tuple[
        dict[str, Path],
        dict[str, str],
        dict[str, tuple[tuple[int, int], tuple[int, int]]],
        bool,
    ]:
        """Authorise static web files from REQUIRED_WEB_RESOURCES, verifying signed release hashes & parent+leaf identity (A18 / P1-S4)."""
        from ..resources import REQUIRED_WEB_RESOURCES

        inv: dict[str, Path] = {}
        hashes: dict[str, str] = {}
        identities: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
        signed_ok = True
        if web_dir is None or _is_reparse_or_symlink(web_dir) or not web_dir.is_dir():
            return inv, hashes, identities, (signed_web_hashes is None)
        root = web_dir.resolve()
        for rel in REQUIRED_WEB_RESOURCES:
            cand = root / rel
            cur = root
            safe = True
            for part in Path(rel).parts:
                cur = cur / part
                if _is_reparse_or_symlink(cur):
                    safe = False
                    break
            if not safe or not cand.is_file():
                if signed_web_hashes is not None:
                    signed_ok = False
                continue
            try:
                pst = cand.parent.lstat()
                fst = cand.lstat()
                raw = cand.read_bytes()
                if len(raw) <= 0:
                    if signed_web_hashes is not None:
                        signed_ok = False
                    continue
                actual_sha = hashlib.sha256(raw).hexdigest()
                if signed_web_hashes is not None:
                    exp_sha = signed_web_hashes.get(rel)
                    if not isinstance(exp_sha, str) or not hmac.compare_digest(actual_sha, exp_sha.strip().lower()):
                        signed_ok = False
                        continue
                inv[rel] = cand
                hashes[rel] = actual_sha
                identities[rel] = (
                    (int(pst.st_dev), int(pst.st_ino)),
                    (int(fst.st_dev), int(fst.st_ino)),
                )
            except OSError:
                if signed_web_hashes is not None:
                    signed_ok = False
                continue
        return inv, hashes, identities, signed_ok

    @classmethod
    def _build_locale_inventory_with_hashes(
        cls,
        locales_dir: Path | None,
        *,
        signed_locale_hashes: Mapping[str, str] | None = None,
    ) -> tuple[
        dict[str, Path],
        dict[str, str],
        dict[str, tuple[tuple[int, int], tuple[int, int]]],
        bool,
    ]:
        """Authorise static locale JSON files from REQUIRED_LOCALE_FILES with parent+leaf identity & SHA-256 (3A)."""
        from ..resources import REQUIRED_LOCALE_FILES

        inv: dict[str, Path] = {}
        hashes: dict[str, str] = {}
        identities: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {}
        signed_ok = True
        if locales_dir is None or _is_reparse_or_symlink(locales_dir) or not locales_dir.is_dir():
            return inv, hashes, identities, (signed_locale_hashes is None)
        root = locales_dir.resolve()
        for leaf in REQUIRED_LOCALE_FILES:
            cand = root / leaf
            if _is_reparse_or_symlink(cand) or not cand.is_file():
                if signed_locale_hashes is not None:
                    signed_ok = False
                continue
            try:
                pst = cand.parent.lstat()
                fst = cand.lstat()
                raw = cand.read_bytes()
                if len(raw) <= 0:
                    if signed_locale_hashes is not None:
                        signed_ok = False
                    continue
                actual_sha = hashlib.sha256(raw).hexdigest()
                if signed_locale_hashes is not None:
                    exp_sha = signed_locale_hashes.get(leaf)
                    if not isinstance(exp_sha, str) or not hmac.compare_digest(actual_sha, exp_sha.strip().lower()):
                        signed_ok = False
                        continue
                inv[leaf] = cand
                hashes[leaf] = actual_sha
                identities[leaf] = (
                    (int(pst.st_dev), int(pst.st_ino)),
                    (int(fst.st_dev), int(fst.st_ino)),
                )
            except OSError:
                if signed_locale_hashes is not None:
                    signed_ok = False
                continue
        return inv, hashes, identities, signed_ok

    @classmethod
    def _build_web_asset_inventory(cls, web_dir: Path | None) -> dict[str, Path]:
        """Authorise static web files strictly from the COMPLETE packaged ``REQUIRED_WEB_RESOURCES`` inventory (P1-D3 / P1-S4)."""
        inv, _hashes, _idents, _ok = cls._build_web_asset_inventory_with_hashes(web_dir)
        return inv

    @staticmethod
    def _check_ui_assets_ready(
        inventory: Mapping[str, Path],
        *,
        locale_inventory: Mapping[str, Path] | None = None,
    ) -> bool:
        """Require COMPLETE packaged web/locale/manifest/font/icon/notice inventory for ``ui_ready`` (P1-D3 / 3A)."""
        from ..resources import REQUIRED_LOCALE_FILES, REQUIRED_MODEL_MANIFESTS, REQUIRED_WEB_RESOURCES, packaged_models_dir

        if not inventory:
            return False
        if not all(name in inventory for name in REQUIRED_WEB_RESOURCES):
            return False
        if locale_inventory is not None and not all(lf in locale_inventory for lf in REQUIRED_LOCALE_FILES):
            return False
        m_dir = packaged_models_dir()
        if not m_dir.is_dir() or _is_reparse_or_symlink(m_dir):
            return False
        for mid in REQUIRED_MODEL_MANIFESTS:
            mp = m_dir / mid / "manifest.json"
            if _is_reparse_or_symlink(mp) or not mp.is_file():
                return False
            try:
                if mp.stat().st_size <= 0:
                    return False
            except OSError:
                return False
        return True

    def _load_server_settings(self) -> None:
        p = self._server_settings_path
        if p is None or not p.is_file() or _is_reparse_or_symlink(p):
            return
        try:
            data = strict_json_loads(p.read_bytes())
        except (OSError, ValueError):
            return
        if not isinstance(data, Mapping):
            return
        if isinstance(data.get("context"), int) and data["context"] >= 512:
            self._context_override = int(data["context"])
        if isinstance(data.get("port"), int) and 1 <= data["port"] <= 65535:
            self._port_override = int(data["port"])
        tb = data.get("thinking_budget")
        if tb is None:
            self._thinking_budget_default = None
        elif isinstance(tb, int) and tb >= 0:
            self._thinking_budget_default = int(tb)

    def _save_server_settings(self) -> None:
        p = self._server_settings_path
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "context": self._context_override,
            "port": self._port_override,
            "thinking_budget": self._thinking_budget_default,
        }
        raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=str(p.parent))
        tmp_path = Path(tmp_name)
        try:
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            tmp_path.replace(p)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink()
            raise

    def _read_disk_ctx(self, cfg_file: str | None) -> int | None:
        if not cfg_file or self.config.configs_dir is None:
            return None
        try:
            cfg_p = Path(self.config.configs_dir) / cfg_file
            if not cfg_p.is_file() or _is_reparse_or_symlink(cfg_p):
                return None
            cfg_r = config_store.read_config(cfg_p, strict_scope=True)
            s_map = cfg_r.config.get("settings") if isinstance(cfg_r.config.get("settings"), Mapping) else {}
            val = s_map.get("ctx_max")
            if isinstance(val, int) and not isinstance(val, bool) and val >= 16:
                return int(val)
        except Exception:
            pass
        return None

    def effective_context_override(self) -> int | None:
        """Return effective live context override honoring explicit CLI > saved server_settings.json (A25)."""
        if self._explicit_cli_context is not None:
            return int(self._explicit_cli_context)
        if self._context_override is not None:
            return int(self._context_override)
        return None

    def record_loop_guard_action(self, kind: str) -> None:
        with self._loop_guard_lock:
            self._loop_guard_stats["detected"] += 1
            if kind == ACTION_PENALTY:
                self._loop_guard_stats["penalised"] += 1
            elif kind == ACTION_CLOSE_THINKING:
                self._loop_guard_stats["thinking_closed"] += 1
            elif kind == ACTION_STOP:
                self._loop_guard_stats["stopped"] += 1

    def record_loop_guard_tool_repeat(self) -> None:
        with self._loop_guard_lock:
            self._loop_guard_stats["tool_repeats"] += 1

    def get_loop_guard_stats(self) -> dict[str, Any]:
        with self._loop_guard_lock:
            return dict(self._loop_guard_stats)

    def get_reload_state(self) -> dict[str, Any] | None:
        with self._reload_lock:
            if self._reload_state is None:
                return None
            out = dict(self._reload_state)
        if out.get("state") in ("waiting", "running"):
            sup_phase = str(self.supervisor.status().phase or "")
            if sup_phase == "draining":
                out["state"] = "waiting"
            else:
                out["state"] = "running"
        return out

    def persist_active_model_context(self, ctx: int) -> None:
        """Best-effort persist of ctx_max into the active model's config JSON."""
        ctrl = getattr(self, "models_controller", None)
        if ctrl is None or ctrl.configs_dir is None or not ctrl.active_file:
            return
        with ctrl._lock:
            try:
                cfg_path = ctrl._resolve_config_path(ctrl.active_file)
                res = config_store.read_config(cfg_path, strict_scope=True)
                updated = copy.deepcopy(res.config)
                settings = dict(updated.get("settings") or {})
                settings["ctx_max"] = int(ctx)
                updated["settings"] = settings
                user_ov = dict(updated.get("user_overrides") or {})
                user_ov_s = dict(user_ov.get("settings") or {})
                user_ov_s["ctx_max"] = int(ctx)
                user_ov["settings"] = user_ov_s
                updated["user_overrides"] = user_ov
                config_store.save_config(cfg_path, updated, strict_scope=True, preserve_overrides=True)
            except Exception:
                pass

    def start_live_reload(
        self,
        target_spec: ModelRuntimeSpec,
        *,
        to_context: int | None = None,
        reason: str = "context",
    ) -> bool:
        """Start an asynchronous live supervisor reload for context or engine settings."""
        if not self.supervisor.has_engine_factory:
            return False
        started = time.time()
        cur_ctx = int(getattr(self.engine, "max_context", 0) or self.effective_context_override() or 0)
        active_reqs = len(self.live_tracker.snapshot()["live"]["requests"])
        with self._reload_lock:
            if self._reload_state and self._reload_state.get("state") in ("waiting", "running"):
                raise ModelsControlError(
                    "A model reload is already in progress.",
                    status=409,
                    code="reload_in_progress",
                )
            self._reload_state = {
                "state": "waiting" if active_reqs > 0 else "running",
                "to": to_context,
                "reason": reason,
                "context": cur_ctx,
                "started": started,
                "ended": None,
                "error": None,
            }

        def _worker() -> None:
            try:
                self.supervisor.switch(target_spec)
                new_ctx = int(getattr(self.engine, "max_context", 0) or to_context or cur_ctx)
                with self._reload_lock:
                    self._reload_state = {
                        "state": "done",
                        "to": to_context,
                        "reason": reason,
                        "context": new_ctx,
                        "started": started,
                        "ended": time.time(),
                        "error": None,
                    }
            except Exception as exc:
                with self._reload_lock:
                    self._reload_state = {
                        "state": "failed",
                        "to": to_context,
                        "reason": reason,
                        "context": int(getattr(self.engine, "max_context", 0) or cur_ctx),
                        "started": started,
                        "ended": time.time(),
                        "error": str(exc) or "the engine did not start",
                    }

        t = threading.Thread(target=_worker, name=f"maya-reload-{reason}", daemon=True)
        self._reload_thread = t
        t.start()
        return True

    def trigger_context_reload(self, ctx: int) -> bool:
        """Build target_spec for the active model at ``ctx`` and trigger live supervisor reload."""
        if not self.supervisor.has_engine_factory:
            return False
        prev_spec = self.supervisor.active_spec
        cfg_data: dict[str, Any] = {}
        cfg_file = prev_spec.config_file or (self.models_controller.active_file or "")
        if cfg_file and self.models_controller.configs_dir is not None:
            try:
                cfg_path = self.models_controller._resolve_config_path(cfg_file)
                cfg_data = copy.deepcopy(config_store.read_config(cfg_path, strict_scope=True).config)
            except Exception:
                cfg_data = copy.deepcopy(dict(prev_spec.config or {}))
        else:
            cfg_data = copy.deepcopy(dict(prev_spec.config or {}))
        s_map = dict(cfg_data.get("settings") or {}) if isinstance(cfg_data.get("settings"), Mapping) else {}
        s_map["ctx_max"] = int(ctx)
        cfg_data["settings"] = s_map
        target_spec = ModelRuntimeSpec(
            model_id=str(cfg_data.get("model_id") or prev_spec.model_id or self.config.model_id),
            model_path=str(cfg_data.get("model_path") or prev_spec.model_path),
            config_file=cfg_file,
            command=() if cfg_data.get("model_path") else prev_spec.command,
            env=dict(cfg_data.get("env") or prev_spec.env or {}),
            max_context=int(ctx),
            images=prev_spec.images,
            expected_arch=prev_spec.expected_arch,
            config=cfg_data,
            effective_backend=prev_spec.effective_backend,
        )
        return self.start_live_reload(target_spec, to_context=int(ctx), reason="context")

    def snapshot_current_runtime(self) -> _RuntimeSnapshot:
        """Atomically capture current runtime tuple and engine INFO without triggering lazy startup."""
        with self._runtime_lock:
            return _RuntimeSnapshot(
                (self.engine, self.tokenizer, self.dialect, self._template_renderer, self.config.model_id),
                generation=self._runtime_generation,
                was_running=bool(self.engine.is_running),
                engine_info=_capture_engine_info(self.engine),
            )

    def acquire_runtime_snapshot(
        self,
        requested_model: Any = None,
    ) -> _RuntimeSnapshot:
        """Wait for committed ready runtime generation OUTSIDE _runtime_lock before prompt preparation (A09 / A10 / R3-08)."""
        if self.supervisor.admissions_frozen:
            raise EngineModelTransitionError("model transition in progress; retry shortly")
        # A10: ALL concurrent lazy callers MUST wait for the committed ready runtime generation
        # (NOT merely engine.is_running, which turns True before tokenizer & runtime generation commit!).
        if self.supervisor.lazy_load:
            sup_st = self.supervisor.status()
            if not sup_st.loaded or sup_st.loading:
                if self.supervisor.admissions_frozen:
                    raise EngineModelTransitionError("model transition in progress; retry shortly")
                self.supervisor.ensure_started()
        with self._runtime_lock:
            if self.supervisor.admissions_frozen:
                raise EngineModelTransitionError("model transition in progress; retry shortly")
            snap = _RuntimeSnapshot(
                (self.engine, self.tokenizer, self.dialect, self._template_renderer, self.config.model_id),
                generation=self._runtime_generation,
                was_running=bool(self.engine.is_running),
                engine_info=_capture_engine_info(self.engine),
            )
        if requested_model is not None and str(requested_model).strip():
            req_m = str(requested_model).strip()
            active_m = snap[4]
            if req_m != active_m and req_m.lower() not in ("default", active_m.lower()):
                raise BadRequestError(
                    f"requested model {req_m!r} does not match active loaded model {active_m!r}"
                )
        return snap

    def process_request(self, request: Any, client_address: Any) -> None:
        t = threading.Thread(
            target=self._run_handler_thread,
            args=(request, client_address),
            name="maya-http-conn",
            daemon=True,
        )
        with self._handler_lock:
            self._handler_threads.add(t)
        t.start()

    def _run_handler_thread(self, request: Any, client_address: Any) -> None:
        try:
            self.process_request_thread(request, client_address)
        finally:
            with self._handler_lock:
                self._handler_threads.discard(threading.current_thread())

    @property
    def bound_port(self) -> int:
        return int(self.server_address[1])

    def render_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template: str | None = None,
    ) -> str:
        return _call_template_renderer(
            self._template_renderer,
            messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            chat_template=chat_template,
        )

    def start_background(self) -> tuple[str, int]:
        """Start serving on a background thread and return ``(host, port)``."""
        if self._serve_thread is None or not self._serve_thread.is_alive():
            self._serve_thread = threading.Thread(
                target=self.serve_forever,
                kwargs={"poll_interval": 0.05},
                name="maya-http-server",
                daemon=True,
            )
            self._serve_thread.start()
        return str(self.server_address[0]), self.bound_port

    def stop(self) -> None:
        """Stop the server, close its listening socket, and join all threads."""
        self.stream_jobs.cancel_all()
        if self._serve_thread is not None and self._serve_thread.is_alive():
            self.shutdown()
        self.server_close()
        if self._serve_thread is not None:
            self._serve_thread.join(timeout=5.0)
            self._serve_thread = None
        with self._handler_lock:
            threads = list(self._handler_threads)
        for t in threads:
            t.join(timeout=2.0)

    def __enter__(self) -> MayaHTTPServer:
        self.start_background()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def create_server(
    engine: EngineProcess,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    model_id: str = "maya-core",
    default_max_tokens: int | None = None,
    tokenizer: TokenizerAdapter | None = None,
    enable_loop_guard: bool = True,
    template_renderer: Callable[..., str] | None = None,
    dialect: ChatDialect | None = None,
    web_dir: str | Path | None = None,
    enable_web_ui: bool = True,
    api_key: str | None = None,
    control_api_key: str | None = None,
    max_body_mib: float | None = None,
    max_body_bytes: int | None = None,
    configs_dir: str | Path | None = None,
    settings_file: str | Path | None = None,
    models_dir: str | Path | None = None,
    library_file: str | Path | None = None,
    data_dir: str | Path | None = None,
    signed_web_hashes: Mapping[str, str] | None = None,
    signed_app_public_key: Any = None,
    production: bool = True,
    explicit_cli_context: int | None = None,
    lazy_load: bool = False,
    mcp_config_path: str | Path | None = None,
    mcp_config: Any = None,
    instance_token: str | None = None,
    release_key: str | None = None,
    maya_version: str | None = None,
    active_config_file: str | None = None,
    require_control_session: bool = True,
    initial_spec: ModelRuntimeSpec | None = None,
) -> MayaHTTPServer:
    """Convenience factory creating a ``MayaHTTPServer``."""
    if maya_version is None or not str(maya_version).strip():
        from .. import __version__ as _app_ver

        eff_maya_version = str(_app_ver or "2.0.4").strip() or "2.0.4"
    else:
        eff_maya_version = str(maya_version).strip()
    cfg = ServeConfig(
        host=host,
        port=port,
        model_id=model_id,
        default_max_tokens=default_max_tokens,
        enable_loop_guard=enable_loop_guard,
        web_dir=web_dir,
        enable_web_ui=enable_web_ui,
        api_key=api_key,
        control_api_key=control_api_key,
        max_body_mib=max_body_mib,
        max_body_bytes=max_body_bytes,
        configs_dir=configs_dir,
        settings_file=settings_file,
        models_dir=models_dir,
        library_file=library_file,
        data_dir=data_dir,
        signed_web_hashes=signed_web_hashes,
        signed_app_public_key=signed_app_public_key,
        production=production,
        explicit_cli_context=explicit_cli_context,
        lazy_load=lazy_load,
        mcp_config_path=mcp_config_path,
        mcp_config=mcp_config,
        instance_token=instance_token,
        release_key=release_key,
        maya_version=eff_maya_version,
        active_config_file=active_config_file,
        require_control_session=require_control_session,
    )
    return MayaHTTPServer(
        engine,
        config=cfg,
        tokenizer=tokenizer,
        template_renderer=template_renderer,
        dialect=dialect,
        initial_spec=initial_spec,
    )
