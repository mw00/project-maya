# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Clean-room server-side MCP (Model Context Protocol) manager for ``maya_app.serve`` (1A).

Allows server-configured MCP tools to execute cleanly even when the model emits
both a server MCP tool call and a client tool call in the same assistant turn
(issue #1044), strictly inside ``maya_app`` with ZERO C++ engine involvement.

Supports:
- In-process Python tool callables (for tests and local plugins)
- Stdio JSON-RPC 2.0 MCP servers (bounded reader/stderr workers, monotonic
  deadlines, ``_start_locked`` deadlock fix, minimal subprocess environment,
  ``tools/list`` ``nextCursor`` pagination)
- Streamable HTTP MCP servers (``2025-06-18``, ``Mcp-Session-Id``,
  ``MCP-Protocol-Version``, JSON + incremental UTF-8 SSE parsing, HTTP 404
  session recovery, ``DELETE`` teardown, strict SSRF + DNS rebinding guards)
- Shared ``max_result_chars`` Unicode code-point truncation cap and per-turn
  tool budgets across all transports and local handlers.

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import codecs
import http.client
import ipaddress
import json
import os
import queue
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlsplit

from ..config_store import (
    MCP_DEFAULT_MAX_RESULT_CHARS,
    MCP_DEFAULT_MAX_ROUNDS,
    MCP_DEFAULT_START_TIMEOUT_S,
    MCP_DEFAULT_TIMEOUT_S,
    MCPConfig,
    MCPConfigError,
    MCPServerConfig,
    load_mcp_config_file,
)

MCP_PROTOCOL_VERSION: str = "2025-06-18"
MCP_LEGACY_STDIO_PROTOCOL_VERSION: str = "2024-11-05"
TRUNCATION_MARKER: str = "\n[truncated]"

MAX_RPC_BYTES: int = 1024 * 1024
MAX_DISCOVERY_PAGES: int = 64
MAX_TOOLS_PER_SERVER: int = 512
MAX_DISCOVERY_BYTES: int = 4 * 1024 * 1024
MAX_CURSOR_BYTES: int = 4096
MAX_ARGS_BYTES: int = 64 * 1024
MAX_TURN_TOOL_BYTES: int = 128 * 1024
MAX_TURN_TOOL_CALLS: int = 32
MAX_STDERR_TAIL_BYTES: int = 8192
MAX_TOOL_NAME_LEN: int = 128
MAX_CONCURRENT_MCP_WORKERS: int = 8
MAX_MCP_DNS_WORKERS: int = 4

_DNS_WORKER_SEM = threading.BoundedSemaphore(MAX_MCP_DNS_WORKERS)
_CLEANUP_REAPER_SEM = threading.BoundedSemaphore(16)


def _abort_socket_now(sock: Any) -> None:
    """Immediately interrupt and close a blocking socket on Linux or Windows without waiting on call locks (C3)."""
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _spawn_bounded_reaper(fn: Callable[[], None], *, name: str) -> None:
    """Run residual teardown off the caller's deadline path under a bounded concurrency cap (C3)."""
    if not _CLEANUP_REAPER_SEM.acquire(blocking=False):
        return

    def _runner() -> None:
        try:
            fn()
        except Exception:
            pass
        finally:
            _CLEANUP_REAPER_SEM.release()

    t = threading.Thread(target=_runner, name=name, daemon=True)
    t.start()


def _remaining_budget(deadline: float, *, what: str) -> float:
    rem = deadline - time.monotonic()
    if rem <= 0.0:
        raise MCPTransportError(f"{what} timed out", code="timeout")
    return rem


def _set_socket_timeout_safe(sock: Any, timeout_s: float) -> None:
    if sock is None:
        return
    setter = getattr(sock, "settimeout", None)
    if callable(setter):
        try:
            setter(max(0.01, float(timeout_s)))
        except OSError:
            pass


def _set_response_socket_timeout(resp: Any, timeout_s: float) -> None:
    fp = getattr(resp, "fp", None)
    raw = getattr(fp, "raw", None)
    sock = getattr(raw, "_sock", None)
    _set_socket_timeout_safe(sock, timeout_s)

_SHELL_EXECUTABLES: frozenset[str] = frozenset({
    "sh", "bash", "dash", "zsh", "fish", "csh", "tcsh", "ksh",
    "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe",
    "wscript", "wscript.exe", "cscript", "cscript.exe", "mshta", "mshta.exe",
})
_DISALLOWED_WIN_EXTS: frozenset[str] = frozenset({".bat", ".cmd", ".vbs", ".js", ".jse", ".wsf", ".ps1"})
_DYNAMIC_EXEC_FLAGS: frozenset[str] = frozenset({"-c", "-e", "--eval", "-Command", "-EncodedCommand"})
_DISALLOWED_RUNNERS: frozenset[str] = frozenset({"npx", "uvx", "pipx", "bunx", "pnpx", "dlx"})


class MCPTransportError(RuntimeError):
    """Transport/protocol error carrying a safe redacted public error code."""

    def __init__(self, message: str, *, code: str = "transport_error") -> None:
        super().__init__(message)
        self.code = code


def truncate_tool_result(text: str, max_chars: int) -> tuple[str, bool]:
    """Apply Unicode code-point truncation cap with ``\\n[truncated]`` marker (1A)."""
    cap = max(1, int(max_chars))
    if len(text) <= cap:
        return text, False
    marker = TRUNCATION_MARKER
    if cap <= len(marker):
        return marker[:cap], True
    keep = max(0, cap - len(marker))
    return text[:keep] + marker, True


def _bound_error_envelope(error_text: str, max_chars: int) -> str:
    """Serialize a tool error JSON envelope bounded strictly within ``max_chars``."""
    cap = max(1, int(max_chars))
    raw_json = json.dumps({"error": error_text}, ensure_ascii=False)
    if len(raw_json) <= cap:
        return raw_json
    overhead = len(json.dumps({"error": ""}, ensure_ascii=False))
    if cap <= overhead + 4:
        return error_text[:cap]
    trimmed, _ = truncate_tool_result(error_text, max(1, cap - overhead))
    cand = json.dumps({"error": trimmed}, ensure_ascii=False)
    while len(cand) > cap and len(trimmed) > 1:
        trimmed = trimmed[: max(1, len(trimmed) - max(1, len(cand) - cap))]
        cand = json.dumps({"error": trimmed}, ensure_ascii=False)
    return cand if len(cand) <= cap else cand[:cap]


@dataclass(frozen=True)
class MCPToolSpec:
    """Description of one tool exposed by a server-configured MCP server."""

    server: str
    name: str
    description: str = ""
    parameters: Mapping[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    qualified_name: str = ""

    @property
    def exposed_name(self) -> str:
        return self.qualified_name or self.name

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.exposed_name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


@dataclass
class MCPCallResult:
    """Result of executing one server-side MCP tool call."""

    call_id: str
    tool_name: str
    server: str
    ok: bool
    content: str
    error: str | None = None
    duration_ms: float = 0.0
    truncated: bool = False
    max_result_chars: int = MCP_DEFAULT_MAX_RESULT_CHARS

    def to_openai_tool_message(self) -> dict[str, Any]:
        if self.ok:
            msg_content = self.content
        else:
            msg_content = _bound_error_envelope(self.error or self.content or "tool error", self.max_result_chars)
        return {
            "role": "tool",
            "tool_call_id": self.call_id,
            "name": self.tool_name,
            "content": msg_content,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.call_id,
            "name": self.tool_name,
            "server": self.server,
            "ok": self.ok,
            "content": self.content,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
            "truncated": bool(self.truncated),
        }


def _format_mcp_call_response(resp: Any) -> tuple[bool, str, str | None]:
    """Render a JSON-RPC ``tools/call`` result cleanly without dumping raw binary blobs (1A)."""
    if not isinstance(resp, Mapping):
        return True, str(resp), None
    is_error = bool(resp.get("isError") is True)
    content = resp.get("content")
    parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping):
                btype = str(block.get("type") or "")
                if btype == "text":
                    parts.append(str(block.get("text", "")))
                elif btype in ("image", "audio"):
                    mime = str(block.get("mimeType") or "application/octet-stream")
                    raw_b64 = block.get("data")
                    approx_bytes = (len(raw_b64) * 3 // 4) if isinstance(raw_b64, str) else 0
                    parts.append(f"[{btype}: {mime}, {approx_bytes} bytes]")
                elif btype in ("resource", "resource_link"):
                    uri = str(
                        (block.get("resource") or {}).get("uri")
                        if isinstance(block.get("resource"), Mapping)
                        else block.get("uri") or ""
                    )
                    mime = str(
                        (block.get("resource") or {}).get("mimeType")
                        if isinstance(block.get("resource"), Mapping)
                        else block.get("mimeType") or ""
                    )
                    text_val = (
                        (block.get("resource") or {}).get("text")
                        if isinstance(block.get("resource"), Mapping)
                        else None
                    )
                    if isinstance(text_val, str) and text_val:
                        parts.append(text_val)
                    else:
                        parts.append(f"[{btype}: {uri or 'unnamed'}{', ' + mime if mime else ''}]")
                else:
                    parts.append(json.dumps(block, ensure_ascii=False, separators=(",", ":")))
            else:
                parts.append(str(block))
    text_out = "\n".join(parts)
    if not text_out and "structuredContent" in resp and resp["structuredContent"] is not None:
        text_out = json.dumps(resp["structuredContent"], ensure_ascii=False, separators=(",", ":"))
    elif not text_out and not isinstance(content, list):
        text_out = json.dumps(resp, ensure_ascii=False, separators=(",", ":"))
    if is_error:
        return False, "", (text_out or "MCP tool returned isError=true")
    return True, text_out, None


def _parse_tools_list_page(
    server_name: str,
    resp: Any,
    seen_names: set[str],
) -> tuple[list[MCPToolSpec], str | None]:
    """Validate one ``tools/list`` page and extract optional opaque ``nextCursor`` (1A)."""
    if not isinstance(resp, Mapping):
        raise MCPTransportError(f"MCP server {server_name!r} returned non-object tools/list result", code="protocol_error")
    tools_raw = resp.get("tools")
    if tools_raw is None:
        tools_raw = []
    if not isinstance(tools_raw, list):
        raise MCPTransportError(f"MCP server {server_name!r} returned non-list tools", code="protocol_error")
    specs: list[MCPToolSpec] = []
    for item in tools_raw:
        if not isinstance(item, Mapping):
            raise MCPTransportError(f"MCP server {server_name!r} returned invalid tool entry", code="protocol_error")
        tname = item.get("name")
        if not isinstance(tname, str) or not tname.strip() or len(tname) > MAX_TOOL_NAME_LEN:
            raise MCPTransportError(f"MCP server {server_name!r} returned invalid tool name", code="protocol_error")
        tname = tname.strip()
        if tname in seen_names:
            raise MCPTransportError(f"MCP server {server_name!r} returned duplicate tool {tname!r}", code="protocol_error")
        seen_names.add(tname)
        schema = item.get("inputSchema")
        if schema is None:
            schema_obj: Mapping[str, Any] = {"type": "object", "properties": {}}
        elif isinstance(schema, Mapping):
            stype = schema.get("type")
            if stype is not None and stype != "object":
                raise MCPTransportError(
                    f"MCP server {server_name!r} tool {tname!r} inputSchema must be object",
                    code="protocol_error",
                )
            schema_obj = dict(schema)
        else:
            raise MCPTransportError(
                f"MCP server {server_name!r} tool {tname!r} has non-object inputSchema",
                code="protocol_error",
            )
        specs.append(
            MCPToolSpec(
                server=server_name,
                name=tname,
                description=str(item.get("description") or ""),
                parameters=schema_obj,
            )
        )
    next_cursor: str | None = None
    if "nextCursor" in resp and resp["nextCursor"] is not None:
        nc = resp["nextCursor"]
        if not isinstance(nc, str) or not nc or len(nc.encode("utf-8")) > MAX_CURSOR_BYTES:
            raise MCPTransportError(
                f"MCP server {server_name!r} returned invalid nextCursor",
                code="protocol_error",
            )
        next_cursor = nc
    return specs, next_cursor


def _build_minimal_stdio_env(extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Construct a minimal clean platform environment for local stdio MCP servers (1A)."""
    env: dict[str, str] = {}
    if os.name == "nt":
        for k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA"):
            v = os.environ.get(k)
            if v:
                env[k] = v
        sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        env["PATH"] = os.environ.get("PATH") or f"{sys_root}\\System32;{sys_root}"
    else:
        env["PATH"] = os.environ.get("PATH") or "/usr/local/bin:/usr/bin:/bin"
        for k in ("HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR"):
            v = os.environ.get(k)
            if v:
                env[k] = v
        env.setdefault("TMPDIR", tempfile.gettempdir())
    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env


def _validate_stdio_command(argv: Sequence[str]) -> list[str]:
    """Validate executable and arguments before spawning a local stdio MCP server (1A)."""
    if not argv:
        raise MCPTransportError("empty MCP stdio command", code="policy_error")
    cmd_list = [str(a) for a in argv]
    exe_raw = cmd_list[0].strip()
    if not exe_raw:
        raise MCPTransportError("empty MCP stdio executable", code="policy_error")
    base_low = Path(exe_raw).name.lower()
    if base_low in _SHELL_EXECUTABLES or base_low in _DISALLOWED_RUNNERS:
        raise MCPTransportError(f"disallowed MCP stdio command wrapper {base_low!r}", code="policy_error")
    if os.name == "nt" and Path(exe_raw).suffix.lower() in _DISALLOWED_WIN_EXTS:
        raise MCPTransportError("disallowed Windows script/batch file for MCP stdio server", code="policy_error")
    for tok in cmd_list[1:]:
        if tok in _DYNAMIC_EXEC_FLAGS and base_low.startswith(("python", "node", "ruby", "perl")):
            raise MCPTransportError(f"disallowed dynamic evaluation switch {tok!r} in MCP command", code="policy_error")
    if os.path.sep in exe_raw or (os.path.altsep and os.path.altsep in exe_raw):
        exe_path = Path(exe_raw)
        if not exe_path.is_file():
            raise MCPTransportError("MCP stdio executable does not exist", code="start_failed")
        cmd_list[0] = str(exe_path)
    else:
        search_path = os.environ.get("PATH") or ("/usr/local/bin:/usr/bin:/bin" if os.name != "nt" else "")
        resolved = shutil.which(exe_raw, path=search_path)
        if not resolved:
            raise MCPTransportError(f"MCP stdio executable {exe_raw!r} not found in trusted PATH", code="start_failed")
        cmd_list[0] = resolved
    return cmd_list


class _StdioMCPClient:
    """Hardened JSON-RPC 2.0 over stdio client for a local MCP server subprocess (1A)."""

    transport = "stdio"

    def __init__(
        self,
        name: str,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = MCP_DEFAULT_TIMEOUT_S,
        start_timeout: float = MCP_DEFAULT_START_TIMEOUT_S,
        client_version: str = "2.0.4",
    ) -> None:
        self.name = name
        self.command = [str(c) for c in command]
        self.env = dict(env or {})
        self.timeout = max(0.2, float(timeout))
        self.start_timeout = max(0.2, float(start_timeout))
        self.client_version = client_version
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_q: queue.Queue[tuple[str, Any]] | None = None
        self._stop_event: threading.Event | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._write_thread: threading.Thread | None = None
        self._active_write_wake: threading.Event | None = None
        self._stderr_tail: deque[bytes] = deque()
        self._stderr_tail_bytes = 0
        self._next_id = 1
        self._tools: list[MCPToolSpec] = []
        self._server_has_tools_cap = True
        self._protocol_version = MCP_PROTOCOL_VERSION

    def _abort_active_proc_now(self) -> None:
        """Immediately wake in-flight stdio waits and kill live child without waiting for ``self._lock`` (C3)."""
        with self._state_lock:
            proc = self._proc
            stop_ev = self._stop_event
            out_q = self._stdout_q
            wake_ev = self._active_write_wake
        if stop_ev is not None:
            stop_ev.set()
        if wake_ev is not None:
            wake_ev.set()
        if out_q is not None:
            try:
                out_q.put_nowait(("closed", None))
            except queue.Full:
                try:
                    out_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    out_q.put_nowait(("closed", None))
                except queue.Full:
                    pass
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass

    def start(self, *, deadline: float | None = None) -> list[MCPToolSpec]:
        eff_deadline = deadline if deadline is not None else (time.monotonic() + self.start_timeout)
        rem = _remaining_budget(eff_deadline, what=f"MCP server {self.name!r} start")
        if not self._lock.acquire(timeout=rem):
            raise MCPTransportError(f"MCP server {self.name!r} lock wait timed out", code="timeout")
        try:
            return self._start_locked(deadline=eff_deadline)
        finally:
            self._lock.release()

    def _start_locked(self, *, deadline: float) -> list[MCPToolSpec]:
        _remaining_budget(deadline, what=f"MCP server {self.name!r} start")
        if self._proc is None or self._proc.poll() is not None:
            self._close_proc_locked(deadline=deadline)
            argv = _validate_stdio_command(self.command)
            clean_env = _build_minimal_stdio_env(self.env)
            try:
                proc = subprocess.Popen(
                    argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    shell=False,
                    close_fds=(os.name != "nt"),
                    env=clean_env,
                )
            except OSError as exc:
                raise MCPTransportError(f"failed to start MCP server {self.name!r}: {exc}", code="start_failed") from exc

            out_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=256)
            stop_ev = threading.Event()
            with self._state_lock:
                self._proc = proc
                self._stdout_q = out_q
                self._stop_event = stop_ev
            self._stderr_tail.clear()
            self._stderr_tail_bytes = 0

            def _put_abortable(q: queue.Queue[tuple[str, Any]], item: tuple[str, Any], ev: threading.Event) -> bool:
                while not ev.is_set():
                    try:
                        q.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            def _read_stdout_loop(stream: Any, q: queue.Queue[tuple[str, Any]], ev: threading.Event) -> None:
                try:
                    while not ev.is_set():
                        raw = stream.readline(MAX_RPC_BYTES + 1)
                        if ev.is_set():
                            return
                        if not raw:
                            _put_abortable(q, ("eof", None), ev)
                            return
                        if len(raw) > MAX_RPC_BYTES and not raw.endswith(b"\n"):
                            _put_abortable(q, ("overflow", None), ev)
                            return
                        if not _put_abortable(q, ("line", raw), ev):
                            return
                except Exception as exc:
                    if not ev.is_set():
                        _put_abortable(q, ("err", exc), ev)
                finally:
                    if ev.is_set():
                        try:
                            stream.close()
                        except (OSError, ValueError):
                            pass

            def _drain_stderr_loop(stream: Any, ev: threading.Event) -> None:
                try:
                    while not ev.is_set():
                        chunk = stream.read(4096)
                        if not chunk or ev.is_set():
                            return
                        self._stderr_tail.append(chunk)
                        self._stderr_tail_bytes += len(chunk)
                        while self._stderr_tail_bytes > MAX_STDERR_TAIL_BYTES and self._stderr_tail:
                            dropped = self._stderr_tail.popleft()
                            self._stderr_tail_bytes -= len(dropped)
                except Exception:
                    return
                finally:
                    if ev.is_set():
                        try:
                            stream.close()
                        except (OSError, ValueError):
                            pass

            self._reader_thread = threading.Thread(
                target=_read_stdout_loop,
                args=(proc.stdout, out_q, stop_ev),
                name=f"mcp-stdio-out-{self.name}",
                daemon=True,
            )
            self._stderr_thread = threading.Thread(
                target=_drain_stderr_loop,
                args=(proc.stderr, stop_ev),
                name=f"mcp-stdio-err-{self.name}",
                daemon=True,
            )
            self._reader_thread.start()
            self._stderr_thread.start()

            try:
                init_res = self._rpc_locked(
                    "initialize",
                    {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "maya-app", "version": self.client_version},
                    },
                    deadline=deadline,
                )
                if not isinstance(init_res, Mapping):
                    raise MCPTransportError("invalid initialize response", code="protocol_error")
                neg_ver = str(init_res.get("protocolVersion") or "").strip()
                if neg_ver not in (MCP_PROTOCOL_VERSION, MCP_LEGACY_STDIO_PROTOCOL_VERSION):
                    raise MCPTransportError(
                        f"unsupported MCP protocolVersion {neg_ver!r}",
                        code="protocol_error",
                    )
                self._protocol_version = neg_ver
                caps = init_res.get("capabilities")
                if caps is not None and not isinstance(caps, Mapping):
                    raise MCPTransportError("invalid capabilities in initialize response", code="protocol_error")
                if isinstance(caps, Mapping) and caps and "tools" not in caps:
                    self._server_has_tools_cap = False
                elif isinstance(caps, Mapping) and "tools" in caps and caps["tools"] is False:
                    self._server_has_tools_cap = False
                else:
                    self._server_has_tools_cap = True
                self._notify_locked("notifications/initialized", {}, deadline=deadline)
            except Exception:
                self._close_proc_locked(deadline=deadline)
                raise

        if not self._server_has_tools_cap:
            self._tools = []
            return []

        specs = self._discover_tools_locked(deadline=deadline)
        self._tools = specs
        return list(specs)

    def _discover_tools_locked(self, *, deadline: float) -> list[MCPToolSpec]:
        all_specs: list[MCPToolSpec] = []
        seen_names: set[str] = set()
        seen_cursors: set[str] = set()
        cursor: str | None = None
        total_bytes = 0
        for _page in range(MAX_DISCOVERY_PAGES):
            params: dict[str, Any] = {} if cursor is None else {"cursor": cursor}
            resp, nbytes = self._rpc_locked_with_size("tools/list", params, deadline=deadline)
            total_bytes += nbytes
            if total_bytes > MAX_DISCOVERY_BYTES:
                raise MCPTransportError("tools/list discovery exceeded byte budget", code="protocol_error")
            page_specs, next_cursor = _parse_tools_list_page(self.name, resp, seen_names)
            all_specs.extend(page_specs)
            if len(all_specs) > MAX_TOOLS_PER_SERVER:
                raise MCPTransportError("tools/list exceeded maximum tool count", code="protocol_error")
            if next_cursor is None:
                return all_specs
            if next_cursor in seen_cursors:
                raise MCPTransportError("tools/list returned repeated pagination cursor", code="protocol_error")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        raise MCPTransportError("tools/list exceeded maximum pagination pages", code="protocol_error")

    def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        deadline: float | None = None,
    ) -> tuple[bool, str, str | None]:
        eff_deadline = deadline if deadline is not None else (time.monotonic() + self.timeout)
        rem = _remaining_budget(eff_deadline, what=f"MCP server {self.name!r} lock wait")
        if not self._lock.acquire(timeout=rem):
            raise MCPTransportError(f"MCP server {self.name!r} timed out waiting for lock", code="timeout")
        try:
            if self._proc is None or self._proc.poll() is not None:
                # 1A deadlock fix: call _start_locked (never self.start()!) while holding self._lock!
                self._start_locked(deadline=eff_deadline)
            resp = self._rpc_locked(
                "tools/call",
                {"name": tool_name, "arguments": dict(arguments)},
                deadline=eff_deadline,
            )
            return _format_mcp_call_response(resp)
        finally:
            self._lock.release()

    def close(self, *, deadline: float | None = None) -> None:
        # C3: Interrupt in-flight pipe/queue waits and kill child immediately WITHOUT blocking on self._lock!
        self._abort_active_proc_now()
        lock_wait = (
            max(0.01, min(0.25, deadline - time.monotonic()))
            if deadline is not None
            else 0.5
        )
        if not self._lock.acquire(timeout=lock_wait):
            return
        try:
            self._close_proc_locked(deadline=deadline)
        finally:
            self._lock.release()

    def _close_proc_locked(self, *, deadline: float | None = None) -> None:
        with self._state_lock:
            stop_ev = self._stop_event
            out_q = self._stdout_q
            proc = self._proc
            reader = self._reader_thread
            err_t = self._stderr_thread
            write_t = self._write_thread
            wake_ev = self._active_write_wake
            self._stop_event = None
            self._proc = None
            self._stdout_q = None
            self._reader_thread = None
            self._stderr_thread = None
            self._write_thread = None
            self._active_write_wake = None
        if stop_ev is not None:
            stop_ev.set()
        if wake_ev is not None:
            wake_ev.set()
        if out_q is not None:
            while True:
                try:
                    out_q.get_nowait()
                except queue.Empty:
                    break

        cur_t = threading.current_thread()

        def _residual_reap(
            p: subprocess.Popen[bytes] | None,
            wt: threading.Thread | None,
            rt: threading.Thread | None,
            et: threading.Thread | None,
            closed_stdin: bool,
            closed_stdout: bool,
            closed_stderr: bool,
        ) -> None:
            if p is not None and p.poll() is None:
                try:
                    p.kill()
                except OSError:
                    pass
                try:
                    p.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            for t in (wt, rt, et):
                if t is not None and t.is_alive():
                    t.join(timeout=0.3)
            # C3: Never call BufferedWriter/BufferedReader.close() while its worker thread still holds the buffer lock.
            if p is not None:
                if p.stdin is not None and not closed_stdin and (wt is None or not wt.is_alive()):
                    try:
                        p.stdin.close()
                    except (OSError, ValueError):
                        pass
                if p.stdout is not None and not closed_stdout and (rt is None or not rt.is_alive()):
                    try:
                        p.stdout.close()
                    except (OSError, ValueError):
                        pass
                if p.stderr is not None and not closed_stderr and (et is None or not et.is_alive()):
                    try:
                        p.stderr.close()
                    except (OSError, ValueError):
                        pass

        if proc is not None and proc.poll() is None:
            rem_sync = (deadline - time.monotonic()) if deadline is not None else 0.6
            if rem_sync <= 0.04:
                try:
                    proc.kill()
                except OSError:
                    pass
                _spawn_bounded_reaper(
                    lambda: _residual_reap(proc, write_t, reader, err_t, False, False, False),
                    name=f"mcp-stdio-reap-{self.name}",
                )
                return
            try:
                proc.terminate()
            except OSError:
                pass
            wait1 = min(0.15, max(0.01, rem_sync * 0.4))
            try:
                proc.wait(timeout=wait1)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                rem_after_kill = (deadline - time.monotonic()) if deadline is not None else 0.3
                if rem_after_kill > 0.02:
                    try:
                        proc.wait(timeout=min(0.15, rem_after_kill * 0.5))
                    except subprocess.TimeoutExpired:
                        pass

        # C3: Charge synchronous join/close strictly to remaining caller deadline; NEVER synchronously close
        # buffered stdout/stderr/stdin while their threads are still alive holding the buffer lock.
        rem_left = (deadline - time.monotonic()) if deadline is not None else 0.5
        if rem_left <= 0.02:
            if proc is not None or any(
                t is not None and t is not cur_t and t.is_alive() for t in (write_t, reader, err_t)
            ):
                _spawn_bounded_reaper(
                    lambda: _residual_reap(proc, write_t, reader, err_t, False, False, False),
                    name=f"mcp-stdio-reap-{self.name}",
                )
            return

        if write_t is not None and write_t is not cur_t and write_t.is_alive():
            write_t.join(timeout=min(0.08, max(0.01, rem_left * 0.25)))

        closed_stdin = False
        if proc is not None and proc.stdin is not None:
            if write_t is None or write_t is cur_t or not write_t.is_alive():
                try:
                    proc.stdin.close()
                except (OSError, ValueError):
                    pass
                closed_stdin = True
        elif proc is None or proc.stdin is None:
            closed_stdin = True

        for t in (reader, err_t):
            if t is not None and t is not cur_t and t.is_alive():
                rem_j = (deadline - time.monotonic()) if deadline is not None else 0.2
                if rem_j <= 0.02:
                    break
                t.join(timeout=min(0.08, max(0.005, rem_j * 0.3)))

        closed_stdout = False
        closed_stderr = False
        if proc is not None:
            if proc.stdout is None:
                closed_stdout = True
            elif reader is None or reader is cur_t or not reader.is_alive():
                try:
                    proc.stdout.close()
                except (OSError, ValueError):
                    pass
                closed_stdout = True
            if proc.stderr is None:
                closed_stderr = True
            elif err_t is None or err_t is cur_t or not err_t.is_alive():
                try:
                    proc.stderr.close()
                except (OSError, ValueError):
                    pass
                closed_stderr = True
        else:
            closed_stdout = True
            closed_stderr = True

        need_bg = (
            (proc is not None and (proc.poll() is None or not (closed_stdin and closed_stdout and closed_stderr)))
            or any(t is not None and t is not cur_t and t.is_alive() for t in (write_t, reader, err_t))
        )
        if need_bg:
            _spawn_bounded_reaper(
                lambda: _residual_reap(
                    proc, write_t, reader, err_t, closed_stdin, closed_stdout, closed_stderr
                ),
                name=f"mcp-stdio-reap-{self.name}",
            )

    def _write_json_line_locked(self, payload: Mapping[str, Any], *, deadline: float) -> None:
        stop_ev = self._stop_event
        if self._proc is None or self._proc.stdin is None or (stop_ev is not None and stop_ev.is_set()):
            raise MCPTransportError(f"MCP server {self.name!r} is not running", code="connection_failed")
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            self._close_proc_locked(deadline=deadline)
            raise MCPTransportError(f"MCP server {self.name!r} write timed out", code="timeout")
        data = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        stdin_stream = self._proc.stdin
        done_ev = threading.Event()
        wake_ev = threading.Event()
        err_box: list[BaseException] = []

        def _do_write() -> None:
            try:
                stdin_stream.write(data)
                stdin_stream.flush()
            except BaseException as exc:
                err_box.append(exc)
            finally:
                done_ev.set()
                wake_ev.set()
                if stop_ev is not None and stop_ev.is_set():
                    try:
                        stdin_stream.close()
                    except (OSError, ValueError):
                        pass

        wt = threading.Thread(target=_do_write, name=f"mcp-stdio-in-{self.name}", daemon=True)
        with self._state_lock:
            self._write_thread = wt
            self._active_write_wake = wake_ev
            if self._stop_event is None or self._stop_event.is_set():
                wake_ev.set()
        wt.start()
        try:
            rem_wait = max(0.0, deadline - time.monotonic())
            wake_ev.wait(timeout=rem_wait)
        finally:
            with self._state_lock:
                if self._active_write_wake is wake_ev:
                    self._active_write_wake = None

        if stop_ev is not None and stop_ev.is_set():
            self._close_proc_locked(deadline=deadline)
            raise MCPTransportError(f"MCP server {self.name!r} closed during write", code="connection_failed")
        if not done_ev.is_set():
            self._close_proc_locked(deadline=deadline)
            raise MCPTransportError(f"MCP server {self.name!r} write timed out", code="timeout")
        rem_join = max(0.0, deadline - time.monotonic())
        if rem_join > 0.0:
            wt.join(timeout=min(0.05, rem_join))
        with self._state_lock:
            if self._write_thread is wt:
                self._write_thread = None
        if err_box:
            self._close_proc_locked(deadline=deadline)
            raise MCPTransportError(f"MCP server {self.name!r} write failed", code="connection_failed") from err_box[0]

    def _notify_locked(self, method: str, params: Mapping[str, Any], *, deadline: float) -> None:
        self._write_json_line_locked({"jsonrpc": "2.0", "method": method, "params": dict(params)}, deadline=deadline)

    def _rpc_locked(self, method: str, params: Mapping[str, Any], *, deadline: float) -> Any:
        res, _ = self._rpc_locked_with_size(method, params, deadline=deadline)
        return res

    def _rpc_locked_with_size(
        self,
        method: str,
        params: Mapping[str, Any],
        *,
        deadline: float,
    ) -> tuple[Any, int]:
        stop_ev = self._stop_event
        if self._proc is None or self._proc.stdin is None or self._stdout_q is None:
            raise MCPTransportError(f"MCP server {self.name!r} is not running", code="connection_failed")
        req_id = self._next_id
        self._next_id += 1
        self._write_json_line_locked(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": dict(params)},
            deadline=deadline,
        )
        bytes_consumed = 0
        while True:
            if stop_ev is not None and stop_ev.is_set():
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError(f"MCP server {self.name!r} closed", code="connection_failed")
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError(f"MCP server {self.name!r} timed out on {method}", code="timeout")
            try:
                kind, item = self._stdout_q.get(timeout=min(rem, 0.2))
            except queue.Empty:
                continue
            if kind == "closed":
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError(f"MCP server {self.name!r} closed", code="connection_failed")
            if kind == "eof":
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError(f"MCP server {self.name!r} closed stdout", code="connection_failed")
            if kind == "overflow":
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError(f"MCP server {self.name!r} exceeded line byte limit", code="protocol_error")
            if kind == "err":
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError(f"MCP server {self.name!r} read failed", code="connection_failed")
            raw_line: bytes = item
            bytes_consumed += len(raw_line)
            if bytes_consumed > MAX_RPC_BYTES * 2:
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError("MCP RPC exchange exceeded byte budget", code="protocol_error")
            try:
                line_text = raw_line.decode("utf-8", errors="strict").strip()
            except UnicodeDecodeError as exc:
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError("MCP server emitted invalid UTF-8", code="protocol_error") from exc
            if not line_text:
                continue
            try:
                obj = json.loads(line_text)
            except json.JSONDecodeError as exc:
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError("MCP server emitted invalid JSON", code="protocol_error") from exc
            if not isinstance(obj, Mapping) or obj.get("jsonrpc") != "2.0":
                self._close_proc_locked(deadline=deadline)
                raise MCPTransportError("MCP server emitted invalid JSON-RPC 2.0 frame", code="protocol_error")
            # Handle inbound server requests (has BOTH method and id) without confusing with our response!
            if "method" in obj:
                if "id" in obj and obj["id"] is not None:
                    in_method = str(obj.get("method") or "")
                    if in_method == "ping":
                        self._write_json_line_locked({"jsonrpc": "2.0", "id": obj["id"], "result": {}}, deadline=deadline)
                    else:
                        self._write_json_line_locked(
                            {
                                "jsonrpc": "2.0",
                                "id": obj["id"],
                                "error": {"code": -32601, "message": "Method not found"},
                            },
                            deadline=deadline,
                        )
                continue
            if obj.get("id") != req_id:
                continue
            has_res = "result" in obj
            has_err = "error" in obj and obj["error"] is not None
            if has_res == has_err:
                raise MCPTransportError("JSON-RPC response must contain exactly one of result or error", code="protocol_error")
            if has_err:
                err = obj["error"]
                msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
                raise MCPTransportError(f"MCP error from {self.name!r}: {msg}", code="tool_error")
            return obj.get("result"), len(raw_line)


def _is_prohibited_ip(ip_str: str, *, allow_loopback: bool) -> bool:
    """Return True if an IP address is disallowed for SSRF protection (1A)."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback:
        return not allow_loopback
    if ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        return True
    return not ip.is_global


def _validate_session_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or len(s) > 256:
        raise MCPTransportError("invalid Mcp-Session-Id header length", code="protocol_error")
    for ch in s:
        code = ord(ch)
        if code < 0x21 or code > 0x7E:
            raise MCPTransportError("invalid character in Mcp-Session-Id header", code="protocol_error")
    return s


def _connect_abortable_socket(
    pinned_ip: str,
    port: int,
    timeout: float,
    source_address: Any = None,
    on_socket: Callable[[socket.socket], None] | None = None,
    is_aborted: Callable[[], bool] | None = None,
) -> socket.socket:
    """Create and connect a TCP socket while registering it BEFORE connect() so watchdogs/close() can abort it (C3)."""
    err: OSError | None = None
    for af, socktype, proto, _canon, sa in socket.getaddrinfo(pinned_ip, port, 0, socket.SOCK_STREAM):
        if is_aborted is not None and is_aborted():
            raise OSError("MCP socket connection aborted")
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            if on_socket is not None:
                on_socket(sock)
            if is_aborted is not None and is_aborted():
                raise OSError("MCP socket connection aborted")
            sock.connect(sa)
            return sock
        except OSError as exc:
            err = exc
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    if err is not None:
        raise err
    raise OSError("getaddrinfo returned an empty list")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection pinning an already-vetted IP to prevent DNS rebinding (1A / C3)."""

    def __init__(
        self,
        pinned_ip: str,
        port: int,
        host_header: str,
        *,
        timeout: float,
        on_socket: Callable[[socket.socket], None] | None = None,
        deadline: float | None = None,
        is_aborted: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(host=pinned_ip, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip
        self._host_header = host_header
        self._on_socket = on_socket
        self._deadline = deadline
        self._is_aborted = is_aborted
        self._aborted = threading.Event()
        self._active_sock: socket.socket | None = None

    def _check_aborted(self) -> bool:
        return self._aborted.is_set() or (self._is_aborted is not None and self._is_aborted())

    def _register_sock(self, sock: socket.socket) -> None:
        self._active_sock = sock
        if self._on_socket is not None:
            self._on_socket(sock)

    def connect(self) -> None:
        if self._check_aborted():
            raise OSError("MCP HTTP connection aborted")
        eff_timeout = self.timeout
        if self._deadline is not None:
            rem = self._deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("MCP HTTP connect timed out")
            eff_timeout = max(0.01, rem)
        self.sock = _connect_abortable_socket(
            self._pinned_ip,
            self.port,
            eff_timeout,
            self.source_address,
            on_socket=self._register_sock,
            is_aborted=self._check_aborted,
        )

    def abort(self) -> None:
        self._aborted.set()
        _abort_socket_now(self._active_sock)
        _abort_socket_now(self.sock)
        try:
            self.close()
        except Exception:
            pass

    def putheader(self, header: str, *values: Any) -> None:
        if header.lower() == "host":
            super().putheader("Host", self._host_header)
            return
        super().putheader(header, *values)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinning a vetted IP while keeping original hostname for TLS SNI/cert/Host (1A / C3)."""

    def __init__(
        self,
        pinned_ip: str,
        port: int,
        orig_host: str,
        host_header: str,
        *,
        timeout: float,
        context: ssl.SSLContext,
        on_socket: Callable[[socket.socket], None] | None = None,
        deadline: float | None = None,
        is_aborted: Callable[[], bool] | None = None,
    ) -> None:
        super().__init__(host=orig_host, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip
        self._orig_host = orig_host
        self._host_header = host_header
        self._on_socket = on_socket
        self._deadline = deadline
        self._is_aborted = is_aborted
        self._aborted = threading.Event()
        self._active_sock: socket.socket | None = None

    def _check_aborted(self) -> bool:
        return self._aborted.is_set() or (self._is_aborted is not None and self._is_aborted())

    def _register_sock(self, sock: socket.socket) -> None:
        self._active_sock = sock
        if self._on_socket is not None:
            self._on_socket(sock)

    def connect(self) -> None:
        if self._check_aborted():
            raise OSError("MCP HTTPS connection aborted")
        tcp_timeout = self.timeout
        if self._deadline is not None:
            rem_tcp = self._deadline - time.monotonic()
            if rem_tcp <= 0.0:
                raise TimeoutError("MCP HTTPS connect timed out")
            tcp_timeout = max(0.01, rem_tcp)
        sock = _connect_abortable_socket(
            self._pinned_ip,
            self.port,
            tcp_timeout,
            self.source_address,
            on_socket=self._register_sock,
            is_aborted=self._check_aborted,
        )
        # C3: Defer TLS handshake until wrapped socket is registered and remaining monotonic deadline is recomputed.
        try:
            ssl_sock = self._context.wrap_socket(
                sock,
                server_hostname=self._orig_host,
                do_handshake_on_connect=False,
            )
        except BaseException:
            _abort_socket_now(sock)
            raise
        self.sock = ssl_sock
        self._register_sock(ssl_sock)
        if self._check_aborted():
            _abort_socket_now(ssl_sock)
            raise OSError("MCP HTTPS connection aborted before TLS handshake")
        if self._deadline is not None:
            rem_tls = self._deadline - time.monotonic()
            if rem_tls <= 0.0:
                _abort_socket_now(ssl_sock)
                raise TimeoutError("MCP TLS handshake timed out")
            ssl_sock.settimeout(max(0.01, rem_tls))
        try:
            ssl_sock.do_handshake()
        except BaseException:
            _abort_socket_now(ssl_sock)
            raise

    def abort(self) -> None:
        self._aborted.set()
        _abort_socket_now(self._active_sock)
        _abort_socket_now(self.sock)
        try:
            self.close()
        except Exception:
            pass

    def putheader(self, header: str, *values: Any) -> None:
        if header.lower() == "host":
            super().putheader("Host", self._host_header)
            return
        super().putheader(header, *values)


class _StreamableHTTPMCPClient:
    """MCP 2025-06-18 Streamable HTTP client with SSRF pinning, session management, and SSE parsing (1A)."""

    transport = "streamable_http"

    def __init__(
        self,
        name: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        allow_loopback: bool = False,
        timeout: float = MCP_DEFAULT_TIMEOUT_S,
        start_timeout: float = MCP_DEFAULT_START_TIMEOUT_S,
        client_version: str = "2.0.4",
        controller_port: int | None = None,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        self.name = name
        self.url = url
        self.headers = dict(headers or {})
        self.allow_loopback = bool(allow_loopback)
        self.timeout = max(0.2, float(timeout))
        self.start_timeout = max(0.2, float(start_timeout))
        self.client_version = client_version
        self.controller_port = controller_port
        self._ssl_context = ssl_context or ssl.create_default_context()
        self._lock = threading.Lock()
        self._abort_lock = threading.Lock()
        self._closed = threading.Event()
        self._active_conns: set[Any] = set()
        self._active_socks: set[Any] = set()
        self._session_id: str | None = None
        self._initialized = False
        self._next_id = 1
        self._tools: list[MCPToolSpec] = []
        self._server_has_tools_cap = True

        parsed = urlsplit(url)
        self._scheme = parsed.scheme.lower()
        self._host = parsed.hostname or ""
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._target_path = parsed.path or "/"
        if parsed.query:
            self._target_path += "?" + parsed.query
        host_disp = f"[{self._host}]" if ":" in self._host else self._host
        default_port = 443 if self._scheme == "https" else 80
        self._host_header = host_disp if self._port == default_port else f"{host_disp}:{self._port}"

    def _resolve_and_vet_ip(self, *, deadline: float) -> str:
        rem = _remaining_budget(deadline, what="MCP DNS resolution")
        if self._scheme == "http":
            if not self.allow_loopback or self._host not in ("127.0.0.1", "::1"):
                raise MCPTransportError("plaintext HTTP forbidden outside explicit loopback", code="policy_error")
            if self.controller_port is not None and self._port == self.controller_port:
                raise MCPTransportError("MCP endpoint cannot target Maya controller itself", code="policy_error")
            return self._host

        # Fast-path literal IP addresses without spawning a DNS helper thread.
        try:
            lit_ip = ipaddress.ip_address(self._host)
        except ValueError:
            lit_ip = None
        if lit_ip is not None:
            ip_s = str(lit_ip)
            if _is_prohibited_ip(ip_s, allow_loopback=self.allow_loopback):
                raise MCPTransportError("MCP endpoint resolved to prohibited IP address", code="policy_error")
            if ip_s in ("127.0.0.1", "::1") and self.controller_port is not None and self._port == self.controller_port:
                raise MCPTransportError("MCP endpoint cannot target Maya controller itself", code="policy_error")
            return ip_s

        if not _DNS_WORKER_SEM.acquire(timeout=rem):
            raise MCPTransportError("DNS resolution timed out waiting for worker slot", code="timeout")
        done_ev = threading.Event()
        res_box: list[Any] = []
        err_box: list[BaseException] = []

        def _dns_lookup() -> None:
            try:
                res_box.append(socket.getaddrinfo(self._host, self._port, type=socket.SOCK_STREAM))
            except BaseException as exc:
                err_box.append(exc)
            finally:
                done_ev.set()
                _DNS_WORKER_SEM.release()

        t_dns = threading.Thread(target=_dns_lookup, name=f"mcp-dns-{self.name}", daemon=True)
        t_dns.start()
        rem_wait = _remaining_budget(deadline, what="MCP DNS resolution")
        if not done_ev.wait(timeout=rem_wait):
            raise MCPTransportError("DNS resolution timed out for MCP endpoint", code="timeout")
        if err_box:
            raise MCPTransportError("DNS resolution failed for MCP endpoint", code="connection_failed") from err_box[0]
        infos = res_box[0] if res_box else []
        if not infos:
            raise MCPTransportError("DNS returned no addresses for MCP endpoint", code="connection_failed")
        vetted: list[str] = []
        for _fam, _stype, _proto, _canon, sockaddr in infos:
            ip_s = str(sockaddr[0])
            if _is_prohibited_ip(ip_s, allow_loopback=self.allow_loopback):
                raise MCPTransportError("MCP endpoint resolved to prohibited IP address", code="policy_error")
            if ip_s in ("127.0.0.1", "::1") and self.controller_port is not None and self._port == self.controller_port:
                raise MCPTransportError("MCP endpoint cannot target Maya controller itself", code="policy_error")
            if ip_s not in vetted:
                vetted.append(ip_s)
        return vetted[0]

    def _open_connection(
        self,
        *,
        deadline: float,
        on_socket: Callable[[socket.socket], None] | None = None,
        is_aborted: Callable[[], bool] | None = None,
    ) -> _PinnedHTTPConnection | _PinnedHTTPSConnection:
        ip = self._resolve_and_vet_ip(deadline=deadline)
        rem = _remaining_budget(deadline, what="MCP HTTP connect")
        t = max(0.01, float(rem))
        if self._scheme == "https":
            return _PinnedHTTPSConnection(
                ip,
                self._port,
                self._host,
                self._host_header,
                timeout=t,
                context=self._ssl_context,
                on_socket=on_socket,
                deadline=deadline,
                is_aborted=is_aborted,
            )
        return _PinnedHTTPConnection(
            ip,
            self._port,
            self._host_header,
            timeout=t,
            on_socket=on_socket,
            deadline=deadline,
            is_aborted=is_aborted,
        )

    def _read_bounded_body(
        self,
        resp: http.client.HTTPResponse,
        *,
        limit: int,
        deadline: float,
    ) -> bytes:
        chunks: list[bytes] = []
        total = 0
        read_fn = getattr(resp, "read1", None) or resp.read
        while True:
            rem = _remaining_budget(deadline, what="MCP HTTP body read")
            _set_response_socket_timeout(resp, rem)
            chunk = read_fn(16384)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise MCPTransportError("MCP HTTP response exceeded byte limit", code="protocol_error")
            chunks.append(chunk)
        return b"".join(chunks)

    def _parse_sse_for_rpc(
        self,
        resp: http.client.HTTPResponse,
        req_id: int,
        *,
        deadline: float,
        session_id_override: str | None = None,
    ) -> tuple[Any, int]:
        """Incrementally parse chunk-decoded UTF-8 SSE events via HTTPResponse until matching JSON-RPC response arrives (C3 / C4)."""
        data_lines: list[str] = []
        total_bytes = 0
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        read_fn = getattr(resp, "read1", None) or resp.read
        text_buf = ""
        pending_lf = False

        def _process_event(lines: list[str]) -> tuple[bool, Any]:
            if not lines:
                return False, None
            payload_str = "\n".join(lines).strip()
            if not payload_str:
                return False, None
            try:
                obj = json.loads(payload_str)
            except json.JSONDecodeError as exc:
                raise MCPTransportError("invalid JSON inside MCP SSE event", code="protocol_error") from exc
            if not isinstance(obj, Mapping) or obj.get("jsonrpc") != "2.0":
                raise MCPTransportError("invalid JSON-RPC 2.0 object inside MCP SSE event", code="protocol_error")
            if "method" in obj:
                # C4: Distinguish inbound JSON-RPC requests (method + non-null id) from notifications and reply cleanly.
                if "id" in obj and obj["id"] is not None:
                    in_method = str(obj.get("method") or "")
                    if in_method == "ping":
                        reply_obj: dict[str, Any] = {"jsonrpc": "2.0", "id": obj["id"], "result": {}}
                    else:
                        reply_obj = {
                            "jsonrpc": "2.0",
                            "id": obj["id"],
                            "error": {"code": -32601, "message": "Method not found"},
                        }
                    self._post_jsonrpc_locked(
                        reply_obj,
                        is_notification=True,
                        deadline=deadline,
                        session_id_override=session_id_override,
                    )
                return False, None
            if obj.get("id") != req_id:
                return False, None
            has_res = "result" in obj
            has_err = "error" in obj and obj["error"] is not None
            if has_res == has_err:
                raise MCPTransportError("invalid JSON-RPC response in SSE", code="protocol_error")
            if has_err:
                err = obj["error"]
                msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
                raise MCPTransportError(f"MCP error from {self.name!r}: {msg}", code="tool_error")
            return True, obj.get("result")

        def _handle_line(line: str) -> tuple[bool, Any]:
            if line == "":
                matched, result = _process_event(data_lines)
                data_lines.clear()
                return matched, result
            if line.startswith(":"):
                return False, None
            field_name, sep, value = line.partition(":")
            if sep and value.startswith(" "):
                value = value[1:]
            if field_name == "data":
                data_lines.append(value)
            return False, None

        def _drain_complete_lines(*, final: bool = False) -> tuple[bool, Any]:
            nonlocal text_buf, pending_lf
            idx = 0
            n = len(text_buf)
            if pending_lf and idx < n:
                if text_buf[idx] == "\n":
                    idx += 1
                pending_lf = False
            while idx < n:
                nl = text_buf.find("\n", idx)
                cr = text_buf.find("\r", idx)
                if nl == -1 and cr == -1:
                    break
                if cr != -1 and (nl == -1 or cr < nl):
                    line = text_buf[idx:cr]
                    if cr + 1 < n:
                        idx = cr + 2 if text_buf[cr + 1] == "\n" else (cr + 1)
                    else:
                        # C4: Emit CR-terminated lines immediately; consume one optional following LF across chunks.
                        idx = cr + 1
                        pending_lf = True
                else:
                    line = text_buf[idx:nl]
                    idx = nl + 1
                matched, result = _handle_line(line)
                if matched:
                    text_buf = text_buf[idx:]
                    return True, result
            text_buf = text_buf[idx:]
            if final and text_buf:
                rem_line = text_buf
                text_buf = ""
                matched, result = _handle_line(rem_line)
                if matched:
                    return True, result
            return False, None

        while True:
            rem = _remaining_budget(deadline, what="MCP SSE stream")
            _set_response_socket_timeout(resp, rem)
            chunk = read_fn(4096)
            if not chunk:
                try:
                    text_buf += decoder.decode(b"", final=True)
                except UnicodeDecodeError as exc:
                    raise MCPTransportError("invalid UTF-8 in MCP SSE stream", code="protocol_error") from exc
                matched, result = _drain_complete_lines(final=True)
                if matched:
                    return result, total_bytes
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_RPC_BYTES:
                raise MCPTransportError("MCP SSE response exceeded byte limit", code="protocol_error")
            try:
                text_buf += decoder.decode(chunk, final=False)
            except UnicodeDecodeError as exc:
                raise MCPTransportError("invalid UTF-8 in MCP SSE stream", code="protocol_error") from exc
            matched, result = _drain_complete_lines(final=False)
            if matched:
                return result, total_bytes

        if data_lines:
            matched, result = _process_event(data_lines)
            if matched:
                return result, total_bytes
        raise MCPTransportError("MCP SSE stream ended without matching JSON-RPC response", code="protocol_error")

    def _post_jsonrpc_locked(
        self,
        payload: Mapping[str, Any],
        *,
        is_initialize: bool = False,
        is_notification: bool = False,
        deadline: float,
        session_id_override: str | None = None,
    ) -> tuple[Any, int, str | None]:
        _remaining_budget(deadline, what="MCP HTTP request")
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        req_headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Accept-Encoding": "identity",
        }
        for hk, hv in self.headers.items():
            req_headers[hk] = hv
        eff_sess = session_id_override if session_id_override is not None else self._session_id
        if not is_initialize:
            req_headers["MCP-Protocol-Version"] = MCP_PROTOCOL_VERSION
            if eff_sess:
                req_headers["Mcp-Session-Id"] = eff_sess

        if self._closed.is_set():
            raise MCPTransportError("MCP HTTP client closed", code="connection_failed")
        req_socks: list[socket.socket] = []
        timed_out = threading.Event()
        conn_holder: list[Any] = []

        def _track_req_sock(s: socket.socket) -> None:
            abort_now = False
            with self._abort_lock:
                req_socks.append(s)
                self._active_socks.add(s)
                if self._closed.is_set() or timed_out.is_set():
                    abort_now = True
            if abort_now:
                _abort_socket_now(s)

        def _on_deadline() -> None:
            timed_out.set()
            with self._abort_lock:
                socks_snap = list(req_socks)
                c_snap = list(conn_holder)
            for s in socks_snap:
                _abort_socket_now(s)
            for c in c_snap:
                try:
                    c.abort()
                except Exception:
                    pass

        rem_initial = _remaining_budget(deadline, what="MCP HTTP request")
        watchdog = threading.Timer(max(0.001, rem_initial), _on_deadline)
        watchdog.daemon = True
        watchdog.start()
        conn: _PinnedHTTPConnection | _PinnedHTTPSConnection | None = None
        try:
            conn = self._open_connection(
                deadline=deadline,
                on_socket=_track_req_sock,
                is_aborted=lambda: (self._closed.is_set() or timed_out.is_set()),
            )
            with self._abort_lock:
                conn_holder.append(conn)
                self._active_conns.add(conn)
                if self._closed.is_set() or timed_out.is_set():
                    conn.abort()
                    if timed_out.is_set():
                        raise MCPTransportError("MCP HTTP request timed out", code="timeout")
                    raise MCPTransportError("MCP HTTP client closed", code="connection_failed")
            rem_req = _remaining_budget(deadline, what="MCP HTTP request")
            conn.timeout = max(0.01, rem_req)
            conn.request("POST", self._target_path, body=body, headers=req_headers)
            rem_hdr = _remaining_budget(deadline, what="MCP HTTP response headers")
            _set_socket_timeout_safe(conn.sock, rem_hdr)
            resp = conn.getresponse()
            status = resp.status
            if 300 <= status < 400:
                raise MCPTransportError(f"MCP HTTP redirect {status} refused", code="policy_error")
            if status == 404 and eff_sess and not is_initialize:
                raise MCPTransportError("MCP HTTP session expired (404)", code="session_expired")
            if status == 202:
                _ = self._read_bounded_body(resp, limit=4096, deadline=deadline)
                if is_notification:
                    return None, 0, None
                raise MCPTransportError("MCP HTTP 202 Accepted cannot complete an RPC request", code="protocol_error")
            if status < 200 or status >= 300:
                raise MCPTransportError(f"MCP HTTP status {status}", code="http_error")

            cenc = (resp.getheader("Content-Encoding") or "").strip().lower()
            if cenc and cenc != "identity":
                raise MCPTransportError(f"unsupported Content-Encoding {cenc!r}", code="protocol_error")

            sess_hdr: str | None = None
            if is_initialize:
                sess_vals = resp.headers.get_all("Mcp-Session-Id") or []
                if len(sess_vals) > 1:
                    raise MCPTransportError("multiple Mcp-Session-Id headers returned", code="protocol_error")
                if len(sess_vals) == 1:
                    sess_hdr = _validate_session_id(sess_vals[0])

            if is_notification:
                _ = self._read_bounded_body(resp, limit=65536, deadline=deadline)
                return None, 0, sess_hdr

            ctype = (resp.getheader("Content-Type") or "").split(";", 1)[0].strip().lower()
            req_id = int(payload["id"])
            if ctype == "text/event-stream":
                res, nbytes = self._parse_sse_for_rpc(
                    resp,
                    req_id,
                    deadline=deadline,
                    session_id_override=(sess_hdr if is_initialize else eff_sess),
                )
                return res, nbytes, sess_hdr
            if ctype != "application/json":
                raise MCPTransportError(f"unexpected MCP HTTP Content-Type {ctype!r}", code="protocol_error")

            raw = self._read_bounded_body(resp, limit=MAX_RPC_BYTES, deadline=deadline)
            try:
                obj = json.loads(raw.decode("utf-8", errors="strict"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise MCPTransportError("invalid JSON in MCP HTTP response", code="protocol_error") from exc
            if not isinstance(obj, Mapping) or obj.get("jsonrpc") != "2.0" or obj.get("id") != req_id:
                raise MCPTransportError("mismatched JSON-RPC 2.0 response", code="protocol_error")
            has_res = "result" in obj
            has_err = "error" in obj and obj["error"] is not None
            if has_res == has_err:
                raise MCPTransportError("invalid JSON-RPC response framing", code="protocol_error")
            if has_err:
                err = obj["error"]
                msg = err.get("message", str(err)) if isinstance(err, Mapping) else str(err)
                raise MCPTransportError(f"MCP error from {self.name!r}: {msg}", code="tool_error")
            return obj.get("result"), len(raw), sess_hdr
        except MCPTransportError:
            raise
        except TimeoutError as exc:
            raise MCPTransportError("MCP HTTP request timed out", code="timeout") from exc
        except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
            if timed_out.is_set() or time.monotonic() >= deadline:
                raise MCPTransportError("MCP HTTP request timed out", code="timeout") from exc
            if self._closed.is_set():
                raise MCPTransportError("MCP HTTP client closed", code="connection_failed") from exc
            raise MCPTransportError("MCP HTTP connection error", code="connection_failed") from exc
        finally:
            watchdog.cancel()
            with self._abort_lock:
                if conn is not None:
                    self._active_conns.discard(conn)
                for s in req_socks:
                    self._active_socks.discard(s)
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _initialize_locked(self, *, deadline: float) -> None:
        self._session_id = None
        self._initialized = False
        req_id = self._next_id
        self._next_id += 1
        res, _sz, sess_hdr = self._post_jsonrpc_locked(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "maya-app", "version": self.client_version},
                },
            },
            is_initialize=True,
            deadline=deadline,
        )
        if not isinstance(res, Mapping):
            raise MCPTransportError("invalid initialize response", code="protocol_error")
        neg_ver = str(res.get("protocolVersion") or "").strip()
        if neg_ver != MCP_PROTOCOL_VERSION:
            raise MCPTransportError(
                f"HTTP MCP server negotiated unsupported protocolVersion {neg_ver!r} (required {MCP_PROTOCOL_VERSION})",
                code="protocol_error",
            )
        caps = res.get("capabilities")
        if caps is not None and not isinstance(caps, Mapping):
            raise MCPTransportError("invalid capabilities in initialize response", code="protocol_error")
        if isinstance(caps, Mapping) and caps and "tools" not in caps:
            self._server_has_tools_cap = False
        elif isinstance(caps, Mapping) and "tools" in caps and caps["tools"] is False:
            self._server_has_tools_cap = False
        else:
            self._server_has_tools_cap = True
        with self._abort_lock:
            self._session_id = sess_hdr
            self._initialized = True
        self._post_jsonrpc_locked(
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
            is_notification=True,
            deadline=deadline,
        )

    def _discover_tools_locked(self, *, deadline: float, allow_reinit: bool = True) -> list[MCPToolSpec]:
        all_specs: list[MCPToolSpec] = []
        seen_names: set[str] = set()
        seen_cursors: set[str] = set()
        cursor: str | None = None
        total_bytes = 0
        for _page in range(MAX_DISCOVERY_PAGES):
            req_id = self._next_id
            self._next_id += 1
            params: dict[str, Any] = {} if cursor is None else {"cursor": cursor}
            try:
                resp, nbytes, _ = self._post_jsonrpc_locked(
                    {"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": params},
                    deadline=deadline,
                )
            except MCPTransportError as exc:
                if exc.code == "session_expired" and allow_reinit:
                    self._initialize_locked(deadline=deadline)
                    if not self._server_has_tools_cap:
                        return []
                    return self._discover_tools_locked(deadline=deadline, allow_reinit=False)
                raise
            total_bytes += nbytes
            if total_bytes > MAX_DISCOVERY_BYTES:
                raise MCPTransportError("tools/list discovery exceeded byte budget", code="protocol_error")
            page_specs, next_cursor = _parse_tools_list_page(self.name, resp, seen_names)
            all_specs.extend(page_specs)
            if len(all_specs) > MAX_TOOLS_PER_SERVER:
                raise MCPTransportError("tools/list exceeded maximum tool count", code="protocol_error")
            if next_cursor is None:
                return all_specs
            if next_cursor in seen_cursors:
                raise MCPTransportError("tools/list returned repeated pagination cursor", code="protocol_error")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        raise MCPTransportError("tools/list exceeded maximum pagination pages", code="protocol_error")

    def start(self, *, deadline: float | None = None) -> list[MCPToolSpec]:
        eff_deadline = deadline if deadline is not None else (time.monotonic() + self.start_timeout)
        rem = _remaining_budget(eff_deadline, what="MCP HTTP client lock wait")
        if not self._lock.acquire(timeout=rem):
            raise MCPTransportError("MCP HTTP client lock wait timed out", code="timeout")
        try:
            self._closed.clear()
            self._initialize_locked(deadline=eff_deadline)
            if not self._server_has_tools_cap:
                self._tools = []
                return []
            specs = self._discover_tools_locked(deadline=eff_deadline, allow_reinit=True)
            self._tools = specs
            return list(specs)
        finally:
            self._lock.release()

    def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        deadline: float | None = None,
    ) -> tuple[bool, str, str | None]:
        eff_deadline = deadline if deadline is not None else (time.monotonic() + self.timeout)
        rem = _remaining_budget(eff_deadline, what="MCP HTTP client lock wait")
        if not self._lock.acquire(timeout=rem):
            raise MCPTransportError("MCP HTTP client lock wait timed out", code="timeout")
        try:
            if not self._initialized:
                self._initialize_locked(deadline=eff_deadline)
            req_id = self._next_id
            self._next_id += 1
            try:
                resp, _sz, _ = self._post_jsonrpc_locked(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": dict(arguments)},
                    },
                    deadline=eff_deadline,
                )
            except MCPTransportError as exc:
                if exc.code == "session_expired":
                    # 1A: Never replay tools/call after 404 session loss! Invalidate session & return safe error.
                    self._session_id = None
                    self._initialized = False
                    return False, "", "MCP HTTP session expired during tool call (not replayed)"
                raise
            return _format_mcp_call_response(resp)
        finally:
            self._lock.release()

    def _send_session_delete(self, sess: str, *, deadline: float) -> None:
        """Send one bounded best-effort session DELETE governed by an absolute deadline watchdog (C3)."""
        rem = deadline - time.monotonic()
        if rem <= 0.01:
            return
        del_socks: list[socket.socket] = []
        del_conn: list[Any] = []
        del_aborted = threading.Event()

        def _track_del_sock(s: socket.socket) -> None:
            del_socks.append(s)
            if del_aborted.is_set():
                _abort_socket_now(s)

        def _abort_del() -> None:
            del_aborted.set()
            for s in list(del_socks):
                _abort_socket_now(s)
            for c in list(del_conn):
                try:
                    c.abort()
                except Exception:
                    pass

        watchdog = threading.Timer(max(0.001, rem), _abort_del)
        watchdog.daemon = True
        watchdog.start()
        conn: _PinnedHTTPConnection | _PinnedHTTPSConnection | None = None
        try:
            conn = self._open_connection(
                deadline=deadline,
                on_socket=_track_del_sock,
                is_aborted=del_aborted.is_set,
            )
            del_conn.append(conn)
            hdrs = dict(self.headers)
            hdrs["MCP-Protocol-Version"] = MCP_PROTOCOL_VERSION
            hdrs["Mcp-Session-Id"] = sess
            conn.request("DELETE", self._target_path, headers=hdrs)
            _set_socket_timeout_safe(conn.sock, max(0.01, deadline - time.monotonic()))
            resp = conn.getresponse()
            _ = self._read_bounded_body(resp, limit=4096, deadline=deadline)
        except Exception:
            pass
        finally:
            watchdog.cancel()
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def close(self, *, deadline: float | None = None) -> None:
        # C3: Interrupt all in-flight HTTP sockets/connections immediately WITHOUT waiting on self._lock!
        with self._abort_lock:
            self._closed.set()
            conns = list(self._active_conns)
            socks = list(self._active_socks)
            self._active_conns.clear()
            self._active_socks.clear()
            sess = self._session_id
            self._session_id = None
            self._initialized = False
        for s in socks:
            _abort_socket_now(s)
        for c in conns:
            try:
                c.abort()
            except Exception:
                pass
        if not sess:
            return
        # C3: Charge synchronous session DELETE strictly to caller deadline; offload residual teardown if exhausted.
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem > 0.02:
                self._send_session_delete(sess, deadline=deadline)
            else:
                bg_budget = min(0.5, self.timeout)
                _spawn_bounded_reaper(
                    lambda: self._send_session_delete(sess, deadline=time.monotonic() + bg_budget),
                    name=f"mcp-http-del-{self.name}",
                )
            return
        close_deadline = time.monotonic() + min(2.0, self.timeout)
        self._send_session_delete(sess, deadline=close_deadline)


class ServerMCPManager:
    """Registry and executor for server-configured MCP tools (stdio, Streamable HTTP, and local)."""

    def __init__(
        self,
        *,
        max_rounds: int = MCP_DEFAULT_MAX_ROUNDS,
        max_result_chars: int = MCP_DEFAULT_MAX_RESULT_CHARS,
        max_concurrent_workers: int = MAX_CONCURRENT_MCP_WORKERS,
    ) -> None:
        self._lock = threading.RLock()
        self._worker_sem = threading.BoundedSemaphore(max(1, int(max_concurrent_workers)))
        self._max_rounds = max(1, int(max_rounds))
        self._max_result_chars = max(1, int(max_result_chars))
        self._specs: dict[str, MCPToolSpec] = {}
        self._handlers: dict[str, Callable[[Mapping[str, Any]], Any]] = {}
        self._clients: dict[str, _StdioMCPClient | _StreamableHTTPMCPClient] = {}
        self._servers: dict[str, dict[str, Any]] = {}

    @property
    def max_rounds(self) -> int:
        return self._max_rounds

    @property
    def max_result_chars(self) -> int:
        return self._max_result_chars

    def has_tools(self) -> bool:
        with self._lock:
            return bool(self._specs)

    def has_configured_servers(self) -> bool:
        with self._lock:
            return bool(self._servers)

    def register_local_tool(
        self,
        *,
        server: str,
        name: str,
        handler: Callable[[Mapping[str, Any]], Any],
        description: str = "",
        parameters: Mapping[str, Any] | None = None,
        qualified_name: str = "",
    ) -> MCPToolSpec:
        """Register an in-process server MCP tool (clean for plugins and tests)."""
        spec = MCPToolSpec(
            server=server,
            name=name,
            description=description,
            parameters=parameters or {"type": "object", "properties": {}},
            qualified_name=qualified_name,
        )
        key = spec.exposed_name
        with self._lock:
            self._specs[key] = spec
            self._handlers[key] = handler
            srv = self._servers.setdefault(server, {"name": server, "status": "ok", "tools": [], "transport": "local"})
            if key not in srv["tools"]:
                srv["tools"].append(key)
        return spec

    def load_mcp_config(
        self,
        cfg: MCPConfig,
        *,
        controller_port: int | None = None,
        client_version: str = "2.0.4",
    ) -> int:
        """Activate all active servers from a validated ``MCPConfig`` staging discovery OFF the registry lock (1A)."""
        with self._lock:
            self._max_rounds = max(1, int(cfg.settings.max_rounds))
            self._max_result_chars = max(1, int(cfg.settings.max_result_chars))

        loaded = 0
        for entry in cfg.active_servers:
            client: _StdioMCPClient | _StreamableHTTPMCPClient
            if entry.transport == "stdio":
                client = _StdioMCPClient(
                    entry.name,
                    entry.command,
                    env=dict(entry.env),
                    timeout=cfg.settings.timeout_s,
                    start_timeout=cfg.settings.start_timeout_s,
                    client_version=client_version,
                )
            elif entry.transport == "streamable_http":
                client = _StreamableHTTPMCPClient(
                    entry.name,
                    entry.url,
                    headers=dict(entry.headers),
                    allow_loopback=entry.allow_loopback,
                    timeout=cfg.settings.timeout_s,
                    start_timeout=cfg.settings.start_timeout_s,
                    client_version=client_version,
                    controller_port=controller_port,
                )
            else:
                continue

            # Stage discovery OFF self._lock under bounded concurrency & ONE monotonic start deadline (C3)!
            start_deadline = time.monotonic() + float(cfg.settings.start_timeout_s)
            acquired = self._worker_sem.acquire(timeout=max(0.01, start_deadline - time.monotonic()))
            if not acquired:
                try:
                    client.close(deadline=start_deadline)
                except Exception:
                    pass
                with self._lock:
                    self._servers[entry.name] = {
                        "name": entry.name,
                        "status": "error",
                        "error_code": "timeout",
                        "transport": entry.transport,
                        "tools": [],
                    }
                continue
            try:
                specs = client.start(deadline=start_deadline)
            except Exception as exc:
                try:
                    client.close(deadline=start_deadline)
                except Exception:
                    pass
                safe_code = exc.code if isinstance(exc, MCPTransportError) else "start_failed"
                with self._lock:
                    self._servers[entry.name] = {
                        "name": entry.name,
                        "status": "error",
                        "error_code": safe_code,
                        "transport": entry.transport,
                        "tools": [],
                    }
                continue
            finally:
                self._worker_sem.release()

            with self._lock:
                self._clients[entry.name] = client
                t_names: list[str] = []
                for spec in specs:
                    key = spec.exposed_name
                    if key in self._specs:
                        qual = f"{spec.server}__{spec.name}"
                        if len(qual) > MAX_TOOL_NAME_LEN or qual in self._specs:
                            continue
                        spec = MCPToolSpec(
                            server=spec.server,
                            name=spec.name,
                            description=spec.description,
                            parameters=spec.parameters,
                            qualified_name=qual,
                        )
                        key = spec.exposed_name
                    self._specs[key] = spec
                    t_names.append(key)
                    loaded += 1
                self._servers[entry.name] = {
                    "name": entry.name,
                    "status": "ok",
                    "tools": t_names,
                    "transport": entry.transport,
                }
        return loaded

    def load_config(
        self,
        path: str | Path,
        *,
        controller_port: int | None = None,
        check_permissions: bool = True,
    ) -> int:
        """Load and activate server-configured MCP servers from a validated local JSON file (1A)."""
        cfg = load_mcp_config_file(path, dedicated=True, check_permissions=check_permissions)
        return self.load_mcp_config(cfg, controller_port=controller_port)

    def status_snapshot(self) -> dict[str, Any]:
        """Return safe redacted snapshot ``{"servers": [...], "tools": int}`` by value (1A)."""
        with self._lock:
            servers_copy: list[dict[str, Any]] = []
            for v in self._servers.values():
                row: dict[str, Any] = {
                    "name": str(v.get("name") or ""),
                    "status": str(v.get("status") or "error"),
                    "transport": str(v.get("transport") or "stdio"),
                    "tools": len(v.get("tools") or []),
                }
                if v.get("error_code"):
                    row["error_code"] = str(v["error_code"])
                servers_copy.append(row)
            return {
                "servers": servers_copy,
                "tools": len(self._specs),
            }

    def list_openai_tools(self) -> list[dict[str, Any]]:
        with self._lock:
            return [spec.to_openai_tool() for spec in self._specs.values()]

    def merge_tools_with_ownership(
        self,
        client_tools: Sequence[Mapping[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], set[str]]:
        """Merge client tools + server MCP tools; client wins collisions and returns offered server tool names (1A)."""
        merged: list[dict[str, Any]] = []
        client_names: set[str] = set()
        for tool in client_tools or ():
            if not isinstance(tool, Mapping):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
            name = str(fn.get("name") or "")
            if name:
                client_names.add(name)
            merged.append(dict(tool))
        offered_server_names: set[str] = set()
        for srv_tool in self.list_openai_tools():
            name = str(srv_tool["function"]["name"])
            if name not in client_names and name not in offered_server_names:
                offered_server_names.add(name)
                merged.append(srv_tool)
        return merged, offered_server_names

    def merge_tools(self, client_tools: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
        """Merge client-provided tools with server-configured MCP tools without duplicates."""
        merged, _ = self.merge_tools_with_ownership(client_tools)
        return merged

    def is_server_tool(self, name: str) -> bool:
        with self._lock:
            return str(name) in self._specs

    def partition_tool_calls(
        self,
        tool_calls: Sequence[Any],
        *,
        allowed_server_tools: set[str] | frozenset[str] | None = None,
    ) -> tuple[list[Any], list[Any]]:
        """Split tool calls into ``(server_mcp_calls, client_calls)`` preserving request-scoped ownership (C5).

        When ``allowed_server_tools`` is supplied (the request-start snapshot from
        ``merge_tools_with_ownership``), ownership is preserved for the full lifetime of the
        request even if a concurrent ``close()`` clears ``self._specs``.
        """
        server_calls: list[Any] = []
        client_calls: list[Any] = []
        if allowed_server_tools is not None:
            eff_allowed: set[str] | frozenset[str] = allowed_server_tools
        else:
            with self._lock:
                eff_allowed = set(self._specs.keys())
        for tc in tool_calls:
            tname = getattr(tc, "name", None)
            if tname is None and isinstance(tc, Mapping):
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                tname = fn.get("name")
            if tname and str(tname) in eff_allowed:
                server_calls.append(tc)
            else:
                client_calls.append(tc)
        return server_calls, client_calls

    def execute_call(
        self,
        call_id: str,
        tool_name: str,
        arguments: Mapping[str, Any] | str | None,
        *,
        allowed_server_tools: set[str] | None = None,
    ) -> MCPCallResult:
        """Execute a single server-configured MCP tool call with argument cap & ``max_result_chars`` truncation (1A)."""
        t0 = time.monotonic()
        cap = self._max_result_chars
        if allowed_server_tools is not None and tool_name not in allowed_server_tools:
            return MCPCallResult(
                call_id=call_id,
                tool_name=tool_name,
                server="",
                ok=False,
                content="",
                error=f"tool {tool_name!r} was not offered by server MCP for this request",
                duration_ms=(time.monotonic() - t0) * 1000.0,
                max_result_chars=cap,
            )

        args_dict: dict[str, Any]
        if isinstance(arguments, Mapping):
            raw_arg_bytes = len(json.dumps(dict(arguments), ensure_ascii=False).encode("utf-8"))
            if raw_arg_bytes > MAX_ARGS_BYTES:
                return MCPCallResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    server="",
                    ok=False,
                    content="",
                    error="tool arguments exceed 64 KiB limit",
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                    max_result_chars=cap,
                )
            args_dict = dict(arguments)
        elif isinstance(arguments, str):
            if len(arguments.encode("utf-8")) > MAX_ARGS_BYTES:
                return MCPCallResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    server="",
                    ok=False,
                    content="",
                    error="tool arguments exceed 64 KiB limit",
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                    max_result_chars=cap,
                )
            s = arguments.strip()
            if not s:
                args_dict = {}
            else:
                try:
                    parsed = json.loads(s)
                    args_dict = dict(parsed) if isinstance(parsed, Mapping) else {"value": parsed}
                except ValueError:
                    args_dict = {"raw": s}
        else:
            args_dict = {}

        with self._lock:
            spec = self._specs.get(tool_name)
            handler = self._handlers.get(tool_name)
            client = self._clients.get(spec.server) if spec is not None else None

        if spec is None:
            return MCPCallResult(
                call_id=call_id,
                tool_name=tool_name,
                server="",
                ok=False,
                content="",
                error=f"unknown server MCP tool: {tool_name}",
                duration_ms=(time.monotonic() - t0) * 1000.0,
                max_result_chars=cap,
            )

        try:
            if handler is not None:
                raw = handler(args_dict)
                raw_text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
                bounded, was_trunc = truncate_tool_result(raw_text, cap)
                return MCPCallResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    server=spec.server,
                    ok=True,
                    content=bounded,
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                    truncated=was_trunc,
                    max_result_chars=cap,
                )
            if client is not None:
                call_deadline = t0 + float(client.timeout)
                rem_slot = call_deadline - time.monotonic()
                if rem_slot <= 0.0 or not self._worker_sem.acquire(timeout=rem_slot):
                    raise MCPTransportError(
                        f"MCP server {spec.server!r} worker concurrency limit timed out",
                        code="timeout",
                    )
                try:
                    ok_res, raw_text, err_text = client.call_tool(spec.name, args_dict, deadline=call_deadline)
                finally:
                    self._worker_sem.release()
                if ok_res:
                    bounded, was_trunc = truncate_tool_result(raw_text, cap)
                    return MCPCallResult(
                        call_id=call_id,
                        tool_name=tool_name,
                        server=spec.server,
                        ok=True,
                        content=bounded,
                        duration_ms=(time.monotonic() - t0) * 1000.0,
                        truncated=was_trunc,
                        max_result_chars=cap,
                    )
                bounded_err, was_trunc = truncate_tool_result(err_text or "MCP tool failed", cap)
                return MCPCallResult(
                    call_id=call_id,
                    tool_name=tool_name,
                    server=spec.server,
                    ok=False,
                    content="",
                    error=bounded_err,
                    duration_ms=(time.monotonic() - t0) * 1000.0,
                    truncated=was_trunc,
                    max_result_chars=cap,
                )
            raise MCPTransportError(f"no executor attached for MCP tool {tool_name!r}", code="start_failed")
        except Exception as exc:
            err_msg = str(exc) if isinstance(exc, MCPTransportError) and exc.code == "tool_error" else (
                f"MCP tool execution failed ({exc.code})" if isinstance(exc, MCPTransportError) else str(exc)
            )
            bounded_err, was_trunc = truncate_tool_result(err_msg, cap)
            return MCPCallResult(
                call_id=call_id,
                tool_name=tool_name,
                server=spec.server,
                ok=False,
                content="",
                error=bounded_err,
                duration_ms=(time.monotonic() - t0) * 1000.0,
                truncated=was_trunc,
                max_result_chars=cap,
            )

    def execute_batch(
        self,
        server_calls: Sequence[Any],
        *,
        allowed_server_tools: set[str] | None = None,
        remaining_calls: int = MAX_TURN_TOOL_CALLS,
        remaining_bytes: int = MAX_TURN_TOOL_BYTES,
    ) -> list[MCPCallResult]:
        """Execute server MCP calls in order while enforcing per-turn call and byte budgets (1A)."""
        results: list[MCPCallResult] = []
        calls_left = max(0, int(remaining_calls))
        bytes_left = max(0, int(remaining_bytes))
        for idx, tc in enumerate(server_calls):
            cid = getattr(tc, "id", None)
            tname = getattr(tc, "name", None)
            targs = getattr(tc, "arguments", None)
            if isinstance(tc, Mapping):
                cid = tc.get("id", cid)
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                tname = fn.get("name", tname)
                targs = fn.get("arguments", targs)
            call_id_s = str(cid or f"mcp_call_{idx}")
            tool_name_s = str(tname or "")
            if calls_left <= 0 or bytes_left <= 0:
                results.append(
                    MCPCallResult(
                        call_id=call_id_s,
                        tool_name=tool_name_s,
                        server="",
                        ok=False,
                        content="",
                        error="per-turn MCP tool budget exhausted",
                        max_result_chars=self._max_result_chars,
                    )
                )
                continue
            res = self.execute_call(call_id_s, tool_name_s, targs, allowed_server_tools=allowed_server_tools)
            calls_left -= 1
            used_bytes = len((res.content if res.ok else (res.error or "")).encode("utf-8"))
            if used_bytes > bytes_left:
                # Re-truncate to remaining turn byte budget safely.
                budget_chars = max(1, bytes_left // 4 if bytes_left >= 4 else 1)
                if res.ok:
                    res.content, res.truncated = truncate_tool_result(res.content, budget_chars)
                else:
                    res.error, res.truncated = truncate_tool_result(res.error or "budget exhausted", budget_chars)
                bytes_left = 0
            else:
                bytes_left -= used_bytes
            results.append(res)
        return results

    def close(self) -> None:
        """Close all attached MCP clients OUTSIDE the registry lock (idempotent, 1A)."""
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
            self._specs.clear()
            self._handlers.clear()
            self._servers.clear()
        for client in clients:
            try:
                client.close()
            except Exception:
                pass


__all__ = [
    "MAX_ARGS_BYTES",
    "MAX_CURSOR_BYTES",
    "MAX_DISCOVERY_BYTES",
    "MAX_DISCOVERY_PAGES",
    "MAX_RPC_BYTES",
    "MAX_TOOLS_PER_SERVER",
    "MAX_TURN_TOOL_BYTES",
    "MAX_TURN_TOOL_CALLS",
    "MCPCallResult",
    "MCPConfigError",
    "MCPToolSpec",
    "MCPTransportError",
    "MCP_LEGACY_STDIO_PROTOCOL_VERSION",
    "MCP_PROTOCOL_VERSION",
    "ServerMCPManager",
    "TRUNCATION_MARKER",
    "truncate_tool_result",
]
