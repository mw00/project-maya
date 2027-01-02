# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/modules.md
"""Idempotent single-schema ``maya-<id>.json`` configuration store.

Provides:
- Canonical single-schema ``maya-<id>.json`` reading and writing.
- Atomic file replacement with ``.bak`` backup of the prior file on modification.
- Structured recursive change reporting via ``diff_config(old, new)``.
- Preservation of ``user_overrides``, custom ``env`` entries, and manual ``args``
  across re-saves.
- Migration of legacy engine/config keys and manifest-declared
  ``legacy_config_keys`` into the canonical ``maya-<id>.json`` schema.

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from .registry import (
    IN_SCOPE_MODEL_IDS,
    OUT_OF_SCOPE_MODEL_IDS,
    Manifest,
    OutOfScopeModelError,
    normalize_backend,
    normalize_model_key,
    strict_json_loads,
    validate_config_value,
    validate_model_variant,
)

CONFIG_SCHEMA_VERSION = 1
CANONICAL_ENGINE = "maya-core"
DEFAULT_IGNORE_DIFF_KEYS: Tuple[str, ...] = ("installer.written",)

# Exact lowercase KV formats accepted by maya-core/q4_kv_config.h:93-117 for --kv in --serve mode (N20).
NATIVE_SERVE_KV_VALUES: frozenset[str] = frozenset({
    "f16",
    "fp16",
    "f32",
    "q8",
    "int8",
    "q4",
    "q4_0",
    "k8v4",
    "nvfp4",
    "mla_fp4",
    "mlafp4",
    "rq4",
    "seal4",
    "kvarn2",
    "kvarn3",
    "kvarn4",
    "kvarn5",
    "kvarn6",
    "kvarn7",
    "kvarn8",
})
# Exact lowercase KV formats accepted by maya-core/q4_kv_config.h:93-117 for --k / --v side overrides (N20).
NATIVE_SIDE_KV_VALUES: frozenset[str] = NATIVE_SERVE_KV_VALUES - frozenset({"k8v4"})
# Single shared supported settings.kv set: all valid native serve formats plus 'auto' (omits --kv at launch) (N20).
SUPPORTED_KV_VALUES: frozenset[str] = NATIVE_SERVE_KV_VALUES | frozenset({"auto"})

_IN_SCOPE_SET = frozenset(IN_SCOPE_MODEL_IDS)
_OUT_OF_SCOPE_SET = frozenset(OUT_OF_SCOPE_MODEL_IDS)
_SAFE_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

# Legacy binary names mapped to maya-core executable name.
_LEGACY_EXE_BASENAMES = frozenset({
    "maya",
    "maya-ds4",
    "maya-glm",
    "maya-hy4",
    "maya-ik2",
    "maya-nemochonk",
    "maya-qwen4moe",
    "maya-mm3",
    "maya-ling",
    "maya-qwen",
})

# Legacy top-level config keys -> canonical dotted target path.
LEGACY_CONFIG_KEY_MAP: Mapping[str, str] = {
    # Identity / engine
    "core_family": "model_id",
    "model_family": "model_id",
    "family": "model_id",
    "core_module": "model_id",
    "engine_module": "model_id",
    "module": "model_id",
    "core_exe": "exe",
    # Model file / directory
    "pack": "model_path",
    "glm_pack": "model_path",
    "gguf": "model_path",
    "gguf_dir": "model_path",
    "model_dir": "model_path",
    # Hardware
    "gpu": "gpus",
    # Engine settings formerly placed at top-level
    "ctx": "settings.ctx_max",
    "context": "settings.ctx_max",
    "max_context": "settings.ctx_max",
    "ctx_max": "settings.ctx_max",
    "kv": "settings.kv",
    "kv_type": "settings.kv",
    "qwen4moe_kv": "settings.kv",
    "threads": "settings.cpu_threads",
    "cpu_threads": "settings.cpu_threads",
    "prefill": "settings.prefill_chunk",
    "prefill_chunk": "settings.prefill_chunk",
    "parallel": "settings.parallel",
    "drafting": "settings.drafting",
    "spec_min_p": "settings.spec_min_p",
    "vram_reserve_mib": "settings.vram_reserve_mib",
    "reserve_gb": "settings.reserve_gb",
    "layer_split": "settings.layer_split",
    "prompt_cache": "settings.prompt_cache",
    "expert_cache": "settings.expert_cache",
    "kv_streaming": "settings.kv_streaming",
    "kv_resident": "settings.kv_resident",
    "mmproj": "settings.mmproj",
    "ple": "settings.ple",
    "mtp": "settings.mtp",
    "dflash": "settings.dflash",
    "dspark": "settings.dspark",
    "dfly2": "settings.dfly2",
    "ablate": "settings.ablate",
    "ablate_default": "settings.ablate_default",
    "control_vector": "settings.control_vector",
    "cvec_mode": "settings.cvec_mode",
    "cvec_dir": "settings.cvec_dir",
    "temperature": "settings.temperature",
    "top_p": "settings.top_p",
    "min_p": "settings.min_p",
    "top_k": "settings.top_k",
    "seed": "settings.seed",
    "greedy": "settings.greedy",
    "repeatable": "settings.repeatable",
    # Server settings
    "port": "server.port",
    "host": "server.host",
    "api_key": "server.api_key",
    "thinking_budget": "server.thinking_budget",
}

# Legacy CLI flags inside `args` that migrate into canonical config fields.
_LEGACY_ARG_TO_FIELD: Mapping[str, Tuple[str, str]] = {
    "--pack": ("model_path", "str"),
    "--glm-pack": ("model_path", "str"),
    "--gguf": ("model_path", "str"),
    "-m": ("model_path", "str"),
    "--ctx": ("settings.ctx_max", "int"),
    "--context": ("settings.ctx_max", "int"),
    "--threads": ("settings.cpu_threads", "int"),
    "--prefill": ("settings.prefill_chunk", "auto_int"),
}


class ConfigStoreError(Exception):
    """Raised when reading, migrating, validating, or saving a config fails."""


class MCPConfigError(ConfigStoreError):
    """Raised when an MCP configuration file or mapping fails strict local-only validation (1A)."""


MCP_MAX_CONFIG_BYTES: int = 1024 * 1024
MCP_MAX_NESTING: int = 32
MCP_MAX_SERVERS: int = 32
MCP_MAX_NAME_LEN: int = 64
MCP_MAX_ARGS: int = 128
MCP_MAX_ARG_LEN: int = 8192
MCP_MAX_ENV: int = 64
MCP_MAX_HEADERS: int = 64
MCP_DEFAULT_START_TIMEOUT_S: float = 120.0
MCP_DEFAULT_TIMEOUT_S: float = 60.0
MCP_MAX_TIMEOUT_S: float = 300.0
MCP_DEFAULT_MAX_ROUNDS: int = 8
MCP_MAX_ROUNDS: int = 32
MCP_DEFAULT_MAX_RESULT_CHARS: int = 20000
MCP_MAX_RESULT_CHARS: int = 100000

_MCP_FORBIDDEN_ENV_KEYS: frozenset[str] = frozenset({
    "PATH",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "NODE_OPTIONS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CURL_CA_BUNDLE",
    "REQUESTS_CA_BUNDLE",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "MAYA_API_KEY",
    "MAYA_CONTROL_API_KEY",
    "HF_TOKEN",
})

_MCP_FORBIDDEN_HEADER_NAMES: frozenset[str] = frozenset({
    "host",
    "content-type",
    "content-length",
    "accept",
    "transfer-encoding",
    "connection",
    "upgrade",
    "mcp-session-id",
    "mcp-protocol-version",
    "cookie",
    "set-cookie",
    "proxy-authorization",
    "proxy-connection",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "forwarded",
})

_MCP_ALLOWED_ENTRY_KEYS: frozenset[str] = frozenset({
    "transport",
    "command",
    "args",
    "env",
    "url",
    "headers",
    "allow_loopback",
    "disabled",
})

_MCP_ALLOWED_SETTINGS_KEYS: frozenset[str] = frozenset({
    "start_timeout_s",
    "timeout_s",
    "max_rounds",
    "max_result_chars",
})

_MCP_TOP_KEYS: frozenset[str] = frozenset({"mcp", "mcp_servers", "mcpServers"})


@dataclass(frozen=True)
class MCPSettings:
    """Validated controller-wide immutable MCP execution limits (1A)."""

    start_timeout_s: float = MCP_DEFAULT_START_TIMEOUT_S
    timeout_s: float = MCP_DEFAULT_TIMEOUT_S
    max_rounds: int = MCP_DEFAULT_MAX_ROUNDS
    max_result_chars: int = MCP_DEFAULT_MAX_RESULT_CHARS
    explicit_fields: Tuple[str, ...] = ()


@dataclass(frozen=True)
class MCPServerConfig:
    """Validated server-side MCP server definition (stdio or Streamable HTTP, 1A)."""

    name: str
    transport: str  # "stdio", "streamable_http", or "" when disabled tombstone
    command: Tuple[str, ...] = ()
    url: str = ""
    allow_loopback: bool = False
    env: Tuple[Tuple[str, str], ...] = ()
    headers: Tuple[Tuple[str, str], ...] = ()
    disabled: bool = False


@dataclass(frozen=True)
class MCPConfig:
    """Frozen validated controller-only MCP configuration with provenance (1A)."""

    servers: Tuple[MCPServerConfig, ...] = ()
    disabled_names: Tuple[str, ...] = ()
    settings: MCPSettings = field(default_factory=MCPSettings)
    sources: Tuple[str, ...] = ()
    explicit_empty: bool = False

    @property
    def active_servers(self) -> Tuple[MCPServerConfig, ...]:
        return tuple(s for s in self.servers if not s.disabled)

    @property
    def enabled(self) -> bool:
        return len(self.active_servers) > 0


def has_mcp_keys(mapping: Mapping[str, Any]) -> bool:
    """Return True when a mapping contains any canonical MCP controller keys."""
    return any(k in mapping for k in _MCP_TOP_KEYS)


def _check_json_nesting(obj: Any, *, depth: int = 0) -> None:
    if depth > MCP_MAX_NESTING:
        raise MCPConfigError(f"MCP configuration exceeds maximum JSON nesting depth ({MCP_MAX_NESTING})")
    if isinstance(obj, Mapping):
        for v in obj.values():
            _check_json_nesting(v, depth=depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            _check_json_nesting(v, depth=depth + 1)


def _has_control_or_nul(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            return True
    return False


def _validate_mcp_server_name(raw_name: Any) -> str:
    if not isinstance(raw_name, str) or not raw_name or len(raw_name) > MCP_MAX_NAME_LEN:
        raise MCPConfigError("MCP server name must be a non-empty string up to 64 characters")
    if _has_control_or_nul(raw_name) or "/" in raw_name or "\\" in raw_name or raw_name.strip() != raw_name:
        raise MCPConfigError("MCP server name contains disallowed characters or path separators")
    return raw_name


def _validate_mcp_url(raw_url: Any, *, allow_loopback: bool) -> str:
    if not isinstance(raw_url, str) or not raw_url.strip() or len(raw_url) > 2048:
        raise MCPConfigError("MCP HTTP url must be a non-empty string")
    if _has_control_or_nul(raw_url):
        raise MCPConfigError("MCP HTTP url contains control characters")
    parsed = urlsplit(raw_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("https", "http"):
        raise MCPConfigError("MCP HTTP url must use https:// (or explicit loopback http://)")
    if parsed.username is not None or parsed.password is not None:
        raise MCPConfigError("MCP HTTP url must not contain userinfo credentials")
    if parsed.fragment:
        raise MCPConfigError("MCP HTTP url must not contain a fragment")
    host = parsed.hostname
    if not host or "%" in host:
        raise MCPConfigError("MCP HTTP url has missing or invalid host")
    try:
        port = parsed.port
    except ValueError as exc:
        raise MCPConfigError("MCP HTTP url has invalid port") from exc
    if port is not None and (port < 1 or port > 65535):
        raise MCPConfigError("MCP HTTP url port out of range")
    if scheme == "http":
        if not allow_loopback:
            raise MCPConfigError("plaintext http:// MCP endpoint requires explicit allow_loopback: true")
        if host not in ("127.0.0.1", "::1"):
            raise MCPConfigError("allow_loopback http:// MCP endpoint must use literal 127.0.0.1 or [::1]")
        if port is None:
            raise MCPConfigError("allow_loopback http:// MCP endpoint requires an explicit port")
    return raw_url


def _parse_mcp_settings(raw: Any) -> MCPSettings:
    if raw is None:
        return MCPSettings()
    if not isinstance(raw, Mapping):
        raise MCPConfigError("'mcp' settings section must be a JSON object")
    unknown = sorted(set(str(k) for k in raw.keys()) - _MCP_ALLOWED_SETTINGS_KEYS)
    if unknown:
        raise MCPConfigError(f"unknown field(s) in 'mcp' settings: {', '.join(unknown)}")
    explicit: List[str] = []

    def _parse_pos_float(key: str, default: float) -> float:
        if key not in raw:
            return default
        val = raw[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise MCPConfigError(f"mcp.{key} must be a positive finite number")
        fv = float(val)
        if not math.isfinite(fv) or fv <= 0.0 or fv > MCP_MAX_TIMEOUT_S:
            raise MCPConfigError(f"mcp.{key} must be in (0, {MCP_MAX_TIMEOUT_S}]")
        explicit.append(key)
        return fv

    def _parse_pos_int(key: str, default: int, max_v: int) -> int:
        if key not in raw:
            return default
        val = raw[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise MCPConfigError(f"mcp.{key} must be a positive integer")
        if val < 1 or val > max_v:
            raise MCPConfigError(f"mcp.{key} must be between 1 and {max_v}")
        explicit.append(key)
        return int(val)

    return MCPSettings(
        start_timeout_s=_parse_pos_float("start_timeout_s", MCP_DEFAULT_START_TIMEOUT_S),
        timeout_s=_parse_pos_float("timeout_s", MCP_DEFAULT_TIMEOUT_S),
        max_rounds=_parse_pos_int("max_rounds", MCP_DEFAULT_MAX_ROUNDS, MCP_MAX_ROUNDS),
        max_result_chars=_parse_pos_int("max_result_chars", MCP_DEFAULT_MAX_RESULT_CHARS, MCP_MAX_RESULT_CHARS),
        explicit_fields=tuple(explicit),
    )


def _parse_mcp_server_entry(name: str, entry: Any) -> MCPServerConfig:
    if not isinstance(entry, Mapping):
        raise MCPConfigError(f"MCP server entry {name!r} must be a JSON object")
    unknown = sorted(set(str(k) for k in entry.keys()) - _MCP_ALLOWED_ENTRY_KEYS)
    if unknown:
        raise MCPConfigError(f"MCP server {name!r} has unknown execution field(s): {', '.join(unknown)}")

    disabled_raw = entry.get("disabled", False)
    if not isinstance(disabled_raw, bool):
        raise MCPConfigError(f"MCP server {name!r} 'disabled' must be boolean")
    if disabled_raw:
        return MCPServerConfig(name=name, transport="", disabled=True)

    has_cmd = "command" in entry and entry["command"] is not None
    has_url = "url" in entry and entry["url"] is not None
    if has_cmd and has_url:
        raise MCPConfigError(f"MCP server {name!r} cannot specify both 'command' and 'url'")
    if not has_cmd and not has_url:
        raise MCPConfigError(f"MCP server {name!r} must specify either 'command' (stdio) or 'url' (streamable_http)")

    raw_transport = entry.get("transport")
    if raw_transport is not None:
        if not isinstance(raw_transport, str):
            raise MCPConfigError(f"MCP server {name!r} 'transport' must be a string")
        t_norm = raw_transport.strip().lower()
        if t_norm == "http":
            t_norm = "streamable_http"
        if t_norm not in ("stdio", "streamable_http"):
            raise MCPConfigError(f"MCP server {name!r} has unsupported transport {raw_transport!r}")
    else:
        t_norm = "stdio" if has_cmd else "streamable_http"

    if t_norm == "stdio":
        if not has_cmd:
            raise MCPConfigError(f"MCP stdio server {name!r} requires 'command'")
        if "headers" in entry or "allow_loopback" in entry:
            raise MCPConfigError(f"MCP stdio server {name!r} cannot specify HTTP-only fields")
        cmd_raw = entry["command"]
        args_raw = entry.get("args")
        if isinstance(cmd_raw, str):
            if not cmd_raw.strip() or "\x00" in cmd_raw or len(cmd_raw) > MCP_MAX_ARG_LEN:
                raise MCPConfigError(f"MCP stdio server {name!r} has invalid command string")
            if args_raw is None:
                argv: List[str] = [cmd_raw]
            else:
                if not isinstance(args_raw, list) or len(args_raw) > MCP_MAX_ARGS:
                    raise MCPConfigError(f"MCP stdio server {name!r} 'args' must be a list of up to {MCP_MAX_ARGS} strings")
                argv = [cmd_raw]
                for a in args_raw:
                    if not isinstance(a, str) or "\x00" in a or len(a) > MCP_MAX_ARG_LEN:
                        raise MCPConfigError(f"MCP stdio server {name!r} contains invalid arg")
                    argv.append(a)
        elif isinstance(cmd_raw, list):
            if args_raw is not None:
                raise MCPConfigError(f"MCP stdio server {name!r} cannot combine list 'command' with separate 'args'")
            if not cmd_raw or len(cmd_raw) > MCP_MAX_ARGS + 1:
                raise MCPConfigError(f"MCP stdio server {name!r} list 'command' must be non-empty")
            argv = []
            for a in cmd_raw:
                if not isinstance(a, str) or not a or "\x00" in a or len(a) > MCP_MAX_ARG_LEN:
                    raise MCPConfigError(f"MCP stdio server {name!r} contains invalid command item")
                argv.append(a)
        else:
            raise MCPConfigError(f"MCP stdio server {name!r} 'command' must be a string or string list")

        env_pairs: List[Tuple[str, str]] = []
        env_raw = entry.get("env")
        if env_raw is not None:
            if not isinstance(env_raw, Mapping) or len(env_raw) > MCP_MAX_ENV:
                raise MCPConfigError(f"MCP stdio server {name!r} 'env' must be an object with at most {MCP_MAX_ENV} pairs")
            for ek, ev in env_raw.items():
                if not isinstance(ek, str) or not ek or "=" in ek or _has_control_or_nul(ek):
                    raise MCPConfigError(f"MCP stdio server {name!r} has invalid env key")
                if ek.upper() in _MCP_FORBIDDEN_ENV_KEYS or ek.upper().startswith("DYLD_"):
                    raise MCPConfigError(f"MCP stdio server {name!r} forbids setting environment variable {ek!r}")
                if not isinstance(ev, str) or "\x00" in ev or len(ev) > MCP_MAX_ARG_LEN:
                    raise MCPConfigError(f"MCP stdio server {name!r} has invalid env value for {ek!r}")
                env_pairs.append((ek, ev))
        return MCPServerConfig(
            name=name,
            transport="stdio",
            command=tuple(argv),
            env=tuple(env_pairs),
            disabled=False,
        )

    # Streamable HTTP transport
    if not has_url:
        raise MCPConfigError(f"MCP HTTP server {name!r} requires 'url'")
    if "args" in entry or "env" in entry:
        raise MCPConfigError(f"MCP HTTP server {name!r} cannot specify stdio-only fields")
    allow_lb = entry.get("allow_loopback", False)
    if not isinstance(allow_lb, bool):
        raise MCPConfigError(f"MCP HTTP server {name!r} 'allow_loopback' must be boolean")
    url_val = _validate_mcp_url(entry["url"], allow_loopback=allow_lb)

    hdr_pairs: List[Tuple[str, str]] = []
    seen_hdrs: set[str] = set()
    hdr_raw = entry.get("headers")
    if hdr_raw is not None:
        if not isinstance(hdr_raw, Mapping) or len(hdr_raw) > MCP_MAX_HEADERS:
            raise MCPConfigError(f"MCP HTTP server {name!r} 'headers' must be an object with at most {MCP_MAX_HEADERS} pairs")
        for hk, hv in hdr_raw.items():
            if not isinstance(hk, str) or not hk or _has_control_or_nul(hk) or ":" in hk or hk.strip() != hk:
                raise MCPConfigError(f"MCP HTTP server {name!r} has invalid header name")
            hk_low = hk.lower()
            if hk_low in _MCP_FORBIDDEN_HEADER_NAMES:
                raise MCPConfigError(f"MCP HTTP server {name!r} forbids overriding header {hk!r}")
            if hk_low in seen_hdrs:
                raise MCPConfigError(f"MCP HTTP server {name!r} contains duplicate header {hk!r}")
            seen_hdrs.add(hk_low)
            if not isinstance(hv, str) or "\r" in hv or "\n" in hv or "\x00" in hv or len(hv) > MCP_MAX_ARG_LEN:
                raise MCPConfigError(f"MCP HTTP server {name!r} has invalid header value for {hk!r}")
            hdr_pairs.append((hk, hv))

    return MCPServerConfig(
        name=name,
        transport="streamable_http",
        url=url_val,
        allow_loopback=allow_lb,
        headers=tuple(hdr_pairs),
        disabled=False,
    )


def parse_mcp_config(
    mapping: Any,
    *,
    source: str = "<memory>",
    dedicated: bool = False,
) -> MCPConfig:
    """Parse and validate controller-only MCP configuration from a decoded JSON object (1A)."""
    if not isinstance(mapping, Mapping):
        raise MCPConfigError("MCP configuration root must be a JSON object")
    _check_json_nesting(mapping)

    has_snake = "mcp_servers" in mapping
    has_camel = "mcpServers" in mapping
    has_legacy = dedicated and (not has_snake) and (not has_camel) and ("servers" in mapping)
    has_settings = "mcp" in mapping

    if dedicated and not (has_snake or has_camel or has_legacy or has_settings):
        raise MCPConfigError(
            "MCP configuration file must declare 'mcp_servers', 'mcpServers', or 'mcp' (missing recognised key)"
        )

    settings = _parse_mcp_settings(mapping.get("mcp") if has_settings else None)
    ordered_active: Dict[str, MCPServerConfig] = {}
    disabled_names: List[str] = []

    sections: List[Tuple[str, Any]] = []
    if has_snake:
        sections.append(("mcp_servers", mapping["mcp_servers"]))
    if has_camel:
        sections.append(("mcpServers", mapping["mcpServers"]))
    if has_legacy:
        sections.append(("servers", mapping["servers"]))

    saw_server_map = False
    for sec_name, sec_obj in sections:
        if not isinstance(sec_obj, Mapping):
            raise MCPConfigError(f"MCP '{sec_name}' section must be a JSON object")
        saw_server_map = True
        for raw_name, raw_entry in sec_obj.items():
            sname = _validate_mcp_server_name(raw_name)
            parsed_entry = _parse_mcp_server_entry(sname, raw_entry)
            if parsed_entry.disabled:
                ordered_active.pop(sname, None)
                if sname not in disabled_names:
                    disabled_names.append(sname)
            else:
                if sname in disabled_names:
                    disabled_names.remove(sname)
                ordered_active[sname] = parsed_entry

    if len(ordered_active) > MCP_MAX_SERVERS:
        raise MCPConfigError(f"MCP configuration exceeds maximum active server limit ({MCP_MAX_SERVERS})")

    return MCPConfig(
        servers=tuple(ordered_active.values()),
        disabled_names=tuple(disabled_names),
        settings=settings,
        sources=(source,),
        explicit_empty=bool(saw_server_map and not ordered_active),
    )


def validate_mcp_config_path(raw_path: Any, *, cwd: Optional[Path | str] = None) -> Path:
    """Validate and resolve a local-only ``--mcp-config`` file path against the caller's original CWD (1A)."""
    if not isinstance(raw_path, str):
        raise MCPConfigError("--mcp-config requires a local file path")
    s = raw_path.strip()
    if not s or _has_control_or_nul(s):
        raise MCPConfigError("--mcp-config path cannot be empty or contain control characters")
    if s == "-":
        raise MCPConfigError("--mcp-config cannot read from stdin ('-')")
    low = s.lower()
    if re.match(r"^[a-z][a-z0-9+.-]*://", low):
        raise MCPConfigError("--mcp-config requires a local file path, not a URL")
    if s.startswith("\\\\") or s.startswith("//"):
        raise MCPConfigError("--mcp-config refuses UNC or network-share paths")
    if low.startswith("/dev/") or low.startswith("/proc/") or low.startswith("\\\\.\\"):
        raise MCPConfigError("--mcp-config refuses device or special pseudo-files")
    p = Path(s).expanduser()
    if not p.is_absolute():
        base = Path(cwd) if cwd is not None else Path.cwd()
        p = base / p
    return p


def _check_local_mcp_file_trust(path: Path, *, check_permissions: bool = True) -> bytes:
    """Open local regular MCP config file with no-follow semantics, size bound, and permission checks (1A)."""
    if path.is_symlink():
        raise MCPConfigError("MCP configuration file must not be a symlink")
    cur = path
    ancestors: List[Path] = []
    while True:
        ancestors.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    for anc in ancestors[1:]:
        if anc.is_symlink():
            raise MCPConfigError("MCP configuration ancestor directory must not be a symlink")
        if check_permissions and os.name != "nt":
            try:
                ast = anc.lstat()
            except OSError as exc:
                raise MCPConfigError("cannot stat MCP configuration ancestor directory") from exc
            if (ast.st_mode & stat.S_IWOTH) and not (ast.st_mode & stat.S_ISVTX):
                raise MCPConfigError("MCP configuration resides under a world-writable directory")

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise MCPConfigError("cannot open MCP configuration file") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MCPConfigError("MCP configuration path must be a regular local file")
        if st.st_size > MCP_MAX_CONFIG_BYTES:
            raise MCPConfigError(f"MCP configuration file exceeds {MCP_MAX_CONFIG_BYTES} byte limit")
        if check_permissions and os.name != "nt":
            if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise MCPConfigError("MCP configuration file must not be group-writable or world-writable")
            if hasattr(os, "geteuid") and st.st_uid not in (os.geteuid(), 0):
                raise MCPConfigError("MCP configuration file must be owned by the current user or root")
        chunks: List[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MCP_MAX_CONFIG_BYTES:
                raise MCPConfigError(f"MCP configuration file exceeds {MCP_MAX_CONFIG_BYTES} byte limit")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_mcp_config_file(
    path: Path | str,
    *,
    dedicated: bool = True,
    cwd: Optional[Path | str] = None,
    check_permissions: bool = True,
) -> MCPConfig:
    """Safely open, strictly decode (UTF-8 + optional BOM), and validate a local MCP JSON file (1A)."""
    resolved = validate_mcp_config_path(str(path), cwd=cwd)
    raw_bytes = _check_local_mcp_file_trust(resolved, check_permissions=check_permissions)
    try:
        text = raw_bytes.decode("utf-8-sig", errors="strict")
        data = strict_json_loads(text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise MCPConfigError("invalid UTF-8 or JSON in MCP configuration file") from exc
    return parse_mcp_config(data, source=str(resolved), dedicated=dedicated)


def extract_mcp_config_from_raw_config_file(
    path: Path | str,
    *,
    cwd: Optional[Path | str] = None,
    check_permissions: bool = True,
) -> Optional[MCPConfig]:
    """Extract optional MCP sections from an explicitly trusted model ``--config FILE`` before migration (1A)."""
    resolved = validate_mcp_config_path(str(path), cwd=cwd)
    raw_bytes = _check_local_mcp_file_trust(resolved, check_permissions=check_permissions)
    try:
        text = raw_bytes.decode("utf-8-sig", errors="strict")
        data = strict_json_loads(text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise MCPConfigError("invalid UTF-8 or JSON in configuration file") from exc
    if not isinstance(data, Mapping) or not has_mcp_keys(data):
        return None
    return parse_mcp_config(data, source=str(resolved), dedicated=False)


def merge_mcp_configs(
    base: Optional[MCPConfig],
    overlay: Optional[MCPConfig],
) -> MCPConfig:
    """Merge trusted model-config MCP block first, then explicit ``--mcp-config`` overlay (1A)."""
    if base is None and overlay is None:
        return MCPConfig()
    if base is None:
        return overlay  # type: ignore[return-value]
    if overlay is None:
        return base

    merged_map: Dict[str, MCPServerConfig] = {s.name: s for s in base.active_servers}
    disabled_set = set(base.disabled_names)
    for dname in overlay.disabled_names:
        merged_map.pop(dname, None)
        disabled_set.add(dname)
    for srv in overlay.active_servers:
        disabled_set.discard(srv.name)
        merged_map[srv.name] = srv
    if len(merged_map) > MCP_MAX_SERVERS:
        raise MCPConfigError(f"merged MCP configuration exceeds maximum active server limit ({MCP_MAX_SERVERS})")

    ov_exp = set(overlay.settings.explicit_fields)
    merged_settings = MCPSettings(
        start_timeout_s=(
            overlay.settings.start_timeout_s if "start_timeout_s" in ov_exp else base.settings.start_timeout_s
        ),
        timeout_s=(overlay.settings.timeout_s if "timeout_s" in ov_exp else base.settings.timeout_s),
        max_rounds=(overlay.settings.max_rounds if "max_rounds" in ov_exp else base.settings.max_rounds),
        max_result_chars=(
            overlay.settings.max_result_chars if "max_result_chars" in ov_exp else base.settings.max_result_chars
        ),
        explicit_fields=tuple(sorted(set(base.settings.explicit_fields) | ov_exp)),
    )
    return MCPConfig(
        servers=tuple(merged_map.values()),
        disabled_names=tuple(sorted(disabled_set)),
        settings=merged_settings,
        sources=tuple(base.sources) + tuple(overlay.sources),
        explicit_empty=(not merged_map and (base.explicit_empty or overlay.explicit_empty)),
    )


@dataclass(frozen=True)
class ConfigChange:
    """One field-level difference between an old and new config."""

    path: str
    kind: str  # "added", "removed", "changed"
    old: Any = None
    new: Any = None

    def format_line(self) -> str:
        if self.kind == "added":
            return f"{self.path}: added {self.new!r}"
        if self.kind == "removed":
            return f"{self.path}: removed {self.old!r}"
        return f"{self.path}: {self.old!r} -> {self.new!r}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "old": self.old,
            "new": self.new,
        }


@dataclass(frozen=True)
class ConfigDiff:
    """Structured change summary returned by ``diff_config(old, new)``."""

    changes: Tuple[ConfigChange, ...] = ()

    @property
    def has_changes(self) -> bool:
        return bool(self.changes)

    @property
    def added(self) -> Tuple[ConfigChange, ...]:
        return tuple(c for c in self.changes if c.kind == "added")

    @property
    def removed(self) -> Tuple[ConfigChange, ...]:
        return tuple(c for c in self.changes if c.kind == "removed")

    @property
    def changed(self) -> Tuple[ConfigChange, ...]:
        return tuple(c for c in self.changes if c.kind == "changed")

    def summary(self) -> str:
        if not self.changes:
            return "no changes"
        return "; ".join(change.format_line() for change in self.changes)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_changes": self.has_changes,
            "summary": self.summary(),
            "changes": [change.to_dict() for change in self.changes],
        }


@dataclass
class MigrationResult:
    """Result of migrating a raw/legacy config dictionary into canonical schema."""

    config: Dict[str, Any]
    migrated_keys: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def was_migrated(self) -> bool:
        return bool(self.migrated_keys)


@dataclass
class SaveResult:
    """Result of an idempotent atomic save operation."""

    path: Path
    changed: bool
    config: Dict[str, Any]
    diff: ConfigDiff
    backup_path: Optional[Path] = None
    migrated_keys: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()


def _values_equal(left: Any, right: Any) -> bool:
    """Exact equality that distinguishes ``bool`` from ``int`` (``True != 1``)."""
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left.keys()) != set(right.keys()):
            return False
        return all(_values_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(_values_equal(a, b) for a, b in zip(left, right))
    return bool(left == right)


def diff_config(
    old: Optional[Mapping[str, Any]],
    new: Mapping[str, Any],
    *,
    ignore_keys: Sequence[str] = DEFAULT_IGNORE_DIFF_KEYS,
) -> ConfigDiff:
    """Compute a deterministic, structured diff between two configuration mappings."""
    ignored = frozenset(ignore_keys)
    found: List[ConfigChange] = []

    def _walk(prefix: str, left: Any, right: Any) -> None:
        if prefix and prefix in ignored:
            return
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            all_keys = sorted(set(left.keys()) | set(right.keys()), key=str)
            for key in all_keys:
                child = f"{prefix}.{key}" if prefix else str(key)
                if child in ignored:
                    continue
                in_left = key in left
                in_right = key in right
                if not in_left:
                    found.append(ConfigChange(path=child, kind="added", old=None, new=copy.deepcopy(right[key])))
                elif not in_right:
                    found.append(ConfigChange(path=child, kind="removed", old=copy.deepcopy(left[key]), new=None))
                else:
                    _walk(child, left[key], right[key])
            return
        if not _values_equal(left, right):
            found.append(
                ConfigChange(
                    path=prefix or "<root>",
                    kind="changed",
                    old=copy.deepcopy(left),
                    new=copy.deepcopy(right),
                )
            )

    _walk("", {} if old is None else old, new)
    return ConfigDiff(changes=tuple(found))


def config_path_for(root: Path | str, model_id: str, *, strict_scope: bool = True) -> Path:
    """Return canonical ``<root>/maya-<id>.json`` path for ``model_id``."""
    canonical = normalize_model_key(model_id)
    if not canonical or not _SAFE_MODEL_ID_RE.match(canonical):
        raise ConfigStoreError(f"invalid model id for config filename: {model_id!r}")
    if strict_scope:
        if canonical in _OUT_OF_SCOPE_SET:
            raise OutOfScopeModelError(canonical)
        if canonical not in _IN_SCOPE_SET:
            raise ConfigStoreError(
                f"model {model_id!r} is not in the 6-model cutover scope ({', '.join(IN_SCOPE_MODEL_IDS)})"
            )
    return Path(root) / f"maya-{canonical}.json"


def _normalize_gpus(raw: Any) -> List[int]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw < 0:
            raise ConfigStoreError(f"GPU index must be non-negative, got {raw}")
        return [int(raw)]
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        raise ConfigStoreError(f"invalid gpu selection {raw!r}")
    gpus: List[int] = []
    for item in parts:
        if isinstance(item, bool):
            raise ConfigStoreError(f"invalid GPU index {item!r}")
        try:
            idx = int(item)
        except (TypeError, ValueError) as exc:
            raise ConfigStoreError(f"invalid GPU index {item!r}") from exc
        if idx < 0:
            raise ConfigStoreError(f"GPU index must be non-negative, got {idx}")
        if idx not in gpus:
            gpus.append(idx)
    return gpus


def _normalize_exe(exe: str) -> Tuple[str, bool]:
    """Normalize a legacy per-model executable path to ``maya-core``."""
    cleaned = exe.strip()
    if not cleaned:
        return "build/maya-core", True
    path = Path(cleaned)
    stem = path.stem.lower()
    suffix = path.suffix
    if stem in _LEGACY_EXE_BASENAMES:
        replaced = path.with_name(f"maya-core{suffix}")
        return replaced.as_posix() if "/" in cleaned or not str(replaced).startswith("\\") else str(replaced), True
    return cleaned, False


def _set_nested_if_absent(root: Dict[str, Any], dotted_path: str, value: Any) -> bool:
    parts = dotted_path.split(".")
    cursor = root
    for part in parts[:-1]:
        node = cursor.get(part)
        if not isinstance(node, dict):
            node = {}
            cursor[part] = node
        cursor = node
    leaf = parts[-1]
    if leaf in cursor and cursor[leaf] not in (None, "", [], {}):
        return False
    cursor[leaf] = copy.deepcopy(value)
    return True


def _parse_arg_pairs(args: Sequence[str]) -> List[Tuple[str, Optional[str]]]:
    """Group CLI argv tokens into ``(flag_or_token, optional_value)`` pairs."""
    pairs: List[Tuple[str, Optional[str]]] = []
    idx = 0
    items = [str(a) for a in args]
    while idx < len(items):
        token = items[idx]
        if token.startswith("-"):
            if "=" in token and token.startswith("--"):
                flag, val = token.split("=", 1)
                pairs.append((flag, val))
                idx += 1
                continue
            if idx + 1 < len(items) and not items[idx + 1].startswith("-"):
                pairs.append((token, items[idx + 1]))
                idx += 2
                continue
            pairs.append((token, None))
            idx += 1
            continue
        pairs.append((token, None))
        idx += 1
    return pairs


def _flatten_arg_pairs(pairs: Sequence[Tuple[str, Optional[str]]]) -> List[str]:
    out: List[str] = []
    for flag, val in pairs:
        out.append(flag)
        if val is not None:
            out.append(val)
    return out


def apply_setup_settings(doc: Dict[str, Any], overrides: Mapping[str, Any]) -> None:
    """Apply explicit choices to a staged config or an in-memory launch copy."""
    if not overrides:
        return
    allowed = {"ctx_max", "parallel", "kv", "ram_gb", "vram_reserve_mib", "ablate", "ablate_default"}
    if not overrides.keys() <= allowed:
        raise ConfigStoreError("unsupported setup preference")
    settings = doc["settings"] = dict(doc.get("settings") or {})
    flags = {"--" + key.replace("_", "-") for key in overrides}
    if "ctx_max" in overrides:
        flags.update(("--ctx", "--context", "--max-context"))
    for key, value in overrides.items():
        doc.pop(key, None)
        if value is None:
            settings.pop(key, None)
        else:
            settings[key] = value
    # Native arguments follow structured settings in the final command.
    # Keep unrelated arguments (including repeated and inline values) verbatim.
    for source in (doc, settings):
        for field_name in ("args", "extra_args"):
            args = source.get(field_name)
            if not isinstance(args, list):
                continue
            _reject_app_only_saved_args(args, field_name=field_name)
            keep = []
            i = 0
            while i < len(args):
                flag, eq, _ = str(args[i]).partition("=")
                if flag not in flags:
                    keep.append(args[i])
                elif not eq and i + 1 < len(args) and not str(args[i + 1]).startswith("-"):
                    i += 1
                i += 1
            source[field_name] = keep


def _coerce_arg_value(kind: str, raw: str) -> Any:
    if kind == "int":
        try:
            return int(raw, 10)
        except ValueError:
            return raw
    if kind == "auto_int":
        if raw.strip().lower() == "auto":
            return "auto"
        try:
            return int(raw, 10)
        except ValueError:
            return raw
    return raw


def _empty_user_overrides() -> Dict[str, Any]:
    return {"settings": {}, "env": {}, "args": []}


def _reject_app_only_saved_args(args: Sequence[Any], *, field_name: str = "args") -> None:
    """Reject app-only options (such as ``--mcp-config``) inside saved engine argument lists (C2)."""
    for item in args:
        tok = str(item)
        if tok == "--mcp-config" or tok.startswith("--mcp-config="):
            raise ConfigStoreError(
                f"app-only option '--mcp-config' is not allowed inside saved '{field_name}'; "
                "configure top-level 'mcp_servers'/'mcpServers' or pass CLI '--mcp-config'"
            )


def _normalize_user_overrides(raw: Any) -> Dict[str, Any]:
    out = _empty_user_overrides()
    if not isinstance(raw, Mapping):
        return out
    for key, val in raw.items():
        if key == "settings" and isinstance(val, Mapping):
            out["settings"] = {str(k): copy.deepcopy(v) for k, v in val.items()}
        elif key == "env" and isinstance(val, Mapping):
            out["env"] = {str(k): str(v) for k, v in val.items()}
        elif key == "args" and isinstance(val, list):
            _reject_app_only_saved_args(val, field_name="user_overrides.args")
            out["args"] = [str(v) for v in val]
        elif key == "gpus" and val is not None:
            out["gpus"] = _normalize_gpus(val)
        else:
            out[str(key)] = copy.deepcopy(val)
    return out


def migrate_legacy_config(
    raw: Mapping[str, Any],
    *,
    model_id: Optional[str] = None,
    manifest: Optional[Manifest] = None,
    extra_key_map: Optional[Mapping[str, str]] = None,
    strict_scope: bool = True,
) -> MigrationResult:
    """Migrate a raw or legacy config mapping into the canonical ``maya-<id>.json`` schema."""
    if not isinstance(raw, Mapping):
        raise ConfigStoreError("configuration root must be a JSON object")

    migrated_keys: List[str] = []
    warnings: List[str] = []

    def _mark_migrated(key: str) -> None:
        if key not in migrated_keys:
            migrated_keys.append(key)

    canonical: Dict[str, Any] = {
        "schema_version": CONFIG_SCHEMA_VERSION,
        "model_id": "",
        "engine": CANONICAL_ENGINE,
        "exe": "build/maya-core",
        "model_path": "",
        "backend": "auto",
        "quant": None,
        "gpus": [],
        "settings": {},
        "args": [],
        "env": {},
        "user_overrides": _empty_user_overrides(),
        "server": {},
        "installer": {},
    }

    # Copy already-canonical sections first so they take priority over legacy keys.
    if isinstance(raw.get("settings"), Mapping):
        canonical["settings"] = copy.deepcopy(dict(raw["settings"]))
        for s_arg_k in ("args", "extra_args"):
            if isinstance(canonical["settings"].get(s_arg_k), list):
                _reject_app_only_saved_args(canonical["settings"][s_arg_k], field_name=f"settings.{s_arg_k}")
    if isinstance(raw.get("env"), Mapping):
        canonical["env"] = {str(k): str(v) for k, v in raw["env"].items()}
    if isinstance(raw.get("server"), Mapping):
        canonical["server"] = copy.deepcopy(dict(raw["server"]))
    if isinstance(raw.get("installer"), Mapping):
        canonical["installer"] = copy.deepcopy(dict(raw["installer"]))
    if "user_overrides" in raw:
        canonical["user_overrides"] = _normalize_user_overrides(raw["user_overrides"])
    if isinstance(raw.get("model_path"), str) and raw["model_path"]:
        canonical["model_path"] = raw["model_path"]
    # Preserve raw companion & shard fields so deletion reference scans never miss them (P0-S2).
    for comp_key in ("draft_model_path", "drafter_path", "mmproj_path", "vision_path", "engram_path"):
        if isinstance(raw.get(comp_key), str) and raw[comp_key].strip():
            canonical[comp_key] = raw[comp_key].strip()
    for list_key in ("companion_files", "shards", "extra_args"):
        if isinstance(raw.get(list_key), list):
            if list_key == "extra_args":
                _reject_app_only_saved_args(raw[list_key], field_name="extra_args")
            canonical[list_key] = copy.deepcopy(list(raw[list_key]))
    if raw.get("quant") is not None:
        raw_q = str(raw["quant"]).strip()
        if raw_q:
            if raw_q.startswith("-") or not re.match(r"^[A-Za-z0-9._+-]{1,48}$", raw_q):
                raise ConfigStoreError("invalid quantisation identifier in config")
        canonical["quant"] = raw_q
    for meta_keep in ("display_name", "format", "import_root", "library_id"):
        if isinstance(raw.get(meta_keep), str) and raw[meta_keep].strip():
            canonical[meta_keep] = raw[meta_keep].strip()
    if isinstance(raw.get("require_verified_revisions"), bool):
        canonical["require_verified_revisions"] = raw["require_verified_revisions"]
    if isinstance(raw.get("shard_group"), Mapping):
        canonical["shard_group"] = copy.deepcopy(dict(raw["shard_group"]))
    if isinstance(raw.get("model_identity"), Mapping):
        canonical["model_identity"] = copy.deepcopy(dict(raw["model_identity"]))
    if isinstance(raw.get("verified_revisions"), Mapping):
        canonical["verified_revisions"] = {
            str(k): str(v) for k, v in raw["verified_revisions"].items() if isinstance(k, str) and isinstance(v, str)
        }
    if "gpus" in raw and raw["gpus"] is not None:
        canonical["gpus"] = _normalize_gpus(raw["gpus"])

    # Determine model_id from explicit arg, manifest, canonical field, core_engine, or installer.
    resolved_id = ""
    if model_id:
        resolved_id = normalize_model_key(model_id)
    elif manifest is not None:
        resolved_id = manifest.id
    elif isinstance(raw.get("model_id"), str) and raw["model_id"].strip():
        resolved_id = normalize_model_key(raw["model_id"])

    # Handle legacy `core_engine` nested block if present.
    if isinstance(raw.get("core_engine"), Mapping):
        ce = raw["core_engine"]
        _mark_migrated("core_engine")
        if not resolved_id and isinstance(ce.get("module"), str) and ce["module"].strip():
            resolved_id = normalize_model_key(ce["module"])
        if not canonical["model_path"] and isinstance(ce.get("model"), str) and ce["model"]:
            canonical["model_path"] = ce["model"]
        if isinstance(ce.get("backend"), str) and ce["backend"]:
            canonical["backend"] = normalize_backend(ce["backend"]) or ce["backend"]

    # Engine field normalization.
    if "engine" in raw:
        raw_engine = str(raw["engine"]).strip().lower()
        if raw_engine and raw_engine != CANONICAL_ENGINE:
            _mark_migrated("engine")
            warnings.append(f"migrated legacy engine {raw['engine']!r} -> {CANONICAL_ENGINE!r}")

    # Executable normalization.
    if isinstance(raw.get("exe"), str) and raw["exe"].strip():
        norm_exe, changed_exe = _normalize_exe(raw["exe"])
        canonical["exe"] = norm_exe
        if changed_exe:
            _mark_migrated("exe")
            warnings.append(f"migrated legacy exe {raw['exe']!r} -> {norm_exe!r}")

    # Backend normalization & strict allowlist validation (P1-06).
    if isinstance(raw.get("backend"), str) and raw["backend"].strip():
        raw_be = raw["backend"].strip()
        norm_be = normalize_backend(raw_be) or raw_be.lower()
        if not (
            norm_be in ("auto", "cpu", "cuda", "cuda12", "cuda13", "hip", "hip-win", "sycl", "metal")
            or re.match(r"^hip-rocm[0-9]+$", norm_be)
        ):
            raise ConfigStoreError("unsupported backend identifier in config")
        canonical["backend"] = norm_be
        if norm_be != raw_be:
            _mark_migrated("backend")
            warnings.append(f"normalized backend {raw_be!r} -> {norm_be!r}")

    # Build combined key migration table (global + manifest.legacy_config_keys + caller overrides).
    key_map: Dict[str, str] = dict(LEGACY_CONFIG_KEY_MAP)
    manifest_legacy_keys: set[str] = set()
    if manifest is not None:
        for entry in manifest.legacy_config_keys:
            if "->" in entry:
                src_key, dst_path = [seg.strip() for seg in entry.split("->", 1)]
                if src_key and dst_path:
                    key_map[src_key] = dst_path
                    manifest_legacy_keys.add(src_key)
            else:
                manifest_legacy_keys.add(entry)
    if extra_key_map:
        key_map.update(extra_key_map)

    canonical_top_keys = set(canonical.keys()) | {"core_engine"} | _MCP_TOP_KEYS
    for key, value in raw.items():
        if key in canonical_top_keys or value is None:
            continue
        if key in key_map:
            target = key_map[key]
            _mark_migrated(key)
            if key == "ablate" and isinstance(value, Mapping):
                # v1 stored metadata about the direction alongside its file.
                # Preserve the canonical settings first, then the record, then args.
                for field in ("file", "path"):
                    direction = value.get(field)
                    if isinstance(direction, str) and direction.strip():
                        canonical["settings"].setdefault("ablate", direction.strip())
                        break
                default = value.get("default")
                if isinstance(default, bool):
                    default = "on" if default else "off"
                if isinstance(default, str) and default.strip().lower() in ("on", "off"):
                    canonical["settings"].setdefault("ablate_default", default.strip().lower())
                continue
            if target == "model_id":
                if not resolved_id and isinstance(value, str) and value.strip():
                    resolved_id = normalize_model_key(value)
                continue
            if target == "gpus":
                if not canonical["gpus"]:
                    canonical["gpus"] = _normalize_gpus(value)
                else:
                    warnings.append(f"ignored legacy key {key!r} because canonical 'gpus' is already set")
                continue
            if target == "exe":
                if canonical["exe"] == "build/maya-core" and isinstance(value, str) and value.strip():
                    norm_exe, _ = _normalize_exe(value)
                    canonical["exe"] = norm_exe
                continue
            applied = _set_nested_if_absent(canonical, target, value)
            if not applied:
                warnings.append(f"ignored legacy key {key!r} because {target!r} is already set")
            continue
        if key in manifest_legacy_keys:
            _mark_migrated(key)
            applied = _set_nested_if_absent(canonical, f"settings.{key}", value)
            if not applied:
                warnings.append(f"ignored manifest legacy key {key!r} because settings.{key} is already set")
            continue

    # Check installer.family for model_id fallback and normalization.
    inst = canonical["installer"]
    if isinstance(inst.get("family"), str) and inst["family"].strip():
        inst_family = normalize_model_key(inst["family"])
        if not resolved_id:
            resolved_id = inst_family
        if inst_family != inst["family"]:
            inst.setdefault("legacy_family", inst["family"])
            inst["family"] = inst_family
            _mark_migrated("installer.family")

    # Migrate legacy CLI flags embedded inside `args`, keeping manual/canonical flags intact.
    if isinstance(raw.get("args"), list):
        _reject_app_only_saved_args(raw["args"], field_name="args")
        kept_pairs: List[Tuple[str, Optional[str]]] = []
        for flag, val in _parse_arg_pairs(raw["args"]):
            if isinstance(raw.get("ablate"), Mapping) and flag in ("--ablate", "--ablate-default") and val is not None:
                field = "ablate" if flag == "--ablate" else "ablate_default"
                if field == "ablate_default":
                    val = val.strip().lower()
                    if val not in ("on", "off"):
                        raise ConfigStoreError("legacy --ablate-default must be on or off")
                canonical["settings"].setdefault(field, val)
                _mark_migrated(f"args:{flag}")
                continue
            if flag in _LEGACY_ARG_TO_FIELD and val is not None:
                target, kind = _LEGACY_ARG_TO_FIELD[flag]
                coerced = _coerce_arg_value(kind, val)
                _set_nested_if_absent(canonical, target, coerced)
                _mark_migrated(f"args:{flag}")
                continue
            kept_pairs.append((flag, val))
        canonical["args"] = _flatten_arg_pairs(kept_pairs)

    if not resolved_id:
        raise ConfigStoreError("cannot determine canonical model_id for configuration")

    if strict_scope:
        if resolved_id in _OUT_OF_SCOPE_SET:
            raise OutOfScopeModelError(resolved_id)
        if resolved_id not in _IN_SCOPE_SET:
            raise ConfigStoreError(
                f"model_id {resolved_id!r} is outside the 6-model cutover scope ({', '.join(IN_SCOPE_MODEL_IDS)})"
            )
        # R3-13: Keep presentation fields (display_name / name / model_name) OUT of the positive
        # architecture evidence trigger! Only concrete model files or structural identity fields trigger it.
        structural_meta: Dict[str, Any] = {}
        if isinstance(raw.get("model_identity"), Mapping):
            structural_meta.update(raw["model_identity"])
        if isinstance(raw.get("metadata"), Mapping):
            structural_meta.update(raw["metadata"])
        for mk in ("architecture", "block_count", "embedding_length", "loop_count", "n_loops", "expert_count", "format"):
            if mk in raw and raw[mk] is not None and mk not in structural_meta:
                structural_meta[mk] = raw[mk]
        variant_meta: Dict[str, Any] = dict(structural_meta)
        for pk in ("name", "display_name", "variant", "model_name"):
            if pk in raw and raw[pk] is not None and pk not in variant_meta:
                variant_meta[pk] = raw[pk]
        mp_str = str(canonical.get("model_path") or "")
        mp_path = Path(mp_str) if mp_str else None
        has_concrete_model_file = bool(
            mp_path is not None
            and mp_path.exists()
            and not mp_path.is_symlink()
            and (mp_path.is_file() or mp_path.is_dir())
        )
        has_structural_evidence = any(
            k in structural_meta for k in ("architecture", "general.architecture", "block_count", "embedding_length", "loop_count", "n_loops", "expert_count")
        )
        validate_model_variant(
            model_id=resolved_id,
            architecture=str(structural_meta.get("architecture") or ""),
            metadata=variant_meta if variant_meta else None,
            file_path=mp_str,
            require_positive_evidence=(has_concrete_model_file or has_structural_evidence),
        )

    canonical["model_id"] = resolved_id
    canonical["installer"].setdefault("family", resolved_id)

    if resolved_id in _IN_SCOPE_SET:
        from .pricing import default_api_price_for, validate_price_entry

        api_price = default_api_price_for(resolved_id)
        raw_price = raw.get("api_price")
        if isinstance(raw_price, Mapping):
            try:
                api_price = validate_price_entry(raw_price, base=api_price)
            except ValueError as exc:
                raise ConfigStoreError(f"invalid api_price in config: {exc}") from exc
        canonical["api_price"] = api_price

    # Validate known core setting types even when manifest is omitted (N16: reject non-scalar / invalid types like parallel=[]).
    _CORE_INT_SETTINGS = {
        "parallel": (1, 1024),
        "ctx_max": (16, 2147483647),
        "threads": (1, 4096),
        "cpu_threads": (1, 4096),
        "kv_resident": (0, 2147483644),
        "n_predict": (0, 2147483647),
    }
    _CORE_FLOAT_SETTINGS = {
        "temperature",
        "top_p",
        "min_p",
        "spec_min_p",
        "ablate_scale",
    }
    _CORE_STR_SETTINGS = {
        "kv",
        "draft",
        "drafting",
        "draft_model",
        "dspark",
        "dfly2",
        "mtp",
        "ple",
        "reasoning",
        "reasoning_effort",
        "layer_split",
        "kv_cold_dir",
        "mmproj",
        "vision",
        "engram_table",
        "ablate",
    }
    if "settings" in raw and raw["settings"] is not None and not isinstance(raw["settings"], Mapping):
        raise ConfigStoreError("settings must be a JSON object")
    for skey, sval in list(canonical["settings"].items()):
        if sval is None:
            continue
        if skey in _CORE_INT_SETTINGS:
            lo, hi = _CORE_INT_SETTINGS[skey]
            if isinstance(sval, bool) or not isinstance(sval, int):
                raise ConfigStoreError(f"setting {skey!r} must be an integer between {lo} and {hi}")
            if sval < lo or sval > hi:
                raise ConfigStoreError(f"setting {skey!r} must be between {lo} and {hi}")
        elif skey in _CORE_FLOAT_SETTINGS:
            if isinstance(sval, bool) or not isinstance(sval, (int, float)):
                raise ConfigStoreError(f"setting {skey!r} must be a finite number")
            if isinstance(sval, int) and sval.bit_length() > 1024:
                raise ConfigStoreError(f"setting {skey!r} exceeds finite floating-point range")
            try:
                f_val = float(sval)
            except OverflowError as exc:
                raise ConfigStoreError(f"setting {skey!r} exceeds finite floating-point range") from exc
            if not math.isfinite(f_val):
                raise ConfigStoreError(f"setting {skey!r} must be a finite number")
        elif skey in _CORE_STR_SETTINGS:
            if not isinstance(sval, str):
                raise ConfigStoreError(f"setting {skey!r} must be a string")
            if skey == "kv" and sval.strip():
                kv_canon = sval.strip().lower()
                if kv_canon not in SUPPORTED_KV_VALUES:
                    raise ConfigStoreError(f"setting 'kv' has unsupported value {sval!r}")
                canonical["settings"]["kv"] = kv_canon
        elif skey in ("prefill", "prefill_chunk"):
            if isinstance(sval, str) and sval.strip().lower() == "auto":
                pass
            elif isinstance(sval, bool) or not isinstance(sval, int) or sval < 1 or sval > 2147483647:
                raise ConfigStoreError(f"setting {skey!r} must be a positive integer or 'auto'")
        elif skey == "ablate_layer":
            if isinstance(sval, bool) or not isinstance(sval, (int, str)):
                raise ConfigStoreError("setting 'ablate_layer' must be an integer or comma-separated string")
        elif skey in ("flash_attn", "ablate_default"):
            if not isinstance(sval, (bool, str)):
                raise ConfigStoreError(f"setting {skey!r} must be a boolean or string")

    # Validate settings against manifest.config_schema if provided.
    if manifest is not None:
        for skey in list(canonical["settings"]):
            kind = manifest.config_schema.get(skey)
            if kind is not None:
                canonical["settings"][skey] = validate_config_value(skey, kind, canonical["settings"][skey])

    if "schema_version" not in raw or raw.get("schema_version") != CONFIG_SCHEMA_VERSION:
        if raw and "schema_version" not in raw:
            _mark_migrated("schema_version")

    if migrated_keys:
        canonical["installer"]["migrated_keys"] = sorted(
            set(canonical["installer"].get("migrated_keys", [])) | set(migrated_keys)
        )

    return MigrationResult(config=canonical, migrated_keys=migrated_keys, warnings=warnings)


def _merge_args_preserving_manual(
    incoming_args: Sequence[str],
    existing_args: Sequence[str],
    override_args: Sequence[str],
) -> List[str]:
    """Merge incoming, existing manual, and user-override argv flags without duplicates."""
    incoming_pairs = _parse_arg_pairs(incoming_args)
    existing_pairs = _parse_arg_pairs(existing_args)
    override_pairs = _parse_arg_pairs(override_args)

    override_flags = {flag for flag, _ in override_pairs if flag.startswith("-")}
    incoming_flags = {flag for flag, _ in incoming_pairs if flag.startswith("-")}

    merged: List[Tuple[str, Optional[str]]] = []
    # Start with incoming args, dropping any flag explicitly superseded by user_overrides.args.
    for flag, val in incoming_pairs:
        if flag.startswith("-") and flag in override_flags:
            continue
        merged.append((flag, val))

    # Preserve non-conflicting manual args from the existing config.
    seen_flags = {flag for flag, _ in merged if flag.startswith("-")} | override_flags
    seen_exact = set(merged)
    for flag, val in existing_pairs:
        if flag.startswith("-"):
            if flag in incoming_flags or flag in seen_flags:
                continue
            seen_flags.add(flag)
            merged.append((flag, val))
        elif (flag, val) not in seen_exact:
            seen_exact.add((flag, val))
            merged.append((flag, val))

    # Append user_overrides.args last so user-pinned flags always win without duplication.
    seen_override_exact = set(merged)
    for flag, val in override_pairs:
        if (flag, val) not in seen_override_exact:
            seen_override_exact.add((flag, val))
            merged.append((flag, val))

    return _flatten_arg_pairs(merged)


def apply_user_overrides(
    incoming: Mapping[str, Any],
    existing: Optional[Mapping[str, Any]],
    *,
    preserve_custom_env: bool = True,
    preserve_manual_args: bool = True,
    removed_settings: Optional[Iterable[str]] = None,
    removed_env: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Preserve ``user_overrides``, custom ``env``, and manual ``args`` across re-saves."""
    merged = copy.deepcopy(dict(incoming))
    merged.setdefault("settings", {})
    merged.setdefault("env", {})
    merged.setdefault("args", [])
    merged.setdefault("server", {})
    merged["user_overrides"] = _normalize_user_overrides(merged.get("user_overrides"))

    if not existing:
        # Even without an existing file, apply any user_overrides declared in incoming itself.
        overrides = merged["user_overrides"]
        for key, val in overrides["settings"].items():
            merged["settings"][key] = copy.deepcopy(val)
        for key, val in overrides["env"].items():
            merged["env"][key] = str(val)
        if "gpus" in overrides:
            merged["gpus"] = list(overrides["gpus"])
        if overrides["args"]:
            merged["args"] = _merge_args_preserving_manual(merged["args"], (), overrides["args"])
        return merged

    old_overrides = _normalize_user_overrides(existing.get("user_overrides"))
    new_overrides = merged["user_overrides"]

    # Merge user_overrides dictionaries (old preserved, new explicit additions layered on top).
    combined_overrides = _empty_user_overrides()
    rem_s = {str(k) for k in (removed_settings or ())}
    rem_e = {str(k) for k in (removed_env or ())}
    combined_overrides["settings"] = {
        **{k: v for k, v in old_overrides["settings"].items() if k not in rem_s},
        **new_overrides["settings"],
    }
    combined_overrides["env"] = {
        **{k: v for k, v in old_overrides["env"].items() if k not in rem_e},
        **new_overrides["env"],
    }
    for rk in rem_s:
        merged["settings"].pop(rk, None)
    for rk in rem_e:
        merged["env"].pop(rk, None)
    combined_overrides["args"] = _merge_args_preserving_manual(
        new_overrides["args"], old_overrides["args"], ()
    )
    if "gpus" in new_overrides:
        combined_overrides["gpus"] = list(new_overrides["gpus"])
    elif "gpus" in old_overrides:
        combined_overrides["gpus"] = list(old_overrides["gpus"])
    for extra_key, extra_val in old_overrides.items():
        if extra_key not in combined_overrides:
            combined_overrides[extra_key] = copy.deepcopy(extra_val)
    for extra_key, extra_val in new_overrides.items():
        if extra_key not in ("settings", "env", "args", "gpus"):
            combined_overrides[extra_key] = copy.deepcopy(extra_val)
    merged["user_overrides"] = combined_overrides

    # Preserve custom env vars from existing config not explicitly replaced by incoming.
    if preserve_custom_env and isinstance(existing.get("env"), Mapping):
        for key, val in existing["env"].items():
            if key not in merged["env"] and str(key) not in rem_e:
                merged["env"][str(key)] = str(val)

    # Apply pinned user_overrides onto effective fields so re-save never clobbers them.
    for key, val in combined_overrides["settings"].items():
        merged["settings"][key] = copy.deepcopy(val)
    for key, val in combined_overrides["env"].items():
        merged["env"][key] = str(val)
    if "gpus" in combined_overrides:
        merged["gpus"] = list(combined_overrides["gpus"])

    # Preserve manual args and pinned override args.
    existing_args = existing.get("args", ()) if (preserve_manual_args and isinstance(existing.get("args"), list)) else ()
    merged["args"] = _merge_args_preserving_manual(
        merged.get("args", ()),
        existing_args,
        combined_overrides["args"],
    )

    # Preserve server fields (e.g. thinking_budget, port, host, api_key) if omitted in incoming.
    if isinstance(existing.get("server"), Mapping):
        for key, val in existing["server"].items():
            if key not in merged["server"]:
                merged["server"][key] = copy.deepcopy(val)

    return merged


def _serialize_canonical(cfg: Mapping[str, Any]) -> bytes:
    return (json.dumps(cfg, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def backup_path_for(path: Path | str) -> Path:
    """Return the ``.bak`` sibling backup path for a config file."""
    p = Path(path)
    return p.with_name(f"{p.name}.bak")


def extract_raw_mcp_top_sections(raw_bytes: bytes) -> Dict[str, Any]:
    """Extract owner-authored top-level MCP sections verbatim from already-read config bytes (R6-4 / 1A)."""
    try:
        decoded = raw_bytes.decode("utf-8")
        raw_doc = strict_json_loads(decoded)
    except (UnicodeDecodeError, ValueError) as exc:
        err = ConfigStoreError("invalid configuration JSON")
        err.code = "config_invalid_json"  # type: ignore[attr-defined]
        raise err from exc
    if not isinstance(raw_doc, Mapping):
        return {}
    preserved: Dict[str, Any] = {}
    for mcp_k in _MCP_TOP_KEYS:
        if mcp_k in raw_doc:
            preserved[mcp_k] = copy.deepcopy(raw_doc[mcp_k])
    return preserved


def read_config_bytes(
    raw_bytes: bytes,
    *,
    model_id: Optional[str] = None,
    manifest: Optional[Manifest] = None,
    migrate: bool = True,
    strict_scope: bool = True,
) -> MigrationResult:
    """Parse and optionally migrate a ``maya-<id>.json`` config directly from already-read bytes (A07)."""
    try:
        decoded = raw_bytes.decode("utf-8")
        data = strict_json_loads(decoded)
    except (UnicodeDecodeError, ValueError) as exc:
        err = ConfigStoreError("invalid configuration JSON")
        err.code = "config_invalid_json"  # type: ignore[attr-defined]
        raise err from exc
    if not isinstance(data, dict):
        err = ConfigStoreError("configuration root must be a JSON object")
        err.code = "config_invalid_schema"  # type: ignore[attr-defined]
        raise err
    if not migrate:
        return MigrationResult(config=data)
    return migrate_legacy_config(
        data,
        model_id=model_id,
        manifest=manifest,
        strict_scope=strict_scope,
    )


def read_config(
    path: Path | str,
    *,
    model_id: Optional[str] = None,
    manifest: Optional[Manifest] = None,
    migrate: bool = True,
    strict_scope: bool = True,
) -> MigrationResult:
    """Read a ``maya-<id>.json`` file and optionally migrate legacy keys."""
    file_path = Path(path)
    try:
        with file_path.open("rb") as handle:
            raw_bytes = handle.read()
    except OSError as exc:
        err = ConfigStoreError("cannot read configuration file")
        err.code = "config_read_error"  # type: ignore[attr-defined]
        raise err from exc
    return read_config_bytes(
        raw_bytes,
        model_id=model_id,
        manifest=manifest,
        migrate=migrate,
        strict_scope=strict_scope,
    )


def save_config(
    path: Path | str,
    config: Mapping[str, Any],
    *,
    model_id: Optional[str] = None,
    manifest: Optional[Manifest] = None,
    preserve_overrides: bool = True,
    strict_scope: bool = True,
    ignore_diff_keys: Sequence[str] = DEFAULT_IGNORE_DIFF_KEYS,
    removed_settings: Optional[Iterable[str]] = None,
    removed_env: Optional[Iterable[str]] = None,
    lock_path: Optional[Path | str] = None,
) -> SaveResult:
    """Atomically and idempotently save a canonical ``maya-<id>.json`` config.

    - If ``path`` already exists, preserves ``user_overrides``, custom ``env``,
      and manual ``args`` unless ``preserve_overrides=False``.
    - Computes ``diff_config(existing_on_disk, candidate)`` ignoring volatile
      metadata (``installer.written``).
    - If there are no semantic changes, does not rewrite ``path`` and leaves any
      existing ``.bak`` backup untouched.
    - On modification of an existing file, atomically writes the exact prior file
      bytes to ``<path>.bak`` before atomically replacing ``path``.
    - When ``lock_path`` is supplied (e.g. shared ``.install.lock``), serializes
      read-diff-backup-replace against ``InstallManager`` and ``BootstrapRunner`` (A07).
    """
    from contextlib import nullcontext

    if lock_path is not None:
        from .install.manager import _exclusive_install_lock

        lock_ctx: Any = _exclusive_install_lock(Path(lock_path))
    else:
        lock_ctx = nullcontext()

    target = Path(path)
    mig = migrate_legacy_config(
        config,
        model_id=model_id,
        manifest=manifest,
        strict_scope=strict_scope,
    )
    candidate = mig.config
    warnings = list(mig.warnings)
    migrated_keys = list(mig.migrated_keys)

    with lock_ctx:
        prior_bytes: Optional[bytes] = None
        prior_raw: Optional[Dict[str, Any]] = None
        prior_canonical: Optional[Dict[str, Any]] = None

        if target.is_file():
            try:
                with target.open("rb") as handle:
                    prior_bytes = handle.read()
                prior_raw = strict_json_loads(prior_bytes.decode("utf-8"))
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                raise ConfigStoreError(f"cannot read existing config {target}: {exc}") from exc
            if not isinstance(prior_raw, dict):
                raise ConfigStoreError(f"existing config {target} is not a JSON object")

            prior_mig = migrate_legacy_config(
                prior_raw,
                model_id=candidate["model_id"],
                manifest=manifest,
                strict_scope=strict_scope,
            )
            prior_canonical = prior_mig.config

        if preserve_overrides:
            candidate = apply_user_overrides(
                candidate,
                prior_canonical,
                removed_settings=removed_settings,
                removed_env=removed_env,
            )

        # 1A: Round-trip owner-authored top-level MCP sections unchanged on local save without
        # copying credentials into model settings, args, env, or managed defaults.
        if isinstance(prior_raw, Mapping):
            for mcp_k in _MCP_TOP_KEYS:
                if mcp_k in prior_raw and mcp_k not in candidate:
                    candidate[mcp_k] = copy.deepcopy(prior_raw[mcp_k])

        # Compare against raw on-disk JSON so migrating a legacy file on disk is detected as a real change,
        # whereas re-saving an already-canonical config with identical semantic fields is a true no-op.
        compare_base = prior_raw if prior_raw is not None else None
        diff = diff_config(compare_base, candidate, ignore_keys=ignore_diff_keys)

        if prior_bytes is not None and not diff.has_changes:
            return SaveResult(
                path=target,
                changed=False,
                config=prior_canonical if prior_canonical is not None else candidate,
                diff=diff,
                backup_path=None,
                migrated_keys=tuple(migrated_keys),
                warnings=tuple(warnings),
            )

        backup: Optional[Path] = None
        if prior_bytes is not None:
            backup = backup_path_for(target)
            _atomic_write_bytes(backup, prior_bytes)

        _atomic_write_bytes(target, _serialize_canonical(candidate))
        return SaveResult(
            path=target,
            changed=True,
            config=candidate,
            diff=diff,
            backup_path=backup,
            migrated_keys=tuple(migrated_keys),
            warnings=tuple(warnings),
        )


class ConfigStore:
    """Directory-scoped manager for ``maya-<id>.json`` configuration files."""

    def __init__(self, root: Path | str, *, strict_scope: bool = True) -> None:
        self.root = Path(root)
        self.strict_scope = strict_scope

    def path_for(self, model_id: str) -> Path:
        return config_path_for(self.root, model_id, strict_scope=self.strict_scope)

    def backup_for(self, model_id: str) -> Path:
        return backup_path_for(self.path_for(model_id))

    def list_configs(self) -> List[Path]:
        if not self.root.is_dir():
            return []
        return sorted(
            p for p in self.root.iterdir()
            if p.is_file() and p.name.startswith("maya-") and p.name.endswith(".json")
        )

    def load(
        self,
        model_id: str,
        *,
        manifest: Optional[Manifest] = None,
        migrate: bool = True,
    ) -> MigrationResult:
        path = self.path_for(model_id)
        return read_config(
            path,
            model_id=model_id,
            manifest=manifest,
            migrate=migrate,
            strict_scope=self.strict_scope,
        )

    def save(
        self,
        model_id: str,
        config: Mapping[str, Any],
        *,
        manifest: Optional[Manifest] = None,
        preserve_overrides: bool = True,
        ignore_diff_keys: Sequence[str] = DEFAULT_IGNORE_DIFF_KEYS,
    ) -> SaveResult:
        path = self.path_for(model_id)
        return save_config(
            path,
            config,
            model_id=model_id,
            manifest=manifest,
            preserve_overrides=preserve_overrides,
            strict_scope=self.strict_scope,
            ignore_diff_keys=ignore_diff_keys,
        )
