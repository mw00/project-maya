# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
"""Shared-core runtime parity helpers for ``maya_app`` (H41g).

Closes the 5 ``maya_app`` parity gaps plus GLM-5.3-Flash multi-Arc selection:
1. Non-ASCII Windows UTF-8 safety (stdio reconfiguration & subprocess UTF-8 env).
2. Signed index + GitHub repo-ID verification for retained GitHub updaters.
3. Crash / Windows ``NTSTATUS`` exit diagnostics with prompt/secret redaction.
4. Sanitised ``--bench-export`` local JSON export (rejecting remote paths and
   redacting usernames, home directories, API keys, and prompt content).
5. Multi-Arc Intel SYCL device selection (including GLM-5.3-Flash ``#1847``),
   preserving ``q4s_ctx.cpp``'s deliberate WSL2 ``UR_L0_USE_IMMEDIATE_COMMANDLISTS=0``
   default and any explicit user environment overrides.

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import re
import secrets
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .install.crypto import PublicKeyInput, SignatureError, verify_index_signature
from .install.repo_identity import (
    CANONICAL_REPO_SLUG,
    LEGACY_REPO_SLUG,
    OFFICIAL_REPO_SLUGS,
    PUBLIC_REPO_ID,
    RepoIdentityError,
    validate_repo_slug_syntax,
    verify_index_repo_identity,
)

# ---------------------------------------------------------------------------
# 1. Non-ASCII Windows UTF-8 safety
# ---------------------------------------------------------------------------


def ensure_utf8_stdio() -> None:
    """Best-effort UTF-8 stdio reconfiguration for Windows consoles and no-console GUI processes."""
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if stream is None:
            continue
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError, AttributeError):
                pass


def utf8_subprocess_env(
    base_env: Optional[Mapping[str, str]] = None,
    *,
    overrides: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Return a subprocess environment with UTF-8 Python I/O explicitly enforced."""
    env = dict(os.environ if base_env is None else base_env)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if overrides:
        for k, v in overrides.items():
            env[str(k)] = str(v)
    return env


def safe_fs_path(raw: Union[str, os.PathLike[str]]) -> Path:
    """Normalize a local filesystem path safely for non-ASCII paths."""
    text = os.fspath(raw)
    if "\x00" in text:
        raise ValueError("path contains NUL byte")
    return Path(text).expanduser()


# ---------------------------------------------------------------------------
# 2. Signed index + GitHub repo-ID check for retained GitHub updaters
# ---------------------------------------------------------------------------

DEFAULT_GITHUB_REPO = CANONICAL_REPO_SLUG
ALLOWED_GITHUB_REPOS: Tuple[str, ...] = OFFICIAL_REPO_SLUGS
_GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GITHUB_HOSTS = frozenset({"github.com", "api.github.com", "objects.githubusercontent.com", "raw.githubusercontent.com"})


class RepoVerificationError(SignatureError):
    """Raised when an updater index fails GitHub repo-ID or artifact-origin checks."""


def validate_github_repo_id(repo: Any) -> str:
    """Validate and normalize a GitHub ``owner/repo`` identifier."""
    try:
        return validate_repo_slug_syntax(repo)
    except RepoIdentityError as exc:
        raise RepoVerificationError(str(exc)) from exc


def _iter_index_urls(obj: Any) -> Iterable[str]:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k == "url" and isinstance(v, str):
                yield v
            elif k == "urls" and isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        yield item
            else:
                yield from _iter_index_urls(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_index_urls(item)


def verify_github_release_index(
    index_obj: Mapping[str, Any],
    *,
    public_key: PublicKeyInput,
    expected_repo: Optional[str] = None,
    allowed_repos: Sequence[str] = ALLOWED_GITHUB_REPOS,
    require_numeric_repo_id: Optional[bool] = None,
    allow_loopback_urls: bool = False,
    force_pure_python: bool = False,
) -> Dict[str, Any]:
    """Fail-closed Ed25519 signature + GitHub repo-ID check for updater indexes.

    Verifies:
    1. Mandatory Ed25519 signature over canonical UTF-8 index JSON.
    2. Repo identifier (``repo`` / ``verified_repo`` / numeric ``repo_id`` 1407997858)
       is present, well-formed, canonicalised across the official public aliases
       ``("mw00/MayaEngine", "mw00/project-maya")``, and strictly rejects
       non-official or private development repositories.
    3. Any GitHub release/API/CDN URL inside the signed index targets only allowed
       hosts and the verified public repository.
    """
    if not isinstance(index_obj, Mapping):
        raise RepoVerificationError("update index must be a JSON object")

    verify_index_signature(index_obj, public_key, force_pure_python=force_pure_python)

    eff_require_num = (
        bool(require_numeric_repo_id)
        if require_numeric_repo_id is not None
        else (
            bool(index_obj.get("schema", 1) >= 2)
            or str(index_obj.get("channel") or "").lower() == "production"
        )
    )
    try:
        identity = verify_index_repo_identity(
            index_obj,
            expected_repo=expected_repo,
            allowed_repos=allowed_repos,
            require_numeric_repo_id=eff_require_num,
            allow_loopback_urls=allow_loopback_urls,
        )
    except RepoIdentityError as exc:
        raise RepoVerificationError(str(exc)) from exc

    result = dict(index_obj)
    result["verified_repo"] = identity["verified_repo"]
    result["canonical_repo"] = identity["canonical_repo"]
    if identity.get("repo_id") is not None:
        result["verified_repo_id"] = identity["repo_id"]
    return result


# ---------------------------------------------------------------------------
# 3. Crash / Windows NTSTATUS diagnostics without leaking user prompts
# ---------------------------------------------------------------------------

_NTSTATUS_TABLE: Mapping[int, Tuple[str, str]] = {
    0xC0000005: (
        "STATUS_ACCESS_VIOLATION",
        "Memory access violation (invalid pointer or GPU driver/memory fault).",
    ),
    0xC000001D: (
        "STATUS_ILLEGAL_INSTRUCTION",
        "CPU executed an unsupported instruction (check AVX2/AVX-512 build flags).",
    ),
    0xC0000017: (
        "STATUS_NO_MEMORY",
        "Insufficient virtual memory or Windows commit charge (check pagefile and --reserve-gb).",
    ),
    0xC00000FD: (
        "STATUS_STACK_OVERFLOW",
        "Thread stack overflow inside native engine.",
    ),
    0xC0000135: (
        "STATUS_DLL_NOT_FOUND",
        "Required runtime DLL is missing (CUDA/HIP/oneAPI/MSVC redistributable).",
    ),
    0xC0000139: (
        "STATUS_ENTRYPOINT_NOT_FOUND",
        "DLL version mismatch: an expected symbol was not found in a loaded runtime DLL.",
    ),
    0xC0000142: (
        "STATUS_DLL_INIT_FAILED",
        "Runtime DLL initialization failed (check GPU driver or dependency DLLs).",
    ),
    0xC0000409: (
        "STATUS_STACK_BUFFER_OVERRUN",
        "Fail-fast stack/CRT guard triggered inside native engine.",
    ),
    0x80000003: (
        "STATUS_BREAKPOINT",
        "Debug breakpoint or assertion trap inside native engine.",
    ),
}

_POSIX_SIGNAL_TABLE: Mapping[int, Tuple[str, str]] = {
    4: ("SIGILL", "Illegal CPU instruction (check ISA target flags)."),
    6: ("SIGABRT", "Engine aborted (assertion failure or fatal runtime error)."),
    7: ("SIGBUS", "Bus error (mmap I/O or truncated model file)."),
    8: ("SIGFPE", "Floating-point exception."),
    9: ("SIGKILL", "Process killed externally or by the OS OOM killer."),
    11: ("SIGSEGV", "Segmentation fault inside native engine or GPU driver."),
    15: ("SIGTERM", "Process terminated by SIGTERM."),
}


def classify_exit_code(exit_code: Optional[int]) -> Dict[str, Any]:
    """Decode a process exit code (Windows NTSTATUS or POSIX signal) into diagnostics."""
    if exit_code is None:
        return {
            "exit_code": None,
            "category": "unknown",
            "name": "UNKNOWN",
            "hex": None,
            "hint": "Engine exited without a reported return code.",
        }

    code = int(exit_code)
    if code == 0:
        return {
            "exit_code": 0,
            "category": "ok",
            "name": "EXIT_SUCCESS",
            "hex": "0x00000000",
            "hint": "Clean exit.",
        }

    # Check Windows NTSTATUS (either unsigned 32-bit >= 0x80000000 or signed negative int32).
    u32 = code & 0xFFFFFFFF
    if (code >= 0x80000000 or code <= -0x100000) and u32 in _NTSTATUS_TABLE:
        name, hint = _NTSTATUS_TABLE[u32]
        return {
            "exit_code": code,
            "category": "ntstatus",
            "name": name,
            "hex": f"0x{u32:08X}",
            "hint": hint,
        }
    if code >= 0x80000000 or code <= -0x100000:
        return {
            "exit_code": code,
            "category": "ntstatus",
            "name": f"NTSTATUS_0x{u32:08X}",
            "hex": f"0x{u32:08X}",
            "hint": f"Windows native exception 0x{u32:08X}.",
        }

    # POSIX negative signal (-sig) or shell 128 + sig.
    sig: Optional[int] = None
    if -64 <= code < 0:
        sig = -code
    elif 128 < code <= 192:
        sig = code - 128

    if sig is not None and sig in _POSIX_SIGNAL_TABLE:
        name, hint = _POSIX_SIGNAL_TABLE[sig]
        return {
            "exit_code": code,
            "category": "signal",
            "name": name,
            "hex": f"0x{u32:08X}",
            "hint": hint,
        }

    return {
        "exit_code": code,
        "category": "exit_error",
        "name": f"EXIT_{code}",
        "hex": f"0x{u32:08X}",
        "hint": f"Engine exited with non-zero status {code}.",
    }


# Regex patterns for prompt, token-stream, secret, and local-user redaction.
_RE_GEN_LINE = re.compile(r"(?im)\b(?:SLOT\s+\d+\s+)?GEN(?:I)?\s+\d+[^\r\n]*")
_RE_PROMPT_KV = re.compile(
    r'(?i)("(?:prompt|content|messages|system|input|reasoning_content|user_prompt)"\s*:\s*)("(?:[^"\\]|\\.)*"|\[[^\]]*\])'
)
_RE_PROMPT_PREFIX = re.compile(r"(?im)^(\s*(?:prompt|user|assistant|system|message)\s*[:=]\s*).*$")
_RE_SECRET_HEADER = re.compile(
    r"(?i)(\b(?:authorization|x-api-key|api[_-]?key|token|secret)\s*[:=]\s*(?:bearer\s+)?)([^\s\"',;}{]+)"
)
_RE_SECRET_TOKEN = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,})\b")
_RE_USER_HOME = re.compile(
    r"(?:/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\[A-Za-z0-9._ -]+)"
)


def sanitize_crash_text(text: str, *, max_chars: int = 4096) -> str:
    """Redact user prompts, GEN token streams, secrets, and home paths from crash diagnostics."""
    if not text:
        return ""
    cleaned = _RE_GEN_LINE.sub("<redacted-gen-request>", text)
    cleaned = _RE_PROMPT_KV.sub(r'\1"<redacted>"', cleaned)
    cleaned = _RE_PROMPT_PREFIX.sub(r"\1<redacted>", cleaned)
    cleaned = _RE_SECRET_HEADER.sub(r"\1<redacted>", cleaned)
    cleaned = _RE_SECRET_TOKEN.sub("<redacted-secret>", cleaned)
    cleaned = _RE_USER_HOME.sub("<user-home>", cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[-max_chars:]
    return cleaned


# ---------------------------------------------------------------------------
# 4. Sanitised --bench-export
# ---------------------------------------------------------------------------

_SENSITIVE_BENCH_KEYS = frozenset({
    "prompt",
    "prompts",
    "prompt_text",
    "messages",
    "output_text",
    "response_text",
    "completion_text",
    "api_key",
    "api-key",
    "apikey",
    "authorization",
    "token",
    "hf_token",
    "github_token",
    "secret",
    "password",
    "passwd",
    "credential",
    "credentials",
    "cookie",
    "session",
    "hostname",
    "username",
    "user",
    "engine_command",
    "canonical_argv",
    "command",
    "raw_argv",
})
_SECRET_CLI_FLAGS = frozenset({
    "--api-key",
    "--api_key",
    "--apikey",
    "--token",
    "--auth-token",
    "--hf-token",
    "--bearer",
    "--secret",
    "--password",
    "--authorization",
    "-k",
})
_SECRET_ENV_SUBSTRS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CRED", "COOKIE", "SESSION")
_SAFE_ENV_ALLOWLIST = frozenset({
    "ONEAPI_DEVICE_SELECTOR",
    "SYCL_CACHE_PERSISTENT",
    "ZES_ENABLE_SYSMAN",
    "UR_L0_USE_IMMEDIATE_COMMANDLISTS",
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "PYTHONUTF8",
    "PYTHONIOENCODING",
})
_SAFE_PLAN_KEYS = frozenset({
    "schema",
    "target",
    "reason",
    "subcommand",
    "model_id",
    "warnings",
    "out_of_scope_models",
    "model_manifest",
    "server",
})
_SAFE_OPTION_KEYS = frozenset({
    "model",
    "quant",
    "backend",
    "gpus",
    "ctx_max",
    "context",
    "max_context",
    "parallel",
    "kv",
    "kv_streaming",
    "kv_resident",
    "drafting",
    "layer_split",
    "reserve_gb",
    "vram_reserve_mib",
    "prefill_chunk",
    "cpu_threads",
    "tp",
    "host",
    "port",
    "lazy_load",
})
_OMITTED_BENCH_KEYS = frozenset({
    "raw_command",
    "raw_args",
    "argv",
    "command",
    "cmd",
    "canonical_args",
    "passthrough",
    "passthrough_args",
    "env",
    "environment",
})
_PATH_LIKE_BENCH_KEYS = frozenset({
    "model_path",
    "path",
    "exe",
    "maya_core_binary",
    "repo_root",
    "data_dir",
    "cwd",
    "config_path",
    "web_ui_dir",
    "binary",
    "mmproj",
    "drafter",
})
_RE_INLINE_SECRET_FLAG = re.compile(
    r"(?i)(--(?:api[-_]?key|token|auth[-_]?token|hf[-_]?token|bearer|secret|password|authorization)=)([^\s\"',;]+)"
)
_RE_SPACED_SECRET_FLAG = re.compile(
    r"(?i)(--(?:api[-_]?key|token|auth[-_]?token|hf[-_]?token|bearer|secret|password|authorization)\s+)([^\s\"',;]+)"
)


def redact_cli_args(args: Sequence[Any]) -> List[str]:
    """Redact secret flag values (both ``--api-key VAL`` and ``--api-key=VAL``) and paths from CLI arg lists."""
    out: List[str] = []
    redact_next = False
    for raw_item in args:
        item = str(raw_item)
        if redact_next:
            out.append("<redacted>")
            redact_next = False
            continue
        low = item.lower()
        if low in _SECRET_CLI_FLAGS:
            out.append(item)
            redact_next = True
            continue
        matched_inline = False
        for flag in _SECRET_CLI_FLAGS:
            if low.startswith(flag + "="):
                out.append(item.split("=", 1)[0] + "=<redacted>")
                matched_inline = True
                break
        if matched_inline:
            continue
        cleaned = _RE_INLINE_SECRET_FLAG.sub(r"\1<redacted>", item)
        cleaned = _RE_SPACED_SECRET_FLAG.sub(r"\1<redacted>", cleaned)
        out.append(sanitize_crash_text(cleaned, max_chars=8192))
    return out


def redact_argv_secrets(argv: Sequence[Any]) -> List[str]:
    """Redact secret values in CLI argv lists including separate ``--api-key <secret>`` pairs (P1-06)."""
    return redact_cli_args(argv)


def redact_env_secrets(env: Mapping[str, Any]) -> Dict[str, str]:
    """Strip secret-like env vars and sanitize paths from env previews (P1-06)."""
    out: Dict[str, str] = {}
    for k, v in env.items():
        ks = str(k)
        ku = ks.upper()
        if any(sub in ku for sub in _SECRET_ENV_SUBSTRS):
            out[ks] = "<redacted>"
        else:
            out[ks] = sanitize_crash_text(str(v), max_chars=2048)
    return out


def sanitize_env_allowlist(env_map: Mapping[str, Any]) -> Dict[str, str]:
    """Keep only explicitly safe non-secret runtime environment keys."""
    safe: Dict[str, str] = {}
    for k, v in env_map.items():
        ks = str(k)
        if ks in _SAFE_ENV_ALLOWLIST:
            safe[ks] = sanitize_crash_text(str(v), max_chars=256)
    return safe


def sanitize_plan_for_display(plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Build a fresh public plan display strictly from explicit allowlists (P1-06)."""
    safe = _sanitize_plan_allowlist(plan)
    raw_env = plan.get("engine_env") if isinstance(plan.get("engine_env"), Mapping) else plan.get("env")
    if isinstance(raw_env, Mapping):
        safe["env"] = sanitize_env_allowlist(raw_env)
    return safe


def is_remote_export_path(path: Union[str, os.PathLike[str]]) -> bool:
    """Return True if ``path`` points to a remote URL or UNC network share."""
    text = str(path).strip()
    if not text:
        return False
    if text.startswith("\\\\") or text.startswith("//"):
        return True
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme and len(parsed.scheme) > 1 and parsed.scheme.lower() not in ("file",):
        return True
    return False


def _sanitize_path_value(raw: str) -> str:
    cleaned = _RE_USER_HOME.sub("<user-home>", raw)
    # Keep only filename for absolute paths that do not match home patterns
    p = Path(cleaned)
    if cleaned.startswith("<user-home>"):
        return cleaned
    if p.is_absolute() or re.match(r"^[A-Za-z]:[\\/]", cleaned):
        return f"<path>/{p.name}" if p.name else "<path>"
    return cleaned


def _looks_like_secret_key(key_low: str) -> bool:
    if key_low in _SENSITIVE_BENCH_KEYS:
        return True
    return any(
        tok in key_low
        for tok in (
            "secret",
            "token",
            "password",
            "passwd",
            "api_key",
            "api-key",
            "apikey",
            "auth",
            "cookie",
            "credential",
            "private_key",
            "session",
        )
    )


def _sanitize_plan_allowlist(plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Build shareable plan summary strictly from an explicit safe-field allowlist (P1-06)."""
    safe: Dict[str, Any] = {}
    for k in _SAFE_PLAN_KEYS:
        if k in plan:
            if k == "server" and isinstance(plan[k], Mapping):
                srv = {sk: sv for sk, sv in plan[k].items() if sk in ("host", "port", "model_id", "parallel")}
                safe[k] = srv
            else:
                safe[k] = sanitize_bench_payload(plan[k])
    raw_opts = plan.get("options")
    if isinstance(raw_opts, Mapping):
        safe["options"] = {
            str(ok): sanitize_bench_payload(ov)
            for ok, ov in raw_opts.items()
            if str(ok) in _SAFE_OPTION_KEYS
        }
    for env_key in ("env", "environment"):
        raw_env = plan.get(env_key)
        if isinstance(raw_env, Mapping):
            safe[env_key] = sanitize_env_allowlist(raw_env)
    return safe


def sanitize_bench_payload(payload: Any) -> Any:
    """Recursively sanitize benchmark export data using allowlist/redaction rules so zero secrets or paths leak."""
    if isinstance(payload, Mapping):
        out: Dict[str, Any] = {}
        for k, v in payload.items():
            key_str = str(k)
            key_low = key_str.lower()
            if key_low == "plan" and isinstance(v, Mapping):
                out[key_str] = _sanitize_plan_allowlist(v)
                continue
            if key_low in ("engine_env", "environ"):
                continue
            if key_low in ("env", "environment") and isinstance(v, Mapping):
                out[key_str] = sanitize_env_allowlist(v)
            elif key_low in _OMITTED_BENCH_KEYS:
                out[key_str] = "<omitted>"
            elif _looks_like_secret_key(key_low):
                out[key_str] = "<redacted>"
            elif key_low in _PATH_LIKE_BENCH_KEYS and isinstance(v, str):
                out[key_str] = _sanitize_path_value(v)
            elif isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
                out[key_str] = redact_cli_args(v)
            else:
                out[key_str] = sanitize_bench_payload(v)
        return out
    if isinstance(payload, (list, tuple)):
        if all(isinstance(x, str) for x in payload):
            return redact_cli_args(payload)
        return [sanitize_bench_payload(item) for item in payload]
    if isinstance(payload, str):
        cleaned = _RE_INLINE_SECRET_FLAG.sub(r"\1<redacted>", payload)
        cleaned = _RE_SPACED_SECRET_FLAG.sub(r"\1<redacted>", cleaned)
        return sanitize_crash_text(cleaned, max_chars=8192)
    return copy.deepcopy(payload)

def export_sanitized_benchmark(
    payload: Mapping[str, Any],
    dest: Union[str, os.PathLike[str]],
) -> Path:
    """Atomically write a sanitised benchmark JSON report to a local path."""
    if is_remote_export_path(dest):
        raise ValueError(f"remote network paths are not supported for --bench-export: {dest!r}")

    target = safe_fs_path(dest)
    if target.exists() and target.is_dir():
        target = target / "maya-bench-export.json"
    elif str(dest).endswith(("/", "\\")):
        target.mkdir(parents=True, exist_ok=True)
        target = target / "maya-bench-export.json"

    sanitized = {
        "schema": 1,
        "sanitized": True,
        "platform": platform.system().lower(),
        "machine": platform.machine(),
        "data": sanitize_bench_payload(payload),
    }
    raw = (json.dumps(sanitized, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
    replaced = False
    try:
        fh = tmp_path.open("wb")
        try:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fh.close()
        os.replace(tmp_path, target)
        replaced = True
    finally:
        if not replaced:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


# ---------------------------------------------------------------------------
# 5. Multi-Arc Intel SYCL device selection (including GLM-5.3-Flash #1847)
# ---------------------------------------------------------------------------

MULTI_ARC_MODELS = frozenset({"qwen4moe", "nemochonk", "ds4", "glm53", "hy4"})
SINGLE_ARC_ONLY_MODELS = frozenset({"ik2"})
INTEL_MIN_VRAM_GB = 8.0


def is_wsl2_runtime() -> bool:
    """Return True when running inside Linux WSL2."""
    if os.name == "nt":
        return False
    try:
        rel = platform.release().lower()
        if "microsoft" in rel or "wsl" in rel:
            return True
    except Exception:
        pass
    try:
        text = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in text or "wsl" in text
    except OSError:
        return False


def filter_discrete_arc_gpus(
    gpus: Sequence[Mapping[str, Any]],
    *,
    min_vram_gb: float = INTEL_MIN_VRAM_GB,
) -> List[Dict[str, Any]]:
    """Filter detected Intel GPUs down to usable discrete Arc cards."""
    usable: List[Dict[str, Any]] = []
    for gpu in gpus:
        if not bool(gpu.get("discrete", True)):
            continue
        vram = float(gpu.get("vram_gb", 0.0) or 0.0)
        if vram < min_vram_gb:
            continue
        usable.append(dict(gpu))
    return usable


def parse_gpu_index_list(raw: Any) -> List[int]:
    """Parse ``"0,1"``, ``[0, 1]``, or ``0`` into deduplicated non-negative GPU indices."""
    if raw is None or raw == "":
        return []
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw < 0:
            raise ValueError(f"GPU index must be non-negative: {raw}")
        return [raw]
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        raise ValueError(f"invalid GPU selector: {raw!r}")
    out: List[int] = []
    for item in parts:
        if isinstance(item, bool):
            raise ValueError(f"invalid GPU index: {item!r}")
        idx = int(item)
        if idx < 0:
            raise ValueError(f"GPU index must be non-negative: {idx}")
        if idx not in out:
            out.append(idx)
    return out


def supports_multi_arc(model_id: Optional[str]) -> bool:
    """Return True when ``model_id`` supports multi-Arc SYCL execution (includes GLM-5.3-Flash #1847)."""
    if not model_id:
        return True
    key = model_id.strip().lower()
    if key in SINGLE_ARC_ONLY_MODELS:
        return False
    return key in MULTI_ARC_MODELS or key in ("glm", "glm53-flash", "glm-5.3-flash", "deepseek")


def select_arc_devices(
    gpus: Sequence[Mapping[str, Any]],
    *,
    requested: Any = None,
    model_id: Optional[str] = None,
    min_vram_gb: float = INTEL_MIN_VRAM_GB,
) -> List[Dict[str, Any]]:
    """Select one or more discrete Intel Arc GPUs for SYCL execution.

    Multi-Arc models (including GLM-5.3-Flash ``#1847``, Qwen4-MoE, NemoChonk,
    DeepSeek-V4.1-Flash, Hy4-Flash) default to all usable discrete Arc cards
    when ``requested`` is omitted, and honor explicit ``--gpus 0,1`` selection.
    Single-Arc-only models (``ik2``) default to the first usable card and reject
    multi-card requests loudly.
    """
    usable = filter_discrete_arc_gpus(gpus, min_vram_gb=min_vram_gb)
    if not usable:
        raise ValueError(f"no usable discrete Intel Arc GPU (>= {min_vram_gb:.0f} GB VRAM) found")

    multi = supports_multi_arc(model_id)
    req_indices = parse_gpu_index_list(requested)
    if req_indices:
        if len(req_indices) > 1 and not multi:
            raise ValueError(
                f"model {model_id!r} runs on a single Intel Arc GPU for now; pick one index"
            )
        by_idx = {int(g.get("index", i)): g for i, g in enumerate(usable)}
        chosen: List[Dict[str, Any]] = []
        for idx in req_indices:
            if idx not in by_idx:
                avail = ", ".join(str(k) for k in sorted(by_idx))
                raise ValueError(f"Intel Arc GPU index {idx} is not in available cards ({avail})")
            chosen.append(by_idx[idx])
        return chosen

    return list(usable) if multi else [usable[0]]


def build_sycl_env(
    selected_indices: Sequence[int],
    *,
    base_env: Optional[Mapping[str, str]] = None,
    is_wsl2: Optional[bool] = None,
) -> Dict[str, str]:
    """Build Intel SYCL runtime environment variables for single- or multi-Arc selection.

    Preserves explicit user overrides in ``base_env`` and NEVER overrides
    ``q4s_ctx.cpp``'s deliberate WSL2 ``UR_L0_USE_IMMEDIATE_COMMANDLISTS=0``
    default.

    For zero-based contiguous GPU lists (``[0]``, ``[0, 1]``, ...), sets
    ``ONEAPI_DEVICE_SELECTOR=level_zero:<idx_csv>``. For empty or non-zero-based /
    non-contiguous subsets (e.g. ``[1]`` on an iGPU + discrete Arc host), uses
    ``level_zero:gpu`` so ``maya-core --gpus ...`` indexes into the unfiltered
    Level Zero GPU list without double-indexing.
    """
    existing = dict(base_env) if base_env is not None else {}
    sycl_prefixes = ("ONEAPI_", "SYCL_", "ZES_", "ZE_", "UR_", "IGC_", "NEOReadDebugKeys", "MAYA_")
    env = {k: v for k, v in existing.items() if k.startswith(sycl_prefixes)}

    norm_indices: List[int] = []
    for raw_idx in selected_indices:
        if isinstance(raw_idx, bool):
            raise ValueError(f"invalid GPU index: {raw_idx!r}")
        idx = int(raw_idx)
        if idx < 0:
            raise ValueError(f"GPU index must be non-negative: {idx}")
        if idx not in norm_indices:
            norm_indices.append(idx)

    existing_sel = str(existing.get("ONEAPI_DEVICE_SELECTOR") or "").strip()
    if not existing_sel:
        if norm_indices and norm_indices == list(range(len(norm_indices))):
            idx_csv = ",".join(str(i) for i in norm_indices)
            env["ONEAPI_DEVICE_SELECTOR"] = f"level_zero:{idx_csv}"
        else:
            env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:gpu"

    env.setdefault("SYCL_CACHE_PERSISTENT", "1")
    env.setdefault("ZES_ENABLE_SYSMAN", "1")

    # Never inject UR_L0_USE_IMMEDIATE_COMMANDLISTS=1 on WSL2: q4s_ctx.cpp sets 0
    # deliberately there unless the user explicitly provided an override in base_env.
    wsl = is_wsl2_runtime() if is_wsl2 is None else bool(is_wsl2)
    if wsl and "UR_L0_USE_IMMEDIATE_COMMANDLISTS" not in existing:
        env.pop("UR_L0_USE_IMMEDIATE_COMMANDLISTS", None)

    return env


__all__ = [
    "ALLOWED_GITHUB_REPOS",
    "DEFAULT_GITHUB_REPO",
    "INTEL_MIN_VRAM_GB",
    "MULTI_ARC_MODELS",
    "RepoVerificationError",
    "SINGLE_ARC_ONLY_MODELS",
    "build_sycl_env",
    "classify_exit_code",
    "ensure_utf8_stdio",
    "export_sanitized_benchmark",
    "filter_discrete_arc_gpus",
    "is_remote_export_path",
    "is_wsl2_runtime",
    "parse_gpu_index_list",
    "redact_argv_secrets",
    "redact_cli_args",
    "redact_env_secrets",
    "safe_fs_path",
    "sanitize_bench_payload",
    "sanitize_crash_text",
    "sanitize_env_allowlist",
    "sanitize_plan_for_display",
    "select_arc_devices",
    "supports_multi_arc",
    "utf8_subprocess_env",
    "validate_github_repo_id",
    "verify_github_release_index",
]
