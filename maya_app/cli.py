# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/packs.md
# Spec: docs/maya-core/spec/web-ui.md
"""Unified CLI entry point for ``maya_app`` driving ``maya-core`` end-to-end.

Subcommands and modes:
  - ``serve``             Start ``MayaHTTPServer`` + Web UI driving ``maya-core --serve``
  - ``install``           Install verified core/modules or import ``--model-dir``
  - ``update``            Upgrade core/modules or ``--rollback`` to a previous version
  - ``bundle``            Create an offline signed bundle ``.zip``
  - ``setup --from <zip>`` Install offline from a signed bundle ``.zip``
  - ``--probe``           Inspect local hardware, ``maya-core`` binary, and 6-model registry
  - ``--plan``            Show canonicalized execution plan without launching
  - ``--engine core|legacy`` Select ``maya-core`` (default) or delegate cleanly to legacy ``maya.py``

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import chat, cli_aliases, config_store, install, paths as maya_paths, registry, runtime_parity, serve, tok

SUBCOMMANDS = frozenset({"launch", "wizard", "paths", "serve", "install", "update", "bundle", "setup"})

_LEGACY_ONLY_FLAGS = frozenset({
    "--bench",
    "--compare",
    "--bench-rounds",
    "--bench-lock-ok",
    "--bench-tokens",
    "--bench-text-ref",
    "--rebuild",
    "--repack",
    "--llama-dir",
    "--nvcc",
    "--host-compiler",
    "--report",
    "--full-build-output",
})


def default_repo_root() -> Path:
    """Return the repository root containing ``maya_app/``."""
    return Path(__file__).resolve().parent.parent


def default_data_dir(repo_root: Optional[Path] = None) -> Path:
    """Return the unified OS-standard Maya installer data directory (single root resolver, P0-01)."""
    _ = repo_root
    return maya_paths.resolve_paths().data_dir


def _is_executable_file(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    if os.name == "nt":
        return path.suffix.lower() in (".exe", ".bat", ".cmd")
    return os.access(path, os.X_OK)


def find_maya_core_binary(
    *,
    explicit: Optional[UnionPath] = None,
    repo_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    allow_dev_search: Optional[bool] = None,
    allow_dev_binary: bool = False,
) -> Optional[Path]:
    """Locate the ``maya-core`` engine binary.

    Production default ALWAYS verifies the active release under
    ``data_dir/active_release.json`` against its authenticated inventory before
    executing, even when ``explicit`` is provided (requiring an exact match
    to the verified active release binary unless developer mode is explicitly
    opted in via ``allow_dev_binary=True``, ``allow_dev_search=True``, or
    ``MAYA_DEV_OVERRIDES=1`` on an isolated root).
    """
    environ = os.environ if env is None else env
    exe_names = ("maya-core.exe", "maya-core") if os.name == "nt" else ("maya-core", "maya-core.exe")
    dev_mode = False
    if allow_dev_search is not None:
        dev_mode = bool(allow_dev_search)
    elif bool(allow_dev_binary):
        dev_mode = True
    elif str(environ.get("MAYA_DEV_OVERRIDES", "")).strip() == "1":
        # Environment override NEVER bypasses the isolated-root guard (P0-01).
        if install.repo_identity.guard_isolated_dev_root(
            data_dir=data_dir,
            has_dev_overrides=True,
            env=environ,
        ) is None:
            dev_mode = True

    # 1. Authenticated active release under unified data_dir (single authority in production).
    d_dir = Path(data_dir) if data_dir is not None else default_data_dir(repo_root)
    verified_active_bin: Optional[Path] = None
    try:
        mgr = install.InstallManager(d_dir, production=not dev_mode)
        active_rel = mgr.get_active_release()
        if active_rel is not None:
            rel_key = str(active_rel.get("release_key") or "").strip()
            if rel_key and mgr.release_meta_path(rel_key).is_file():
                verified_info = mgr.verify_active_release(probe_binary=False)
                core_bin = Path(verified_info["core_binary"])
                if _is_executable_file(core_bin):
                    verified_active_bin = core_bin.resolve()
            elif dev_mode:
                core_bin = mgr.active_core_binary()
                if core_bin is not None and _is_executable_file(core_bin):
                    verified_active_bin = core_bin.resolve()
            elif explicit is None:
                return None
    except Exception:
        if not dev_mode:
            return None

    if explicit is not None:
        p = Path(explicit).expanduser()
        if not _is_executable_file(p):
            return None
        resolved_exp = p.resolve()
        if not dev_mode:
            # In production mode, explicit --core-bin MUST match the verified active release binary (P0-01).
            if verified_active_bin is None or resolved_exp != verified_active_bin:
                return None
        return resolved_exp

    if verified_active_bin is not None:
        return verified_active_bin

    if not dev_mode:
        return None

    env_bin = environ.get("MAYA_CORE_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        if _is_executable_file(p):
            return p.resolve()

    # Developer-only local build / PATH search.
    root = repo_root or default_repo_root()
    local_dirs = [
        root,
        root / "bin",
        root / "build-cuda-pack",
        root / "build-hip-pack",
        root / "build-sycl-pack",
        root / "build-metal-pack",
        root / "build-cpu",
        root / "build",
        root / "maya-core" / "build",
    ]
    for base in local_dirs:
        for name in exe_names:
            cand = base / name
            if _is_executable_file(cand):
                return cand.resolve()

    for name in exe_names:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    return None


UnionPath = str | os.PathLike[str]
LegacyRunner = Callable[[Sequence[str]], int]


@dataclass(frozen=True)
class RoutingDecision:
    """Outcome of deciding whether to run ``maya_app`` or delegate to legacy ``maya.py``."""

    target: str  # "maya_app" or "legacy"
    reason: str
    subcommand: Optional[str]
    translation: cli_aliases.TranslationResult
    strict_scope: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "reason": self.reason,
            "subcommand": self.subcommand,
            "strict_scope": self.strict_scope,
            "options": dict(self.translation.options),
            "warnings": list(self.translation.warnings),
            "out_of_scope_models": list(self.translation.out_of_scope_models),
        }


def extract_mcp_config_arg(
    argv: Sequence[str],
    *,
    cwd: Optional[UnionPath] = None,
) -> Tuple[Optional[Path], List[str]]:
    """Extract optional controller-only ``--mcp-config FILE`` once before ``--`` (1A).

    Rejects repeated, empty, URL, stdin (``-``), device, and UNC/network-share values,
    resolves relative paths against the caller's original working directory, and removes
    the option from remaining args so it NEVER reaches alias translation, passthrough,
    ``LaunchSpec``, or ``maya-core`` argv.
    """
    tokens = [str(t) for t in argv]
    if "--" in tokens:
        sep_idx = tokens.index("--")
        opt_tokens = tokens[:sep_idx]
        tail_tokens = tokens[sep_idx:]
    else:
        opt_tokens = tokens
        tail_tokens = []

    found_raw: Optional[str] = None
    rest: List[str] = []
    i = 0
    while i < len(opt_tokens):
        tok = opt_tokens[i]
        if tok == "--mcp-config":
            if found_raw is not None:
                raise config_store.MCPConfigError("--mcp-config may only be supplied once")
            if i + 1 >= len(opt_tokens):
                raise config_store.MCPConfigError("--mcp-config requires a local file path")
            val = opt_tokens[i + 1]
            if not val.strip() or (val.startswith("-") and val != "-"):
                raise config_store.MCPConfigError(
                    "--mcp-config requires a local file path (use --mcp-config=<path> for names starting with '-')"
                )
            found_raw = val
            i += 2
            continue
        if tok.startswith("--mcp-config="):
            if found_raw is not None:
                raise config_store.MCPConfigError("--mcp-config may only be supplied once")
            found_raw = tok.split("=", 1)[1]
            i += 1
            continue
        rest.append(tok)
        i += 1
    rest.extend(tail_tokens)
    if found_raw is None:
        return None, rest
    resolved = config_store.validate_mcp_config_path(found_raw, cwd=cwd)
    return resolved, rest


def _strip_global_options(argv: Sequence[str]) -> Tuple[Dict[str, Any], List[str]]:
    """Split once at '--' before consuming global CLI options and reject missing/switch path operands (A18 / P1-02)."""
    found: Dict[str, Any] = {
        "data_dir": None,
        "core_bin": None,
        "bench_export": None,
        "allow_dev_binary": False,
    }
    tokens = [str(t) for t in argv]
    if "--" in tokens:
        sep_idx = tokens.index("--")
        opt_tokens = tokens[:sep_idx]
        tail_tokens = tokens[sep_idx:]
    else:
        opt_tokens = tokens
        tail_tokens = []

    def _consume_path_operand(opt_name: str, idx: int) -> str:
        if idx + 1 >= len(opt_tokens):
            raise ValueError(f"{opt_name} requires a non-empty path")
        val = opt_tokens[idx + 1]
        if not val.strip() or val.startswith("-"):
            raise ValueError(
                f"{opt_name} requires a path value (got {val!r}; use {opt_name}=<path> for names starting with '-')"
            )
        return val.strip()

    rest: List[str] = []
    i = 0
    while i < len(opt_tokens):
        tok = opt_tokens[i]
        if tok == "--data-dir":
            val = _consume_path_operand("--data-dir", i)
            found["data_dir"] = os.path.abspath(os.path.expanduser(val))
            i += 2
            continue
        if tok.startswith("--data-dir="):
            val = tok.split("=", 1)[1]
            if not val.strip():
                raise ValueError("--data-dir requires a non-empty path")
            found["data_dir"] = os.path.abspath(os.path.expanduser(val.strip()))
            i += 1
            continue
        opt_head = tok.split("=", 1)[0]
        if opt_head.startswith("--data-") and "--data-dir".startswith(opt_head) and opt_head != "--data-dir":
            raise ValueError(f"abbreviated option {opt_head!r} is not allowed; use exact '--data-dir'")
        if tok == "--core-bin":
            found["core_bin"] = _consume_path_operand("--core-bin", i)
            i += 2
            continue
        if tok.startswith("--core-bin="):
            val = tok.split("=", 1)[1]
            if not val.strip():
                raise ValueError("--core-bin requires a non-empty path")
            found["core_bin"] = val.strip()
            i += 1
            continue
        if tok == "--allow-dev-binary":
            found["allow_dev_binary"] = True
            i += 1
            continue
        if tok == "--bench-export":
            found["bench_export"] = _consume_path_operand("--bench-export", i)
            i += 2
            continue
        if tok.startswith("--bench-export="):
            val = tok.split("=", 1)[1]
            if not val.strip():
                raise ValueError("--bench-export requires a non-empty path")
            found["bench_export"] = val.strip()
            i += 1
            continue
        rest.append(tok)
        i += 1
    rest.extend(tail_tokens)
    return found, rest


def _extract_subcommand(argv: Sequence[str]) -> Tuple[Optional[str], List[str]]:
    _, cleaned = _strip_global_options(argv)
    if cleaned and cleaned[0] in SUBCOMMANDS:
        return cleaned[0], cleaned[1:]
    return None, cleaned


def detect_routing_decision(
    argv: Sequence[str],
    *,
    reg: Optional[registry.ModelRegistry] = None,
    env: Optional[Mapping[str, str]] = None,
) -> RoutingDecision:
    """Classify an invocation as ``maya_app`` (maya-core) or ``legacy`` (explicit opt-out only, P0-01)."""
    environ = os.environ if env is None else env
    subcmd, rest = _extract_subcommand(argv)
    strict_scope = "--strict-scope" in rest

    clean_for_translate = [t for t in rest if t != "--strict-scope"]
    translation = cli_aliases.translate_cli_args(
        clean_for_translate,
        registry=reg,
        reject_out_of_scope=False,
        reject_legacy_engine=False,
    )

    if translation.options.get("engine") == "legacy":
        return RoutingDecision(
            target="legacy",
            reason="explicit --engine legacy requested",
            subcommand=subcmd,
            translation=translation,
            strict_scope=strict_scope,
        )

    if environ.get("MAYA_APP", "").strip() == "0" and translation.options.get("engine") != "maya-core":
        return RoutingDecision(
            target="legacy",
            reason="MAYA_APP=0 forced legacy fallback",
            subcommand=subcmd,
            translation=translation,
            strict_scope=strict_scope,
        )

    if translation.out_of_scope_models:
        oos = ", ".join(translation.out_of_scope_models)
        return RoutingDecision(
            target="maya_app",
            reason=f"strict v2 scope rejection for retired/out-of-scope model(s): {oos} (use v1.2.48 or explicit --engine legacy)",
            subcommand=subcmd,
            translation=translation,
            strict_scope=True,
        )

    return RoutingDecision(
        target="maya_app",
        reason="canonical maya-core runtime",
        subcommand=subcmd,
        translation=translation,
        strict_scope=strict_scope,
    )


def delegate_to_legacy(
    argv: Sequence[str],
    *,
    repo_root: Optional[Path] = None,
    runner: Optional[LegacyRunner] = None,
) -> int:
    """Delegate an invocation cleanly to legacy ``maya.py``."""
    root = repo_root or default_repo_root()
    legacy_script = root / "maya.py"
    if not legacy_script.is_file():
        print(f"maya_app: legacy fallback script not found: {legacy_script}", file=sys.stderr)
        return 2

    # Strip --engine legacy / --engine=legacy before forwarding if maya.py does not accept it,
    # while keeping all other flags verbatim.
    forwarded: List[str] = []
    i = 0
    tokens = list(argv)
    while i < len(tokens):
        t = tokens[i]
        if t == "--engine" and i + 1 < len(tokens) and tokens[i + 1].strip().lower() == "legacy":
            i += 2
            continue
        if t.startswith("--engine=") and t.split("=", 1)[1].strip().lower() == "legacy":
            i += 1
            continue
        forwarded.append(t)
        i += 1

    cmd = [sys.executable, str(legacy_script), *forwarded]
    if runner is not None:
        return int(runner(cmd))
    legacy_env = runtime_parity.utf8_subprocess_env()
    legacy_env["MAYA_APP"] = "0"
    proc = subprocess.run(cmd, env=legacy_env, check=False)
    return int(proc.returncode)


def _load_registry_safe(repo_root: Optional[Path] = None) -> Tuple[Optional[registry.ModelRegistry], Optional[str]]:
    root = repo_root or default_repo_root()
    models_dir = root / "models"
    if not (models_dir / "qwen4moe" / "manifest.json").is_file():
        models_dir = registry.default_models_dir()
    if not models_dir.is_dir():
        return None, f"models directory not found: {models_dir}"
    try:
        return registry.load_registry(models_dir), None
    except Exception as exc:
        return None, str(exc)


def build_probe_report(
    *,
    repo_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    core_bin: Optional[UnionPath] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Collect a deterministic hardware, binary, registry, and install probe report."""
    root = repo_root or default_repo_root()
    d_dir = data_dir or default_data_dir(root)
    reg, reg_err = _load_registry_safe(root)
    core_path = find_maya_core_binary(explicit=core_bin, repo_root=root, data_dir=d_dir, env=env)
    web_dir = serve.default_web_dir()

    mgr = install.InstallManager(d_dir)
    active_core = None
    installed_modules: Dict[str, Any] = {}
    try:
        active_core = mgr.get_active("core")
        if mgr.modules_root.is_dir():
            for child in sorted(mgr.modules_root.iterdir()):
                if child.is_dir():
                    ptr = mgr.get_active("module", child.name)
                    if ptr is not None:
                        installed_modules[child.name] = ptr
    except Exception:
        pass

    manifests_loaded: List[str] = []
    if reg is not None:
        manifests_loaded = sorted(reg.ids())

    return {
        "schema": 1,
        "engine": "maya-core",
        "engine_abi": {"major": registry.ENGINE_ABI_MAJOR, "minor": registry.ENGINE_ABI_MINOR},
        "python_version": platform.python_version(),
        "platform": platform.system().lower(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "repo_root": str(root),
        "data_dir": str(d_dir),
        "maya_core_binary": str(core_path) if core_path is not None else None,
        "maya_core_found": core_path is not None,
        "in_scope_models": list(registry.IN_SCOPE_MODEL_IDS),
        "out_of_scope_models": list(registry.OUT_OF_SCOPE_MODEL_IDS),
        "manifests_loaded": manifests_loaded,
        "registry_error": reg_err,
        "web_ui_dir": str(web_dir) if web_dir is not None else None,
        "web_ui_available": web_dir is not None,
        "installed_core": active_core,
        "installed_modules": installed_modules,
    }


@dataclass(frozen=True)
class LaunchSpec:
    """Single immutable launch specification shared by preview, serve, switch, recovery, and shutdown (P1-01/P1-02)."""

    core_path: Path
    model_id: str
    model_path: str
    command: Tuple[str, ...]
    env: Tuple[Tuple[str, str], ...]
    parallel: int = 1
    ready_timeout: float = 600.0
    auto_restart: bool = True
    max_restarts: int = 3
    dialect: Optional[str] = None
    tokenizer_path: Optional[str] = None

    def __post_init__(self) -> None:
        validate_no_app_only_engine_args(self.command)

    def env_dict(self) -> Optional[Dict[str, str]]:
        return dict(self.env) if self.env else None

    def with_target(
        self,
        *,
        model_id: Optional[str] = None,
        model_path: Optional[str] = None,
        command: Optional[Sequence[str]] = None,
        env_overrides: Optional[Mapping[str, str]] = None,
    ) -> "LaunchSpec":
        new_path = model_path if model_path is not None else self.model_path
        if command is not None and len(command) > 0:
            new_cmd = tuple(str(x) for x in command)
        else:
            cmd_list = list(self.command)
            if new_path:
                replaced = False
                for idx, tok in enumerate(cmd_list):
                    if tok in ("-m", "--model") and idx + 1 < len(cmd_list):
                        cmd_list[idx + 1] = new_path
                        replaced = True
                        break
                if not replaced:
                    cmd_list.extend(["--model", new_path])
            new_cmd = tuple(cmd_list)
        merged_env = dict(self.env)
        if env_overrides:
            for k, v in env_overrides.items():
                merged_env[str(k)] = str(v)
        return LaunchSpec(
            core_path=self.core_path,
            model_id=model_id or self.model_id,
            model_path=new_path,
            command=new_cmd,
            env=tuple(sorted(merged_env.items())),
            parallel=self.parallel,
            ready_timeout=self.ready_timeout,
            auto_restart=self.auto_restart,
            max_restarts=self.max_restarts,
            dialect=self.dialect,
            tokenizer_path=self.tokenizer_path,
        )


def build_launch_spec(
    core_path: Path,
    opts: Mapping[str, Any],
    *,
    extra_engine_args: Sequence[str] = (),
    base_env: Optional[Mapping[str, str]] = None,
    parallel: int = 1,
    ready_timeout: float = 600.0,
    auto_restart: bool = True,
    max_restarts: int = 3,
    dialect: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
    require_existing_companions: bool = False,
) -> LaunchSpec:
    """Build one immutable LaunchSpec used uniformly by preview, serve, switch, and recovery."""
    cmd = tuple(
        build_engine_command(
            core_path,
            opts,
            extra_engine_args=extra_engine_args,
            require_existing_companions=require_existing_companions,
        )
    )
    model_path = str(opts.get("model_path") or "")
    model_id = str(opts.get("model") or (Path(model_path).stem if model_path else "maya-core"))
    env_map: Dict[str, str] = dict(base_env) if base_env is not None else {}
    if isinstance(opts.get("env"), Mapping):
        for k, v in opts["env"].items():
            env_map[str(k)] = str(v)
    return LaunchSpec(
        core_path=Path(core_path),
        model_id=model_id,
        model_path=model_path,
        command=cmd,
        env=tuple(sorted(env_map.items())),
        parallel=max(1, int(parallel)),
        ready_timeout=float(ready_timeout),
        auto_restart=bool(auto_restart),
        max_restarts=max(0, int(max_restarts)),
        dialect=dialect,
        tokenizer_path=tokenizer_path,
    )


def create_engine_from_launch_spec(
    spec: LaunchSpec,
    *,
    on_stderr_line: Optional[Any] = None,
) -> serve.EngineProcess:
    """Validated EngineProcess factory taking an immutable LaunchSpec (P1-01)."""
    eng = serve.EngineProcess(
        list(spec.command),
        env=spec.env_dict(),
        parallel=spec.parallel,
        auto_serve_flag=False,
        ready_timeout=spec.ready_timeout,
        auto_restart=spec.auto_restart,
        max_restarts=spec.max_restarts,
    )
    if on_stderr_line is not None:
        eng._on_stderr_line = on_stderr_line
    return eng


def _format_gpus_option(gpus: Any) -> str:
    """Format canonical GPU index lists or strings identically across preview, plan, serve, and switch (P1-02)."""
    if gpus is None:
        return ""
    if isinstance(gpus, (list, tuple)):
        parts = [str(x).strip() for x in gpus if str(x).strip()]
        return ",".join(parts)
    return str(gpus).strip()


_INT32_MAX = 2147483647
_KV_RESIDENT_MAX = _INT32_MAX - 3  # 2147483644 (matches maya-core/q4_main.cpp:656)
_LAYER_SPLIT_SPEC_RE = re.compile(r"^(?:auto|[0-9]{1,6}(?:,[0-9]{1,6})*)$")
_GPU_IDS_SPEC_RE = re.compile(r"^[0-9]{1,6}(?:,[0-9]{1,6})*$")
_STRICT_ASCII_DECIMAL_RE = re.compile(r"^[+-]?[0-9]+$")
_STRICT_UNSIGNED_DECIMAL_RE = re.compile(r"^[0-9]+$")
_STRICT_C_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_CTX_FLAGS = frozenset({"--max-context", "--ctx", "--context"})


def _parse_strict_c_float(raw_val: Any, *, key: str, single_precision: bool = True) -> float:
    """Parse a finite float matching C ``std::strtof`` / ``std::strtod`` full-string parsing in maya-core/q4_main.cpp (A24).

    Rejects booleans, Python underscore literals like ``1_0``, whitespace-padded strings, non-ASCII digits,
    and non-finite values (nan/inf). When ``single_precision=True`` (the default for ``float`` CLI flags),
    also enforces IEEE-754 binary32 finiteness matching ``std::strtof``.
    """
    import math as _math
    import struct as _struct

    if isinstance(raw_val, bool):
        raise ValueError(f"{key} cannot be boolean")
    if isinstance(raw_val, (int, float)):
        fv = float(raw_val)
    elif isinstance(raw_val, str):
        if "_" in raw_val or not _STRICT_C_FLOAT_RE.fullmatch(raw_val):
            raise ValueError(f"{key} {raw_val!r} must be a strict finite decimal number")
        try:
            fv = float(raw_val)
        except ValueError as exc:
            raise ValueError(f"{key} {raw_val!r} must be a strict finite decimal number") from exc
    else:
        raise ValueError(f"{key} {raw_val!r} must be a strict finite decimal number")
    if not _math.isfinite(fv):
        raise ValueError(f"{key} {raw_val!r} must be a finite number")
    if single_precision:
        try:
            f32 = _struct.unpack("!f", _struct.pack("!f", fv))[0]
        except OverflowError as exc:
            raise ValueError(
                f"{key} {raw_val!r} overflows single-precision float range expected by q4_main.cpp"
            ) from exc
        if not _math.isfinite(f32):
            raise ValueError(
                f"{key} {raw_val!r} is not finite in single-precision float expected by q4_main.cpp"
            )
    return fv


def _parse_strict_ascii_int(raw_val: Any, *, key: str) -> int:
    """Parse an integer using strict ASCII decimal grammar matching maya-core/q4_main.cpp:525-535 (A24).

    Rejects booleans, non-integer floats, Python underscore literals like ``1_0``, and non-ASCII digits.
    """
    if isinstance(raw_val, bool):
        raise ValueError(f"{key} cannot be boolean")
    if isinstance(raw_val, int):
        return raw_val
    if isinstance(raw_val, str):
        if not _STRICT_ASCII_DECIMAL_RE.fullmatch(raw_val):
            raise ValueError(f"{key} {raw_val!r} must be a strict ASCII decimal integer")
        return int(raw_val, 10)
    raise ValueError(f"{key} {raw_val!r} must be a strict ASCII decimal integer")

# Shared canonical per-flag integer bounds aligned with maya-core/q4_main.cpp (A24).
ENGINE_FLAG_INT_BOUNDS: Mapping[str, Tuple[int, int]] = {
    "ctx_max": (16, _INT32_MAX),
    "parallel": (1, 1024),
    "cpu_threads": (1, 4096),
    "prefill_chunk": (1, _INT32_MAX),
    "kv_resident": (0, _KV_RESIDENT_MAX),
    "expert_cache": (1, _INT32_MAX),
    "ablate_layer": (1, _INT32_MAX),
    "n_predict": (0, _INT32_MAX),
    "spec": (2, 8),
    "dflash_tree": (0, 4),
    "prompt_cache": (0, 64),
    "prefix_block_tokens": (16, 256),
    "kv_warm_cache_mib": (0, _INT32_MAX),
    "parts": (1, _INT32_MAX),
    "chunks": (0, _INT32_MAX),
    "top_k": (-(_INT32_MAX + 1), _INT32_MAX),
}


def validate_engine_flag_value(key: str, raw_val: Any, *, require_nonempty: bool = False) -> None:
    """Validate one structured engine setting/flag value against q4_main.cpp bounds (A24)."""
    import math as _math

    if raw_val is None or str(raw_val).strip() == "":
        if require_nonempty:
            raise ValueError(f"{key} requires a non-empty value")
        return
    if key == "layer_split":
        s = str(raw_val).strip().lower()
        if not _LAYER_SPLIT_SPEC_RE.match(s):
            raise ValueError(
                f"layer_split {raw_val!r} must be 'auto' or comma-separated integers of at most 6 digits each"
            )
        return
    if key == "gpus":
        s = _format_gpus_option(raw_val)
        if not s or not _GPU_IDS_SPEC_RE.match(s):
            raise ValueError(
                f"gpus {raw_val!r} must be comma-separated card IDs of at most 6 digits each"
            )
        return
    if key == "kv_streaming":
        s = str(raw_val).strip().lower()
        if s not in ("on", "off", "auto"):
            raise ValueError(f"unsupported kv_streaming value {raw_val!r} (expected on, off, or auto)")
        return
    if key == "ablate_default":
        s = ("on" if raw_val else "off") if isinstance(raw_val, bool) else str(raw_val).strip().lower()
        if s not in ("on", "off"):
            raise ValueError(f"unsupported ablate_default value {raw_val!r} (expected on or off)")
        return
    if key == "ram_gb":
        from decimal import Decimal

        value = str(raw_val).strip()
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value):
            raise ValueError("--ram-gb requires a nonnegative decimal number of GiB")
        size = Decimal(value)
        if size > 1048576 or (size and size * 2**30 <= Decimal("0.5")):
            raise ValueError("--ram-gb must be zero or at least one byte, up to 1048576 GiB")
        return
    if key == "ablate_scale":
        fv = _parse_strict_c_float(raw_val, key="ablate_scale", single_precision=False)
        if fv <= 0.0:
            raise ValueError(f"ablate_scale {raw_val!r} must be a positive finite number")
        return
    if key in ("spec_min_p", "draft_floor"):
        fv = _parse_strict_c_float(raw_val, key=key, single_precision=True)
        if fv < 0.0 or fv > 1.0:
            raise ValueError(f"{key} {raw_val!r} out of q4_main.cpp valid range (0..1)")
        return
    if key == "vram_reserve_mib":
        if isinstance(raw_val, bool):
            raise ValueError("vram_reserve_mib cannot be boolean")
        if isinstance(raw_val, int):
            if raw_val < 0 or raw_val > _INT32_MAX:
                raise ValueError(f"vram_reserve_mib {raw_val} out of q4_main.cpp valid range (0..{_INT32_MAX})")
            return
        if not isinstance(raw_val, str):
            raise ValueError(f"vram_reserve_mib {raw_val!r} must be nonnegative ASCII decimal MiB integer(s)")
        parts = raw_val.split(",")
        if not parts or any(not p for p in parts):
            raise ValueError(f"vram_reserve_mib {raw_val!r} must be nonnegative MiB integer(s)")
        for part in parts:
            vi = _parse_strict_ascii_int(part, key="vram_reserve_mib")
            if vi < 0 or vi > _INT32_MAX:
                raise ValueError(f"vram_reserve_mib {vi} out of q4_main.cpp valid range (0..{_INT32_MAX})")
        return
    if key == "kv_tail":
        if isinstance(raw_val, bool):
            raise ValueError("kv_tail cannot be boolean")
        if isinstance(raw_val, int):
            vi = raw_val
        elif isinstance(raw_val, str):
            if not _STRICT_UNSIGNED_DECIMAL_RE.fullmatch(raw_val):
                raise ValueError(
                    f"kv_tail {raw_val!r} must be a strict unsigned ASCII decimal multiple of 128"
                )
            vi = int(raw_val, 10)
        else:
            raise ValueError(f"kv_tail {raw_val!r} must be a strict unsigned ASCII decimal multiple of 128")
        if vi < 0 or vi > _INT32_MAX or (vi % 128) != 0:
            raise ValueError(f"kv_tail {vi} must be a nonnegative multiple of 128 up to {_INT32_MAX}")
        return
    if key == "kv_kvarn_iters":
        if isinstance(raw_val, bool):
            raise ValueError("kv_kvarn_iters cannot be boolean")
        s = str(raw_val)
        if not isinstance(raw_val, (int, str)) or s not in ("8", "16"):
            raise ValueError(f"unsupported kv_kvarn_iters value {raw_val!r} (expected 8 or 16)")
        return
    if key in ("kv_prefetch", "kv_host_register", "kv_host_dma"):
        if not isinstance(raw_val, str) or raw_val not in ("on", "off"):
            raise ValueError(f"unsupported {key} value {raw_val!r} (expected on or off)")
        return
    if key == "seed":
        if isinstance(raw_val, bool):
            raise ValueError("seed cannot be boolean")
        if isinstance(raw_val, int):
            if raw_val < 0:
                raise ValueError(f"seed {raw_val!r} must be unsigned decimal digits")
            return
        if not isinstance(raw_val, str) or not _STRICT_UNSIGNED_DECIMAL_RE.fullmatch(raw_val):
            raise ValueError(f"seed {raw_val!r} must be unsigned ASCII decimal digits")
        return
    if key in ("temperature", "top_p", "min_p"):
        _parse_strict_c_float(raw_val, key=key, single_precision=True)
        return
    if key == "cvec_mode":
        if not isinstance(raw_val, str) or raw_val not in ("add", "project"):
            raise ValueError(f"unsupported cvec_mode value {raw_val!r} (expected add or project)")
        return
    if key == "cvec_dir":
        if not isinstance(raw_val, str):
            raise ValueError(f"unsupported cvec_dir value {raw_val!r}")
        if raw_val == "per-layer":
            return
        if raw_val.startswith("single:"):
            layer_num = _parse_strict_ascii_int(raw_val[len("single:"):], key="cvec_dir")
            if 1 <= layer_num <= _INT32_MAX:
                return
        raise ValueError(f"unsupported cvec_dir value {raw_val!r} (expected per-layer or single:L)")
    if key == "prefix_sharing":
        if not isinstance(raw_val, str) or raw_val not in ("on", "off", "1", "0", "true", "false"):
            raise ValueError(f"unsupported prefix_sharing value {raw_val!r} (expected on or off)")
        return
    if key == "model_bytes":
        vi = _parse_strict_ascii_int(raw_val, key="model_bytes")
        if vi < -(1 << 62) or vi > ((1 << 62) - 1):
            raise ValueError(f"model_bytes {vi} out of q4_main.cpp valid int64 range ({-(1 << 62)}..{(1 << 62) - 1})")
        return
    if key in ENGINE_FLAG_INT_BOUNDS:
        if key in ("prefill_chunk", "expert_cache") and isinstance(raw_val, str) and raw_val.strip().lower() == "auto":
            return
        vi = _parse_strict_ascii_int(raw_val, key=key)
        lo, hi = ENGINE_FLAG_INT_BOUNDS[key]
        if vi < lo or vi > hi:
            raise ValueError(f"{key} {vi} out of q4_main.cpp valid range ({lo}..{hi})")


_NATIVE_BACKEND_CHOICES = frozenset({"cpu", "cuda", "hip", "sycl", "metal", "cuda+sycl"})

# Shared native option tables aligned with maya-core/q4_main.cpp:554-1100 (A24).
_NATIVE_FLAG_ALIASES: Mapping[str, str] = {
    "--gguf": "--model",
    "-m": "--model",
    "--ctx": "--max-context",
    "--context": "--max-context",
    "--threads": "--cpu-threads",
    "-k": "--k",
    "-v": "--v",
    "-n": "--n-predict",
}
_NATIVE_FLAG_TO_KEY: Mapping[str, str] = {
    "--max-context": "ctx_max",
    "--parallel": "parallel",
    "--cpu-threads": "cpu_threads",
    "--prefill-chunk": "prefill_chunk",
    "--prefill": "prefill_chunk",
    "--kv-resident": "kv_resident",
    "--expert-cache": "expert_cache",
    "--ablate-layer": "ablate_layer",
    "--ablate-scale": "ablate_scale",
    "--layer-split": "layer_split",
    "--gpus": "gpus",
    "--kv-streaming": "kv_streaming",
    "--ablate-default": "ablate_default",
    "--spec-min-p": "spec_min_p",
    "--draft-floor": "draft_floor",
    "--n-predict": "n_predict",
    "--spec": "spec",
    "--dflash-tree": "dflash_tree",
    "--prompt-cache": "prompt_cache",
    "--vram-reserve-mib": "vram_reserve_mib",
    "--ram-gb": "ram_gb",
    "--prefix-block-tokens": "prefix_block_tokens",
    "--kv-warm-cache-mib": "kv_warm_cache_mib",
    "--kv-tail": "kv_tail",
    "--kv-tail-tokens": "kv_tail",
    "--kv-kvarn-iters": "kv_kvarn_iters",
    "--kv-prefetch": "kv_prefetch",
    "--kv-host-register": "kv_host_register",
    "--kv-host-dma": "kv_host_dma",
    "--parts": "parts",
    "--chunks": "chunks",
    "--top-k": "top_k",
    "--seed": "seed",
    "--temperature": "temperature",
    "--top-p": "top_p",
    "--min-p": "min_p",
    "--cvec-mode": "cvec_mode",
    "--cvec-dir": "cvec_dir",
    "--model-bytes": "model_bytes",
}
_NATIVE_OTHER_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--draft",
        "--draft-model",
        "--drafting",
        "--model",
        "--backend",
        "--kv",
        "--k",
        "--v",
        "--ablate",
        "--mmproj",
        "--ple",
        "--mtp",
        "--dfly2",
        "--dspark",
        "--draft-ids",
        "--config",
        "--quant",
        "--vision",
        "--engram-table",
        "--mtp-mode",
        "--reserve-gb",
        "--cal-file",
        "--profile",
        "--kv-cold-dir",
        "--exact-suite",
        "--ids",
        "--prompt-ids",
        "--tokens",
        "--dump-logits",
        "--ppl",
        "--kld",
        "--kld-tokens",
        "--kld-save",
        "--kld-topk",
        "--encode-image",
        "--dump-image",
        "--size",
        "--eos",
        "--control-vector",
        "--control-vector-scaled",
        "--dflash",
    }
)
_NATIVE_OPTIONAL_VALUE_FLAGS: frozenset[str] = frozenset(
    {"--prefix-sharing", "--inspect", "--plan", "--bench-lane"}
)
_NATIVE_NON_SERVE_MODE_FLAGS: frozenset[str] = frozenset({"--inspect", "--plan", "--bench-lane"})
_NATIVE_BOOLEAN_FLAGS: frozenset[str] = frozenset(
    {
        "-h",
        "--help",
        "--version",
        "--license",
        "--licence",
        "--serve",
        "--backends",
        "--packs",
        "--probe",
        "--info",
        "--json",
        "--kv-capabilities",
        "--greedy",
        "--no-stop",
        "--print-text",
        "--repeatable",
        "--require-mtp",
        "--engram-ram",
        "--ignore-cal",
        "--recalibrate",
        "--parts-check",
        "--sampler-test",
        "--verify-planted-faults",
    }
)
_ALL_NATIVE_VALUE_FLAGS: frozenset[str] = (
    frozenset(_NATIVE_FLAG_ALIASES.keys())
    | frozenset(_NATIVE_FLAG_TO_KEY.keys())
    | _NATIVE_OTHER_VALUE_FLAGS
    | _NATIVE_OPTIONAL_VALUE_FLAGS
)
# L5: Single shared source of truth partitioning native q4_main.cpp options into
# serve-compatible vs non-serve / generation-only options (used by both cli.py and export_release_catalogue.py).
NATIVE_GENERATION_ONLY_OPTIONS: frozenset[str] = frozenset(
    {
        "--temperature",
        "--top-k",
        "--top-p",
        "--min-p",
        "--seed",
        "--greedy",
        "--no-stop",
        "--print-text",
        "--n-predict",
        "-n",
    }
)
NATIVE_NON_SERVE_ONLY_OPTIONS: frozenset[str] = (
    frozenset(
        {
            "--inspect",
            "--plan",
            "--bench-lane",
            "--backends",
            "--packs",
            "--probe",
            "--info",
            "--json",
            "--kv-capabilities",
            "--module-check",
            "--license",
            "--licence",
            "--version",
            "--exact-suite",
            "--ids",
            "--prompt-ids",
            "--tokens",
            "--dump-logits",
            "--ppl",
            "--kld",
            "--kld-tokens",
            "--kld-save",
            "--kld-topk",
            "--encode-image",
            "--dump-image",
            "--size",
            "--parts",
            "--parts-check",
            "--chunks",
            "--sampler-test",
            "--verify-planted-faults",
            "--model-bytes",
        }
    )
    | NATIVE_GENERATION_ONLY_OPTIONS
)
NATIVE_SERVE_COMPATIBLE_OPTIONS: frozenset[str] = frozenset(
    {
        # Native value options accepted by maya-core --serve
        "--model",
        "--gguf",
        "-m",
        "--max-context",
        "--ctx",
        "--context",
        "--parallel",
        "--cpu-threads",
        "--threads",
        "--prefill-chunk",
        "--prefill",
        "--kv-resident",
        "--expert-cache",
        "--ablate-layer",
        "--ablate-scale",
        "--layer-split",
        "--gpus",
        "--kv-streaming",
        "--ablate-default",
        "--spec-min-p",
        "--draft-floor",
        "--spec",
        "--dflash-tree",
        "--prompt-cache",
        "--vram-reserve-mib",
        "--ram-gb",
        "--prefix-block-tokens",
        "--kv-warm-cache-mib",
        "--kv-tail",
        "--kv-tail-tokens",
        "--kv-kvarn-iters",
        "--kv-prefetch",
        "--kv-host-register",
        "--kv-host-dma",
        "--cvec-mode",
        "--cvec-dir",
        "--draft",
        "--draft-model",
        "--drafting",
        "--backend",
        "--kv",
        "--k",
        "-k",
        "--v",
        "-v",
        "--ablate",
        "--mmproj",
        "--ple",
        "--mtp",
        "--dfly2",
        "--dspark",
        "--draft-ids",
        "--config",
        "--quant",
        "--vision",
        "--engram-table",
        "--mtp-mode",
        "--reserve-gb",
        "--cal-file",
        "--profile",
        "--kv-cold-dir",
        "--eos",
        "--control-vector",
        "--control-vector-scaled",
        "--dflash",
        "--control-vector-layer-range",
        "--prefix-sharing",
        # Native boolean flags accepted by maya-core --serve
        "-h",
        "--help",
        "--serve",
        "--repeatable",
        "--require-mtp",
        "--engram-ram",
        "--ignore-cal",
        "--recalibrate",
    }
)
_NATIVE_RECOGNIZED_FLAGS: frozenset[str] = NATIVE_SERVE_COMPATIBLE_OPTIONS | NATIVE_NON_SERVE_ONLY_OPTIONS
_NATIVE_NON_SERVE_ONLY_FLAGS: frozenset[str] = NATIVE_NON_SERVE_ONLY_OPTIONS


def _reject_app_only_engine_arg(tok: str) -> None:
    """Reject controller-only options like ``--mcp-config`` in every engine-argument source (C2)."""
    if tok == "--mcp-config" or tok.startswith("--mcp-config="):
        raise ValueError(
            "app-only option '--mcp-config' cannot be passed in engine arguments; "
            "use top-level 'mcp_servers'/'mcpServers' or CLI '--mcp-config'"
        )


def validate_no_app_only_engine_args(cmd: Sequence[str]) -> None:
    """Scan EVERY argument after the executable in a final assembled engine argv for app-only MCP flags (C2)."""
    for tok in list(cmd)[1:]:
        _reject_app_only_engine_arg(str(tok))


def _canonicalize_native_backend_token(raw_val: str) -> str:
    """Canonicalize app-level backend aliases (e.g. ``rocm`` -> ``hip``) to exact q4_main.cpp tokens (A24)."""
    cleaned = str(raw_val or "").strip().lower()
    if not cleaned:
        return ""
    norm = registry.normalize_backend(cleaned) or cleaned
    if norm in ("cuda12", "cuda13"):
        return "cuda"
    if norm == "hip-win" or re.match(r"^hip-rocm[0-9]+$", norm):
        return "hip"
    return norm


def _canonicalize_extra_engine_args(args: Sequence[str]) -> List[str]:
    """Expand accepted combined ``flag=value`` aliases into TWO separate native q4_main.cpp tokens (A24).

    q4_main.cpp compares each whole option token, reads ``argv[++i]``, and does NOT implement a ``--``
    separator. Reject any literal ``--`` separator rather than copying remaining tokens unvalidated, and
    expand every recognized combined option into separate tokens (canonicalising ``--backend rocm`` ->
    ``["--backend", "hip"]`` and ``-n=4`` -> ``["--n-predict", "4"]``).
    """
    tokens = [str(a) for a in args]
    out: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        _reject_app_only_engine_arg(tok)
        if tok == "--":
            raise ValueError("literal '--' separator is not accepted by maya-core")
        if tok == "--backend" and i + 1 < len(tokens):
            out.append("--backend")
            out.append(_canonicalize_native_backend_token(tokens[i + 1]))
            i += 2
            continue
        if tok in ("--kv", "--k", "-k", "--v", "-v") and i + 1 < len(tokens):
            out.append(tok)
            out.append(tokens[i + 1].strip().lower())
            i += 2
            continue
        if "=" in tok and tok.startswith("-"):
            raw_flag, raw_v = tok.split("=", 1)
            _reject_app_only_engine_arg(raw_flag)
            _reject_app_only_engine_arg(raw_v)
            if raw_flag in _ALL_NATIVE_VALUE_FLAGS:
                if raw_flag == "--backend":
                    out.extend(["--backend", _canonicalize_native_backend_token(raw_v)])
                elif raw_flag == "-n":
                    out.extend(["--n-predict", raw_v])
                elif raw_flag in ("--kv", "--k", "-k", "--v", "-v"):
                    out.extend([raw_flag, raw_v.strip().lower()])
                else:
                    out.extend([raw_flag, raw_v])
                i += 1
                continue
        out.append(tok)
        i += 1
    return out


def _infer_model_family_from_path(model_path: str) -> str:
    """Derive canonical model family using maya_app.registry's format identity reader (N18).

    Inspects concrete supported files (including ``.gguf_file``) and model directories via
    ``registry.inspect_model_file_identity`` so parent directory names never disqualify valid models.
    Never scans parent directory path segments.
    """
    mp_str = str(model_path or "").strip()
    if not mp_str:
        return ""
    try:
        mp = Path(mp_str)
        if mp.exists() and (not mp.is_symlink() or mp.suffix.lower() in (".gguf", ".gguf_file")):
            fmt_kind, ident = registry.inspect_model_file_identity(mp)
            if fmt_kind in ("gguf", "fitq", "safetensors") and ident:
                return registry.validate_model_variant(metadata=ident, require_positive_evidence=False)
            return ""
    except Exception:
        return ""
    return ""


def _current_app_version() -> str:
    """Return authoritative maya_app.__version__ dynamically."""
    from . import __version__ as _app_ver

    return str(_app_ver or "2.0.3").strip() or "2.0.3"


_DRAFTER_MODE_ONLY_TOKENS = frozenset({"on", "off", "none", "auto", "true", "false", "builtin"})


def _same_companion_path(a: str, b: str) -> bool:
    """Return True when two companion path strings refer to the same file."""
    if os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b)):
        return True
    try:
        pa, pb = Path(a), Path(b)
        if pa.exists() and pb.exists():
            return pa.resolve() == pb.resolve()
    except OSError:
        pass
    return False


def _validate_external_drafter_path(
    flag: str,
    raw_path: str,
    *,
    require_existing: bool = False,
) -> None:
    """Enforce native q4_main.cpp drafter format compatibility (GGUF or DSpark XS2 .json/.bin pair)."""
    from .install.manager import _has_gguf_magic

    val = str(raw_path or "").strip()
    if not val or val.startswith("-") or val.lower() in _DRAFTER_MODE_ONLY_TOKENS:
        raise ValueError(f"invalid {flag} file path {raw_path!r} (expected a drafter file path)")
    low = val.lower()
    if low.endswith(".safetensors"):
        raise ValueError(
            f"{flag} does not support .safetensors drafter files ({Path(val).name!r}); "
            "maya-core requires a GGUF drafter (or a DSpark XS2 .json/.bin pair for --dspark)"
        )
    p = Path(val)
    if p.is_symlink() and p.suffix.lower() not in (".gguf", ".gguf_file"):
        raise ValueError(f"{flag} file path cannot be a symlink ({p.name!r})")
    if not p.exists():
        if require_existing:
            raise ValueError(f"{flag} drafter file {p.name!r} was not found on disk")
        return
    try:
        if not p.is_file() or p.stat().st_size <= 0:
            raise ValueError(f"{flag} drafter file {p.name!r} must be a non-empty regular file")
    except OSError as exc:
        raise ValueError(f"{flag} drafter file {p.name!r} cannot be accessed: {exc}") from exc
    if flag == "--dspark":
        if _has_gguf_magic(p):
            return
        if low.endswith(".json"):
            sib = p.with_suffix(".bin")
            if sib.is_file() and not sib.is_symlink() and sib.stat().st_size > 0:
                return
            raise ValueError(
                f"--dspark manifest {p.name!r} is missing its paired .bin weight file ({sib.name!r})"
            )
        if low.endswith(".bin"):
            sib = p.with_suffix(".json")
            if sib.is_file() and not sib.is_symlink() and sib.stat().st_size > 0:
                return
            raise ValueError(
                f"--dspark binary {p.name!r} is missing its paired .json manifest file ({sib.name!r})"
            )
        raise ValueError(
            f"--dspark file {p.name!r} is neither a valid GGUF nor a DSpark XS2 .json/.bin pair"
        )
    if not _has_gguf_magic(p):
        raise ValueError(
            f"{flag} file {p.name!r} is not a valid GGUF drafter file (missing GGUF magic)"
        )


def _strip_gpu_flags(args: Sequence[str]) -> List[str]:
    """Remove all ``--gpus`` flags from extra args so structured/CLI GPU precedence wins ONCE (P0-3)."""
    tokens = [str(a) for a in args]
    out: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--gpus":
            i += 2 if (i + 1 < len(tokens)) else 1
            continue
        if tok.startswith("--gpus="):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def validate_assembled_engine_args(
    cmd: Sequence[str],
    *,
    model_id: Optional[str] = None,
    require_existing_companions: bool = False,
) -> None:
    """Validate ALL native flag spellings (rejecting combined '=' tokens not accepted by q4_main.cpp),
    strict ASCII decimal bounds, non-empty values, single-drafter exclusivity, format/family
    compatibility, and effective model constraints on the FINAL assembled token list (A24 / N18 / N20 / P0-3 / P1-12)."""
    from .install.manager import _has_gguf_magic

    tokens = [str(t) for t in cmd]
    # C2: Unconditionally scan EVERY argument after the executable in the final assembled argv
    # (covering setting-injected values like settings.vision and split flag values like --profile=--mcp-config=...).
    validate_no_app_only_engine_args(tokens)
    final_draft: str = ""
    final_draft_model: str = ""
    final_drafting: str = ""
    final_dspark: str = ""
    final_dfly2: str = ""
    final_mtp: str = ""
    final_ple: str = ""
    final_engram_table: str = ""
    ple_paths_seen: List[str] = []
    engram_paths_seen: List[str] = []
    mmproj_paths_seen: List[str] = []
    model_paths_seen: List[str] = []

    has_serve = "--serve" in tokens[1:]
    i = 1  # skip executable
    while i < len(tokens):
        tok = tokens[i]
        _reject_app_only_engine_arg(tok)
        if tok == "--":
            raise ValueError("literal '--' separator is not accepted by maya-core")
        # A24: q4_main.cpp compares whole tokens and consumes argv[++i]; NO combined --opt=val spelling is accepted!
        if "=" in tok and tok.startswith("-"):
            eq_flag = tok.split("=", 1)[0]
            raise ValueError(
                f"combined '=' syntax {tok!r} is not accepted by maya-core; "
                f"pass separate tokens [{eq_flag!r}, <value>]"
            )
        raw_flag = tok
        if raw_flag in _NATIVE_NON_SERVE_MODE_FLAGS:
            if has_serve:
                raise ValueError(
                    f"{raw_flag} is a standalone non-serve mode and cannot be combined with --serve"
                )
            if raw_flag in ("--inspect", "--plan"):
                if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                    if not tokens[i + 1].strip():
                        raise ValueError(f"{raw_flag} optional value cannot be blank")
                    i += 2
                else:
                    i += 1
                continue
            if raw_flag == "--bench-lane":
                if i + 1 < len(tokens):
                    nxt_bl = tokens[i + 1]
                    if _STRICT_ASCII_DECIMAL_RE.fullmatch(nxt_bl):
                        bl_val = int(nxt_bl, 10)
                        if 0 <= bl_val <= _INT32_MAX:
                            i += 2
                            continue
                        raise ValueError(
                            f"--bench-lane layer {nxt_bl!r} out of q4_main.cpp valid range (0..{_INT32_MAX})"
                        )
                    if nxt_bl not in _NATIVE_RECOGNIZED_FLAGS:
                        raise ValueError(
                            f"--bench-lane operand {nxt_bl!r} must be a strict ASCII decimal integer in 0..{_INT32_MAX}"
                        )
                i += 1
                continue
        if raw_flag == "--control-vector-layer-range":
            if i + 2 >= len(tokens):
                raise ValueError("--control-vector-layer-range requires two layer numbers")
            lo_l = _parse_strict_ascii_int(tokens[i + 1], key="control_vector_layer_range")
            hi_l = _parse_strict_ascii_int(tokens[i + 2], key="control_vector_layer_range")
            if lo_l < 0 or lo_l > _INT32_MAX or hi_l < 0 or hi_l > _INT32_MAX:
                raise ValueError("--control-vector-layer-range values must be between 0 and INT32_MAX")
            i += 3
            continue
        if raw_flag == "--prefix-sharing":
            if i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                validate_engine_flag_value("prefix_sharing", tokens[i + 1], require_nonempty=True)
                i += 2
            else:
                i += 1
            continue
        canon_flag = _NATIVE_FLAG_ALIASES.get(raw_flag, raw_flag)
        needs_val = canon_flag in _NATIVE_FLAG_TO_KEY or canon_flag in _NATIVE_OTHER_VALUE_FLAGS
        val: Optional[str] = None
        consumed = 1
        if needs_val:
            if i + 1 >= len(tokens):
                raise ValueError(f"{raw_flag} requires a value")
            val = tokens[i + 1]
            consumed = 2

        if needs_val:
            if val is None or not str(val).strip():
                raise ValueError(f"{raw_flag} requires a non-empty value")
            if canon_flag in _NATIVE_FLAG_TO_KEY:
                if canon_flag == "--prefill-chunk" and val.strip().lower() == "auto":
                    raise ValueError("--prefill-chunk does not accept 'auto' (use --prefill auto)")
                validate_engine_flag_value(_NATIVE_FLAG_TO_KEY[canon_flag], val, require_nonempty=True)
            elif canon_flag == "--draft":
                dlow = val.strip().lower()
                if dlow not in ("dflash2",):
                    raise ValueError(f"unsupported --draft value {val!r} (expected 'dflash2')")
                final_draft = dlow
            elif canon_flag == "--draft-model":
                dm = val.strip()
                _validate_external_drafter_path("--draft-model", dm, require_existing=require_existing_companions)
                final_draft_model = dm
            elif canon_flag == "--dspark":
                dpath = val.strip()
                _validate_external_drafter_path("--dspark", dpath, require_existing=require_existing_companions)
                final_dspark = dpath
            elif canon_flag == "--dfly2":
                dpath = val.strip()
                _validate_external_drafter_path("--dfly2", dpath, require_existing=require_existing_companions)
                final_dfly2 = dpath
            elif canon_flag == "--mtp":
                mpath = val.strip()
                _validate_external_drafter_path("--mtp", mpath, require_existing=require_existing_companions)
                final_mtp = mpath
            elif canon_flag == "--ple":
                ppath = val.strip()
                if not ppath or ppath.startswith("-") or ppath.lower() in _DRAFTER_MODE_ONLY_TOKENS:
                    raise ValueError(f"invalid --ple value {val!r}")
                final_ple = ppath
                ple_paths_seen.append(ppath)
            elif canon_flag == "--engram-table":
                epath = val.strip()
                if not epath or epath.startswith("-"):
                    raise ValueError(f"invalid --engram-table value {val!r}")
                final_engram_table = epath
                engram_paths_seen.append(epath)
            elif canon_flag == "--mmproj":
                mmp = val.strip()
                if not mmp or mmp.startswith("-"):
                    raise ValueError(f"invalid --mmproj value {val!r}")
                mmproj_paths_seen.append(mmp)
            elif canon_flag == "--drafting":
                dfl = val.strip().lower()
                if dfl not in ("auto", "on", "off", "mtp", "lookup", "mtp+lookup"):
                    raise ValueError(f"unsupported --drafting value {val!r}")
                final_drafting = dfl
            elif canon_flag == "--backend":
                blow = val.strip().lower()
                if blow not in _NATIVE_BACKEND_CHOICES:
                    raise ValueError(
                        f"unsupported --backend value {val!r} "
                        "(expected cpu, cuda, hip, sycl, metal, or cuda+sycl)"
                    )
            elif canon_flag == "--kv":
                if val not in config_store.NATIVE_SERVE_KV_VALUES:
                    raise ValueError(f"unsupported --kv value {val!r} (must be an exact lowercase q4_kv_config format)")
            elif canon_flag in ("--k", "--v"):
                if val not in config_store.NATIVE_SIDE_KV_VALUES:
                    raise ValueError(f"unsupported {raw_flag} value {val!r} (must be an exact lowercase q4_kv_config format)")
            elif canon_flag == "--model":
                mp_clean = val.strip()
                if mp_clean.startswith("-"):
                    raise ValueError(f"invalid {raw_flag} value {val!r}")
                model_paths_seen.append(mp_clean)
        i += consumed

    # Reject conflicting model switches in assembled engine args (A24).
    if len(model_paths_seen) > 1:
        norm_seen = [os.path.normcase(os.path.normpath(p)) for p in model_paths_seen]
        if len(set(norm_seen)) > 1:
            raise ValueError(
                f"conflicting model switches in assembled engine args: {model_paths_seen!r}"
            )
    final_model_path = model_paths_seen[-1] if model_paths_seen else ""
    declared_canon = registry.normalize_model_key(str(model_id or ""))
    path_canon = _infer_model_family_from_path(final_model_path) if final_model_path else ""
    if declared_canon and path_canon and declared_canon != path_canon:
        raise ValueError(
            f"assembled --model path {final_model_path!r} ({path_canon}) conflicts with model_id {declared_canon!r}"
        )
    effective_canon = path_canon or declared_canon

    # Revalidate native single-external-drafter exclusivity matching maya-core/q4_main.cpp:1272-1278 (P0-3).
    n_ext_drafters = (
        (1 if final_mtp else 0)
        + (1 if final_dfly2 else 0)
        + (1 if final_dspark else 0)
        + (1 if (final_draft == "dflash2" or final_draft_model) else 0)
    )
    if n_ext_drafters > 1:
        raise ValueError(
            "cannot combine multiple incompatible external drafter sources "
            "(--mtp, --dfly2, --dspark, --draft dflash2)"
        )

    # Revalidate --ple and --engram-table family and conflict constraints matching maya-core/q4_main.cpp:2688-2707 (P1-12).
    if final_ple and effective_canon and effective_canon != "qwen4moe":
        raise ValueError(f"--ple companion is only supported for model 'qwen4moe' (not {effective_canon!r})")
    if final_engram_table and effective_canon and effective_canon != "qwen4moe":
        raise ValueError(
            f"--engram-table external override is not supported natively for model {effective_canon!r}"
        )
    if ple_paths_seen and engram_paths_seen:
        for pp in ple_paths_seen:
            for ep in engram_paths_seen:
                if not _same_companion_path(pp, ep):
                    raise ValueError(
                        f"conflicting --ple ({Path(pp).name!r}) and --engram-table ({Path(ep).name!r}) "
                        f"paths cannot both be applied on {effective_canon or 'qwen4moe'!r}"
                    )
    if len(ple_paths_seen) > 1:
        for pp in ple_paths_seen[1:]:
            if not _same_companion_path(ple_paths_seen[0], pp):
                raise ValueError(
                    f"conflicting --ple paths ({Path(ple_paths_seen[0]).name!r} vs {Path(pp).name!r}) "
                    "cannot both be applied"
                )
    if len(engram_paths_seen) > 1:
        for ep in engram_paths_seen[1:]:
            if not _same_companion_path(engram_paths_seen[0], ep):
                raise ValueError(
                    f"conflicting --engram-table paths ({Path(engram_paths_seen[0]).name!r} vs {Path(ep).name!r}) "
                    "cannot both be applied"
                )

    if require_existing_companions:
        for comp_flag, comp_vals in (("--ple", ple_paths_seen), ("--engram-table", engram_paths_seen)):
            for cv in comp_vals:
                cp = Path(cv)
                if cp.is_symlink() and cp.suffix.lower() not in (".gguf", ".gguf_file"):
                    raise ValueError(f"{comp_flag} file path cannot be a symlink ({cp.name!r})")
                if not cp.exists() or not cp.is_file():
                    raise ValueError(f"{comp_flag} file {cp.name!r} was not found on disk")
                try:
                    if cp.stat().st_size <= 0 or not _has_gguf_magic(cp):
                        raise ValueError(f"{comp_flag} file {cp.name!r} is not a valid non-empty GGUF file")
                except OSError as exc:
                    raise ValueError(f"{comp_flag} file {cp.name!r} cannot be accessed: {exc}") from exc
        for mmp in mmproj_paths_seen:
            mp_c = Path(mmp)
            if mp_c.is_symlink() and mp_c.suffix.lower() not in (".gguf", ".gguf_file"):
                raise ValueError(f"--mmproj path cannot be a symlink ({mp_c.name!r})")
            if not mp_c.exists():
                raise ValueError(f"--mmproj file {mp_c.name!r} was not found on disk")
            try:
                if mp_c.is_file() and mp_c.stat().st_size <= 0:
                    raise ValueError(f"--mmproj file {mp_c.name!r} is empty on disk")
            except OSError as exc:
                raise ValueError(f"--mmproj path {mp_c.name!r} cannot be accessed: {exc}") from exc

    # Revalidate draft pairing and model-specific constraints on FINAL assembled argv (including extra_engine_args!).
    if bool(final_draft == "dflash2") != bool(final_draft_model):
        raise ValueError("--draft dflash2 and --draft-model must be provided together in assembled engine args")
    if final_draft == "dflash2":
        if effective_canon and effective_canon != "glm53":
            raise ValueError(f"--draft dflash2 is only permitted for model 'glm53' (not {effective_canon!r})")
        if final_drafting not in ("", "auto", "off", "lookup"):
            raise ValueError(
                f"--draft dflash2 is incompatible with --drafting {final_drafting!r} (allowed: auto, off, lookup)"
            )


def _strip_context_flags(args: Sequence[str]) -> List[str]:
    """Remove all ``--ctx`` / ``--max-context`` / ``--context`` flags from extra args so resolved context wins ONCE (A25)."""
    tokens = [str(a) for a in args]
    out: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _CTX_FLAGS:
            i += 2 if (i + 1 < len(tokens)) else 1
            continue
        if any(tok.startswith(f + "=") for f in _CTX_FLAGS):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _extract_last_context_from_args(args: Sequence[str]) -> Optional[int]:
    """Extract the last integer context flag value from saved extra args, if any (A25)."""
    tokens = [str(a) for a in args]
    found: Optional[int] = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        raw_val: Optional[str] = None
        if tok in _CTX_FLAGS and i + 1 < len(tokens):
            raw_val = tokens[i + 1]
            i += 2
        else:
            for flg in _CTX_FLAGS:
                if tok.startswith(flg + "="):
                    raw_val = tok.split("=", 1)[1]
                    break
            i += 1
        if raw_val is not None:
            raw_s = raw_val.strip()
            if _STRICT_ASCII_DECIMAL_RE.fullmatch(raw_s):
                v = int(raw_s, 10)
                if 16 <= v <= _INT32_MAX:
                    found = v
    return found


def build_engine_command(
    core_binary: Path,
    options: Mapping[str, Any],
    *,
    extra_engine_args: Sequence[str] = (),
    require_existing_companions: bool = False,
) -> List[str]:
    """Build the ``maya-core --serve ...`` subprocess argv emitting ONLY options accepted by ``maya-core/q4_main.cpp`` (A24 / A25)."""
    cmd: List[str] = [str(core_binary), "--serve"]
    model_path = options.get("model_path")
    if model_path:
        cmd.extend(["--model", str(model_path)])
    backend = options.get("backend")
    if backend and str(backend).strip().lower() != "auto":
        cmd.extend(["--backend", _canonicalize_native_backend_token(str(backend))])
    ctx_max = options.get("ctx_max")
    if ctx_max is not None:
        validate_engine_flag_value("ctx_max", ctx_max)
        cmd.extend(["--max-context", str(int(ctx_max))])
    kv = options.get("kv")
    if kv is not None:
        kv_norm = str(kv).strip().lower()
        if kv_norm and kv_norm != "auto":
            if kv_norm not in config_store.NATIVE_SERVE_KV_VALUES:
                raise ValueError(f"unsupported --kv value {kv!r}")
            cmd.extend(["--kv", kv_norm])
    gpus_str = _format_gpus_option(options.get("gpus"))
    if gpus_str:
        validate_engine_flag_value("gpus", gpus_str)
        cmd.extend(["--gpus", gpus_str])
    cpu_threads = options.get("cpu_threads")
    if cpu_threads is not None:
        validate_engine_flag_value("cpu_threads", cpu_threads)
        cmd.extend(["--cpu-threads", str(int(cpu_threads))])
    prefill_chunk = options.get("prefill_chunk")
    if prefill_chunk is not None:
        if isinstance(prefill_chunk, str) and prefill_chunk.strip().lower() == "auto":
            # A24: q4_main.cpp accepts 'auto' ONLY on --prefill, NEVER on --prefill-chunk!
            cmd.extend(["--prefill", "auto"])
        else:
            validate_engine_flag_value("prefill_chunk", prefill_chunk)
            cmd.extend(["--prefill-chunk", str(int(prefill_chunk))])
    parallel = options.get("parallel")
    if parallel is not None:
        validate_engine_flag_value("parallel", parallel)
        if int(parallel) > 1:
            cmd.extend(["--parallel", str(int(parallel))])
    drafting = options.get("drafting")
    if drafting:
        cmd.extend(["--drafting", str(drafting)])
    draft = options.get("draft")
    if draft:
        draft_low = str(draft).strip().lower()
        opt_model_canon = registry.normalize_model_key(str(options.get("model") or options.get("model_id") or ""))
        if draft_low == "dflash2" and opt_model_canon and opt_model_canon != "glm53":
            raise ValueError(f"--draft dflash2 is only permitted for model 'glm53' (not {opt_model_canon!r})")
        cmd.extend(["--draft", draft_low])
    draft_model = options.get("draft_model")
    if draft_model:
        cmd.extend(["--draft-model", str(draft_model)])
    dspark = options.get("dspark")
    if dspark is not None and str(dspark).strip() != "":
        cmd.extend(["--dspark", str(dspark).strip()])
    dfly2 = options.get("dfly2")
    if dfly2 is not None and str(dfly2).strip() != "":
        cmd.extend(["--dfly2", str(dfly2).strip()])
    mtp_opt = options.get("mtp")
    if mtp_opt is not None and str(mtp_opt).strip() != "":
        mtp_s = str(mtp_opt).strip()
        if mtp_s.lower() not in _DRAFTER_MODE_ONLY_TOKENS:
            cmd.extend(["--mtp", mtp_s])
    layer_split = options.get("layer_split")
    if layer_split:
        validate_engine_flag_value("layer_split", layer_split)
        cmd.extend(["--layer-split", str(layer_split)])
    # A24: Emit ONLY options supported by maya-core/q4_main.cpp (never --tp, --dspark-conf, --cache-gb).
    kv_stream_val = options.get("kv_streaming")
    if kv_stream_val is not None and str(kv_stream_val).strip() != "":
        validate_engine_flag_value("kv_streaming", kv_stream_val)
        cmd.extend(["--kv-streaming", str(kv_stream_val).strip().lower()])
    opt_model_canon = registry.normalize_model_key(str(options.get("model") or options.get("model_id") or ""))
    if not opt_model_canon and model_path:
        opt_model_canon = _infer_model_family_from_path(str(model_path))
    ple_opt_str = str(options.get("ple") or "").strip()
    engram_opt_str = str(options.get("engram_table") or "").strip()
    if ple_opt_str:
        cmd.extend(["--ple", ple_opt_str])
    if engram_opt_str:
        # P1-12: NEVER map engram_table to Qwen4-only --ple for non-Qwen4 models (q4_main.cpp:2688-2707 rejects it),
        # and never silently discard one when both ple and engram_table are specified with different paths on qwen4moe!
        if opt_model_canon != "qwen4moe":
            raise ValueError(
                f"explicit external Engram override is not supported natively for model "
                f"{opt_model_canon or 'non-qwen4moe'!r} (--ple is only supported for 'qwen4moe')"
            )
        if ple_opt_str:
            if not _same_companion_path(ple_opt_str, engram_opt_str):
                raise ValueError(
                    "conflicting 'ple' and 'engram_table' settings on 'qwen4moe' cannot both be applied"
                )
        else:
            extra_ple_vals: List[str] = []
            _ex_toks = [str(t) for t in extra_engine_args]
            _ei = 0
            while _ei < len(_ex_toks):
                if _ex_toks[_ei] == "--ple" and _ei + 1 < len(_ex_toks):
                    extra_ple_vals.append(_ex_toks[_ei + 1].strip())
                    _ei += 2
                    continue
                if _ex_toks[_ei].startswith("--ple="):
                    extra_ple_vals.append(_ex_toks[_ei].split("=", 1)[1].strip())
                _ei += 1
            if extra_ple_vals:
                if any(not _same_companion_path(v, engram_opt_str) for v in extra_ple_vals):
                    raise ValueError(
                        "conflicting '--ple' and 'engram_table' settings on 'qwen4moe' cannot both be applied"
                    )
            else:
                cmd.extend(["--ple", engram_opt_str])
    for opt_key, cli_flag in (
        ("quant", "--quant"),
        ("kv_resident", "--kv-resident"),
        ("expert_cache", "--expert-cache"),
        ("spec_min_p", "--spec-min-p"),
        ("vision", "--vision"),
        ("mmproj", "--mmproj"),
        ("mtp_mode", "--mtp-mode"),
        ("ablate_layer", "--ablate-layer"),
        ("ablate_scale", "--ablate-scale"),
        ("reserve_gb", "--reserve-gb"),
        ("vram_reserve_mib", "--vram-reserve-mib"),
        ("ram_gb", "--ram-gb"),
        ("config", "--config"),
    ):
        if opt_key == "config" and options.get("_config_has_mcp"):
            # 1A: Never pass a mixed config containing MCP sections/secrets into maya-core argv!
            continue
        val = options.get(opt_key)
        if val is not None and str(val) != "":
            if opt_key in ("ablate_layer", "kv_resident", "expert_cache", "ablate_scale", "spec_min_p", "vram_reserve_mib"):
                validate_engine_flag_value(opt_key, val, require_nonempty=True)
            cmd.extend([cli_flag, str(val)])
    # q4_main.cpp: --ablate takes a file path (NOT on/off toggle); --ablate-default takes ONLY on|off.
    ablate_val = options.get("ablate")
    if isinstance(ablate_val, str) and ablate_val.strip() and ablate_val.strip().lower() not in ("on", "off", "auto", "true", "false"):
        cmd.extend(["--ablate", ablate_val.strip()])
    ablate_def = options.get("ablate_default")
    if ablate_def is not None:
        ad_str = ("on" if ablate_def else "off") if isinstance(ablate_def, bool) else str(ablate_def).strip().lower()
        if ad_str in ("on", "off"):
            cmd.extend(["--ablate-default", ad_str])
    # A25 + P0-3: Strip duplicate/conflicting --ctx / --max-context / --context flags whenever ctx_max is set,
    # and strip conflicting --gpus flags whenever structured gpus or CPU backend is set so one effective list wins!
    clean_extra = _strip_context_flags(extra_engine_args) if ctx_max is not None else [str(a) for a in extra_engine_args]
    if gpus_str or (backend and str(backend).strip().lower() == "cpu"):
        clean_extra = _strip_gpu_flags(clean_extra)
    clean_extra = _canonicalize_extra_engine_args(clean_extra)
    cmd.extend(clean_extra)
    # A24 / P1-12: Revalidate ALL bounds, draft pairs, and model constraints on the FINAL assembled token list
    # BEFORE canonicalizing any accepted Qwen4 raw --engram-table override into native --ple!
    validate_assembled_engine_args(
        cmd,
        model_id=str(options.get("model") or options.get("model_id") or ""),
        require_existing_companions=require_existing_companions,
    )
    eff_cmd_canon = opt_model_canon
    if not eff_cmd_canon:
        for _ci in range(1, len(cmd) - 1):
            if cmd[_ci] == "--model":
                eff_cmd_canon = _infer_model_family_from_path(cmd[_ci + 1])
                if eff_cmd_canon:
                    break
    if eff_cmd_canon == "qwen4moe" and "--engram-table" in cmd[1:]:
        has_ple_flag = "--ple" in cmd[1:]
        rewritten: List[str] = [cmd[0]]
        ci = 1
        while ci < len(cmd):
            if cmd[ci] == "--engram-table" and ci + 1 < len(cmd):
                eng_val = cmd[ci + 1]
                if not has_ple_flag:
                    rewritten.extend(["--ple", eng_val])
                    has_ple_flag = True
                ci += 2
                continue
            rewritten.append(cmd[ci])
            ci += 1
        cmd = rewritten
        validate_assembled_engine_args(
            cmd,
            model_id=str(options.get("model") or options.get("model_id") or ""),
            require_existing_companions=require_existing_companions,
        )
    return cmd


def select_effective_saved_args(cfg_doc: Mapping[str, Any]) -> List[str]:
    """Return the SINGLE effective saved CLI argument list using exact launch precedence (P1-1 / R3-11).

    Precedence order: ``args`` > ``extra_args`` > ``settings.args`` > ``settings.extra_args``
    (first non-empty list wins, preserving exact token order and repeated values).
    """
    settings_map = cfg_doc.get("settings") if isinstance(cfg_doc.get("settings"), Mapping) else {}
    for candidate_list in (
        cfg_doc.get("args"),
        cfg_doc.get("extra_args"),
        settings_map.get("args"),
        settings_map.get("extra_args"),
    ):
        if isinstance(candidate_list, list) and len(candidate_list) > 0:
            return [str(item) for item in candidate_list if str(item) != ""]
    return []


def resolve_web_auth_config(cfg_doc: Optional[Mapping[str, Any]], env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Resolve the web auth options from ``server.auth`` (and optional MAYA_OIDC_*/MAYA_TRUSTED_NETWORKS env)."""
    env_map = os.environ if env is None else env
    srv = cfg_doc.get("server") if isinstance(cfg_doc, Mapping) else None
    auth = srv.get("auth") if isinstance(srv, Mapping) else None
    oidc = auth.get("oidc") if isinstance(auth, Mapping) else None
    oidc = oidc if isinstance(oidc, Mapping) else {}
    auth = auth if isinstance(auth, Mapping) else {}

    def env_text(name: str) -> str:
        return str(env_map.get(name) or "").strip()

    def text(key: str, env_name: str) -> str:
        return env_text(env_name) or str(oidc.get(key) or "").strip()

    def str_list(raw: Any) -> List[str]:
        if isinstance(raw, str):
            parts = raw.replace(",", " ").split()
            return [p.strip() for p in parts if p.strip()]
        if isinstance(raw, (list, tuple)):
            return [str(x).strip() for x in raw if str(x).strip()]
        return []

    scopes = str_list(env_text("MAYA_OIDC_SCOPES")) or str_list(oidc.get("scopes")) or ["openid", "profile", "email"]
    control_values = str_list(env_text("MAYA_OIDC_CONTROL_VALUES")) or str_list(oidc.get("control_values"))
    trusted_networks = str_list(env_text("MAYA_TRUSTED_NETWORKS")) or str_list(auth.get("trusted_networks"))
    return {
        "oidc_issuer": text("issuer", "MAYA_OIDC_ISSUER") or None,
        "oidc_client_id": text("client_id", "MAYA_OIDC_CLIENT_ID") or None,
        "oidc_client_secret": text("client_secret", "MAYA_OIDC_CLIENT_SECRET") or None,
        "oidc_provider_name": text("provider_name", "MAYA_OIDC_PROVIDER_NAME") or "SSO",
        "oidc_scopes": tuple(scopes),
        "oidc_control_claim": text("control_claim", "MAYA_OIDC_CONTROL_CLAIM") or None,
        "oidc_control_values": tuple(control_values),
        "oidc_redirect_uri": text("redirect_uri", "MAYA_OIDC_REDIRECT_URI") or None,
        "oidc_token_auth_method": text("token_endpoint_auth_method", "MAYA_OIDC_TOKEN_AUTH_METHOD") or None,
        "trusted_networks": tuple(trusted_networks),
    }


def _merge_saved_config_into_opts(opts: Dict[str, Any], cfg_doc: Mapping[str, Any]) -> List[str]:
    """Merge a saved model config uniformly for plan & serve, preserving exact token order & repeated values (P1-02 / R3-11)."""
    if not opts.get("model_path") and cfg_doc.get("model_path"):
        opts["model_path"] = cfg_doc["model_path"]
    if not opts.get("model") and cfg_doc.get("model_id"):
        opts["model"] = cfg_doc["model_id"]
    for top_key in ("backend", "gpus", "quant", "ctx_max", "kv", "parallel", "drafting", "draft", "draft_model", "dspark", "dfly2", "mtp"):
        if opts.get(top_key) is None and cfg_doc.get(top_key) is not None:
            opts[top_key] = cfg_doc[top_key]
    for sk, sv in (cfg_doc.get("settings") or {}).items():
        if sv is not None:
            opts.setdefault(sk, sv)
    srv_cfg = cfg_doc.get("server")
    if isinstance(srv_cfg, Mapping):
        for opt_key in ("api_key", "host", "port", "control_api_key"):
            if opts.get(opt_key) in (None, "") and srv_cfg.get(opt_key) not in (None, ""):
                opts[opt_key] = srv_cfg[opt_key]
    # Merge saved environment (top-level + settings.env) without dropping CLI overrides.
    merged_env: Dict[str, str] = {}
    for env_src in (cfg_doc.get("env"), (cfg_doc.get("settings") or {}).get("env") if isinstance(cfg_doc.get("settings"), Mapping) else None, opts.get("env")):
        if isinstance(env_src, Mapping):
            for k, v in env_src.items():
                if v is not None:
                    merged_env[str(k)] = str(v)
    if merged_env:
        opts["env"] = merged_env
    chosen_args = select_effective_saved_args(cfg_doc)
    for tok in chosen_args:
        _reject_app_only_engine_arg(tok)
    return chosen_args


def build_launch_spec_for_runtime_spec(
    base_spec: LaunchSpec,
    target_spec: Any,
    *,
    base_env: Optional[Mapping[str, str]] = None,
    require_existing_companions: bool = False,
) -> LaunchSpec:
    """Build an independent validated ``LaunchSpec`` for a switch target without leaking prior model overrides (P1-01/P1-02)."""
    target_opts: Dict[str, Any] = {
        "model": str(getattr(target_spec, "model_id", "") or base_spec.model_id),
        "model_path": str(getattr(target_spec, "model_path", "") or ""),
    }
    target_extra: List[str] = []
    cfg_payload = getattr(target_spec, "config", None)
    if isinstance(cfg_payload, Mapping):
        target_extra = _merge_saved_config_into_opts(target_opts, cfg_payload)
    # Merge explicit env from target_spec on top of target config env (never inheriting prior model's private env!).
    target_env: Dict[str, str] = dict(base_env) if base_env is not None else {}
    if isinstance(target_opts.get("env"), Mapping):
        for k, v in target_opts["env"].items():
            target_env[str(k)] = str(v)
    spec_env = getattr(target_spec, "env", None)
    if isinstance(spec_env, Mapping):
        for k, v in spec_env.items():
            target_env[str(k)] = str(v)
    target_opts["env"] = target_env

    explicit_cmd = getattr(target_spec, "command", None)
    if explicit_cmd and len(explicit_cmd) > 0:
        cmd_tuple = tuple(str(x) for x in explicit_cmd)
        for tok in cmd_tuple[1:]:
            _reject_app_only_engine_arg(tok)
        return LaunchSpec(
            core_path=base_spec.core_path,
            model_id=str(target_opts["model"]),
            model_path=str(target_opts["model_path"]),
            command=cmd_tuple,
            env=tuple(sorted(target_env.items())),
            parallel=max(1, int(target_opts.get("parallel", base_spec.parallel) or base_spec.parallel)),
            ready_timeout=base_spec.ready_timeout,
            auto_restart=base_spec.auto_restart,
            max_restarts=base_spec.max_restarts,
            dialect=None,
            tokenizer_path=None,
        )
    return build_launch_spec(
        base_spec.core_path,
        target_opts,
        extra_engine_args=target_extra,
        base_env=target_env,
        parallel=max(1, int(target_opts.get("parallel", base_spec.parallel) or base_spec.parallel)),
        ready_timeout=base_spec.ready_timeout,
        auto_restart=base_spec.auto_restart,
        max_restarts=base_spec.max_restarts,
        dialect=None,
        tokenizer_path=None,
        require_existing_companions=require_existing_companions,
    )


def _verify_production_selection(
    *,
    opts: Mapping[str, Any],
    data_dir: Path,
    model_path: Optional[UnionPath],
    production: bool = True,
) -> Optional[str]:
    """Common pre-execution verification returning canonical validated family (A13 / P0-01 / P0-03)."""
    model_id = opts.get("model") if isinstance(opts.get("model"), str) else None
    validated_family: Optional[str] = None
    if model_path:
        mp = Path(str(model_path))
        hdr_meta: Optional[Dict[str, Any]] = None
        has_concrete_file = False
        if mp.exists():
            # A13: Classify ALL concrete model files/dirs via ONE unified bounded inspection path!
            fmt, hdr_meta = registry.inspect_model_file_identity(mp)
            if fmt == "unsupported":
                raise registry.RegistryError(
                    f"unsupported local model format for {mp.name!r} (expected GGUF, FITQ, or safetensors)"
                )
            has_concrete_file = True
        validated_family = registry.validate_model_variant(
            model_id=model_id,
            metadata=hdr_meta,
            file_path=mp,
            require_positive_evidence=(has_concrete_file or bool(hdr_meta)),
        )
    elif model_id:
        validated_family = registry.validate_model_variant(model_id=model_id)

    eff_family = validated_family or (registry.normalize_model_key(model_id) if model_id else None)
    backend = str(opts.get("backend") or "").strip().lower()
    if backend == "sycl":
        sel_gpus = runtime_parity.parse_gpu_index_list(opts.get("gpus"))
        if len(sel_gpus) > 1 and not runtime_parity.supports_multi_arc(eff_family):
            raise cli_aliases.CliAliasError(
                f"model {eff_family!r} runs on a single Intel Arc GPU; pick one --gpus index"
            )

    if production:
        mgr = install.InstallManager(data_dir, production=True)
        rel = mgr.get_active_release()
        if rel is not None and str(rel.get("release_key") or "").strip():
            info = mgr.verify_active_release(probe_binary=False)
            active_available = set(
                install.release_index.available_model_families(
                    info.get("modules"),
                    info.get("builtin_models"),
                )
            )
            active_packs = set(info.get("packs", ()))
            # Always enforce unified available-family capability (external_modules | verified_builtin_models, P0-01 / M1).
            if eff_family and eff_family in registry.IN_SCOPE_MODEL_IDS and eff_family not in active_available:
                raise install.InstallError(
                    f"model family {eff_family!r} is not available in active release {info['version']!r} "
                    f"(mode={info.get('core_build_mode', 'modular')}, available={sorted(active_available)})"
                )
            if backend and backend not in ("", "auto", "cpu"):
                if backend not in active_packs and not any(p.startswith(backend) for p in active_packs):
                    raise install.InstallError(
                        f"requested backend {backend!r} is not installed in active release packs ({sorted(active_packs)})"
                    )
    return validated_family


def _resolve_effective_context(
    explicit_cli_ctx: Optional[int],
    saved_override_ctx: Optional[int],
    config_ctx: Optional[int],
) -> Optional[int]:
    """ONE authoritative context precedence across initial start, switch, and rollback (A25):
    explicit CLI --max-context > saved server_settings.json context > model config ctx_max.
    """
    if explicit_cli_ctx is not None and int(explicit_cli_ctx) >= 16:
        return int(explicit_cli_ctx)
    if saved_override_ctx is not None and int(saved_override_ctx) >= 16:
        return int(saved_override_ctx)
    if config_ctx is not None and int(config_ctx) >= 16:
        return int(config_ctx)
    return None


def _apply_context_to_command(command: Sequence[str], eff_ctx: int) -> Tuple[str, ...]:
    """Update or insert ``--max-context <eff_ctx>`` on an existing command tuple without discarding other flags (A25)."""
    tokens = [str(x) for x in command]
    out: List[str] = []
    replaced = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("--max-context", "--ctx", "--context") and i + 1 < len(tokens):
            if not replaced:
                out.extend(["--max-context", str(int(eff_ctx))])
                replaced = True
            i += 2
            continue
        if tok.startswith("--max-context=") or tok.startswith("--ctx=") or tok.startswith("--context="):
            if not replaced:
                out.extend(["--max-context", str(int(eff_ctx))])
                replaced = True
            i += 1
            continue
        out.append(tok)
        i += 1
    if not replaced:
        out.extend(["--max-context", str(int(eff_ctx))])
    return tuple(out)


def create_unified_runtime_server(
    *,
    core_path: Path,
    opts: Mapping[str, Any],
    paths: maya_paths.MayaPaths,
    host: str,
    port: int,
    extra_engine_args: Sequence[str] = (),
    base_env: Optional[Mapping[str, str]] = None,
    parallel: int = 1,
    ready_timeout: float = 600.0,
    auto_restart: bool = True,
    max_restarts: int = 3,
    explicit_dialect: Optional[str] = None,
    tokenizer_path: Optional[UnionPath] = None,
    lazy_load: bool = False,
    enable_loop_guard: bool = True,
    enable_web_ui: bool = True,
    web_dir: Optional[UnionPath] = None,
    api_key: Optional[str] = None,
    control_api_key: Optional[str] = None,
    oidc_issuer: Optional[str] = None,
    oidc_client_id: Optional[str] = None,
    oidc_client_secret: Optional[str] = None,
    oidc_provider_name: str = "SSO",
    oidc_scopes: tuple[str, ...] = ("openid", "profile", "email"),
    oidc_control_claim: Optional[str] = None,
    oidc_control_values: tuple[str, ...] = (),
    oidc_redirect_uri: Optional[str] = None,
    oidc_token_auth_method: Optional[str] = None,
    trusted_networks: tuple[str, ...] = (),
    instance_token: Optional[str] = None,
    release_key: str = "",
    maya_version: Optional[str] = None,
    active_config_file: Optional[str] = None,
    active_config_doc: Optional[Mapping[str, Any]] = None,
    repo_root: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    production: bool = True,
    explicit_ctx_override: bool = False,
    explicit_cli_context: Optional[int] = None,
    mcp_config: Optional[config_store.MCPConfig] = None,
    require_existing_companions: Optional[bool] = None,
    terminal: Optional[Any] = None,
) -> Tuple[Any, serve.EngineProcess, Optional[Any], LaunchSpec]:
    """ONE shared runtime factory used by BOTH ``launch.py`` and ``cli.py serve`` (A10/A18/A25/P0-08/P1-01).

    Validates model variant, applies ONE unified context precedence across initial
    start, switch, and rollback (explicit CLI > server_settings.json > model config),
    starts eager engine FIRST so tokenizer gets real EOS IDs, and passes ONLY the
    target engine's actual INFO to tokenizer loaders.
    """
    reg, _ = _load_registry_safe(repo_root)
    eff_maya_version = str(maya_version).strip() if (maya_version is not None and str(maya_version).strip()) else _current_app_version()
    eff_opts: Dict[str, Any] = dict(opts)
    # A25: Resolve and preserve the ACTUAL explicit CLI context integer (not just a boolean!)
    # so explicit=8192 > saved=4096 > config=2048 holds identically across initial start, switch, and rollback!
    eff_explicit_cli_ctx: Optional[int] = (
        int(explicit_cli_context)
        if explicit_cli_context is not None
        else (
            int(eff_opts["ctx_max"])
            if (explicit_ctx_override and eff_opts.get("ctx_max") is not None)
            else None
        )
    )
    _persisted_ctx: Optional[int] = None
    _srv_settings = paths.settings_file.with_name("server_settings.json")
    if _srv_settings.is_file() and not _srv_settings.is_symlink():
        try:
            _sdoc = install.crypto.strict_json_loads(_srv_settings.read_bytes())
            if isinstance(_sdoc, Mapping) and isinstance(_sdoc.get("context"), int) and _sdoc["context"] >= 16:
                _persisted_ctx = int(_sdoc["context"])
        except Exception:
            pass
    cfg_ctx_initial: Optional[int] = None
    if isinstance(eff_opts.get("ctx_max"), int):
        cfg_ctx_initial = int(eff_opts["ctx_max"])
    elif isinstance(active_config_doc, Mapping):
        _cs_map = active_config_doc.get("settings") if isinstance(active_config_doc.get("settings"), Mapping) else {}
        if isinstance(_cs_map.get("ctx_max"), int):
            cfg_ctx_initial = int(_cs_map["ctx_max"])
    if cfg_ctx_initial is None and extra_engine_args:
        cfg_ctx_initial = _extract_last_context_from_args(extra_engine_args)
    resolved_initial_ctx = _resolve_effective_context(eff_explicit_cli_ctx, _persisted_ctx, cfg_ctx_initial)
    if resolved_initial_ctx is not None:
        eff_opts["ctx_max"] = resolved_initial_ctx
    eff_extra_args = _strip_context_flags(extra_engine_args) if resolved_initial_ctx is not None else list(extra_engine_args)
    eff_active_cfg_doc: Dict[str, Any] = dict(active_config_doc) if isinstance(active_config_doc, Mapping) else {}
    if resolved_initial_ctx is not None and eff_active_cfg_doc:
        eff_s = dict(eff_active_cfg_doc.get("settings") or {}) if isinstance(eff_active_cfg_doc.get("settings"), Mapping) else {}
        eff_s["ctx_max"] = int(resolved_initial_ctx)
        eff_active_cfg_doc["settings"] = eff_s
    model_path = str(eff_opts.get("model_path") or "")
    has_model = bool(model_path)
    validated_family: Optional[str] = None
    if has_model:
        validated_family = _verify_production_selection(
            opts=eff_opts,
            data_dir=paths.data_dir,
            model_path=model_path,
            production=production,
        )
        # Retain canonical validated family instead of an arbitrary filename stem (P0-08 / P1-01).
        if validated_family and not eff_opts.get("model"):
            eff_opts["model"] = validated_family

    eff_require_existing_companions = (
        bool(active_config_file or active_config_doc)
        if require_existing_companions is None
        else bool(require_existing_companions)
    )
    base_launch_spec = build_launch_spec(
        core_path,
        eff_opts,
        extra_engine_args=eff_extra_args,
        base_env=base_env,
        parallel=max(1, int(parallel)),
        ready_timeout=float(ready_timeout),
        auto_restart=bool(auto_restart),
        max_restarts=max(0, int(max_restarts)),
        dialect=explicit_dialect,
        tokenizer_path=str(tokenizer_path) if tokenizer_path is not None else None,
        require_existing_companions=eff_require_existing_companions,
    )
    engine = create_engine_from_launch_spec(base_launch_spec)
    if terminal is not None:
        terminal.watch_engine(engine)
    hs = None
    tokenizer: Any = None
    dialect: Any = None
    renderer: Any = None
    initial_eos_ids: List[int] = []

    try:
        if has_model and not lazy_load:
            hs = engine.start()

        eos_ids = _parse_eos_from_info(engine.info) if hs is not None else []
        initial_eos_ids = list(eos_ids)
        if has_model:
            tokenizer = _load_tokenizer_for_model(
                model_path,
                tokenizer_path=tokenizer_path,
                eos_ids=eos_ids,
                env=env,
            )
            dialect = _resolve_dialect_for_serve(
                explicit_dialect=explicit_dialect,
                model_id=base_launch_spec.model_id if eff_opts.get("model") else None,
                engine_info=engine.info if hs is not None else {},
                reg=reg,
                tokenizer=tokenizer,
                model_path=model_path,
                env=env,
            )
            renderer = _build_template_renderer(dialect)

        paths.managed_configs_dir.mkdir(parents=True, exist_ok=True)
        initial_spec = serve.ModelRuntimeSpec(
            model_id=base_launch_spec.model_id,
            model_path=base_launch_spec.model_path,
            config_file=active_config_file or "",
            command=base_launch_spec.command,
            env=dict(base_launch_spec.env),
            max_context=int(eff_opts.get("ctx_max", 0) or 0),
            config=eff_active_cfg_doc,
        )
        resolved_auth = resolve_web_auth_config(eff_active_cfg_doc, env)
        if oidc_issuer:
            resolved_auth["oidc_issuer"] = oidc_issuer
        if oidc_client_id:
            resolved_auth["oidc_client_id"] = oidc_client_id
        if oidc_client_secret:
            resolved_auth["oidc_client_secret"] = oidc_client_secret
        if oidc_provider_name and oidc_provider_name != "SSO":
            resolved_auth["oidc_provider_name"] = oidc_provider_name
        if oidc_scopes and tuple(oidc_scopes) != ("openid", "profile", "email"):
            resolved_auth["oidc_scopes"] = tuple(oidc_scopes)
        if oidc_control_claim:
            resolved_auth["oidc_control_claim"] = oidc_control_claim
        if oidc_control_values:
            resolved_auth["oidc_control_values"] = tuple(oidc_control_values)
        if oidc_redirect_uri:
            resolved_auth["oidc_redirect_uri"] = oidc_redirect_uri
        if oidc_token_auth_method:
            resolved_auth["oidc_token_auth_method"] = oidc_token_auth_method
        if trusted_networks:
            resolved_auth["trusted_networks"] = tuple(trusted_networks)
        if not control_api_key:
            srv_cfg = eff_active_cfg_doc.get("server") if isinstance(eff_active_cfg_doc, Mapping) else None
            if isinstance(srv_cfg, Mapping) and srv_cfg.get("control_api_key"):
                control_api_key = str(srv_cfg.get("control_api_key")).strip() or None
            if not control_api_key:
                active_env = os.environ if env is None else env
                control_api_key = str(active_env.get("MAYA_CONTROL_API_KEY") or "").strip() or None
        http_srv = serve.create_server(
            engine,
            host=host,
            port=port,
            model_id=base_launch_spec.model_id,
            tokenizer=tokenizer,
            enable_loop_guard=enable_loop_guard,
            template_renderer=renderer,
            dialect=dialect,
            web_dir=web_dir,
            enable_web_ui=enable_web_ui,
            api_key=api_key,
            control_api_key=control_api_key,
            oidc_issuer=resolved_auth["oidc_issuer"],
            oidc_client_id=resolved_auth["oidc_client_id"],
            oidc_client_secret=resolved_auth["oidc_client_secret"],
            oidc_provider_name=resolved_auth["oidc_provider_name"],
            oidc_scopes=tuple(resolved_auth["oidc_scopes"]),
            oidc_control_claim=resolved_auth["oidc_control_claim"],
            oidc_control_values=tuple(resolved_auth["oidc_control_values"]),
            oidc_redirect_uri=resolved_auth["oidc_redirect_uri"],
            oidc_token_auth_method=resolved_auth["oidc_token_auth_method"],
            trusted_networks=tuple(resolved_auth["trusted_networks"]),
            configs_dir=paths.managed_configs_dir,
            settings_file=paths.settings_file,
            models_dir=paths.models_dir,
            library_file=paths.library_file,
            data_dir=paths.data_dir,
            lazy_load=bool(lazy_load or not has_model),
            instance_token=instance_token,
            release_key=release_key,
            maya_version=eff_maya_version,
            require_control_session=True,
            active_config_file=active_config_file,
            initial_spec=initial_spec,
            explicit_cli_context=eff_explicit_cli_ctx,
            production=production,
            mcp_config=mcp_config,
        )

        def _unified_engine_factory(spec: serve.ModelRuntimeSpec) -> serve.EngineProcess:
            if spec.model_path:
                _verify_production_selection(
                    opts={"model": spec.model_id, "backend": (spec.config.get("backend") if isinstance(spec.config, Mapping) else None)},
                    data_dir=paths.data_dir,
                    model_path=spec.model_path,
                    production=production,
                )
            # A25: Apply ONE unified context resolver (explicit CLI > saved override > config ctx_max/args)
            # across BOTH switch AND rollback, deduplicating any saved --ctx/--max-context flags!
            scfg = dict(spec.config) if isinstance(spec.config, Mapping) else {}
            sset = dict(scfg.get("settings") or {}) if isinstance(scfg.get("settings"), Mapping) else {}
            target_cfg_ctx: Optional[int] = None
            if isinstance(sset.get("ctx_max"), int):
                target_cfg_ctx = int(sset["ctx_max"])
            elif int(spec.max_context or 0) >= 16:
                target_cfg_ctx = int(spec.max_context)
            else:
                for raw_arg_list in (scfg.get("args"), scfg.get("extra_args"), sset.get("args"), sset.get("extra_args")):
                    if isinstance(raw_arg_list, list) and raw_arg_list:
                        target_cfg_ctx = _extract_last_context_from_args(raw_arg_list)
                        if target_cfg_ctx is not None:
                            break
            eff_ctx = _resolve_effective_context(
                eff_explicit_cli_ctx,
                http_srv._context_override,
                target_cfg_ctx,
            )
            eff_spec = spec
            if eff_ctx is not None:
                sset["ctx_max"] = int(eff_ctx)
                scfg["settings"] = sset
                for arg_k in ("args", "extra_args"):
                    if isinstance(scfg.get(arg_k), list):
                        scfg[arg_k] = _strip_context_flags(scfg[arg_k])
                    if isinstance(sset.get(arg_k), list):
                        sset[arg_k] = _strip_context_flags(sset[arg_k])
                updated_cmd = _apply_context_to_command(spec.command, eff_ctx) if spec.command else ()
                eff_spec = serve.ModelRuntimeSpec(
                    model_id=spec.model_id,
                    model_path=spec.model_path,
                    config_file=spec.config_file,
                    command=updated_cmd,
                    env=spec.env,
                    max_context=int(eff_ctx),
                    images=spec.images,
                    expected_arch=spec.expected_arch,
                    config=scfg,
                )
            target_launch = build_launch_spec_for_runtime_spec(
                base_launch_spec,
                eff_spec,
                base_env=base_env,
            )
            return create_engine_from_launch_spec(
                target_launch,
                on_stderr_line=(terminal.live_line if terminal is not None
                                else http_srv.supervisor.update_progress_from_log),
            )

        def _unified_tokenizer_loader(spec: serve.ModelRuntimeSpec, _hs: Any) -> Tuple[Any, Any]:
            target_mp = spec.model_path or base_launch_spec.model_path
            # A10: Read ONLY the NEW target engine's INFO from _hs.info (NEVER http_srv.engine.info,
            # which still holds the PREVIOUS engine during switch!).
            hs_info: Dict[str, Any] = {}
            if _hs is not None and hasattr(_hs, "info") and isinstance(_hs.info, Mapping):
                hs_info.update(_hs.info)
            is_initial = (
                spec.model_path == base_launch_spec.model_path
                and spec.model_id == base_launch_spec.model_id
                and spec.config_file == initial_spec.config_file
            )
            eff_tok_path = base_launch_spec.tokenizer_path if is_initial else None
            eff_dialect_name = base_launch_spec.dialect if is_initial else None
            parsed_eos = _parse_eos_from_info(hs_info) or (initial_eos_ids if is_initial else [])
            new_tok = _load_tokenizer_for_model(
                target_mp,
                tokenizer_path=eff_tok_path,
                eos_ids=parsed_eos,
                env=env,
            )
            new_dialect = _resolve_dialect_for_serve(
                explicit_dialect=eff_dialect_name,
                model_id=spec.model_id,
                engine_info=hs_info,
                reg=reg,
                tokenizer=new_tok,
                model_path=target_mp,
                env=env,
            )
            return new_tok, new_dialect

        if hasattr(http_srv, "supervisor") and http_srv.supervisor is not None:
            if terminal is not None:
                terminal.monitor = http_srv.supervisor.update_progress_from_log
            http_srv.supervisor.set_engine_factory(_unified_engine_factory)
            http_srv.supervisor.set_tokenizer_loader(_unified_tokenizer_loader)
        return http_srv, engine, hs, base_launch_spec
    except BaseException:
        try:
            engine.close()
        except Exception:
            pass
        raise


def build_plan(
    argv: Sequence[str],
    *,
    repo_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    paths: Optional[maya_paths.MayaPaths] = None,
    core_bin: Optional[UnionPath] = None,
    allow_dev_binary: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Compute a dry-run execution plan from the SAME validated ``LaunchSpec`` used by serve (P1-02 / 1A)."""
    root = repo_root or default_repo_root()
    filtered_argv = [t for t in argv if t != "--plan"]
    mcp_cfg_path, filtered_argv = extract_mcp_config_arg(filtered_argv)
    gopts_plan, _ = _strip_global_options(filtered_argv)
    eff_data_dir = data_dir if data_dir is not None else (
        Path(gopts_plan["data_dir"]) if gopts_plan.get("data_dir") else None
    )
    resolved_paths = paths if paths is not None else (
        maya_paths.resolve_paths(data_dir=eff_data_dir, env=env) if eff_data_dir is not None else maya_paths.resolve_paths(env=env)
    )
    d_dir = resolved_paths.data_dir
    reg, _ = _load_registry_safe(root)

    decision = detect_routing_decision(filtered_argv, reg=reg, env=env)
    if decision.target == "maya_app":
        _reject_unknown_options(decision.translation.passthrough)
    opts = dict(decision.translation.options)
    core_path = find_maya_core_binary(
        explicit=core_bin,
        repo_root=root,
        data_dir=d_dir,
        env=env,
        allow_dev_binary=allow_dev_binary,
    )

    manifest_info: Optional[Dict[str, Any]] = None
    model_id = opts.get("model")
    if reg is not None and isinstance(model_id, str) and model_id in registry.IN_SCOPE_MODEL_IDS:
        try:
            m = reg.get(model_id)
            manifest_info = {
                "id": m.id,
                "display_name": m.display_name,
                "formats": list(m.formats),
                "gguf_architecture": list(m.gguf_architectures),
            }
        except Exception:
            manifest_info = None

    base_mcp_cfg: Optional[config_store.MCPConfig] = None
    overlay_mcp_cfg: Optional[config_store.MCPConfig] = None
    cfg_extra_args: List[str] = []
    cfg_opt = opts.get("config")
    if isinstance(cfg_opt, str) and cfg_opt.strip() and Path(cfg_opt).is_file():
        base_mcp_cfg = config_store.extract_mcp_config_from_raw_config_file(cfg_opt)
        if base_mcp_cfg is not None:
            opts["_config_has_mcp"] = True
        loaded_cfg = config_store.read_config(cfg_opt, strict_scope=True)
        cfg_extra_args = _merge_saved_config_into_opts(opts, loaded_cfg.config)
    if mcp_cfg_path is not None:
        overlay_mcp_cfg = config_store.load_mcp_config_file(mcp_cfg_path, dedicated=True)
    merged_mcp_cfg = config_store.merge_mcp_configs(base_mcp_cfg, overlay_mcp_cfg)

    mp_plan = opts.get("model_path")
    if mp_plan:
        _verify_production_selection(
            opts=opts,
            data_dir=d_dir,
            model_path=mp_plan,
            production=not allow_dev_binary,
        )

    engine_cmd: List[str] = []
    engine_env: Dict[str, str] = {}
    if str(opts.get("backend") or "").lower() == "sycl":
        sel_gpus = runtime_parity.parse_gpu_index_list(opts.get("gpus"))
        if len(sel_gpus) > 1 and not runtime_parity.supports_multi_arc(opts.get("model")):
            raise cli_aliases.CliAliasError(
                f"model {opts.get('model')!r} runs on a single Intel Arc GPU; pick one --gpus index"
            )
        engine_env = runtime_parity.build_sycl_env(sel_gpus, base_env=env)
    if decision.target == "maya_app" and core_path is not None:
        filtered_passthrough: List[str] = []
        pi = 0
        pt = list(decision.translation.passthrough)
        while pi < len(pt):
            tok = pt[pi]
            if tok in ("--lazy-load", "--strict-scope", "--no-web-ui", "--no-loop-guard", "--no-auto-restart"):
                pi += 1
                continue
            if tok == "--ready-timeout":
                pi += 2
                continue
            if tok.startswith("--ready-timeout="):
                pi += 1
                continue
            filtered_passthrough.append(tok)
            pi += 1
        extra_engine = [*cfg_extra_args, *filtered_passthrough]
        spec = build_launch_spec(
            core_path,
            opts,
            extra_engine_args=extra_engine,
            base_env=engine_env or None,
            parallel=max(1, int(opts.get("parallel", 1) or 1)),
            require_existing_companions=bool(isinstance(cfg_opt, str) and cfg_opt.strip() and Path(cfg_opt).is_file()),
        )
        engine_cmd = list(spec.command)
        engine_env = dict(spec.env)

    # 1A: Never leak internal markers, MCP paths, or MCP credentials in plan options/output!
    public_opts = {k: v for k, v in opts.items() if not str(k).startswith("_") and k != "mcp_config"}
    if opts.get("_config_has_mcp"):
        public_opts.pop("config", None)
    web_dir = serve.default_web_dir()
    return {
        "schema": 1,
        "target": decision.target,
        "reason": decision.reason,
        "subcommand": decision.subcommand or "serve",
        "options": public_opts,
        "canonical_argv": list(decision.translation.canonical_argv),
        "warnings": list(decision.translation.warnings),
        "out_of_scope_models": list(decision.translation.out_of_scope_models),
        "model_manifest": manifest_info,
        "maya_core_binary": str(core_path) if core_path is not None else None,
        "engine_command": engine_cmd,
        "engine_env": engine_env,
        "mcp": {
            "enabled": bool(merged_mcp_cfg.enabled),
            "server_count": len(merged_mcp_cfg.active_servers),
        },
        "server": {
            "host": str(opts.get("host", "127.0.0.1")),
            "port": int(opts.get("port", 8080)),
            "model_id": str(opts.get("model") or "maya-core"),
            "parallel": int(opts.get("parallel", 1)),
            "web_ui_dir": str(web_dir) if web_dir is not None else None,
        },
    }


def _load_tokenizer_for_model(
    model_path: Optional[UnionPath],
    *,
    tokenizer_path: Optional[UnionPath] = None,
    eos_ids: Sequence[int] = (),
    allow_simple_fallback: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> serve.TokenizerAdapter:
    """Load a real GGUF/HF tokenizer via ``maya_app.tok``.

    Fails closed when no real tokenizer can be loaded unless test-only fallback
    is explicitly enabled (``allow_simple_fallback=True`` or
    ``MAYA_TEST_SIMPLE_TOKENIZER=1``).
    """
    candidates: List[Path] = []
    if tokenizer_path is not None:
        candidates.append(Path(tokenizer_path))
    if model_path is not None:
        mp = Path(model_path)
        if mp.is_file():
            candidates.append(mp)
            for sib in ("tokenizer.json", "tokenizer_config.json"):
                cand = mp.parent / sib
                if cand.is_file():
                    candidates.append(cand)
        elif mp.is_dir():
            for sib in ("tokenizer.json", "tokenizer_config.json"):
                cand = mp / sib
                if cand.is_file():
                    candidates.append(cand)
            for gguf in sorted(mp.glob("*.gguf")):
                if gguf.is_file():
                    candidates.append(gguf)

    last_err: Optional[Exception] = None
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            loaded = tok.load_tokenizer(cand)
            if loaded.vocab_size > 0:
                return serve.TokAdapter(loaded, eos_ids=eos_ids)
        except Exception as exc:
            last_err = exc
            continue

    active_env = os.environ if env is None else env
    test_fallback = allow_simple_fallback or str(active_env.get("MAYA_TEST_SIMPLE_TOKENIZER", "")).strip() == "1"
    if test_fallback:
        return serve.SimpleTokenizer(eos_ids=eos_ids or (2,))

    detail = f" ({last_err})" if last_err is not None else ""
    raise RuntimeError(
        f"failed to load a real tokenizer for model_path={model_path!r} "
        f"(pass --tokenizer <tokenizer.json|model.gguf>){detail}"
    )


def _resolve_dialect_for_serve(
    *,
    explicit_dialect: Optional[str],
    model_id: Optional[str],
    engine_info: Mapping[str, Any],
    reg: Optional[registry.ModelRegistry],
    tokenizer: Any = None,
    model_path: Optional[UnionPath] = None,
    allow_fallback: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[chat.ChatDialect]:
    """Resolve the canonical ``ChatDialect`` from --dialect, manifest, engine INFO, or template."""
    # 1) Explicit --dialect flag
    if explicit_dialect:
        return chat.get_dialect(explicit_dialect)

    # 2) In-scope model id or manifest lookup
    if model_id:
        try:
            return chat.get_dialect(model_id)
        except KeyError:
            pass
        if reg is not None:
            try:
                manifest = reg.get(model_id)
                return chat.get_dialect(manifest.id)
            except Exception:
                pass

    # 3) Engine INFO keys (module, model, arch, architecture, family, engine_kind)
    for key in ("module", "model", "family", "arch", "architecture", "engine_kind"):
        raw_val = engine_info.get(key)
        if not raw_val:
            continue
        val = str(raw_val).strip()
        try:
            return chat.get_dialect(val)
        except KeyError:
            pass
        if reg is not None:
            for fmt in ("gguf", "safetensors"):
                try:
                    manifest = reg.select(fmt, val)
                    return chat.get_dialect(manifest.id)
                except Exception:
                    pass
            try:
                manifest = reg.get(val)
                return chat.get_dialect(manifest.id)
            except Exception:
                pass

    # 4) Auto-detect from tokenizer embedded chat_template or model filename
    inner_tok = getattr(tokenizer, "_tok", tokenizer)
    tpl_src = getattr(inner_tok, "chat_template", None) or ""
    hint_name = str(model_id or (Path(str(model_path)).name if model_path is not None else ""))
    try:
        return chat.detect_dialect(template_source=str(tpl_src), model_name=hint_name)
    except ValueError:
        pass

    active_env = os.environ if env is None else env
    test_fallback = allow_fallback or str(active_env.get("MAYA_TEST_SIMPLE_TOKENIZER", "")).strip() == "1"
    if test_fallback:
        return None

    raise RuntimeError(
        "could not resolve chat dialect from --dialect, manifest, or engine INFO "
        f"(info={dict(engine_info)!r}; pass --dialect <qwen4moe|ik2|nemochonk|glm53|ds4|hy4>)"
    )


def _build_template_renderer(dialect_or_name: Optional[Any]) -> Callable[..., str]:
    """Return a template renderer backed by ``maya_app.chat`` dialect when selected."""
    if not dialect_or_name:
        return serve.apply_chat_template
    if isinstance(dialect_or_name, chat.ChatDialect):
        dialect = dialect_or_name
    else:
        try:
            dialect = chat.get_dialect(str(dialect_or_name))
        except Exception:
            return serve.apply_chat_template

    def _render(
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        chat_template: str | None = None,
    ) -> str:
        kw: Dict[str, Any] = {}
        if enable_thinking is not None:
            kw["enable_thinking"] = enable_thinking
        # R5-5: Restrict reasoning_effort template forwarding strictly to NemoChonk so all other 5 families preserve established prompt behaviour.
        if reasoning_effort is not None and getattr(dialect, "name", "") == "nemochonk":
            kw["reasoning_effort"] = reasoning_effort
        return dialect.render(
            list(messages),
            tools=list(tools) if tools is not None else None,
            add_generation_prompt=add_generation_prompt,
            template_source=chat_template,
            **kw,
        )

    return _render


def _parse_eos_from_info(info: Mapping[str, Any]) -> List[int]:
    raw = info.get("eos")
    if raw is None:
        return []
    out: List[int] = []
    for piece in str(raw).split(","):
        piece = piece.strip()
        if piece.isdigit():
            out.append(int(piece))
    return out


def _read_public_key_arg(value: str) -> Any:
    p = Path(value)
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return value.strip()


def _build_serve_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="maya_app serve", add_help=True, allow_abbrev=False)
    ap.add_argument("--core-bin", default=None, help="Path to maya-core executable")
    ap.add_argument("--allow-dev-binary", action="store_true", help="Developer opt-in for unverified binary path (isolated root required)")
    ap.add_argument("--tokenizer", default=None, help="Optional tokenizer.json or GGUF path")
    ap.add_argument("--dialect", default=None, help="Chat dialect (qwen4moe|ik2|nemochonk|glm53|ds4|hy4)")
    ap.add_argument("--web-dir", default=None, help="Static Web UI directory (default: serve/web)")
    ap.add_argument("--no-web-ui", action="store_true", help="Disable static Web UI serving")
    ap.add_argument("--no-loop-guard", action="store_true", help="Disable generation loop guard")
    ap.add_argument("--no-auto-restart", action="store_true", help="Disable automatic engine restart on crash")
    ap.add_argument("--max-restarts", type=int, default=3, help="Maximum automatic engine restarts on crash")
    ap.add_argument("--ready-timeout", type=float, default=600.0, help="Engine READY stall timeout in seconds")
    ap.add_argument("--lazy-load", action="store_true", help="Start HTTP server immediately and load model on first request (#1682)")
    ap.add_argument("--control-api-key", default=None, help="Separate API key authorizing control endpoints and control sessions (P0-S1)")
    return ap


def get_serve_cli_flags() -> List[str]:
    """Return sorted long CLI flags accepted specifically by ``maya serve`` from the shared source of truth (L5)."""
    flags: set[str] = {"--data-dir", "--mcp-config"}
    for action in _build_serve_arg_parser()._actions:
        for opt in action.option_strings:
            if opt.startswith("--"):
                flags.add(opt)
    for flag in cli_aliases.CANONICAL_VALUE_FLAGS:
        if flag.startswith("--"):
            flags.add(flag)
    for flag, spec in cli_aliases.LEGACY_CLI_ALIASES.items():
        if flag.startswith("--") and spec.status != "out_of_scope":
            flags.add(flag)
    for flag in NATIVE_SERVE_COMPATIBLE_OPTIONS:
        if flag.startswith("--"):
            flags.add(flag)
    return sorted(flags)


def _reject_unknown_options(tokens: Sequence[str]) -> None:
    allowed = set(get_serve_cli_flags()) | NATIVE_SERVE_COMPATIBLE_OPTIONS | {"--strict-scope"}
    for token in tokens:
        flag = token.partition("=")[0]
        if re.match(r"^-[a-zA-Z-]", flag) and flag not in allowed:
            raise ValueError(f"unrecognized argument: {flag}")


def _cmd_serve(
    args: Sequence[str],
    *,
    repo_root: Path,
    paths: Optional[maya_paths.MayaPaths] = None,
    data_dir: Optional[UnionPath] = None,
    allow_dev_binary: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> int:
    resolved_paths = paths if paths is not None else maya_paths.resolve_paths(data_dir=data_dir, env=env)
    paths = resolved_paths
    data_dir = paths.data_dir
    reg, _ = _load_registry_safe(repo_root)
    ap = _build_serve_arg_parser()
    try:
        explicit_mcp_path, serve_args = extract_mcp_config_arg(list(args))
    except config_store.MCPConfigError as exc:
        print(f"maya_app serve: error: {exc}", file=sys.stderr)
        return 2
    try:
        known, remainder = ap.parse_known_args(serve_args)
    except SystemExit as exc:
        return int(exc.code or 0)
    _, remainder = _strip_global_options(remainder)

    eff_allow_dev = bool(allow_dev_binary or known.allow_dev_binary)
    if eff_allow_dev:
        dev_err = install.repo_identity.guard_isolated_dev_root(
            data_dir=data_dir,
            has_dev_overrides=True,
            env=env,
        )
        if dev_err:
            print(f"maya_app serve: error: {dev_err}", file=sys.stderr)
            return 2

    trans = cli_aliases.translate_cli_args(remainder, registry=reg, reject_out_of_scope=True)
    try:
        _reject_unknown_options(trans.passthrough)
    except ValueError as exc:
        print(f"maya_app serve: error: {exc}", file=sys.stderr)
        return 2
    for w in trans.warnings:
        print(f"maya_app: warning: {w}", file=sys.stderr)

    opts = trans.options
    explicit_ctx_cli = opts.get("ctx_max") is not None
    explicit_port_cli = opts.get("port") is not None
    core_path = find_maya_core_binary(
        explicit=known.core_bin,
        repo_root=repo_root,
        data_dir=data_dir,
        env=env,
        allow_dev_binary=eff_allow_dev,
    )
    if core_path is None:
        print(
            "maya_app: error: no verified active maya-core installation found "
            "(run 'maya setup' or 'maya install' to repair; developers may pass --allow-dev-binary --core-bin on an isolated --data-dir)",
            file=sys.stderr,
        )
        return 2

    cfg_extra_args: List[str] = []
    active_cfg_name: Optional[str] = None
    active_cfg_doc: Optional[Mapping[str, Any]] = None
    base_mcp_cfg: Optional[config_store.MCPConfig] = None
    overlay_mcp_cfg: Optional[config_store.MCPConfig] = None
    cfg_opt = opts.get("config")
    try:
        if isinstance(cfg_opt, str) and cfg_opt.strip():
            base_mcp_cfg = config_store.extract_mcp_config_from_raw_config_file(cfg_opt)
            if base_mcp_cfg is not None:
                opts["_config_has_mcp"] = True
            loaded_cfg = config_store.read_config(cfg_opt, strict_scope=True)
            cfg_extra_args = _merge_saved_config_into_opts(opts, loaded_cfg.config)
            active_cfg_name = Path(cfg_opt).name
            active_cfg_doc = loaded_cfg.config
        if explicit_mcp_path is not None:
            overlay_mcp_cfg = config_store.load_mcp_config_file(explicit_mcp_path, dedicated=True)
        merged_mcp_cfg = config_store.merge_mcp_configs(base_mcp_cfg, overlay_mcp_cfg)
    except (config_store.MCPConfigError, config_store.ConfigStoreError) as exc:
        print(f"maya_app serve: error: {exc}", file=sys.stderr)
        return 2

    model_path = opts.get("model_path")
    if not model_path:
        print(
            "maya_app: error: --model-path <file.gguf> (or --config <file.json>) is required for 'serve'",
            file=sys.stderr,
        )
        return 2

    host = str(opts.get("host", "127.0.0.1"))
    # A12: Explicit port precedence matching launch.py: explicit --port > saved server_settings.json port > 8080!
    if explicit_port_cli:
        port = int(opts["port"])
    else:
        saved_port: Optional[int] = None
        _srv_settings = paths.settings_file.with_name("server_settings.json")
        if _srv_settings.is_file() and not _srv_settings.is_symlink():
            try:
                _sdoc = install.crypto.strict_json_loads(_srv_settings.read_bytes())
                if isinstance(_sdoc, Mapping) and isinstance(_sdoc.get("port"), int) and not isinstance(_sdoc.get("port"), bool) and 1 <= _sdoc["port"] <= 65535:
                    saved_port = int(_sdoc["port"])
            except Exception:
                pass
        port = saved_port if saved_port is not None else 8080
    parallel = max(1, int(opts.get("parallel", 1)))
    model_id = str(opts.get("model") or Path(str(model_path)).stem or "maya-core")
    api_key = str(opts["api_key"]) if opts.get("api_key") else None
    active_env = os.environ if env is None else env
    control_api_key = (
        str(known.control_api_key).strip()
        if getattr(known, "control_api_key", None)
        else (
            str(opts.get("control_api_key")).strip()
            if opts.get("control_api_key")
            else (str(active_env.get("MAYA_CONTROL_API_KEY") or "").strip() or None)
        )
    )
    auto_restart_env = str(active_env.get("MAYA_AUTO_RESTART", "1")).strip().lower()
    auto_restart = (not known.no_auto_restart) and auto_restart_env not in ("0", "false", "off", "no")

    engine_env: Optional[Dict[str, str]] = dict(env) if env is not None else None
    if str(opts.get("backend") or "").lower() == "sycl":
        sel_gpus = runtime_parity.parse_gpu_index_list(opts.get("gpus"))
        if len(sel_gpus) > 1 and not runtime_parity.supports_multi_arc(opts.get("model")):
            print(
                f"maya_app: error: model {opts.get('model')!r} runs on a single Intel Arc GPU; pick one --gpus index",
                file=sys.stderr,
            )
            return 2
        engine_env = runtime_parity.build_sycl_env(sel_gpus, base_env=engine_env)

    http_srv = None
    engine = None
    prev_sigterm = None
    stop_requested = False

    def _on_signal(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        raise KeyboardInterrupt

    try:
        active_rel_key = ""
        try:
            _cur_rel = install.InstallManager(data_dir, production=not eff_allow_dev).get_active_release()
            if isinstance(_cur_rel, Mapping):
                active_rel_key = str(_cur_rel.get("release_key") or "")
        except Exception:
            pass

        http_srv, engine, hs, _spec = create_unified_runtime_server(
            core_path=core_path,
            opts=opts,
            paths=paths,
            host=host,
            port=port,
            extra_engine_args=[*cfg_extra_args, *trans.passthrough],
            base_env=engine_env,
            parallel=parallel,
            ready_timeout=float(known.ready_timeout),
            auto_restart=auto_restart,
            max_restarts=max(0, int(known.max_restarts)),
            explicit_dialect=known.dialect,
            tokenizer_path=known.tokenizer,
            lazy_load=bool(known.lazy_load),
            enable_loop_guard=not known.no_loop_guard,
            enable_web_ui=not known.no_web_ui,
            web_dir=known.web_dir,
            api_key=api_key,
            control_api_key=control_api_key,
            **resolve_web_auth_config(active_cfg_doc, active_env),
            release_key=active_rel_key,
            maya_version=_current_app_version(),
            active_config_file=active_cfg_name,
            active_config_doc=active_cfg_doc,
            repo_root=repo_root,
            env=env,
            production=not eff_allow_dev,
            explicit_ctx_override=explicit_ctx_cli,
            explicit_cli_context=(int(opts["ctx_max"]) if (explicit_ctx_cli and opts.get("ctx_max") is not None) else None),
            mcp_config=(merged_mcp_cfg if (base_mcp_cfg is not None or overlay_mcp_cfg is not None) else None),
            require_existing_companions=bool(active_cfg_doc is not None),
        )
        if hasattr(signal, "SIGTERM"):
            try:
                prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
            except ValueError:
                prev_sigterm = None
        bound_host, bound_port = http_srv.start_background()
        ctx_disp = hs.max_context if hs is not None else int(opts.get("ctx_max", 0) or 0)
        par_disp = hs.parallel if hs is not None else int(opts.get("parallel", 1) or 1)
        print(
            f"maya_app: serving {model_id} on http://{bound_host}:{bound_port} "
            f"(context={ctx_disp}, parallel={par_disp}, lazy_load={'on' if known.lazy_load else 'off'}, "
            f"web_ui={'on' if http_srv.web_dir else 'off'})",
            flush=True,
        )
        while not stop_requested and (hasattr(http_srv, "supervisor") or (engine is not None and engine.is_running)):
            _sleep_tick()
    except KeyboardInterrupt:
        pass
    except serve.EngineError as exc:
        print(f"maya_app: error: failed to start maya-core: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"maya_app: error: {exc}", file=sys.stderr)
        return 2
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass
        current_eng = getattr(http_srv, "engine", None) if http_srv is not None else None
        if http_srv is not None:
            http_srv.stop()
        if current_eng is not None and current_eng is not engine:
            try:
                current_eng.close()
            except Exception:
                pass
        if engine is not None:
            engine.close()
    return 0


def _sleep_tick() -> None:
    import time

    time.sleep(0.25)


def _load_index_arg(index_arg: str) -> Any:
    p = Path(index_arg)
    if p.is_file():
        return install.strict_json_loads(p.read_bytes())
    return index_arg


def _parse_module_specs_strict(raw_specs: Sequence[str]) -> Tuple[Tuple[str, Optional[str]], ...]:
    seen: set[str] = set()
    parsed: List[Tuple[str, Optional[str]]] = []
    for raw in raw_specs:
        text = str(raw or "").strip()
        if not text:
            raise install.InstallIndexError("empty --module specification")
        if "@" in text:
            mid, ver = text.split("@", 1)
            mid = mid.strip()
            ver = ver.strip() or None
        else:
            mid, ver = text, None
        if not mid:
            raise install.InstallIndexError(f"invalid --module specification: {raw!r}")
        if mid in seen:
            raise install.InstallIndexError(f"duplicate --module specification: {mid!r}")
        seen.add(mid)
        parsed.append((mid, ver))
    return tuple(parsed)


def _cmd_install(args: Sequence[str], *, data_dir: Path, env: Optional[Mapping[str, str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="maya_app install", allow_abbrev=False)
    ap.add_argument("--data-dir", default=str(data_dir), help="Installer data directory")
    ap.add_argument("--index", default=None, help="Signed index.json path or URL")
    ap.add_argument("--public-key", default=None, help="Trusted Ed25519 public key (hex/b64/path)")
    ap.add_argument("--repo", default=os.environ.get("MAYA_UPDATE_REPO") or install.repo_identity.CANONICAL_REPO_SLUG, help="Expected GitHub owner/repo ID")
    ap.add_argument("--core", action="store_true", help="Install maya-core engine")
    ap.add_argument("--pack", action="append", default=[], help="Backend pack ID to install (repeatable)")
    ap.add_argument("--module", action="append", default=[], help="Module ID (or id@version) to install (repeatable)")
    ap.add_argument("--version", default=None, help="Optional specific release version to install")
    ap.add_argument("--model-dir", default=None, help="Import a local GGUF file or model directory")
    ap.add_argument("--model-id", default=None, help="Optional model ID override for --model-dir")
    ap.add_argument("--allow-loopback", action="store_true", help="Allow loopback HTTP test servers (testing only)")
    ap.add_argument("--allow-dry-run-index", action="store_true", help="Allow non-production index (testing only)")
    ap.add_argument("--no-probe", action="store_true", help="Skip native binary probe (testing only)")
    ns = ap.parse_args(list(args))

    has_dev = bool(ns.public_key or ns.allow_loopback or ns.allow_dry_run_index or ns.no_probe)
    dev_err = install.repo_identity.guard_isolated_dev_root(
        data_dir=ns.data_dir,
        has_dev_overrides=has_dev,
        env=env,
    )
    if dev_err:
        print(f"maya_app install: error: {dev_err}", file=sys.stderr)
        return 2

    mgr = install.create_official_install_manager(
        ns.data_dir,
        public_key=_read_public_key_arg(ns.public_key) if ns.public_key else None,
        expected_repo=ns.repo,
        production=not ns.allow_dry_run_index,
        allow_loopback_urls=bool(ns.allow_loopback),
        require_repo_discovery=(not ns.allow_dry_run_index and not ns.allow_loopback),
    )

    if ns.model_dir:
        entry = mgr.import_model_dir(ns.model_dir, model_id=ns.model_id)
        print(json.dumps(entry, indent=2, sort_keys=True))
        return 0

    if not ns.index:
        print("maya_app install: specify --model-dir <DIR> or --index <URL|FILE>", file=sys.stderr)
        return 2

    mod_specs = _parse_module_specs_strict(ns.module)
    idx_src = _load_index_arg(ns.index)
    # Fetch & verify index ONCE so BOTH local file AND URL inputs go through the unified v2 release transaction (P0-05/P0-07)!
    verified_idx, _src_label = mgr._resolve_index_input(idx_src, public_key=None)
    is_v2 = (
        mgr.production
        or verified_idx.get("schema") == install.release_index.RELEASE_INDEX_SCHEMA_VERSION
        or (isinstance(verified_idx.get("releases"), Mapping) and bool(verified_idx.get("releases")))
    )

    if is_v2:
        # Route ALL v2 installs (including module-only installs/updates and URL inputs) through the single atomic release transaction (P0-05).
        wanted_mods = [f"{mid}@{mver}" if mver else mid for mid, mver in mod_specs] if mod_specs else None
        wanted_packs = list(ns.pack) if ns.pack else None
        rres = mgr.install_release_set(
            verified_idx,
            version=ns.version,
            packs=wanted_packs,
            modules=wanted_mods,
            probe_binary=not ns.no_probe,
            run_native_module_check=(not ns.allow_dry_run_index and not ns.no_probe),
        )
        print(
            json.dumps(
                {
                    "installed": {
                        "version": rres.version,
                        "release_dir": str(rres.release_dir),
                        "active_release": str(rres.active_release_json),
                        "packs": list(rres.packs),
                        "modules": list(rres.modules),
                    }
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    # Schema-1 non-production compatibility path: verify EVERY requested item exists & matches before committing.
    for mid, mver in mod_specs:
        mods_sec = verified_idx.get("modules")
        if not isinstance(mods_sec, Mapping) or mid not in mods_sec:
            raise install.InstallIndexError(f"module {mid!r} not found in signed index")
        if mver is not None and mver not in mods_sec[mid]:
            raise install.InstallIndexError(f"module {mid!r} version {mver!r} not found in signed index")
    results: List[Dict[str, Any]] = []
    if ns.core or not mod_specs:
        res = mgr.install_core(verified_idx, version=ns.version)
        results.append({"kind": res.kind, "id": res.item_id, "version": res.version, "dir": str(res.install_dir)})
    for mid, mver in mod_specs:
        res = mgr.install_module(index_or_urls=verified_idx, module_id=mid, version=mver or ns.version)
        results.append({"kind": res.kind, "id": res.item_id, "version": res.version, "dir": str(res.install_dir)})
    print(json.dumps({"installed": results}, indent=2, sort_keys=True))
    return 0


def _cmd_update(args: Sequence[str], *, data_dir: Path, env: Optional[Mapping[str, str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="maya_app update", allow_abbrev=False)
    ap.add_argument("--data-dir", default=str(data_dir), help="Installer data directory")
    ap.add_argument("--rollback", action="store_true", help="Roll back to previous verified version")
    ap.add_argument("--kind", choices=("release", "core", "module"), default="release", help="Target kind")
    ap.add_argument("--pack", action="append", default=[], help="Backend pack ID selector (repeatable)")
    ap.add_argument("--module", action="append", default=[], help="Module ID (required when --kind module)")
    ap.add_argument("--version", default=None, help="Target version")
    ap.add_argument("--release-key", default=None, help="Exact release_key for rollback")
    ap.add_argument("--index", default=None, help="Signed index.json path or URL (for upgrade)")
    ap.add_argument("--public-key", default=None, help="Trusted Ed25519 public key (hex/b64/path)")
    ap.add_argument(
        "--repo",
        default=os.environ.get("MAYA_UPDATE_REPO") or install.repo_identity.CANONICAL_REPO_SLUG,
        help="Expected GitHub owner/repo ID verified against signed index",
    )
    ap.add_argument("--allow-loopback", action="store_true", help="Allow loopback HTTP test servers (testing only)")
    ap.add_argument("--allow-dry-run-index", action="store_true", help="Allow non-production index (testing only)")
    ap.add_argument("--no-probe", action="store_true", help="Skip native binary probe (testing only)")
    ns = ap.parse_args(list(args))

    has_dev = bool(ns.public_key or ns.allow_loopback or ns.allow_dry_run_index or ns.no_probe)
    dev_err = install.repo_identity.guard_isolated_dev_root(
        data_dir=ns.data_dir,
        has_dev_overrides=has_dev,
        env=env,
    )
    if dev_err:
        print(f"maya_app update: error: {dev_err}", file=sys.stderr)
        return 2

    # P0-05: Parse kind and required IDs upfront; forbid silent module-to-core fallback!
    if ns.kind == "module" and not ns.module:
        print("maya_app update: error: --kind module requires at least one --module <id>", file=sys.stderr)
        return 2
    if ns.kind == "core" and ns.module:
        print("maya_app update: error: conflicting --kind core with --module; use --kind release or --kind module", file=sys.stderr)
        return 2
    mod_specs = _parse_module_specs_strict(ns.module)

    if ns.rollback:
        mgr = install.create_official_install_manager(
            ns.data_dir,
            public_key=_read_public_key_arg(ns.public_key) if ns.public_key else None,
            expected_repo=ns.repo,
            production=not ns.allow_dry_run_index,
            allow_loopback_urls=bool(ns.allow_loopback),
        )
        has_active_release = mgr.get_active_release() is not None
        # P0-05: Release rollback NEVER falls back to legacy core rollback; multi-module rollback uses the atomic release transaction!
        if ns.kind == "release" or has_active_release:
            if not has_active_release:
                raise install.RollbackError("cannot rollback release: no active verified release installed")
            rres = mgr.rollback_release(
                target_version=ns.version,
                target_release_key=ns.release_key,
                required_modules=([f"{mid}@{mver}" if mver else mid for mid, mver in mod_specs] if mod_specs else None),
                required_packs=(list(ns.pack) if ns.pack else None),
                probe_binary=not ns.no_probe,
                run_native_module_check=(not ns.allow_dry_run_index and not ns.no_probe),
            )
            print(
                json.dumps(
                    {
                        "kind": "release",
                        "active_version": rres.version,
                        "release_dir": str(rres.release_dir),
                        "packs": list(rres.packs),
                        "modules": list(rres.modules),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if ns.kind == "module":
            if len(mod_specs) > 1:
                raise install.RollbackError(
                    "multi-module rollback requires an active v2 release transaction (legacy single-module fallback cannot roll back multiple modules atomically)"
                )
            mid = mod_specs[0][0]
            res = mgr.rollback("module", module_id=mid, target_version=ns.version)
        else:
            res = mgr.rollback("core", target_version=ns.version)
        print(
            json.dumps(
                {
                    "kind": res.kind,
                    "id": res.item_id,
                    "rolled_back_from": res.rolled_back_from,
                    "active_version": res.active_version,
                    "dir": str(res.install_dir),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if not ns.index:
        # Use the same repository identity and platform discovery as first setup.
        runner = install.bootstrap.BootstrapRunner(paths=maya_paths.resolve_paths(data_dir=ns.data_dir))
        ns.index = runner.discover_official_index_url(install.bootstrap.BootstrapOptions())
    install_args = ["--data-dir", ns.data_dir, "--index", ns.index]
    if ns.public_key:
        install_args.extend(["--public-key", ns.public_key])
    if ns.repo:
        install_args.extend(["--repo", ns.repo])
    if ns.version:
        install_args.extend(["--version", ns.version])
    if ns.allow_loopback:
        install_args.append("--allow-loopback")
    if ns.allow_dry_run_index:
        install_args.append("--allow-dry-run-index")
    if ns.no_probe:
        install_args.append("--no-probe")
    if ns.kind in ("release", "core"):
        install_args.append("--core")
    for pid in ns.pack:
        install_args.extend(["--pack", pid])
    for mid, mver in mod_specs:
        install_args.extend(["--module", f"{mid}@{mver}" if mver else mid])
    return _cmd_install(install_args, data_dir=Path(ns.data_dir), env=env)


def _cmd_bundle(args: Sequence[str], *, data_dir: Path, env: Optional[Mapping[str, str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="maya_app bundle", allow_abbrev=False)
    ap.add_argument("--out", "-o", required=True, help="Output bundle .zip path")
    ap.add_argument("--index", required=True, help="Signed index.json file path")
    ap.add_argument("--artifacts-dir", required=True, help="Directory containing release artifacts")
    ap.add_argument("--public-key", default=None, help="Trusted Ed25519 public key (hex/b64/path)")
    ap.add_argument("--repo", default=install.repo_identity.CANONICAL_REPO_SLUG, help="Expected official repository slug")
    ap.add_argument("--core-version", action="append", default=None, help="Core version(s) to include")
    ap.add_argument("--pack", action="append", default=None, help="Pack to include (repeatable). By default both signed CUDA variants travel in the bundle.")
    ap.add_argument("--module", action="append", default=[], help="Module spec id or id@version")
    ap.add_argument("--allow-dry-run-index", action="store_true", help="Allow non-production index (testing only)")
    ns = ap.parse_args(list(args))

    has_dev = bool(ns.public_key or ns.allow_dry_run_index)
    dev_err = install.repo_identity.guard_isolated_dev_root(
        data_dir=data_dir,
        has_dev_overrides=has_dev,
        env=env,
    )
    if dev_err:
        print(f"maya_app bundle: error: {dev_err}", file=sys.stderr)
        return 2

    index_obj = install.strict_json_loads(Path(ns.index).read_bytes())
    mod_specs = _parse_module_specs_strict(ns.module)
    mod_versions: Optional[Dict[str, List[str]]] = None
    if mod_specs:
        mod_versions = {mid: ([ver] if ver else []) for mid, ver in mod_specs}
    pack_versions: Optional[Dict[str, List[str]]] = None
    if ns.pack:
        seen_p: set[str] = set()
        pack_versions = {}
        for pid in ns.pack:
            p_clean = str(pid).strip()
            if p_clean in seen_p:
                raise install.BundleError(f"duplicate --pack specification: {p_clean!r}")
            seen_p.add(p_clean)
            pack_versions[p_clean] = []

    mgr = install.create_official_install_manager(
        Path(ns.out).parent,
        public_key=_read_public_key_arg(ns.public_key) if ns.public_key else None,
        expected_repo=ns.repo,
        production=not ns.allow_dry_run_index,
        allow_loopback_urls=bool(ns.allow_dry_run_index),
    )
    out_path = mgr.create_bundle(
        ns.out,
        index_obj,
        ns.artifacts_dir,
        core_versions=ns.core_version,
        pack_versions=pack_versions,
        module_versions=mod_versions,
    )
    print(json.dumps({"bundle": str(out_path)}, indent=2))
    return 0


def _add_setup_options(ap: argparse.ArgumentParser) -> None:
    """Shared by source setup, installed launch and both help screens."""
    def integer(raw: str) -> int:
        return _parse_strict_ascii_int(raw, key="option")

    ap.add_argument("--host", default="127.0.0.1", help="Bind to loopback (default) or all interfaces (0.0.0.0 or ::)")
    ap.add_argument("--port", type=integer, help="Preferred HTTP port (default: saved port or 8080)")
    ap.add_argument("--no-browser", action="store_true", help="Leave the browser closed after launch")
    ap.add_argument("--api-key", help="API key for this launch")
    ap.add_argument("--yes", action="store_true", help="Use defaults without prompts. Downloads still need --download-model")
    ap.add_argument("--check", action="store_true", help="Check this PC and exit before setup or launch")
    ap.add_argument("--models-dir", metavar="DIR", help="Folder for downloaded models")
    ap.add_argument("--download-model", action="store_true", help="Download the selected model and companions")
    ap.add_argument("--gpus", "--gpu", metavar="IDS", help="GPU indices in order, e.g. 0 or 0,1")
    ap.add_argument("--max-context", "--context", dest="context_tokens", metavar="TOKENS", type=integer,
                    help="Context length in tokens (16 to 1048576)")
    ap.add_argument("--parallel", type=integer, metavar="N", help="Answers at once (1 to 8)")
    ap.add_argument("--kv", metavar="FORMAT", help="KV cache format, e.g. auto, q8 or f16")
    ap.add_argument("--vram-reserve-mib", metavar="MIB", help="VRAM kept free, one value or a comma-separated list")
    ap.add_argument("--ram-gb", metavar="GIB", help="Expert RAM budget in GiB (0 for disk only)")
    ap.add_argument("--ablation", choices=("on", "off"), dest="ablate_default",
                    help="Default refusal ablation for a configured direction")
    ap.add_argument("--ablate", metavar="FILE", help="Local refusal direction file")


def setup_help() -> str:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, usage=argparse.SUPPRESS)
    _add_setup_options(parser)
    return parser.format_help()


def _setup_preferences(ns: argparse.Namespace, paths: maya_paths.MayaPaths) -> maya_paths.MayaPaths:
    from .launch import _normalize_bind_host

    if ns.host is not None:
        ns.host = _normalize_bind_host(ns.host)
    if ns.port is not None and not 1 <= ns.port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    if ns.gpus is not None:
        validate_engine_flag_value("gpus", ns.gpus, require_nonempty=True)
        if ns.cpu:
            raise ValueError("--gpus cannot be combined with --cpu")
        indices = tuple(runtime_parity.parse_gpu_index_list(ns.gpus))
        if len(indices) != len(ns.gpus.split(",")):
            raise ValueError("--gpus requires distinct indices")
        ns.gpus = indices
    if ns.context_tokens is not None and not 16 <= ns.context_tokens <= 1_048_576:
        raise ValueError("--context must be between 16 and 1048576")
    if ns.parallel is not None and not 1 <= ns.parallel <= 8:
        raise ValueError("--parallel must be between 1 and 8")
    if ns.kv is not None and ns.kv not in config_store.SUPPORTED_KV_VALUES:
        raise ValueError(f"unsupported --kv format {ns.kv!r}")
    if ns.download_model and (ns.model_dir or getattr(ns, "from_bundle", None) or getattr(ns, "from_zip", None)):
        raise ValueError("--download-model requires an online source and cannot be combined with --model-dir")
    if ns.ablate is not None:
        direction = Path(ns.ablate).expanduser()
        if not direction.is_file():
            raise ValueError("--ablate requires a local direction file")
        ns.ablate = str(direction.resolve())
    ns.model_settings = {}
    for key in ("kv", "parallel", "vram_reserve_mib", "ram_gb", "ablate", "ablate_default"):
        value = getattr(ns, key)
        if value is not None:
            validate_engine_flag_value(key, value, require_nonempty=True)
            ns.model_settings[key] = value
    if ns.models_dir is not None:
        if not ns.models_dir.strip():
            raise ValueError("--models-dir requires a folder")
        return replace(paths, models_dir=Path(ns.models_dir).expanduser().resolve())
    return paths


def _check_pc(paths: maya_paths.MayaPaths) -> int:
    from dataclasses import asdict

    report = install.bootstrap.run_preflight(paths)
    print(json.dumps(asdict(report), indent=2, default=str))
    return 0 if report.writable else 1


def _cmd_setup(
    args: Sequence[str],
    *,
    repo_root: Path,
    paths: maya_paths.MayaPaths,
    legacy_runner: Optional[LegacyRunner] = None,
    env: Optional[Mapping[str, str]] = None,
) -> int:
    _ = repo_root, legacy_runner
    data_dir = paths.data_dir
    ap = argparse.ArgumentParser(prog="maya_app setup", allow_abbrev=False)
    _add_setup_options(ap)
    ap.add_argument("--from", "--offline", dest="from_zip", default=None, help="Offline bundle .zip to install from")
    ap.add_argument("--index", dest="index_url", default=None, help="Signed release index URL or path")
    ap.add_argument("--data-dir", default=None, help="Installer data directory")
    ap.add_argument("--public-key", default=None, help="Trusted Ed25519 public key (hex/b64/path)")
    ap.add_argument("--core-version", default=None, help="Core version inside bundle")
    ap.add_argument("--pack", action="append", default=None, help="Specific backend pack ID(s) to install")
    ap.add_argument("--module", action="append", default=None, help="Specific module ID(s) to install")
    ap.add_argument("--model-dir", "--import-model", default=None, help="Use an existing GGUF file or model folder")
    ap.add_argument("--model", dest="model_id", default=None, help="Model ID from the 6-model catalog")
    ap.add_argument("--quant", dest="quant_id", default=None, help="Optional quant ID to select inside --model-dir")
    ap.add_argument("--backend", default=None, help="Optional backend override (use --cpu for explicit CPU opt-in)")
    ap.add_argument("--cpu", action="store_true", help="Explicitly opt into CPU execution backend (A17)")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--headless", action="store_true", help="Run setup without prompts")
    modes.add_argument("--gui", action="store_true", help="Open the graphical setup wizard")
    modes.add_argument("--plain", action="store_true", help="Use plain terminal prompts")
    ap.add_argument("--dry-run", action="store_true", help="Inspect setup plan without modifying disk or running probes")
    ap.add_argument("--allow-loopback", action="store_true", help="Allow loopback HTTP test servers (testing only)")
    ap.add_argument("--allow-dry-run-index", action="store_true", help="Allow non-production bundle (testing only)")
    ap.add_argument("--no-probe", action="store_true", help="Skip native binary probe (testing only)")
    try:
        ns = ap.parse_args(list(args))
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    eff_data_dir = Path(ns.data_dir).expanduser().resolve() if ns.data_dir else data_dir
    eff_paths = paths if ns.data_dir is None else maya_paths.resolve_paths(data_dir=eff_data_dir, env=env)
    try:
        eff_paths = _setup_preferences(ns, eff_paths)
    except ValueError as exc:
        print(f"maya_app setup: error: {exc}", file=sys.stderr)
        return 2
    has_dev = bool(ns.public_key or ns.allow_dry_run_index or ns.allow_loopback or ns.no_probe)
    dev_err = install.repo_identity.guard_isolated_dev_root(
        data_dir=eff_data_dir,
        has_dev_overrides=has_dev,
        env=env,
    )
    if dev_err:
        print(f"maya_app setup: error: {dev_err}", file=sys.stderr)
        return 2

    # A17 / R6-1: Enforce explicit CPU opt-in (--cpu) and reject contradictory GPU+CPU flags.
    req_backend = str(ns.backend).strip().lower() if ns.backend else None
    if req_backend == "cpu" and not ns.cpu:
        print(
            "maya_app setup: error: CPU execution requires explicit --cpu opt-in",
            file=sys.stderr,
        )
        return 2
    if ns.cpu and req_backend and req_backend not in ("cpu", "auto"):
        print(
            f"maya_app setup: error: conflicting backend options: --cpu cannot be combined with --backend {ns.backend!r}",
            file=sys.stderr,
        )
        return 2
    if req_backend and req_backend not in ("auto", "cpu"):
        norm_setup_be = registry.normalize_backend(req_backend) or req_backend
        if not (
            norm_setup_be in ("cuda", "cuda12", "cuda13", "hip", "hip-win", "sycl", "metal")
            or re.match(r"^hip-rocm[0-9]+$", norm_setup_be)
        ):
            print(
                f"maya_app setup: error: unsupported --backend value {ns.backend!r}",
                file=sys.stderr,
            )
            return 2
        req_backend = norm_setup_be

    if ns.dry_run:
        # Strict inspection-only dry-run (ZERO writes, ZERO directories created, ZERO probes, P0-08).
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "dry_run",
                    "data_dir": str(eff_data_dir),
                    "from_bundle": str(ns.from_zip) if ns.from_zip else None,
                    "index_url": str(ns.index_url) if ns.index_url else None,
                    "model_dir": str(ns.model_dir) if ns.model_dir else None,
                    "models_dir": str(eff_paths.models_dir),
                    "download_weights": ns.download_model,
                    "gpus": ns.gpus,
                    "context_tokens": ns.context_tokens,
                    "settings": ns.model_settings,
                    "host": ns.host,
                    "port": ns.port,
                    "open_browser": not ns.no_browser,
                    "model_id": ns.model_id,
                    "quant_id": ns.quant_id,
                    "backend": ("cpu" if ns.cpu else req_backend),
                    "packs": list(ns.pack or ()),
                    "modules": list(ns.module or ()),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if ns.check:
        return _check_pc(eff_paths)

    from . import launch as _launch, tui_setup

    wizard_args = ["--from" if arg == "--offline" else arg for arg in args]
    if ns.gui:
        return _launch.main(["wizard", *wizard_args], paths=eff_paths)
    interactive = not (ns.headless or ns.yes) and tui_setup.interactive()
    b_opts = install.bootstrap.BootstrapOptions(
        paths=eff_paths, data_dir=eff_data_dir, index_url=ns.index_url,
        from_bundle=Path(ns.from_zip) if ns.from_zip else None, version=ns.core_version,
        model_dir=Path(ns.model_dir) if ns.model_dir else None, model_id=ns.model_id, quant_id=ns.quant_id,
        backend="cpu" if ns.cpu else req_backend, allow_cpu=ns.cpu,
        packs=tuple(ns.pack) if ns.pack else None, modules=tuple(ns.module) if ns.module else None,
        public_key=_read_public_key_arg(ns.public_key) if ns.public_key else install.repo_identity.get_trusted_public_keys(),
        production=not ns.allow_dry_run_index, allow_loopback_urls=bool(ns.allow_loopback or ns.allow_dry_run_index),
        probe_binary=not ns.no_probe, context_tokens=ns.context_tokens, download_weights=ns.download_model,
        gpus=ns.gpus, model_settings=ns.model_settings,
    )
    if interactive:
        return tui_setup.run_setup(b_opts, plain=ns.plain, launch_options={
            "host": ns.host, "port": ns.port, "open_browser": not ns.no_browser, "api_key": ns.api_key,
        })

    if ns.from_zip and (ns.model_dir or ns.model_id or ns.quant_id or ns.backend or ns.cpu):
        bres = install.bootstrap.BootstrapRunner().run(b_opts)
        if not bres.ok:
            print(f"maya_app setup: error: {bres.error}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": bres.mode,
                    "bundle": str(ns.from_zip),
                    "active_version": bres.active_version,
                    "active_release": str(eff_data_dir / "active_release.json"),
                    "packs": list(bres.packs),
                    "modules": list(bres.modules),
                    "model_id": bres.selected_model_id or (bres.imported_model or {}).get("id") or ns.model_id,
                    "managed_config": str(bres.managed_config_path) if bres.managed_config_path else None,
                    "imported_model": bres.imported_model,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if ns.from_zip:
        mgr = install.create_official_install_manager(
            eff_data_dir,
            public_key=_read_public_key_arg(ns.public_key) if ns.public_key else None,
            production=not ns.allow_dry_run_index,
            allow_loopback_urls=bool(ns.allow_loopback or ns.allow_dry_run_index),
        )
        res = mgr.install_from_bundle(
            ns.from_zip,
            core_version=ns.core_version,
            packs=ns.pack,
            modules=ns.module,
            required_modules=([ns.model_id] if ns.model_id else None),
            required_external_modules=(list(ns.module) if ns.module else None),
            probe_binary=not ns.no_probe,
            run_native_module_check=(not ns.allow_dry_run_index and not ns.no_probe),
        )
        payload: Dict[str, Any] = {
            "ok": True,
            "bundle": str(res.bundle_path),
            "active_release": str(mgr.active_release_path) if mgr.active_release_path.is_file() else None,
            "core": (
                {"version": res.core.version, "dir": str(res.core.install_dir)}
                if res.core is not None
                else None
            ),
            "packs": [
                {"id": p.item_id, "version": p.version, "dir": str(p.install_dir)}
                for p in res.packs
            ],
            "modules": [
                {"id": m.item_id, "version": m.version, "dir": str(m.install_dir)}
                for m in res.modules
            ],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if ns.model_dir or ns.index_url:
        # A17 / N02: Route --model-dir and/or --index through unified BootstrapRunner whenever a release is
        # active or an index URL is provided, forwarding --core-version & --index cleanly and reading BootstrapResult!
        mgr_check = install.InstallManager(
            eff_data_dir,
            production=not ns.allow_dry_run_index,
            allow_loopback_urls=bool(ns.allow_loopback or ns.allow_dry_run_index),
            require_repo_discovery=not bool(ns.allow_loopback or ns.allow_dry_run_index),
        )
        if (
            ns.index_url
            or ns.module
            or ns.pack
            or ns.core_version
            or ns.quant_id
            or ns.backend
            or ns.cpu
            or ns.gpus or ns.model_settings or ns.context_tokens or ns.download_model
            or mgr_check.get_active_release() is not None
        ):
            bres = install.bootstrap.BootstrapRunner().run(b_opts)
            if not bres.ok:
                print(f"maya_app setup: error: {bres.error}", file=sys.stderr)
                return 1
            out: Dict[str, Any] = dict(bres.imported_model or {})
            out["ok"] = True
            out["mode"] = bres.mode
            out["active_version"] = bres.active_version
            out["packs"] = list(bres.packs)
            out["modules"] = list(bres.modules)
            out["model_id"] = bres.selected_model_id or (bres.imported_model or {}).get("id") or ns.model_id
            out["managed_config"] = str(bres.managed_config_path) if bres.managed_config_path else None
            print(json.dumps(out, indent=2, sort_keys=True))
            return 0
        entry = install.import_model_dir(eff_data_dir, ns.model_dir, model_id=ns.model_id)
        print(json.dumps(entry, indent=2, sort_keys=True))
        return 0

    # Preserve every validated selector and the already resolved per-user paths.
    return _launch.main(["wizard", *wizard_args], paths=eff_paths)


def _print_help() -> None:
    print(
        "usage: python3 -m maya_app [command] [options]\n"
        "\n"
        "Unified Maya-Core application entry point (strict 6-model scope:\n"
        f"  {', '.join(registry.IN_SCOPE_MODEL_IDS)})\n"
        "\n"
        "commands:\n"
        "  launch               Start MayaEngine and its terminal dashboard\n"
        "  setup, --setup       Review model and installation choices\n"
        "  --plain, --headless  Use plain prompts or run without prompts\n"
        "  --gui                Open the graphical setup wizard\n"
        "  serve                Start HTTP/1.1 API + Web UI driving maya-core --serve\n"
        "  install              Install signed core/modules or import --model-dir\n"
        "  update               Upgrade core/modules or --rollback\n"
        "  bundle               Create an offline signed bundle .zip\n"
        "  setup --from <zip>   Install offline from a signed bundle .zip\n"
        "\n"
        "top-level flags:\n"
        "  --probe              Print JSON probe of binary, hardware, and 6-model registry\n"
        "  --plan               Print canonicalized execution plan without starting\n"
        "  --engine core|legacy Use maya-core (default) or delegate to legacy maya.py\n"
        "  --strict-scope       Reject out-of-scope legacy models instead of delegating\n"
        "  --data-dir DIR       Override installer data directory\n"
        "  --core-bin PATH      Override maya-core binary path\n"
        "  -h, --help           Show this help message and exit\n\n"
        "setup and launch " + setup_help()
    )


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    repo_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    paths: Optional[maya_paths.MayaPaths] = None,
    env: Optional[Mapping[str, str]] = None,
    legacy_runner: Optional[LegacyRunner] = None,
) -> int:
    """Main entry point for ``python3 -m maya_app`` (resolves ``MayaPaths`` ONCE, P0-01)."""
    runtime_parity.ensure_utf8_stdio()
    orig_argv = list(sys.argv[1:] if argv is None else argv)
    root = repo_root or default_repo_root()

    # Parse global --data-dir / --core-bin / --allow-dev-binary / --bench-export once before '--' (A18 / P0-01/P1-02).
    explicit_core_bin: Optional[str] = None
    try:
        global_opts, raw_argv = _strip_global_options(orig_argv)
    except ValueError as exc:
        print(f"maya_app: error: {exc}", file=sys.stderr)
        return 2
    if global_opts["core_bin"] is not None:
        explicit_core_bin = str(global_opts["core_bin"])
    allow_dev_binary = bool(global_opts.get("allow_dev_binary", False))
    if paths is not None:
        resolved_paths = paths
    elif global_opts["data_dir"] is not None:
        resolved_paths = maya_paths.resolve_paths(data_dir=global_opts["data_dir"], env=env)
    elif data_dir is not None:
        resolved_paths = maya_paths.resolve_paths(data_dir=data_dir, env=env)
    else:
        resolved_paths = maya_paths.resolve_paths(env=env)
    d_dir = resolved_paths.data_dir
    bench_export_dest: Optional[str] = (
        str(global_opts["bench_export"]) if global_opts["bench_export"] is not None else None
    )

    if allow_dev_binary:
        dev_err = install.repo_identity.guard_isolated_dev_root(
            data_dir=d_dir,
            has_dev_overrides=True,
            env=env,
        )
        if dev_err:
            print(f"maya_app: error: {dev_err}", file=sys.stderr)
            return 2

    if raw_argv and raw_argv[0] in ("-h", "--help"):
        _print_help()
        return 0
    if raw_argv and raw_argv[0] == "--version":
        if len(raw_argv) != 1:
            print("maya_app: error: --version takes no additional arguments", file=sys.stderr)
            return 2
        print("MayaEngine 2.0.3")
        return 0
    if not raw_argv and bench_export_dest is None:
        # Unified empty-invocation behavior across maya.sh, START-MAYA.bat, __main__.py, cli.py, and launch.py (P0-01).
        from . import launch as _launch

        return _launch.main([], paths=resolved_paths)

    if bench_export_dest is not None and "--bench" not in raw_argv:
        try:
            probe = build_probe_report(
                repo_root=root,
                data_dir=d_dir,
                core_bin=explicit_core_bin,
                env=env,
            )
            cleaned_argv = []
            i = 0
            while i < len(raw_argv):
                t = raw_argv[i]
                if t == "--bench-export":
                    i += 2
                    continue
                if t.startswith("--bench-export="):
                    i += 1
                    continue
                cleaned_argv.append(t)
                i += 1
            plan = build_plan(
                cleaned_argv,
                repo_root=root,
                paths=resolved_paths,
                core_bin=explicit_core_bin,
                allow_dev_binary=allow_dev_binary,
                env=env,
            ) if cleaned_argv else None
            out_file = runtime_parity.export_sanitized_benchmark(
                {"probe": probe, "plan": plan},
                bench_export_dest,
            )
        except (ValueError, OSError, cli_aliases.CliAliasError) as exc:
            print(f"maya_app: error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps({"exported": str(out_file), "sanitized": True}, indent=2, sort_keys=True))
        return 0

    options = raw_argv[:raw_argv.index("--")] if "--" in raw_argv else raw_argv
    if raw_argv[0].startswith("-") and "--setup" in options:
        setup_args = list(raw_argv)
        setup_args.remove("--setup")
        return _cmd_setup(setup_args, repo_root=root, paths=resolved_paths, legacy_runner=legacy_runner, env=env)

    if "--probe" in raw_argv:
        if raw_argv != ["--probe"]:
            print("maya_app: error: --probe takes no additional arguments", file=sys.stderr)
            return 2
        report = build_probe_report(
            repo_root=root,
            data_dir=d_dir,
            core_bin=explicit_core_bin,
            env=env,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if "--plan" in raw_argv:
        try:
            plan = build_plan(
                raw_argv,
                repo_root=root,
                paths=resolved_paths,
                core_bin=explicit_core_bin,
                allow_dev_binary=allow_dev_binary,
                env=env,
            )
        except (ValueError, OSError, cli_aliases.CliAliasError, registry.RegistryError, config_store.ConfigStoreError, install.InstallError) as exc:
            print(f"maya_app: error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(runtime_parity.sanitize_plan_for_display(plan), indent=2, sort_keys=True))
        return 0

    # Shorthand: `maya_app --from <zip> ...` -> `setup --from <zip> ...`, `maya_app --dry-run ...` -> `launch --dry-run ...` (P0-08).
    if raw_argv[0] == "--from" or raw_argv[0].startswith("--from="):
        return _cmd_setup(raw_argv, repo_root=root, paths=resolved_paths, legacy_runner=legacy_runner, env=env)
    launch_flags = {"--dry-run", "--gui", "--headless", "--plain", "--yes", "--check", "--download-model",
                    "--no-browser", "--models-dir", "--import-model"}
    if raw_argv[0].startswith("-") and any(t.partition("=")[0] in launch_flags for t in options):
        from . import launch as _launch

        return _launch.main(["launch", *raw_argv], paths=resolved_paths)

    # 1A: Recognize --mcp-config before routing and reject it on unrelated subcommands!
    _pre_sub = raw_argv[0] if (raw_argv and raw_argv[0] in SUBCOMMANDS) else None
    _has_mcp_flag = any(t == "--mcp-config" or t.startswith("--mcp-config=") for t in (raw_argv[: raw_argv.index("--")] if "--" in raw_argv else raw_argv))
    if _has_mcp_flag and _pre_sub not in (None, "serve", "launch"):
        print(f"maya_app: error: --mcp-config is not accepted on subcommand {_pre_sub!r}", file=sys.stderr)
        return 2

    reg, _ = _load_registry_safe(root)
    try:
        _decision_argv = raw_argv
        if _has_mcp_flag:
            _, _decision_argv = extract_mcp_config_arg(raw_argv)
        decision = detect_routing_decision(_decision_argv, reg=reg, env=env)
    except (cli_aliases.CliAliasError, config_store.ConfigStoreError) as exc:
        print(f"maya_app: error: {exc}", file=sys.stderr)
        return 2

    if decision.target == "legacy":
        return delegate_to_legacy(raw_argv, repo_root=root, runner=legacy_runner)

    if decision.strict_scope and decision.translation.out_of_scope_models:
        oos_id = decision.translation.out_of_scope_models[0]
        err = registry.OutOfScopeModelError(oos_id)
        print(f"maya_app: error: {err}", file=sys.stderr)
        return 2

    subcmd = decision.subcommand
    sub_args = raw_argv[1:] if subcmd is not None else raw_argv

    try:
        if subcmd in ("launch", "wizard", "paths"):
            from . import launch as _launch

            l_args: List[str] = [subcmd]
            if global_opts.get("data_dir") is not None:
                l_args.extend(["--data-dir", str(d_dir)])
            l_args.extend(list(sub_args))
            return _launch.main(l_args, paths=resolved_paths)
        if subcmd == "serve":
            serve_args = (["--core-bin", str(explicit_core_bin)] if explicit_core_bin is not None else []) + list(sub_args)
            return _cmd_serve(serve_args, repo_root=root, paths=resolved_paths, allow_dev_binary=allow_dev_binary, env=env)
        if subcmd == "install":
            return _cmd_install(sub_args, data_dir=d_dir, env=env)
        if subcmd == "update":
            return _cmd_update(sub_args, data_dir=d_dir, env=env)
        if subcmd == "bundle":
            return _cmd_bundle(sub_args, data_dir=d_dir, env=env)
        if subcmd == "setup":
            return _cmd_setup(sub_args, repo_root=root, paths=resolved_paths, legacy_runner=legacy_runner, env=env)
        # Bare launcher flags use the verified saved selection. A model path,
        # direct config or native options still select the low-level serve route.
        launch_keys = {"--gpus", "--gpu", "--host", "--port", "--max-context", "--context", "--parallel",
                       "--kv", "--vram-reserve-mib", "--ram-gb", "--ablation", "--ablate"}
        flags = {arg.partition("=")[0] for arg in options if arg.startswith("--")}
        if (flags & launch_keys and not explicit_core_bin and not allow_dev_binary
                and flags <= launch_keys | {"--model", "--quant", "--backend", "--cpu", "--api-key", "--model-dir"}):
            from . import launch as _launch

            return _launch.main(["launch", *raw_argv], paths=resolved_paths)
        serve_args = (["--core-bin", str(explicit_core_bin)] if explicit_core_bin is not None else []) + list(sub_args)
        return _cmd_serve(serve_args, repo_root=root, paths=resolved_paths, allow_dev_binary=allow_dev_binary, env=env)
    except (
        registry.RegistryError,
        cli_aliases.CliAliasError,
        config_store.ConfigStoreError,
        install.InstallError,
        install.CryptoError,
        install.DownloadError,
        serve.EngineError,
    ) as exc:
        print(f"maya_app: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


__all__ = [
    "NATIVE_GENERATION_ONLY_OPTIONS",
    "NATIVE_NON_SERVE_ONLY_OPTIONS",
    "NATIVE_SERVE_COMPATIBLE_OPTIONS",
    "SUBCOMMANDS",
    "RoutingDecision",
    "build_engine_command",
    "build_plan",
    "build_probe_report",
    "default_data_dir",
    "default_repo_root",
    "delegate_to_legacy",
    "detect_routing_decision",
    "find_maya_core_binary",
    "get_serve_cli_flags",
    "main",
    "validate_no_app_only_engine_args",
]
