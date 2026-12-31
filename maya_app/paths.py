# SPDX-License-Identifier: MIT
"""OS-standard per-user paths and safe no-console UTF-8 logging for MayaEngine.

Provides writable per-user data, config, cache, models, and log directories on
Windows, Linux, and macOS without requiring a source checkout. Safe when
``sys.stdout`` or ``sys.stderr`` is ``None`` (such as Windows ``pythonw.exe``
GUI launches) and across non-ASCII usernames or paths containing spaces.
"""

from __future__ import annotations

import datetime as _dt
import io
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Union

APP_DIR_NAME_WINDOWS = "MayaEngine"
APP_DIR_NAME_MACOS = "MayaEngine"
APP_DIR_NAME_LINUX = "maya-engine"

ENV_DATA_DIR = "MAYA_DATA_DIR"
ENV_CONFIG_DIR = "MAYA_CONFIG_DIR"
ENV_CACHE_DIR = "MAYA_CACHE_DIR"
ENV_LOG_DIR = "MAYA_LOG_DIR"
ENV_MODELS_DIR = "MAYA_MODELS_DIR"


@dataclass(frozen=True)
class MayaPaths:
    """Resolved per-user directory layout for an installed MayaEngine instance."""

    data_dir: Path
    config_dir: Path
    cache_dir: Path
    log_dir: Path
    models_dir: Path

    @property
    def active_release_file(self) -> Path:
        return self.data_dir / "active_release.json"

    @property
    def releases_dir(self) -> Path:
        return self.data_dir / "releases"

    @property
    def active_discovery_dir(self) -> Path:
        return self.data_dir / "active"

    @property
    def library_file(self) -> Path:
        return self.data_dir / "library.json"

    @property
    def instance_lock_file(self) -> Path:
        return self.data_dir / "maya-instance.lock"

    @property
    def instance_state_file(self) -> Path:
        return self.data_dir / "maya-instance.json"

    @property
    def launch_log_file(self) -> Path:
        return self.log_dir / "maya-launch.log"

    @property
    def settings_file(self) -> Path:
        return self.config_dir / "settings.json"

    @property
    def managed_configs_dir(self) -> Path:
        """Isolated directory for registered per-model JSON configs (separate from installation state)."""
        return self.config_dir / "models"

    def ensure_dirs(self) -> "MayaPaths":
        """Create all per-user directories safely if they do not exist."""
        for directory in (
            self.data_dir,
            self.config_dir,
            self.managed_configs_dir,
            self.cache_dir,
            self.log_dir,
            self.models_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self

    def to_dict(self) -> dict[str, str]:
        return {
            "data_dir": str(self.data_dir),
            "config_dir": str(self.config_dir),
            "cache_dir": str(self.cache_dir),
            "log_dir": str(self.log_dir),
            "models_dir": str(self.models_dir),
            "active_release_file": str(self.active_release_file),
            "launch_log_file": str(self.launch_log_file),
        }


def _clean_path(raw: Union[str, os.PathLike[str]]) -> Path:
    text = os.fspath(raw)
    if "\x00" in text:
        raise ValueError("path must not contain NUL bytes")
    return Path(text).expanduser().resolve()


def resolve_paths(
    *,
    data_dir: Optional[Union[str, os.PathLike[str]]] = None,
    env: Optional[Mapping[str, str]] = None,
    platform_name: Optional[str] = None,
    home: Optional[Path] = None,
) -> MayaPaths:
    """Resolve OS-standard per-user directories (honoring explicit ``data_dir`` or ``MAYA_DATA_DIR``).

    When ``data_dir`` (or ``MAYA_DATA_DIR``) is explicitly provided, config,
    cache, logs, and models default inside that isolated root unless overridden
    individually via ``MAYA_CONFIG_DIR`` / ``MAYA_CACHE_DIR`` / ``MAYA_LOG_DIR``
    / ``MAYA_MODELS_DIR``.
    """
    eff_env = os.environ if env is None else env
    plat = (platform_name or sys.platform).lower()
    user_home = home if home is not None else Path.home()

    explicit_root_raw = data_dir if data_dir is not None else eff_env.get(ENV_DATA_DIR)
    if explicit_root_raw:
        root = _clean_path(explicit_root_raw)
        cfg = _clean_path(eff_env[ENV_CONFIG_DIR]) if eff_env.get(ENV_CONFIG_DIR) else (root / "config")
        cache = _clean_path(eff_env[ENV_CACHE_DIR]) if eff_env.get(ENV_CACHE_DIR) else (root / "cache")
        logs = _clean_path(eff_env[ENV_LOG_DIR]) if eff_env.get(ENV_LOG_DIR) else (root / "logs")
        models = _clean_path(eff_env[ENV_MODELS_DIR]) if eff_env.get(ENV_MODELS_DIR) else (root / "models")
        return MayaPaths(
            data_dir=root,
            config_dir=cfg,
            cache_dir=cache,
            log_dir=logs,
            models_dir=models,
        )

    if plat.startswith("win"):
        local_app = Path(eff_env.get("LOCALAPPDATA") or (user_home / "AppData" / "Local"))
        roaming_app = Path(eff_env.get("APPDATA") or (user_home / "AppData" / "Roaming"))
        base_data = local_app / APP_DIR_NAME_WINDOWS
        base_cfg = roaming_app / APP_DIR_NAME_WINDOWS
        base_cache = base_data / "cache"
        base_logs = base_data / "logs"
        base_models = base_data / "models"
    elif plat == "darwin":
        lib = user_home / "Library"
        base_data = lib / "Application Support" / APP_DIR_NAME_MACOS
        base_cfg = base_data / "config"
        base_cache = lib / "Caches" / APP_DIR_NAME_MACOS
        base_logs = lib / "Logs" / APP_DIR_NAME_MACOS
        base_models = base_data / "models"
    else:
        xdg_data = Path(eff_env.get("XDG_DATA_HOME") or (user_home / ".local" / "share"))
        xdg_cfg = Path(eff_env.get("XDG_CONFIG_HOME") or (user_home / ".config"))
        xdg_cache = Path(eff_env.get("XDG_CACHE_HOME") or (user_home / ".cache"))
        xdg_state = Path(eff_env.get("XDG_STATE_HOME") or (user_home / ".local" / "state"))
        base_data = xdg_data / APP_DIR_NAME_LINUX
        base_cfg = xdg_cfg / APP_DIR_NAME_LINUX
        base_cache = xdg_cache / APP_DIR_NAME_LINUX
        base_logs = xdg_state / APP_DIR_NAME_LINUX / "logs"
        base_models = base_data / "models"

    return MayaPaths(
        data_dir=base_data.resolve(),
        config_dir=(_clean_path(eff_env[ENV_CONFIG_DIR]) if eff_env.get(ENV_CONFIG_DIR) else base_cfg.resolve()),
        cache_dir=(_clean_path(eff_env[ENV_CACHE_DIR]) if eff_env.get(ENV_CACHE_DIR) else base_cache.resolve()),
        log_dir=(_clean_path(eff_env[ENV_LOG_DIR]) if eff_env.get(ENV_LOG_DIR) else base_logs.resolve()),
        models_dir=(_clean_path(eff_env[ENV_MODELS_DIR]) if eff_env.get(ENV_MODELS_DIR) else base_models.resolve()),
    )


class _NullUTF8Writer(io.TextIOBase):
    """No-op UTF-8 text stream used when a GUI process runs without a console."""

    encoding = "utf-8"

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        return len(s)

    def flush(self) -> None:
        return None


def ensure_safe_utf8_runtime(*, log_file: Optional[Path] = None) -> None:
    """Configure UTF-8 stdio safely, installing a non-crashing stream when no console exists."""
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    for attr in ("stdout", "stderr"):
        stream = getattr(sys, attr, None)
        if stream is None:
            if log_file is not None:
                try:
                    log_file.parent.mkdir(parents=True, exist_ok=True)
                    setattr(sys, attr, log_file.open("a", encoding="utf-8", errors="replace"))
                    continue
                except OSError:
                    pass
            setattr(sys, attr, _NullUTF8Writer())
            continue
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError, AttributeError):
                pass

    stdin = getattr(sys, "stdin", None)
    if stdin is not None:
        reconf = getattr(stdin, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError, AttributeError):
                pass


def configure_file_logger(
    log_path: Path,
    *,
    logger_name: str = "maya_app.launch",
    level: int = logging.INFO,
) -> logging.Logger:
    """Return a UTF-8 file logger that works reliably with or without a console."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    resolved = str(log_path.resolve())
    for existing in list(logger.handlers):
        if isinstance(existing, logging.FileHandler) and getattr(existing, "baseFilename", None) == resolved:
            return logger

    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass

    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8", delay=False)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


def close_logger_handlers(logger_name: str = "maya_app.launch") -> None:
    """Close and detach all file handlers cleanly (avoids ResourceWarning on Windows/tests)."""
    logger = logging.getLogger(logger_name)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


def append_utf8_log(log_path: Path, message: str) -> Path:
    """Append a single timestamped UTF-8 line to ``log_path`` without holding an open descriptor."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    with log_path.open("a", encoding="utf-8", errors="replace") as fh:
        fh.write(f"{ts} {message}\n")
    return log_path


__all__ = [
    "APP_DIR_NAME_LINUX",
    "APP_DIR_NAME_MACOS",
    "APP_DIR_NAME_WINDOWS",
    "ENV_CACHE_DIR",
    "ENV_CONFIG_DIR",
    "ENV_DATA_DIR",
    "ENV_LOG_DIR",
    "ENV_MODELS_DIR",
    "MayaPaths",
    "append_utf8_log",
    "close_logger_handlers",
    "configure_file_logger",
    "ensure_safe_utf8_runtime",
    "resolve_paths",
]
