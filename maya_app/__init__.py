# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/modules.md
"""Unified Maya-Core application package.

Exports the complete clean-room ``maya_app`` runtime surface with strict
6-model scope (``qwen4moe``, ``ik2``, ``nemochonk``, ``glm53``, ``ds4``,
``hy4``):
  - ``registry``      Manifest registry & scope enforcement
  - ``cli_aliases``   Legacy CLI alias translation
  - ``config_store``  Atomic per-model config store & migration
  - ``tok``           Byte-level BPE, SentencePiece, Unigram, GGUF/HF loaders
  - ``chat``          Chat template renderer & 6-model dialect plugins
  - ``serve``         ``maya-core --serve`` process manager, HTTP/1.1 SSE + Web UI, loop guard
  - ``install``       Ed25519 + SHA-256 atomic installer, resumable downloader, offline bundles
  - ``cli``           Unified CLI entry point (``python3 -m maya_app``)
"""

from __future__ import annotations

import os as _os
import sys as _sys

# N01: Never write __pycache__/*.pyc into signed immutable release inventories during import.
_sys.dont_write_bytecode = True
_os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

from . import chat, cli, cli_aliases, config_store, install, registry, runtime_parity, serve, tok
from .cli_aliases import (
    CANONICAL_VALUE_FLAGS,
    LEGACY_CLI_ALIASES,
    AliasHit,
    CliAliasError,
    CliAliasSpec,
    TranslationResult,
    canonical_flag_for,
    describe_aliases,
    translate_cli_args,
)
from .config_store import (
    CANONICAL_ENGINE,
    CONFIG_SCHEMA_VERSION,
    DEFAULT_IGNORE_DIFF_KEYS,
    LEGACY_CONFIG_KEY_MAP,
    ConfigChange,
    ConfigDiff,
    ConfigStore,
    ConfigStoreError,
    MigrationResult,
    SaveResult,
    apply_user_overrides,
    backup_path_for,
    config_path_for,
    diff_config,
    migrate_legacy_config,
    read_config,
    save_config,
)
from .registry import (
    ALLOWED_BACKENDS,
    ALLOWED_FORMATS,
    CONFIG_SCHEMA_TYPES,
    ENGINE_ABI_MAJOR,
    ENGINE_ABI_MINOR,
    IN_SCOPE_MODEL_IDS,
    MANIFEST_MAX_BYTES,
    MODEL_ALIAS_MAP,
    OUT_OF_SCOPE_MODEL_IDS,
    OUT_OF_SCOPE_REASONS,
    OUT_OF_SCOPE_VARIANT_MAP,
    SCHEMA_VERSION,
    AmbiguousModuleError,
    ConfigValidationError,
    Manifest,
    ManifestError,
    ModelRegistry,
    ModuleAbi,
    OutOfScopeModelError,
    RegistryError,
    ScopeNotice,
    UnknownArchitectureError,
    UnknownModelError,
    default_models_dir,
    load_registry,
    normalize_backend,
    normalize_model_key,
    strict_json_loads,
    validate_config_value,
)

__version__ = "2.0.4"

__all__ = [
    "__version__",
    # unified submodules
    "registry",
    "cli_aliases",
    "config_store",
    "tok",
    "chat",
    "serve",
    "install",
    "runtime_parity",
    "cli",
    # registry exports
    "ALLOWED_BACKENDS",
    "ALLOWED_FORMATS",
    "CONFIG_SCHEMA_TYPES",
    "ENGINE_ABI_MAJOR",
    "ENGINE_ABI_MINOR",
    "IN_SCOPE_MODEL_IDS",
    "MANIFEST_MAX_BYTES",
    "MODEL_ALIAS_MAP",
    "OUT_OF_SCOPE_MODEL_IDS",
    "OUT_OF_SCOPE_REASONS",
    "OUT_OF_SCOPE_VARIANT_MAP",
    "SCHEMA_VERSION",
    "AmbiguousModuleError",
    "ConfigValidationError",
    "Manifest",
    "ManifestError",
    "ModelRegistry",
    "ModuleAbi",
    "OutOfScopeModelError",
    "RegistryError",
    "ScopeNotice",
    "UnknownArchitectureError",
    "UnknownModelError",
    "default_models_dir",
    "load_registry",
    "normalize_backend",
    "normalize_model_key",
    "strict_json_loads",
    "validate_config_value",
    # cli_aliases exports
    "CANONICAL_VALUE_FLAGS",
    "LEGACY_CLI_ALIASES",
    "AliasHit",
    "CliAliasError",
    "CliAliasSpec",
    "TranslationResult",
    "canonical_flag_for",
    "describe_aliases",
    "translate_cli_args",
    # config_store exports
    "CANONICAL_ENGINE",
    "CONFIG_SCHEMA_VERSION",
    "DEFAULT_IGNORE_DIFF_KEYS",
    "LEGACY_CONFIG_KEY_MAP",
    "ConfigChange",
    "ConfigDiff",
    "ConfigStore",
    "ConfigStoreError",
    "MigrationResult",
    "SaveResult",
    "apply_user_overrides",
    "backup_path_for",
    "config_path_for",
    "diff_config",
    "migrate_legacy_config",
    "read_config",
    "save_config",
]
