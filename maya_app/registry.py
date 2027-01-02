# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/modules.md
"""Clean-room manifest-driven model registry for ``maya_app``.

Discovers ``models/<id>/manifest.json`` manifests with full schema-1
compatibility with ``maya-core/python/core_registry.py`` and enforces the strict
6-model Maya-Core cutover scope:

- In-scope (6): ``qwen4moe``, ``ik2``, ``nemochonk``, ``glm53``, ``ds4``, ``hy4``
- Out-of-scope (5): ``mm3``, ``ling``, ``qwen38``, ``glm53-744b``, ``ik2-small``

Standard-library only, Python 3.10+.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
ENGINE_ABI_MAJOR = 1
ENGINE_ABI_MINOR = 0
MANIFEST_MAX_BYTES = 1024 * 1024

ALLOWED_FORMATS: Tuple[str, ...] = ("gguf", "fitq", "exl3")
ALLOWED_BACKENDS: Tuple[str, ...] = ("cpu", "cuda", "hip", "sycl", "metal")
CONFIG_SCHEMA_TYPES: Tuple[str, ...] = ("u32", "i32", "i64", "u64", "f32", "bool", "str")

IN_SCOPE_MODEL_IDS: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "nemochonk",
    "glm53",
    "ds4",
    "hy4",
)

OUT_OF_SCOPE_MODEL_IDS: Tuple[str, ...] = (
    "mm3",
    "ling",
    "qwen38",
    "glm53-744b",
    "ik2-small",
)

_IN_SCOPE_SET = frozenset(IN_SCOPE_MODEL_IDS)
_OUT_OF_SCOPE_SET = frozenset(OUT_OF_SCOPE_MODEL_IDS)

V1248_RELEASE_URL = "https://github.com/mw00/MayaEngine/releases/tag/v1.2.48"
V1245_RELEASE_URL = V1248_RELEASE_URL

OUT_OF_SCOPE_REASONS: Mapping[str, str] = {
    "mm3": f"MiniMax-M3.1-Flash (mm3) is retired in v2.0.0; use v1.2.48 ({V1248_RELEASE_URL}). Your files remain intact.",
    "ling": f"Ling-3.2-air (ling) is retired in v2.0.0; use v1.2.48 ({V1248_RELEASE_URL}). Your files remain intact.",
    "qwen38": f"Qwen-3.8-Flash-Next (qwen38) is retired in v2.0.0; use v1.2.48 ({V1248_RELEASE_URL}). Your files remain intact.",
    "glm53-744b": f"GLM-5.3 744B (glm53-744b) is retired in v2.0.0 (only GLM-5.3-Flash is supported); use v1.2.48 ({V1248_RELEASE_URL}). Your files remain intact.",
    "ik2-small": f"Inkling 2 Small (48L / 4608 dim / 1 loop) is retired in v2.0.0 (only Inkling 2 Mini 24L / 2304 dim / 3 loops is supported); use v1.2.48 ({V1248_RELEASE_URL}). Your files remain intact.",
}

# Canonical model & family aliases covering both in-scope and out-of-scope names
# so out-of-scope requests are always identified loudly rather than misrouted.
MODEL_ALIAS_MAP: Mapping[str, str] = {
    # In-scope models
    "qwen4moe": "qwen4moe",
    "qwen4exp": "qwen4moe",
    "qwen4_moe": "qwen4moe",
    "maya-qwen4moe": "qwen4moe",
    "ik2": "ik2",
    "inkling2": "ik2",
    "inkling-2": "ik2",
    "inkling2-mini": "ik2",
    "inkling-2-mini": "ik2",
    "maya-ik2": "ik2",
    "nemochonk": "nemochonk",
    "nc": "nemochonk",
    "mistral5": "nemochonk",
    "mistral5-nano": "nemochonk",
    "nemochonk-nano-95b": "nemochonk",
    "maya-nemochonk": "nemochonk",
    "glm53": "glm53",
    "glm": "glm53",
    "glm5_3": "glm53",
    "glm5.3": "glm53",
    "glm53-flash": "glm53",
    "glm-5.3-flash": "glm53",
    "maya-glm": "glm53",
    "ds4": "ds4",
    "deepseek": "ds4",
    "deepseek4": "ds4",
    "deepseek41": "ds4",
    "deepseek-v4.1-flash": "ds4",
    "deepseek-v4.1-flash-1214": "ds4",
    "maya-ds4": "ds4",
    "hy4": "hy4",
    "hy4_flash": "hy4",
    "hy4-flash": "hy4",
    "hy_v4_flash": "hy4",
    "maya-hy4": "hy4",
    # Out-of-scope models & variants
    "mm3": "mm3",
    "minimax": "mm3",
    "minimax_m3": "mm3",
    "minimax-m3": "mm3",
    "minimax-m3.1-flash": "mm3",
    "minimax-maya-xs": "mm3",
    "minimax-maya-s": "mm3",
    "ling": "ling",
    "ling3_2": "ling",
    "ling3.2": "ling",
    "ling-3.2-air": "ling",
    "qwen38": "qwen38",
    "qwen": "qwen38",
    "qwen3_8": "qwen38",
    "qwen3.8": "qwen38",
    "cyber-frost": "qwen38",
    "cyber_frost": "qwen38",
    "glm53-744b": "glm53-744b",
    "glm53_744b": "glm53-744b",
    "glm-5.3-744b": "glm53-744b",
    "ik2-small": "ik2-small",
    "ik2_small": "ik2-small",
    "inkling2-small": "ik2-small",
    "inkling2_small": "ik2-small",
    "inkling-2-small": "ik2-small",
}

# Variant IDs declared inside in-scope manifests that map to out-of-scope models.
OUT_OF_SCOPE_VARIANT_MAP: Mapping[str, str] = {
    "glm53-744b": "glm53-744b",
    "inkling2-small": "ik2-small",
    "inkling-2-small": "ik2-small",
    "ik2-small": "ik2-small",
}

_BACKEND_ALIASES: Mapping[str, str] = {
    "intel": "sycl",
    "amd": "hip",
    "rocm": "hip",
    "nvidia": "cuda",
    "gpu": "cuda",
}

_MODULE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class RegistryError(Exception):
    """Base error raised by the ``maya_app`` manifest registry."""


class DeepSeekEXL3Error(RegistryError):
    """The checkpoint is identifiable, but this core cannot bind its companions."""

    def __init__(self) -> None:
        super().__init__(
            "DeepSeek EXL3 cannot be activated safely. This core cannot bind the required "
            "Engram tables or the bundled drafter and vision tensors. Use a supported "
            "DeepSeek GGUF or keep using the complete EXL3 model with v1.2.48."
        )


class ManifestError(RegistryError):
    """Raised when a manifest or catalog file fails schema-1 validation."""


class ConfigValidationError(RegistryError):
    """Raised when a setting value does not satisfy a manifest config_schema type."""


class UnknownModelError(RegistryError):
    """Raised when a requested model id or alias is not known to the registry."""


class OutOfScopeModelError(RegistryError):
    """Raised loudly when an operation targets a model outside the 6-model cutover scope."""

    def __init__(
        self,
        model_id: str,
        *,
        reason: Optional[str] = None,
        in_scope: Sequence[str] = IN_SCOPE_MODEL_IDS,
    ) -> None:
        self.model_id = model_id
        self.in_scope = tuple(in_scope)
        self.reason = reason or OUT_OF_SCOPE_REASONS.get(
            model_id,
            f"model {model_id!r} is outside the 6-model Maya-Core cutover scope",
        )
        allowed = ", ".join(self.in_scope)
        super().__init__(f"OUT OF SCOPE: {self.reason}; in-scope models: {allowed}")


class UnknownArchitectureError(RegistryError):
    """Raised when no in-scope manifest matches a format and architecture."""

    def __init__(
        self,
        message: str,
        *,
        fmt: str = "",
        architecture: str = "",
        supported: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.fmt = fmt
        self.architecture = architecture
        self.supported = tuple(supported)


class AmbiguousModuleError(RegistryError):
    """Raised when multiple manifests tie with the same highest match score."""

    def __init__(self, message: str, *, candidates: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.candidates = tuple(candidates)


def _pairs_no_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    raise ValueError(f"invalid JSON constant: {token}")


def strict_json_loads(text: str) -> Any:
    """Parse JSON while rejecting duplicate keys and NaN/Infinity literals."""
    return json.loads(
        text,
        object_pairs_hook=_pairs_no_duplicates,
        parse_constant=_reject_constant,
    )


def _read_json_limited(path: Path, *, max_bytes: int = MANIFEST_MAX_BYTES, label: str = "manifest") -> Any:
    if path.is_symlink() or not path.is_file():
        raise ManifestError(f"{label}: {path} is missing, symlinked, or not a regular file")
    try:
        with path.open("rb") as handle:
            payload = handle.read(max_bytes + 1)
    except OSError as exc:
        raise ManifestError(f"{label}: unable to read {path}: {exc}") from exc
    if not payload:
        raise ManifestError(f"{label}: {path} is empty")
    if len(payload) > max_bytes:
        raise ManifestError(f"{label}: {path} exceeds {max_bytes} byte limit")
    try:
        decoded = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ManifestError(f"{label}: {path} is not valid UTF-8: {exc}") from exc
    try:
        return strict_json_loads(decoded)
    except ValueError as exc:
        raise ManifestError(f"{label}: {path}: {exc}") from exc


def validate_safe_version_token(value: Any, *, field_name: str) -> str:
    """Enforce native ``manifest.cpp`` ``safe_version_token`` rules (printable ASCII, no space/ctrl/sep)."""
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ManifestError(f"{field_name} must be a non-empty string")
    for ch in value:
        code = ord(ch)
        if code <= 0x20 or code >= 0x7F or ch in ("/", "\\"):
            raise ManifestError(
                f"invalid characters in manifest field {field_name!r}: {value!r} "
                "(spaces, control characters, non-ASCII, and path separators are forbidden)"
            )
    return value


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_plain_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _expect_uint(mapping: Mapping[str, Any], key: str, *, upper: int = 2**32 - 1) -> int:
    if key not in mapping:
        raise ManifestError(f"missing required field {key!r}")
    val = mapping[key]
    if not _is_plain_int(val) or val < 0 or val > upper:
        raise ManifestError(f"field {key!r} must be an unsigned integer")
    return int(val)


def _expect_str_list(
    mapping: Mapping[str, Any],
    key: str,
    *,
    required: bool = False,
    non_empty: bool = False,
) -> List[str]:
    if key not in mapping:
        if required:
            raise ManifestError(f"missing required field {key!r}")
        return []
    raw = mapping[key]
    if not isinstance(raw, list):
        raise ManifestError(f"field {key!r} must be a JSON array")
    items: List[str] = []
    for item in raw:
        if not isinstance(item, str) or not item or "\x00" in item:
            raise ManifestError(f"field {key!r} must contain non-empty strings")
        items.append(item)
    if non_empty and not items:
        raise ManifestError(f"field {key!r} must not be empty")
    return items


def normalize_backend(value: Optional[str]) -> Optional[str]:
    """Normalize backend names (e.g. ``intel`` -> ``sycl``, ``amd``/``rocm`` -> ``hip``)."""
    if value is None:
        return None
    cleaned = str(value).strip().lower()
    if not cleaned:
        return None
    if "+" in cleaned:
        parts = [_BACKEND_ALIASES.get(seg.strip(), seg.strip()) for seg in cleaned.split("+") if seg.strip()]
        return "+".join(parts) if parts else None
    return _BACKEND_ALIASES.get(cleaned, cleaned)


def validate_config_value(key: str, kind: str, value: Any) -> Any:
    """Validate and coerce a config value against a manifest ``config_schema`` type."""
    if kind == "bool":
        if not isinstance(value, bool):
            raise ConfigValidationError(f"{key}: expected bool, got {type(value).__name__}")
        return value
    if kind == "str":
        if not isinstance(value, str):
            raise ConfigValidationError(f"{key}: expected str, got {type(value).__name__}")
        return value
    if kind == "f32":
        if not _is_plain_number(value) or not math.isfinite(float(value)):
            raise ConfigValidationError(f"{key}: expected finite number for f32")
        return float(value)
    bounds = {
        "u32": (0, 2**32 - 1),
        "i32": (-(2**31), 2**31 - 1),
        "u64": (0, 2**64 - 1),
        "i64": (-(2**63), 2**63 - 1),
    }
    if kind not in bounds:
        raise ConfigValidationError(f"{key}: unsupported config_schema type {kind!r}")
    if not _is_plain_int(value):
        raise ConfigValidationError(f"{key}: expected integer for {kind}")
    lo, hi = bounds[kind]
    if value < lo or value > hi:
        raise ConfigValidationError(f"{key}: value {value} out of range for {kind}")
    return int(value)


def normalize_model_key(raw: str) -> str:
    """Normalize a user-provided model name or alias to its canonical id if known."""
    cleaned = raw.strip().lower()
    if not cleaned:
        return ""
    if cleaned in MODEL_ALIAS_MAP:
        return MODEL_ALIAS_MAP[cleaned]
    underscored = cleaned.replace("-", "_")
    if underscored in MODEL_ALIAS_MAP:
        return MODEL_ALIAS_MAP[underscored]
    dotted = underscored.replace(".", "_")
    if dotted in MODEL_ALIAS_MAP:
        return MODEL_ALIAS_MAP[dotted]
    return cleaned


@dataclass(frozen=True)
class ModuleAbi:
    """Module ABI version declared in ``manifest.json``."""

    major: int
    minor: int

    def compatible_with(
        self,
        engine_major: int = ENGINE_ABI_MAJOR,
        engine_minor: int = ENGINE_ABI_MINOR,
    ) -> bool:
        return self.major == engine_major and self.minor <= engine_minor

    def incompatibility_reason(
        self,
        engine_major: int = ENGINE_ABI_MAJOR,
        engine_minor: int = ENGINE_ABI_MINOR,
    ) -> str:
        if self.compatible_with(engine_major, engine_minor):
            return ""
        return f"requires ABI {self.major}.{self.minor}, engine provides {engine_major}.{engine_minor}"


@dataclass(frozen=True)
class ScopeNotice:
    """Structured record of an out-of-scope model or variant filtered during discovery."""

    model_id: str
    kind: str  # "manifest" or "variant"
    parent_model_id: Optional[str]
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "kind": self.kind,
            "parent_model_id": self.parent_model_id,
            "message": self.message,
        }


@dataclass
class Manifest:
    """Schema-1 model manifest compatible with ``models/<id>/manifest.json``."""

    id: str
    display_name: str
    schema: int
    abi: ModuleAbi
    formats: List[str]
    gguf_architectures: List[str]
    hf_model_types: List[str]
    discriminators: Dict[str, str]
    capabilities: Dict[str, Any]
    hardware: Dict[str, Any]
    config_schema: Dict[str, str]
    metadata_keys: List[str]
    defaults: Dict[str, Any]
    chat: Dict[str, Any]
    info_keys: List[Dict[str, Any]]
    tests: Dict[str, Any]
    cli_aliases: List[str]
    legacy_config_keys: List[str]
    policy: Dict[str, Any]
    side_files: List[Any]
    variants: List[Any]
    license: Optional[str]
    raw: Dict[str, Any] = field(repr=False)
    path: Optional[str] = None
    installed: bool = False
    source: str = "in-tree"
    module_version: Optional[str] = None
    build_id: Optional[str] = None

    @property
    def in_scope(self) -> bool:
        return self.id in _IN_SCOPE_SET

    @property
    def in_scope_variants(self) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        for entry in self.variants:
            if not isinstance(entry, dict):
                continue
            vid = str(entry.get("id") or "").strip().lower()
            if vid in OUT_OF_SCOPE_VARIANT_MAP:
                continue
            kept.append(dict(entry))
        return kept

    @property
    def out_of_scope_variants(self) -> List[Tuple[str, Dict[str, Any]]]:
        filtered: List[Tuple[str, Dict[str, Any]]] = []
        for entry in self.variants:
            if not isinstance(entry, dict):
                continue
            vid = str(entry.get("id") or "").strip().lower()
            if vid in OUT_OF_SCOPE_VARIANT_MAP:
                filtered.append((OUT_OF_SCOPE_VARIANT_MAP[vid], dict(entry)))
        return filtered

    @classmethod
    def from_dict(
        cls,
        data: Any,
        *,
        path: Optional[str] = None,
        installed: bool = False,
        source: str = "in-tree",
        require_build_id: bool = False,
    ) -> "Manifest":
        if not isinstance(data, dict):
            raise ManifestError("manifest root must be a JSON object")
        schema = _expect_uint(data, "schema")
        if schema != SCHEMA_VERSION:
            raise ManifestError(f"unsupported manifest schema {schema} (expected {SCHEMA_VERSION})")

        mid = data.get("id")
        if not isinstance(mid, str) or not _MODULE_ID_RE.match(mid):
            raise ManifestError(f"invalid module id {mid!r}")

        display = data.get("display_name")
        if not isinstance(display, str) or not display or "\x00" in display:
            raise ManifestError("display_name must be a non-empty string")

        abi_raw = data.get("module_abi")
        if not isinstance(abi_raw, dict):
            raise ManifestError("missing module_abi object")
        abi = ModuleAbi(_expect_uint(abi_raw, "major"), _expect_uint(abi_raw, "minor"))

        formats = _expect_str_list(data, "formats", required=True, non_empty=True)
        for fmt in formats:
            if fmt not in ALLOWED_FORMATS:
                raise ManifestError(f"unknown format {fmt!r}")

        gguf_arch = _expect_str_list(data, "gguf_architecture")
        hf_types = _expect_str_list(data, "hf_model_types")
        if not gguf_arch and not hf_types:
            raise ManifestError("manifest must declare gguf_architecture or hf_model_types")

        discriminators: Dict[str, str] = {}
        if "discriminators" in data:
            raw_disc = data["discriminators"]
            if not isinstance(raw_disc, dict):
                raise ManifestError("discriminators must be a JSON object")
            for key, val in raw_disc.items():
                if not isinstance(key, str) or not key or "\x00" in key:
                    raise ManifestError("invalid discriminator key")
                if not isinstance(val, str) or not val or "\x00" in val:
                    raise ManifestError(f"discriminator value for {key!r} must be a non-empty string")
                discriminators[key] = val

        capabilities: Dict[str, Any] = {}
        if "capabilities" in data:
            raw_caps = data["capabilities"]
            if not isinstance(raw_caps, dict):
                raise ManifestError("capabilities must be a JSON object")
            for flag in ("vision", "mtp", "parallel"):
                if flag in raw_caps and not isinstance(raw_caps[flag], bool):
                    raise ManifestError(f"capabilities.{flag} must be a boolean")
            if "drafter" in raw_caps and (not isinstance(raw_caps["drafter"], str) or not raw_caps["drafter"]):
                raise ManifestError("capabilities.drafter must be a non-empty string")
            capabilities = dict(raw_caps)

        hardware: Dict[str, Any] = {}
        if "hardware" in data:
            raw_hw = data["hardware"]
            if not isinstance(raw_hw, dict):
                raise ManifestError("hardware must be a JSON object")
            hardware = dict(raw_hw)
            if "backends" in raw_hw:
                backends = _expect_str_list(raw_hw, "backends")
                for backend in backends:
                    if backend not in ALLOWED_BACKENDS:
                        raise ManifestError(f"unknown hardware backend {backend!r}")
                hardware["backends"] = backends
            if "min_cuda_cc" in raw_hw:
                if not _is_plain_int(raw_hw["min_cuda_cc"]) or raw_hw["min_cuda_cc"] < 0:
                    raise ManifestError("hardware.min_cuda_cc must be an unsigned integer")

        config_schema: Dict[str, str] = {}
        if "config_schema" in data:
            raw_cs = data["config_schema"]
            if not isinstance(raw_cs, dict):
                raise ManifestError("config_schema must be a JSON object")
            for key, kind in raw_cs.items():
                if not isinstance(key, str) or not key:
                    raise ManifestError("config_schema keys must be non-empty strings")
                if kind not in CONFIG_SCHEMA_TYPES:
                    raise ManifestError(f"unknown config_schema type {kind!r} for {key!r}")
                config_schema[key] = kind

        metadata_keys = _expect_str_list(data, "metadata_keys")

        defaults: Dict[str, Any] = {}
        if "defaults" in data:
            if not isinstance(data["defaults"], dict):
                raise ManifestError("defaults must be a JSON object")
            defaults = dict(data["defaults"])

        chat: Dict[str, Any] = {}
        if "chat" in data:
            if not isinstance(data["chat"], dict):
                raise ManifestError("chat must be a JSON object")
            chat = dict(data["chat"])

        info_keys: List[Dict[str, Any]] = []
        if "info_keys" in data:
            if not isinstance(data["info_keys"], list):
                raise ManifestError("info_keys must be a JSON array")
            for item in data["info_keys"]:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("key"), str)
                    or not item["key"]
                    or not isinstance(item.get("label"), str)
                    or not item["label"]
                ):
                    raise ManifestError("each info_keys item requires non-empty string key and label")
                info_keys.append(dict(item))

        tests: Dict[str, Any] = {}
        if "tests" in data:
            if not isinstance(data["tests"], dict):
                raise ManifestError("tests must be a JSON object")
            tests = dict(data["tests"])

        cli_aliases = _expect_str_list(data, "cli_aliases")
        legacy_config_keys = _expect_str_list(data, "legacy_config_keys")

        policy: Dict[str, Any] = {}
        if "policy" in data:
            if not isinstance(data["policy"], dict):
                raise ManifestError("policy must be a JSON object")
            policy = dict(data["policy"])

        side_files: List[Any] = []
        if "side_files" in data:
            if not isinstance(data["side_files"], list):
                raise ManifestError("side_files must be a JSON array")
            side_files = list(data["side_files"])

        variants: List[Any] = []
        if "variants" in data:
            if not isinstance(data["variants"], list):
                raise ManifestError("variants must be a JSON array")
            variants = list(data["variants"])

        lic = data.get("license")
        if lic is not None and not isinstance(lic, str):
            raise ManifestError("license must be a string")

        module_version: Optional[str] = None
        if "module_version" in data:
            module_version = validate_safe_version_token(
                data["module_version"], field_name="module_version"
            )

        build_id: Optional[str] = None
        if "build_id" in data:
            build_id = validate_safe_version_token(data["build_id"], field_name="build_id")
        if require_build_id and not build_id:
            raise ManifestError("staged production manifest is missing required build_id")

        return cls(
            id=mid,
            display_name=display,
            schema=schema,
            abi=abi,
            formats=formats,
            gguf_architectures=gguf_arch,
            hf_model_types=hf_types,
            discriminators=discriminators,
            capabilities=capabilities,
            hardware=hardware,
            config_schema=config_schema,
            metadata_keys=metadata_keys,
            defaults=defaults,
            chat=chat,
            info_keys=info_keys,
            tests=tests,
            cli_aliases=cli_aliases,
            legacy_config_keys=legacy_config_keys,
            policy=policy,
            side_files=side_files,
            variants=variants,
            license=lic,
            raw=dict(data),
            path=path,
            installed=installed,
            source=source,
            module_version=module_version,
            build_id=build_id,
        )

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        installed: bool = False,
        source: str = "in-tree",
        require_build_id: bool = False,
        production: bool = False,
    ) -> "Manifest":
        file_path = Path(path)
        payload = _read_json_limited(file_path, label="manifest")
        if production:
            from .install.release_index import validate_production_manifest_data

            return validate_production_manifest_data(
                payload,
                require_build_id=True,
                origin=str(file_path),
            )
        return cls.from_dict(
            payload,
            path=str(file_path),
            installed=installed,
            source=source,
            require_build_id=require_build_id,
        )

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.raw)

    def names_for_format(self, fmt: str) -> List[str]:
        return list(self.gguf_architectures if fmt == "gguf" else self.hf_model_types)

    def matches(self, fmt: str, architecture: str, metadata: Optional[Mapping[str, Any]] = None) -> bool:
        if fmt not in self.formats:
            return False
        if architecture not in self.names_for_format(fmt):
            return False
        for key, expected in self.discriminators.items():
            if metadata is None or key not in metadata or str(metadata[key]) != expected:
                return False
        return True

    def match_score(self, fmt: str, architecture: str, metadata: Optional[Mapping[str, Any]] = None) -> int:
        if not self.matches(fmt, architecture, metadata):
            return 0
        return 10 + 100 * len(self.discriminators)

    def abi_compatible(
        self,
        engine_major: int = ENGINE_ABI_MAJOR,
        engine_minor: int = ENGINE_ABI_MINOR,
    ) -> bool:
        return self.abi.compatible_with(engine_major, engine_minor)


def _load_catalog(path: Path) -> Dict[str, Any]:
    data = _read_json_limited(path, label="catalog")
    if not isinstance(data, dict):
        raise ManifestError(f"catalog {path} must be a JSON object")
    quants = data.get("quants", {})
    if not isinstance(quants, dict):
        raise ManifestError(f"catalog {path}: quants must be a JSON object")
    for qname, entry in quants.items():
        if not isinstance(qname, str) or not qname:
            raise ManifestError(f"catalog {path}: invalid quant name")
        if not isinstance(entry, dict):
            raise ManifestError(f"catalog {path}: quant {qname!r} must be a JSON object")
        if "defaults" in entry and not isinstance(entry["defaults"], dict):
            raise ManifestError(f"catalog {path}: quant {qname!r} defaults must be a JSON object")
    return data


_ARCH_TO_CANONICAL: Dict[str, str] = {
    "qwen4moe": "qwen4moe",
    "qwen4exp": "qwen4moe",
    "qwen4_moe": "qwen4moe",
    "qwen3moe": "qwen4moe",
    "inkling2": "ik2",
    "inkling2_loop": "ik2",
    "ik2": "ik2",
    "nemochonk": "nemochonk",
    "mistral5": "nemochonk",
    "mistral": "nemochonk",
    "glm53": "glm53", "glm5_3": "glm53",
    "glm5-next": "glm53",
    "glm5next": "glm53",
    "glm4_moe": "glm53",
    "glm_moe_dsa": "glm53",
    "deepseek4": "ds4",
    "deepseek41": "ds4",
    "deepseek_v41": "ds4",
    "deepseek_v41_text": "ds4",
    "deepseek2": "ds4",
    "ds4": "ds4",
    "hy4": "hy4",
    "hy4_flash": "hy4",
    "hy_v4_flash": "hy4",
    "hunyuan": "hy4",
}

_OOS_ARCH_MAP: Dict[str, str] = {
    "ling3_2": "ling",
    "ling": "ling",
    "minimax": "mm3",
    "minimax_m3": "mm3",
    "mm3": "mm3",
    "qwen38": "qwen38",
    "qwen3_8": "qwen38",
    "cyber-frost": "qwen38",
    "glm-dsa": "glm53-744b",
    "glm_dsa": "glm53-744b",
}


@dataclass
class ModelRegistry:
    """Manifest-driven registry enforcing the 6-model Maya-Core cutover scope."""

    strict_scope: bool = True
    manifests: Dict[str, Manifest] = field(default_factory=dict)
    out_of_scope: Dict[str, Manifest] = field(default_factory=dict)
    out_of_scope_variants: Dict[str, Tuple[str, Dict[str, Any]]] = field(default_factory=dict)
    scope_notices: List[ScopeNotice] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    rejected: Dict[str, str] = field(default_factory=dict)
    catalogs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    _alias_index: Dict[str, str] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return len(self.manifests)

    def __iter__(self) -> Iterable[Manifest]:
        return iter(self.manifests.values())

    def ids(self) -> List[str]:
        """Sorted IDs of active (in-scope when ``strict_scope=True``) manifests."""
        return sorted(self.manifests)

    def out_of_scope_ids(self) -> List[str]:
        """Sorted IDs of all discovered out-of-scope manifests and variants."""
        return sorted(set(self.out_of_scope) | set(self.out_of_scope_variants))

    def all_discovered_ids(self) -> List[str]:
        """Sorted IDs of all top-level manifests discovered on disk."""
        return sorted(set(self.manifests) | set(self.out_of_scope))

    def is_in_scope(self, name: str) -> bool:
        canonical = self.normalize_model_id(name)
        return canonical in _IN_SCOPE_SET

    def is_out_of_scope(self, name: str) -> bool:
        canonical = self.normalize_model_id(name)
        return canonical in _OUT_OF_SCOPE_SET

    def normalize_model_id(self, name: str) -> str:
        cleaned = str(name).strip().lower()
        if not cleaned:
            return ""
        if cleaned in self._alias_index:
            return self._alias_index[cleaned]
        return normalize_model_key(cleaned)

    def _index_manifest_aliases(self, manifest: Manifest) -> None:
        self._alias_index[manifest.id.lower()] = manifest.id
        for alias in manifest.cli_aliases:
            key = alias.strip().lower()
            if not key:
                continue
            # Preserve out-of-scope variant aliases (e.g. "inkling-2-small" -> "ik2-small").
            if key in OUT_OF_SCOPE_VARIANT_MAP:
                self._alias_index[key] = OUT_OF_SCOPE_VARIANT_MAP[key]
            elif key not in self._alias_index:
                self._alias_index[key] = manifest.id

    def _register(self, manifest: Manifest, catalog: Optional[Dict[str, Any]] = None) -> None:
        mid = manifest.id
        if mid in self.manifests or mid in self.out_of_scope or mid in self.rejected:
            self.manifests.pop(mid, None)
            self.out_of_scope.pop(mid, None)
            self.catalogs.pop(mid, None)
            reason = f"duplicate module id: {mid}"
            self.rejected[mid] = reason
            self.warnings.append(reason)
            return

        self._index_manifest_aliases(manifest)

        if self.strict_scope and mid not in _IN_SCOPE_SET:
            self.out_of_scope[mid] = manifest
            reason = OUT_OF_SCOPE_REASONS.get(
                mid,
                f"model {mid!r} is outside the 6-model Maya-Core cutover scope",
            )
            msg = f"OUT OF SCOPE [filtered]: {mid} ({manifest.display_name}) - {reason}"
            self.scope_notices.append(
                ScopeNotice(model_id=mid, kind="manifest", parent_model_id=None, message=msg)
            )
            self.warnings.append(msg)
            return

        self.manifests[mid] = manifest
        if catalog is not None:
            self.catalogs[mid] = catalog

        for oos_id, variant in manifest.out_of_scope_variants:
            self.out_of_scope_variants[oos_id] = (mid, variant)
            variant_id = str(variant.get("id") or oos_id)
            self._alias_index[variant_id.lower()] = oos_id
            self._alias_index[oos_id.lower()] = oos_id
            reason = OUT_OF_SCOPE_REASONS.get(
                oos_id,
                f"variant {variant_id!r} ({oos_id}) is outside the 6-model Maya-Core cutover scope",
            )
            msg = f"OUT OF SCOPE [filtered variant]: {oos_id} (variant {variant_id!r} in {mid}) - {reason}"
            self.scope_notices.append(
                ScopeNotice(model_id=oos_id, kind="variant", parent_model_id=mid, message=msg)
            )
            self.warnings.append(msg)

    def scan(
        self,
        models_dir: Optional[Path | str] = None,
        *,
        data_dir: Optional[Path | str] = None,
        staged_dir: Optional[Path | str] = None,
    ) -> "ModelRegistry":
        if models_dir is not None:
            root = Path(models_dir)
            if root.is_dir():
                for entry in sorted(root.iterdir(), key=lambda p: p.name):
                    if not entry.is_dir():
                        continue
                    manifest_file = entry / "manifest.json"
                    if not manifest_file.is_file():
                        continue
                    try:
                        manifest = Manifest.load(manifest_file, installed=False, source="in-tree")
                        if manifest.id != entry.name:
                            raise ManifestError(
                                f"{manifest_file}: manifest id {manifest.id!r} does not match directory {entry.name!r}"
                            )
                        catalog_file = entry / "catalog.json"
                        catalog = _load_catalog(catalog_file) if catalog_file.is_file() else None
                        self._register(manifest, catalog)
                    except ManifestError as exc:
                        self.warnings.append(str(exc))

        if data_dir is not None:
            modules_root = Path(data_dir) / "modules"
            if modules_root.is_dir():
                for mod_dir in sorted(modules_root.iterdir(), key=lambda p: p.name):
                    if not mod_dir.is_dir():
                        continue
                    for ver_dir in sorted(mod_dir.iterdir(), key=lambda p: p.name):
                        if not ver_dir.is_dir():
                            continue
                        manifest_file = ver_dir / "manifest.json"
                        if not manifest_file.is_file():
                            continue
                        try:
                            manifest = Manifest.load(manifest_file, installed=True, source="installed")
                            if manifest.id != mod_dir.name:
                                raise ManifestError(
                                    f"{manifest_file}: manifest id {manifest.id!r} does not match directory {mod_dir.name!r}"
                                )
                            self._register(manifest)
                        except ManifestError as exc:
                            self.warnings.append(str(exc))

        if staged_dir is not None:
            staged_root = Path(staged_dir)
            if staged_root.is_dir():
                for entry in sorted(staged_root.iterdir(), key=lambda p: p.name):
                    if not entry.is_dir():
                        continue
                    manifest_file = entry / "manifest.json"
                    if not manifest_file.is_file():
                        continue
                    try:
                        manifest = Manifest.load(manifest_file, installed=True, source="staged")
                        if manifest.id != entry.name:
                            raise ManifestError(
                                f"{manifest_file}: manifest id {manifest.id!r} does not match directory {entry.name!r}"
                            )
                        self._register(manifest)
                    except ManifestError as exc:
                        self.warnings.append(str(exc))

        return self

    def check_scope(self, name: str) -> str:
        """Return canonical model id if in-scope, else raise ``OutOfScopeModelError`` or ``UnknownModelError``."""
        canonical = self.normalize_model_id(name)
        if not canonical:
            raise UnknownModelError("empty model identifier")
        if canonical in _OUT_OF_SCOPE_SET or canonical in self.out_of_scope or canonical in self.out_of_scope_variants:
            raise OutOfScopeModelError(canonical)
        if self.strict_scope and canonical not in _IN_SCOPE_SET:
            if canonical not in self.manifests:
                raise UnknownModelError(
                    f"unknown model {name!r}; in-scope models: {', '.join(IN_SCOPE_MODEL_IDS)}"
                )
        return canonical

    def get(self, name: str, *, allow_out_of_scope: bool = False) -> Manifest:
        canonical = self.normalize_model_id(name)
        if not canonical:
            raise UnknownModelError("empty model identifier")
        if canonical in self.rejected:
            raise UnknownModelError(self.rejected[canonical])
        if canonical in self.out_of_scope_variants:
            raise OutOfScopeModelError(canonical)
        if canonical in self.out_of_scope:
            if allow_out_of_scope:
                return self.out_of_scope[canonical]
            raise OutOfScopeModelError(canonical)
        if canonical in _OUT_OF_SCOPE_SET and not allow_out_of_scope:
            raise OutOfScopeModelError(canonical)
        if canonical not in self.manifests:
            raise UnknownModelError(
                f"model not registered: {name!r}; available: {', '.join(self.ids())}"
            )
        return self.manifests[canonical]

    def candidates(
        self,
        fmt: str,
        architecture: str,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> List[Tuple[Manifest, int]]:
        matches: List[Tuple[Manifest, int]] = []
        for manifest in self.manifests.values():
            score = manifest.match_score(fmt, architecture, metadata)
            if score > 0:
                matches.append((manifest, score))
        return matches

    def select(
        self,
        fmt: str,
        architecture: str,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Manifest:
        found = self.candidates(fmt, architecture, metadata)
        if not found:
            # Check if an out-of-scope manifest would have matched, and report loudly.
            for oos_manifest in self.out_of_scope.values():
                if oos_manifest.matches(fmt, architecture, metadata):
                    raise OutOfScopeModelError(
                        oos_manifest.id,
                        reason=(
                            f"architecture {architecture!r} ({fmt}) belongs to out-of-scope model "
                            f"{oos_manifest.id!r} ({oos_manifest.display_name})"
                        ),
                    )
            supported = sorted({
                arch
                for manifest in self.manifests.values()
                if fmt in manifest.formats
                for arch in manifest.names_for_format(fmt)
            })
            detail = f" ({', '.join(supported)})" if supported else ""
            raise UnknownArchitectureError(
                f"no in-scope model for {architecture or '<empty>'} ({fmt}); supported{detail}",
                fmt=fmt,
                architecture=architecture,
                supported=supported,
            )
        top_score = max(score for _, score in found)
        best = [m for m, score in found if score == top_score]
        if len(best) > 1:
            ids = sorted(m.id for m in best)
            raise AmbiguousModuleError(
                f"ambiguous modules for {architecture} ({fmt}): {', '.join(ids)}",
                candidates=ids,
            )
        arch_low = (architecture or "").strip().lower()
        arch_for_validate = (
            architecture
            if (not arch_low or arch_low in _ARCH_TO_CANONICAL or arch_low in _OOS_ARCH_MAP)
            else None
        )
        validate_model_variant(
            model_id=best[0].id,
            architecture=arch_for_validate,
            metadata=metadata,
            require_positive_evidence=bool(metadata and arch_for_validate is not None),
        )
        return best[0]

    def abi_check(
        self,
        module_id: str,
        engine_major: int = ENGINE_ABI_MAJOR,
        engine_minor: int = ENGINE_ABI_MINOR,
    ) -> Tuple[bool, str]:
        manifest = self.get(module_id)
        if manifest.abi_compatible(engine_major, engine_minor):
            return True, ""
        return False, f"{manifest.id}: {manifest.abi.incompatibility_reason(engine_major, engine_minor)}"

    def catalog_for(self, module_id: str) -> Optional[Dict[str, Any]]:
        manifest = self.get(module_id)
        return self.catalogs.get(manifest.id)

    def scope_report(self) -> Dict[str, Any]:
        present_in_scope = sorted(mid for mid in IN_SCOPE_MODEL_IDS if mid in self.manifests)
        missing_in_scope = sorted(mid for mid in IN_SCOPE_MODEL_IDS if mid not in self.manifests)
        return {
            "strict_scope": self.strict_scope,
            "in_scope_expected": list(IN_SCOPE_MODEL_IDS),
            "in_scope_discovered": present_in_scope,
            "in_scope_missing": missing_in_scope,
            "out_of_scope_expected": list(OUT_OF_SCOPE_MODEL_IDS),
            "out_of_scope_manifests": sorted(self.out_of_scope),
            "out_of_scope_variants": {
                oos_id: parent_id for oos_id, (parent_id, _) in sorted(self.out_of_scope_variants.items())
            },
            "out_of_scope_discovered": self.out_of_scope_ids(),
            "notices": [notice.to_dict() for notice in self.scope_notices],
        }


def default_models_dir() -> Path:
    """Default ``models/`` directory: env override -> repo checkout -> installed package resources (P1-D3)."""
    env_dir = os.environ.get("MAYA_CORE_MODELS")
    if env_dir:
        return Path(env_dir)
    repo_models = Path(__file__).resolve().parents[1] / "models"
    if (repo_models / "qwen4moe" / "manifest.json").is_file():
        return repo_models
    pkg_models = Path(__file__).resolve().parent / "resources" / "models"
    if pkg_models.is_dir():
        return pkg_models
    return repo_models


def load_registry(
    models_dir: Optional[Path | str] = None,
    *,
    data_dir: Optional[Path | str] = None,
    staged_dir: Optional[Path | str] = None,
    strict_scope: bool = True,
) -> ModelRegistry:
    """Discover and validate manifests from ``models/<id>/manifest.json``."""
    target = default_models_dir() if models_dir is None else Path(models_dir)
    return ModelRegistry(strict_scope=strict_scope).scan(
        models_dir=target,
        data_dir=data_dir,
        staged_dir=staged_dir,
    )


def _meta_int(metadata: Mapping[str, Any], *keys: str) -> Optional[int]:
    for key in keys:
        val = metadata.get(key)
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, int):
            return val
        if isinstance(val, float) and math.isfinite(val):
            return int(val)
        if isinstance(val, str):
            try:
                return int(val.strip())
            except ValueError:
                continue
    return None


def _meta_str(metadata: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        val = metadata.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


# Real 35B+ MoE FITQ v1 containers (e.g. Qwen4-35B-A3B-FITQ) store ~15+ MiB of tensor
# metadata in the 64-byte aligned JSON header, so cap at 64 MiB while staying bounded.
_FITQ_MAX_HEADER_BYTES: int = 64 * 1024 * 1024
_SAFETENSORS_MAX_HEADER_BYTES: int = 16 * 1024 * 1024
_META_JSON_MAX_BYTES: int = 1 * 1024 * 1024


def _read_bounded_json_file(path: Path, *, max_bytes: int = _META_JSON_MAX_BYTES) -> Optional[Dict[str, Any]]:
    """Read a JSON object from a non-symlink regular file using a single bounded handle (A14)."""
    if path.is_symlink():
        return None
    try:
        with path.open("rb") as fh:
            st = os.fstat(fh.fileno())
            import stat as _stat

            if not _stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > max_bytes:
                return None
            raw = fh.read(max_bytes + 1)
    except OSError:
        return None
    if not raw or len(raw) > max_bytes:
        return None
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _extract_arch_fields_from_doc(doc: Mapping[str, Any], *, fmt: str, source: str) -> Optional[Dict[str, Any]]:
    """Extract architecture and geometry metadata strictly from an authenticated metadata dict."""
    # Support nested FITQ 1.0 header structure: {"format": "FITQ", "meta": {"model": {...}}}
    nested_sources: List[Mapping[str, Any]] = [doc]
    meta_block = doc.get("meta")
    if isinstance(meta_block, Mapping):
        nested_sources.append(meta_block)
        model_block = meta_block.get("model")
        if isinstance(model_block, Mapping):
            nested_sources.append(model_block)

    raw_arch = ""
    for src in nested_sources:
        cand = str(
            src.get("architecture")
            or src.get("general.architecture")
            or src.get("model_type")
            or src.get("family")
            or src.get("model_id")
            or ""
        ).strip()
        if cand:
            raw_arch = cand
            break
    if not raw_arch:
        return None

    out: Dict[str, Any] = {
        "format": fmt,
        "architecture": raw_arch,
        "source": source,
    }
    for src in nested_sources:
        for gk in (
            "block_count",
            "num_hidden_layers",
            "embedding_length",
            "hidden_size",
            "expert_count",
            "num_experts",
            "loop_count",
            "n_loops",
            "general.name",
            "name",
        ):
            val = src.get(gk)
            if gk in ("general.name", "name") and isinstance(val, str) and val.strip():
                out.setdefault(gk, val.strip())
            elif isinstance(val, int) and not isinstance(val, bool):
                out.setdefault(gk, int(val))
    return out


def _variant_agreement_signature(ident: Mapping[str, Any]) -> Tuple[Any, ...]:
    """Compute a variant-defining agreement tuple across directory siblings (architecture + dimensions/variant, A13)."""
    arch = _meta_str(ident, "general.architecture", "architecture").strip().lower()
    fam = _ARCH_TO_CANONICAL.get(arch, arch)
    n_layers = _meta_int(
        ident,
        f"{arch}.block_count",
        "inkling2.block_count",
        "glm53.block_count",
        "glm4_moe.block_count",
        "block_count",
        "num_hidden_layers",
        "n_layer",
    )
    n_embd = _meta_int(
        ident,
        f"{arch}.embedding_length",
        "inkling2.embedding_length",
        "glm53.embedding_length",
        "glm4_moe.embedding_length",
        "embedding_length",
        "hidden_size",
        "n_embd",
    )
    n_loops = _meta_int(
        ident,
        f"{arch}.loop_count",
        f"{arch}.n_loops",
        "inkling2.loop_count",
        "inkling2.n_loops",
        "loop_count",
        "n_loops",
    )
    n_exp = _meta_int(
        ident,
        f"{arch}.expert_count",
        "glm53.expert_count",
        "glm4_moe.expert_count",
        "expert_count",
        "num_experts",
    )
    name_low = _meta_str(ident, "general.name", "name", "variant", "model_name").lower()
    var_hint = ""
    if "inkling-2-small" in name_low or "inkling 2 small" in name_low or "ik2-small" in name_low:
        var_hint = "ik2-small"
    elif "744b" in name_low or "glm-dsa" in name_low:
        var_hint = "glm53-744b"
    elif "cyber-frost" in name_low or "qwen-3.8" in name_low or "qwen3.8" in name_low:
        var_hint = "qwen38"
    return (fam, n_layers, n_embd, n_loops, n_exp, var_hint)


def _extract_declared_payload_filename(doc: Mapping[str, Any]) -> str:
    nested: List[Mapping[str, Any]] = [doc]
    meta_b = doc.get("meta")
    if isinstance(meta_b, Mapping):
        nested.append(meta_b)
        model_b = meta_b.get("model")
        if isinstance(model_b, Mapping):
            nested.append(model_b)
    for src in nested:
        for k in ("payload_file", "weight_file", "binary_file", "filename", "file"):
            v = src.get(k)
            if isinstance(v, str) and v.strip():
                return Path(v.strip()).name
    return ""


_SAFETENSORS_DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
    "C64": 8,
}


def _parse_safetensors_header_and_tensors(path: Path) -> Optional[Tuple[Dict[str, Any], set[str]]]:
    """Read a bounded safetensors header and validate real tensor payload evidence (dtype width, shape, non-overlapping sorted intervals, exact payload coverage, A13)."""
    import math as _math
    import stat as _stat
    import struct as _struct

    if path.is_symlink() or not path.is_file() or path.suffix.lower() != ".safetensors":
        return None
    try:
        with path.open("rb") as fh:
            st = os.fstat(fh.fileno())
            if not _stat.S_ISREG(st.st_mode) or st.st_size < 10:
                return None
            hdr_len_raw = fh.read(8)
            if len(hdr_len_raw) != 8:
                return None
            hdr_len = _struct.unpack("<Q", hdr_len_raw)[0]
            if hdr_len < 2 or hdr_len > _SAFETENSORS_MAX_HEADER_BYTES or (8 + hdr_len) > st.st_size:
                return None
            hdr_raw = fh.read(hdr_len)
            hdr_doc = _parse_json_no_dups(hdr_raw.decode("utf-8"))
            if not isinstance(hdr_doc, dict) or not hdr_doc:
                return None
            data_len = int(st.st_size) - (8 + int(hdr_len))
    except (OSError, UnicodeDecodeError, ValueError):
        return None

    # A13: Real runnable safetensors payloads must have non-zero tensor data bytes.
    if data_len <= 0:
        return None

    tensor_keys: set[str] = set()
    intervals: List[Tuple[int, int]] = []
    has_nonempty_tensor_payload = False
    for tk, tv in hdr_doc.items():
        if tk == "__metadata__":
            if tv is not None and not isinstance(tv, Mapping):
                return None
            continue
        if not isinstance(tk, str) or not tk.strip() or not isinstance(tv, Mapping):
            return None
        dtype = tv.get("dtype")
        shape = tv.get("shape")
        offsets = tv.get("data_offsets")
        if not isinstance(dtype, str):
            return None
        dtype_norm = dtype.strip().upper()
        dtype_width = _SAFETENSORS_DTYPE_BYTES.get(dtype_norm)
        if dtype_width is None:
            return None
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            return None
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
        ):
            return None
        start_off, end_off = int(offsets[0]), int(offsets[1])
        if start_off < 0 or end_off < start_off or end_off > data_len:
            return None
        actual_span = end_off - start_off
        numel = _math.prod(shape) if shape else 1
        expected_span = numel * dtype_width
        # A13: Reconcile tensor dtype width and shape against exact byte span (rejecting positive shape with 0-byte span!).
        if actual_span != expected_span:
            return None
        if numel > 0 and actual_span > 0:
            has_nonempty_tensor_payload = True
        intervals.append((start_off, end_off))
        tensor_keys.add(tk)

    # A13: A runnable safetensors file MUST declare at least one real non-empty tensor payload (never __metadata__ or 0-byte spans alone!).
    if not tensor_keys or not has_nonempty_tensor_payload:
        return None

    # A13: Sort [begin, end) intervals across ALL tensors, reject overlapping spans or gaps, and require exact payload coverage [0, data_len)!
    intervals.sort(key=lambda iv: (iv[0], iv[1]))
    cursor = 0
    for begin_off, end_off in intervals:
        if begin_off != cursor:
            return None
        cursor = end_off
    if cursor != data_len:
        return None

    return hdr_doc, tensor_keys


def _signatures_compatible(sig_a: Tuple[Any, ...], sig_b: Tuple[Any, ...], *, strict_all: bool = True) -> bool:
    if not sig_a or not sig_b or not sig_a[0] or not sig_b[0]:
        return False
    if strict_all:
        return sig_a == sig_b
    if sig_a[0] != sig_b[0]:
        return False
    for idx_f in range(1, len(sig_a)):
        if sig_a[idx_f] not in (None, "") and sig_b[idx_f] not in (None, "") and sig_a[idx_f] != sig_b[idx_f]:
            return False
    return True


def merge_compatible_identities(
    identities: Sequence[Mapping[str, Any]],
    *,
    strict_all: bool = False,
) -> Optional[Dict[str, Any]]:
    """Merge variant-defining fields across ALL identities, rejecting ANY conflict even when earlier items lack a field (A13)."""
    if not identities:
        return None
    merged: Dict[str, Any] = dict(identities[0])
    sig_cur = list(_variant_agreement_signature(merged))
    if not sig_cur or not sig_cur[0]:
        return None
    for item in identities[1:]:
        sig_item = _variant_agreement_signature(item)
        if not _signatures_compatible(tuple(sig_cur), sig_item, strict_all=strict_all):
            return None
        for idx_f in range(1, len(sig_cur)):
            if sig_cur[idx_f] in (None, "") and sig_item[idx_f] not in (None, ""):
                sig_cur[idx_f] = sig_item[idx_f]
        for k, v in item.items():
            if k not in merged or merged[k] in (None, ""):
                merged[k] = v
    # Persist canonical accumulated variant fields onto merged so downstream checks see the complete union.
    if sig_cur[1] is not None:
        merged.setdefault("block_count", sig_cur[1])
    if sig_cur[2] is not None:
        merged.setdefault("embedding_length", sig_cur[2])
    if sig_cur[3] is not None:
        merged.setdefault("loop_count", sig_cur[3])
    if sig_cur[4] is not None:
        merged.setdefault("expert_count", sig_cur[4])
    if sig_cur[5] and not merged.get("name") and not merged.get("general.name"):
        merged["name"] = sig_cur[5]
    return merged


def _merge_identities_if_compatible(primary: Dict[str, Any], secondary: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    return merge_compatible_identities([primary, secondary], strict_all=False)


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val.lower())


def _parse_json_no_dups(text: str) -> Optional[Dict[str, Any]]:
    def _pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k}")
            out[k] = v
        return out

    try:
        doc = json.loads(text, object_pairs_hook=_pairs)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def _extract_raw_json_member_span(text: str, obj_start: int, target_key: str) -> Optional[Tuple[int, int]]:
    """Locate the exact raw JSON value slice (start, end) of ``target_key`` inside the JSON object at ``obj_start``."""
    dec = json.JSONDecoder()
    n = len(text)
    i = obj_start
    while i < n and text[i] in " \t\r\n":
        i += 1
    if i >= n or text[i] != "{":
        return None
    i += 1
    while True:
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i >= n or text[i] == "}":
            return None
        key, i = dec.raw_decode(text, i)
        if not isinstance(key, str):
            return None
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i >= n or text[i] != ":":
            return None
        i += 1
        while i < n and text[i] in " \t\r\n":
            i += 1
        val_start = i
        _, val_end = dec.raw_decode(text, val_start)
        if key == target_key:
            return (val_start, val_end)
        i = val_end
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i < n and text[i] == ",":
            i += 1
            continue
        return None


def _validate_fitq_v1_header_and_parts(
    hdr_text: str,
    doc: Mapping[str, Any],
    payload_bytes: int,
) -> bool:
    """Validate FITQ 1.0 header structure, digests, metadata, and payload-relative parts per maya-core/q4_fitq.cpp:1558-1838,2049-2053 (A13)."""
    import hashlib as _hashlib
    import math as _math
    import struct as _struct

    if payload_bytes <= 0:
        return False
    # Exact top-level keys: format, meta, tensors, version (q4_fitq.cpp:1596-1624).
    if set(doc.keys()) != {"format", "meta", "tensors", "version"}:
        return False
    if doc.get("format") != "FITQ":
        return False
    ver = doc.get("version")
    if type(ver) is not int or ver != 1:
        return False
    meta = doc.get("meta")
    tensors = doc.get("tensors")
    if not isinstance(meta, Mapping) or not isinstance(tensors, Mapping) or not tensors:
        return False

    # Forbidden 1.0 keys & partial check (q4_fitq.cpp:1632-1643).
    if "sizes" in meta or "stats" in meta:
        return False
    if meta.get("partial") is not None:
        return False

    # meta.signature verification (q4_fitq.cpp:1645-1677).
    sig = meta.get("signature")
    if not _is_hex64(sig):
        return False
    needle = '"signature":"'
    first_pos = hdr_text.find(needle)
    if first_pos < 0 or hdr_text.find(needle, first_pos + 1) >= 0:
        return False
    val_pos = first_pos + len(needle)
    if val_pos + 65 > len(hdr_text) or hdr_text[val_pos + 64] != '"' or hdr_text[val_pos : val_pos + 64] != sig:
        return False
    zeroed_hdr = hdr_text[:val_pos] + ("0" * 64) + hdr_text[val_pos + 64 :]
    if _hashlib.sha256(zeroed_hdr.encode("utf-8")).hexdigest() != sig.lower():
        return False

    # meta.tensor_sha256 & meta.weights_sha256 verification (q4_fitq.cpp:1679-1713).
    tsha = meta.get("tensor_sha256")
    wsha = meta.get("weights_sha256")
    if not isinstance(tsha, Mapping) or not _is_hex64(wsha):
        return False
    if set(tsha.keys()) != set(tensors.keys()):
        return False
    for _tk, _tv in tsha.items():
        if not _is_hex64(_tv):
            return False
    meta_span = _extract_raw_json_member_span(hdr_text, 0, "meta")
    tens_span = _extract_raw_json_member_span(hdr_text, 0, "tensors")
    if meta_span is None or tens_span is None:
        return False
    tsha_span = _extract_raw_json_member_span(hdr_text, meta_span[0], "tensor_sha256")
    if tsha_span is None:
        return False
    w_in = '{"tensor_sha256":' + hdr_text[tsha_span[0] : tsha_span[1]] + ',"tensors":' + hdr_text[tens_span[0] : tens_span[1]] + "}"
    if _hashlib.sha256(w_in.encode("utf-8")).hexdigest() != wsha.lower():
        return False

    # meta.names: exact 4 non-empty string keys (q4_fitq.cpp:1715-1735).
    names = meta.get("names")
    if not isinstance(names, Mapping) or set(names.keys()) != {"embedding", "experts", "head", "layers"}:
        return False
    for nk in ("embedding", "experts", "head", "layers"):
        nv = names.get(nk)
        if not isinstance(nv, str) or not nv:
            return False

    # meta.source_files schema when present (q4_fitq.cpp:1737-1765): explicit JSON null is rejected!
    if "source_files" in meta:
        sfiles = meta["source_files"]
        if not isinstance(sfiles, Mapping):
            return False
        for sfn, sfv in sfiles.items():
            if not isinstance(sfn, str) or not sfn or "/" in sfn or "\\" in sfn or ".." in sfn:
                return False
            if not isinstance(sfv, Mapping) or set(sfv.keys()) != {"bytes", "sha256"}:
                return False
            sb = sfv.get("bytes")
            ss = sfv.get("sha256")
            if type(sb) is not int or sb < 0 or not _is_hex64(ss):
                return False

    # Native FITQ 1.0 code & dtype tables matching maya-core/q4_fitq.cpp:54-62,1360-1396 (A13).
    # Tuple: (V, L, kS, W, centre) matching struct fitq_code_info in q4_fitq.h:39-48.
    _fitq_code_specs: Dict[str, Tuple[int, int, int, int, float]] = {
        "t2": (4, 32, 8, 16, 32347.0 / 256.0),
        "t2p5": (4, 32, 10, 20, 32347.0 / 256.0),
        "t3": (4, 32, 12, 24, 32347.0 / 256.0),
        "t3p5": (4, 24, 14, 28, 5376.0 / 256.0),
        "t4": (4, 32, 16, 32, 7296.0 / 256.0),
        "t5": (4, 32, 20, 40, 29312.0 / 256.0),
        "t6": (4, 32, 24, 48, 28800.0 / 256.0),
    }
    _fitq_dtype_sizes: Dict[str, int] = {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "U16": 2,
        "I16": 2,
        "F16": 2,
        "BF16": 2,
        "U32": 4,
        "I32": 4,
        "F32": 4,
        "U64": 8,
        "I64": 8,
        "F64": 8,
    }
    _fitq_int32_max = 2147483647
    _fitq_int64_min = -(1 << 63)
    _fitq_int64_max = (1 << 63) - 1
    _fitq_uint64_max = (1 << 64) - 1
    _common_keys = frozenset({"kind", "layer", "role", "shape", "parts"})

    def _is_fitq_int64(val: Any) -> bool:
        return type(val) is int and _fitq_int64_min <= val <= _fitq_int64_max

    def _is_fitq_real(val: Any) -> bool:
        # Match q4_fitq.cpp:1108-1120,1922-1934 & q4_fitq.h:219-221: require JSON real/float token
        # (Python json.loads parses real tokens with '.'/'e'/'E' as float and integer tokens like '1' as int).
        return type(val) is float and _math.isfinite(val)

    def _is_pow2(val: int) -> bool:
        return val > 0 and (val & (val - 1)) == 0

    def _sign_bits_bytes(n_bits: int) -> int:
        return 4 * ((n_bits + 31) // 32)

    def _fitq_packedrow_stride_words(code_name: str, width_d: int) -> int:
        v_step, _l_bits, ks_bits, w_words, _cen = _fitq_code_specs[code_name]
        full = (width_d // 256) * w_words
        rem = width_d % 256
        if rem > 0:
            n_steps = rem // v_step
            return full + ((n_steps * ks_bits + 31) // 32)
        return full

    def _check_fitq_exact_keys(rec_obj: Mapping[str, Any], extra_req: frozenset[str]) -> bool:
        want = _common_keys | extra_req
        return set(rec_obj.keys()) == want

    def _check_fitq_rot_fields(rec_obj: Mapping[str, Any]) -> Optional[Tuple[int, int, str]]:
        ri_v = rec_obj.get("rot_in")
        ro_v = rec_obj.get("rot_out")
        si_v = rec_obj.get("sign_in")
        if not _is_fitq_int64(ri_v) or ri_v < 1 or ri_v > _fitq_int32_max:
            return None
        if not _is_fitq_int64(ro_v) or ro_v < 1 or ro_v > _fitq_int32_max:
            return None
        if si_v is not None and not isinstance(si_v, str):
            return None
        return (int(ri_v), int(ro_v), si_v if isinstance(si_v, str) else "")

    def _check_fitq_trellis_fields(rec_obj: Mapping[str, Any]) -> Optional[str]:
        code_v = rec_obj.get("code")
        eff_v = rec_obj.get("effort")
        unit_v = rec_obj.get("unit")
        cen_v = rec_obj.get("centre")
        lv = rec_obj.get("L")
        ksv = rec_obj.get("kS")
        vv = rec_obj.get("V")
        if not isinstance(code_v, str) or not isinstance(eff_v, str):
            return None
        cspec = _fitq_code_specs.get(code_v)
        if cspec is None:
            return None
        if not _is_fitq_real(unit_v) or not _is_fitq_real(cen_v):
            return None
        if not _is_fitq_int64(lv) or not _is_fitq_int64(ksv) or not _is_fitq_int64(vv):
            return None
        if unit_v <= 0.0:
            return None
        try:
            u_f32 = _struct.unpack("<f", _struct.pack("<f", unit_v))[0]
        except OverflowError:
            return None
        if float(u_f32) != unit_v:
            return None
        exp_v, exp_l, exp_ks, _exp_w, exp_cen = cspec
        if cen_v != exp_cen or lv != exp_l or ksv != exp_ks or vv != exp_v:
            return None
        return code_v

    # Pass 1: Parse tensors, layout-check aligned parts in code-point order, and validate per-kind keys & exact parts
    # matching maya-core/q4_fitq.cpp:1511-1527,1772-2035,2049-2064,2131-2270 (A13).
    cur_off = 0
    any_part = False
    parsed_recs: Dict[str, Dict[str, Any]] = {}
    for tname in sorted(tensors.keys()):
        if not isinstance(tname, str) or not tname:
            return False
        jrec = tensors[tname]
        if not isinstance(jrec, Mapping):
            return False
        kind = jrec.get("kind")
        layer = jrec.get("layer")
        role = jrec.get("role")
        shape = jrec.get("shape")
        parts = jrec.get("parts")
        if (
            not isinstance(kind, str)
            or not kind
            or not _is_fitq_int64(layer)
            or not isinstance(role, str)
            or not role
            or not isinstance(shape, list)
            or not all(_is_fitq_int64(d) and d >= 0 for d in shape)
            or not isinstance(parts, Mapping)
            or not parts
        ):
            return False
        part_nbytes: Dict[str, int] = {}
        for pname in sorted(parts.keys()):
            if not isinstance(pname, str) or not pname:
                return False
            pval = parts[pname]
            if (
                not isinstance(pval, list)
                or len(pval) != 2
                or not _is_fitq_int64(pval[0])
                or not _is_fitq_int64(pval[1])
                or pval[0] < 0
                or pval[1] <= 0
            ):
                return False
            poff, pnb = pval[0], pval[1]
            want = ((cur_off + 63) & ~63) if any_part else 0
            if poff != want:
                return False
            if poff > payload_bytes or pnb > payload_bytes - poff:
                return False
            cur_off = poff + pnb
            any_part = True
            part_nbytes[pname] = pnb
        part_names = set(part_nbytes.keys())

        # Per-kind required fields, exact required part sets, and shape/byte-length validation (q4_fitq.cpp:2057-2270).
        if kind == "exact":
            if not _check_fitq_exact_keys(jrec, frozenset({"dtype"})):
                return False
            dt = jrec.get("dtype")
            if not isinstance(dt, str) or dt not in _fitq_dtype_sizes:
                return False
            if part_names != {"data"}:
                return False
            nel = 1
            for dim in shape:
                nel *= dim
                if nel > _fitq_uint64_max:
                    return False
            want_bytes = nel * _fitq_dtype_sizes[dt]
            if want_bytes > _fitq_uint64_max or part_nbytes["data"] != want_bytes:
                return False
            parsed_recs[tname] = {"kind": "exact", "shape": shape, "part_nbytes": part_nbytes}
        elif kind == "packed":
            if not _check_fitq_exact_keys(
                jrec,
                frozenset({"code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in"}),
            ):
                return False
            code_name = _check_fitq_trellis_fields(jrec)
            if code_name is None:
                return False
            rot = _check_fitq_rot_fields(jrec)
            if rot is None:
                return False
            rot_in, rot_out, sign_in = rot
            want_parts = {"out_signs", "s_row", "streams"} if rot_out > 1 else {"s_row", "streams"}
            if part_names != want_parts:
                return False
            if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or (shape[0] & 15) != 0 or (shape[1] & 15) != 0:
                return False
            n_rows, k_cols = shape[0], shape[1]
            if not _is_pow2(rot_in) or (k_cols % rot_in) != 0:
                return False
            if not _is_pow2(rot_out) or (n_rows % rot_out) != 0 or rot_out > 128:
                return False
            if rot_in == 1 and sign_in != "":
                return False
            if rot_in > 1 and sign_in == "":
                return False
            if rot_out > 1 and part_nbytes["out_signs"] != _sign_bits_bytes(n_rows):
                return False
            if part_nbytes["s_row"] != n_rows * 2:
                return False
            w_words = _fitq_code_specs[code_name][3]
            want_streams = (n_rows // 16) * (k_cols // 16) * w_words * 4
            if want_streams > _fitq_uint64_max or part_nbytes["streams"] != want_streams:
                return False
            parsed_recs[tname] = {
                "kind": "packed",
                "shape": shape,
                "rot_in": rot_in,
                "rot_out": rot_out,
                "sign_in": sign_in,
                "part_nbytes": part_nbytes,
            }
        elif kind == "plain8":
            if not _check_fitq_exact_keys(jrec, frozenset({"rot_in", "rot_out", "sign_in"})):
                return False
            rot = _check_fitq_rot_fields(jrec)
            if rot is None:
                return False
            rot_in, rot_out, sign_in = rot
            want_parts = {"out_signs", "s_row", "u8"} if rot_out > 1 else {"s_row", "u8"}
            if part_names != want_parts:
                return False
            if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or (shape[0] & 15) != 0 or (shape[1] & 15) != 0:
                return False
            n_rows, k_cols = shape[0], shape[1]
            if not _is_pow2(rot_in) or (k_cols % rot_in) != 0:
                return False
            if not _is_pow2(rot_out) or (n_rows % rot_out) != 0 or rot_out > 128:
                return False
            if rot_in == 1 and sign_in != "":
                return False
            if rot_in > 1 and sign_in == "":
                return False
            if rot_out > 1 and part_nbytes["out_signs"] != _sign_bits_bytes(n_rows):
                return False
            if part_nbytes["s_row"] != n_rows * 2:
                return False
            want_u8 = n_rows * k_cols
            if want_u8 > _fitq_uint64_max or part_nbytes["u8"] != want_u8:
                return False
            parsed_recs[tname] = {
                "kind": "plain8",
                "shape": shape,
                "rot_in": rot_in,
                "rot_out": rot_out,
                "sign_in": sign_in,
                "part_nbytes": part_nbytes,
            }
        elif kind == "int8row":
            if not _check_fitq_exact_keys(jrec, frozenset()):
                return False
            if part_names != {"scale", "u8"}:
                return False
            if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
                return False
            r_rows, d_cols = shape[0], shape[1]
            if part_nbytes["scale"] != r_rows * 2:
                return False
            want_u8 = r_rows * d_cols
            if want_u8 > _fitq_uint64_max or part_nbytes["u8"] != want_u8:
                return False
            parsed_recs[tname] = {"kind": "int8row", "shape": shape, "part_nbytes": part_nbytes}
        elif kind == "packedrow":
            if not _check_fitq_exact_keys(jrec, frozenset({"code", "effort", "unit", "centre", "L", "kS", "V"})):
                return False
            code_name = _check_fitq_trellis_fields(jrec)
            if code_name is None:
                return False
            if part_names != {"scale", "streams"}:
                return False
            if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0 or (shape[1] & 31) != 0 or shape[1] > _fitq_int32_max:
                return False
            r_rows, d_cols = shape[0], shape[1]
            if part_nbytes["scale"] != r_rows * 2:
                return False
            stride = _fitq_packedrow_stride_words(code_name, d_cols)
            want_streams = r_rows * stride * 4
            if want_streams > _fitq_uint64_max or part_nbytes["streams"] != want_streams:
                return False
            parsed_recs[tname] = {"kind": "packedrow", "shape": shape, "part_nbytes": part_nbytes}
        elif kind == "signs":
            if not _check_fitq_exact_keys(jrec, frozenset({"n", "block"})):
                return False
            sn = jrec.get("n")
            sblk = jrec.get("block")
            if not _is_fitq_int64(sn) or sn < 1 or not _is_fitq_int64(sblk) or sblk < 1 or sblk > _fitq_int32_max:
                return False
            if len(shape) != 1 or shape[0] != sn:
                return False
            if not _is_pow2(sblk) or (sn % sblk) != 0:
                return False
            if part_names != {"bits"}:
                return False
            if part_nbytes["bits"] != _sign_bits_bytes(sn):
                return False
            parsed_recs[tname] = {
                "kind": "signs",
                "shape": shape,
                "sign_n": int(sn),
                "sign_blk": int(sblk),
                "part_nbytes": part_nbytes,
            }
        else:
            return False

    # Pass 2: Cross-record sign_in reference validation matching q4_fitq.cpp:2104-2114 (A13).
    for rec_meta in parsed_recs.values():
        if rec_meta["kind"] in ("packed", "plain8") and rec_meta["rot_in"] > 1:
            sr = parsed_recs.get(rec_meta["sign_in"])
            if sr is None or sr["kind"] != "signs":
                return False
            k_cols = rec_meta["shape"][1]
            if sr["sign_n"] != k_cols or sr["sign_blk"] != rec_meta["rot_in"]:
                return False

    if not any_part or cur_off != payload_bytes:
        return False
    return True


def inspect_fitq_files_identity(files: Sequence[str | Path]) -> Optional[Dict[str, Any]]:
    """Inspect an exact discovered list of FITQ payload files across any depth and reconcile variant fields (A13 / N11)."""
    paths = [Path(f) for f in files]
    if not paths:
        return None
    resolved_ids: List[Dict[str, Any]] = []
    for cand in paths:
        if cand.is_symlink() or not cand.is_file() or not cand.name.lower().endswith((".fitq", ".fitq.bin")):
            return None
        ident = inspect_fitq_identity(cand)
        if ident is None:
            return None
        resolved_ids.append(ident)
    return merge_compatible_identities(resolved_ids, strict_all=True)


def inspect_fitq_identity(
    path: str | Path,
    *,
    fallback_model_id: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Inspect a FITQ model file or folder using a single bounded header read matching maya-core/q4_fitq.cpp (A13 / A14).

    Never reads whole model files into memory; strictly validates FITQ container version 1,
    64-byte aligned header end, minimal trailing ASCII space padding, exact top-level schema,
    header signature and weights digests, non-empty tensors, and payload-relative aligned parts
    BEFORE accepting any embedded or paired descriptor; rejects invalid binary headers immediately
    without falling through to sidecar descriptors.
    """
    import stat as _stat
    import struct as _struct

    _ = fallback_model_id  # Caller hints NEVER fabricate format identity (A13).
    p = Path(path)
    if p.is_symlink() or not p.exists():
        return None

    if p.is_dir():
        direct_fitq = sorted(
            c for c in p.iterdir()
            if c.is_file() and not c.is_symlink() and c.name.lower().endswith((".fitq", ".fitq.bin"))
        )
        return inspect_fitq_files_identity(direct_fitq)

    ln = p.name.lower()
    if not ln.endswith((".fitq", ".fitq.json", ".fitq.bin")):
        return None

    # 1. Explicit .fitq.json metadata descriptor: parse ONLY this file when called directly (bounded read).
    if ln.endswith(".fitq.json"):
        doc = _read_bounded_json_file(p, max_bytes=_FITQ_MAX_HEADER_BYTES)
        if doc is None:
            return None
        if doc.get("format") is not None and str(doc.get("format")).strip().upper() != "FITQ":
            return None
        return _extract_arch_fields_from_doc(doc, fmt="fitq", source=f"fitq_json:{p.name}")

    # 2. Binary .fitq or .fitq.bin payload: open ONCE and strictly validate FITQ 1.0 native reader contract
    #    BEFORE accepting ANY embedded or paired descriptor (A13 / A14)!
    try:
        with p.open("rb") as fh:
            st = os.fstat(fh.fileno())
            file_size = int(st.st_size)
            if not _stat.S_ISREG(st.st_mode) or file_size <= 16:
                return None
            head16 = fh.read(16)
            if len(head16) < 16 or head16[:4] != b"FITQ":
                return None
            ver, hdr_len = _struct.unpack("<IQ", head16[4:16])
            # q4_fitq.cpp:1558-1576: exact container version 1, valid length, 64-byte aligned (16 + H), non-empty payload!
            if ver != 1:
                return None
            if hdr_len < 2 or hdr_len > _FITQ_MAX_HEADER_BYTES or hdr_len > (file_size - 16):
                return None
            if ((16 + hdr_len) & 63) != 0:
                return None
            payload_bytes = file_size - (16 + int(hdr_len))
            if payload_bytes <= 0:
                return None
            raw_hdr = fh.read(hdr_len)
            if len(raw_hdr) != hdr_len:
                return None
    except OSError:
        return None

    # Minimal trailing ASCII space padding (< 64 bytes) and exact '{' ... '}' boundaries (q4_fitq.cpp:1578-1589).
    pad = 0
    while pad < len(raw_hdr) and raw_hdr[len(raw_hdr) - 1 - pad] == 0x20:
        pad += 1
    if pad >= 64:
        return None
    jlen = len(raw_hdr) - pad
    if jlen < 2 or raw_hdr[0] != ord("{") or raw_hdr[jlen - 1] != ord("}"):
        return None
    try:
        hdr_text = raw_hdr[:jlen].decode("utf-8")
    except UnicodeDecodeError:
        return None
    embedded_doc = _parse_json_no_dups(hdr_text)
    if embedded_doc is None:
        return None
    if not _validate_fitq_v1_header_and_parts(hdr_text, embedded_doc, payload_bytes):
        return None

    embedded_ident = _extract_arch_fields_from_doc(embedded_doc, fmt="fitq", source=f"fitq_header:{p.name}")

    # 3. Payload-tied sidecar ONLY after the FITQ 1.0 binary container itself passed full structural verification:
    #    exact paired `<stem>.fitq.json` uniquely bound to THIS binary payload.
    base_dir = p.parent
    stem = p.name[: -len(".fitq.bin")] if ln.endswith(".fitq.bin") else p.name[: -len(".fitq")]
    paired_json = base_dir / f"{stem}.fitq.json"
    paired_ident: Optional[Dict[str, Any]] = None
    if paired_json.is_file() and not paired_json.is_symlink():
        pdoc = _read_bounded_json_file(paired_json, max_bytes=_FITQ_MAX_HEADER_BYTES)
        if pdoc is None:
            return None
        if pdoc.get("format") is not None and str(pdoc.get("format")).strip().upper() != "FITQ":
            return None
        decl_target = _extract_declared_payload_filename(pdoc)
        if decl_target and decl_target != p.name:
            if embedded_ident is not None:
                return embedded_ident
            return None
        sibling_other = base_dir / (f"{stem}.fitq" if ln.endswith(".fitq.bin") else f"{stem}.fitq.bin")
        if (sibling_other.exists() or sibling_other.is_symlink()) and decl_target != p.name:
            if embedded_ident is not None:
                return embedded_ident
            return None
        paired_ident = _extract_arch_fields_from_doc(pdoc, fmt="fitq", source=f"fitq_paired:{paired_json.name}")

    if embedded_ident is not None and paired_ident is not None:
        return _merge_identities_if_compatible(embedded_ident, paired_ident)
    if embedded_ident is not None:
        return embedded_ident
    if paired_ident is not None:
        return paired_ident
    return None


def _parse_safetensors_index_weight_map(idx_p: Path) -> Optional[Dict[str, set[str]]]:
    """Parse ``model.safetensors.index.json`` ONCE per directory into shard_filename -> expected tensor names (N12)."""
    if idx_p.is_symlink() or not idx_p.is_file():
        return None
    idoc = _read_bounded_json_file(idx_p, max_bytes=_SAFETENSORS_MAX_HEADER_BYTES)
    wmap = idoc.get("weight_map") if isinstance(idoc, Mapping) else None
    if not isinstance(wmap, Mapping) or not wmap:
        return None
    expected_by_shard: Dict[str, set[str]] = {}
    for tk, fname in wmap.items():
        if not isinstance(tk, str) or not tk.strip() or not isinstance(fname, str) or not fname.strip():
            return None
        if "/" in fname or "\\" in fname or ".." in fname or not fname.lower().endswith(".safetensors"):
            return None
        expected_by_shard.setdefault(fname, set()).add(tk)
    return expected_by_shard


def inspect_safetensors_files_identity(files: Sequence[str | Path]) -> Optional[Dict[str, Any]]:
    """Inspect an exact list of safetensors files across any depth in O(N) header parses (A13 / N11 / N12).

    - Builds each directory's shard map ONCE per inspection.
    - Parses each shard's safetensors header AT MOST ONCE per inspection (O(N), never O(N^2)).
    - ALWAYS validates any applicable ``model.safetensors.index.json`` shard map EVEN WHEN inline
      ``__metadata__`` is present (never early-returning past an incomplete or mismatched shard map!).
    - Reconciles inline metadata, ``config.json``, and variant signatures across ALL selected files and depths.
    """
    paths = [Path(f) for f in files]
    if not paths:
        return None

    # Local per-inspection caches (shared ONLY within this single call, N12).
    parsed_cache: Dict[Path, Optional[Tuple[Dict[str, Any], set[str]]]] = {}

    def _get_parsed(fp: Path) -> Optional[Tuple[Dict[str, Any], set[str]]]:
        key = fp.resolve() if not fp.is_symlink() else fp
        if key not in parsed_cache:
            parsed_cache[key] = _parse_safetensors_header_and_tensors(fp)
        return parsed_cache[key]

    by_dir: Dict[Path, List[Path]] = {}
    for fp in paths:
        if fp.is_symlink() or not fp.is_file() or fp.suffix.lower() != ".safetensors":
            return None
        by_dir.setdefault(fp.parent, []).append(fp)

    resolved_ids: List[Dict[str, Any]] = []
    for dir_p, dir_files in sorted(by_dir.items(), key=lambda kv: str(kv[0])):
        idx_p = dir_p / "model.safetensors.index.json"
        cfg_p = dir_p / "config.json"
        has_index = idx_p.exists() or idx_p.is_symlink()
        expected_by_shard: Optional[Dict[str, set[str]]] = None
        cfg_ident: Optional[Dict[str, Any]] = None

        if has_index:
            # A13 / N12: Parse shard map ONCE and verify EVERY listed shard bidirectionally in O(N),
            # even when inline __metadata__ is present!
            expected_by_shard = _parse_safetensors_index_weight_map(idx_p)
            if expected_by_shard is None:
                return None
            # Every selected file in this directory MUST belong to the shard map, and EVERY shard in the map MUST exist & match!
            for df in dir_files:
                if df.name not in expected_by_shard:
                    return None
            for shard_name, exp_tensors in sorted(expected_by_shard.items()):
                shard_path = dir_p / shard_name
                parsed_shard = _get_parsed(shard_path)
                if parsed_shard is None:
                    return None
                _shdr, stensors = parsed_shard
                if stensors != exp_tensors:
                    return None
            if cfg_p.is_file() and not cfg_p.is_symlink():
                cdoc = _read_bounded_json_file(cfg_p, max_bytes=_META_JSON_MAX_BYTES)
                if cdoc is not None:
                    cfg_ident = _extract_arch_fields_from_doc(
                        cdoc,
                        fmt="exl3",
                        source=f"safetensors_manifest:{idx_p.name}+{cfg_p.name}",
                    )
            # Reconcile inline metadata across ALL shards in the index (not just dir_files subset!)
            all_shards_to_check = sorted(
                {dir_p / sname for sname in expected_by_shard} | set(dir_files),
                key=lambda x: x.name,
            )
            for sp in all_shards_to_check:
                parsed_s = _get_parsed(sp)
                if parsed_s is None:
                    return None
                hdr_doc, _tkeys = parsed_s
                meta_hdr = hdr_doc.get("__metadata__")
                inline_ident: Optional[Dict[str, Any]] = None
                if isinstance(meta_hdr, Mapping):
                    inline_ident = _extract_arch_fields_from_doc(
                        meta_hdr, fmt="exl3", source=f"safetensors_meta:{sp.name}"
                    )
                if inline_ident is not None and cfg_ident is not None:
                    combined = _merge_identities_if_compatible(inline_ident, cfg_ident)
                    if combined is None:
                        return None
                    resolved_ids.append(combined)
                elif inline_ident is not None:
                    resolved_ids.append(inline_ident)
                elif cfg_ident is not None:
                    resolved_ids.append(dict(cfg_ident))
                else:
                    return None
        else:
            # No shard index in this directory: each safetensors file must carry verified inline __metadata__,
            # and if a sibling config.json exists, reconcile it too (A13)!
            if cfg_p.is_file() and not cfg_p.is_symlink():
                cdoc = _read_bounded_json_file(cfg_p, max_bytes=_META_JSON_MAX_BYTES)
                if cdoc is not None:
                    cfg_ident = _extract_arch_fields_from_doc(
                        cdoc,
                        fmt="exl3",
                        source=f"safetensors_config:{cfg_p.name}",
                    )
            for df in dir_files:
                parsed_s = _get_parsed(df)
                if parsed_s is None:
                    return None
                hdr_doc, _tkeys = parsed_s
                meta_hdr = hdr_doc.get("__metadata__")
                if not isinstance(meta_hdr, Mapping):
                    return None
                inline_ident = _extract_arch_fields_from_doc(
                    meta_hdr, fmt="exl3", source=f"safetensors_meta:{df.name}"
                )
                if inline_ident is None:
                    return None
                if cfg_ident is not None:
                    combined = _merge_identities_if_compatible(inline_ident, cfg_ident)
                    if combined is None:
                        return None
                    resolved_ids.append(combined)
                else:
                    resolved_ids.append(inline_ident)

    if not resolved_ids:
        return None
    return merge_compatible_identities(resolved_ids, strict_all=True)


def declares_deepseek_exl3(directory: Path) -> bool:
    """For refusal diagnostics only. A config cannot authenticate missing or unindexed shards."""
    config = _read_bounded_json_file(directory / "config.json") or {}
    return str(config.get("model_type") or "").lower() in ("deepseek_v41", "deepseek_v41_text")


def inspect_safetensors_identity(path: str | Path) -> Optional[Dict[str, Any]]:
    """Inspect a safetensors/EXL3 file or directory using real tensor headers & O(N) bidirectional shard manifests (A13 / N12)."""
    p = Path(path)
    if p.is_symlink() or not p.exists():
        return None
    if p.is_dir():
        cands = sorted(
            c for c in p.iterdir()
            if c.is_file() and not c.is_symlink() and c.suffix.lower() == ".safetensors"
        )
        return inspect_safetensors_files_identity(cands)
    return inspect_safetensors_files_identity([p])


def inspect_model_file_identity(path: str | Path) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Classify a concrete local runnable model file or directory uniformly across cli, manager, bootstrap, and registry (A13).

    Metadata descriptor files (such as standalone ``*.fitq.json``) are kept strictly
    separate from runnable weight candidates.
    """
    p = Path(path)
    if not p.exists() or (p.is_symlink() and p.suffix.lower() not in (".gguf", ".gguf_file")):
        return "missing", None
    if p.is_file():
        ln = p.name.lower()
        if ln.endswith((".gguf", ".gguf_file", ".dfly2")):
            return "gguf", inspect_gguf_header_metadata(p)
        if ln.endswith(".fitq.json"):
            return "metadata", None
        if ln.endswith((".fitq", ".fitq.bin")):
            return "fitq", inspect_fitq_identity(p)
        if ln.endswith(".safetensors"):
            return "safetensors", inspect_safetensors_identity(p)
        return "unsupported", None
    if p.is_dir():
        gguf_meta = inspect_gguf_header_metadata(p)
        if gguf_meta is not None:
            return "gguf", gguf_meta
        fitq_meta = inspect_fitq_identity(p)
        if fitq_meta is not None:
            return "fitq", fitq_meta
        st_meta = inspect_safetensors_identity(p)
        if st_meta is not None:
            return "safetensors", st_meta
        return "unsupported", None
    return "unsupported", None


def validate_model_variant(
    *,
    model_id: Optional[str] = None,
    architecture: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    file_path: Optional[str | Path] = None,
    require_positive_evidence: bool = False,
) -> str:
    """Enforce the strict v2.0.0 6-model + variant allowlist using trusted format-specific identity (P0-03 / R3-13).

    - Concrete GGUF file headers ALWAYS take precedence over caller-supplied architecture strings
      (and contradictions between caller architecture and file header are rejected).
    - Directory paths are inspected for GGUF or FITQ artifacts so directory routes cannot skip evidence.
    - Managed FITQ models validate cleanly via persisted or inspected FITQ format identity without
      requiring GGUF headers or tripping on presentation display names.
    """
    meta: Dict[str, Any] = dict(metadata) if isinstance(metadata, Mapping) else {}
    caller_arch = (architecture or "").strip().lower()
    meta_arch = _meta_str(meta, "general.architecture", "architecture").strip().lower()
    name_low = _meta_str(meta, "general.name", "name", "variant", "model_name").lower()
    path_low = str(file_path or "").lower()
    mid_norm = normalize_model_key(model_id) if model_id else ""
    declared_fmt = str(meta.get("format") or "").strip().lower()

    if mid_norm in _OUT_OF_SCOPE_SET:
        raise OutOfScopeModelError(mid_norm)

    # Check excluded architecture names directly.
    for probe_arch in (caller_arch, meta_arch):
        if probe_arch in ("minimax", "minimax_m3", "minimax-m3", "mm3"):
            raise OutOfScopeModelError("mm3")
        if probe_arch in ("ling", "bailingmoe", "bailingmoe2", "ling-3.2-air"):
            raise OutOfScopeModelError("ling")
        if probe_arch in ("qwen38", "qwen3_next", "qwen3next", "cyber-frost"):
            raise OutOfScopeModelError("qwen38")
        if probe_arch in ("glm-dsa", "glm_dsa", "glm53-744b"):
            raise OutOfScopeModelError("glm53-744b")

    # Inspect concrete file or directory on disk FIRST so file evidence ALWAYS dominates caller hints (P0-03 / A13).
    file_arch = ""
    if file_path is not None:
        fp = Path(file_path)
        if fp.exists() and (not fp.is_symlink() or fp.suffix.lower() in (".gguf", ".gguf_file")):
            fmt_kind, inspected = inspect_model_file_identity(fp)
            if fmt_kind == "gguf":
                if inspected is None:
                    raise RegistryError(f"unreadable or invalid GGUF header metadata for {fp}")
                # A caller cannot supply missing NextN geometry for a concrete GGUF.
                for key in tuple(meta):
                    if key.endswith(".nextn_predict_layers") or key in ("nextn_predict_layers", "has_blk45_nextn"):
                        del meta[key]
                meta.update(inspected)
                file_arch = _meta_str(inspected, "general.architecture", "architecture").strip().lower()
                name_low = _meta_str(meta, "general.name", "name", "variant", "model_name").lower()
            elif fmt_kind == "fitq":
                if inspected is None:
                    raise RegistryError(f"unreadable or unsupported FITQ model identity for {fp}")
                meta.update(inspected)
                declared_fmt = "fitq"
                file_arch = str(inspected.get("architecture") or "").strip().lower()
            elif fmt_kind == "safetensors":
                if inspected is None:
                    if declares_deepseek_exl3(fp.parent):
                        raise DeepSeekEXL3Error()
                    raise RegistryError(f"unreadable or unsupported safetensors/EXL3 model identity for {fp}")
                meta.update(inspected)
                declared_fmt = "exl3"
                file_arch = str(inspected.get("architecture") or "").strip().lower()
            elif fmt_kind == "metadata":
                raise RegistryError(f"metadata descriptor is not a runnable model weight file: {fp.name!r}")
            elif fmt_kind == "unsupported" and require_positive_evidence:
                if fp.is_dir() and declares_deepseek_exl3(fp):
                    raise DeepSeekEXL3Error()
                raise RegistryError(f"unsupported or unrecognised model file format: {fp.name!r}")

    # File-derived architecture ALWAYS takes precedence over caller-supplied architecture; reject contradictions!
    if file_arch and caller_arch:
        file_fam = _ARCH_TO_CANONICAL.get(file_arch, "")
        caller_fam = _ARCH_TO_CANONICAL.get(caller_arch, "")
        if file_arch != caller_arch and (not file_fam or not caller_fam or file_fam != caller_fam):
            raise RegistryError(
                f"contradictory architecture: file reports {file_arch!r} but caller supplied {caller_arch!r}"
            )
    arch_low = file_arch or meta_arch or caller_arch

    if arch_low in _OOS_ARCH_MAP:
        oos_id = _OOS_ARCH_MAP[arch_low]
        raise OutOfScopeModelError(
            oos_id,
            reason=OUT_OF_SCOPE_REASONS.get(oos_id, f"architecture {arch_low!r} is out of scope; use v1.2.48"),
        )

    arch_family = _ARCH_TO_CANONICAL.get(arch_low, "")
    if arch_low and not arch_family:
        raise RegistryError(
            f"unsupported model architecture {arch_low!r}; allowed v2.0.0 families: {', '.join(IN_SCOPE_MODEL_IDS)}"
        )
    if mid_norm and mid_norm not in _IN_SCOPE_SET:
        raise RegistryError(
            f"unsupported model id {model_id!r}; allowed v2.0.0 families: {', '.join(IN_SCOPE_MODEL_IDS)}"
        )
    if mid_norm and arch_family and mid_norm != arch_family:
        raise RegistryError(
            f"contradictory model identity: model_id={mid_norm!r} conflicts with GGUF architecture {arch_low!r} ({arch_family!r})"
        )

    canonical_family = mid_norm or arch_family
    if canonical_family == "ds4" and declared_fmt in ("exl3", "safetensors"):
        # The native EXL3 view omits the lookup rows even if sidecars exist.
        # An indexed trunk or a legacy --engram-table path cannot prove readiness.
        raise DeepSeekEXL3Error()
    if require_positive_evidence and not canonical_family:
        raise RegistryError(
            f"unable to positively identify one of the 6 approved v2.0.0 model families ({', '.join(IN_SCOPE_MODEL_IDS)})"
        )
    if require_positive_evidence and not arch_low:
        raise RegistryError(
            f"missing positive architecture evidence in metadata for model {canonical_family!r}"
        )

    # Distinguish & positively validate Inkling 2 Mini (24 physical / 48 virtual layers, 2304 dim, 3 loops)
    # vs Inkling 2 Small (48L / 4608 dim / 1 loop).
    if canonical_family == "ik2" or arch_low in ("inkling2", "inkling2_loop", "ik2"):
        n_layers = _meta_int(meta, f"{arch_low}.block_count", "inkling2.block_count", "block_count", "n_layer")
        n_embd = _meta_int(meta, f"{arch_low}.embedding_length", "inkling2.embedding_length", "embedding_length", "n_embd")
        n_loops = _meta_int(
            meta,
            f"{arch_low}.num_loops",
            f"{arch_low}.loop_count",
            f"{arch_low}.n_loops",
            "inkling2.num_loops",
            "inkling2.loop_count",
            "inkling2.n_loops",
            "num_loops",
            "loop_count",
            "n_loops",
        )
        is_mini_virtual_48 = (n_layers == 48 and n_loops == 3 and (n_embd is None or n_embd == 2304))
        if (
            (n_layers is not None and n_layers >= 40 and not is_mini_virtual_48)
            or (n_embd is not None and n_embd >= 4096)
            or (n_loops is not None and n_loops == 1 and (n_layers is None or n_layers > 24))
            or "inkling-2-small" in name_low
            or "inkling 2 small" in name_low
            or "ik2-small" in name_low
            or "inkling-2-small" in path_low
            or "ik2-small" in path_low
        ):
            raise OutOfScopeModelError(
                "ik2-small",
                reason=(
                    f"Inkling 2 Small ({n_layers or 48}L / {n_embd or 4608} dim / {n_loops or 1} loop) "
                    f"is retired in v2.0.0; only Inkling 2 Mini (24L / 2304 dim / 3 loops) is supported. "
                    f"Use v1.2.48 ({V1248_RELEASE_URL}). Your files remain intact."
                ),
            )
        if n_layers is not None and n_layers != 24 and not is_mini_virtual_48:
            raise OutOfScopeModelError(
                "ik2-small",
                reason=f"Inkling 2 variant has {n_layers} layers; v2.0.0 requires Inkling 2 Mini (24L / 2304 dim / 3 loops).",
            )
        if n_embd is not None and n_embd != 2304:
            raise OutOfScopeModelError(
                "ik2-small",
                reason=f"Inkling 2 variant has embedding width {n_embd}; v2.0.0 requires Inkling 2 Mini (24L / 2304 dim / 3 loops).",
            )
        if n_loops is not None and n_loops != 3:
            raise OutOfScopeModelError(
                "ik2-small",
                reason=f"Inkling 2 variant has {n_loops} loop(s); v2.0.0 requires Inkling 2 Mini (24L / 2304 dim / 3 loops).",
            )
        if require_positive_evidence and ((n_layers != 24 and not is_mini_virtual_48) or n_embd != 2304 or n_loops != 3):
            raise RegistryError(
                "Inkling 2 Mini requires positive geometry evidence (24 physical or 48 virtual layers, width 2304, 3 loops); "
                f"got layers={n_layers!r}, n_embd={n_embd!r}, n_loops={n_loops!r}"
            )

    # Distinguish & positively validate GLM-5.3-Flash (45 layers) vs GLM-5.3 744B.
    if canonical_family == "glm53" or arch_low in ("glm53", "glm4_moe", "glm_moe_dsa", "glm-dsa"):
        n_layers = _meta_int(meta, f"{arch_low}.block_count", "glm53.block_count", "glm4_moe.block_count", "block_count", "n_layer")
        n_embd = _meta_int(meta, f"{arch_low}.embedding_length", "glm53.embedding_length", "glm4_moe.embedding_length", "embedding_length", "n_embd")
        n_exp = _meta_int(meta, f"{arch_low}.expert_count", "glm53.expert_count", "glm4_moe.expert_count", "expert_count")
        is_744_name = (
            ("744b" in name_low or "glm-dsa" in name_low or re.search(r"\bglm-?5\.3\b(?!-flash)", name_low) is not None)
            and "flash" not in name_low
        )
        is_744_path = (
            ("744b" in path_low or "glm-5.3-maya" in path_low or "glm53-744b" in path_low)
            and "flash" not in path_low
        )
        if (
            arch_low in ("glm-dsa", "glm_dsa")
            or (n_layers is not None and n_layers >= 70)
            or (n_embd is not None and n_embd >= 6144)
            or is_744_name
            or is_744_path
        ):
            raise OutOfScopeModelError(
                "glm53-744b",
                reason=(
                    f"GLM-5.3 744B is retired in v2.0.0; only GLM-5.3-Flash (45 layers) is supported. "
                    f"Use v1.2.48 ({V1248_RELEASE_URL}). Your files remain intact."
                ),
            )
        nextn = [value for key, value in meta.items()
                 if key == "nextn_predict_layers" or key.endswith(".nextn_predict_layers")]
        flash_geometry = (
            (n_layers == 45 and all(v == 0 for v in nextn) and not meta.get("has_blk44_nextn"))
            or (n_layers == 46 and bool(nextn) and all(type(v) is int and v == 1 for v in nextn)
                and meta.get("has_blk45_nextn") is True and n_exp == 288)
        )
        if n_layers is not None and not flash_geometry:
            raise OutOfScopeModelError(
                "glm53-744b",
                reason=f"GLM-5.3 variant has {n_layers} layers; Flash requires 45 trunk layers, "
                       "288 experts and optionally one verified NextN block.",
            )
        if n_exp is not None and n_exp != 288:
            raise OutOfScopeModelError(
                "glm53-744b",
                reason=f"GLM-5.3 variant has {n_exp} experts; v2.0.0 requires GLM-5.3-Flash (45 layers, 288 experts).",
            )
        if require_positive_evidence and (not flash_geometry or n_exp != 288):
            raise RegistryError(
                "GLM-5.3-Flash requires positive geometry evidence (45 layers, 288 experts); "
                f"got layers={n_layers!r}, experts={n_exp!r}"
            )

    # Reject Qwen-3.8-Flash-Next disguised under qwen4exp / qwen4moe.
    if canonical_family == "qwen4moe" or arch_low in ("qwen4moe", "qwen4exp"):
        if "cyber-frost" in name_low or "qwen-3.8" in name_low or "qwen3.8" in name_low or "cyber-frost" in path_low:
            raise OutOfScopeModelError("qwen38")

    return canonical_family


def inspect_gguf_files_identity(files: Sequence[str | Path]) -> Optional[Dict[str, Any]]:
    """Inspect an exact discovered list of GGUF files across ANY depth and compare all groups/shards (A13 / N11)."""
    paths = [Path(f) for f in files]
    if not paths:
        return None
    shard_re = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<tot>\d{5})\.(?:gguf|gguf_file)$", re.IGNORECASE)
    metas: List[Tuple[Path, Dict[str, Any]]] = []
    seen_parts = set()
    for cand in paths:
        if not cand.is_file():
            return None
        cm = _read_gguf_header(cand)
        if cm is None:
            return None
        # GGUF split.no is zero-based. A renamed single part is not a complete model.
        match = shard_re.match(cand.name)
        total = int(match["tot"]) if match else 1
        index = int(match["idx"]) - 1 if match else 0
        if cm.get("split.count", total) != total or cm.get("split.no", index) != index:
            return None
        if match:
            key = (cand.parent, match["prefix"], cand.resolve())
            if key in seen_parts:
                return None
            seen_parts.add(key)
        metas.append((cand, cm))

    # Pick a primary (shard 1 or non-sharded) file as reference; if all are higher shards, fail closed.
    primary_meta: Optional[Dict[str, Any]] = None
    for cand, cm in metas:
        sm = shard_re.match(cand.name)
        is_higher = bool(sm and int(sm.group("idx")) > 1)
        if not is_higher and _variant_agreement_signature(cm)[0]:
            primary_meta = cm
            break
    if primary_meta is None:
        return None
    primary_sig = _variant_agreement_signature(primary_meta)
    if not primary_sig[0]:
        return None

    for cand, cm in metas:
        sm = shard_re.match(cand.name)
        is_higher_shard = bool(sm and int(sm.group("idx")) > 1)
        csig = _variant_agreement_signature(cm)
        if is_higher_shard:
            for idx_f in range(len(primary_sig)):
                if csig[idx_f] not in (None, "") and primary_sig[idx_f] not in (None, "") and csig[idx_f] != primary_sig[idx_f]:
                    return None
        else:
            if csig != primary_sig:
                return None
    if primary_sig[0] == "glm53" and primary_sig[1] in (45, 46):
        # Each independent set must supply its own evidence, even in a mixed directory.
        groups: Dict[Tuple[Path, str, int, str], bool] = {}
        marker = f"has_blk{primary_sig[1] - 1}_nextn"
        for cand, cm in metas:
            match = shard_re.match(cand.name)
            key = (cand.parent, match["prefix"] if match else cand.name,
                   int(match["tot"]) if match else 0, cand.suffix)
            if marker not in cm:  # Higher shards can omit architecture and geometry.
                cm = _read_gguf_header(cand, glm_layers=primary_sig[1])
                if cm is None:
                    return None
            groups[key] = groups.get(key, False) or cm[marker]
            for k, v in cm.items():
                if k.endswith(".nextn_predict_layers") and v != primary_meta.get(k):
                    return None
        if any(found != (primary_sig[1] == 46) for found in groups.values()):
            return None
        primary_meta[marker] = primary_sig[1] == 46
    return primary_meta


def inspect_gguf_header_metadata(path: str | Path) -> Optional[Dict[str, Any]]:
    """Lightweight stdlib GGUF header metadata reader for variant allowlist enforcement (A13 / N11)."""
    p = Path(path)
    if not p.exists():
        return None
    if p.is_dir():
        ptr = p / ".gguf_file"
        if ptr.is_file() and not ptr.is_symlink():
            lines = ptr.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
            if not lines or not lines[0].strip():
                return None
            target = lines[0].strip()
            tp = Path(target)
            p = tp if tp.is_absolute() else (p / tp)
        else:
            cands = sorted(
                c for c in p.iterdir()
                if c.is_file()
                and c.suffix.lower() in (".gguf", ".gguf_file")
                and "mmproj" not in c.name.lower()
                and not c.name.lower().startswith(("mmproj", "mtp-", "ple-", "dfly2", "dflash", "dspark"))
                and ".dfly2." not in c.name.lower()
                and "drafter" not in c.name.lower()
            )
            return inspect_gguf_files_identity(cands)
    meta = _read_gguf_header(p)
    if meta is None:
        return None
    family, layers, *_ = _variant_agreement_signature(meta)
    if family == "glm53" and layers in (45, 46):
        match = re.fullmatch(r"(.+)-00001-of-(\d{5})(\.gguf(?:_file)?)", p.name, re.I)
        if match:
            prefix, total, suffix = match.groups()
            if not 1 <= int(total) <= 1024:
                return None
            return inspect_gguf_files_identity([
                p.with_name(f"{prefix}-{idx:05d}-of-{total}{suffix}") for idx in range(1, int(total) + 1)
            ])
    return meta


def _read_gguf_header(p: Path, *, glm_layers: Optional[int] = None) -> Optional[Dict[str, Any]]:
    import struct

    if not p.is_file():
        return None
    try:
        with p.open("rb") as fh:
            magic = fh.read(4)
            if magic != b"GGUF":
                return None
            version, _n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
            if version < 2 or version > 4 or n_kv > 100000:
                return None

            def _read_str() -> str:
                ln_raw = fh.read(8)
                if len(ln_raw) < 8:
                    raise EOFError
                ln = struct.unpack("<Q", ln_raw)[0]
                if ln > 4 * 1024 * 1024:
                    raise ValueError("gguf string too large")
                return fh.read(ln).decode("utf-8", errors="replace")

            scalar_fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            keep_suffixes = (".architecture", ".name", ".block_count", ".embedding_length", ".num_loops", ".loop_count", ".n_loops", ".expert_count", ".nextn_predict_layers")
            meta: Dict[str, Any] = {}

            def _read_val(vtype: int, keep: bool) -> Any:
                if vtype in scalar_fmt:
                    fmt = scalar_fmt[vtype]
                    raw = fh.read(struct.calcsize(fmt))
                    val = struct.unpack(fmt, raw)[0]
                    return val if keep else None
                if vtype == 8:
                    ln = struct.unpack("<Q", fh.read(8))[0]
                    if keep and ln <= 65536:
                        return fh.read(ln).decode("utf-8", errors="replace")
                    fh.seek(ln, 1)
                    return None
                if vtype == 9:
                    etype, count = struct.unpack("<IQ", fh.read(12))
                    if etype in scalar_fmt:
                        sz = struct.calcsize(scalar_fmt[etype])
                        if keep and count > 0 and count <= 16:
                            first = struct.unpack(scalar_fmt[etype], fh.read(sz))[0]
                            if count > 1:
                                fh.seek(sz * (count - 1), 1)
                            return first
                        fh.seek(sz * count, 1)
                        return None
                    for _ in range(count):
                        _read_val(etype, False)
                    return None
                raise ValueError(f"unknown gguf type {vtype}")

            for _ in range(n_kv):
                k = _read_str()
                vtype = struct.unpack("<I", fh.read(4))[0]
                keep = k.endswith(keep_suffixes) or k in (
                    "general.type", "general.file_type", "general.quantization", "general.quantization_type",
                    "general.quant", "split.count", "split.no",
                )
                val = _read_val(vtype, keep)
                if keep and val is not None:
                    meta[k] = val
            if glm_layers is None:
                family, layers, *_ = _variant_agreement_signature(meta)
                if family == "glm53":
                    glm_layers = layers
            if glm_layers in (45, 46):
                # Only parse tensor descriptors, never seek into the weight data.
                if _n_tensors > 100000:
                    return None
                marker = f"has_blk{glm_layers - 1}_nextn"
                tensor = f"blk.{glm_layers - 1}.nextn.eh_proj.weight"
                meta[marker] = False
                for _ in range(_n_tensors):
                    name = _read_str()
                    dims, = struct.unpack("<I", fh.read(4))
                    if not 1 <= dims <= 4:
                        return None
                    size = 8 * dims + 12
                    if len(fh.read(size)) != size:
                        return None
                    if name == tensor:
                        meta[marker] = True
                        break
            return meta
    except Exception:
        return None


# ---------------------------------------------------------------------------
# V1.2.48-parity per-model & per-quant defaults (all 6 approved models,
# including NemoChonk wired here without modifying models/nemochonk/*).
# ---------------------------------------------------------------------------

V1_THINK_BUDGET_DEFAULT: int = 32768
V1_THINK_BUDGET_MIN: int = 256
V1_THINK_BUDGET_MAX: int = 262144
V1_NEMOCHONK_KV_AUTO_SWITCH: int = 524288
V1_HY4_KV_AUTO_Q8_THRESHOLD: int = 131072

V1_MODEL_DEFAULTS: Mapping[str, Mapping[str, Any]] = {
    "ds4": {
        "sampling": {"temperature": 1.0, "top_p": 1.0},
        "reasoning_effort": "high",
        "thinking_budget": V1_THINK_BUDGET_DEFAULT,
        "ablate_default": "off",
        "kv_default": "auto",
        "kv_preferred": "mla_fp4",
        "ctx_default": 65536,
        "ctx_recommended_max": 262144,
        "ctx_max": 1048576,
        "ctx_choices": (32768, 65536, 131072, 262144, 524288, 1048576),
        "drafter_default": "dspark",
        "drafter_choices": ("dspark", "none"),
        "drafting_default": "auto",
        "spec_min_p": 0.5,
        "dspark_conf": 0.5,
        "dspark_cum": 0.5,
        "suffix_draft": 3,
        "drafter_vram_gb": 1.6,
        "tp_gguf_default": 1,
        "tp_exl3_default": 2,
    },
    "glm53": {
        "sampling": {"temperature": 1.0, "top_p": 0.95},
        "reasoning_effort": "max",
        "thinking_budget": V1_THINK_BUDGET_DEFAULT,
        "ablate_default": "off",
        "kv_default": "auto",
        "kv_preferred": "q8",
        "indexer_quant_default": True,
        "ctx_default": 32768,
        "ctx_recommended_max": 131072,
        "ctx_max": 1048576,
        "ctx_choices": (8192, 32768, 65536, 131072, 262144, 524288, 1048576),
        "drafter_default": "mtp",
        "drafter_choices": ("mtp", "dflash2", "none"),
        "drafting_default": "auto",
        "spec_min_p": 0.5,
        "drafter_vram_gb": 1.4,
    },
    "nemochonk": {
        "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
        "reasoning_effort": "high",
        "thinking_budget": V1_THINK_BUDGET_DEFAULT,
        "ablate_default": "off",
        "kv_default": "auto",
        "kv_preferred": "f16",
        "kv_auto_switch_ctx": V1_NEMOCHONK_KV_AUTO_SWITCH,
        "ctx_default": 32768,
        "ctx_recommended_max": 131072,
        "ctx_max": 1048576,
        "ctx_choices": (8192, 32768, 65536, 131072, 262144, 524288, 1048576),
        "drafter_default": "mtp",
        "drafter_choices": ("auto", "mtp+lookup", "mtp", "lookup", "off"),
        "drafting_default": "auto",
        "spec_min_p": 0.5,
        "drafter_vram_gb": 1.2,
    },
    "qwen4moe": {
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "reasoning_effort": "high",
        "thinking_budget": V1_THINK_BUDGET_DEFAULT,
        "ablate_default": "off",
        "kv_default": "q8",
        "kv_preferred": "q8",
        "ctx_default": 32768,
        "ctx_recommended_gpu": 131072,
        "ctx_recommended_max": 262144,
        "ctx_max": 1048576,
        "ctx_choices": (8192, 32768, 65536, 131072, 262144, 524288, 1048576),
        "drafter_default": "mtp",
        "drafter_choices": ("auto", "mtp", "lookup", "mtp+lookup", "off"),
        "drafting_default": "auto",
        "drafting_sycl_default": "off",
        "spec_min_p": 0.5,
        "drafter_vram_gb": 0.6,
        "drafter_q8_file_gb": 2.0,
        "fitq_mtp_rule": "q8_if_full_vram_else_builtin",
        "draft_min_gain": 1.05,
    },
    "hy4": {
        "sampling": {"temperature": 0.9, "top_p": 1.0},
        "reasoning_effort": "high",
        "thinking_budget": V1_THINK_BUDGET_DEFAULT,
        "ablate_default": "off",
        "kv_default": "auto",
        "kv_preferred": "auto",
        "kv_auto_q8_ctx": V1_HY4_KV_AUTO_Q8_THRESHOLD,
        "ctx_default": 65536,
        "ctx_recommended_max": 262144,
        "ctx_max": 1048576,
        "ctx_choices": (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576),
        "drafter_default": "dfly2",
        "drafter_choices": ("auto", "dfly2", "mtp", "none"),
        "drafting_default": "auto",
        "draft_window": 5,
        "draft_floor": 0.80,
        "mtp_draft_window": 3,
        "mtp_draft_floor": 0.55,
        "draft_tie_margin": 0.02,
        "mtp_vram_bf16_scale": 0.56,
        "dfly2_extra_mib": 32,
        "drafter_vram_gb": 1.8,
    },
    "ik2": {
        "sampling": {"temperature": 1.0, "top_p": 1.0},
        "reasoning_effort": "high",
        "thinking_budget": 0,
        "ablate_default": "off",
        "kv_default": "auto",
        "kv_preferred": "fp8",
        "ctx_default": 32768,
        "ctx_recommended_max": 262144,
        "ctx_max": 1048576,
        "ctx_choices": (32768, 65536, 131072, 262144, 524288, 1048576),
        "drafter_default": "dspark",
        "drafter_choices": ("auto", "dspark", "lookup", "off"),
        "drafting_default": "auto",
        "draft_resident_vram_only": True,
        "drafter_vram_gb": 0.9,
    },
}

# Per-(model_id, normalized_quant_tier) overrides from v1.2.48 tools/maya_quants.py
V1_QUANT_OVERRIDES: Mapping[Tuple[str, str], Mapping[str, Any]] = {
    ("glm53", "maya-xs"): {
        "sampling": {"temperature": 0.7, "top_p": 0.95, "min_p": 0.05},
        "thinking_budget": 8192,
        "kv_default": "q8",
        "kv_preferred": "q8",
        "ctx_default": 131072,
    },
    ("ds4", "maya-xs"): {
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
    },
    ("ds4", "1214-maya-xs"): {
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
    },
}


def _normalize_quant_tier_key(quant_id: Optional[str]) -> str:
    raw = str(quant_id or "").strip().lower()
    if not raw:
        return ""
    if "1214" in raw and "maya-xs" in raw:
        return "1214-maya-xs"
    if raw.startswith("maya-xs") or raw == "xs":
        return "maya-xs"
    if raw.startswith("maya-s24"):
        return "maya-s24"
    if raw.startswith("maya-s") or raw == "s":
        return "maya-s"
    if raw.startswith("maya-m") or raw == "m":
        return "maya-m"
    if raw.startswith("maya-l") or raw == "l":
        return "maya-l"
    return raw


def resolve_sampling_defaults(
    model_id: str,
    *,
    quant_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], str]:
    """Return ``(sampling_dict, reasoning_effort)`` matching v1.2.48 ``MODEL_DEFAULTS`` / ``QUANT_SAMPLING``."""
    mid = normalize_model_key(model_id)
    base = V1_MODEL_DEFAULTS.get(mid)
    if base is None:
        return {"temperature": 1.0, "top_p": 0.95}, "high"
    sampling = dict(base["sampling"])
    effort = str(base.get("reasoning_effort") or "high")
    qkey = _normalize_quant_tier_key(quant_id)
    qov = V1_QUANT_OVERRIDES.get((mid, qkey))
    if qov and isinstance(qov.get("sampling"), Mapping):
        sampling = dict(qov["sampling"])
    return sampling, effort


def resolve_thinking_budget(
    model_id: str,
    *,
    quant_id: Optional[str] = None,
) -> int:
    """Return V1.2.48 default thinking budget (0=unlimited for ik2, 8192 for glm53 Maya-XS, else 32768)."""
    mid = normalize_model_key(model_id)
    qkey = _normalize_quant_tier_key(quant_id)
    qov = V1_QUANT_OVERRIDES.get((mid, qkey))
    if qov and "thinking_budget" in qov:
        return int(qov["thinking_budget"])
    base = V1_MODEL_DEFAULTS.get(mid)
    if base is None:
        return V1_THINK_BUDGET_DEFAULT
    return int(base.get("thinking_budget", V1_THINK_BUDGET_DEFAULT))


def resolve_default_context(
    model_id: str,
    *,
    quant_id: Optional[str] = None,
    vram_gb: Optional[float] = None,
    ram_gb: Optional[float] = None,
    n_gpus: int = 1,
    trained_ctx: Optional[int] = None,
) -> int:
    """Resolve out-of-the-box default context per model, quant, and available memory tier (preserving 1M max)."""
    mid = normalize_model_key(model_id)
    base = V1_MODEL_DEFAULTS.get(mid)
    if base is None:
        return 32768
    qkey = _normalize_quant_tier_key(quant_id)
    qov = V1_QUANT_OVERRIDES.get((mid, qkey))
    ctx = int(qov["ctx_default"]) if (qov and "ctx_default" in qov) else int(base["ctx_default"])

    vram = float(vram_gb) if vram_gb is not None and vram_gb >= 0 else None
    ram = float(ram_gb) if ram_gb is not None and ram_gb >= 0 else None

    if mid == "ik2" and vram is not None:
        # V1 tools/ik2_fit.py: pick largest resident context in [32K..256K] with fp8 KV (~16 KiB/tok, 18.3 GiB base).
        usable = max(0.0, vram - 0.5)
        best = 32768
        for cand in (32768, 65536, 131072, 262144):
            need = 18.3 + (cand * 16384.0) / float(1 << 30)
            if usable >= need:
                best = cand
        ctx = best
    elif mid == "qwen4moe" and vram is not None:
        # V1 tools/qwen4moe_setup.py: 131072 with q8 KV when roomy GPU (>= 24 GB); 32768 on tighter cards/CPU.
        if vram >= 23.0:
            ctx = 131072
    elif mid == "ds4" and vram is not None and ram is not None:
        # V1 DS4_DEFAULT_CONTEXT = 65536, scaling up to 262144 on roomy rigs (or 32768 on tight multi-GPU).
        pool = vram + ram
        if pool >= 260.0 and vram >= 40.0:
            ctx = 262144
        elif pool >= 180.0 and vram >= 24.0:
            ctx = 131072
        elif n_gpus > 1 and vram < 16.0:
            ctx = 32768
    elif mid == "hy4" and vram is not None:
        # V1 HY4_DEFAULT_CONTEXT = 65536; step down on tight 8-12 GB cards so first launch fits smoothly.
        if vram < 10.0:
            ctx = 16384
        elif vram < 15.0:
            ctx = 32768
    elif mid == "glm53" and qkey == "maya-xs" and vram is not None and vram < 20.0:
        ctx = 32768

    if trained_ctx is not None and trained_ctx > 0:
        ctx = min(ctx, int(trained_ctx))
    return max(4096, int(ctx))


def resolve_drafter_defaults(
    model_id: str,
    *,
    quant_id: Optional[str] = None,
    backend: str = "cuda",
    vram_gb: Optional[float] = None,
    weights_gb: Optional[float] = None,
    context_tokens: int = 32768,
) -> Dict[str, Any]:
    """Resolve V1.2.48-parity drafter mode, source, FITQ VRAM rule, and reservation defaults."""
    mid = normalize_model_key(model_id)
    base = V1_MODEL_DEFAULTS.get(mid, {})
    be = normalize_backend(backend) or "cuda"
    is_cpu = be == "cpu"
    is_sycl = be == "sycl"

    drafting = "off" if is_cpu else str(base.get("drafting_default", "auto"))
    drafter = str(base.get("drafter_default", "mtp"))
    mtp_source = "builtin"
    reason = "cpu backend defaults drafting off" if is_cpu else "auto self-bench on first launch"

    if mid == "qwen4moe":
        if is_sycl:
            drafting = "off"
            reason = "qwen4moe drafting defaults off on Intel SYCL"
        elif str(quant_id or "").strip().lower() == "fitq":
            # V1 tools/qwen4moe_setup.py fitq_mtp(): use external Q8_0 MTP only when full model fits in VRAM.
            w_gb = float(weights_gb) if weights_gb is not None else 17.8
            kv_gb = 0.39 * max(1.0, float(context_tokens) / 32768.0)
            if vram_gb is not None and float(vram_gb) >= (w_gb + kv_gb + 2.0 + 1.0):
                mtp_source = "q8"
                reason = "FITQ fits fully in VRAM with Q8_0 MTP file"
            else:
                mtp_source = "builtin"
                reason = "FITQ uses built-in MTP layer to preserve VRAM expert residency"
        else:
            mtp_source = "q8"
    elif mid == "glm53" and is_sycl:
        drafting = "off"
        reason = "glm53 drafting defaults off on Intel SYCL"
    elif mid == "ik2" and vram_gb is not None and not is_cpu:
        # V1 tools/ik2_fit.py: load drafter only when every expert remains resident in VRAM.
        need_resident = 18.3 + (max(1, int(context_tokens)) * 16384.0) / float(1 << 30) + 0.9
        if float(vram_gb) - 0.5 < need_resident:
            reason = "ik2 drafter deferred because experts do not stay 100% resident in VRAM"

    return {
        "drafting": drafting,
        "drafter": drafter,
        "mtp_source": mtp_source,
        "drafter_vram_gb": float(base.get("drafter_vram_gb", 0.0)),
        "spec_min_p": float(base.get("spec_min_p", 0.5)),
        "draft_window": int(base.get("draft_window", 4)),
        "draft_floor": float(base.get("draft_floor", 0.5)),
        "reason": reason,
    }


def resolve_model_defaults(
    model_id: str,
    *,
    quant_id: Optional[str] = None,
    backend: str = "cuda",
    context_tokens: Optional[int] = None,
    vram_gb: Optional[float] = None,
    ram_gb: Optional[float] = None,
    n_gpus: int = 1,
    trained_ctx: Optional[int] = None,
) -> Dict[str, Any]:
    """Single source of truth for V1.2.48-parity out-of-the-box model & quant defaults across all 6 models."""
    mid = normalize_model_key(model_id)
    base = V1_MODEL_DEFAULTS.get(mid)
    if base is None:
        raise UnknownModelError(f"unknown model id {model_id!r}")
    be = normalize_backend(backend) or "cuda"
    sampling, effort = resolve_sampling_defaults(mid, quant_id=quant_id)
    budget = resolve_thinking_budget(mid, quant_id=quant_id)
    ctx_def = (
        int(context_tokens)
        if context_tokens is not None and int(context_tokens) >= 16
        else resolve_default_context(
            mid, quant_id=quant_id, vram_gb=vram_gb, ram_gb=ram_gb, n_gpus=n_gpus, trained_ctx=trained_ctx
        )
    )
    qkey = _normalize_quant_tier_key(quant_id)
    qov = V1_QUANT_OVERRIDES.get((mid, qkey)) or {}

    if be == "cpu":
        kv_cfg = "auto"
        kv_effective = "f16"
    else:
        kv_cfg = str(qov.get("kv_default") or base.get("kv_default") or "auto")
        if mid == "nemochonk":
            kv_effective = "q8" if ctx_def >= V1_NEMOCHONK_KV_AUTO_SWITCH else "f16"
        elif mid == "hy4":
            kv_effective = "q8" if ctx_def >= V1_HY4_KV_AUTO_Q8_THRESHOLD else "f16"
        elif mid == "ik2":
            kv_effective = "fp8"
        elif mid == "glm53":
            kv_effective = "f16"  # gpu_model safely upgrades q8->f16; int8 indexer keys enabled by default
        elif mid == "ds4":
            kv_effective = "mla_fp4" if (vram_gb is not None and vram_gb <= 24.0 and ctx_def >= 65536) else "f16"
        else:
            kv_effective = str(qov.get("kv_preferred") or base.get("kv_preferred") or "q8")

    drafter = resolve_drafter_defaults(
        mid, quant_id=quant_id, backend=be, vram_gb=vram_gb, context_tokens=ctx_def
    )
    return {
        "model_id": mid,
        "quant_id": str(quant_id or ""),
        "sampling": sampling,
        "reasoning_effort": effort,
        "thinking_budget": budget,
        "ablate_default": str(base.get("ablate_default", "off")),
        "kv": kv_cfg,
        "kv_effective": kv_effective,
        "indexer_quant": bool(base.get("indexer_quant_default", False) and be != "cpu"),
        "ctx_default": ctx_def,
        "ctx_max": int(base.get("ctx_max", 1048576)),
        "drafting": drafter["drafting"],
        "drafter": drafter["drafter"],
        "drafter_details": drafter,
    }
