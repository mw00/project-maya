#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Maya-Core Python manifest, registry, inspector and command layer.

Standalone standard-library module for the Maya-Core (``--engine core``)
launcher, setup, picker and server. It reads the same ``manifest.json`` files
as the engine loader under ``models/`` and ``<data>/modules/``, validates them
against schema 1, resolves a model folder's header report to a module, and
builds the ``maya-core`` argument vector without a shell.

The module is intentionally isolated under ``maya-core/python/`` while the
legacy launcher and server are still present in the tree; it has no imports
from ``maya.py`` or ``serve/`` and no third-party dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = 1
ENGINE_ABI_MAJOR = 1
ENGINE_ABI_MINOR = 0
MANIFEST_MAX_BYTES = 1024 * 1024

ALLOWED_FORMATS = ("gguf", "fitq", "exl3")
ALLOWED_BACKENDS = ("cpu", "cuda", "hip", "sycl", "metal")
CONFIG_TYPES = ("u32", "i32", "i64", "u64", "f32", "bool", "str")
CORE_MODULE_IDS = ("qwen4moe", "qwen38", "ling", "hy4", "ik2", "mm3", "ds4", "glm53", "nemochonk")
# Model families as the launcher, setup and configs name them -> manifest id.
FAMILY_MODULE_IDS = {
    "qwen4moe": "qwen4moe", "qwen4exp": "qwen4moe",
    "qwen38": "qwen38", "qwen": "qwen38", "qwen3.8": "qwen38", "qwen3_8": "qwen38",
    "ling": "ling", "ling3_2": "ling", "ling3.2": "ling",
    "hy4": "hy4", "hy4_flash": "hy4",
    "ik2": "ik2", "inkling2": "ik2",
    "mm3": "mm3", "minimax": "mm3", "minimax_m3": "mm3",
    "ds4": "ds4", "deepseek": "ds4", "deepseek4": "ds4",
    "glm53": "glm53", "glm": "glm53", "glm5_3": "glm53",
    "nemochonk": "nemochonk", "nc": "nemochonk", "mistral5": "nemochonk",
}
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


class CoreRegistryError(Exception):
    """Base error for the Python core layer."""


class ManifestError(CoreRegistryError):
    """A manifest or catalog file is missing a field or has a wrong type."""


class RegistryError(CoreRegistryError):
    """Registry lookup or selection failed."""


class UnknownArchitectureError(RegistryError):
    """No module matches the header's format and architecture."""

    def __init__(self, message: str, architecture: str = "", supported: Sequence[str] = ()):
        super().__init__(message)
        self.architecture = architecture
        self.supported = tuple(supported)


class AmbiguousModuleError(RegistryError):
    """Several modules matched the header with the same score."""

    def __init__(self, message: str, candidates: Sequence[str] = ()):
        super().__init__(message)
        self.candidates = tuple(candidates)


class ModuleNotInstalledError(RegistryError):
    """A module id is not in the registry or was rejected."""


class InspectError(CoreRegistryError):
    """The --inspect JSON report is malformed."""


class CommandError(CoreRegistryError):
    """The engine command cannot be built from the given settings."""


class ConfigError(CoreRegistryError):
    """A configuration value does not match the manifest schema."""


class CoreRouteError(CoreRegistryError):
    """A model, family, backend or capability cannot be routed on Maya-Core."""


class BackendUnsupportedError(CoreRouteError):
    """The selected module does not support the requested backend."""


class PackError(CoreRouteError):
    """A backend pack is missing, broken or could not be probed."""


class CapabilityError(CoreRouteError):
    """The selected module lacks a capability the request needs."""


def _reject_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def strict_json_loads(text: str) -> Any:
    """Parse JSON rejecting duplicate keys and NaN/Infinity."""
    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicates,
            parse_constant=lambda name: (_ for _ in ()).throw(ValueError(f"invalid constant {name}")),
        )
    except ValueError as exc:
        raise ValueError(str(exc)) from exc


def _read_json_file(path: Path, *, max_bytes: int = MANIFEST_MAX_BYTES, what: str = "manifest") -> Any:
    try:
        with path.open("rb") as f:
            raw = f.read(max_bytes + 1)
    except OSError as exc:
        raise ManifestError(f"{what}: cannot read {path}: {exc}") from exc
    if len(raw) > max_bytes:
        raise ManifestError(f"{what}: {path} is larger than {max_bytes} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ManifestError(f"{what}: {path} is not UTF-8: {exc}") from exc
    try:
        return strict_json_loads(text)
    except ValueError as exc:
        raise ManifestError(f"{what}: {path}: {exc}") from exc


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool))


def _str_list(obj: Mapping[str, Any], key: str, *, required: bool = False, allow_empty: bool = False) -> List[str]:
    if key not in obj:
        if required:
            raise ManifestError(f"missing field {key}")
        return []
    value = obj[key]
    if not isinstance(value, list):
        raise ManifestError(f"expected array for {key}")
    out: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item or "\x00" in item:
            raise ManifestError(f"expected nonempty string entries in {key}")
        out.append(item)
    if required and not out and not allow_empty:
        raise ManifestError(f"{key} must not be empty")
    return out


def _uint(obj: Mapping[str, Any], key: str, *, maximum: int = 2**32 - 1) -> int:
    if key not in obj:
        raise ManifestError(f"missing field {key}")
    value = obj[key]
    if not _is_int(value) or value < 0 or value > maximum:
        raise ManifestError(f"expected unsigned integer for {key}")
    return int(value)


@dataclass(frozen=True)
class ModuleAbi:
    major: int
    minor: int

    def compatible_with(self, engine_major: int = ENGINE_ABI_MAJOR, engine_minor: int = ENGINE_ABI_MINOR) -> bool:
        return self.major == engine_major and self.minor <= engine_minor

    def reason(self, engine_major: int = ENGINE_ABI_MAJOR, engine_minor: int = ENGINE_ABI_MINOR) -> str:
        if self.compatible_with(engine_major, engine_minor):
            return ""
        return (
            f"needs ABI {self.major}.{self.minor}; engine has ABI "
            f"{engine_major}.{engine_minor}"
        )


@dataclass
class Manifest:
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

    @classmethod
    def from_dict(cls, data: Any, *, path: Optional[str] = None, installed: bool = False,
                  source: str = "in-tree") -> "Manifest":
        if not isinstance(data, dict):
            raise ManifestError("manifest must be a JSON object")
        if "schema" not in data:
            raise ManifestError("missing field schema")
        schema = data["schema"]
        if not _is_int(schema):
            raise ManifestError("expected unsigned integer for schema")
        if schema != SCHEMA_VERSION:
            raise ManifestError(f"unsupported manifest schema {schema} (expected {SCHEMA_VERSION})")
        mid = data.get("id")
        if not isinstance(mid, str) or not mid or not _ID_RE.match(mid):
            raise ManifestError("invalid module id")
        display = data.get("display_name")
        if not isinstance(display, str) or not display or "\x00" in display:
            raise ManifestError("expected nonempty string for display_name")
        abi_data = data.get("module_abi")
        if not isinstance(abi_data, dict):
            raise ManifestError("missing module_abi object")
        abi = ModuleAbi(_uint(abi_data, "major"), _uint(abi_data, "minor"))
        formats = _str_list(data, "formats", required=True, allow_empty=False)
        for fmt in formats:
            if fmt not in ALLOWED_FORMATS:
                raise ManifestError(f"unknown format {fmt}")
        gguf_arch = _str_list(data, "gguf_architecture")
        hf_types = _str_list(data, "hf_model_types")
        if not gguf_arch and not hf_types:
            raise ManifestError("missing module formats or architectures")
        discriminators: Dict[str, str] = {}
        if "discriminators" in data:
            disc = data["discriminators"]
            if not isinstance(disc, dict):
                raise ManifestError("expected object for discriminators")
            for key, value in disc.items():
                if not isinstance(key, str) or not key or "\x00" in key:
                    raise ManifestError("invalid discriminator key")
                if not isinstance(value, str) or "\x00" in value:
                    raise ManifestError(f"expected string discriminator value for {key}")
                discriminators[key] = value
        capabilities: Dict[str, Any] = {}
        if "capabilities" in data:
            caps = data["capabilities"]
            if not isinstance(caps, dict):
                raise ManifestError("expected object for capabilities")
            for key in ("vision", "mtp", "parallel"):
                if key in caps and not isinstance(caps[key], bool):
                    raise ManifestError(f"expected boolean for capabilities.{key}")
            if "drafter" in caps and (not isinstance(caps["drafter"], str) or not caps["drafter"]):
                raise ManifestError("expected nonempty string for capabilities.drafter")
            capabilities = dict(caps)
        hardware: Dict[str, Any] = {}
        if "hardware" in data:
            hw = data["hardware"]
            if not isinstance(hw, dict):
                raise ManifestError("expected object for hardware")
            if "backends" in hw:
                backends = _str_list(hw, "backends")
                for b in backends:
                    if b not in ALLOWED_BACKENDS:
                        raise ManifestError(f"unknown hardware backend {b}")
                hw = dict(hw, backends=backends)
            if "min_cuda_cc" in hw and (not _is_int(hw["min_cuda_cc"]) or hw["min_cuda_cc"] < 0):
                raise ManifestError("expected unsigned integer for hardware.min_cuda_cc")
            hardware = dict(hw)
        config_schema: Dict[str, str] = {}
        if "config_schema" in data:
            schema_obj = data["config_schema"]
            if not isinstance(schema_obj, dict):
                raise ManifestError("expected object for config_schema")
            for key, kind in schema_obj.items():
                if not isinstance(key, str) or not key:
                    raise ManifestError("invalid config_schema key")
                if kind not in CONFIG_TYPES:
                    raise ManifestError(f"unknown config_schema type {kind!r} for {key}")
                config_schema[key] = kind
        metadata_keys = _str_list(data, "metadata_keys")
        defaults: Dict[str, Any] = {}
        if "defaults" in data:
            if not isinstance(data["defaults"], dict):
                raise ManifestError("expected object for defaults")
            defaults = dict(data["defaults"])
        chat: Dict[str, Any] = {}
        if "chat" in data:
            if not isinstance(data["chat"], dict):
                raise ManifestError("expected object for chat")
            chat = dict(data["chat"])
        info_keys: List[Dict[str, Any]] = []
        if "info_keys" in data:
            if not isinstance(data["info_keys"], list):
                raise ManifestError("expected array for info_keys")
            for item in data["info_keys"]:
                if not isinstance(item, dict) or not isinstance(item.get("key"), str) or not item["key"]:
                    raise ManifestError("invalid info_keys entry")
                if not isinstance(item.get("label"), str) or not item["label"]:
                    raise ManifestError("invalid info_keys label")
                info_keys.append(dict(item))
        tests: Dict[str, Any] = {}
        if "tests" in data:
            if not isinstance(data["tests"], dict):
                raise ManifestError("expected object for tests")
            tests = dict(data["tests"])
        cli_aliases = _str_list(data, "cli_aliases")
        legacy_config_keys = _str_list(data, "legacy_config_keys")
        policy: Dict[str, Any] = {}
        if "policy" in data:
            if not isinstance(data["policy"], dict):
                raise ManifestError("expected object for policy")
            policy = dict(data["policy"])
        side_files: List[Any] = []
        if "side_files" in data:
            if not isinstance(data["side_files"], list):
                raise ManifestError("expected array for side_files")
            side_files = list(data["side_files"])
        variants: List[Any] = []
        if "variants" in data:
            if not isinstance(data["variants"], list):
                raise ManifestError("expected array for variants")
            variants = list(data["variants"])
        lic = data.get("license")
        if lic is not None and not isinstance(lic, str):
            raise ManifestError("expected string for license")
        return cls(
            id=mid,
            display_name=display,
            schema=int(schema),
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
        )

    @classmethod
    def load(cls, path: Path | str, *, installed: bool = False, source: str = "in-tree") -> "Manifest":
        p = Path(path)
        data = _read_json_file(p, what="manifest")
        return cls.from_dict(data, path=str(p), installed=installed, source=source)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.raw)

    def names_for_format(self, fmt: str) -> List[str]:
        return list(self.gguf_architectures if fmt == "gguf" else self.hf_model_types)

    def matches(self, fmt: str, architecture: str, metadata: Optional[Mapping[str, Any]] = None) -> bool:
        if fmt not in self.formats:
            return False
        if architecture not in self.names_for_format(fmt):
            return False
        for key, wanted in self.discriminators.items():
            if metadata is None or key not in metadata or str(metadata[key]) != wanted:
                return False
        return True

    def match_score(self, fmt: str, architecture: str, metadata: Optional[Mapping[str, Any]] = None) -> int:
        if not self.matches(fmt, architecture, metadata):
            return 0
        return 10 + 100 * len(self.discriminators)

    def abi_compatible(self, engine_major: int = ENGINE_ABI_MAJOR,
                       engine_minor: int = ENGINE_ABI_MINOR) -> bool:
        return self.abi.compatible_with(engine_major, engine_minor)


def quant_label_from_types(tensor_types: Mapping[str, Any]) -> str:
    """Derive a short quant label from tensor type counts."""
    if not tensor_types:
        return "unknown"
    counts: Dict[str, int] = {}
    for name, count in tensor_types.items():
        if not isinstance(name, str) or not name:
            raise InspectError("tensor_types keys must be nonempty strings")
        if not _is_int(count) or count < 0:
            raise InspectError(f"tensor_types count for {name} must be a non-negative integer")
        if count > 0:
            counts[name] = counts.get(name, 0) + int(count)
    if not counts:
        return "unknown"
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(ordered) == 1:
        return ordered[0][0].upper()
    names = sorted(counts)
    upper = {n.upper() for n in names}
    if upper <= {"F32", "F16", "BF16"} and "F32" in upper and len(upper) == 1:
        return "F32"
    # Common llama.cpp style labels for the standard K-quant mixtures.
    if upper == {"Q4_K", "Q6_K"}:
        return "Q4_K_M"
    if upper <= {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"} and "Q4_K" in upper:
        if "Q6_K" in upper and "Q4_K" in upper:
            return "Q4_K_M"
        if "Q5_K" in upper and "Q4_K" in upper:
            return "Q5_K_M"
        if upper == {"Q2_K", "Q4_K"}:
            return "Q2_K"
    if upper <= {"Q3_K", "Q4_K", "Q5_K", "Q6_K"} and "Q4_K" not in upper and "Q6_K" in upper:
        return "Q6_K"
    return "+".join(name.upper() for name, _ in ordered[:2])


@dataclass(frozen=True)
class InspectFile:
    path: str
    role: str = "model"
    size: Optional[int] = None
    first_shard: bool = False


@dataclass
class InspectReport:
    format: str
    architecture: str
    name: Optional[str] = None
    size_label: Optional[str] = None
    quant_label: str = "unknown"
    tensor_types: Dict[str, int] = field(default_factory=dict)
    n_layer: Optional[int] = None
    n_expert: Optional[int] = None
    n_expert_used: Optional[int] = None
    n_embd: Optional[int] = None
    n_vocab: Optional[int] = None
    context_length: Optional[int] = None
    template_present: bool = False
    files: List[InspectFile] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    module: Optional[Dict[str, Any]] = None
    module_error: Optional[str] = None
    tensor_map: Optional[Dict[str, Any]] = None
    backends: Optional[Dict[str, Any]] = None

    @property
    def model_files(self) -> List[InspectFile]:
        return [f for f in self.files if f.role == "model"]


def _opt_uint(obj: Mapping[str, Any], key: str) -> Optional[int]:
    if key not in obj or obj[key] is None:
        return None
    value = obj[key]
    if not _is_int(value) or value < 0:
        raise InspectError(f"inspect field {key} must be a non-negative integer")
    return int(value)


def parse_inspect_json(payload: Any) -> InspectReport:
    """Parse the JSON written by ``maya-core --inspect PATH --json``.

    The report is header-only: format, architecture, optional name/size label,
    tensor type counts, layer/expert counts, whether a chat template is present
    and the grouped files (model shards, mmproj, MTP, PLE, drafter).
    """
    if isinstance(payload, (bytes, bytearray)):
        try:
            payload = payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InspectError(f"inspect JSON is not UTF-8: {exc}") from exc
    if isinstance(payload, str):
        try:
            data = strict_json_loads(payload)
        except ValueError as exc:
            raise InspectError(f"inspect JSON is invalid: {exc}") from exc
    else:
        data = payload
    if not isinstance(data, dict):
        raise InspectError("inspect report must be a JSON object")
    fmt = data.get("format")
    if not isinstance(fmt, str) or not fmt:
        raise InspectError("inspect report is missing format")
    if fmt not in ALLOWED_FORMATS and fmt != "safetensors":
        raise InspectError(f"unknown inspect format {fmt}")
    arch = data.get("architecture")
    if not isinstance(arch, str) or not arch:
        raise InspectError("inspect report is missing architecture")
    name = data.get("name")
    if name is not None and not isinstance(name, str):
        raise InspectError("inspect field name must be a string")
    size_label = data.get("size_label")
    if size_label is not None and not isinstance(size_label, str):
        raise InspectError("inspect field size_label must be a string")
    tensor_types: Dict[str, int] = {}
    raw_types = data.get("tensor_types", {})
    if raw_types is None:
        raw_types = {}
    if not isinstance(raw_types, dict):
        raise InspectError("inspect field tensor_types must be an object")
    for key, count in raw_types.items():
        if not isinstance(key, str) or not key:
            raise InspectError("tensor_types keys must be nonempty strings")
        if not _is_int(count) or count < 0:
            raise InspectError(f"tensor_types count for {key} must be a non-negative integer")
        tensor_types[key] = int(count)
    quant = data.get("quant")
    if quant is not None and not isinstance(quant, str):
        raise InspectError("inspect field quant must be a string")
    quant_label = quant if quant else quant_label_from_types(tensor_types)
    template = data.get("template_present", False)
    if not isinstance(template, bool):
        raise InspectError("inspect field template_present must be a boolean")
    raw_files = data.get("files", data.get("shards", []))
    if raw_files is None:
        raw_files = []
    if not isinstance(raw_files, list):
        raise InspectError("inspect field files must be an array")
    files: List[InspectFile] = []
    for item in raw_files:
        if isinstance(item, str):
            role = classify_file_role(item)
            files.append(InspectFile(path=item, role=role))
            continue
        if not isinstance(item, dict):
            raise InspectError("inspect file entries must be strings or objects")
        path = item.get("path")
        if not isinstance(path, str) or not path:
            raise InspectError("inspect file entry is missing path")
        role = item.get("role", classify_file_role(path))
        if not isinstance(role, str) or role not in ("model", "mmproj", "mtp", "ple", "drafter", "engram", "other"):
            raise InspectError(f"unknown inspect file role {role!r}")
        size = item.get("size")
        if size is not None and (not _is_int(size) or size < 0):
            raise InspectError("inspect file size must be a non-negative integer")
        files.append(InspectFile(path=path, role=role, size=size, first_shard=bool(item.get("first_shard", False))))
    metadata = data.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict):
        raise InspectError("inspect field metadata must be an object")
    raw_module = data.get("module")
    if raw_module is not None and not isinstance(raw_module, dict):
        raise InspectError("inspect field module must be an object or null")
    module_error = data.get("module_error")
    if module_error is not None and not isinstance(module_error, str):
        raise InspectError("inspect field module_error must be a string")
    raw_tmap = data.get("tensor_map")
    if raw_tmap is not None and not isinstance(raw_tmap, dict):
        raise InspectError("inspect field tensor_map must be an object")
    raw_backends = data.get("backends")
    if raw_backends is not None and not isinstance(raw_backends, dict):
        raise InspectError("inspect field backends must be an object")
    return InspectReport(
        format=fmt,
        architecture=arch,
        name=name,
        size_label=size_label,
        quant_label=quant_label,
        tensor_types=tensor_types,
        n_layer=_opt_uint(data, "n_layer"),
        n_expert=_opt_uint(data, "n_expert"),
        n_expert_used=_opt_uint(data, "n_expert_used"),
        n_embd=_opt_uint(data, "n_embd"),
        n_vocab=_opt_uint(data, "n_vocab"),
        context_length=_opt_uint(data, "context_length"),
        template_present=template,
        files=files,
        metadata=dict(metadata),
        module=dict(raw_module) if raw_module is not None else None,
        module_error=module_error,
        tensor_map=dict(raw_tmap) if raw_tmap is not None else None,
        backends=dict(raw_backends) if raw_backends is not None else None,
    )


def classify_file_role(path: str) -> str:
    name = Path(path).name.lower()
    if name.startswith("mmproj") or name in ("vision.json", "vision.bin"):
        return "mmproj"
    if name.startswith("mtp-") or name == "mtp.gguf" or ".mtp." in name:
        return "mtp"
    if name.startswith("ple-") or name.startswith("no-ple-"):
        return "ple"
    if "engram" in name:
        return "engram"
    if ("drafter" in name or "draft" in name or name.startswith("dspark")
            or name.startswith("dflash") or name.startswith("dfly2")):
        return "drafter"
    if name.endswith((".gguf", ".fitq")):
        return "model"
    return "other"


def group_shards(names: Iterable[str]) -> Dict[str, List[str]]:
    """Group a folder's file names into model shards and side files.

    Numbered shards ``name-00001-of-0000N.gguf`` are collected in shard order
    under ``model``; mmproj, MTP, PLE, drafter and Engram files get their own
    roles, and anything else is listed under ``other``.
    """
    groups: Dict[str, List[Tuple[int, str]]] = {
        "model": [], "mmproj": [], "mtp": [], "ple": [], "drafter": [], "engram": [], "other": []
    }
    for name in sorted(set(names)):
        base = Path(name).name
        role = classify_file_role(base)
        order = 0
        match = _SHARD_RE.match(base)
        if match and role == "model":
            order = int(match.group("index"))
        groups.setdefault(role, []).append((order, base))
    return {role: [n for _, n in sorted(items, key=lambda pair: (pair[0], pair[1]))]
            for role, items in groups.items() if items}


def _load_catalog_dict(path: Path) -> Dict[str, Any]:
    data = _read_json_file(path, what="catalog")
    if not isinstance(data, dict):
        raise ManifestError(f"catalog {path} must be a JSON object")
    quants = data.get("quants", {})
    if not isinstance(quants, dict):
        raise ManifestError(f"catalog {path}: quants must be an object")
    for name, entry in quants.items():
        if not isinstance(name, str) or not name:
            raise ManifestError(f"catalog {path}: invalid quant name")
        if not isinstance(entry, dict):
            raise ManifestError(f"catalog {path}: quant {name} must be an object")
        if "defaults" in entry and not isinstance(entry["defaults"], dict):
            raise ManifestError(f"catalog {path}: quant {name} defaults must be an object")
    return data


@dataclass
class Registry:
    manifests: Dict[str, Manifest] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    rejected: Dict[str, str] = field(default_factory=dict)
    catalogs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __iter__(self) -> Iterable[Manifest]:
        return iter(self.manifests.values())

    def __len__(self) -> int:
        return len(self.manifests)

    def ids(self) -> List[str]:
        return sorted(self.manifests)

    def _add(self, manifest: Manifest, catalog: Optional[Dict[str, Any]] = None) -> None:
        mid = manifest.id
        if mid in self.manifests or mid in self.rejected:
            self.manifests.pop(mid, None)
            self.catalogs.pop(mid, None)
            self.rejected[mid] = f"duplicate module id: {mid}"
            self.warnings.append(self.rejected[mid])
            return
        self.manifests[mid] = manifest
        if catalog is not None:
            self.catalogs[mid] = catalog

    def scan(self, models_dir: Optional[Path | str] = None, data_dir: Optional[Path | str] = None,
             staged_dir: Optional[Path | str] = None) -> "Registry":
        if models_dir is not None:
            root = Path(models_dir)
            if root.is_dir():
                for entry in sorted(root.iterdir(), key=lambda p: p.name):
                    if not entry.is_dir():
                        continue
                    file = entry / "manifest.json"
                    if not file.is_file():
                        continue
                    try:
                        manifest = Manifest.load(file, installed=False, source="in-tree")
                        if manifest.id != entry.name:
                            raise ManifestError(f"{file}: module id does not match directory")
                        catalog_path = entry / "catalog.json"
                        catalog = _load_catalog_dict(catalog_path) if catalog_path.is_file() else None
                        self._add(manifest, catalog)
                    except ManifestError as exc:
                        self.warnings.append(str(exc))
        if data_dir is not None:
            root = Path(data_dir) / "modules"
            if root.is_dir():
                for module_dir in sorted(root.iterdir(), key=lambda p: p.name):
                    if not module_dir.is_dir():
                        continue
                    for version_dir in sorted(module_dir.iterdir(), key=lambda p: p.name):
                        if not version_dir.is_dir():
                            continue
                        file = version_dir / "manifest.json"
                        if not file.is_file():
                            continue
                        try:
                            manifest = Manifest.load(file, installed=True, source="installed")
                            if manifest.id != module_dir.name:
                                raise ManifestError(f"{file}: module id does not match directory")
                            self._add(manifest)
                        except ManifestError as exc:
                            self.warnings.append(str(exc))
        if staged_dir is not None:
            root = Path(staged_dir)
            if root.is_dir():
                for entry in sorted(root.iterdir(), key=lambda p: p.name):
                    if not entry.is_dir():
                        continue
                    file = entry / "manifest.json"
                    if not file.is_file():
                        continue
                    try:
                        manifest = Manifest.load(file, installed=True, source="staged")
                        if manifest.id != entry.name:
                            raise ManifestError(f"{file}: module id does not match directory")
                        self._add(manifest)
                    except ManifestError as exc:
                        self.warnings.append(str(exc))
        return self

    def get(self, module_id: str) -> Manifest:
        if module_id in self.rejected:
            raise ModuleNotInstalledError(self.rejected[module_id])
        if module_id not in self.manifests:
            raise ModuleNotInstalledError(f"module not installed: {module_id}")
        return self.manifests[module_id]

    def candidates(self, fmt: str, architecture: str,
                   metadata: Optional[Mapping[str, Any]] = None) -> List[Tuple[Manifest, int]]:
        out: List[Tuple[Manifest, int]] = []
        for manifest in self.manifests.values():
            score = manifest.match_score(fmt, architecture, metadata)
            if score > 0:
                out.append((manifest, score))
        return out

    def select(self, fmt: str, architecture: str, metadata: Optional[Mapping[str, Any]] = None) -> Manifest:
        candidates = self.candidates(fmt, architecture, metadata)
        if not candidates:
            supported = sorted({
                name for m in self.manifests.values()
                if fmt in m.formats
                for name in m.names_for_format(fmt)
            })
            detail = f" ({', '.join(supported)})" if supported else ""
            raise UnknownArchitectureError(
                f"no module for {architecture or '<empty>'} ({fmt}); supported families{detail}",
                architecture=architecture,
                supported=supported,
            )
        best_score = max(score for _, score in candidates)
        best = [m for m, score in candidates if score == best_score]
        if len(best) > 1:
            ids = sorted(m.id for m in best)
            raise AmbiguousModuleError(f"ambiguous modules for {architecture}: {', '.join(ids)}", candidates=ids)
        return best[0]

    def abi_check(self, module_id: str, engine_major: int = ENGINE_ABI_MAJOR,
                  engine_minor: int = ENGINE_ABI_MINOR) -> Tuple[bool, str]:
        manifest = self.get(module_id)
        ok = manifest.abi_compatible(engine_major, engine_minor)
        return (True, "") if ok else (False, f"{module_id}: {manifest.abi.reason(engine_major, engine_minor)}")

    def catalog_for(self, module_id: str) -> Optional[Dict[str, Any]]:
        self.get(module_id)
        return self.catalogs.get(module_id)


def load_registry(models_dir: Optional[Path | str], data_dir: Optional[Path | str] = None,
                  staged_dir: Optional[Path | str] = None) -> Registry:
    return Registry().scan(models_dir=models_dir, data_dir=data_dir, staged_dir=staged_dir)


def load_catalog(path: Path | str) -> Dict[str, Any]:
    return _load_catalog_dict(Path(path))


def validate_config_value(key: str, kind: str, value: Any) -> Any:
    if kind == "bool":
        if not isinstance(value, bool):
            raise ConfigError(f"{key}: expected bool")
        return value
    if kind == "str":
        if not isinstance(value, str):
            raise ConfigError(f"{key}: expected str")
        return value
    if kind == "f32":
        if not _is_number(value) or value != value or value in (float("inf"), float("-inf")):
            raise ConfigError(f"{key}: expected finite number")
        return float(value)
    if not _is_int(value):
        raise ConfigError(f"{key}: expected integer for {kind}")
    if kind == "u32":
        lo, hi = 0, 2**32 - 1
    elif kind == "i32":
        lo, hi = -(2**31), 2**31 - 1
    elif kind == "u64":
        lo, hi = 0, 2**64 - 1
    elif kind == "i64":
        lo, hi = -(2**63), 2**63 - 1
    else:
        raise ConfigError(f"{key}: unknown schema type {kind}")
    if value < lo or value > hi:
        raise ConfigError(f"{key}: value {value} out of range for {kind}")
    return int(value)


def merge_config(manifest: Manifest, quant: Optional[str] = None, catalog: Optional[Mapping[str, Any]] = None,
                 overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Merge defaults, per-quant catalog defaults and user overrides and check the schema."""
    merged: Dict[str, Any] = {}
    for key, value in manifest.defaults.items():
        merged[key] = value
    if quant is not None:
        if catalog is None:
            raise ConfigError(f"no catalog for quant {quant}")
        quants = catalog.get("quants", {})
        if quant not in quants:
            raise ConfigError(f"unknown quant {quant}")
        entry = quants[quant]
        for key, value in entry.get("defaults", {}).items():
            merged[key] = value
    if overrides:
        for key, value in overrides.items():
            merged[key] = value
    for key in list(merged):
        kind = manifest.config_schema.get(key)
        if kind is not None:
            merged[key] = validate_config_value(key, kind, merged[key])
    return merged


# ---- --engine core command builder ------------------------------------------

ENGINE_MODES = {"serve": "--serve", "info": "--info", "plan": "--plan"}
# Sampling defaults live in the manifest for the server request path; the engine takes them on
# single-shot runs or per GEN request, never as --serve flags.
_SAMPLING_KEYS = {"temperature", "top_p", "min_p", "top_k", "seed", "greedy"}

_CONFIG_FLAGS: Dict[str, Tuple[str, str]] = {
    # config key: (sql engine flag, kind)
    "ctx_max": ("--max-context", "pos_int"),
    "max_context": ("--max-context", "pos_int"),
    "ctx": ("--max-context", "pos_int"),
    "kv": ("--kv", "kv"),
    "kv_type": ("--kv", "kv"),
    "kv_k": ("--k", "kv_part"),
    "kv_v": ("--v", "kv_part"),
    "drafting": ("--drafting", "drafting"),
    "spec_min_p": ("--spec-min-p", "unit"),
    "draft_ids": ("--draft-ids", "path"),
    "cpu_threads": ("--cpu-threads", "pos_int"),
    "threads": ("--cpu-threads", "pos_int"),
    "prefill_chunk": ("--prefill-chunk", "pos_int_or_auto"),
    "parallel": ("--parallel", "pos_int"),
    "prompt_cache": ("--prompt-cache", "nonneg_int"),
    "temperature": ("--temperature", "number"),
    "top_p": ("--top-p", "unit"),
    "min_p": ("--min-p", "unit"),
    "top_k": ("--top-k", "nonneg_int"),
    "seed": ("--seed", "nonneg_int"),
    "greedy": ("--greedy", "flag"),
    "repeatable": ("--repeatable", "flag"),
    "backend": ("--backend", "backend"),
    "gpus": ("--gpus", "gpus"),
    "reserve_gb": ("--reserve-gb", "nonneg_number"),
    "ram_gb": ("--ram-gb", "ram_gb"),
    "layer_split": ("--layer-split", "layer_split"),
    "mmproj": ("--mmproj", "path"),
    "ple": ("--ple", "path"),
    "mtp": ("--mtp", "path"),
    "eos": ("--eos", "csv_int"),
    "vram_reserve_mib": ("--vram-reserve-mib", "nonneg_int"),
    "expert_cache": ("--expert-cache", "nonneg_int"),
    "kv_streaming": ("--kv-streaming", "raw"),
    "kv_resident": ("--kv-resident", "raw"),
    "dflash": ("--dflash", "raw"),
    "ablate": ("--ablate", "path"),
    "ablate_default": ("--ablate-default", "onoff"),
    "control_vector": ("--control-vector", "path"),
    "cvec_mode": ("--cvec-mode", "cvec_mode"),
    "cvec_dir": ("--cvec-dir", "path"),
}


_RAM_GB_MAX = 1048576
_RAM_GB_GIB = 1 << 30
_RAM_GB_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")


def parse_ram_gb_bytes(value: Any, key: str = "ram_gb") -> Tuple[str, int]:
    """Validate --ram-gb using the exact same decimal grammar, range [0, 1048576] GiB,
    and round-to-nearest-even byte conversion as C++ maya::policy::parse_ram_gb.

    Returns ``(canonical_decimal_str, exact_bytes)`` or raises ``CommandError``.
    """
    if isinstance(value, bool) or value is None:
        raise CommandError(f"{key}: expected a nonnegative decimal number of GiB in [0, {_RAM_GB_MAX}]")
    if isinstance(value, str):
        if "\x00" in value or "\n" in value or "\r" in value:
            raise CommandError(f"{key}: invalid control character in value")
        raw = value.strip(" \t")
        if not _RAM_GB_RE.fullmatch(raw):
            raise CommandError(
                f"{key}: expected a plain decimal number of GiB in [0, {_RAM_GB_MAX}] (got {value!r})"
            )
    elif isinstance(value, int):
        if value < 0:
            raise CommandError(f"{key}: expected a nonnegative decimal number of GiB in [0, {_RAM_GB_MAX}]")
        raw = str(value)
    elif isinstance(value, float):
        if not math.isfinite(value) or value < 0.0:
            raise CommandError(f"{key}: expected a finite nonnegative decimal number of GiB in [0, {_RAM_GB_MAX}]")
        raw = format(Decimal(str(value)), "f")
        if not _RAM_GB_RE.fullmatch(raw):
            raise CommandError(
                f"{key}: expected a plain decimal number of GiB in [0, {_RAM_GB_MAX}] (got {value!r})"
            )
    else:
        raise CommandError(f"{key}: expected a nonnegative decimal number of GiB in [0, {_RAM_GB_MAX}]")

    # Pure-integer base-10 conversion & ties-to-even byte rounding matching C++ parse_ram_gb
    # exactly without ambient Decimal 28-digit precision truncation.
    if "." in raw:
        int_part, frac_part = raw.split(".", 1)
    else:
        int_part, frac_part = raw, ""
    int_norm = int_part.lstrip("0") or "0"
    frac_norm = frac_part.rstrip("0")

    whole_gib = int(int_norm, 10)
    if whole_gib > _RAM_GB_MAX or (whole_gib == _RAM_GB_MAX and frac_norm != ""):
        raise CommandError(f"{key}: value {raw!r} exceeds valid range [0, {_RAM_GB_MAX}] GiB")

    if not frac_norm:
        exact_bytes = whole_gib * _RAM_GB_GIB
        norm = int_norm
    else:
        scale = 10 ** len(frac_norm)
        numer = int(frac_norm, 10) * _RAM_GB_GIB
        frac_bytes, rem = divmod(numer, scale)
        twice_rem = rem * 2
        if twice_rem > scale or (twice_rem == scale and (frac_bytes & 1) != 0):
            frac_bytes += 1
        if whole_gib == 0 and frac_bytes == 0:
            raise CommandError(
                f"{key}: positive value {raw!r} underflows to 0 bytes (use explicit 0 for SSD-only offload)"
            )
        exact_bytes = whole_gib * _RAM_GB_GIB + frac_bytes
        if exact_bytes > _RAM_GB_MAX * _RAM_GB_GIB:
            raise CommandError(f"{key}: value {raw!r} exceeds maximum {_RAM_GB_MAX} GiB")
        norm = f"{int_norm}.{frac_norm}"
    return norm, exact_bytes


def _no_ctrl(value: str, what: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value or "\n" in value or "\r" in value:
        raise CommandError(f"{what}: invalid text value")
    return value


def _format_config_value(key: str, kind: str, value: Any) -> List[str]:
    if kind == "flag":
        if not isinstance(value, bool):
            raise CommandError(f"{key}: expected bool")
        return []
    if value is None or (isinstance(value, str) and value == ""):
        return []
    if kind == "raw":
        return [_no_ctrl(str(value), key)]
    if kind == "pos_int":
        if not _is_int(value) or value < 1:
            raise CommandError(f"{key}: expected an integer from 1 up")
        return [str(int(value))]
    if kind == "nonneg_int":
        if not _is_int(value) or value < 0:
            raise CommandError(f"{key}: expected a non-negative integer")
        return [str(int(value))]
    if kind == "number":
        if not _is_number(value) or not math.isfinite(float(value)):
            raise CommandError(f"{key}: expected a finite number")
        return [repr(float(value))]
    if kind == "nonneg_number":
        if not _is_number(value) or not math.isfinite(float(value)) or value < 0:
            raise CommandError(f"{key}: expected a finite non-negative number")
        return [str(float(value))]
    if kind == "ram_gb":
        norm, _ = parse_ram_gb_bytes(value, key=key)
        return [norm]
    if kind == "unit":
        if not _is_number(value) or not math.isfinite(float(value)) or value < 0 or value > 1:
            raise CommandError(f"{key}: expected a finite number from 0 to 1")
        return [repr(float(value))]
    if kind == "pos_int_or_auto":
        if value == "auto":
            return ["auto"]
        if not _is_int(value) or value < 1:
            raise CommandError(f"{key}: expected auto or an integer from 1 up")
        return [str(int(value))]
    if kind == "kv":
        if value not in ("f16", "q8"):
            raise CommandError(f"{key}: expected f16 or q8")
        return [str(value)]
    if kind == "kv_part":
        if value not in ("f16", "f32", "q8", "q4_0", "k8v4", "kvarn2", "kvarn3", "kvarn4", "kvarn5", "kvarn6", "kvarn7", "kvarn8"):
            raise CommandError(f"{key}: unsupported KV format {value!r}")
        return [str(value)]
    if kind == "drafting":
        if value not in ("auto", "on", "off", "mtp", "lookup", "mtp+lookup"):
            raise CommandError(f"{key}: expected auto, on, off, mtp, lookup or mtp+lookup")
        return [str(value)]
    if kind == "onoff":
        if value not in ("on", "off"):
            raise CommandError(f"{key}: expected on or off")
        return [str(value)]
    if kind == "backend":
        if value not in ("cpu", "cuda", "hip", "sycl", "cuda+sycl"):
            raise CommandError(f"{key}: expected cpu, cuda, hip, sycl or cuda+sycl")
        return [str(value)]
    if kind == "cvec_mode":
        if value not in ("add", "project"):
            raise CommandError(f"{key}: expected add or project")
        return [str(value)]
    if kind == "gpus":
        if isinstance(value, str):
            parts = [p for p in value.split(",") if p != ""]
        elif isinstance(value, (list, tuple)):
            parts = [str(v) for v in value]
        else:
            raise CommandError(f"{key}: expected a card id list")
        if not parts:
            raise CommandError(f"{key}: expected at least one card id")
        seen = set()
        for part in parts:
            if not (part.isascii() and part.isdigit()):
                raise CommandError(f"{key}: card id must be a non-negative integer")
            if part in seen:
                raise CommandError(f"{key}: card {part} is named twice")
            seen.add(part)
        return [",".join(parts)]
    if kind == "layer_split":
        if value == "auto":
            return ["auto"]
        if isinstance(value, (list, tuple)):
            parts = [str(v) for v in value]
        elif isinstance(value, str):
            parts = value.split(",")
        else:
            raise CommandError(f"{key}: expected auto or layer counts")
        if not parts or any(not (p.isascii() and p.isdigit()) for p in parts):
            raise CommandError(f"{key}: expected auto or comma-separated layer counts")
        return [",".join(parts)]
    if kind == "path":
        return [_no_ctrl(str(value), key)]
    if kind == "csv_int":
        if isinstance(value, (list, tuple)):
            parts = [str(v) for v in value]
        else:
            parts = str(value).split(",")
        if not parts or any(not (p.isascii() and p.isdigit()) for p in parts):
            raise CommandError(f"{key}: expected comma-separated token ids")
        return [",".join(parts)]
    raise CommandError(f"{key}: unsupported flag kind {kind}")


def build_inspect_command(engine_path: str, model_path: str) -> List[str]:
    engine = _no_ctrl(engine_path, "engine path")
    model = _no_ctrl(model_path, "model path")
    return [engine, "--inspect", model, "--json"]


def build_core_command(engine_path: str, model_path: str, *, config: Optional[Mapping[str, Any]] = None,
                       manifest: Optional[Manifest] = None, mode: str = "serve",
                       engine_kind: str = "core", extra_flags: Optional[Sequence[str]] = None) -> List[str]:
    """Build the argv list for ``--engine core`` (Maya-Core).

    ``engine_kind`` must be ``core``; the legacy engines are never selected by
    this module. ``config`` values are validated against the manifest schema
    when a manifest is given, then mapped to the engine's own flags. Every
    element of the returned list is exactly one argv token (no shell parsing).
    """
    if engine_kind != "core":
        raise CommandError(f"--engine {engine_kind}: only --engine core is handled by this builder")
    if mode not in ENGINE_MODES:
        raise CommandError(f"unknown mode {mode}")
    engine = _no_ctrl(engine_path, "engine path")
    model = _no_ctrl(model_path, "model path")
    cmd: List[str] = [engine, ENGINE_MODES[mode], "--model", model]
    if config:
        if manifest is not None and manifest.id == "nemochonk":
            # Enforce NemoChonk's unified f16/q8/f32 KV policy before building launch argv.
            rep = bool(config.get("repeatable", False))
            kv_vals = {}
            for kname in ("kv", "kv_type", "kv_k", "kv_v"):
                if kname in config and config[kname] is not None and config[kname] != "":
                    raw_s = str(config[kname]).strip().lower()
                    if raw_s == "auto":
                        kv_vals[kname] = "f32" if rep else "f16"
                    elif raw_s in ("f16", "fp16"):
                        kv_vals[kname] = "f16"
                    elif raw_s in ("q8", "q8_0", "int8", "i8"):
                        kv_vals[kname] = "q8"
                    elif raw_s in ("f32", "fp32"):
                        kv_vals[kname] = "f32"
                    else:
                        raise CommandError(
                            f"module nemochonk: unsupported {kname} format {config[kname]!r} "
                            "(NemoChonk kernels support f16, q8, and f32)"
                        )
            if "kv" in kv_vals and "kv_type" in kv_vals and kv_vals["kv"] != kv_vals["kv_type"]:
                raise CommandError(f"module nemochonk: conflicting kv ({kv_vals['kv']!r}) and kv_type ({kv_vals['kv_type']!r})")
            base_kv = kv_vals.get("kv") or kv_vals.get("kv_type") or ("f32" if rep else "f16")
            eff_k = kv_vals.get("kv_k", base_kv)
            eff_v = kv_vals.get("kv_v", base_kv)
            if eff_k != eff_v:
                raise CommandError(
                    f"module nemochonk: asymmetric KV types (K={eff_k!r}, V={eff_v!r}) "
                    "are not supported (supported formats: f16, q8, f32)"
                )
        for key in sorted(config):
            value = config[key]
            if manifest is not None and key in manifest.config_schema:
                value = validate_config_value(key, manifest.config_schema[key], value)
            if key not in _CONFIG_FLAGS:
                raise CommandError(f"unknown configuration key {key}")
            flag, kind = _CONFIG_FLAGS[key]
            if key in _SAMPLING_KEYS:
                _format_config_value(key, kind, value)
                continue
            if kind == "flag":
                if not isinstance(value, bool):
                    raise CommandError(f"{key}: expected bool")
                if value:
                    cmd.append(flag)
                continue
            if manifest is not None and manifest.id == "nemochonk" and kind in ("kv", "kv_part"):
                if value is None or (isinstance(value, str) and value == ""):
                    continue
                sv = str(value).strip().lower()
                if sv == "auto":
                    sv = "f32" if bool(config.get("repeatable", False)) else "f16"
                elif sv == "fp16":
                    sv = "f16"
                elif sv == "fp32":
                    sv = "f32"
                cmd.append(flag)
                cmd.append(sv)
                continue
            rendered = _format_config_value(key, kind, value)
            if rendered:
                cmd.append(flag)
                cmd.extend(rendered)
    if extra_flags:
        for token in extra_flags:
            if not isinstance(token, str) or not token or any(ch.isspace() or ch == "\x00" for ch in token):
                raise CommandError(f"invalid extra flag token {token!r}")
            if not token.startswith("-"):
                raise CommandError(f"extra flag must start with '-': {token!r}")
        cmd.extend(extra_flags)
    return cmd



# ---- --engine core routing, --inspect probe and preflight diagnostics ---------

@dataclass(frozen=True)
class PackProbe:
    """What ``maya-core --packs`` reports: available backend vendors and their devices."""

    available: Tuple[str, ...] = ("cpu",)
    pack_ids: Tuple[str, ...] = ()
    devices: Dict[str, Tuple[str, ...]] = field(default_factory=dict)
    warnings: Tuple[str, ...] = ()
    raw: str = ""

    def supports(self, backend: str) -> bool:
        backend = normalize_backend(backend) or ""
        if backend == "cpu":
            return True
        parts = [p for p in backend.split("+") if p]
        return bool(parts) and all(p in self.available for p in parts)


@dataclass(frozen=True)
class CoreDiagnostic:
    """One plain-English routing or capability diagnostic."""

    level: str          # "error" or "warning"
    code: str
    message: str

    def as_dict(self) -> Dict[str, str]:
        return {"level": self.level, "code": self.code, "message": self.message}


@dataclass
class CorePreflight:
    """The result of checking a manifest against a backend, pack probe and request."""

    manifest: Manifest
    backend: str
    diagnostics: List[CoreDiagnostic] = field(default_factory=list)

    @property
    def errors(self) -> List[CoreDiagnostic]:
        return [d for d in self.diagnostics if d.level == "error"]

    @property
    def warnings(self) -> List[CoreDiagnostic]:
        return [d for d in self.diagnostics if d.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> None:
        if self.errors:
            raise CoreRouteError("; ".join(d.message for d in self.errors))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module": self.manifest.id,
            "backend": self.backend,
            "ok": self.ok,
            "diagnostics": [d.as_dict() for d in self.diagnostics],
        }


def normalize_backend(value: Optional[str]) -> Optional[str]:
    """Canonical backend name; legacy ``intel`` names the SYCL backend."""
    if value is None:
        return None
    key = str(value).strip().lower()
    if not key:
        return None
    aliases = {"intel": "sycl", "amd": "hip", "rocm": "hip", "nvidia": "cuda", "gpu": "cuda"}
    if "+" in key:
        parts = [aliases.get(p.strip(), p.strip()) for p in key.split("+") if p.strip()]
        return "+".join(parts) if parts else None
    return aliases.get(key, key)


def default_models_dir() -> Path:
    env = os.environ.get("MAYA_CORE_MODELS")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "models"


def default_data_dir() -> Path:
    env = os.environ.get("MAYA_CORE_DATA") or os.environ.get("MAYA_DATA")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def load_default_registry(*, models_dir: Optional[Path | str] = None,
                          data_dir: Optional[Path | str] = None,
                          staged_dir: Optional[Path | str] = None) -> Registry:
    """Load the in-tree ``models/`` manifests plus installed or staged modules."""
    staged = staged_dir if staged_dir is not None else os.environ.get("MAYA_CORE_STAGED")
    return load_registry(default_models_dir() if models_dir is None else models_dir,
                         default_data_dir() if data_dir is None else data_dir,
                         staged)


def module_id_for_family(family: Optional[str]) -> str:
    """Map a model family name (legacy or registered id) to its Maya-Core module id."""
    if family is None or not str(family).strip():
        raise CoreRouteError("no model family named; supported families: " + ", ".join(CORE_MODULE_IDS))
    raw = str(family).strip().lower()
    key = raw.replace("-", "_")
    for candidate in (raw, key, key.replace(".", "_")):
        if candidate in FAMILY_MODULE_IDS:
            return FAMILY_MODULE_IDS[candidate]
    raise CoreRouteError(
        f"model family {family!r} is not a registered Maya-Core module; "
        f"supported families: {', '.join(CORE_MODULE_IDS)}"
    )


def route_module(registry: Registry, *, module_id: Optional[str] = None,
                 family: Optional[str] = None, fmt: Optional[str] = None,
                 architecture: Optional[str] = None,
                 metadata: Optional[Mapping[str, Any]] = None) -> Manifest:
    """Select a manifest by explicit module id, header report or model family."""
    manifest: Optional[Manifest] = None
    if module_id:
        mid = module_id
        if mid not in registry.manifests:
            try:
                mid = module_id_for_family(mid)
            except CoreRouteError:
                pass
        manifest = registry.get(mid)
    elif fmt and architecture:
        manifest = registry.select(fmt, architecture, metadata)
    elif family:
        manifest = registry.get(module_id_for_family(family))
    else:
        raise CoreRouteError(
            "no model information to select a Maya-Core module: give a module id, a model family, "
            "or an --inspect header report"
        )
    ok, reason = registry.abi_check(manifest.id)
    if not ok:
        raise CoreRouteError(reason)
    return manifest


def _run_subprocess(argv: Sequence[str], *, runner: Any = None,
                    timeout: float = 30.0) -> Tuple[int, str, str]:
    if runner is not None:
        try:
            try:
                result = runner(list(argv), timeout=timeout)
            except TypeError:
                result = runner(list(argv))
        except Exception as exc:  # noqa: BLE001 - caller turns this into a diagnostic
            raise CoreRouteError(f"cannot run {argv[0]}: {exc}") from exc
        if hasattr(result, "returncode"):
            rc = int(result.returncode)
            out = getattr(result, "stdout", "") or ""
            err = getattr(result, "stderr", "") or ""
        elif isinstance(result, tuple) and len(result) == 3:
            rc = int(result[0])
            out = result[1] or ""
            err = result[2] or ""
        else:
            raise CoreRouteError(f"cannot read the result of {argv[0]}")
        if isinstance(out, (bytes, bytearray)):
            out = out.decode("utf-8", "replace")
        if isinstance(err, (bytes, bytearray)):
            err = err.decode("utf-8", "replace")
        return rc, str(out), str(err)
    try:
        r = subprocess.run(list(argv), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CoreRouteError(f"cannot run {argv[0]}: {exc}") from exc
    out, err = r.stdout or "", r.stderr or ""
    if isinstance(out, (bytes, bytearray)):
        out = out.decode("utf-8", "replace")
    if isinstance(err, (bytes, bytearray)):
        err = err.decode("utf-8", "replace")
    return int(r.returncode), str(out), str(err)


def run_inspect(engine_path: str, model_path: str, *, runner: Any = None,
                timeout: float = 60.0) -> InspectReport:
    """Run ``maya-core --inspect PATH --json`` and parse its header report."""
    cmd = build_inspect_command(engine_path, model_path)
    try:
        rc, out, err = _run_subprocess(cmd, runner=runner, timeout=timeout)
    except CoreRouteError as exc:
        raise InspectError(str(exc)) from exc
    if rc != 0:
        lines = [x.strip() for x in (err or out).splitlines() if x.strip()]
        reason = lines[-1] if lines else "no diagnostic output"
        raise InspectError(f"maya-core --inspect failed (exit {rc}): {reason}")
    if not out.strip():
        raise InspectError("maya-core --inspect printed no JSON")
    return parse_inspect_json(out)


def inspect_and_select(registry: Registry, engine_path: str, model_path: str, *,
                       runner: Any = None, timeout: float = 60.0) -> Tuple[InspectReport, Manifest]:
    """Probe a model file/folder and resolve its registered module manifest."""
    report = run_inspect(engine_path, model_path, runner=runner, timeout=timeout)
    manifest = route_module(registry, fmt=report.format, architecture=report.architecture,
                            metadata=report.metadata or None)
    return report, manifest


def _pack_vendor(pack_id: str) -> Optional[str]:
    key = pack_id.strip().lower()
    if key.startswith("cuda"):
        return "cuda"
    if key.startswith("hip"):
        return "hip"
    if key == "sycl":
        return "sycl"
    return None


def parse_packs_output(text: str, *, stderr: str = "", returncode: int = 0) -> PackProbe:
    """Parse ``maya-core --packs`` (or ``--backends``) output."""
    available: List[str] = ["cpu"]
    pack_ids: List[str] = []
    devices: Dict[str, List[str]] = {}
    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if not stripped:
            continue
        if line[0].isspace():
            token = stripped.split()[0]
            if ":" in token:
                vendor = token.split(":", 1)[0]
                if vendor in ("cuda", "hip", "sycl"):
                    devices.setdefault(vendor, []).append(stripped)
            continue
        first = stripped.split()[0]
        if first == "cpu":
            for word in stripped.split()[1:]:
                if word in ("cpu", "cuda", "hip", "sycl") and word not in available:
                    available.append(word)
            continue
        vendor = _pack_vendor(first)
        if vendor:
            if vendor not in available:
                available.append(vendor)
            pack_ids.append(first)
            continue
        for word in stripped.split():
            if word in ("cpu", "cuda", "hip", "sycl") and word not in available:
                available.append(word)
    warnings: List[str] = []
    for line in (stderr or "").splitlines():
        s = line.strip()
        if s:
            warnings.append(s)
    if returncode != 0 and not warnings:
        warnings.append(f"maya-core --packs exited with status {returncode}")
    return PackProbe(
        available=tuple(available),
        pack_ids=tuple(pack_ids),
        devices={k: tuple(v) for k, v in devices.items()},
        warnings=tuple(warnings),
        raw=text,
    )


def run_pack_probe(engine_path: str, *, runner: Any = None,
                   timeout: float = 30.0) -> PackProbe:
    """Ask the engine which backend packs and devices it reports."""
    cmd = [_no_ctrl(engine_path, "engine path"), "--packs"]
    try:
        rc, out, err = _run_subprocess(cmd, runner=runner, timeout=timeout)
    except CoreRouteError as exc:
        raise PackError(str(exc)) from exc
    probe = parse_packs_output(out, stderr=err, returncode=rc)
    if rc != 0 and not out.strip():
        reason = "; ".join(probe.warnings) or "no output"
        raise PackError(f"maya-core --packs failed (exit {rc}): {reason}")
    return probe


def diagnose_capabilities(manifest: Manifest, requested: Optional[Mapping[str, Any]]) -> List[CoreDiagnostic]:
    """Check requested model capabilities against a module manifest."""
    out: List[CoreDiagnostic] = []
    if not requested:
        return out
    caps = manifest.capabilities or {}
    if requested.get("vision") and caps.get("vision") is not True:
        out.append(CoreDiagnostic(
            "error", "capability-vision",
            f"module {manifest.id} does not provide vision, but pictures were requested"))
    if requested.get("parallel") and caps.get("parallel") is not True:
        out.append(CoreDiagnostic(
            "error", "capability-parallel",
            f"module {manifest.id} does not support --parallel"))
    if requested.get("mtp") and caps.get("mtp") is not True:
        out.append(CoreDiagnostic(
            "error", "capability-mtp",
            f"module {manifest.id} does not provide an MTP drafter"))
    wanted = requested.get("drafter")
    if wanted:
        actual = caps.get("drafter")
        have = str(actual).lower() if actual else "none"
        if have != str(wanted).lower():
            out.append(CoreDiagnostic(
                "error", "capability-drafter",
                f"module {manifest.id} provides drafter {actual if actual else 'none'}, not {wanted}"))
    return out


def diagnose_backend(manifest: Manifest, backend: Optional[str],
                     packs: Optional[PackProbe] = None) -> List[CoreDiagnostic]:
    """Check a requested backend and, when probed, its pack and device support."""
    backend = normalize_backend(backend) or "cpu"
    out: List[CoreDiagnostic] = []
    hw = manifest.hardware or {}
    raw_supported = hw.get("backends") if isinstance(hw, dict) else None
    supported: List[str] = []
    for b in (raw_supported or ALLOWED_BACKENDS):
        nb = normalize_backend(b)
        if nb and nb not in supported:
            supported.append(nb)
    parts = [p for p in backend.split("+") if p]
    bad = [p for p in parts if p not in supported]
    if bad or not parts:
        out.append(CoreDiagnostic(
            "error", "backend-unsupported",
            f"module {manifest.id} does not support backend {backend} "
            f"(supported backends: {', '.join(supported)})"))
        return out
    if packs is not None:
        for part in parts:
            if part == "cpu":
                continue
            if part not in packs.available:
                avail = ", ".join(packs.available) if packs.available else "none"
                out.append(CoreDiagnostic(
                    "error", "pack-missing",
                    f"module {manifest.id} needs the {part} backend pack, but the engine reports only: "
                    f"{avail}; install a matching maya-backend-{part}* pack or use --backend cpu"))
                continue
            devs = list(packs.devices.get(part, ()))
            if not devs:
                out.append(CoreDiagnostic(
                    "error", "pack-no-devices",
                    f"module {manifest.id}: the {part} backend pack reports no devices "
                    f"(maya-core --packs)"))
                continue
            if part == "cuda":
                min_cc = hw.get("min_cuda_cc") if isinstance(hw, dict) else None
                if _is_int(min_cc) and devs:
                    ccs = []
                    for dev in devs:
                        m = re.search(r"\bsm_(\d+)", dev)
                        if m:
                            ccs.append(int(m.group(1)))
                    if ccs and max(ccs) < int(min_cc):
                        arches = ", ".join(sorted(set(devs)))
                        out.append(CoreDiagnostic(
                            "error", "hardware-too-old",
                            f"module {manifest.id} on cuda needs compute capability {min_cc} or newer; "
                            f"pack devices report {arches}"))
    return out


def preflight(manifest: Manifest, *, backend: Optional[str] = "cpu",
              packs: Optional[PackProbe] = None,
              requested: Optional[Mapping[str, Any]] = None) -> CorePreflight:
    """Run backend, pack and capability diagnostics for one request."""
    backend = normalize_backend(backend) or "cpu"
    diags = diagnose_backend(manifest, backend, packs)
    diags.extend(diagnose_capabilities(manifest, requested))
    if packs is not None:
        for warning in packs.warnings:
            diags.append(CoreDiagnostic(
                "warning", "pack-warning",
                f"module {manifest.id}: {warning}"))
    return CorePreflight(manifest=manifest, backend=backend, diagnostics=diags)

def _parse_kv_pairs(pairs: Optional[Sequence[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"expected key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        if not key:
            raise ValueError(f"empty key in {pair!r}")
        out[key] = value
    return out


def _coerce_cli_value(key: str, raw: str, manifest: Optional[Manifest]) -> Any:
    schema_kind = manifest.config_schema.get(key) if manifest is not None else None
    flag_kind = _CONFIG_FLAGS.get(key, (None, None))[1]
    if schema_kind in ("u32", "i32", "i64", "u64") or flag_kind in ("pos_int", "nonneg_int", "pos_int_or_auto"):
        if flag_kind == "pos_int_or_auto" and raw == "auto":
            return raw
        try:
            return int(raw, 10)
        except ValueError as exc:
            raise CommandError(f"{key}: expected an integer") from exc
    if flag_kind == "ram_gb":
        norm, _ = parse_ram_gb_bytes(raw, key=key)
        return norm
    if schema_kind == "f32" or flag_kind in ("number", "nonneg_number", "unit"):
        try:
            return float(raw)
        except ValueError as exc:
            raise CommandError(f"{key}: expected a number") from exc
    if schema_kind == "bool" or flag_kind == "flag":
        if raw not in ("true", "false"):
            raise CommandError(f"{key}: expected true or false")
        return raw == "true"
    return raw


def _cmd_list(args: argparse.Namespace) -> int:
    models = Path(args.models) if args.models else Path(__file__).resolve().parents[2] / "models"
    registry = load_registry(models, args.data)
    for manifest in sorted(registry.manifests.values(), key=lambda m: m.id):
        caps = ",".join(f"{k}={v}" for k, v in sorted(manifest.capabilities.items()))
        print(f"{manifest.id}\t{manifest.display_name}\t{','.join(manifest.gguf_architectures)}\t{caps}")
    for warning in registry.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


def _cmd_select(args: argparse.Namespace) -> int:
    models = Path(args.models) if args.models else Path(__file__).resolve().parents[2] / "models"
    registry = load_registry(models, args.data)
    metadata = _parse_kv_pairs(args.meta)
    manifest = registry.select(args.format, args.architecture, metadata or None)
    print(json.dumps({"id": manifest.id, "display_name": manifest.display_name,
                      "module_abi": {"major": manifest.abi.major, "minor": manifest.abi.minor}},
                     indent=2))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    if args.inspect_json == "-":
        payload = sys.stdin.read()
    else:
        try:
            payload = Path(args.inspect_json).read_text(encoding="utf-8")
        except OSError as exc:
            raise InspectError(f"cannot read {args.inspect_json}: {exc}") from exc
    report = parse_inspect_json(payload)
    models = Path(args.models) if args.models else Path(__file__).resolve().parents[2] / "models"
    registry = load_registry(models, args.data)
    out: Dict[str, Any] = {
        "format": report.format,
        "architecture": report.architecture,
        "name": report.name,
        "quant_label": report.quant_label,
        "template_present": report.template_present,
        "files": [f.path for f in report.files],
    }
    try:
        manifest = registry.select(report.format, report.architecture, report.metadata or None)
        out["module"] = {"id": manifest.id, "installed": manifest.installed}
        print(json.dumps(out, indent=2))
        return 0
    except RegistryError as exc:
        out["module"] = None
        out["reason"] = str(exc)
        print(json.dumps(out, indent=2))
        return 2


def _cmd_command(args: argparse.Namespace) -> int:
    models = Path(args.models) if args.models else Path(__file__).resolve().parents[2] / "models"
    registry = load_registry(models, args.data)
    manifest = registry.get(args.module) if args.module else None
    config: Dict[str, Any] = {}
    for key, raw in _parse_kv_pairs(args.config).items():
        config[key] = _coerce_cli_value(key, raw, manifest)
    cmd = build_core_command(args.engine, args.model, config=config, manifest=manifest, mode=args.mode,
                             engine_kind=args.engine_kind)
    print(json.dumps(cmd))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Maya-Core manifest registry and --engine core helper")
    parser.add_argument("--models", help="models directory (default: repository models/)")
    parser.add_argument("--data", help="data directory holding modules/<id>/<version>/")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list known manifests")
    sel = sub.add_parser("select", help="select a module for a format and architecture")
    sel.add_argument("format")
    sel.add_argument("architecture")
    sel.add_argument("--meta", action="append", default=[])
    ins = sub.add_parser("inspect", help="parse a maya-core --inspect --json report")
    ins.add_argument("inspect_json")
    cmd = sub.add_parser("command", help="build an --engine core command")
    cmd.add_argument("engine")
    cmd.add_argument("model")
    cmd.add_argument("--module")
    cmd.add_argument("--mode", default="serve")
    cmd.add_argument("--engine-kind", default="core")
    cmd.add_argument("--config", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return _cmd_list(args)
        if args.command == "select":
            return _cmd_select(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "command":
            return _cmd_command(args)
        parser.error("unknown command")
    except CoreRegistryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
