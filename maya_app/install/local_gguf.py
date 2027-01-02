# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/gguf-quant-blocks.md
"""Read-only discovery of user-supplied GGUF weights and named splits."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from .. import registry
from ._hf_catalog import CATALOG
from .catalog import resolve_catalog_model

GGUF_SUFFIXES = (".gguf", ".gguf_file")


def is_gguf(path: Path) -> bool:
    return path.suffix.lower() in GGUF_SUFFIXES and path.is_file()


def companion_kind(name: str) -> str | None:
    name = name.lower()
    if "mmproj" in name or name.endswith("-vocab.gguf") or name in ("vision.bin", "vision.json"):
        return "mmproj"
    if ("drafter" in name or name.startswith(("dfly2", "dflash", "dspark", "mtp-"))
            or "-dflash2-" in name or ".dfly2." in name):
        return "drafter"
    if name.endswith("-engram-scales.bf16"):
        return "engram_scales"
    return None


def selected_files(path: Path) -> tuple[Path, set[str] | None]:
    """Keep link names for split grouping, even for links to extensionless cache blobs."""
    from .manager import ModelImportError, resolve_model_shard_group

    path = path.expanduser()
    if path.is_dir():
        return path.resolve(), None
    if not is_gguf(path) or companion_kind(path.name):
        raise ModelImportError(f"Select a GGUF weight file or a model folder: {path}")
    root = path.parent.resolve()
    group = resolve_model_shard_group(root / path.name, strict=True)
    if group is None:
        return root, {path.name}
    if not group["complete"]:
        raise ModelImportError(f"incomplete GGUF shard set for {path.name}: expected {group['total']} parts")
    return root, {p.name for p in group["files"]}


# GGUF general.file_type values used by the active catalog. Mixed quants often
# share a file type, so prefer explicit metadata and exact release filenames.
_FILE_TYPE = {7: "Q8_0", 19: "IQ2_XXS", 22: "IQ1_S", 24: "IQ3_S", 27: "IQ2_M", 28: "IQ4_XS"}
_QUANT_TYPES = {
    "nemochonk": {"IQ2_XXS": "Maya-XS", "IQ2_M": "Maya-S", "IQ3_S": "Maya-M", "MXFP4": "Maya-L"},
    "qwen4moe": {"Q8_0": "Q8_0", "IQ4_XS": "UD-IQ4_XS"},
    "ik2": {"NVFP4": "Maya-L"},
    "glm53": {"IQ2_XXS": "Maya-S", "IQ2_S": "Maya-M"},
    "ds4": {"IQ1_S": "Maya-XS"},
    "hy4": {"IQ2_S": "Maya-S", "IQ3_XXS": "Maya-M"},
}


def detect_quant(path: Path, family: str, metadata: Mapping[str, Any] | None = None) -> str | None:
    """Return a supported quant when identified, leaving custom quants unlabelled."""
    meta = metadata if metadata is not None else registry.inspect_gguf_header_metadata(path) or {}
    entry = resolve_catalog_model(family)
    kinds = _QUANT_TYPES.get(family, {})
    for key in ("general.quantization", "general.quantization_type", "general.quant", "general.name"):
        label = str(meta.get(key, "")).upper()
        for q in entry.quants:
            if re.search(r"(?<![A-Z0-9])" + re.escape(q.quant_id.upper()) + r"(?![A-Z0-9])", label):
                return q.quant_id
        for kind, quant in kinds.items():
            if re.search(r"(?<![A-Z0-9])" + kind + r"(?![A-Z0-9])", label):
                return quant
    names = {path.name.lower()}
    if path.is_symlink():
        names.add(path.resolve().name.lower())
    if family == "glm53" and any(
        re.search(r"(?:^|-)maya-s24-iq2_xxs_s(?:-\d{5}-of-\d{5})?\.gguf(?:_file)?$", name)
        for name in names
    ):
        return "Maya-S"
    for quant, files in CATALOG[family].items():
        if quant != "common" and any(f.role == "weight" and f.filename.lower() in names for f in files):
            return quant
    file_type = meta.get("general.file_type")
    if isinstance(file_type, int):
        return kinds.get(_FILE_TYPE.get(file_type, ""))
    return kinds.get(str(file_type).upper())
