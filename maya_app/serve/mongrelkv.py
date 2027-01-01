# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/mongrelkv.md
# Project Maya - MongrelKV server integration
#
# Self-contained Python 3.10+ zero-dequant MongrelKV wire/manifest verifier (MKKV v1/v2 incl.
# scope_id=8 generic_global & scope_id=9 generic_mla, MHSP v1/v2, CHSP v1/v2) enforcing
# fail-closed confinement, provenance, HMAC-SHA256, multi-tenant prefix-cache isolation,
# F5 byte/entry bounded page caching, and architecture gating for maya_app/serve/http_server.py.

from __future__ import annotations

import base64
from collections import OrderedDict
from enum import IntEnum
import hashlib
import hmac
import json
import os
import re
import stat
import struct
import threading
import urllib.parse
import weakref
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:
    _np = None

MAX_PAGE_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_HMAC_KEY_FILE_BYTES = 4096
DEFAULT_STORE_BYTES = 512 * 1024 * 1024
DEFAULT_STORE_ENTRIES = 128

_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX8_RE = re.compile(r"^(?:0x)?[0-9a-fA-F]{1,8}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")
_MKKV_HEADER_STRUCT = struct.Struct("<4sHBBHHIHH")
_MKKV_V1_DESC_STRUCT = struct.Struct("<HHBBIIII")
_MKKV_V2_DESC_STRUCT = struct.Struct("<HHBBBBIIII")
_MANIFEST_ALLOWED_KEYS = frozenset({
    "memory_id",
    "revision_id",
    "parent_id",
    "lineage_id",
    "principal_scope",
    "policy_generation",
    "transaction_generation",
    "valid_from_ts",
    "valid_to_ts",
    "content_hash",
    "source_byte_ranges",
    "tokenizer_fingerprint",
    "token_ids",
    "byte_token_map",
    "embedder_fingerprint",
    "representation_kind",
    "model_fingerprint",
    "adapter_fingerprint",
    "layer_set",
    "shape",
    "dtype",
    "quantization",
    "position_contract",
    "payload_reference",
    "checksum",
    "manifest_hmac_hex",
    "manifest_schema",
    "ordered_revisions",
    "prefix_token_sha256",
    "n_pos",
    "tmax",
    "enable_thinking",
    "separator",
    "family",
    "question_sha256",
    "system_prompt_sha256",
    "chunk_spans",
    "rank0_chunk_id",
    "chunk_layout_unknown",
    "constituent_memory_ids",
    "captured_token_origin",
    "base_fingerprint",
})
_BASE_FP_ALLOWED_KEYS = frozenset({
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
})
_ORDERED_REV_ALLOWED_KEYS = frozenset({
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
})
_CHUNK_SPAN_ALLOWED_KEYS = frozenset({"id", "start", "end"})
_OFF_EFFORT_VALUES = frozenset({"", "none", "off", "disabled"})
_THINKING_BUDGET_KEYS = (
    "thinking_budget",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "thinking_token_budget",
    "thinking_budget_tokens",
    "max_thinking_tokens",
    "reasoning_max_tokens",
    "budget_tokens",
)
_MEDIA_PART_TYPES = frozenset({
    "image",
    "image_url",
    "input_image",
    "video",
    "video_url",
    "input_video",
    "audio",
    "input_audio",
})
_MONGRELKV_REQ_KEYS = (
    "mongrel_kv_page_path",
    "mongrel_kv_page",
    "mongrel_kv_page_handle",
    "mongrelkv_page_handle",
    "mongrel_kv_v2_b64",
    "mongrelkv_v2_b64",
    "mongrel_kv_pos_offset",
    "mongrel_kv_tenant",
    "mongrel_kv_crc32",
    "mongrel_kv_sha256",
)


_MKKV_MAGIC = b"MKKV"
_MHSP_MAGIC = b"MHSP"
_CHSP_MAGIC = b"CHSP"
_MKKV_VERSION_V1 = 1
_MKKV_VERSION_V2 = 2
_MKKV_QUANT_MIXED_V2 = 0xFF
_MKKV_MAX_HEAD_DIM = 65535
_MKKV_MAX_DECODED_BYTES = 256 * 1024 * 1024
_MKKV_MAX_GENERIC_LAYERS = 64
_BOLT_KV_HEADS = 2
_BOLT_LOCAL_HEAD_DIM = 256
_BOLT_GLOBAL_HEAD_DIM = 512
_GLOBAL_LAYERS = frozenset({5, 11, 17, 23, 29, 35, 41})
_SCOPE_ID_GENERIC_GLOBAL = 8
_SCOPE_ID_GENERIC_MLA = 9
_WIRE_ID_TO_SCOPE: dict[int, str] = {
    0: "full_0_23",
    1: "top_17_23",
    2: "donor_22_23",
    3: "donor_23_only",
    4: "fa_5_11_17_23",
    5: "fa_plus_22",
    6: "fa_plus_top17",
    7: "top_11_23",
    8: "generic_global",
    9: "generic_mla",
}
_SCOPE_LAYERS: dict[str, tuple[int, ...]] = {
    "full_0_23": tuple(range(24)),
    "top_17_23": (17, 18, 19, 20, 21, 22, 23),
    "donor_22_23": (22, 23),
    "donor_23_only": (23,),
    "fa_5_11_17_23": (5, 11, 17, 23),
    "fa_plus_22": (5, 11, 17, 22, 23),
    "fa_plus_top17": (5, 11, 17, 18, 19, 20, 21, 22, 23),
    "top_11_23": tuple(range(11, 24)),
}
_HYBRID_ENVELOPE_STRUCT = struct.Struct("<4sHHIIII32s32s32s32s")
_HYBRID_FLAG_ENABLE_THINKING = 0x0001
_HYBRID_FLAG_RECURRENT_QUANT_MASK = 0x000E
_HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
_HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004
_MHSP_HEADER_STRUCT = struct.Struct("<18IBBBB")
_MHSP_LAYER_ROW_STRUCT = struct.Struct("<HBBIII")
_MHSP_INDEXER_RING_ENTRIES = 64
_MHSP_MAX_PLE_NGRAM = 64
_MHSP_PRESENCE_KV = 0b0001
_MHSP_PRESENCE_INDEXER = 0b0010
_MHSP_PRESENCE_GDN = 0b0100
_MHSP_PRESENCE_CONV = 0b1000
_MHSP_LAYER_TYPE_GDN = 1
_MHSP_LAYER_TYPE_QSA = 2
_MHSP_LAYER_TYPE_MTP = 3
_CHSP_FIXED_HEADER_STRUCT = struct.Struct("<13IBBHH")
_CHSP_MAX_LAYERS = 65536


class _KvQuantKind(IntEnum):
    BF16 = 0
    INT8_G32 = 1
    INT4_G32 = 2

    @property
    def group_size(self) -> int:
        return 0 if self == _KvQuantKind.BF16 else 32

    @property
    def label(self) -> str:
        if self == _KvQuantKind.BF16:
            return "bf16"
        if self == _KvQuantKind.INT8_G32:
            return "int8_g32"
        return "int4_g32"

    @classmethod
    def from_v1_u8(cls, value: int) -> "_KvQuantKind":
        if value == 0:
            return cls.BF16
        if value == 1:
            return cls.INT8_G32
        if value == 2:
            return cls.INT4_G32
        raise MongrelKVRequestError(f"Unknown MKKV v1 quant_id {value}", code="invalid_request")

    @classmethod
    def from_v2_u8(cls, value: int) -> "_KvQuantKind":
        if value == 1:
            return cls.BF16
        if value == 2:
            return cls.INT8_G32
        if value == 3:
            return cls.INT4_G32
        raise MongrelKVRequestError(
            f"Invalid MKKV v2 layer_quant_id {value} (expected 1=bf16, 2=int8_g32, 3=int4_g32)",
            code="invalid_request",
        )


class _HybridRecurrentQuant(IntEnum):
    FP32 = 0
    INT8_G32 = 1
    BF16 = 2

    def encoded_byte_len(self, n_elements: int, what: str) -> int:
        if n_elements < 0:
            raise MongrelKVRequestError(f"{what} negative element count {n_elements}", code="invalid_request")
        if self == _HybridRecurrentQuant.FP32:
            return _checked_hybrid_bytes((n_elements, 4), what)
        if self == _HybridRecurrentQuant.BF16:
            return _checked_hybrid_bytes((n_elements, 2), what)
        n_groups = (n_elements + 31) // 32
        total = n_groups * 2 + n_elements
        if total > MAX_PAGE_BYTES:
            raise MongrelKVRequestError(f"{what} byte size {total} exceeds {MAX_PAGE_BYTES}", code="invalid_request")
        return total


_MANIFEST_REQUIRED_FIELDS: tuple[tuple[str, Any], ...] = (
    ("memory_id", 0),
    ("revision_id", 0),
    ("parent_id", None),
    ("lineage_id", 0),
    ("principal_scope", [0, 0]),
    ("policy_generation", 0),
    ("transaction_generation", 0),
    ("valid_from_ts", 0),
    ("valid_to_ts", 0),
    ("content_hash", ""),
    ("source_byte_ranges", []),
    ("tokenizer_fingerprint", ""),
    ("token_ids", []),
    ("byte_token_map", []),
    ("embedder_fingerprint", ""),
    ("representation_kind", ""),
    ("model_fingerprint", ""),
    ("adapter_fingerprint", None),
    ("layer_set", []),
    ("shape", []),
    ("dtype", ""),
    ("quantization", ""),
    ("position_contract", ""),
    ("payload_reference", ""),
    ("checksum", ""),
)
_MANIFEST_OPTIONAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("manifest_schema", "opt"),
    ("ordered_revisions", "ordered_revisions"),
    ("prefix_token_sha256", "opt"),
    ("n_pos", "opt"),
    ("tmax", "opt"),
    ("enable_thinking", "opt"),
    ("separator", "opt"),
    ("family", "opt"),
    ("question_sha256", "opt"),
    ("system_prompt_sha256", "opt"),
    ("chunk_spans", "chunk_spans"),
    ("rank0_chunk_id", "opt"),
    ("chunk_layout_unknown", "bool_true"),
    ("constituent_memory_ids", "nonempty_list"),
    ("captured_token_origin", "opt"),
    ("base_fingerprint", "base_fingerprint"),
)
_BASE_FP_KEYS: tuple[str, ...] = (
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
)
_ORDERED_REV_KEYS: tuple[str, ...] = (
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
)
_CHUNK_SPAN_KEYS: tuple[str, ...] = ("id", "start", "end")


def _checked_hybrid_bytes(factors: Sequence[int], what: str) -> int:
    total = 1
    for f in factors:
        if f < 0:
            raise MongrelKVRequestError(f"{what} negative factor {f}", code="invalid_request")
        total *= int(f)
        if total > MAX_PAGE_BYTES:
            raise MongrelKVRequestError(f"{what} byte size {total} exceeds {MAX_PAGE_BYTES}", code="invalid_request")
    return total


def _check_int_bounds(val: Any, lo: int, hi: int, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise MongrelKVRequestError(f"Manifest field {label} must be integer in [{lo}, {hi}]", code="security_violation")
    return val


def canonical_manifest_signing_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Serialize closed-schema MemoryPageManifest matching Mindfall Rust `serde_json::to_vec` byte-for-byte."""
    _validate_closed_manifest(manifest)
    missing = [name for name, _ in _MANIFEST_REQUIRED_FIELDS if name not in manifest]
    if missing:
        raise MongrelKVRequestError(f"Manifest missing required field(s): {missing}", code="security_violation")
    _check_int_bounds(manifest["memory_id"], -(1 << 63), (1 << 63) - 1, "memory_id")
    _check_int_bounds(manifest["revision_id"], -(1 << 63), (1 << 63) - 1, "revision_id")
    if manifest["parent_id"] is not None:
        _check_int_bounds(manifest["parent_id"], -(1 << 63), (1 << 63) - 1, "parent_id")
    _check_int_bounds(manifest["lineage_id"], -(1 << 63), (1 << 63) - 1, "lineage_id")
    ps = manifest["principal_scope"]
    if not isinstance(ps, (list, tuple)) or len(ps) != 2:
        raise MongrelKVRequestError("Manifest principal_scope must be [i64, i64]", code="security_violation")
    _check_int_bounds(ps[0], -(1 << 63), (1 << 63) - 1, "principal_scope[0]")
    _check_int_bounds(ps[1], -(1 << 63), (1 << 63) - 1, "principal_scope[1]")
    _check_int_bounds(manifest["policy_generation"], 0, (1 << 64) - 1, "policy_generation")
    _check_int_bounds(manifest["transaction_generation"], 0, (1 << 64) - 1, "transaction_generation")
    _check_int_bounds(manifest["valid_from_ts"], -(1 << 63), (1 << 63) - 1, "valid_from_ts")
    _check_int_bounds(manifest["valid_to_ts"], -(1 << 63), (1 << 63) - 1, "valid_to_ts")
    for sfield in (
        "content_hash", "tokenizer_fingerprint", "embedder_fingerprint", "representation_kind",
        "model_fingerprint", "dtype", "quantization", "position_contract", "payload_reference", "checksum",
    ):
        if not isinstance(manifest[sfield], str):
            raise MongrelKVRequestError(f"Manifest field {sfield} must be a string", code="security_violation")
    if manifest["adapter_fingerprint"] is not None and not isinstance(manifest["adapter_fingerprint"], str):
        raise MongrelKVRequestError("Manifest adapter_fingerprint must be string or null", code="security_violation")
    for pair_field in ("source_byte_ranges", "byte_token_map"):
        pl = manifest[pair_field]
        if not isinstance(pl, list):
            raise MongrelKVRequestError(f"Manifest {pair_field} must be a list", code="security_violation")
        for idx, item in enumerate(pl):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise MongrelKVRequestError(f"Manifest {pair_field}[{idx}] must be a 2-element pair", code="security_violation")
            _check_int_bounds(item[0], 0, (1 << 64) - 1, f"{pair_field}[{idx}][0]")
            _check_int_bounds(item[1], 0, (1 << 64) - 1, f"{pair_field}[{idx}][1]")
    for list_field, hi in (("token_ids", 0xFFFFFFFF), ("layer_set", 0xFFFF), ("shape", (1 << 64) - 1)):
        vals = manifest[list_field]
        if not isinstance(vals, list):
            raise MongrelKVRequestError(f"Manifest {list_field} must be a list", code="security_violation")
        for idx, x in enumerate(vals):
            _check_int_bounds(x, 0, hi, f"{list_field}[{idx}]")
    for u32_opt in ("manifest_schema", "n_pos", "tmax", "captured_token_origin"):
        if manifest.get(u32_opt) is not None:
            _check_int_bounds(manifest[u32_opt], 0, 0xFFFFFFFF, u32_opt)
    for str_opt in (
        "manifest_hmac_hex", "prefix_token_sha256", "separator", "family",
        "question_sha256", "system_prompt_sha256", "rank0_chunk_id",
    ):
        if manifest.get(str_opt) is not None and not isinstance(manifest[str_opt], str):
            raise MongrelKVRequestError(f"Manifest {str_opt} must be string or null", code="security_violation")
    for bool_opt in ("enable_thinking", "chunk_layout_unknown"):
        if manifest.get(bool_opt) is not None and type(manifest[bool_opt]) is not bool:
            raise MongrelKVRequestError(f"Manifest {bool_opt} must be boolean or null", code="security_violation")
    if manifest.get("constituent_memory_ids") is not None:
        cmids = manifest["constituent_memory_ids"]
        if not isinstance(cmids, list):
            raise MongrelKVRequestError("Manifest constituent_memory_ids must be a list", code="security_violation")
        for idx, cid in enumerate(cmids):
            _check_int_bounds(cid, -(1 << 63), (1 << 63) - 1, f"constituent_memory_ids[{idx}]")
    ordered: dict[str, Any] = {}
    for name, default in _MANIFEST_REQUIRED_FIELDS:
        val = manifest.get(name, default)
        if name == "principal_scope" and isinstance(val, tuple):
            val = list(val)
        ordered[name] = val
    for name, mode in _MANIFEST_OPTIONAL_FIELDS:
        val = manifest.get(name)
        if mode == "opt":
            if val is not None:
                ordered[name] = val
        elif mode == "bool_true":
            if val is True:
                ordered[name] = True
            elif val not in (None, False):
                raise MongrelKVRequestError(f"Manifest {name} must be boolean", code="security_violation")
        elif mode == "nonempty_list":
            if val:
                ordered[name] = list(val)
        elif mode == "ordered_revisions":
            if val:
                revs = []
                for idx, item in enumerate(val):
                    if not isinstance(item, Mapping):
                        raise MongrelKVRequestError("ordered_revisions entry must be an object", code="security_violation")
                    miss = [k for k in _ORDERED_REV_KEYS if k not in item]
                    if miss:
                        raise MongrelKVRequestError(f"ordered_revisions[{idx}] missing {miss}", code="security_violation")
                    for rf in ("memory_id", "revision_id", "lineage_id", "valid_from_ts", "valid_to_ts", "repo_id"):
                        _check_int_bounds(item[rf], -(1 << 63), (1 << 63) - 1, f"ordered_revisions[{idx}].{rf}")
                    if not isinstance(item["content_hash"], str):
                        raise MongrelKVRequestError(f"ordered_revisions[{idx}].content_hash must be string", code="security_violation")
                    revs.append({k: item[k] for k in _ORDERED_REV_KEYS})
                ordered[name] = revs
        elif mode == "chunk_spans":
            if val:
                spans = []
                for idx, item in enumerate(val):
                    if not isinstance(item, Mapping):
                        raise MongrelKVRequestError("chunk_spans entry must be an object", code="security_violation")
                    miss = [k for k in _CHUNK_SPAN_KEYS if k not in item]
                    if miss:
                        raise MongrelKVRequestError(f"chunk_spans[{idx}] missing {miss}", code="security_violation")
                    if not isinstance(item["id"], str):
                        raise MongrelKVRequestError(f"chunk_spans[{idx}].id must be string", code="security_violation")
                    _check_int_bounds(item["start"], 0, 0xFFFFFFFF, f"chunk_spans[{idx}].start")
                    _check_int_bounds(item["end"], 0, 0xFFFFFFFF, f"chunk_spans[{idx}].end")
                    spans.append({k: item[k] for k in _CHUNK_SPAN_KEYS})
                ordered[name] = spans
        elif mode == "base_fingerprint":
            if val is not None:
                _validate_base_fp_dict(val)
                bfp: dict[str, Any] = {}
                for k in _BASE_FP_KEYS:
                    if k in val and val[k] is not None:
                        bfp[k] = val[k]
                ordered[name] = bfp
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def verify_manifest_hmac(manifest: Mapping[str, Any], key: bytes | str) -> str:
    """Verify `manifest_hmac_hex` in constant time; fail closed if missing or invalid."""
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if not key_bytes:
        raise MongrelKVRequestError("Manifest HMAC key must not be empty", code="security_violation")
    if not isinstance(manifest, Mapping):
        raise MongrelKVRequestError("Manifest must be a JSON object", code="security_violation")
    tag = manifest.get("manifest_hmac_hex")
    if not isinstance(tag, str) or not tag.strip():
        raise MongrelKVRequestError("Manifest missing required manifest_hmac_hex", code="security_violation")
    tag_norm = _check_hex64(tag.strip(), "manifest.manifest_hmac_hex")
    msg = canonical_manifest_signing_bytes(manifest)
    expected = hmac.new(key_bytes, msg, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(tag_norm, expected):
        raise MongrelKVRequestError("Manifest HMAC-SHA256 authentication failed", code="security_violation")
    return expected


class MongrelKVRequestError(ValueError):
    """Typed request error mapped to HTTP 400 (or explicit HTTP status) by maya_app.serve.http_server."""

    def __init__(self, message: str, *, code: str = "invalid_request", status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


def compute_prefix_cache_salt(
    *,
    tenant_id: str,
    pos_offset: int,
    system_prompt_sha256: str,
    base_fingerprint: str,
    page_sha256s: list[str] | tuple[str, ...],
) -> str:
    """Compute spec/SECURITY.md section 5 cryptographic isolation salt."""
    if not isinstance(tenant_id, str) or "\x00" in tenant_id:
        raise MongrelKVRequestError("cache salt tenant_id must not contain NUL bytes", code="security_violation")
    if type(pos_offset) is not int or pos_offset < 0 or pos_offset > 0xFFFFFFFF:
        raise MongrelKVRequestError("cache salt pos_offset must be uint32", code="invalid_request")
    if not isinstance(system_prompt_sha256, str) or "\x00" in system_prompt_sha256:
        raise MongrelKVRequestError("cache salt system_prompt_sha256 must not contain NUL bytes", code="security_violation")
    if not isinstance(base_fingerprint, str) or "\x00" in base_fingerprint:
        raise MongrelKVRequestError("cache salt base_fingerprint must not contain NUL bytes", code="security_violation")
    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", pos_offset))
    h.update(b"\x00")
    h.update(system_prompt_sha256.strip().lower().encode("utf-8"))
    h.update(b"\x00")
    h.update(base_fingerprint.strip().lower().encode("utf-8"))
    for psha in page_sha256s:
        if not isinstance(psha, str) or "\x00" in psha:
            raise MongrelKVRequestError("cache salt page_sha256 must not contain NUL bytes", code="security_violation")
        h.update(b"\x00")
        h.update(psha.strip().lower().encode("utf-8"))
    return "mongrelkv:" + h.hexdigest()


def escape_standard_cache_salt(salt: str) -> str:
    """Escape caller-supplied `mongrelkv:` salts on non-MongrelKV requests per spec/SECURITY.md section 5."""
    if salt.startswith("mongrelkv:"):
        return "standard:" + salt
    return salt


def _check_hex64(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.match(value):
        raise MongrelKVRequestError(f"{field_name} must be a 64-hex SHA-256 digest", code="security_violation")
    return value.lower()


def _validate_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value) or ".." in value or "\x00" in value:
        raise MongrelKVRequestError(f"invalid {field_name}", code="invalid_request")
    return value


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise MongrelKVRequestError(f"duplicate JSON object key {k!r}", code="security_violation")
        out[k] = v
    return out


def _parse_strict_json_object(raw: bytes, label: str) -> dict[str, Any]:
    if len(raw) > MAX_MANIFEST_BYTES:
        raise MongrelKVRequestError(f"{label} exceeds {MAX_MANIFEST_BYTES} bytes", code="capacity_exceeded")

    def _reject_const(c: str) -> Any:
        raise MongrelKVRequestError(f"non-standard JSON constant {c!r} in {label}", code="security_violation")

    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=_reject_const,
        )
    except MongrelKVRequestError:
        raise
    except Exception as exc:
        raise MongrelKVRequestError(f"malformed {label} JSON: {exc}", code="security_violation") from None
    if not isinstance(obj, dict):
        raise MongrelKVRequestError(f"{label} must be a JSON object", code="security_violation")
    return obj


def _validate_closed_manifest(manifest: Mapping[str, Any]) -> None:
    unknown = [k for k in manifest if k not in _MANIFEST_ALLOWED_KEYS]
    if unknown:
        raise MongrelKVRequestError(
            f"unknown manifest key(s) rejected fail closed: {', '.join(sorted(unknown))}",
            code="security_violation",
        )
    orevs = manifest.get("ordered_revisions")
    if orevs is not None:
        if not isinstance(orevs, list):
            raise MongrelKVRequestError("manifest ordered_revisions must be a list", code="security_violation")
        for item in orevs:
            if not isinstance(item, Mapping):
                raise MongrelKVRequestError("manifest ordered_revisions entry must be an object", code="security_violation")
            bad = [k for k in item if k not in _ORDERED_REV_ALLOWED_KEYS]
            if bad:
                raise MongrelKVRequestError(
                    f"unknown ordered_revisions key(s) rejected fail closed: {', '.join(sorted(bad))}",
                    code="security_violation",
                )
    cspans = manifest.get("chunk_spans")
    if cspans is not None:
        if not isinstance(cspans, list):
            raise MongrelKVRequestError("manifest chunk_spans must be a list", code="security_violation")
        for item in cspans:
            if not isinstance(item, Mapping):
                raise MongrelKVRequestError("manifest chunk_spans entry must be an object", code="security_violation")
            bad = [k for k in item if k not in _CHUNK_SPAN_ALLOWED_KEYS]
            if bad:
                raise MongrelKVRequestError(
                    f"unknown chunk_spans key(s) rejected fail closed: {', '.join(sorted(bad))}",
                    code="security_violation",
                )


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC verification key from a 0600 regular file via O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC."""
    key_path = str(path).strip()
    if not key_path or "\x00" in key_path:
        raise MongrelKVRequestError("--mongrel-kv-hmac-key-file path must be non-empty", code="security_violation")
    flags = os.O_RDONLY
    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(key_path, flags)
    except OSError as exc:
        raise MongrelKVRequestError(
            f"failed to open --mongrel-kv-hmac-key-file {key_path!r} safely: {exc}",
            code="security_violation",
        ) from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVRequestError(
                f"--mongrel-kv-hmac-key-file must be a regular file: {key_path!r}",
                code="security_violation",
            )
        if (st.st_mode & 0o077) != 0:
            raise MongrelKVRequestError(
                f"--mongrel-kv-hmac-key-file {key_path!r} must have owner-only permissions (0600)",
                code="security_violation",
            )
        if st.st_size > MAX_HMAC_KEY_FILE_BYTES:
            raise MongrelKVRequestError(
                f"--mongrel-kv-hmac-key-file {key_path!r} exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes",
                code="security_violation",
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, MAX_HMAC_KEY_FILE_BYTES + 1 - total)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_HMAC_KEY_FILE_BYTES:
                raise MongrelKVRequestError(
                    f"--mongrel-kv-hmac-key-file {key_path!r} exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes",
                    code="security_violation",
                )
            chunks.append(chunk)
    finally:
        os.close(fd)
    key = b"".join(chunks).rstrip(b"\r\n")
    if not key:
        raise MongrelKVRequestError(f"--mongrel-kv-hmac-key-file {key_path!r} is empty", code="security_violation")
    return key


def _read_confined_single_dir(allowed_dir: str, req_path: str, max_bytes: int) -> bytes:
    """Component-wise openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC) + fstat(S_ISREG) confined reader."""
    if not allowed_dir or "\x00" in allowed_dir:
        raise MongrelKVRequestError("invalid allowed_dir configuration", code="security_violation")
    if not isinstance(req_path, str) or not req_path or "\x00" in req_path or "\\" in req_path or req_path.startswith("~"):
        raise MongrelKVRequestError("invalid MongrelKV path", code="security_violation")
    for ch in req_path:
        oc = ord(ch)
        if oc <= 0x20 or oc == 0x7F or ch.isspace():
            raise MongrelKVRequestError(
                "MongrelKV path contains forbidden whitespace or ASCII control character",
                code="security_violation",
            )

    try:
        bst = os.lstat(allowed_dir)
    except OSError as exc:
        raise MongrelKVRequestError(f"allowed directory unavailable: {exc}", code="security_violation") from None
    if stat.S_ISLNK(bst.st_mode) or not stat.S_ISDIR(bst.st_mode):
        raise MongrelKVRequestError("allowed directory must be a real non-symlink directory", code="security_violation")

    norm_root = os.path.normpath(allowed_dir).rstrip("/") or "/"
    if req_path.startswith("/"):
        if norm_root == "/":
            rel = req_path[1:]
        elif req_path.startswith(norm_root + "/"):
            rel = req_path[len(norm_root) + 1 :]
        else:
            raise MongrelKVRequestError("path escapes allowed_page_dirs", code="security_violation")
    else:
        rel = req_path

    if not rel or rel.endswith("/"):
        raise MongrelKVRequestError("empty or directory MongrelKV path", code="security_violation")

    parts = rel.split("/")
    for comp in parts:
        if comp in ("", ".", ".."):
            raise MongrelKVRequestError("path traversal component rejected", code="security_violation")

    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    leaf_flags = os.O_RDONLY | nofollow | nonblock | getattr(os, "O_CLOEXEC", 0)

    dir_fd = -1
    leaf_fd = -1
    try:
        dir_fd = os.open(allowed_dir, dir_flags | nofollow)
        if not stat.S_ISDIR(os.fstat(dir_fd).st_mode):
            raise MongrelKVRequestError("allowed root is not a directory", code="security_violation")
        for comp in parts[:-1]:
            next_fd = os.open(comp, dir_flags | nofollow, dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
            if not stat.S_ISDIR(os.fstat(dir_fd).st_mode):
                raise MongrelKVRequestError("path component is not a directory", code="security_violation")
        leaf_fd = os.open(parts[-1], leaf_flags, dir_fd=dir_fd)
        st = os.fstat(leaf_fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVRequestError("MongrelKV path is not a regular file", code="security_violation")
        if st.st_size > max_bytes:
            raise MongrelKVRequestError(
                f"MongrelKV file exceeds maximum ceiling ({max_bytes} bytes)",
                code="capacity_exceeded",
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(leaf_fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise MongrelKVRequestError(
                    f"MongrelKV file exceeds maximum ceiling ({max_bytes} bytes)",
                    code="capacity_exceeded",
                )
            chunks.append(chunk)
        return b"".join(chunks)
    except MongrelKVRequestError:
        raise
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise MongrelKVRequestError(
            f"confined file open failed ({exc.strerror or exc})", code="security_violation"
        ) from None
    finally:
        if leaf_fd >= 0:
            os.close(leaf_fd)
        if dir_fd >= 0:
            os.close(dir_fd)


def _strip_ext(path: str) -> str:
    slash = path.rfind("/")
    dot = path.rfind(".")
    if dot < 0 or (slash >= 0 and dot < slash):
        return path
    return path[:dot]


@dataclass
class MongrelKVPolicy:
    allowed_dirs: tuple[str, ...] = ()
    allow_inline_pages: bool = False
    max_inline_bytes: int = MAX_PAGE_BYTES
    hmac_key: bytes | None = None
    require_hmac: bool = False
    expected_system_prompt_sha256: str | None = None
    require_system_prompt_sha256: bool = False
    expected_base_fingerprint: str | None = None
    require_base_fingerprint: bool = False
    expected_is_oscar_rv_folded: bool | None = None
    expected_model_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    immutable_page_cache: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self.allowed_dirs) or self.allow_inline_pages

    @property
    def manifest_required(self) -> bool:
        return bool(
            self.require_hmac
            or self.hmac_key is not None
            or self.require_system_prompt_sha256
            or self.expected_system_prompt_sha256
            or self.require_base_fingerprint
            or self.expected_base_fingerprint
            or self.expected_is_oscar_rv_folded is not None
        )

    def to_engine_args(self) -> list[str]:
        """Translate policy into CLI arguments accepted by maya-core."""
        args: list[str] = []
        for d in self.allowed_dirs:
            args.extend(["--enable-mongrel-kv-dir", d])
        if self.allow_inline_pages:
            args.append("--mongrel-kv-allow-inline")
            args.extend(["--mongrel-kv-max-inline-bytes", str(min(self.max_inline_bytes, MAX_PAGE_BYTES))])
        if self.expected_system_prompt_sha256:
            args.extend(["--mongrel-kv-system-prompt-sha256", self.expected_system_prompt_sha256])
        elif self.require_system_prompt_sha256:
            args.append("--mongrel-kv-require-system-prompt-sha256")
        if self.expected_base_fingerprint:
            args.extend(["--mongrel-kv-base-fingerprint", self.expected_base_fingerprint])
        elif self.require_base_fingerprint:
            args.append("--mongrel-kv-require-base-fingerprint")
        if self.expected_is_oscar_rv_folded is not None:
            args.extend([
                "--mongrel-kv-expected-oscar-rv-folded",
                "true" if self.expected_is_oscar_rv_folded else "false",
            ])
        return args


@dataclass(frozen=True)
class _ValidatedPageMeta:
    """Lightweight validated page summary avoiding FP32 MKKV tensor materialization."""

    page_format: str
    n_tokens: int
    n_layers: int
    has_local_swa: bool
    mkkv_layer_ids: tuple[int, ...] = ()
    mkkv_is_mixed_v2: bool = False
    mkkv_page_quant_label: str = ""
    mkkv_n_kv_heads: int = 0
    n_pos: int = 0
    tmax: int = 0
    model_fingerprint: str = ""
    tokenizer_fingerprint: str = ""
    adapter_fingerprint: str = ""
    prefix_token_sha256: str = ""


def _parse_expected_crc32_val(expected: int | str) -> int:
    if isinstance(expected, bool):
        raise MongrelKVRequestError("mongrel_kv_crc32 must be an integer or 8-hex string", code="security_violation")
    if isinstance(expected, int):
        if expected < 0 or expected > 0xFFFFFFFF:
            raise MongrelKVRequestError(
                f"mongrel_kv_crc32 {expected} out of uint32 range", code="security_violation"
            )
        return expected
    if isinstance(expected, str):
        norm = expected.strip().lower()
        if not _HEX8_RE.match(norm):
            raise MongrelKVRequestError(f"invalid CRC32 hex string {expected!r}", code="security_violation")
        return int(norm, 16)
    raise MongrelKVRequestError("mongrel_kv_crc32 must be an integer or 8-hex string", code="security_violation")


def _verify_expected_digests(
    *,
    actual_sha256: str,
    actual_crc32: int,
    expected_crc32: int | str | None,
    expected_sha256: str | None,
    error_code: str = "security_violation",
) -> None:
    if expected_crc32 is not None:
        want_crc = _parse_expected_crc32_val(expected_crc32)
        if not hmac.compare_digest(f"{actual_crc32:08x}", f"{want_crc:08x}"):
            raise MongrelKVRequestError(
                f"MongrelKV CRC32 mismatch: got 0x{actual_crc32:08x}, expected 0x{want_crc:08x}",
                code=error_code,
            )
    if expected_sha256 is not None:
        want_sha = _check_hex64(expected_sha256.strip() if isinstance(expected_sha256, str) else expected_sha256, "expected_sha256")
        if not hmac.compare_digest(actual_sha256, want_sha):
            raise MongrelKVRequestError("MongrelKV payload SHA-256 mismatch", code=error_code)


def _validate_f32_bytes_finite(raw: memoryview, n_elements: int, what: str) -> None:
    if len(raw) != n_elements * 4:
        raise MongrelKVRequestError(f"{what} length {len(raw)} != expected {n_elements * 4}", code="invalid_request")
    if n_elements == 0:
        return
    if _np is not None:
        u32 = _np.frombuffer(raw, dtype="<u4")
        if _np.any((u32 & _np.uint32(0x7F800000)) == _np.uint32(0x7F800000)):
            raise MongrelKVRequestError(f"{what} contains non-finite FP32 value", code="invalid_request")
        return
    for (u,) in struct.iter_unpack("<I", raw):
        if (u & 0x7F800000) == 0x7F800000:
            raise MongrelKVRequestError(f"{what} contains non-finite FP32 value", code="invalid_request")


def _validate_bf16_bytes_finite(raw: memoryview, what: str) -> None:
    if _np is not None:
        u16 = _np.frombuffer(raw, dtype="<u2")
        if _np.any((u16 & _np.uint16(0x7F80)) == _np.uint16(0x7F80)):
            raise MongrelKVRequestError(f"{what} contains non-finite BF16 value", code="invalid_request")
        return
    for (u,) in struct.iter_unpack("<H", raw):
        if (u & 0x7F80) == 0x7F80:
            raise MongrelKVRequestError(f"{what} contains non-finite BF16 value", code="invalid_request")


def _validate_f16_bytes_finite(raw: memoryview, what: str) -> None:
    if _np is not None:
        u16 = _np.frombuffer(raw, dtype="<u2")
        if _np.any((u16 & _np.uint16(0x7C00)) == _np.uint16(0x7C00)):
            raise MongrelKVRequestError(f"{what} contains non-finite FP16 value", code="invalid_request")
        return
    for (u,) in struct.iter_unpack("<H", raw):
        if (u & 0x7C00) == 0x7C00:
            raise MongrelKVRequestError(f"{what} contains non-finite FP16 value", code="invalid_request")


def _validate_hybrid_kv_bytes(raw: memoryview, kv_type: int, n_pos: int, n_kv_heads: int, head_dim: int, what: str) -> None:
    if kv_type == 0:
        exp_len = _checked_hybrid_bytes((n_pos, n_kv_heads, head_dim, 2), what)
        if len(raw) != exp_len:
            raise MongrelKVRequestError(f"{what} length {len(raw)} != expected {exp_len}", code="invalid_request")
        _validate_f16_bytes_finite(raw, what)
        return
    if kv_type == 1:
        if head_dim % 32 != 0:
            raise MongrelKVRequestError(f"{what} Q8_0 head_dim ({head_dim}) must be multiple of 32", code="invalid_request")
        n_blocks = n_pos * n_kv_heads * (head_dim // 32)
        exp_len = _checked_hybrid_bytes((n_blocks, 34), what)
        if len(raw) != exp_len:
            raise MongrelKVRequestError(f"{what} length {len(raw)} != expected {exp_len}", code="invalid_request")
        if n_blocks == 0:
            return
        if _np is not None:
            blk = _np.frombuffer(raw, dtype=_np.uint8).reshape(n_blocks, 34)
            if _np.any((blk[:, 1] & _np.uint8(0x7C)) == _np.uint8(0x7C)):
                raise MongrelKVRequestError(f"{what} Q8_0 contains non-finite FP16 scale", code="invalid_request")
            return
        for off in range(0, exp_len, 34):
            s_bits = struct.unpack_from("<H", raw, off)[0]
            if (s_bits & 0x7C00) == 0x7C00:
                raise MongrelKVRequestError(f"{what} Q8_0 contains non-finite FP16 scale", code="invalid_request")
        return
    raise MongrelKVRequestError(f"Unsupported hybrid kv_type {kv_type}", code="invalid_request")


def _validate_recurrent_state_bytes(raw: memoryview, n_elements: int, quant: _HybridRecurrentQuant, what: str) -> None:
    exp_len = quant.encoded_byte_len(n_elements, what)
    if len(raw) != exp_len:
        raise MongrelKVRequestError(f"{what} length {len(raw)} != expected {exp_len}", code="invalid_request")
    if n_elements == 0:
        return
    if quant == _HybridRecurrentQuant.FP32:
        _validate_f32_bytes_finite(raw, n_elements, what)
        return
    if quant == _HybridRecurrentQuant.BF16:
        _validate_bf16_bytes_finite(raw, what)
        return
    n_full = n_elements // 32
    tail = n_elements % 32
    cursor = 0
    if n_full > 0:
        full_bytes = n_full * 34
        if _np is not None:
            buf = _np.frombuffer(raw[:full_bytes], dtype=_np.uint8).reshape(n_full, 34)
            b0, b1 = buf[:, 0], buf[:, 1]
            if _np.any((b1 & _np.uint8(0x80)) != 0):
                raise MongrelKVRequestError(f"{what} Int8Group32 contains negative FP16 scale", code="invalid_request")
            if _np.any((b1 & _np.uint8(0x7C)) == _np.uint8(0x7C)):
                raise MongrelKVRequestError(f"{what} Int8Group32 contains non-finite FP16 scale", code="invalid_request")
            q_i8 = buf[:, 2:].view(_np.int8)
            if _np.any(q_i8 == _np.int8(-128)):
                raise MongrelKVRequestError(f"{what} Int8Group32 contains non-canonical -128", code="invalid_request")
            z = (b0 == 0) & (b1 == 0)
            if _np.any(z) and _np.any(q_i8[z] != 0):
                raise MongrelKVRequestError(f"{what} Int8Group32 has zero scale with non-zero element", code="invalid_request")
        else:
            for g in range(n_full):
                off = g * 34
                s_bits = struct.unpack_from("<H", raw, off)[0]
                if s_bits & 0x8000:
                    raise MongrelKVRequestError(f"{what} Int8Group32 contains negative FP16 scale", code="invalid_request")
                if (s_bits & 0x7C00) == 0x7C00:
                    raise MongrelKVRequestError(f"{what} Int8Group32 contains non-finite FP16 scale", code="invalid_request")
                grp = raw[off + 2 : off + 34]
                for b in grp:
                    if b == 0x80:
                        raise MongrelKVRequestError(f"{what} Int8Group32 contains non-canonical -128", code="invalid_request")
                    if s_bits == 0 and b != 0:
                        raise MongrelKVRequestError(f"{what} Int8Group32 has zero scale with non-zero element", code="invalid_request")
        cursor = full_bytes
    if tail > 0:
        s_bits = struct.unpack_from("<H", raw, cursor)[0]
        if s_bits & 0x8000:
            raise MongrelKVRequestError(f"{what} Int8Group32 contains negative FP16 scale", code="invalid_request")
        if (s_bits & 0x7C00) == 0x7C00:
            raise MongrelKVRequestError(f"{what} Int8Group32 contains non-finite FP16 scale", code="invalid_request")
        for b in raw[cursor + 2 : cursor + 2 + tail]:
            if b == 0x80:
                raise MongrelKVRequestError(f"{what} Int8Group32 contains non-canonical -128", code="invalid_request")
            if s_bits == 0 and b != 0:
                raise MongrelKVRequestError(f"{what} Int8Group32 has zero scale with non-zero element", code="invalid_request")


def _decode_hybrid_envelope(mv: memoryview, expected_magic: bytes) -> tuple[int, _HybridRecurrentQuant, int, int, int, int, bytes, bytes, bytes, bytes]:
    if len(mv) < _HYBRID_ENVELOPE_STRUCT.size:
        raise MongrelKVRequestError("hybrid-state page truncated", code="invalid_request")
    if len(mv) > MAX_PAGE_BYTES:
        raise MongrelKVRequestError(f"hybrid-state page exceeds {MAX_PAGE_BYTES} bytes", code="invalid_request")
    magic, version, flags, header_bytes, payload_bytes, n_pos, tmax, mfp, tfp, afp, psha = (
        _HYBRID_ENVELOPE_STRUCT.unpack_from(mv, 0)
    )
    if magic != expected_magic:
        raise MongrelKVRequestError(f"hybrid-state magic mismatch: {magic!r}", code="invalid_request")
    if flags & _HYBRID_FLAG_ENABLE_THINKING:
        raise MongrelKVRequestError("hybrid-state flags bit 0 (enable_thinking) must be 0", code="invalid_request")
    if version == 1:
        if flags != 0:
            raise MongrelKVRequestError(f"hybrid-state v1 reserved flags 0x{flags:04x} must be 0", code="invalid_request")
        rquant = _HybridRecurrentQuant.FP32
    elif version == 2:
        if flags & ~(_HYBRID_FLAG_ENABLE_THINKING | _HYBRID_FLAG_RECURRENT_QUANT_MASK):
            raise MongrelKVRequestError(f"hybrid-state v2 reserved flags 0x{flags:04x} must be 0", code="invalid_request")
        qbits = flags & _HYBRID_FLAG_RECURRENT_QUANT_MASK
        if qbits == _HYBRID_FLAG_RECURRENT_QUANT_INT8_G32:
            rquant = _HybridRecurrentQuant.INT8_G32
        elif qbits == _HYBRID_FLAG_RECURRENT_QUANT_BF16:
            rquant = _HybridRecurrentQuant.BF16
        else:
            raise MongrelKVRequestError(f"hybrid-state v2 invalid recurrent quant flags 0x{qbits:04x}", code="invalid_request")
    else:
        raise MongrelKVRequestError(f"Unsupported hybrid-state page version {version}", code="invalid_request")
    if header_bytes < _HYBRID_ENVELOPE_STRUCT.size or n_pos <= 0 or tmax <= 0 or n_pos > tmax:
        raise MongrelKVRequestError("invalid hybrid-state envelope geometry", code="invalid_request")
    if header_bytes + payload_bytes != len(mv):
        raise MongrelKVRequestError(
            f"hybrid-state size mismatch: declared {header_bytes + payload_bytes}, got {len(mv)}",
            code="invalid_request",
        )
    return version, rquant, header_bytes, payload_bytes, n_pos, tmax, mfp, tfp, afp, psha


def _validate_mhsp_wire_fast(mv: memoryview) -> _ValidatedPageMeta:
    """Zero-dequant MHSP v1/v2 framing, geometry, expanded-size, tok_hist SHA-256, and wire finiteness check."""
    _ver, rquant, header_bytes, _payload_bytes, n_pos, tmax, mfp, tfp, afp, psha = _decode_hybrid_envelope(mv, _MHSP_MAGIC)
    fam = mv[_HYBRID_ENVELOPE_STRUCT.size : header_bytes]
    if len(fam) != _MHSP_HEADER_STRUCT.size:
        raise MongrelKVRequestError("MHSP family header length mismatch", code="invalid_request")
    (
        hidden, n_layers, n_qsa, n_gdn, n_kv_heads, head_dim, idx_hd, idx_kpool, ple_index, hc,
        gdn_nk, gdn_nv, gdn_dk, gdn_dv, gdn_dconv, ple_conv_k, ple_ngram, vocab,
        kv_type, has_mtp, enable_thinking, reserved,
    ) = _MHSP_HEADER_STRUCT.unpack_from(fam, 0)
    if enable_thinking != 0 or reserved != 0 or has_mtp not in (0, 1) or kv_type not in (0, 1):
        raise MongrelKVRequestError("invalid MHSP header flags/kv_type/has_mtp", code="invalid_request")
    max_layers = 65535 if has_mtp == 1 else 65536
    if n_layers > max_layers or (n_qsa + n_gdn) != n_layers:
        raise MongrelKVRequestError("MHSP layer count mismatch", code="invalid_request")
    if n_layers > 0 and ple_index >= n_layers:
        raise MongrelKVRequestError("MHSP ple_index out of range", code="invalid_request")
    if ple_ngram > _MHSP_MAX_PLE_NGRAM or hidden <= 0 or head_dim <= 0 or n_kv_heads <= 0 or vocab <= 0:
        raise MongrelKVRequestError("MHSP header dimensions invalid", code="invalid_request")
    if gdn_dconv == 0 or ple_conv_k == 0:
        raise MongrelKVRequestError("MHSP convolution kernel must be >= 1", code="invalid_request")
    head_bytes = _checked_hybrid_bytes((head_dim, 2), "MHSP FP16 head") if kv_type == 0 else (
        _checked_hybrid_bytes((head_dim // 32, 34), "MHSP Q8_0 head") if head_dim % 32 == 0 else -1
    )
    if head_bytes < 0:
        raise MongrelKVRequestError("MHSP Q8_0 head_dim must be multiple of 32", code="invalid_request")
    kv_bytes = _checked_hybrid_bytes((n_pos, n_kv_heads, head_bytes), "MHSP KV tensor")
    kv_f32_bytes = _checked_hybrid_bytes((n_pos, n_kv_heads, head_dim, 4), "MHSP FP32 KV")
    ring_el = _checked_hybrid_bytes((_MHSP_INDEXER_RING_ENTRIES, idx_hd), "MHSP ring")
    gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv
    conv_el = _checked_hybrid_bytes((gdn_dconv - 1, gdn_c), "MHSP GDN conv")
    state_el = _checked_hybrid_bytes((gdn_nv, gdn_dk, gdn_dv), "MHSP GDN state")
    state_wire_bytes = rquant.encoded_byte_len(state_el, "MHSP GDN state")
    ple_el = _checked_hybrid_bytes((ple_conv_k - 1, ple_ngram, hc, hidden), "MHSP PLE conv")
    nextn_el = _checked_hybrid_bytes((hc, hidden), "MHSP last_h_nextn")

    payload = mv[header_bytes:]
    expected_rows = n_layers + has_mtp
    row_table_bytes = expected_rows * _MHSP_LAYER_ROW_STRUCT.size
    if row_table_bytes > len(payload):
        raise MongrelKVRequestError("MHSP truncated layer row table", code="invalid_request")
    rows: list[tuple[int, int, int, int, int, int]] = []
    pos = 0
    seen_ids: set[int] = set()
    qsa_rows = gdn_rows = mtp_rows = 0
    for _ in range(expected_rows):
        lid, ltype, presence, pool_stride, n_pool, row_reserved = _MHSP_LAYER_ROW_STRUCT.unpack_from(payload, pos)
        pos += _MHSP_LAYER_ROW_STRUCT.size
        if row_reserved != 0:
            raise MongrelKVRequestError("MHSP layer row non-zero reserved field", code="invalid_request")
        if presence & ~0x0F:
            raise MongrelKVRequestError("MHSP layer row reserved presence bit set", code="invalid_request")
        if ltype == _MHSP_LAYER_TYPE_GDN:
            gdn_rows += 1
            if lid >= n_layers or lid in seen_ids:
                raise MongrelKVRequestError(f"MHSP invalid/duplicate GDN layer_id {lid}", code="invalid_request")
            seen_ids.add(lid)
            if (presence & ~(_MHSP_PRESENCE_GDN | _MHSP_PRESENCE_CONV)) != 0:
                raise MongrelKVRequestError("MHSP GDN row invalid presence mask", code="invalid_request")
        elif ltype == _MHSP_LAYER_TYPE_QSA:
            qsa_rows += 1
            if lid >= n_layers or lid in seen_ids:
                raise MongrelKVRequestError(f"MHSP invalid/duplicate QSA layer_id {lid}", code="invalid_request")
            seen_ids.add(lid)
            if (presence & ~(_MHSP_PRESENCE_KV | _MHSP_PRESENCE_INDEXER)) != 0:
                raise MongrelKVRequestError("MHSP QSA row invalid presence mask", code="invalid_request")
        elif ltype == _MHSP_LAYER_TYPE_MTP:
            mtp_rows += 1
            if has_mtp == 0 or lid != n_layers or (presence & ~_MHSP_PRESENCE_KV) != 0:
                raise MongrelKVRequestError("MHSP MTP row invalid", code="invalid_request")
        else:
            raise MongrelKVRequestError(f"MHSP unknown layer_type {ltype}", code="invalid_request")
        if pool_stride == 0 or n_pool != (n_pos // pool_stride):
            raise MongrelKVRequestError("MHSP row pool_stride/n_pool mismatch", code="invalid_request")
        if presence & _MHSP_PRESENCE_INDEXER:
            if idx_hd == 0 or idx_kpool == 0 or pool_stride > 64 or pool_stride != idx_kpool:
                raise MongrelKVRequestError("MHSP indexer geometry mismatch", code="invalid_request")
        rows.append((lid, ltype, presence, n_pool, pool_stride, row_reserved))
    if qsa_rows != n_qsa or gdn_rows != n_gdn or mtp_rows != has_mtp:
        raise MongrelKVRequestError("MHSP layer type counts do not match header", code="invalid_request")

    ple_bytes = _checked_hybrid_bytes((ple_el, 4), "MHSP PLE conv")
    tok_bytes = _checked_hybrid_bytes((n_pos, 4), "MHSP tok_hist")
    nextn_bytes = _checked_hybrid_bytes((nextn_el, 4), "MHSP last_h_nextn")
    exp_body = 0
    exp_f32_body = 0
    for _lid, _lt, presence, n_pool, _ps, _rf in rows:
        if presence & _MHSP_PRESENCE_KV:
            exp_body += _checked_hybrid_bytes((2, kv_bytes), "MHSP KV pair")
            exp_f32_body += _checked_hybrid_bytes((2, kv_f32_bytes), "MHSP FP32 KV pair")
        if presence & _MHSP_PRESENCE_INDEXER:
            rb = _checked_hybrid_bytes((ring_el, 4), "MHSP ring")
            pb = _checked_hybrid_bytes((n_pool, idx_hd, 4), "MHSP pooled keys")
            exp_body += rb + pb
            exp_f32_body += rb + pb
        if presence & _MHSP_PRESENCE_CONV:
            cb = _checked_hybrid_bytes((conv_el, 4), "MHSP conv")
            exp_body += cb
            exp_f32_body += cb
        if presence & _MHSP_PRESENCE_GDN:
            exp_body += state_wire_bytes
            exp_f32_body += _checked_hybrid_bytes((state_el, 4), "MHSP FP32 GDN state")
    exp_body += ple_bytes + tok_bytes + nextn_bytes
    if exp_body != len(payload) - pos:
        raise MongrelKVRequestError("MHSP payload body length mismatch", code="invalid_request")
    if header_bytes + row_table_bytes + exp_f32_body + ple_bytes + tok_bytes + nextn_bytes > MAX_PAGE_BYTES:
        raise MongrelKVRequestError(f"MHSP expanded FP32 size exceeds {MAX_PAGE_BYTES} bytes", code="invalid_request")

    for _lid, _lt, presence, _npool, _ps, _rf in rows:
        if presence & _MHSP_PRESENCE_KV:
            _validate_hybrid_kv_bytes(payload[pos : pos + kv_bytes], kv_type, n_pos, n_kv_heads, head_dim, "MHSP K")
            pos += kv_bytes
            _validate_hybrid_kv_bytes(payload[pos : pos + kv_bytes], kv_type, n_pos, n_kv_heads, head_dim, "MHSP V")
            pos += kv_bytes
    for _lid, _lt, presence, n_pool, _ps, _rf in rows:
        if presence & _MHSP_PRESENCE_INDEXER:
            rb = ring_el * 4
            _validate_f32_bytes_finite(payload[pos : pos + rb], ring_el, "MHSP indexer ring")
            pos += rb
            pb = n_pool * idx_hd * 4
            _validate_f32_bytes_finite(payload[pos : pos + pb], n_pool * idx_hd, "MHSP pooled keys")
            pos += pb
    for _lid, _lt, presence, _npool, _ps, _rf in rows:
        if presence & _MHSP_PRESENCE_CONV:
            cb = conv_el * 4
            _validate_f32_bytes_finite(payload[pos : pos + cb], conv_el, "MHSP GDN conv")
            pos += cb
        if presence & _MHSP_PRESENCE_GDN:
            _validate_recurrent_state_bytes(payload[pos : pos + state_wire_bytes], state_el, rquant, "MHSP GDN state")
            pos += state_wire_bytes
    _validate_f32_bytes_finite(payload[pos : pos + ple_bytes], ple_el, "MHSP PLE conv")
    pos += ple_bytes
    tok_view = payload[pos : pos + tok_bytes]
    pos += tok_bytes
    max_tok = min(vocab, 0x80000000)
    if _np is not None:
        tok_arr = _np.frombuffer(tok_view, dtype="<i4")
        if _np.any((tok_arr < 0) | (tok_arr >= max_tok)):
            raise MongrelKVRequestError("MHSP tok_hist contains out-of-range token id", code="invalid_request")
    else:
        for (tid,) in struct.iter_unpack("<i", tok_view):
            if tid < 0 or tid >= max_tok:
                raise MongrelKVRequestError("MHSP tok_hist contains out-of-range token id", code="invalid_request")
    if not hmac.compare_digest(hashlib.sha256(tok_view).digest(), psha):
        raise MongrelKVRequestError("MHSP prefix_token_sha256 does not match tok_hist", code="invalid_request")
    _validate_f32_bytes_finite(payload[pos : pos + nextn_bytes], nextn_el, "MHSP last_h_nextn")
    pos += nextn_bytes
    if pos != len(payload):
        raise MongrelKVRequestError("MHSP trailing bytes in payload", code="invalid_request")

    return _ValidatedPageMeta(
        page_format="mhsp",
        n_tokens=int(n_pos),
        n_layers=int(expected_rows),
        has_local_swa=False,
        n_pos=int(n_pos),
        tmax=int(tmax),
        model_fingerprint=mfp.hex(),
        tokenizer_fingerprint=tfp.hex(),
        adapter_fingerprint=afp.hex(),
        prefix_token_sha256=psha.hex(),
    )


def _validate_chsp_wire_fast(mv: memoryview) -> _ValidatedPageMeta:
    """Zero-dequant CHSP v1/v2 framing, geometry, expanded-size, and wire finiteness check."""
    _ver, rquant, header_bytes, _payload_bytes, n_pos, tmax, mfp, tfp, afp, psha = _decode_hybrid_envelope(mv, _CHSP_MAGIC)
    fam = mv[_HYBRID_ENVELOPE_STRUCT.size : header_bytes]
    if len(fam) < _CHSP_FIXED_HEADER_STRUCT.size:
        raise MongrelKVRequestError("CHSP family header truncated", code="invalid_request")
    (
        hidden, n_mamba, n_attn, _n_heads, n_kv_heads, head_dim, rope_dim,
        ssm_conv_kernel, ssm_inner_size, ssm_n_groups, ssm_state_size, ssm_n_heads, ssm_head_dim,
        kv_type, last_hidden_valid, contract_len, pattern_len,
    ) = _CHSP_FIXED_HEADER_STRUCT.unpack_from(fam, 0)
    if _CHSP_FIXED_HEADER_STRUCT.size + contract_len + pattern_len != len(fam):
        raise MongrelKVRequestError("CHSP variable header length mismatch", code="invalid_request")
    if kv_type not in (0, 1) or last_hidden_valid != 1:
        raise MongrelKVRequestError("CHSP invalid kv_type or last_hidden_valid", code="invalid_request")
    if hidden <= 0 or head_dim <= 0 or n_kv_heads <= 0 or n_mamba > _CHSP_MAX_LAYERS or n_attn > _CHSP_MAX_LAYERS:
        raise MongrelKVRequestError("CHSP header dimensions invalid", code="invalid_request")
    if rope_dim != 0 and (rope_dim % 2 != 0 or rope_dim > head_dim):
        raise MongrelKVRequestError("CHSP invalid rope_dim", code="invalid_request")
    if ssm_conv_kernel == 0:
        raise MongrelKVRequestError("CHSP ssm_conv_kernel must be >= 1", code="invalid_request")
    if n_mamba > 0 and (ssm_n_heads <= 0 or ssm_head_dim <= 0 or ssm_state_size <= 0 or ssm_inner_size != ssm_n_heads * ssm_head_dim):
        raise MongrelKVRequestError("CHSP Mamba dimensions invalid", code="invalid_request")
    p_off = _CHSP_FIXED_HEADER_STRUCT.size
    pos_contract = bytes(fam[p_off : p_off + contract_len])
    layer_pattern = bytes(fam[p_off + contract_len : p_off + contract_len + pattern_len])
    if any(b < 0x20 or b > 0x7E for b in pos_contract):
        raise MongrelKVRequestError("CHSP position_contract must be printable ASCII", code="invalid_request")
    if layer_pattern:
        pm = pa = 0
        for b in layer_pattern:
            if b == ord("M"):
                pm += 1
            elif b in (ord("A"), ord("*")):
                pa += 1
            elif b in (ord("E"), ord("-")):
                continue
            else:
                raise MongrelKVRequestError("CHSP layer_pattern contains unsupported byte", code="invalid_request")
        if pm != n_mamba or pa != n_attn:
            raise MongrelKVRequestError("CHSP layer_pattern counts mismatch header", code="invalid_request")
    head_bytes = _checked_hybrid_bytes((head_dim, 2), "CHSP FP16 head") if kv_type == 0 else (
        _checked_hybrid_bytes((head_dim // 32, 34), "CHSP Q8_0 head") if head_dim % 32 == 0 else -1
    )
    if head_bytes < 0:
        raise MongrelKVRequestError("CHSP Q8_0 head_dim must be multiple of 32", code="invalid_request")
    conv_dim = ssm_inner_size + 2 * ssm_n_groups * ssm_state_size
    conv_el = _checked_hybrid_bytes((ssm_conv_kernel - 1, conv_dim), "CHSP conv")
    ssm_el = _checked_hybrid_bytes((ssm_n_heads, ssm_head_dim, ssm_state_size), "CHSP SSM")
    conv_bytes = _checked_hybrid_bytes((conv_el, 4), "CHSP conv bytes")
    ssm_bytes = rquant.encoded_byte_len(ssm_el, "CHSP SSM bytes")
    tensor_bytes = _checked_hybrid_bytes((n_pos, n_kv_heads, head_bytes), "CHSP attn tensor")
    tensor_f32_bytes = _checked_hybrid_bytes((n_pos, n_kv_heads, head_dim, 4), "CHSP FP32 attn")
    last_hidden_bytes = _checked_hybrid_bytes((hidden, 4), "CHSP last_hidden")
    exp_payload = (
        _checked_hybrid_bytes((n_mamba, conv_bytes + ssm_bytes), "CHSP mamba wire")
        + _checked_hybrid_bytes((n_attn, 2, tensor_bytes), "CHSP attn wire")
        + last_hidden_bytes
    )
    payload = mv[header_bytes:]
    if exp_payload != len(payload):
        raise MongrelKVRequestError("CHSP payload length mismatch", code="invalid_request")
    exp_f32_mamba = _checked_hybrid_bytes((n_mamba, _checked_hybrid_bytes((conv_el + ssm_el, 4), "CHSP FP32 mamba layer")), "CHSP FP32 mamba")
    exp_f32_attn = _checked_hybrid_bytes((n_attn, 2, tensor_f32_bytes), "CHSP FP32 attn total")
    if header_bytes + exp_f32_mamba + exp_f32_attn + last_hidden_bytes > MAX_PAGE_BYTES:
        raise MongrelKVRequestError(f"CHSP expanded FP32 size exceeds {MAX_PAGE_BYTES} bytes", code="invalid_request")

    pos = 0
    for _ in range(n_mamba):
        _validate_f32_bytes_finite(payload[pos : pos + conv_bytes], conv_el, "CHSP conv")
        pos += conv_bytes
        _validate_recurrent_state_bytes(payload[pos : pos + ssm_bytes], ssm_el, rquant, "CHSP SSM")
        pos += ssm_bytes
    for _ in range(n_attn):
        _validate_hybrid_kv_bytes(payload[pos : pos + tensor_bytes], kv_type, n_pos, n_kv_heads, head_dim, "CHSP K")
        pos += tensor_bytes
        _validate_hybrid_kv_bytes(payload[pos : pos + tensor_bytes], kv_type, n_pos, n_kv_heads, head_dim, "CHSP V")
        pos += tensor_bytes
    _validate_f32_bytes_finite(payload[pos : pos + last_hidden_bytes], hidden, "CHSP last_hidden")
    pos += last_hidden_bytes
    if pos != len(payload):
        raise MongrelKVRequestError("CHSP trailing bytes in payload", code="invalid_request")

    return _ValidatedPageMeta(
        page_format="chsp",
        n_tokens=int(n_pos),
        n_layers=int(n_mamba + n_attn),
        has_local_swa=False,
        n_pos=int(n_pos),
        tmax=int(tmax),
        model_fingerprint=mfp.hex(),
        tokenizer_fingerprint=tfp.hex(),
        adapter_fingerprint=afp.hex(),
        prefix_token_sha256=psha.hex(),
    )


def _validate_mkkv_wire_fast(
    blob: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
) -> _ValidatedPageMeta:
    """Validate MKKV v1/v2 wire header, descriptors, bounds, and finiteness WITHOUT FP32 expansion."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVRequestError("MKKV payload must be bytes", code="invalid_request")
    mv = memoryview(blob)
    total_len = len(mv)
    if total_len > MAX_PAGE_BYTES:
        raise MongrelKVRequestError(
            f"MKKV blob length {total_len} exceeds {MAX_PAGE_BYTES} bytes", code="invalid_request"
        )
    if total_len < _MKKV_HEADER_STRUCT.size:
        raise MongrelKVRequestError(
            f"MKKV blob truncated: {total_len} < {_MKKV_HEADER_STRUCT.size}-byte header",
            code="invalid_request",
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = _MKKV_HEADER_STRUCT.unpack_from(mv, 0)
    if magic != _MKKV_MAGIC:
        raise MongrelKVRequestError(
            f"MKKV magic mismatch: got {magic!r}, expected {_MKKV_MAGIC!r}", code="invalid_request"
        )
    if flags != 0:
        raise MongrelKVRequestError(f"Unsupported non-zero MKKV flags 0x{flags:04x}", code="invalid_request")
    if scope_id not in _WIRE_ID_TO_SCOPE:
        raise MongrelKVRequestError(f"Unknown MKKV scope_id {scope_id}", code="invalid_request")
    scope = _WIRE_ID_TO_SCOPE[scope_id]
    is_mla = scope_id == _SCOPE_ID_GENERIC_MLA
    is_generic_global = scope_id in (_SCOPE_ID_GENERIC_GLOBAL, _SCOPE_ID_GENERIC_MLA)
    if is_generic_global:
        if strict_bolt_geometry:
            raise MongrelKVRequestError(
                f"MKKV {scope} scope_id={scope_id} is rejected under strict_bolt_geometry",
                code="invalid_request",
            )
        if n_layers == 0 or n_layers > _MKKV_MAX_GENERIC_LAYERS:
            raise MongrelKVRequestError(
                f"MKKV {scope} n_layers ({n_layers}) must be in 1..={_MKKV_MAX_GENERIC_LAYERS}",
                code="invalid_request",
            )
        exp_layers: tuple[int, ...] | None = None
    else:
        exp_layers = _SCOPE_LAYERS[scope]
        if n_layers != len(exp_layers):
            raise MongrelKVRequestError(
                f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}",
                code="invalid_request",
            )
    if n_tokens == 0 or n_kv_heads == 0:
        raise MongrelKVRequestError(
            f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}",
            code="invalid_request",
        )
    if strict_bolt_geometry and n_kv_heads != _BOLT_KV_HEADS:
        raise MongrelKVRequestError(
            f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({_BOLT_KV_HEADS})",
            code="invalid_request",
        )

    if version == _MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = _KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise MongrelKVRequestError(
                f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}",
                code="invalid_request",
            )
        desc_struct = _MKKV_V1_DESC_STRUCT
    elif version == _MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = _KvQuantKind.BF16
        if quant_byte != _MKKV_QUANT_MIXED_V2:
            raise MongrelKVRequestError(
                f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF",
                code="invalid_request",
            )
        if group_size != 0:
            raise MongrelKVRequestError(
                f"MKKV v2 header group_size ({group_size}) must be 0",
                code="invalid_request",
            )
        desc_struct = _MKKV_V2_DESC_STRUCT
    else:
        raise MongrelKVRequestError(
            f"Unsupported MKKV version {version} (expected 1 or 2)", code="invalid_request"
        )

    pos = _MKKV_HEADER_STRUCT.size
    desc_size = desc_struct.size
    total_decoded_bytes = 0
    max_head_dim = _MKKV_MAX_HEAD_DIM
    max_decoded_bytes = _MKKV_MAX_DECODED_BYTES

    def _validate_tensor_bytes(t_mv: memoryview, s_mv: memoryview, quant: _KvQuantKind) -> None:
        if quant == _KvQuantKind.BF16:
            _validate_bf16_bytes_finite(t_mv, "MKKV BF16 payload")
            return
        _validate_f16_bytes_finite(s_mv, "MKKV scales")
        if quant == _KvQuantKind.INT8_G32:
            if _np is not None:
                scales_u16 = _np.frombuffer(s_mv, dtype="<u2")
                if _np.any((scales_u16 & _np.uint16(0x8000)) != 0):
                    raise MongrelKVRequestError("MKKV int8_g32 contains negative FP16 scale", code="invalid_request")
                q_i8 = _np.frombuffer(t_mv, dtype=_np.int8).reshape(-1, 32)
                if _np.any(q_i8 == _np.int8(-128)):
                    raise MongrelKVRequestError(
                        "MKKV int8_g32 contains non-canonical quantized value -128", code="invalid_request"
                    )
                zero_scales = scales_u16 == 0
                if _np.any(zero_scales) and _np.any(q_i8[zero_scales] != 0):
                    raise MongrelKVRequestError(
                        "MKKV int8_g32 has zero scale with non-zero quantized element", code="invalid_request"
                    )
            else:
                n_g = len(s_mv) // 2
                for g in range(n_g):
                    s_bits = struct.unpack_from("<H", s_mv, g * 2)[0]
                    if s_bits & 0x8000:
                        raise MongrelKVRequestError("MKKV int8_g32 contains negative FP16 scale", code="invalid_request")
                    grp = t_mv[g * 32 : (g + 1) * 32]
                    for b in grp:
                        if b == 0x80:
                            raise MongrelKVRequestError(
                                "MKKV int8_g32 contains non-canonical quantized value -128", code="invalid_request"
                            )
                        if s_bits == 0 and b != 0:
                            raise MongrelKVRequestError(
                                "MKKV int8_g32 has zero scale with non-zero quantized element", code="invalid_request"
                            )

    actual_layer_ids: list[int] = []
    prev_lid = -1
    for idx in range(int(n_layers)):
        if pos + desc_size > total_len:
            raise MongrelKVRequestError(
                f"MKKV truncated layer descriptor at index {idx}", code="invalid_request"
            )
        exp_lid = None if exp_layers is None else exp_layers[idx]
        exp_glob = True if is_generic_global else (exp_lid in _GLOBAL_LAYERS)
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = desc_struct.unpack_from(mv, pos)
            if is_glob_b > 1:
                raise MongrelKVRequestError(f"MKKV v1 invalid is_global byte {is_glob_b}", code="invalid_request")
            if res != 0:
                raise MongrelKVRequestError(
                    f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}", code="invalid_request"
                )
            if (is_glob_b == 1) != exp_glob:
                raise MongrelKVRequestError(
                    f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}",
                    code="invalid_request",
                )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = desc_struct.unpack_from(mv, pos)
            lq = _KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise MongrelKVRequestError(
                    f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}",
                    code="invalid_request",
                )
            if res0 != 0 or res1 != 0:
                raise MongrelKVRequestError(
                    f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})", code="invalid_request"
                )
        pos += desc_size

        if exp_lid is not None:
            if lid != exp_lid:
                raise MongrelKVRequestError(
                    f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}",
                    code="invalid_request",
                )
        else:
            if lid <= prev_lid or lid > 65534:
                raise MongrelKVRequestError(
                    f"MKKV {scope} layer[{idx}] id ({lid}) must be strictly increasing in 0..=65534",
                    code="invalid_request",
                )
            prev_lid = int(lid)
        actual_layer_ids.append(int(lid))
        if hd <= 0 or hd > max_head_dim:
            raise MongrelKVRequestError(
                f"Invalid MKKV head_dim {hd} (must be in 1..={max_head_dim})", code="invalid_request"
            )
        if strict_bolt_geometry:
            exp_hd = _BOLT_GLOBAL_HEAD_DIM if exp_glob else _BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKVRequestError(
                    f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}", code="invalid_request"
                )

        n_el = n_tokens * n_kv_heads * hd
        if lq == _KvQuantKind.BF16:
            exp_data_len, exp_scales_len = n_el * 2, 0
        else:
            if hd % 32 != 0:
                raise MongrelKVRequestError(
                    f"MKKV {lq.label} head_dim ({hd}) must be a multiple of 32", code="invalid_request"
                )
            exp_scales_len = (n_el // 32) * 2
            if lq == _KvQuantKind.INT8_G32:
                exp_data_len = n_el
            elif lq == _KvQuantKind.INT4_G32:
                if n_el % 2 != 0:
                    raise MongrelKVRequestError("MKKV int4_g32 element count must be even", code="invalid_request")
                exp_data_len = n_el // 2
            else:
                raise MongrelKVRequestError(f"Unsupported MKKV quant kind {lq!r}", code="invalid_request")

        exp_v_data = 0 if is_mla else exp_data_len
        exp_v_scales = 0 if is_mla else exp_scales_len
        if k_len != exp_data_len or v_len != exp_v_data:
            raise MongrelKVRequestError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected ({exp_data_len}/{exp_v_data})",
                code="invalid_request",
            )
        if ks_len != exp_scales_len or vs_len != exp_v_scales:
            raise MongrelKVRequestError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected ({exp_scales_len}/{exp_v_scales})",
                code="invalid_request",
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > total_len:
            raise MongrelKVRequestError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}",
                code="invalid_request",
            )
        planes = 1 if is_mla else 2
        total_decoded_bytes += n_el * planes * 4
        if total_decoded_bytes > max_decoded_bytes:
            raise MongrelKVRequestError(
                f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {max_decoded_bytes} bytes",
                code="invalid_request",
            )

        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len

        _validate_tensor_bytes(mv[k_start:v_start], mv[ks_start:vs_start], lq)
        if not is_mla:
            _validate_tensor_bytes(mv[v_start:ks_start], mv[vs_start:pos], lq)

    if pos != total_len:
        raise MongrelKVRequestError(
            f"MKKV trailing bytes after payload: {total_len - pos} unexpected byte(s)",
            code="invalid_request",
        )

    has_local = False if is_generic_global else any(lid not in _GLOBAL_LAYERS for lid in actual_layer_ids)
    return _ValidatedPageMeta(
        page_format="mkkv",
        n_tokens=int(n_tokens),
        n_layers=len(actual_layer_ids),
        has_local_swa=has_local,
        mkkv_layer_ids=tuple(actual_layer_ids),
        mkkv_is_mixed_v2=is_mixed_v2,
        mkkv_page_quant_label="mixed_v2" if is_mixed_v2 else page_quant.label,
        mkkv_n_kv_heads=int(n_kv_heads),
    )


def _validate_page_wire(blob: bytes | bytearray | memoryview) -> _ValidatedPageMeta:
    """Validate any MongrelKV wire blob WITHOUT CPU FP32 tensor expansion (MKKV, MHSP, and CHSP)."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVRequestError("MongrelKV payload must be bytes", code="invalid_request")
    mv = memoryview(blob)
    if len(mv) < 4:
        raise MongrelKVRequestError(
            f"MongrelKV payload truncated: {len(mv)} < 4 magic bytes", code="invalid_request"
        )
    magic = bytes(mv[:4])
    if magic == _MKKV_MAGIC:
        return _validate_mkkv_wire_fast(mv)
    if magic == _MHSP_MAGIC:
        return _validate_mhsp_wire_fast(mv)
    if magic == _CHSP_MAGIC:
        return _validate_chsp_wire_fast(mv)
    raise MongrelKVRequestError(f"invalid MongrelKV binary page magic {magic!r}", code="invalid_request")


@dataclass(frozen=True)
class StoredPage:
    tenant_id: str
    handle: str
    page_format: str
    sha256: str
    crc32: int
    n_tokens: int
    n_layers: int
    has_local_swa: bool
    blob: bytes = field(repr=False)
    model_fingerprint: str = ""
    tokenizer_fingerprint: str = ""
    adapter_fingerprint: str = ""
    prefix_token_sha256: str = ""
    n_pos: int = 0
    tmax: int = 0
    mkkv_layer_ids: tuple[int, ...] = ()
    mkkv_is_mixed_v2: bool = False
    mkkv_page_quant_label: str = ""
    mkkv_n_kv_heads: int = 0
    _b64_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False, hash=False)
    _b64_cache: list[str] = field(default_factory=list, repr=False, compare=False, hash=False)
    _store_ref: Any = field(default=None, repr=False, compare=False, hash=False)

    def meta(self) -> _ValidatedPageMeta:
        return _ValidatedPageMeta(
            page_format=self.page_format,
            n_tokens=self.n_tokens,
            n_layers=self.n_layers,
            has_local_swa=self.has_local_swa,
            mkkv_layer_ids=self.mkkv_layer_ids,
            mkkv_is_mixed_v2=self.mkkv_is_mixed_v2,
            mkkv_page_quant_label=self.mkkv_page_quant_label,
            mkkv_n_kv_heads=self.mkkv_n_kv_heads,
            n_pos=self.n_pos,
            tmax=self.tmax,
            model_fingerprint=self.model_fingerprint,
            tokenizer_fingerprint=self.tokenizer_fingerprint,
            adapter_fingerprint=self.adapter_fingerprint,
            prefix_token_sha256=self.prefix_token_sha256,
        )

    def b64_cached_bytes(self) -> int:
        return len(self._b64_cache[0]) if self._b64_cache else 0

    def b64(self) -> str:
        if self._b64_cache:
            return self._b64_cache[0]
        if self._store_ref is not None:
            st = self._store_ref()
            if st is not None:
                return st.get_b64(self)
        with self._b64_lock:
            if not self._b64_cache:
                self._b64_cache.append(base64.b64encode(self.blob).decode("ascii"))
        return self._b64_cache[0]


class MongrelKVPageStore:
    """Thread-safe, bounded, tenant-partitioned in-memory MongrelKV page store."""

    def __init__(self, max_bytes: int = DEFAULT_STORE_BYTES, max_entries: int = DEFAULT_STORE_ENTRIES):
        self.max_bytes = max(1, int(max_bytes))
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], StoredPage] = {}
        self._b64_bytes: dict[tuple[str, str], int] = {}
        self._cur_bytes = 0

    @property
    def cur_bytes(self) -> int:
        with self._lock:
            return self._cur_bytes

    def get_b64(self, stored: StoredPage) -> str:
        """Return base64 wire payload, charging cached `_b64_cache` bytes into `_cur_bytes` (F5)."""
        if stored._b64_cache:
            return stored._b64_cache[0]
        b64_len = ((len(stored.blob) + 2) // 3) * 4
        key = (stored.tenant_id, stored.handle)
        with self._lock:
            if stored._b64_cache:
                return stored._b64_cache[0]
            if self._entries.get(key) is stored and self._cur_bytes + b64_len <= self.max_bytes:
                encoded = base64.b64encode(stored.blob).decode("ascii")
                stored._b64_cache.append(encoded)
                self._b64_bytes[key] = len(encoded)
                self._cur_bytes += len(encoded)
                return encoded
        # If caching _b64_cache would breach max_bytes (or entry was evicted), return transient b64
        # without retaining it so _cur_bytes <= max_bytes remains a strict invariant.
        return base64.b64encode(stored.blob).decode("ascii")

    def put(
        self,
        *,
        tenant_id: str,
        handle: str,
        blob: bytes,
        expected_crc32: int | str | None = None,
        expected_sha256: str | None = None,
        max_page_bytes: int = MAX_PAGE_BYTES,
    ) -> tuple[int, StoredPage]:
        tenant_id = _validate_id(tenant_id, "tenant_id")
        handle = _validate_id(handle, "handle")
        cap = min(max(1, int(max_page_bytes)), MAX_PAGE_BYTES)
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            raise MongrelKVRequestError("page blob must be bytes", code="invalid_request")
        blob_bytes = blob if isinstance(blob, bytes) else bytes(blob)
        if not blob_bytes or len(blob_bytes) > cap:
            raise MongrelKVRequestError(
                f"page blob empty or exceeds maximum byte limit ({cap} bytes)",
                code="capacity_exceeded",
            )

        meta = _validate_page_wire(blob_bytes)
        sha = hashlib.sha256(blob_bytes).hexdigest()
        crc = zlib.crc32(blob_bytes) & 0xFFFFFFFF
        _verify_expected_digests(
            actual_sha256=sha,
            actual_crc32=crc,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            error_code="invalid_request",
        )

        stored = StoredPage(
            tenant_id=tenant_id,
            handle=handle,
            page_format=meta.page_format,
            sha256=sha,
            crc32=crc,
            n_tokens=meta.n_tokens,
            n_layers=meta.n_layers,
            has_local_swa=meta.has_local_swa,
            blob=blob_bytes,
            model_fingerprint=meta.model_fingerprint,
            tokenizer_fingerprint=meta.tokenizer_fingerprint,
            adapter_fingerprint=meta.adapter_fingerprint,
            prefix_token_sha256=meta.prefix_token_sha256,
            n_pos=meta.n_pos,
            tmax=meta.tmax,
            mkkv_layer_ids=meta.mkkv_layer_ids,
            mkkv_is_mixed_v2=meta.mkkv_is_mixed_v2,
            mkkv_page_quant_label=meta.mkkv_page_quant_label,
            mkkv_n_kv_heads=meta.mkkv_n_kv_heads,
            _store_ref=weakref.ref(self),
        )
        key = (tenant_id, handle)
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                if hmac.compare_digest(existing.sha256, stored.sha256):
                    return 200, existing
                raise MongrelKVRequestError(
                    f"page handle {handle!r} already exists for tenant with different SHA-256",
                    code="conflict",
                    status=409,
                )
            if len(self._entries) >= self.max_entries or self._cur_bytes + len(blob_bytes) > self.max_bytes:
                raise MongrelKVRequestError("MongrelKV page store capacity exceeded", code="capacity_exceeded", status=507)
            self._entries[key] = stored
            self._cur_bytes += len(blob_bytes)
            return 200, stored

    def get(self, tenant_id: str, handle: str) -> StoredPage | None:
        with self._lock:
            return self._entries.get((tenant_id, handle))

    def erase(self, tenant_id: str, handle: str) -> bool:
        with self._lock:
            key = (tenant_id, handle)
            old = self._entries.pop(key, None)
            if old is None:
                return False
            b64_sz = self._b64_bytes.pop(key, 0)
            self._cur_bytes = max(0, self._cur_bytes - (len(old.blob) + b64_sz))
            return True

    def list_for_tenant(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "handle": p.handle,
                    "format": p.page_format,
                    "sha256": p.sha256,
                    "crc32": f"{p.crc32:08x}",
                    "bytes": len(p.blob),
                    "n_tokens": p.n_tokens,
                    "n_layers": p.n_layers,
                }
                for (t, _h), p in sorted(self._entries.items())
                if t == tenant_id
            ]


def _validate_base_fp_dict(bf: Any) -> tuple[str, bool | None]:
    if not isinstance(bf, Mapping):
        raise MongrelKVRequestError("base_fingerprint must be a JSON object", code="security_violation")
    unknown = [k for k in bf if k not in _BASE_FP_ALLOWED_KEYS]
    if unknown:
        raise MongrelKVRequestError(
            f"unknown base_fingerprint key(s) rejected fail closed: {', '.join(sorted(unknown))}",
            code="security_violation",
        )
    schema = bf.get("schema")
    if schema is not None and schema not in ("mindfall.base_vo_fingerprint.v1", "mindfall.base_vo_fingerprint.v2"):
        raise MongrelKVRequestError(f"unsupported base_fingerprint schema: {schema!r}", code="security_violation")
    vo_basis = _check_hex64(bf.get("vo_basis_sha256"), "base_fingerprint.vo_basis_sha256")
    folded_raw = bf.get("is_oscar_rv_folded")
    if folded_raw is not None:
        if type(folded_raw) is not bool:
            raise MongrelKVRequestError(
                "base_fingerprint.is_oscar_rv_folded must be a strict JSON boolean",
                code="security_violation",
            )
    return vo_basis, folded_raw


def _normalize_fp_value(value: Any, label: str) -> str:
    if isinstance(value, (bytes, bytearray)):
        if len(value) != 32:
            raise MongrelKVRequestError(f"{label} bytes length {len(value)} != 32", code="security_violation")
        return bytes(value).hex()
    if not isinstance(value, str) or not value.strip():
        raise MongrelKVRequestError(f"{label} must be a non-empty string or 32 bytes", code="security_violation")
    stripped = value.strip()
    low = stripped.lower()
    return low if _HEX64_RE.match(low) else stripped


def _verify_meta_fingerprints_and_manifest(
    meta: _ValidatedPageMeta,
    policy: MongrelKVPolicy,
    manifest: Mapping[str, Any] | None = None,
    *,
    hmac_already_verified: bool = False,
) -> None:
    """Enforce manifest<->page cross-checks and model/tokenizer/adapter fingerprints without FP32 re-parse."""
    if manifest is not None:
        if not hmac_already_verified:
            canonical_manifest_signing_bytes(manifest)
        if meta.page_format == "mkkv":
            rep_k = manifest.get("representation_kind")
            if isinstance(rep_k, str) and rep_k and rep_k != "mongrel_kv":
                raise MongrelKVRequestError(
                    f"MongrelKV manifest representation_kind {rep_k!r} != 'mongrel_kv'",
                    code="security_violation",
                )
            raw_ls = manifest.get("layer_set")
            if raw_ls is not None and raw_ls != []:
                if not isinstance(raw_ls, list) or any(type(x) is not int for x in raw_ls):
                    raise MongrelKVRequestError(
                        "MongrelKV manifest layer_set must be a list of integers", code="security_violation"
                    )
                if tuple(raw_ls) != meta.mkkv_layer_ids:
                    raise MongrelKVRequestError(
                        "MongrelKV manifest layer_set does not match binary payload", code="security_violation"
                    )
            if meta.mkkv_is_mixed_v2:
                exp_quants, exp_dtype = ("mixed_v2",), "mixed_v2"
            elif meta.mkkv_page_quant_label == "bf16":
                exp_quants, exp_dtype = ("none", "bf16"), "bf16"
            elif meta.mkkv_page_quant_label == "int8_g32":
                exp_quants, exp_dtype = ("int8_g32",), "int8"
            else:
                exp_quants, exp_dtype = ("int4_g32",), "int4"
            mq = manifest.get("quantization")
            if isinstance(mq, str) and mq and mq not in exp_quants:
                raise MongrelKVRequestError(
                    f"MongrelKV manifest quantization {mq!r} not in {exp_quants!r}", code="security_violation"
                )
            md = manifest.get("dtype")
            if isinstance(md, str) and md and md != exp_dtype:
                raise MongrelKVRequestError(
                    f"MongrelKV manifest dtype {md!r} != {exp_dtype!r}", code="security_violation"
                )
            raw_shape = manifest.get("shape")
            if raw_shape is not None and raw_shape != []:
                exp_shape = [meta.n_layers, meta.n_tokens, meta.mkkv_n_kv_heads]
                if not isinstance(raw_shape, list) or any(type(x) is not int for x in raw_shape) or raw_shape != exp_shape:
                    raise MongrelKVRequestError(
                        f"MongrelKV manifest shape {raw_shape!r} != {exp_shape!r}", code="security_violation"
                    )
        elif meta.page_format in ("mhsp", "chsp"):
            if manifest.get("captured_token_origin") not in (None, 0):
                raise MongrelKVRequestError(
                    f"Hybrid manifest captured_token_origin must be 0, got {manifest.get('captured_token_origin')!r}",
                    code="security_violation",
                )
            exp_family = "qwen4" if meta.page_format == "mhsp" else "cascade"
            exp_rep = "qwen4_hybrid_state" if meta.page_format == "mhsp" else "cascade_hybrid_state"
            if manifest.get("family") is not None and manifest["family"] != exp_family:
                raise MongrelKVRequestError(
                    f"Hybrid manifest family {manifest['family']!r} != {exp_family!r}", code="security_violation"
                )
            rep_k = manifest.get("representation_kind")
            if isinstance(rep_k, str) and rep_k and rep_k != exp_rep:
                raise MongrelKVRequestError(
                    f"Hybrid manifest representation_kind {rep_k!r} != {exp_rep!r}", code="security_violation"
                )
            if manifest.get("n_pos") is not None:
                m_npos = manifest["n_pos"]
                if type(m_npos) is not int or m_npos != meta.n_pos:
                    raise MongrelKVRequestError(
                        f"Hybrid manifest n_pos {m_npos!r} != envelope {meta.n_pos}", code="security_violation"
                    )
            if manifest.get("tmax") is not None:
                m_tmax = manifest["tmax"]
                if type(m_tmax) is not int or m_tmax != meta.tmax:
                    raise MongrelKVRequestError(
                        f"Hybrid manifest tmax {m_tmax!r} != envelope {meta.tmax}", code="security_violation"
                    )
            if manifest.get("prefix_token_sha256") is not None:
                want_pt = _check_hex64(manifest["prefix_token_sha256"].strip() if isinstance(manifest["prefix_token_sha256"], str) else manifest["prefix_token_sha256"], "manifest.prefix_token_sha256")
                if not hmac.compare_digest(meta.prefix_token_sha256, want_pt):
                    raise MongrelKVRequestError(
                        "Hybrid manifest prefix_token_sha256 does not match envelope", code="security_violation"
                    )
            for mf_key, env_fp in (
                ("model_fingerprint", meta.model_fingerprint),
                ("tokenizer_fingerprint", meta.tokenizer_fingerprint),
                ("adapter_fingerprint", meta.adapter_fingerprint),
            ):
                mv_fp = manifest.get(mf_key)
                if mv_fp is not None:
                    if not isinstance(mv_fp, str):
                        raise MongrelKVRequestError(
                            f"Hybrid manifest {mf_key} must be a string", code="security_violation"
                        )
                    if mv_fp.strip():
                        got_fp = _check_hex64(mv_fp.strip(), f"manifest.{mf_key}")
                        if not hmac.compare_digest(env_fp, got_fp):
                            raise MongrelKVRequestError(
                                f"Hybrid manifest {mf_key} does not match envelope", code="security_violation"
                            )

    if meta.page_format in ("mhsp", "chsp"):
        if policy.expected_model_fingerprint:
            want_m = _check_hex64(policy.expected_model_fingerprint, "expected_model_fingerprint")
            if not hmac.compare_digest(meta.model_fingerprint, want_m):
                raise MongrelKVRequestError("hybrid page model_fingerprint mismatch", code="security_violation")
            if isinstance(manifest, Mapping) and manifest.get("model_fingerprint") is not None:
                got_m = _check_hex64(manifest.get("model_fingerprint"), "manifest.model_fingerprint")
                if not hmac.compare_digest(got_m, want_m):
                    raise MongrelKVRequestError("manifest model_fingerprint mismatch", code="security_violation")
        if policy.expected_tokenizer_fingerprint:
            want_t = _check_hex64(policy.expected_tokenizer_fingerprint, "expected_tokenizer_fingerprint")
            if not hmac.compare_digest(meta.tokenizer_fingerprint, want_t):
                raise MongrelKVRequestError("hybrid page tokenizer_fingerprint mismatch", code="security_violation")
        if policy.expected_adapter_fingerprint:
            want_a = _check_hex64(policy.expected_adapter_fingerprint, "expected_adapter_fingerprint")
            if not hmac.compare_digest(meta.adapter_fingerprint, want_a):
                raise MongrelKVRequestError("hybrid page adapter_fingerprint mismatch", code="security_violation")
        return

    # Attention-only MKKV pages carry no inline envelope fingerprints: require matching manifest values.
    if policy.expected_model_fingerprint:
        want_m = _check_hex64(policy.expected_model_fingerprint, "expected_model_fingerprint")
        if not isinstance(manifest, Mapping) or manifest.get("model_fingerprint") is None:
            raise MongrelKVRequestError(
                "expected_model_fingerprint requires manifest model_fingerprint for MKKV pages",
                code="security_violation",
            )
        got_m = _check_hex64(manifest.get("model_fingerprint"), "manifest.model_fingerprint")
        if not hmac.compare_digest(got_m, want_m):
            raise MongrelKVRequestError("manifest model_fingerprint mismatch", code="security_violation")
    if policy.expected_tokenizer_fingerprint:
        want_tok = _normalize_fp_value(policy.expected_tokenizer_fingerprint, "expected_tokenizer_fingerprint")
        got_tok = manifest.get("tokenizer_fingerprint") if isinstance(manifest, Mapping) else None
        if not isinstance(got_tok, str) or not got_tok.strip():
            raise MongrelKVRequestError("MongrelKV page missing tokenizer_fingerprint in manifest", code="security_violation")
        if not hmac.compare_digest(_normalize_fp_value(got_tok, "manifest.tokenizer_fingerprint"), want_tok):
            raise MongrelKVRequestError("MongrelKV tokenizer_fingerprint mismatch", code="security_violation")
    if policy.expected_adapter_fingerprint:
        want_adp = _normalize_fp_value(policy.expected_adapter_fingerprint, "expected_adapter_fingerprint")
        got_adp = manifest.get("adapter_fingerprint") if isinstance(manifest, Mapping) else None
        if not isinstance(got_adp, str) or not got_adp.strip():
            raise MongrelKVRequestError("MongrelKV page missing adapter_fingerprint in manifest", code="security_violation")
        if not hmac.compare_digest(_normalize_fp_value(got_adp, "manifest.adapter_fingerprint"), want_adp):
            raise MongrelKVRequestError("MongrelKV adapter_fingerprint mismatch", code="security_violation")


@dataclass(frozen=True)
class _CachedManifestBundle:
    manifest_dict: dict[str, Any] | None
    observed_sp: str
    observed_bf: str
    observed_folded: bool | None
    observed_origin: int
    hmac_verified: bool
    has_raw_binding: bool
    raw_path: str
    raw_sha256: str


@dataclass(frozen=True)
class _CachedImmutablePathEntry:
    matched_dir: str
    page_meta: _ValidatedPageMeta
    page_sha: str
    page_crc: int
    bundle: _CachedManifestBundle


class _DiskPageVerificationCache:
    """Thread-safe bounded LRU for TOCTOU-safe digest verification + opt-in immutable path caching."""

    def __init__(self, max_entries: int = 256):
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._digest_meta: OrderedDict[tuple[str, int], _ValidatedPageMeta] = OrderedDict()
        self._bundle_digest: OrderedDict[tuple[str, int, str, bool, str], _CachedManifestBundle] = OrderedDict()
        self._immutable_path: OrderedDict[tuple[tuple[str, ...], str, bool, str], _CachedImmutablePathEntry] = OrderedDict()
        self.digest_hits = 0
        self.digest_misses = 0
        self.bundle_hits = 0
        self.bundle_misses = 0
        self.immutable_hits = 0
        self.immutable_misses = 0

    def get_meta(self, key: tuple[str, int]) -> _ValidatedPageMeta | None:
        with self._lock:
            val = self._digest_meta.get(key)
            if val is None:
                self.digest_misses += 1
                return None
            self._digest_meta.move_to_end(key)
            self.digest_hits += 1
            return val

    def put_meta(self, key: tuple[str, int], val: _ValidatedPageMeta) -> None:
        with self._lock:
            self._digest_meta[key] = val
            self._digest_meta.move_to_end(key)
            while len(self._digest_meta) > self.max_entries:
                self._digest_meta.popitem(last=False)

    def get_bundle(self, key: tuple[str, int, str, bool, str]) -> _CachedManifestBundle | None:
        with self._lock:
            val = self._bundle_digest.get(key)
            if val is None:
                self.bundle_misses += 1
                return None
            self._bundle_digest.move_to_end(key)
            self.bundle_hits += 1
            return val

    def put_bundle(self, key: tuple[str, int, str, bool, str], val: _CachedManifestBundle) -> None:
        with self._lock:
            self._bundle_digest[key] = val
            self._bundle_digest.move_to_end(key)
            while len(self._bundle_digest) > self.max_entries:
                self._bundle_digest.popitem(last=False)

    def get_immutable(self, key: tuple[tuple[str, ...], str, bool, str]) -> _CachedImmutablePathEntry | None:
        with self._lock:
            val = self._immutable_path.get(key)
            if val is None:
                self.immutable_misses += 1
                return None
            self._immutable_path.move_to_end(key)
            self.immutable_hits += 1
            return val

    def put_immutable(self, key: tuple[tuple[str, ...], str, bool, str], val: _CachedImmutablePathEntry) -> None:
        with self._lock:
            self._immutable_path[key] = val
            self._immutable_path.move_to_end(key)
            while len(self._immutable_path) > self.max_entries:
                self._immutable_path.popitem(last=False)

    def invalidate(self, path: str | None = None) -> None:
        with self._lock:
            if path is None:
                self._digest_meta.clear()
                self._bundle_digest.clear()
                self._immutable_path.clear()
            else:
                drop_keys = [k for k in self._immutable_path if k[1] == path]
                for k in drop_keys:
                    self._immutable_path.pop(k, None)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "digest_hits": self.digest_hits,
                "digest_misses": self.digest_misses,
                "bundle_hits": self.bundle_hits,
                "bundle_misses": self.bundle_misses,
                "immutable_hits": self.immutable_hits,
                "immutable_misses": self.immutable_misses,
                "digest_entries": len(self._digest_meta),
                "bundle_entries": len(self._bundle_digest),
                "immutable_entries": len(self._immutable_path),
            }

    def reset_stats(self) -> None:
        with self._lock:
            self.digest_hits = 0
            self.digest_misses = 0
            self.bundle_hits = 0
            self.bundle_misses = 0
            self.immutable_hits = 0
            self.immutable_misses = 0


_DISK_PAGE_CACHE = _DiskPageVerificationCache()


def invalidate_disk_page_cache(path: str | None = None) -> None:
    """Invalidate cached disk page metadata/bundle/immutable entries (all or a specific path)."""
    _DISK_PAGE_CACHE.invalidate(path)


def get_disk_page_cache_stats() -> dict[str, int]:
    """Return thread-safe hit/miss/size statistics for the disk page verification cache."""
    return _DISK_PAGE_CACHE.stats()


def reset_disk_page_cache_stats() -> None:
    """Reset disk page verification cache hit/miss counters."""
    _DISK_PAGE_CACHE.reset_stats()


def _enforce_policy_on_verified_bundle(
    policy: MongrelKVPolicy,
    page_meta: _ValidatedPageMeta,
    page_sha: str,
    page_crc: int,
    bundle: _CachedManifestBundle,
    *,
    expected_crc32: int | str | None,
    expected_sha256: str | None,
) -> None:
    if policy.manifest_required and bundle.manifest_dict is None:
        raise MongrelKVRequestError(
            "manifest provenance is required by policy (manifest-less page rejected fail closed)",
            code="security_violation",
        )
    if policy.require_system_prompt_sha256 and not bundle.observed_sp:
        raise MongrelKVRequestError("manifest missing required system_prompt_sha256", code="security_violation")
    if policy.expected_system_prompt_sha256:
        want_sp = _check_hex64(policy.expected_system_prompt_sha256, "expected_system_prompt_sha256")
        if not bundle.observed_sp or not hmac.compare_digest(bundle.observed_sp, want_sp):
            raise MongrelKVRequestError("MongrelKV system_prompt_sha256 mismatch", code="security_violation")
    if policy.require_base_fingerprint and not bundle.observed_bf:
        raise MongrelKVRequestError("manifest missing required base_fingerprint.vo_basis_sha256", code="security_violation")
    if policy.expected_base_fingerprint:
        want_bf = _check_hex64(policy.expected_base_fingerprint, "expected_base_fingerprint")
        if not bundle.observed_bf or not hmac.compare_digest(bundle.observed_bf, want_bf):
            raise MongrelKVRequestError("MongrelKV base_fingerprint mismatch", code="security_violation")
    if policy.expected_is_oscar_rv_folded is not None:
        if bundle.observed_folded is None or bundle.observed_folded != policy.expected_is_oscar_rv_folded:
            raise MongrelKVRequestError(
                "manifest is_oscar_rv_folded does not match policy", code="security_violation"
            )
    _verify_expected_digests(
        actual_sha256=page_sha,
        actual_crc32=page_crc,
        expected_crc32=expected_crc32,
        expected_sha256=expected_sha256,
        error_code="security_violation",
    )
    _verify_meta_fingerprints_and_manifest(
        page_meta, policy, bundle.manifest_dict, hmac_already_verified=bundle.hmac_verified
    )


def _load_and_verify_from_dir(
    policy: MongrelKVPolicy,
    req_path: str,
    *,
    expected_crc32: int | str | None,
    expected_sha256: str | None,
) -> tuple[str, bytes, _ValidatedPageMeta, str, int, str, str, int]:
    if not policy.allowed_dirs:
        raise MongrelKVRequestError(
            "MongrelKV disk loading is disabled; start server with --enable-mongrel-kv-dir",
            code="security_violation",
        )
    hmac_active = policy.require_hmac or policy.hmac_key is not None
    if hmac_active and not policy.hmac_key:
        raise MongrelKVRequestError("empty HMAC key rejected fail closed", code="security_violation")
    hmac_fp = hashlib.sha256(policy.hmac_key).hexdigest() if (hmac_active and policy.hmac_key) else ""

    # Opt-in immutable path cache (default False): skips disk reads & re-hashing ONLY when explicitly enabled.
    imm_key = (tuple(policy.allowed_dirs), req_path, bool(hmac_active), hmac_fp)
    if policy.immutable_page_cache:
        imm = _DISK_PAGE_CACHE.get_immutable(imm_key)
        if imm is not None:
            _enforce_policy_on_verified_bundle(
                policy, imm.page_meta, imm.page_sha, imm.page_crc, imm.bundle,
                expected_crc32=expected_crc32, expected_sha256=expected_sha256,
            )
            return (
                imm.matched_dir,
                b"",
                imm.page_meta,
                imm.page_sha,
                imm.page_crc,
                imm.bundle.observed_sp,
                imm.bundle.observed_bf,
                imm.bundle.observed_origin,
            )

    # Default TOCTOU-safe path: always read via confined openat(O_NOFOLLOW|O_NONBLOCK) and hash current bytes.
    matched_dir = ""
    blob: bytes | None = None
    last_err: MongrelKVRequestError | None = None
    for d in policy.allowed_dirs:
        try:
            blob = _read_confined_single_dir(d, req_path, MAX_PAGE_BYTES)
            matched_dir = d
            break
        except FileNotFoundError:
            continue
        except MongrelKVRequestError as exc:
            last_err = exc
    if blob is None:
        if last_err is not None:
            raise last_err
        raise MongrelKVRequestError(f"MongrelKV page not found in allowed directories: {req_path}", code="invalid_request")

    page_sha = hashlib.sha256(blob).hexdigest()
    page_crc = zlib.crc32(blob) & 0xFFFFFFFF

    # Digest-keyed metadata cache: skips redundant wire parse when exact (sha256, crc32) was already validated.
    meta_key = (page_sha, page_crc)
    page_meta = _DISK_PAGE_CACHE.get_meta(meta_key)
    if page_meta is None:
        page_meta = _validate_page_wire(blob)
        _DISK_PAGE_CACHE.put_meta(meta_key, page_meta)

    # Load optional/mandatory sidecar manifest confined to the SAME allowed directory.
    manifest_raw: bytes | None = None
    for cand in (_strip_ext(req_path) + ".manifest.json", req_path + ".manifest.json"):
        try:
            manifest_raw = _read_confined_single_dir(matched_dir, cand, MAX_MANIFEST_BYTES)
            break
        except FileNotFoundError:
            continue

    if policy.manifest_required and manifest_raw is None:
        raise MongrelKVRequestError(
            "manifest provenance is required by policy (manifest-less page rejected fail closed)",
            code="security_violation",
        )

    bundle: _CachedManifestBundle | None = None
    if manifest_raw is None:
        bundle = _CachedManifestBundle(
            manifest_dict=None,
            observed_sp="",
            observed_bf="",
            observed_folded=None,
            observed_origin=0,
            hmac_verified=False,
            has_raw_binding=False,
            raw_path="",
            raw_sha256="",
        )
    else:
        manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
        bkey = (page_sha, page_crc, manifest_sha, bool(hmac_active), hmac_fp)
        cached_bundle = _DISK_PAGE_CACHE.get_bundle(bkey)
        if cached_bundle is not None:
            if cached_bundle.has_raw_binding:
                try:
                    raw_sidecar_bytes = _read_confined_single_dir(matched_dir, cached_bundle.raw_path, MAX_PAGE_BYTES)
                except FileNotFoundError:
                    raise MongrelKVRequestError(
                        "manifest declares content_hash/checksum but .raw sidecar is missing (fail closed)",
                        code="security_violation",
                    ) from None
                got_raw = hashlib.sha256(raw_sidecar_bytes).hexdigest()
                if not hmac.compare_digest(got_raw, cached_bundle.raw_sha256):
                    raise MongrelKVRequestError(
                        "manifest content_hash does not match .raw sidecar", code="security_violation"
                    )
            bundle = cached_bundle
        else:
            manifest_dict = _parse_strict_json_object(manifest_raw, "sidecar manifest")
            _validate_closed_manifest(manifest_dict)

            # enable_thinking MUST be absent, None, or strict boolean False.
            et = manifest_dict.get("enable_thinking")
            if et is not None and (type(et) is not bool or et is not False):
                raise MongrelKVRequestError(
                    "manifest enable_thinking must be absent, null, or false", code="security_violation"
                )

            observed_origin = 0
            cto = manifest_dict.get("captured_token_origin")
            if cto is not None:
                if type(cto) is not int or cto < 0 or cto > 0xFFFFFFFF:
                    raise MongrelKVRequestError(
                        "manifest captured_token_origin must be an integer in [0, 2^32 - 1]",
                        code="security_violation",
                    )
                observed_origin = cto

            hmac_verified = False
            if hmac_active:
                verify_manifest_hmac(manifest_dict, policy.hmac_key)
                hmac_verified = True

            observed_sp = ""
            if manifest_dict.get("system_prompt_sha256") is not None:
                observed_sp = _check_hex64(manifest_dict["system_prompt_sha256"], "manifest.system_prompt_sha256")

            # Page base_fingerprint MUST come exclusively from the authenticated nested manifest object
            # (spec/SECURITY.md section 2.2: NEVER read untrusted page-dir mindfall_base_fingerprint.json).
            observed_bf = ""
            observed_folded: bool | None = None
            if manifest_dict.get("base_fingerprint") is not None:
                observed_bf, observed_folded = _validate_base_fp_dict(manifest_dict["base_fingerprint"])

            # Mandatory Page-Digest Binding under HMAC + .raw verification whenever content_hash/checksum declared.
            ch_raw = manifest_dict.get("content_hash")
            chk_raw = manifest_dict.get("checksum")
            if ch_raw is not None and not isinstance(ch_raw, str):
                raise MongrelKVRequestError("manifest.content_hash must be a string", code="security_violation")
            if chk_raw is not None and not isinstance(chk_raw, str):
                raise MongrelKVRequestError("manifest.checksum must be a string", code="security_violation")
            has_ch = isinstance(ch_raw, str) and bool(ch_raw.strip())
            has_chk = isinstance(chk_raw, str) and bool(chk_raw.strip())
            if hmac_active and (not has_ch or not has_chk):
                raise MongrelKVRequestError(
                    "authenticated HMAC manifest must carry non-empty content_hash and checksum bound to .raw and page",
                    code="security_violation",
                )
            has_raw_binding = has_ch or has_chk
            raw_path = ""
            raw_sha256 = ""
            if has_raw_binding:
                raw_path = _strip_ext(req_path) + ".raw"
                try:
                    raw_sidecar_bytes = _read_confined_single_dir(matched_dir, raw_path, MAX_PAGE_BYTES)
                except FileNotFoundError:
                    raise MongrelKVRequestError(
                        "manifest declares content_hash/checksum but .raw sidecar is missing (fail closed)",
                        code="security_violation",
                    ) from None
                raw_sha256 = hashlib.sha256(raw_sidecar_bytes).hexdigest()
                if has_ch:
                    want_raw = _check_hex64(ch_raw.strip(), "manifest.content_hash")
                    if not hmac.compare_digest(raw_sha256, want_raw):
                        raise MongrelKVRequestError(
                            "manifest content_hash does not match .raw sidecar", code="security_violation"
                        )
                if has_chk:
                    want_chk = _check_hex64(chk_raw.strip(), "manifest.checksum")
                    comb_h = hashlib.sha256()
                    comb_h.update(raw_sidecar_bytes)
                    comb_h.update(b"\x01")
                    comb_h.update(blob)
                    if not hmac.compare_digest(comb_h.hexdigest(), want_chk):
                        raise MongrelKVRequestError(
                            "manifest combined checksum SHA256(raw || 0x01 || page) mismatch", code="security_violation"
                        )
            bundle = _CachedManifestBundle(
                manifest_dict=manifest_dict,
                observed_sp=observed_sp,
                observed_bf=observed_bf,
                observed_folded=observed_folded,
                observed_origin=observed_origin,
                hmac_verified=hmac_verified,
                has_raw_binding=has_raw_binding,
                raw_path=raw_path,
                raw_sha256=raw_sha256,
            )
            _DISK_PAGE_CACHE.put_bundle(bkey, bundle)

    _enforce_policy_on_verified_bundle(
        policy, page_meta, page_sha, page_crc, bundle,
        expected_crc32=expected_crc32, expected_sha256=expected_sha256,
    )
    if policy.immutable_page_cache:
        _DISK_PAGE_CACHE.put_immutable(
            imm_key,
            _CachedImmutablePathEntry(
                matched_dir=matched_dir,
                page_meta=page_meta,
                page_sha=page_sha,
                page_crc=page_crc,
                bundle=bundle,
            ),
        )
    return (
        matched_dir,
        blob,
        page_meta,
        page_sha,
        page_crc,
        bundle.observed_sp,
        bundle.observed_bf,
        bundle.observed_origin,
    )


def _check_effort_disabled(val: Any, label: str) -> None:
    if val is None:
        return
    if type(val) is bool:
        if val is False:
            return
        raise MongrelKVRequestError(
            f"{label}={val!r} is incompatible with MongrelKV prefilled pages", code="security_violation"
        )
    if isinstance(val, str) and val.strip().lower() in _OFF_EFFORT_VALUES:
        return
    raise MongrelKVRequestError(
        f"{label}={val!r} is incompatible with MongrelKV prefilled pages (must be off/none/disabled)",
        code="security_violation",
    )


def _enforce_no_thinking_request(req: Mapping[str, Any]) -> None:
    """Fail closed on every thinking / reasoning / effort / budget control supported by Project Maya."""
    if "enable_thinking" in req and req["enable_thinking"] is not None:
        et = req["enable_thinking"]
        if type(et) is not bool or et is not False:
            raise MongrelKVRequestError(
                f"enable_thinking={et!r} is incompatible with MongrelKV prefilled pages (must be false or absent)",
                code="security_violation",
            )
    if "preserve_thinking" in req and req["preserve_thinking"] is not None:
        pt = req["preserve_thinking"]
        if type(pt) is not bool or pt is not False:
            raise MongrelKVRequestError(
                f"preserve_thinking={pt!r} is incompatible with MongrelKV prefilled pages",
                code="security_violation",
            )
    if "thinking_mode" in req and req["thinking_mode"] is not None:
        _check_effort_disabled(req["thinking_mode"], "thinking_mode")

    def _check_thinking_val(th: Any, label: str) -> None:
        if th is None:
            return
        if type(th) is bool:
            if th is not False:
                raise MongrelKVRequestError(
                    f"{label}=true is incompatible with MongrelKV prefilled pages", code="security_violation"
                )
        elif isinstance(th, Mapping):
            ttype = th.get("type")
            if not isinstance(ttype, str) or ttype.strip().lower() != "disabled":
                raise MongrelKVRequestError(
                    f"{label}.type={ttype!r} is incompatible with MongrelKV prefilled pages (must be 'disabled')",
                    code="security_violation",
                )
            bt = th.get("budget_tokens")
            if bt is not None and (type(bt) is not int or bt != 0):
                raise MongrelKVRequestError(
                    f"{label}.budget_tokens={bt!r} is incompatible with MongrelKV prefilled pages",
                    code="security_violation",
                )
        else:
            raise MongrelKVRequestError(
                f"{label}={th!r} is incompatible with MongrelKV prefilled pages", code="security_violation"
            )

    def _check_reasoning_val(rsn: Any, label: str) -> None:
        if rsn is None:
            return
        if type(rsn) is bool:
            if rsn is not False:
                raise MongrelKVRequestError(
                    f"{label}=true is incompatible with MongrelKV prefilled pages", code="security_violation"
                )
            return
        if not isinstance(rsn, Mapping) or not rsn:
            raise MongrelKVRequestError(
                f"{label}={rsn!r} is incompatible with MongrelKV prefilled pages", code="security_violation"
            )
        en = rsn.get("enabled")
        if en is not None and (type(en) is not bool or en is not False):
            raise MongrelKVRequestError(
                f"{label}.enabled={en!r} is incompatible with MongrelKV prefilled pages", code="security_violation"
            )
        if "effort" in rsn:
            _check_effort_disabled(rsn["effort"], f"{label}.effort")
        for bk in ("max_tokens", "budget_tokens"):
            if bk in rsn and rsn[bk] is not None:
                bv = rsn[bk]
                if type(bv) is not int or bv != 0:
                    raise MongrelKVRequestError(
                        f"{label}.{bk}={bv!r} is incompatible with MongrelKV prefilled pages",
                        code="security_violation",
                    )

    def _check_output_config(oc: Any, label: str) -> None:
        if oc is None:
            return
        if not isinstance(oc, Mapping):
            raise MongrelKVRequestError(f"{label} must be a JSON object", code="security_violation")
        if "effort" in oc:
            _check_effort_disabled(oc["effort"], f"{label}.effort")

    ctk = req.get("chat_template_kwargs")
    if ctk is not None:
        if not isinstance(ctk, Mapping):
            raise MongrelKVRequestError("chat_template_kwargs must be a JSON object", code="security_violation")
        if "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
            cet = ctk["enable_thinking"]
            if type(cet) is not bool or cet is not False:
                raise MongrelKVRequestError(
                    f"chat_template_kwargs.enable_thinking={cet!r} is incompatible with MongrelKV pages",
                    code="security_violation",
                )
        if "preserve_thinking" in ctk and ctk["preserve_thinking"] is not None:
            cpt = ctk["preserve_thinking"]
            if type(cpt) is not bool or cpt is not False:
                raise MongrelKVRequestError(
                    f"chat_template_kwargs.preserve_thinking={cpt!r} is incompatible with MongrelKV pages",
                    code="security_violation",
                )
        for ek in ("reasoning_effort", "effort", "effort_name", "thinking_mode"):
            if ek in ctk:
                _check_effort_disabled(ctk[ek], f"chat_template_kwargs.{ek}")
        if "thinking" in ctk:
            _check_thinking_val(ctk["thinking"], "chat_template_kwargs.thinking")
        if "reasoning" in ctk:
            _check_reasoning_val(ctk["reasoning"], "chat_template_kwargs.reasoning")
        if "output_config" in ctk:
            _check_output_config(ctk["output_config"], "chat_template_kwargs.output_config")
        for bk in _THINKING_BUDGET_KEYS:
            if bk in ctk and ctk[bk] is not None:
                bv = ctk[bk]
                if type(bv) is not int or bv != 0:
                    raise MongrelKVRequestError(
                        f"chat_template_kwargs.{bk}={bv!r} is incompatible with MongrelKV prefilled pages",
                        code="security_violation",
                    )

    if "thinking" in req:
        _check_thinking_val(req["thinking"], "thinking")
    if "reasoning" in req:
        _check_reasoning_val(req["reasoning"], "reasoning")

    for ek in ("reasoning_effort", "effort", "effort_name"):
        if ek in req:
            _check_effort_disabled(req[ek], ek)

    if "output_config" in req:
        _check_output_config(req["output_config"], "output_config")

    for bk in _THINKING_BUDGET_KEYS:
        if bk in req and req[bk] is not None:
            bv = req[bk]
            if type(bv) is not int or bv != 0:
                raise MongrelKVRequestError(
                    f"{bk}={bv!r} is incompatible with MongrelKV prefilled pages (must be 0 or absent)",
                    code="security_violation",
                )


def _enforce_no_multimodal_request(req: Mapping[str, Any]) -> None:
    if req.get("images") or req.get("image") or req.get("audio") or req.get("video"):
        raise MongrelKVRequestError(
            "multimodal attachments cannot be combined with MongrelKV page hydration",
            code="invalid_request",
        )
    for list_key in ("messages", "input"):
        items = req.get(list_key)
        if not isinstance(items, list):
            continue
        for msg in items:
            if not isinstance(msg, Mapping):
                continue
            if msg.get("images") or msg.get("image") or msg.get("audio") or msg.get("video"):
                raise MongrelKVRequestError(
                    "multimodal attachments cannot be combined with MongrelKV page hydration",
                    code="invalid_request",
                )
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    ptype = str(part.get("type") or "").lower()
                    if ptype in _MEDIA_PART_TYPES or any(
                        part.get(k) is not None for k in ("image_url", "image", "input_image", "video_url", "audio", "input_audio")
                    ):
                        raise MongrelKVRequestError(
                            f"multimodal content part {ptype or 'media'!r} cannot be combined with MongrelKV pages",
                            code="invalid_request",
                        )


def _extract_text_blocks(content: Any, label: str, *, allow_input_text: bool = True) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        valid_types = ("text", "input_text") if allow_input_text else ("text",)
        frags: list[str] = []
        for item in content:
            if not isinstance(item, Mapping) or item.get("type") not in valid_types or not isinstance(item.get("text"), str):
                raise MongrelKVRequestError(
                    f"{label} must contain only text blocks for MongrelKV system_prompt_sha256 verification",
                    code="security_violation",
                )
            frags.append(item["text"])
        return "".join(frags)
    raise MongrelKVRequestError(
        f"{label} must be a string or list of text blocks for MongrelKV verification",
        code="security_violation",
    )


def _extract_effective_system_prompt(req: Mapping[str, Any], endpoint: str | None) -> str:
    ep = (endpoint or "").lower()
    if ep == "anthropic":
        parts: list[str] = []
        if req.get("system") is not None:
            parts.append(_extract_text_blocks(req.get("system"), "system", allow_input_text=False))
        msgs = req.get("messages")
        if isinstance(msgs, list):
            for i, msg in enumerate(msgs):
                if isinstance(msg, Mapping) and msg.get("role") == "system":
                    parts.append(_extract_text_blocks(msg.get("content"), f"messages[{i}].content", allow_input_text=False))
        return "\n".join(parts)
    if ep == "responses":
        parts = []
        instr = req.get("instructions")
        if instr not in (None, ""):
            parts.append(_extract_text_blocks(instr, "instructions", allow_input_text=True))
        items = req.get("input")
        if isinstance(items, list):
            for i, item in enumerate(items):
                if isinstance(item, Mapping) and item.get("role") in ("system", "developer"):
                    parts.append(_extract_text_blocks(item.get("content"), f"input[{i}].content", allow_input_text=True))
        return "\n".join(parts)
    parts = []
    msgs = req.get("messages")
    if isinstance(msgs, list):
        for i, msg in enumerate(msgs):
            if isinstance(msg, Mapping) and msg.get("role") in ("system", "developer"):
                parts.append(_extract_text_blocks(msg.get("content"), f"messages[{i}].content", allow_input_text=True))
    return "\n".join(parts)


def has_mongrelkv_request_fields(req: Mapping[str, Any]) -> bool:
    return any(req.get(k) is not None for k in _MONGRELKV_REQ_KEYS)


def engine_supports_mongrelkv(engine_info: Mapping[str, Any] | None) -> bool:
    """Return True iff the active engine advertised exact ``INFO mongrel_kv=1``."""
    if not isinstance(engine_info, Mapping):
        return False
    raw = engine_info.get("mongrel_kv")
    if isinstance(raw, bool):
        return False
    if isinstance(raw, int):
        return raw == 1
    if isinstance(raw, str):
        return raw.strip() == "1"
    return False


def validate_and_prepare_request(
    req: dict[str, Any],
    *,
    policy: MongrelKVPolicy,
    store: MongrelKVPageStore | None,
    engine_info: Mapping[str, Any] | None,
    endpoint: str | None = None,
) -> dict[str, Any] | None:
    """Validate MongrelKV request fields before generation starts.

    Zero overhead when no MongrelKV fields are present on `req` (only escapes caller `cache_salt`
    beginning with `mongrelkv:` per spec/SECURITY.md section 5).
    Returns normalized engine handoff metadata dict when a MongrelKV page is attached, or None.
    Raises MongrelKVRequestError (subclass of ValueError -> HTTP 400) on any violation.
    """
    if not has_mongrelkv_request_fields(req):
        cs = req.get("cache_salt")
        if cs is not None:
            if not isinstance(cs, str) or "\x00" in cs:
                raise MongrelKVRequestError("cache_salt must be a string without NUL bytes", code="invalid_request")
            if cs.startswith("mongrelkv:"):
                req["cache_salt"] = escape_standard_cache_salt(cs)
        return None

    if not policy.enabled:
        raise MongrelKVRequestError(
            "MongrelKV is disabled; start server with --enable-mongrel-kv-dir",
            code="security_violation",
        )

    _enforce_no_thinking_request(req)
    _enforce_no_multimodal_request(req)

    page_path = req.get("mongrel_kv_page_path")
    if page_path is None:
        page_path = req.get("mongrel_kv_page")
    h1 = req.get("mongrel_kv_page_handle")
    h2 = req.get("mongrelkv_page_handle")
    if h1 is not None and h2 is not None and h1 != h2:
        raise MongrelKVRequestError("conflicting mongrel_kv_page_handle and mongrelkv_page_handle")
    handle = h1 if h1 is not None else h2
    b64 = req.get("mongrel_kv_v2_b64")
    if b64 is None:
        b64 = req.get("mongrelkv_v2_b64")

    sources = sum(1 for x in (page_path, handle, b64) if x is not None)
    if sources == 0:
        raise MongrelKVRequestError(
            "MongrelKV request options require mongrel_kv_page_path, mongrel_kv_page_handle, or mongrel_kv_v2_b64"
        )
    if sources > 1:
        raise MongrelKVRequestError(
            "specify only one of mongrel_kv_page_path, mongrel_kv_page_handle, or mongrel_kv_v2_b64"
        )

    pos_offset = req.get("mongrel_kv_pos_offset", 0)
    if type(pos_offset) is not int or pos_offset < 0 or pos_offset > 0xFFFFFFFF:
        raise MongrelKVRequestError("mongrel_kv_pos_offset must be a non-negative 32-bit integer")

    tenant = _validate_id(req.get("mongrel_kv_tenant", "default"), "mongrel_kv_tenant")
    exp_crc32 = req.get("mongrel_kv_crc32")
    if exp_crc32 is not None and not (isinstance(exp_crc32, (int, str)) and type(exp_crc32) is not bool):
        raise MongrelKVRequestError("mongrel_kv_crc32 must be an integer or 8-hex string")
    exp_sha256 = req.get("mongrel_kv_sha256")
    if exp_sha256 is not None:
        exp_sha256 = _check_hex64(exp_sha256, "mongrel_kv_sha256")

    observed_sp = ""
    observed_bf = ""
    observed_origin = 0
    page_sha = ""
    page_crc = 0
    page_meta: _ValidatedPageMeta
    handoff_path: str | None = None
    handoff_b64: str | None = None

    if page_path is not None:
        if not isinstance(page_path, str):
            raise MongrelKVRequestError("mongrel_kv_page_path must be a string")
        _matched, _blob, page_meta, page_sha, page_crc, observed_sp, observed_bf, observed_origin = _load_and_verify_from_dir(
            policy, page_path, expected_crc32=exp_crc32, expected_sha256=exp_sha256
        )
        handoff_path = page_path
    elif handle is not None:
        handle = _validate_id(handle, "mongrel_kv_page_handle")
        if not policy.allow_inline_pages:
            raise MongrelKVRequestError(
                "MongrelKV page handles / inline payloads are disabled (start server with --mongrel-kv-allow-inline)",
                code="security_violation",
            )
        if policy.manifest_required:
            raise MongrelKVRequestError(
                "page handles lack verified sidecar manifest provenance required by security policy",
                code="security_violation",
            )
        if store is None:
            raise MongrelKVRequestError("MongrelKV page store is unavailable")
        stored = store.get(tenant, handle)
        if stored is None:
            raise MongrelKVRequestError(f"unknown MongrelKV page handle {handle!r} for tenant {tenant!r}")
        cap = min(policy.max_inline_bytes, MAX_PAGE_BYTES)
        if len(stored.blob) > cap:
            raise MongrelKVRequestError("stored page exceeds maximum inline byte limit", code="capacity_exceeded")
        # Reuse validated format, metadata, digests, and cached base64 from StoredPage
        # (validated once on put()) while still enforcing all per-request integrity,
        # fingerprint, tenant, bounds, architecture, and isolation-salt checks!
        page_meta = stored.meta()
        page_sha = stored.sha256
        page_crc = stored.crc32
        _verify_expected_digests(
            actual_sha256=page_sha,
            actual_crc32=page_crc,
            expected_crc32=exp_crc32,
            expected_sha256=exp_sha256,
            error_code="security_violation",
        )
        _verify_meta_fingerprints_and_manifest(page_meta, policy, manifest=None)
        handoff_b64 = store.get_b64(stored)
    else:
        if not policy.allow_inline_pages:
            raise MongrelKVRequestError(
                "inline MongrelKV payloads are disabled (start server with --mongrel-kv-allow-inline)",
                code="security_violation",
            )
        if policy.manifest_required:
            raise MongrelKVRequestError(
                "inline payloads lack verified sidecar manifest provenance required by security policy",
                code="security_violation",
            )
        if not isinstance(b64, str) or not b64:
            raise MongrelKVRequestError("mongrel_kv_v2_b64 must be a non-empty base64 string")
        cap = min(policy.max_inline_bytes, MAX_PAGE_BYTES)
        if (len(b64) // 4) * 3 > cap + 3:
            raise MongrelKVRequestError("mongrel_kv_v2_b64 exceeds maximum inline byte limit", code="capacity_exceeded")
        try:
            blob = base64.b64decode(b64, validate=True)
        except Exception:
            raise MongrelKVRequestError("invalid base64 in mongrel_kv_v2_b64") from None
        if not blob or len(blob) > cap:
            raise MongrelKVRequestError("decoded mongrel_kv_v2_b64 empty or exceeds size limit", code="capacity_exceeded")
        page_meta = _validate_page_wire(blob)
        page_sha = hashlib.sha256(blob).hexdigest()
        page_crc = zlib.crc32(blob) & 0xFFFFFFFF
        _verify_expected_digests(
            actual_sha256=page_sha,
            actual_crc32=page_crc,
            expected_crc32=exp_crc32,
            expected_sha256=exp_sha256,
            error_code="security_violation",
        )
        _verify_meta_fingerprints_and_manifest(page_meta, policy, manifest=None)
        handoff_b64 = b64

    fmt = page_meta.page_format
    n_tokens = page_meta.n_tokens
    n_layers = page_meta.n_layers
    has_local_swa = page_meta.has_local_swa
    info = engine_info or {}
    engine_kind = str(info.get("engine_kind") or info.get("arch") or "").lower()

    # Bind effective HTTP request system prompt to manifest/policy system_prompt_sha256 whenever
    # the request carries HTTP message/prompt structure (spec/SECURITY.md section 2.1).
    ep_norm = (endpoint or "").lower()
    has_http_prompt = (
        ep_norm in ("chat", "anthropic", "responses", "completions", "generate")
        or any(k in req for k in ("messages", "system", "instructions", "input", "prompt"))
    )
    if has_http_prompt and (observed_sp or policy.expected_system_prompt_sha256):
        if ep_norm in ("completions", "generate") or ("prompt" in req and "messages" not in req and "system" not in req):
            raise MongrelKVRequestError(
                "system_prompt_sha256-bound MongrelKV pages are unsupported on raw completion endpoints without a system prompt boundary",
                code="security_violation",
            )
        eff_sys = _extract_effective_system_prompt(req, endpoint)
        eff_sp_sha = hashlib.sha256(eff_sys.encode("utf-8")).hexdigest()
        if policy.expected_system_prompt_sha256:
            want_pol_sp = _check_hex64(policy.expected_system_prompt_sha256, "expected_system_prompt_sha256")
            if not hmac.compare_digest(eff_sp_sha, want_pol_sp):
                raise MongrelKVRequestError(
                    "effective request system prompt SHA-256 does not match policy expected_system_prompt_sha256",
                    code="security_violation",
                )
        if observed_sp and not hmac.compare_digest(eff_sp_sha, observed_sp):
            raise MongrelKVRequestError(
                "effective request system prompt SHA-256 does not match manifest system_prompt_sha256",
                code="security_violation",
            )

    # Fail closed unless the active engine explicitly advertised INFO mongrel_kv=1.
    if not engine_supports_mongrelkv(info):
        raise MongrelKVRequestError(
            "active engine does not advertise INFO mongrel_kv=1",
            code="unsupported_architecture",
        )

    # Architecture-aware fail-closed gating.
    if fmt == "chsp":
        if observed_origin != 0:
            raise MongrelKVRequestError(
                "hybrid manifest captured_token_origin must be absent, null, or 0",
                code="security_violation",
            )
        raise MongrelKVRequestError(
            "UnsupportedArchitecture: Project Maya does not run Cascade 3 / Mamba-2 (CHSP) models",
            code="unsupported_architecture",
        )
    if fmt == "mhsp":
        if observed_origin != 0:
            raise MongrelKVRequestError(
                "hybrid manifest captured_token_origin must be absent, null, or 0",
                code="security_violation",
            )
        if pos_offset != 0:
            raise MongrelKVRequestError("MHSP pages are full-prefix snapshots and require mongrel_kv_pos_offset == 0")
        if engine_kind not in ("qwen4moe", "qwen4exp", "mock"):
            raise MongrelKVRequestError(
                f"UnsupportedArchitecture: MHSP requires Qwen4 MoE (active engine: {engine_kind or 'unknown'})",
                code="unsupported_architecture",
            )
    elif fmt == "mkkv":
        delta_pos = pos_offset - observed_origin
        if (pos_offset > 0 or delta_pos != 0) and has_local_swa:
            raise MongrelKVRequestError(
                "non-zero mongrel_kv_pos_offset or delta_pos is unsupported for MKKV scopes with local SWA layers"
            )
        if engine_kind not in ("mock",):
            raise MongrelKVRequestError(
                f"UnsupportedArchitecture: MKKV attention-only pages cannot hydrate {engine_kind or 'this'} engine "
                "(use MHSP v1/v2 for Qwen4 MoE)",
                code="unsupported_architecture",
            )

    isolation_salt = compute_prefix_cache_salt(
        tenant_id=tenant,
        pos_offset=pos_offset,
        system_prompt_sha256=observed_sp,
        base_fingerprint=observed_bf,
        page_sha256s=[page_sha],
    )
    return {
        "format": fmt,
        "path": handoff_path,
        "b64": handoff_b64,
        "pos_offset": pos_offset,
        "tenant": tenant,
        "crc32": f"{page_crc:08x}",
        "sha256": page_sha,
        "n_tokens": n_tokens,
        "n_layers": n_layers,
        "isolation_salt": isolation_salt,
    }


def engine_gen_extra_params(
    *,
    mk_meta: Mapping[str, Any] | None = None,
    cache_salt: str | None = None,
) -> dict[str, str | int]:
    """Build sanitized ``GenerationRequest.extra_params`` dict for ``maya-core --serve``."""
    if not isinstance(mk_meta, Mapping):
        if isinstance(cache_salt, str) and cache_salt:
            escaped = escape_standard_cache_salt(cache_salt)
            return {"cache_salt": urllib.parse.quote(escaped, safe=":-_.")}
        return {}
    out: dict[str, str | int] = {"cold": 1}
    if mk_meta.get("path"):
        out["mongrel_kv_path"] = urllib.parse.quote(str(mk_meta["path"]), safe="/-_.")
    elif mk_meta.get("b64"):
        out["mongrel_kv_b64"] = str(mk_meta["b64"])
    if int(mk_meta.get("pos_offset") or 0) > 0:
        out["mongrel_kv_pos_offset"] = int(mk_meta["pos_offset"])
    if mk_meta.get("tenant"):
        out["mongrel_kv_tenant"] = urllib.parse.quote(str(mk_meta["tenant"]), safe="-_.:@")
    if mk_meta.get("crc32"):
        out["mongrel_kv_crc32"] = str(mk_meta["crc32"])
    if mk_meta.get("sha256"):
        out["mongrel_kv_sha256"] = str(mk_meta["sha256"])
    return out


def engine_gen_keys(sampling: Mapping[str, Any]) -> str:
    """Format validated MongrelKV metadata as GEN keys for maya-core ("" when absent)."""
    meta = sampling.get("_mongrel_kv")
    cs = sampling.get("cache_salt")
    params = engine_gen_extra_params(
        mk_meta=meta if isinstance(meta, Mapping) else None,
        cache_salt=cs if isinstance(cs, str) else None,
    )
    if not params:
        return ""
    return "".join(f" {k}={v}" for k, v in params.items())
