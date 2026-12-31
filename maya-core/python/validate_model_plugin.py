# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/modules.md
"""Pre-compilation plug-in model manifest, tensor-map, KV, and registration validator."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import core_registry as cr  # noqa: E402

IN_SCOPE_MODELS: Tuple[str, ...] = ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4")
ALLOWED_KV_FORMATS = {
    "f32", "f16", "q8", "q8_0", "fp8", "fp4", "mla_fp8", "mla_fp4", "fp4_hadamard",
}
ALLOWED_DRAFTERS = {"none", "dspark", "dflash", "dflash2", "dfly2", "mtp"}
LEGACY_INCLUDE_RE = re.compile(r'#\s*include\s+[<"](?:\.\./)*src/(?!backend/|draft/|exec/|loader/|mem/|quant/|vision/)[^>"]+[>"]')
MODULE_SYMBOL_RE = re.compile(r'\bMAYA_MODULE\s*\(\s*[A-Za-z_][A-Za-z0-9_]*\s*,\s*"([^"]+)"\s*\)')
EMPTY_BIND_RE = re.compile(r'\b(?:req1|req2|req3|b\.tensor)\s*\([^;]*,\s*""\s*,')


@dataclass
class ValidationResult:
    model_id: str
    ok: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checks: Dict[str, Any] = field(default_factory=dict)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "checks": dict(self.checks),
        }


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_registered_ids(repo_root: Path) -> Dict[str, set]:
    registered: Dict[str, set] = {"core_registry": set(cr.CORE_MODULE_IDS), "inspect_in_scope": set()}
    inspect_cpp = repo_root / "maya-core" / "src" / "exec" / "inspect.cpp"
    if inspect_cpp.is_file():
        text = _read_text(inspect_cpp)
        m = re.search(r"in_scope_module_ids\s*\(\s*\)\s*\{(.*?)\}", text, re.S)
        if m:
            registered["inspect_in_scope"] = set(re.findall(r'"([a-z0-9_]+)"', m.group(1)))
    return registered


def _validate_kv_policy(raw: Dict[str, Any], res: ValidationResult) -> None:
    policy = raw.get("policy")
    if policy is None:
        return
    if not isinstance(policy, dict):
        res.fail("manifest field 'policy' must be a JSON object")
        return
    kv_def = policy.get("kv_default")
    if kv_def is not None:
        if not isinstance(kv_def, str) or kv_def.lower() not in ALLOWED_KV_FORMATS:
            res.fail(f"invalid policy.kv_default {kv_def!r}; allowed: {sorted(ALLOWED_KV_FORMATS)}")
    kv_allowed = policy.get("kv_allowed")
    if kv_allowed is not None:
        if not isinstance(kv_allowed, list) or not kv_allowed:
            res.fail("policy.kv_allowed must be a non-empty list")
        else:
            bad = [v for v in kv_allowed if not isinstance(v, str) or v.lower() not in ALLOWED_KV_FORMATS]
            if bad:
                res.fail(f"invalid policy.kv_allowed entries: {bad!r}")
            if isinstance(kv_def, str) and kv_def.lower() in ALLOWED_KV_FORMATS:
                allowed_lower = {v.lower() for v in kv_allowed if isinstance(v, str)}
                if kv_def.lower() not in allowed_lower:
                    res.fail(f"policy.kv_default {kv_def!r} is not listed in policy.kv_allowed {kv_allowed!r}")
    for variant in raw.get("variants", []) if isinstance(raw.get("variants"), list) else []:
        if isinstance(variant, dict) and "kv_format" in variant:
            kvf = variant["kv_format"]
            if not isinstance(kvf, str) or kvf.lower() not in ALLOWED_KV_FORMATS:
                res.fail(f"variant {variant.get('id')!r} has invalid kv_format {kvf!r}")


def _validate_capabilities(manifest: cr.Manifest, res: ValidationResult) -> None:
    caps = manifest.capabilities or {}
    for flag in ("vision", "mtp", "parallel"):
        if flag in caps and not isinstance(caps[flag], bool):
            res.fail(f"capabilities.{flag} must be a boolean, got {type(caps[flag]).__name__}")
    if "drafter" in caps and caps["drafter"] is not None:
        dr = caps["drafter"]
        if not isinstance(dr, str) or dr.lower() not in ALLOWED_DRAFTERS:
            res.fail(f"capabilities.drafter {dr!r} is invalid; allowed: {sorted(ALLOWED_DRAFTERS)}")


def _validate_sources_and_tensor_map(model_dir: Path, model_id: str, res: ValidationResult) -> None:
    src_dir = model_dir / "src"
    if not src_dir.is_dir():
        res.fail(f"missing source directory {src_dir}")
        return
    mod_cpp = src_dir / "module.cpp"
    if not mod_cpp.is_file():
        res.fail(f"missing module entry source {mod_cpp}")
    else:
        mod_text = _read_text(mod_cpp)
        m = MODULE_SYMBOL_RE.search(mod_text)
        if not m:
            res.fail(f"{mod_cpp.name} does not declare MAYA_MODULE(ClassName, \"{model_id}\")")
        elif m.group(1) != model_id:
            res.fail(f"{mod_cpp.name} declares MAYA_MODULE id {m.group(1)!r}, expected {model_id!r}")
        if LEGACY_INCLUDE_RE.search(mod_text):
            res.fail(f"{mod_cpp.name} includes legacy src/ header (violates clean-room boundary)")

    tmap_candidates = [src_dir / "tensor_map.h", src_dir / "weights.h"]
    tmap_path = next((p for p in tmap_candidates if p.is_file()), None)
    if tmap_path is None:
        res.fail(f"missing tensor map header in {src_dir} (expected tensor_map.h or weights.h)")
        return

    tmap_text = _read_text(tmap_path)
    if LEGACY_INCLUDE_RE.search(tmap_text):
        res.fail(f"{tmap_path.name} includes legacy src/ header (violates clean-room boundary)")
    if EMPTY_BIND_RE.search(tmap_text):
        res.fail(f"{tmap_path.name} binds an empty tensor name literal")

    # Check that real tensor roles or canonical MAYA_W_* bindings exist.
    role_defs = re.findall(r"\b(?:w_[a-z0-9_]+|MAYA_W_[a-z0-9_]+|role_[a-z0-9_]+)\b", tmap_text)
    if len(set(role_defs)) < 3:
        res.fail(f"{tmap_path.name} defines too few tensor roles ({len(set(role_defs))})")
    res.checks["tensor_map_file"] = tmap_path.name
    res.checks["tensor_role_tokens"] = len(set(role_defs))

    # Check clean-room across any additional headers in src/.
    for hdr in sorted(src_dir.glob("*.h")):
        if hdr == tmap_path:
            continue
        if LEGACY_INCLUDE_RE.search(_read_text(hdr)):
            res.fail(f"{hdr.name} includes legacy src/ header (violates clean-room boundary)")


def validate_plugin(model_dir: Path, *, repo_root: Optional[Path] = None,
                    require_registered: bool = True) -> ValidationResult:
    model_id = model_dir.name
    res = ValidationResult(model_id=model_id)
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        res.fail(f"missing manifest file {manifest_path}")
        return res

    try:
        raw = cr.strict_json_loads(_read_text(manifest_path))
    except ValueError as exc:
        res.fail(f"invalid JSON in {manifest_path.name}: {exc}")
        return res
    if not isinstance(raw, dict):
        res.fail("manifest root must be a JSON object")
        return res

    try:
        manifest = cr.Manifest.load(manifest_path)
    except cr.ManifestError as exc:
        res.fail(f"manifest validation failed: {exc}")
        return res

    if manifest.id != model_id:
        res.fail(f"manifest id {manifest.id!r} does not match directory name {model_id!r}")
    if not manifest.abi_compatible():
        res.fail(f"manifest ABI {manifest.abi.major}.{manifest.abi.minor} incompatible with engine "
                 f"{cr.ENGINE_ABI_MAJOR}.{cr.ENGINE_ABI_MINOR}")
    if not manifest.gguf_architectures:
        res.fail("manifest declares no gguf_architecture entries")
    if not manifest.formats:
        res.fail("manifest declares no formats")

    _validate_capabilities(manifest, res)
    _validate_kv_policy(raw, res)
    _validate_sources_and_tensor_map(model_dir, model_id, res)

    if require_registered and repo_root is not None:
        reg = _extract_registered_ids(repo_root)
        if manifest.id not in reg["core_registry"]:
            res.fail(f"module {manifest.id!r} is not listed in core_registry.CORE_MODULE_IDS")
        if manifest.id in IN_SCOPE_MODELS and reg["inspect_in_scope"] and manifest.id not in reg["inspect_in_scope"]:
            res.fail(f"in-scope module {manifest.id!r} is missing from inspect.cpp::in_scope_module_ids()")

    res.checks["architectures"] = list(manifest.gguf_architectures)
    res.checks["formats"] = list(manifest.formats)
    res.checks["backends"] = list((manifest.hardware or {}).get("backends", []))
    return res


def validate_models(models_dir: Path, *, repo_root: Optional[Path] = None,
                    model_ids: Optional[Sequence[str]] = None,
                    in_scope_only: bool = True,
                    require_registered: bool = True) -> Tuple[bool, List[ValidationResult]]:
    if model_ids:
        targets = list(model_ids)
    elif in_scope_only:
        targets = list(IN_SCOPE_MODELS)
    else:
        targets = sorted(p.name for p in models_dir.iterdir() if p.is_dir() and (p / "manifest.json").is_file())

    results: List[ValidationResult] = []
    seen_arches: Dict[Tuple[str, str], str] = {}
    for mid in targets:
        res = validate_plugin(models_dir / mid, repo_root=repo_root, require_registered=require_registered)
        if res.ok:
            m = cr.Manifest.load(models_dir / mid / "manifest.json")
            if not m.discriminators:
                for fmt in m.formats:
                    for arch in m.names_for_format(fmt):
                        key = (fmt, arch)
                        if key in seen_arches and seen_arches[key] != mid:
                            res.fail(f"ambiguous ({fmt}, {arch}) claimed by both {seen_arches[key]} and {mid}")
                        else:
                            seen_arches[key] = mid
        results.append(res)
    return all(r.ok for r in results), results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Maya-Core plug-in model manifests and tensor maps")
    parser.add_argument("--models", help="models directory (default: repo models/)")
    parser.add_argument("--repo", help="repository root (default: inferred)")
    parser.add_argument("--model", action="append", dest="models_list", help="validate specific model id(s)")
    parser.add_argument("--all", action="store_true", help="validate every directory in models/ (not just 6 in-scope)")
    parser.add_argument("--no-registration-check", action="store_true", help="skip core_registry/inspect registration")
    parser.add_argument("--json", action="store_true", dest="json_out", help="emit JSON report")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo).resolve() if args.repo else HERE.parents[1]
    models_dir = Path(args.models).resolve() if args.models else (repo_root / "models")
    ok, results = validate_models(
        models_dir,
        repo_root=repo_root,
        model_ids=args.models_list,
        in_scope_only=not args.all,
        require_registered=not args.no_registration_check,
    )
    if args.json_out:
        print(json.dumps({"ok": ok, "models": [r.to_dict() for r in results]}, indent=2))
    else:
        for r in results:
            status = "PASS" if r.ok else "FAIL"
            extra = f" arches={','.join(r.checks.get('architectures', []))}" if r.ok else ""
            print(f"[{status}] {r.model_id}{extra}")
            for err in r.errors:
                print(f"  ERROR: {err}")
            for warn in r.warnings:
                print(f"  WARN:  {warn}")
        print(f"validate_model_plugin: {'PASS' if ok else 'FAIL'} ({sum(r.ok for r in results)}/{len(results)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
