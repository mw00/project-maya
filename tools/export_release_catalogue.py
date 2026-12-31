#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic pure-JSON release-catalogue export for MayaEngine v2.0.0.

Provides a stable, zero-side-effect JSON interface consumed by downstream
release verification (such as ``mayaengine-site`` ``check:release --staging``)
without executing arbitrary application code or scraping Python literals:
  - Release version, ``prices_as_of``, retired v1.2.45 metadata, and 6 Tier-1 locales
  - Ordered 6-model catalogue, variants, quant specs (bytes, sha256, memory), and pricing
  - Byte-exact publisher SVG logos (filename, provider, size, sha256, base64)
  - Sorted CLI flags across ``launch`` and ``serve``
  - Canonical Windows and Linux installer filenames
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PUBLISHER_LOGOS: Tuple[Tuple[str, str], ...] = (
    ("Alibaba Cloud", "logo-qwen.svg"),
    ("Thinking Machines", "logo-thinking-machines.svg"),
    ("Mistral AI", "logo-mistral.svg"),
    ("Z.ai", "logo-glm.svg"),
    ("DeepSeek", "logo-deepseek.svg"),
    ("Tencent", "logo-hy4.svg"),
)


def _read_text_strict(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"required release source file missing or symlinked: {path}")
    return path.read_bytes().decode("utf-8", errors="strict").replace("\r\n", "\n")


def _extract_installer_names(repo_root: Path, version: str) -> Dict[str, str]:
    iss_text = _read_text_strict(repo_root / "packaging" / "windows" / "MayaEngine.iss")
    win_ver_m = re.search(r'^#define\s+MyAppVersion\s+"([^"]+)"', iss_text, re.MULTILINE)
    iss_ver = win_ver_m.group(1).strip() if win_ver_m else version
    win_base_m = re.search(r"^OutputBaseFilename=(.+)$", iss_text, re.MULTILINE)
    if not win_base_m:
        raise ValueError("packaging/windows/MayaEngine.iss missing OutputBaseFilename")
    win_name = win_base_m.group(1).strip().replace("{#MyAppVersion}", iss_ver) + ".exe"

    sh_text = _read_text_strict(repo_root / "packaging" / "linux" / "build-installer.sh")
    sh_ver_m = re.search(r'^VERSION="([^"]+)"', sh_text, re.MULTILINE)
    sh_ver = sh_ver_m.group(1).strip() if sh_ver_m else version
    out_m = re.search(r'OUT_FILE="[^"]*\/dist\/([^"]+)"', sh_text)
    if not out_m:
        raise ValueError("packaging/linux/build-installer.sh missing OUT_FILE")
    linux_name = (
        out_m.group(1)
        .strip()
        .replace("${VERSION}", sh_ver)
        .replace("${ARCH}", "x86_64")
    )
    return {
        "linux": linux_name,
        "windows": win_name,
    }


_APACHE2_OFFICIAL_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
_APACHE2_COPIES: Tuple[str, ...] = (
    "maya-core/LICENSE",
    "tests/maya-core/LICENSE",
    "docs/maya-core/LICENSE",
    "tools/qwen4/LICENSE",
)


def _extract_licensing_metadata(repo_root: Path) -> Dict[str, Any]:
    root_lic = _read_text_strict(repo_root / "LICENSE")
    first_line = next((ln.strip() for ln in root_lic.splitlines() if ln.strip()), "")
    if not first_line.lower().startswith("mit license"):
        raise ValueError(f"root LICENSE is not MIT ({first_line!r})")
    notice_text = _read_text_strict(repo_root / "NOTICE")
    if "MayaEngine (maya-core)" not in notice_text or "Peasant Smith / Project Maya" not in notice_text:
        raise ValueError("root NOTICE missing required MayaEngine (maya-core) attribution")
    trademarks_text = _read_text_strict(repo_root / "TRADEMARKS.md")
    if "MayaEngine" not in trademarks_text:
        raise ValueError("root TRADEMARKS.md missing MayaEngine trademark policy")
    if (repo_root / "COMMERCIAL.md").exists():
        raise ValueError("COMMERCIAL.md must not exist in repository root")

    canon_path = repo_root / _APACHE2_COPIES[0]
    if canon_path.is_symlink() or not canon_path.is_file():
        raise FileNotFoundError(f"missing engine licence: {canon_path}")
    canon_bytes = canon_path.read_bytes()
    canon_sha = hashlib.sha256(canon_bytes).hexdigest()
    if canon_sha != _APACHE2_OFFICIAL_SHA256:
        raise ValueError(
            f"{_APACHE2_COPIES[0]} SHA-256 {canon_sha} != official Apache-2.0 {_APACHE2_OFFICIAL_SHA256}"
        )
    for rel in _APACHE2_COPIES[1:]:
        p = repo_root / rel
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"missing engine licence copy: {p}")
        if p.read_bytes() != canon_bytes:
            raise ValueError(f"{rel} differs from {_APACHE2_COPIES[0]}")

    return {
        "app": "MIT",
        "engine": "Apache-2.0",
        "engine_license_sha256": canon_sha,
        "notice_file": "NOTICE",
        "packaging": "MIT",
        "sdk": "MIT",
        "services_url": "https://mayaengine.dev/services",
        "trademarks_file": "TRADEMARKS.md",
    }


def _extract_logos(repo_root: Path) -> List[Dict[str, Any]]:
    web_dir = repo_root / "maya_app" / "web"
    logos: List[Dict[str, Any]] = []
    for provider, filename in _PUBLISHER_LOGOS:
        p = web_dir / filename
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"publisher logo missing or symlinked: {p}")
        raw = p.read_bytes()
        logos.append(
            {
                "filename": filename,
                "provider": provider,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size_bytes": len(raw),
                "svg_base64": base64.b64encode(raw).decode("ascii"),
            }
        )
    return logos


def build_release_catalogue_export(repo_root: Path) -> Dict[str, Any]:
    """Build the deterministic pure-JSON release catalogue document for ``repo_root``."""
    root = Path(repo_root).resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from maya_app.cli import get_serve_cli_flags
    from maya_app.i18n import LOCALE_AUTONYMS, SUPPORTED_LOCALES
    from maya_app.install.catalog import V1245_TAG
    from maya_app.install.repo_identity import LEGACY_V1245_RELEASE_URL
    from maya_app.launch import get_launch_cli_flags
    from maya_app.pricing import (
        CANONICAL_MODEL_SPECS,
        DEFAULT_API_PRICES,
        PRICES_AS_OF,
        PRICING_SOURCE,
    )

    version = _read_text_strict(root / "VERSION").strip().lstrip("v")
    if not version:
        raise ValueError("VERSION file is empty")

    models_out: List[Dict[str, Any]] = []
    for spec in CANONICAL_MODEL_SPECS:
        mid = str(spec["model_id"])
        price_entry = dict(DEFAULT_API_PRICES[mid])
        quants_out: List[Dict[str, Any]] = []
        variants_out: List[str] = []
        for q in spec["quants"]:
            qid = str(q["quant_id"])
            variants_out.append(qid)
            q_rec: Dict[str, Any] = {
                "display_name": str(q["display_name"]),
                "drafter_gb": float(q["drafter_gb"]),
                "format": str(q["format"]),
                "kv_per_32k_gb": float(q["kv_per_32k_gb"]),
                "min_ram_gb": float(q["min_ram_gb"]),
                "min_vram_gb": float(q["min_vram_gb"]),
                "quant_id": qid,
                "recommended": bool(q.get("recommended", False)),
                "vision_gb": float(q["vision_gb"]),
                "weights_gb": float(q["weights_gb"]),
            }
            if q.get("quant_type"):
                q_rec["quant_type"] = str(q["quant_type"])
            if q.get("size_bytes") is not None:
                q_rec["size_bytes"] = int(q["size_bytes"])
            if q.get("sha256"):
                q_rec["sha256"] = str(q["sha256"]).strip().lower()
            quants_out.append(q_rec)

        display_name = str(spec["display_name"])
        short_name = display_name.split(" (", 1)[0]
        models_out.append(
            {
                "aliases": [str(a) for a in spec["aliases"]],
                "default_context": int(spec["default_context"]),
                "description": str(spec["description"]),
                "display_name": display_name,
                "drafter_kind": str(spec["drafter_kind"]),
                "family": str(spec["family"]),
                "id": mid,
                "images": bool(spec["supports_vision"]),
                "maker": str(spec["maker"]),
                "max_context": int(spec["max_context"]),
                "name": short_name,
                "price": {
                    "cached": float(price_entry["cached_per_m"]),
                    "input": float(price_entry["input_per_m"]),
                    "output": float(price_entry["output_per_m"]),
                    "peak": float(price_entry["peak_factor"]),
                },
                "provider": str(price_entry["provider"]),
                "quants": quants_out,
                "supports_thinking": bool(spec["supports_thinking"]),
                "supports_tools": bool(spec["supports_tools"]),
                "supports_vision": bool(spec["supports_vision"]),
                "variant_scope": str(spec["variant_scope"]),
                "variants": variants_out,
            }
        )

    launch_flags = get_launch_cli_flags()
    serve_flags = get_serve_cli_flags()

    installers = _extract_installer_names(root, version)
    logos = _extract_logos(root)
    licensing = _extract_licensing_metadata(root)

    return {
        "cli_flags": {
            "launch": launch_flags,
            "serve": serve_flags,
        },
        "installers": installers,
        "licensing": licensing,
        "locales": [
            {"label": str(LOCALE_AUTONYMS[tag]), "tag": str(tag)}
            for tag in SUPPORTED_LOCALES
        ],
        "logos": logos,
        "models": models_out,
        "prices": {k: dict(v) for k, v in sorted(DEFAULT_API_PRICES.items())},
        "prices_as_of": PRICES_AS_OF,
        "pricing_source": PRICING_SOURCE,
        "retired_release": V1245_TAG,
        "retired_url": LEGACY_V1245_RELEASE_URL,
        "schema": 1,
        "version": version,
        "version_tag": f"v{version}",
    }


def render_release_catalogue_json(doc: Dict[str, Any], *, compact: bool = False) -> str:
    if compact:
        return json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    return json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export deterministic pure-JSON release catalogue for MayaEngine v2.0.0."
    )
    ap.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Repository root directory",
    )
    ap.add_argument(
        "--output",
        default=None,
        help="Optional output JSON file path (writes to stdout when omitted)",
    )
    ap.add_argument(
        "--compact",
        action="store_true",
        help="Emit minified deterministic JSON",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Validate catalogue export determinism and Apache-2.0 / MIT licence pack without printing full JSON",
    )
    ns = ap.parse_args(list(argv) if argv is not None else None)
    try:
        doc = build_release_catalogue_export(Path(ns.root))
        rendered = render_release_catalogue_json(doc, compact=bool(ns.compact))
        if ns.check:
            doc2 = build_release_catalogue_export(Path(ns.root))
            if render_release_catalogue_json(doc2, compact=bool(ns.compact)) != rendered:
                raise ValueError("release catalogue export is not deterministic")
            sys.stdout.write(
                f"export_release_catalogue: OK (v{doc['version']}, {len(doc['models'])} models, "
                f"engine={doc['licensing']['engine']}, app={doc['licensing']['app']})\n"
            )
            return 0
        if ns.output:
            out_p = Path(ns.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
    except Exception as exc:
        sys.stderr.write(f"export_release_catalogue: error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
