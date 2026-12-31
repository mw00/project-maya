#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/modules.md
"""Fast CPU-only PR hygiene and cutover-gate checker for maya-core."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_REG_DIR = REPO_ROOT / "maya-core" / "python"
if str(PY_REG_DIR) not in sys.path:
    sys.path.insert(0, str(PY_REG_DIR))

import core_registry as cr  # noqa: E402

IN_SCOPE_MODELS: Tuple[str, ...] = ("qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4")
APACHE2_OFFICIAL_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
APACHE2_LICENSE_COPIES: Tuple[str, ...] = (
    "maya-core/LICENSE",
    "tests/maya-core/LICENSE",
    "docs/maya-core/LICENSE",
    "tools/qwen4/LICENSE",
)
MIT_PACKAGING_FILES: Tuple[str, ...] = (
    "packaging/linux/build-installer.sh",
    "packaging/linux/install.py",
    "packaging/windows/MayaEngine.iss",
    "packaging/windows/build-installer.ps1",
    "packaging/windows/install-per-user.ps1",
    "packaging/windows/launcher.pyw",
    "packaging/windows/uninstall.ps1",
    "pyproject.toml",
    "tools/export_release_catalogue.py",
)
_SPDX_HDR_RE = re.compile(
    r"^[ \t]*(?://+|#+|/\*+|\*+|<!--|;+)[ \t]*SPDX-License-Identifier:[ \t]*([^\s<>]+)",
    re.MULTILINE,
)
BOT_TRAILER_RE = re.compile(
    r"(?im)^\s*Co-Authored-By[:]\s*.*(?:claude|anthropic|copilot|openai|chatgpt|gemini|cursor|codex|devin|bot\b|noreply@anthropic)",
)
LEGACY_INC_RE = re.compile(
    r'#\s*include\s+[<"](?:\.\./)*src/(?!backend/|draft/|exec/|loader/|mem/|quant/|vision/)[^>"]+[>"]'
)
MODULE_MACRO_RE = re.compile(r'\bMAYA_MODULE\s*\(\s*[A-Za-z_][A-Za-z0-9_]*\s*,\s*"([^"]+)"\s*\)')


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str = ""
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail, "errors": list(self.errors)}


def check_in_scope_manifests(repo_root: Path) -> CheckResult:
    models_dir = repo_root / "models"
    errors: List[str] = []
    for mid in IN_SCOPE_MODELS:
        mdir = models_dir / mid
        mpath = mdir / "manifest.json"
        if not mpath.is_file():
            errors.append(f"missing manifest: {mpath}")
            continue
        try:
            m = cr.Manifest.load(mpath)
        except cr.ManifestError as exc:
            errors.append(f"{mid}: {exc}")
            continue
        if m.id != mid:
            errors.append(f"{mid}: manifest id mismatch ({m.id!r})")
        if not m.abi_compatible():
            errors.append(f"{mid}: ABI {m.abi.major}.{m.abi.minor} incompatible")
        mod_cpp = mdir / "src" / "module.cpp"
        if not mod_cpp.is_file():
            errors.append(f"{mid}: missing src/module.cpp")
        else:
            txt = mod_cpp.read_text(encoding="utf-8", errors="replace")
            mm = MODULE_MACRO_RE.search(txt)
            if not mm or mm.group(1) != mid:
                errors.append(f"{mid}: src/module.cpp missing MAYA_MODULE(..., \"{mid}\")")
            if LEGACY_INC_RE.search(txt):
                errors.append(f"{mid}: src/module.cpp includes legacy src/ header")
        tmap = mdir / "src" / ("weights.h" if mid == "qwen4moe" else "tensor_map.h")
        if not tmap.is_file():
            errors.append(f"{mid}: missing {tmap.name}")
        elif LEGACY_INC_RE.search(tmap.read_text(encoding="utf-8", errors="replace")):
            errors.append(f"{mid}: {tmap.name} includes legacy src/ header")
    return CheckResult(
        name="in_scope_manifests",
        ok=not errors,
        detail=f"{len(IN_SCOPE_MODELS) - len(errors)}/{len(IN_SCOPE_MODELS)} manifests valid" if not errors else "",
        errors=errors,
    )


def check_commit_trailers(messages: Sequence[Tuple[str, str]]) -> CheckResult:
    errors: List[str] = []
    for sha, body in messages:
        for line in body.splitlines():
            if BOT_TRAILER_RE.search(line):
                errors.append(f"commit {sha}: disallowed trailer: {line.strip()}")
    return CheckResult(
        name="no_bot_trailers",
        ok=not errors,
        detail=f"checked {len(messages)} commit(s)",
        errors=errors,
    )


def check_git_commit_trailers(repo_root: Path, rev_range: str) -> CheckResult:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "log", "--format=%H%x1f%B%x1e", rev_range],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        return CheckResult("no_bot_trailers", False, errors=[f"git log {rev_range} failed: {proc.stderr.strip()}"])
    msgs: List[Tuple[str, str]] = []
    for rec in proc.stdout.split("\x1e"):
        rec = rec.strip()
        if not rec or "\x1f" not in rec:
            continue
        sha, body = rec.split("\x1f", 1)
        msgs.append((sha[:10], body))
    return check_commit_trailers(msgs)


def check_non_hardware_stubs(repo_root: Path) -> CheckResult:
    errors: List[str] = []
    abi_h = repo_root / "maya-core" / "src" / "backend" / "backend_abi.h"
    fallback_cpp = repo_root / "maya-core" / "src" / "backend" / "ext_fallback.cpp"
    client_cpp = repo_root / "maya-core" / "src" / "backend" / "client.cpp"
    provider_h = repo_root / "maya-core" / "src" / "backend" / "provider.h"
    p4_stub = repo_root / "maya-core" / "gpu" / "q4g_p4_stub.cpp"

    for p in (abi_h, fallback_cpp, client_cpp, provider_h, p4_stub):
        if not p.is_file():
            errors.append(f"missing backend stub/ABI file: {p.relative_to(repo_root)}")
    if errors:
        return CheckResult("non_hardware_stubs", False, errors=errors)

    abi_txt = abi_h.read_text(encoding="utf-8", errors="replace")
    client_txt = client_cpp.read_text(encoding="utf-8", errors="replace")
    provider_txt = provider_h.read_text(encoding="utf-8", errors="replace")
    fallback_txt = fallback_cpp.read_text(encoding="utf-8", errors="replace")

    # Every *_ext hook declared in maya_backend_ops_v1 must be wired in client.cpp and provider.h.
    ext_hooks = sorted(set(re.findall(r"\(\*\s*([a-z0-9_]+_ext)\s*\)", abi_txt)))
    for hook in ext_hooks:
        if hook not in client_txt:
            errors.append(f"backend_abi.h hook {hook} is missing from client.cpp")
        if hook not in provider_txt:
            errors.append(f"backend_abi.h hook {hook} is missing from provider.h")
    # Ensure fallback_cpp has no empty/broken placeholder markers.
    for path, txt in ((fallback_cpp, fallback_txt), (p4_stub, p4_stub.read_text(encoding="utf-8", errors="replace"))):
        if re.search(r"\b(?:TODO|FIXME|NOT_IMPLEMENTED|UNIMPLEMENTED)\b", txt):
            errors.append(f"{path.relative_to(repo_root)} contains unresolved stub marker")

    return CheckResult(
        name="non_hardware_stubs",
        ok=not errors,
        detail=f"{len(ext_hooks)} *_ext ABI hooks wired across client/provider/stub files",
        errors=errors,
    )


def _run_tool(name: str, cmd: List[str], cwd: Path) -> CheckResult:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode == 0:
        last = next((l.strip() for l in reversed(out.splitlines()) if l.strip()), "ok")
        return CheckResult(name, True, detail=last)
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    return CheckResult(name, False, errors=lines[-10:] or [f"exited {proc.returncode}"])


def check_licence_pack(repo_root: Path) -> CheckResult:
    """Verify the owner-approved Apache-2.0 (engine/models) + MIT (app/SDK/packaging) split licence pack."""
    errors: List[str] = []

    root_lic = repo_root / "LICENSE"
    if not root_lic.is_file():
        errors.append("missing root LICENSE (MIT)")
    else:
        first_line = next((ln.strip() for ln in root_lic.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()), "")
        if not first_line.lower().startswith("mit license"):
            errors.append(f"root LICENSE must start with MIT License (got {first_line!r})")

    notice_p = repo_root / "NOTICE"
    if not notice_p.is_file():
        errors.append("missing root NOTICE")
    else:
        ntxt = notice_p.read_text(encoding="utf-8", errors="replace")
        if "MayaEngine (maya-core)" not in ntxt or "Peasant Smith / Project Maya" not in ntxt:
            errors.append("root NOTICE must credit MayaEngine (maya-core) and Peasant Smith / Project Maya")

    tm_p = repo_root / "TRADEMARKS.md"
    if not tm_p.is_file():
        errors.append("missing root TRADEMARKS.md")
    else:
        ttxt = tm_p.read_text(encoding="utf-8", errors="replace")
        if "MayaEngine" not in ttxt or "Project Maya" not in ttxt:
            errors.append("root TRADEMARKS.md must cover MayaEngine and Project Maya marks")

    if (repo_root / "COMMERCIAL.md").exists():
        errors.append("COMMERCIAL.md must not exist in repo root")

    canon_path = repo_root / APACHE2_LICENSE_COPIES[0]
    canon_bytes: Optional[bytes] = None
    if not canon_path.is_file():
        errors.append(f"missing {APACHE2_LICENSE_COPIES[0]}")
    else:
        canon_bytes = canon_path.read_bytes()
        sha = hashlib.sha256(canon_bytes).hexdigest()
        if sha != APACHE2_OFFICIAL_SHA256:
            errors.append(f"{APACHE2_LICENSE_COPIES[0]} SHA-256 {sha} != official Apache-2.0 {APACHE2_OFFICIAL_SHA256}")
        for rel in APACHE2_LICENSE_COPIES[1:]:
            cp = repo_root / rel
            if not cp.is_file():
                errors.append(f"missing {rel}")
            elif cp.read_bytes() != canon_bytes:
                errors.append(f"{rel} is not byte-identical to {APACHE2_LICENSE_COPIES[0]}")

    def _head_spdx(path: Path) -> List[str]:
        head = "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[:6])
        return [m.group(1).strip() for m in _SPDX_HDR_RE.finditer(head)]

    sdk_dir = repo_root / "maya-core" / "include" / "maya"
    if sdk_dir.is_dir():
        for hdr in sorted(sdk_dir.iterdir()):
            if not hdr.is_file():
                continue
            spdx = _head_spdx(hdr)
            if hdr.name == "maya_gpu.h":
                if spdx != ["Apache-2.0"]:
                    errors.append(f"maya-core/include/maya/maya_gpu.h must carry Apache-2.0 SPDX (got {spdx})")
            else:
                if spdx != ["MIT"]:
                    errors.append(f"maya-core/include/maya/{hdr.name} must carry MIT SPDX (got {spdx})")

    cmake_mc = repo_root / "cmake" / "maya-core.cmake"
    if cmake_mc.is_file() and _head_spdx(cmake_mc) != ["Apache-2.0"]:
        errors.append("cmake/maya-core.cmake must carry Apache-2.0 SPDX")

    models_dir = repo_root / "models"
    if models_dir.is_dir():
        for src in sorted(models_dir.rglob("*")):
            if src.is_file() and src.suffix in (".cpp", ".h", ".hpp"):
                spdx = _head_spdx(src)
                if spdx != ["Apache-2.0"]:
                    errors.append(f"{src.relative_to(repo_root)} must carry Apache-2.0 SPDX (got {spdx})")

    maya_app_dir = repo_root / "maya_app"
    if maya_app_dir.is_dir():
        for py in sorted(maya_app_dir.rglob("*.py")):
            spdx = _head_spdx(py)
            if spdx != ["MIT"]:
                errors.append(f"{py.relative_to(repo_root)} must carry MIT SPDX (got {spdx})")

    for rel in MIT_PACKAGING_FILES:
        p = repo_root / rel
        if not p.is_file():
            errors.append(f"missing MIT file {rel}")
        else:
            spdx = _head_spdx(p)
            if spdx != ["MIT"]:
                errors.append(f"{rel} must carry MIT SPDX (got {spdx})")

    return CheckResult(
        name="licence_pack",
        ok=not errors,
        detail="Apache-2.0 engine/models + NOTICE + TRADEMARKS.md / MIT app/SDK/packaging verified" if not errors else "",
        errors=errors,
    )


def run_all_checks(repo_root: Path, *, rev_range: str = "HEAD~1..HEAD",
                   skip_git: bool = False) -> Tuple[bool, List[CheckResult]]:
    results: List[CheckResult] = [
        check_in_scope_manifests(repo_root),
        check_non_hardware_stubs(repo_root),
        check_licence_pack(repo_root),
    ]
    if not skip_git:
        results.append(check_git_commit_trailers(repo_root, rev_range))
        results.append(_run_tool("git_diff_check", ["git", "diff", "--check"], repo_root))

    parity_script = repo_root / "tools" / "qwen4" / "parity_inventory.py"
    if parity_script.is_file():
        results.append(_run_tool("parity_inventory", [sys.executable, str(parity_script), "--check"], repo_root))
    else:
        results.append(CheckResult("parity_inventory", False, errors=["missing tools/qwen4/parity_inventory.py"]))

    hip_script = repo_root / "tools" / "check_hip_compat.py"
    if hip_script.is_file():
        results.append(_run_tool("hip_compat", [sys.executable, str(hip_script), "."], repo_root))

    for script in ("check_windows_portability", "check_version_consistency"):
        results.append(_run_tool(script, [sys.executable, str(repo_root / "tools" / (script + ".py"))], repo_root))

    return all(r.ok for r in results), results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Maya-Core PR hygiene and cutover-gate checks (CPU-only)")
    parser.add_argument("--repo", default=str(REPO_ROOT), help="repository root")
    parser.add_argument("--range", dest="rev_range", default="HEAD~1..HEAD", help="git revision range for trailer check")
    parser.add_argument("--skip-git", action="store_true", help="skip git log/diff checks")
    parser.add_argument("--json", action="store_true", dest="json_out", help="emit JSON report")
    args = parser.parse_args(argv)

    ok, results = run_all_checks(Path(args.repo).resolve(), rev_range=args.rev_range, skip_git=args.skip_git)
    if args.json_out:
        print(json.dumps({"ok": ok, "checks": [r.to_dict() for r in results]}, indent=2))
    else:
        for r in results:
            status = "PASS" if r.ok else "FAIL"
            suffix = f" ({r.detail})" if r.detail else ""
            print(f"[{status}] {r.name}{suffix}")
            for err in r.errors:
                print(f"  ERROR: {err}")
        print(f"maya_core_pr_hygiene: {'PASS' if ok else 'FAIL'} ({sum(r.ok for r in results)}/{len(results)})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
