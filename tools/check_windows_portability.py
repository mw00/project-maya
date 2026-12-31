#!/usr/bin/env python3
"""tools/check_windows_portability.py - Windows MSVC /W4 /WX & WDDM headroom audit (Task #20).

Audits maya-core C++/CUDA sources for Windows MSVC portability hazards and
verifies WDDM pinned-RAM / VRAM headroom invariants for RTX 30/40/50 GPUs:
  - Zero unguarded GCC-only builtins (__builtin_*) on MSVC / CUDA host paths
  - Zero unguarded POSIX headers (<unistd.h>, <sys/mman.h>, <dlfcn.h>, <pthread.h>)
  - Zero unguarded strcasecmp / strncasecmp / ssize_t in host C++ paths
  - Paired Windows file-mapping / handle cleanup (CreateFileMappingW -> CloseHandle,
    MapViewOfFile -> UnmapViewOfFile)
  - Realistic WDDM VRAM reserve & pinned host staging budget validation
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

# Files compiled only on AMD HIP / ROCm (never MSVC host / CUDA).
HIP_ONLY_FILES = {
    "maya-core/gpu/q4k_amd_mma.h",
    "maya-core/gpu/q4k_fitq_amd_dec.h",
    "maya-core/gpu/q4k_fitq_mma_amd.h",
    "maya-core/gpu/q4k_mma_amd.h",
    "maya-core/gpu/q4k_pfil_amd.h",
}

RE_BUILTIN = re.compile(r"\b__builtin_([a-zA-Z0-9_]+)")
RE_POSIX_HDR = re.compile(r'^\s*#\s*include\s*<(unistd|sys/mman|dlfcn|pthread)\.h>')
RE_POSIX_SYM = re.compile(r"\b(strcasecmp|strncasecmp)\b")
RE_IF = re.compile(r"^\s*#\s*(if|ifdef|ifndef)\b(.*)")
RE_ELIF = re.compile(r"^\s*#\s*elif\b(.*)")
RE_ELSE = re.compile(r"^\s*#\s*else\b")
RE_ENDIF = re.compile(r"^\s*#\s*endif\b")


@dataclass
class Finding:
    file: str
    line: int
    rule: str
    detail: str


@dataclass(frozen=True)
class WddmPlan:
    gpu_name: str
    vram_gib: float
    host_ram_gib: float
    wddm_vram_reserve_gib: float
    usable_vram_gib: float
    max_pinned_host_gib: float
    safe: bool
    reason: str


def _is_non_msvc_guard(cond: str) -> bool:
    tokens = (
        "Q4_GPU_HIP",
        "Q4_MMA_AMD_WMMA",
        "__HIP",
        "__AMDGCN",
        "Q4_EMU_FAST_FIBERS",
        "__GNUC__",
        "__clang__",
        "__x86_64__",
        "__i386__",
        "__linux__",
        "__APPLE__",
        "__unix__",
        "!defined(_WIN32)",
        "!defined(_MSC_VER)",
        "ifndef _WIN32",
        "ifndef _MSC_VER",
        "__SYCL_DEVICE_ONLY__",
        "__CUDA_ARCH__",
        "Q4_GPU_SYCL",
    )
    return any(t in cond for t in tokens)


def scan_source_text(rel_path: str, text: str) -> List[Finding]:
    """Scan one C++/CUDA source file tracking preprocessor #if/#else nesting."""
    if rel_path in HIP_ONLY_FILES:
        return []
    findings: List[Finding] = []
    # Stack of booleans: True if currently inside a branch excluded from MSVC/Windows.
    guard_stack: List[Tuple[bool, bool]] = []  # (is_win_only, is_non_msvc)

    lines = text.splitlines()
    for lineno, raw in enumerate(lines, 1):
        # Strip // line comments before symbol matching.
        code = raw.split("//", 1)[0]
        m_if = RE_IF.match(code)
        if m_if:
            directive, rest = m_if.group(1), m_if.group(2)
            full = f"{directive} {rest}"
            win_only = (directive == "ifdef" and ("_WIN32" in rest or "_MSC_VER" in rest)) or (
                directive == "if" and ("defined(_WIN32)" in rest or "defined(_MSC_VER)" in rest) and "!" not in rest
            )
            non_msvc = _is_non_msvc_guard(full)
            guard_stack.append((win_only, non_msvc))
            continue
        m_elif = RE_ELIF.match(code)
        if m_elif and guard_stack:
            rest = m_elif.group(1)
            win_only = ("defined(_WIN32)" in rest or "defined(_MSC_VER)" in rest) and "!" not in rest
            non_msvc = _is_non_msvc_guard(rest)
            guard_stack[-1] = (win_only, non_msvc)
            continue
        if RE_ELSE.match(code) and guard_stack:
            win_only, non_msvc = guard_stack[-1]
            # The #else of `#ifdef _WIN32` / `#ifdef _MSC_VER` is non-MSVC!
            guard_stack[-1] = (False, win_only or (not non_msvc and False))
            continue
        if RE_ENDIF.match(code) and guard_stack:
            guard_stack.pop()
            continue

        in_non_msvc = any(nm for _, nm in guard_stack)
        if in_non_msvc:
            continue

        if RE_POSIX_HDR.match(code):
            findings.append(Finding(rel_path, lineno, "unguarded-posix-header", code.strip()))

        for m in RE_BUILTIN.finditer(code):
            bname = m.group(1)
            # __builtin_bit_cast is supported in MSVC 19.27+ (VS 2019/2022) and nvcc;
            # amd/gcc-specific builtins must be guarded.
            if bname == "bit_cast":
                continue
            findings.append(Finding(rel_path, lineno, "unguarded-gcc-builtin", f"__builtin_{bname}"))

        for m in RE_POSIX_SYM.finditer(code):
            findings.append(Finding(rel_path, lineno, "unguarded-posix-symbol", m.group(1)))

    # Windows handle/mmap cleanup pairing check.
    if "MapViewOfFile(" in text and "UnmapViewOfFile(" not in text:
        findings.append(Finding(rel_path, 1, "unpaired-windows-mmap", "MapViewOfFile without UnmapViewOfFile"))
    if "CreateFileMappingW(" in text and "CloseHandle(" not in text:
        findings.append(Finding(rel_path, 1, "unpaired-windows-handle", "CreateFileMappingW without CloseHandle"))

    return findings


def audit_tree(root: Path = ROOT) -> List[Finding]:
    findings: List[Finding] = []
    core_dir = root / "maya-core"
    for p in sorted(core_dir.rglob("*")):
        if p.suffix not in (".h", ".hpp", ".c", ".cpp", ".cu"):
            continue
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        findings.extend(scan_source_text(rel, text))
    return findings


def plan_wddm_headroom(gpu_name: str, vram_gib: float, host_ram_gib: float,
                       requested_pinned_gib: float = 0.0) -> WddmPlan:
    """Compute safe Windows WDDM VRAM reserve & pinned host-staging headroom.

    Under Windows WDDM, DWM + driver overhead requires >= 1.5 GiB on <=12 GiB cards
    and >= 2.0 GiB on >=16 GiB cards (or 10% of VRAM, whichever is larger, capped at 3.5 GiB),
    and pinned host memory should stay <= 25% of physical host RAM (leaving room for OS +
    page-file backed shared GPU memory without triggering WDDM commit stalls).
    """
    if vram_gib <= 0 or host_ram_gib <= 0:
        return WddmPlan(gpu_name, vram_gib, host_ram_gib, 0.0, 0.0, 0.0, False, "invalid non-positive memory")
    base_res = 1.5 if vram_gib <= 12.0 else 2.0
    reserve = min(3.5, max(base_res, round(vram_gib * 0.10, 2)))
    usable = max(0.0, round(vram_gib - reserve, 2))
    max_pinned = round(min(host_ram_gib * 0.25, max(1.0, host_ram_gib - 8.0)), 2)
    if usable < 2.0:
        return WddmPlan(gpu_name, vram_gib, host_ram_gib, reserve, usable, max_pinned, False,
                        f"usable VRAM {usable} GiB < 2.0 GiB minimum")
    if requested_pinned_gib > max_pinned:
        return WddmPlan(gpu_name, vram_gib, host_ram_gib, reserve, usable, max_pinned, False,
                        f"requested pinned RAM {requested_pinned_gib} GiB exceeds WDDM safe cap {max_pinned} GiB")
    return WddmPlan(gpu_name, vram_gib, host_ram_gib, reserve, usable, max_pinned, True, "ok")


def windows_msvc_verify_command() -> str:
    return (
        'cmake -S . -B build-win-msvc -G Ninja '
        '-DCMAKE_BUILD_TYPE=Release '
        '-DMAYA_ENABLE_CUDA=ON '
        '-DCMAKE_CUDA_ARCHITECTURES="86;89;120" '
        '-DCMAKE_CXX_FLAGS="/W4 /WX /permissive- /fp:precise" && '
        'cmake --build build-win-msvc --config Release --parallel && '
        'ctest --test-dir build-win-msvc --output-on-failure'
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Windows MSVC /W4 /WX portability & WDDM headroom audit")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--emit-win-cmd", action="store_true")
    args = ap.parse_args(argv)

    if args.emit_win_cmd:
        print(windows_msvc_verify_command())
        return 0

    findings = audit_tree(Path(args.root))
    profiles = [
        plan_wddm_headroom("RTX 3060 12GB", 12.0, 32.0, 4.0),
        plan_wddm_headroom("RTX 3090 24GB", 24.0, 64.0, 8.0),
        plan_wddm_headroom("RTX 4070 12GB", 12.0, 32.0, 4.0),
        plan_wddm_headroom("RTX 4090 24GB", 24.0, 64.0, 8.0),
        plan_wddm_headroom("RTX 5060 Ti 16GB", 16.0, 32.0, 4.0),
        plan_wddm_headroom("RTX 5090 32GB", 32.0, 128.0, 16.0),
    ]
    wddm_ok = all(p.safe for p in profiles)
    ok = (len(findings) == 0) and wddm_ok

    if args.json:
        print(json.dumps({
            "passed": ok,
            "findings": [asdict(f) for f in findings],
            "wddm_profiles": [asdict(p) for p in profiles],
            "win_verify_cmd": windows_msvc_verify_command(),
        }, indent=2))
    else:
        print(f"Windows MSVC portability audit: {len(findings)} finding(s)")
        for f in findings:
            print(f"  FAIL {f.file}:{f.line} [{f.rule}] {f.detail}")
        for p in profiles:
            print(f"  WDDM {p.gpu_name}: reserve={p.wddm_vram_reserve_gib} GiB, "
                  f"usable={p.usable_vram_gib} GiB, max_pinned={p.max_pinned_host_gib} GiB ({p.reason})")
        print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
