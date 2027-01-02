#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md
"""Automated Linux ELF ABI floor check for Maya-Core, model modules, and backend packs.

Verifies that all shipped Linux ELFs stay at or below the Ubuntu 24.04 / Debian 13
runtime ABI floor:
  - GLIBC   <= 2.38  (zero GLIBC_2.39+ / GLIBC_2.4x imports, e.g. sqrtf@GLIBC_2.43)
  - GLIBCXX <= 3.4.32
  - CXXABI  <= 1.3.14

Skips cleanly on non-Linux hosts (Windows, macOS).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MAX_VERSIONS: Dict[str, Tuple[int, ...]] = {
    "GLIBC": (2, 38, 0),
    "GLIBCXX": (3, 4, 32),
    "CXXABI": (1, 3, 14),
}

_SYM_RE = re.compile(
    r"^\s*\d+:\s+[0-9a-fA-F]+\s+\d+\s+\S+\s+\S+\s+\S+\s+(UND|\d+|ABS)\s+(\S+)"
)
_VER_RE = re.compile(r"^(.+?)@+(GLIBC|GLIBCXX|CXXABI)_([0-9]+(?:\.[0-9]+)*)(?:\s|\(|$)")


@dataclass(frozen=True)
class AbiViolation:
    elf_path: str
    symbol: str
    family: str
    version: Tuple[int, ...]
    max_allowed: Tuple[int, ...]

    def format(self) -> str:
        got = ".".join(str(x) for x in self.version)
        cap = ".".join(str(x) for x in self.max_allowed)
        return f"{self.elf_path}: {self.symbol} ({self.family}_{got} > {self.family}_{cap})"


def parse_version_tuple(ver_str: str) -> Tuple[int, ...]:
    parts = [int(p) for p in ver_str.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def parse_undefined_abi_imports(readelf_output: str) -> List[Tuple[str, str, Tuple[int, ...]]]:
    """Extract (symbol_with_ver, family, version_tuple) for all UND dynamic symbols."""
    imports: List[Tuple[str, str, Tuple[int, ...]]] = []
    for line in readelf_output.splitlines():
        m = _SYM_RE.match(line)
        if not m or m.group(1) != "UND":
            continue
        sym_field = m.group(2)
        vm = _VER_RE.match(sym_field)
        if not vm:
            continue
        family = vm.group(2)
        ver = parse_version_tuple(vm.group(3))
        imports.append((sym_field, family, ver))
    return imports


def check_readelf_output(
    elf_label: str,
    readelf_output: str,
    max_versions: Dict[str, Tuple[int, ...]] = MAX_VERSIONS,
) -> Tuple[List[AbiViolation], Dict[str, Tuple[int, ...]]]:
    violations: List[AbiViolation] = []
    peaks: Dict[str, Tuple[int, ...]] = {}
    for sym_field, family, ver in parse_undefined_abi_imports(readelf_output):
        prev = peaks.get(family)
        if prev is None or ver > prev:
            peaks[family] = ver
        cap = max_versions.get(family)
        if cap is not None and ver > cap:
            violations.append(AbiViolation(elf_label, sym_field, family, ver, cap))
    return violations, peaks


def discover_linux_elfs(build_dir: Path, require_packs: Sequence[str] = ()) -> List[Path]:
    elfs: List[Path] = []
    core = build_dir / "maya-core"
    if not core.is_file():
        raise FileNotFoundError(f"missing core ELF: {core}")
    elfs.append(core)

    modules_dir = build_dir / "modules"
    mod_sos = sorted(modules_dir.glob("*/maya-model-*.so"))
    if len(mod_sos) < 6:
        raise FileNotFoundError(
            f"expected 6 staged model modules under {modules_dir}, found {len(mod_sos)}"
        )
    elfs.extend(mod_sos)

    packs_dir = build_dir / "packs"
    if packs_dir.is_dir():
        elfs.extend(sorted(packs_dir.glob("*/maya-backend-*.so")))
    for pid in require_packs:
        pack_so = packs_dir / pid / f"maya-backend-{pid}.so"
        if not pack_so.is_file():
            raise FileNotFoundError(f"missing required backend pack ELF: {pack_so}")
        if pack_so not in elfs:
            elfs.append(pack_so)
    return elfs


def inspect_elf(elf_path: Path, max_versions: Dict[str, Tuple[int, ...]] = MAX_VERSIONS) -> Tuple[List[AbiViolation], Dict[str, Tuple[int, ...]]]:
    proc = subprocess.run(
        ["readelf", "--dyn-syms", "--wide", str(elf_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return check_readelf_output(str(elf_path), proc.stdout, max_versions)


def check_build_dir(
    build_dir: Path,
    require_packs: Sequence[str] = (),
    max_versions: Dict[str, Tuple[int, ...]] = MAX_VERSIONS,
) -> Tuple[List[Path], List[AbiViolation], Dict[str, Dict[str, Tuple[int, ...]]]]:
    elfs = discover_linux_elfs(build_dir, require_packs=require_packs)
    all_violations: List[AbiViolation] = []
    per_elf_peaks: Dict[str, Dict[str, Tuple[int, ...]]] = {}
    for elf in elfs:
        viols, peaks = inspect_elf(elf, max_versions)
        all_violations.extend(viols)
        per_elf_peaks[str(elf)] = peaks
    return elfs, all_violations, per_elf_peaks


def _fmt_ver(v: Optional[Tuple[int, ...]]) -> str:
    if v is None:
        return "-"
    if v[2] == 0:
        return f"{v[0]}.{v[1]}"
    return f"{v[0]}.{v[1]}.{v[2]}"


class TestLinuxElfAbiFloor(unittest.TestCase):
    def test_detects_glibc_239_and_243_and_newer_libstdcxx(self) -> None:
        sample = "\n".join([
            "Symbol table '.dynsym' contains 6 entries:",
            "   Num:    Value          Size Type    Bind   Vis      Ndx Name",
            "     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND sqrtf@GLIBC_2.43 (8)",
            "     2: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND exp10@GLIBC_2.39 (7)",
            "     3: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND _Zfoo@GLIBCXX_3.4.33 (6)",
            "     4: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND __cxa_call_terminate@CXXABI_1.3.15 (5)",
            "     5: 000000000008bf30    29 FUNC    GLOBAL DEFAULT   16 sqrtf@@GLIBC_2.43",
        ])
        viols, peaks = check_readelf_output("fake-core", sample)
        self.assertEqual(len(viols), 4)
        self.assertEqual({v.family for v in viols}, {"GLIBC", "GLIBCXX", "CXXABI"})
        self.assertEqual(peaks["GLIBC"], (2, 43, 0))
        self.assertEqual(peaks["GLIBCXX"], (3, 4, 33))
        self.assertEqual(peaks["CXXABI"], (1, 3, 15))

    def test_accepts_ubuntu2404_floor_symbols(self) -> None:
        sample = "\n".join([
            "Symbol table '.dynsym' contains 5 entries:",
            "   Num:    Value          Size Type    Bind   Vis      Ndx Name",
            "     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND sqrtf@GLIBC_2.2.5 (2)",
            "     2: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND __isoc23_strtol@GLIBC_2.38 (3)",
            "     3: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND _Zbar@GLIBCXX_3.4.32 (4)",
            "     4: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND __cxa_pure_virtual@CXXABI_1.3.14 (5)",
        ])
        viols, peaks = check_readelf_output("good-core", sample)
        self.assertEqual(viols, [])
        self.assertEqual(peaks["GLIBC"], (2, 38, 0))
        self.assertEqual(peaks["GLIBCXX"], (3, 4, 32))
        self.assertEqual(peaks["CXXABI"], (1, 3, 14))

    def test_live_build_dir_elfs_if_configured(self) -> None:
        if not sys.platform.startswith("linux"):
            self.skipTest("Linux ELF ABI floor check skips on non-Linux hosts")
        if shutil.which("readelf") is None:
            self.skipTest("readelf not available on PATH")
        build_dir = os.environ.get("MAYA_ELF_ABI_BUILD_DIR", "").strip()
        if not build_dir:
            self.skipTest("MAYA_ELF_ABI_BUILD_DIR not set")
        elfs, viols, _ = check_build_dir(Path(build_dir))
        self.assertGreaterEqual(len(elfs), 7)
        self.assertEqual(
            viols,
            [],
            "ELF ABI floor violations:\n" + "\n".join(v.format() for v in viols),
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Linux ELF ABI floor checker (GLIBC <= 2.38, GLIBCXX <= 3.4.32, CXXABI <= 1.3.14)")
    ap.add_argument("--check-dir", type=Path, help="Build directory containing maya-core, modules/, and packs/")
    ap.add_argument("--require-pack", action="append", default=[], help="Backend pack ID required under packs/<id>/")
    ap.add_argument("--ctest-skip", action="store_true", help="Exit 77 on non-Linux hosts for CTest SKIP_RETURN_CODE")
    args, rest = ap.parse_known_args(argv)

    if args.check_dir is None:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLinuxElfAbiFloor)
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if res.wasSuccessful() else 1

    if not sys.platform.startswith("linux"):
        print(f"SKIP: Linux ELF ABI floor check skipped on {sys.platform}")
        return 77 if args.ctest_skip else 0

    if shutil.which("readelf") is None:
        print("FAIL: readelf not found on Linux host", file=sys.stderr)
        return 1

    elfs, viols, peaks = check_build_dir(args.check_dir, require_packs=args.require_pack)
    for elf in elfs:
        p = peaks[str(elf)]
        print(
            f"ELF {elf.name}: max GLIBC={_fmt_ver(p.get('GLIBC'))} "
            f"GLIBCXX={_fmt_ver(p.get('GLIBCXX'))} CXXABI={_fmt_ver(p.get('CXXABI'))}"
        )
    if viols:
        print(f"FAIL: {len(viols)} ABI floor violation(s):", file=sys.stderr)
        for v in viols:
            print(f"  {v.format()}", file=sys.stderr)
        return 1
    print(f"PASS: checked {len(elfs)} Linux ELF(s), 0 ABI floor violations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
