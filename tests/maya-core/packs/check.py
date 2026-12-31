# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md
"""Run the real engine against an isolated installation with no device runtime."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def check(engine, fake, other):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = root / engine.name
        shutil.copy2(engine, exe)
        if os.name == "nt":
            for runtime in ("libmmd.dll", "svml_dispmd.dll"):
                src = engine.parent / runtime
                if src.is_file():
                    shutil.copy2(src, root / runtime)
        work = root / "work"
        relative = Path("packs", "cuda12", "maya-backend-cuda12" + fake.suffix)
        lib = root / relative
        (work / relative.parent).mkdir(parents=True)
        shutil.copy2(fake, work / relative)

        def expect(fault, output="cpu", message="", *, probe=False):
            result = subprocess.run(
                [exe, "--packs" if probe else "--backends"],
                cwd=work, env=dict(os.environ, Q4_TEST_PACK=fault),
                capture_output=True, text=True, timeout=20,
            )
            expected_code = int(probe and bool(message))
            if (result.returncode != expected_code or result.stdout.rstrip() != output
                    or (message not in result.stderr if message else bool(result.stderr))):
                raise AssertionError((fault, result))

        expect("empty")
        lib.parent.mkdir(parents=True)
        expect("absent", message="missing or unsafe")
        lib.write_bytes(b"not a library")
        expect("damaged", message="dlopen_failed")
        shutil.copy2(other, lib)
        expect("symbol", message="missing maya_backend_entry_v2")
        lib.unlink()
        if os.name != "nt":
            lib.symlink_to(fake)
            expect("link", message="unsafe library")
            lib.unlink()
        shutil.copy2(fake, lib)
        expect("good", "cpu\ncuda12\n  cuda:0 test card fixture", probe=True)
        expect("probe", "cpu cuda")
        expect("probe", "cpu\ncuda12", "probe failed", probe=True)
        expect("null", message="null_descriptor")
        expect("major", message="abi_major_mismatch")
        expect("minor", message="abi_minor_too_old")
        expect("short", message="struct_size_mismatch")
        expect("wrong", message="pack_id_mismatch")
        expect("vendor", message="vendor_id_mismatch")
        expect("build", message="build_id_mismatch", probe=True)
        expect("abi", message="ops_table_invalid")
        expect("size", message="ops_table_invalid")
        expect("missing", message="ops_table_invalid")
        (root / "packs" / "cuda13").mkdir()
        expect("duplicate", message="multiple cuda packs")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
