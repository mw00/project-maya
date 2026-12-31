# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/packs.md
"""Check Windows deployment from an engine and one or more staged pack folders."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def check(engine, folders):
    runtime = {"hip-win": "amdhip64*.dll", "sycl": "sycl[0-9]*.dll"}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = root / engine.name
        shutil.copy2(engine, exe)
        # Allow only the host compiler's CPU math libraries beside the engine.
        for name in ("libmmd.dll", "svml_dispmd.dll"):
            dll = engine.parent / name
            if dll.is_file():
                shutil.copy2(dll, root / name)
        work = root / "work"
        work.mkdir()
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "SystemDrive")}
        env.update(PATH=str(Path(env["SystemRoot"]) / "System32"), TEMP=tmp, TMP=tmp)
        expected = []

        def read_tables():
            result = subprocess.run([exe, "--backends"], cwd=work, env=env,
                                    capture_output=True, text=True, timeout=30)
            line = " ".join(["cpu", *sorted(expected)])
            if result.returncode or result.stderr or result.stdout.splitlines() != [line]:
                raise AssertionError((line, result))
            print(line)

        read_tables()
        for folder in folders:
            source = folder if folder.is_absolute() else engine.parent / "packs" / folder
            pack = source.name
            if not any(source.glob(runtime[pack])):
                raise AssertionError(f"No {runtime[pack]} runtime in {source}")
            shutil.copytree(source, root / "packs" / pack)
            expected.append(pack.split("-")[0])
            read_tables()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: windows.py ENGINE PACK_FOLDER [PACK_FOLDER ...]")
    check(Path(sys.argv[1]).resolve(), [Path(arg) for arg in sys.argv[2:]])
