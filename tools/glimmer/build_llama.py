#!/usr/bin/env python3
"""tools/glimmer/build_llama.py - build llama.cpp for maya-glimmer.

maya-glimmer (src/glimmer) runs Muse Glimmer 1.5 on llama.cpp's muse-glimmer graph: the llama + ggml shared libraries
built from the checkout in third_party/llama.cpp (the commit Maya's setup pins).  This configures and builds them into
build-glimmer-llama/, the folder cmake/glimmer.cmake picks up by default.

    py tools/glimmer/build_llama.py                  # CUDA, the GPU's own compute capability
    py tools/glimmer/build_llama.py --cpu            # CPU only (no CUDA toolkit needed)
    py tools/glimmer/build_llama.py --cuda-arch 86   # a given sm_XX (86 RTX 30, 89 RTX 40, 120 RTX 50)

Needs CMake 3.24+, Ninja and a C++17 compiler: on Windows Visual Studio's C++ build tools (the script calls their
vcvars64.bat itself when run from an ordinary prompt), and for a CUDA build the CUDA toolkit's nvcc.

Then build maya-glimmer itself (cmake/glimmer.cmake; see docs/MUSE-GLIMMER.md):

    cmake -S . -B build-glimmer -G Ninja -DMAYA_GLIMMER_ONLY=ON
    cmake --build build-glimmer --target maya-glimmer
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIN = os.name == "nt"

try:                                    # Maya's own vcvars64.bat lookup and CUDA-toolset guard (setup.py, no side effects)
    sys.path.insert(0, str(ROOT))
    import setup as S  # noqa: E402
except Exception:                       # noqa: BLE001 - a standalone copy still works from a developer prompt
    S = None


def die(msg: str) -> int:
    print("tools/glimmer/build_llama.py: " + msg, file=sys.stderr)
    return 2


def find_cmake() -> str:
    env = os.environ.get("MAYA_CMAKE") or os.environ.get("CMAKE")
    if env and Path(env).is_file():
        return str(env)
    c = shutil.which("cmake")
    if c:
        return c
    if WIN and S is not None:
        vcvars = S.find_vcvars(cuda=False)
        if vcvars is not None:
            c = str(vcvars.parents[3] / "Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe")
            if Path(c).is_file():
                return c
    raise FileNotFoundError("cmake was not found: put CMake on PATH, or install Visual Studio's C++ CMake tools")


def find_ninja() -> str | None:
    n = shutil.which("ninja")
    if n:
        return n
    if WIN and S is not None:
        vcvars = S.find_vcvars(cuda=False)
        if vcvars is not None:
            n = str(vcvars.parents[3] / "Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe")
            if Path(n).is_file():
                return n
    return None


def find_nvcc() -> str | None:
    n = shutil.which("nvcc")
    if n:
        return n
    for key in ("CUDA_PATH", "CUDA_HOME"):
        base = os.environ.get(key)
        if base:
            p = Path(base) / "bin" / ("nvcc.exe" if WIN else "nvcc")
            if p.is_file():
                return str(p)
    return None


def detect_cuda_arch(nvcc: str | None) -> str:
    """The CUDA arch ("86") of this PC's first NVIDIA GPU: nvidia-smi's compute_cap; else a guess from the GPU name."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=15)
        if out.returncode == 0:
            m = re.search(r"(\d+)\.(\d+)", out.stdout)
            if m:
                return m.group(1) + m.group(2)
    except (OSError, subprocess.SubprocessError):
        pass
    if nvcc:
        try:
            out = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=15)
            m = re.search(r"release (\d+)\.(\d+)", out.stdout)
            if m and int(m.group(1)) >= 12:
                # CUDA 12.x/13.x support many generations: a safe default is Ampere (8.6), what Maya's own build asks
                return "86"
        except (OSError, subprocess.SubprocessError):
            pass
    return "86"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build llama.cpp's libraries for maya-glimmer")
    ap.add_argument("--llama-dir", default=str(ROOT / "third_party" / "llama.cpp"), help="llama.cpp checkout")
    ap.add_argument("--build-dir", default=str(ROOT / "build-glimmer-llama"), help="where the build goes")
    ap.add_argument("--cuda-arch", default=os.environ.get("MAYA_GLIMMER_CUDA_ARCH", ""),
                    help="CMAKE_CUDA_ARCHITECTURES (e.g. 86); default: this GPU's")
    ap.add_argument("--cpu", action="store_true", help="build without CUDA (GGML_CUDA=OFF)")
    ap.add_argument("--jobs", type=int, default=0, help="parallel build jobs (default: CMake's)")
    ap.add_argument("--clean", action="store_true", help="remove the build dir first")
    ap.add_argument("--dry-run", action="store_true", help="print the configure and build commands, run none")
    a = ap.parse_args(argv)

    llama = Path(a.llama_dir).resolve()
    build = Path(a.build_dir).resolve()
    if not (llama / "CMakeLists.txt").is_file():
        return die(f"no llama.cpp checkout at {llama} (run Maya's setup, or pass --llama-dir)")
    try:
        cmake = find_cmake()
    except FileNotFoundError as e:
        return die(str(e))
    ninja = find_ninja()
    if ninja is None and not WIN:
        return die("ninja was not found on PATH (or build with -G 'Unix Makefiles' by editing this script)")
    if a.clean and build.exists():
        print(f"removing {build}")
        shutil.rmtree(build)

    nvcc = None if a.cpu else find_nvcc()
    if not a.cpu and nvcc is None:
        return die("nvcc was not found: install the CUDA toolkit and put its bin on PATH, or pass --cpu")

    conf = [cmake, "-S", str(llama), "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=ON"]
    if ninja:
        conf += [f"-DCMAKE_MAKE_PROGRAM={ninja}"]      # (a Ninja under Visual Studio's tree, off PATH)
    if a.cpu:
        conf += ["-DGGML_CUDA=OFF"]
    else:
        arch = a.cuda_arch or detect_cuda_arch(nvcc)
        conf += ["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"]
        print(f"CUDA build, sm_{arch} ({nvcc})")
    job_args = ["-j", str(a.jobs)] if a.jobs else []
    bld = [cmake, "--build", str(build), "--target", "llama", "mtmd"] + job_args
    if a.dry_run:
        print("> " + " ".join(subprocess.list2cmdline([x]) for x in conf))
        print("> " + " ".join(subprocess.list2cmdline([x]) for x in bld))
        return 0

    if WIN:
        if S is None:
            return die("setup.py could not be imported to find Visual Studio's vcvars64.bat: run this from an "
                       "'x64 Native Tools Command Prompt for VS' instead")
        vcvars = S.find_vcvars(cuda=not a.cpu, nvcc=nvcc)
        if vcvars is None:
            return die("Visual Studio's C++ build tools were not found (Desktop development with C++ with the MSVC "
                       "x64 toolset)")
        extra, note = S.vcvars_args(vcvars, nvcc)
        if note:
            print(note)
        build.mkdir(parents=True, exist_ok=True)
        bat = build / "build-llama.bat"
        lines = ["@echo off", f'call "{vcvars}"{extra} >nul']
        if nvcc:
            lines.append(f'set "PATH={Path(nvcc).parent};%PATH%"')
        lines.append(" ".join(subprocess.list2cmdline([x]) for x in conf) + " || exit /b 3")
        lines.append(" ".join(subprocess.list2cmdline([x]) for x in bld) + " || exit /b 4")
        bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
        print("> " + bat)
        rc = subprocess.run(["cmd", "/c", str(bat)]).returncode
    else:
        print("> " + " ".join(conf))
        if subprocess.run(conf).returncode != 0:
            return die("cmake configure failed")
        print("> " + " ".join(bld))
        rc = subprocess.run(bld).returncode
    if rc != 0:
        return die(f"the llama.cpp build failed (exit {rc})")

    lib = next((p for p in (build / "src" / "llama.lib", build / "src" / "libllama.so",
                            build / "src" / "libllama.dylib") if p.is_file()), None)
    print(f"built: {lib or build / 'src'}  (llama + ggml libraries in {build / 'bin'})")
    print("now build the engine (with Visual Studio's environment on Windows):")
    print("  cmake -S . -B build-glimmer -G Ninja -DMAYA_GLIMMER_ONLY=ON "
          f"-DMAYA_GLIMMER_LLAMA_DIR={build}")
    print("  cmake --build build-glimmer --target maya-glimmer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
