#!/usr/bin/env python3
"""hip_rdna1_isa.py - compile-check hip_compat/dp4a_rdna1.hpp for gfx1010 and gfx1012 and compare its ISA size with the portable
__dp4a of the current hip_compat/intrinsics.hpp (device-only, nothing is run: no gfx1010 card exists on any box).

usage: python -I hip_rdna1_isa.py <worktree> <out dir>
Run through jobq on the owner PC (heavy lock): TheRock ROCm venv C:\\r0222\\rocm-venv (read-only) + the MSVC environment for the host headers.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

wt, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
ROCM_VENV = Path(r"C:\r0222\rocm-venv")
rocm = Path(subprocess.check_output([str(ROCM_VENV / "Scripts" / "rocm-sdk.exe"), "path", "--root"], text=True).strip())


def find_vs():
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / r"Microsoft Visual Studio\Installer\vswhere.exe"
    o = subprocess.check_output([str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
    return Path(o)


def msvc_env(vs):
    bat = vs / r"VC\Auxiliary\Build\vcvars64.bat"
    r = subprocess.run(f'cmd /d /s /c ""{bat}" >nul && set"', capture_output=True, text=True, errors="replace", check=True)
    env = {}
    for line in r.stdout.splitlines():
        k, sep, v = line.partition("=")
        if sep and k:
            env[k.upper()] = v
    return env


env = msvc_env(find_vs())
env["HIP_PLATFORM"] = "amd"
env["HIP_PATH"] = str(rocm)
env["ROCM_PATH"] = str(rocm)
env["PATH"] = f"{rocm / 'bin'};{rocm / 'lib' / 'llvm' / 'bin'};{env.get('PATH', '')}"

NEW = """#include <hip/hip_runtime.h>
#include "strata/hip_compat/dp4a_rdna1.hpp"
extern "C" __global__ void k_new(const int* a, const int* b, const int* c, int* o) {
    const int i = threadIdx.x;
    o[i] = strata::hip_compat::dp4a_rdna1(a[i], b[i], c[i]);
}
"""
OLD = """#include <hip/hip_runtime.h>
#include "strata/hip_compat/intrinsics.hpp"
extern "C" __global__ void k_old(const int* a, const int* b, const int* c, int* o) {
    const int i = threadIdx.x;
    o[i] = __dp4a(a[i], b[i], c[i]);
}
"""
LOOP = """#include <hip/hip_runtime.h>
#include <cstdint>
extern "C" __global__ void k_loop(const int* a, const int* b, const int* c, int* o) {
    const int i = threadIdx.x;
    int r = c[i];
    for (int k = 0; k < 4; ++k) r += (int)(int8_t)((uint32_t)a[i] >> (8 * k)) * (int)(int8_t)((uint32_t)b[i] >> (8 * k));
    o[i] = r;
}
"""
(out / "k_loop.hip.cpp").write_text(LOOP)
(out / "k_new.hip.cpp").write_text(NEW)
(out / "k_old.hip.cpp").write_text(OLD)

clang = None
for cand in (rocm / "lib" / "llvm" / "bin" / "clang++.exe", rocm / "lib" / "llvm" / "bin" / "amdclang++.exe"):
    if cand.exists():
        clang = cand
        break
if clang is None:
    raise SystemExit("no clang++ in the ROCm SDK")


def count(asm):
    global mn
    mn = {}
    n = 0
    in_fn = False
    for ln in asm.splitlines():
        s = ln.strip()
        if s.startswith("k_new:") or s.startswith("k_old:") or s.startswith("k_loop:"):
            in_fn = True
            continue
        if in_fn and s.startswith(".Lfunc_end"):
            break
        if in_fn and s.startswith("v_"):
            n += 1
            mn[s.split()[0]] = mn.get(s.split()[0], 0) + 1
    return n


bad = 0
for arch in ("gfx1010", "gfx1012"):
    res = {}
    for name in ("new", "old", "loop"):
        src = out / f"k_{name}.hip.cpp"
        asm = out / f"k_{name}.{arch}.s"
        cmd = [str(clang), "-x", "hip", f"--offload-arch={arch}", "--cuda-device-only", "-O3", "-S", f"--rocm-path={rocm}", f"--rocm-device-lib-path={rocm.as_posix()}/lib/llvm/amdgcn/bitcode", "-I", str(wt / "engine" / "include"), str(src), "-o", str(asm)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(arch, name, "rc", r.returncode)
        if r.returncode:
            print(r.stderr[-1500:])
            bad += 1
            continue
        res[name] = count(asm.read_text())
        print(arch, name, "VALU instructions in the kernel:", res[name], dict(sorted(mn.items())))
        if name == "new" and any("dot" in k for k in mn):
            print("FAIL: a dot instruction in the new kernel")
            bad += 1
    if len(res) == 3:
        print(arch, "new <= old:", res["new"] <= res["old"], " new <= loop:", res["new"] <= res["loop"])
        if res["new"] > res["old"] or res["new"] > res["loop"]:
            bad += 1
print("RESULT", "FAIL" if bad else "OK")
sys.exit(1 if bad else 0)
