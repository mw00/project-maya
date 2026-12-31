#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# GPU compilers for the compile-only checks of the qwen4moe kernels (tools/qwen4/gpu_compile_check.sh), installed on a
# Linux x86_64 machine without a GPU, without root and without touching the system: everything goes under one prefix,
# and `rm -rf PREFIX` removes it again.
#
#   tools/qwen4/gpu_toolchains.sh [PREFIX]        PREFIX defaults to ./.q4-toolchains (relative to the current directory)
#   source PREFIX/env.sh                          then: tools/qwen4/gpu_compile_check.sh
#
# Written for Ubuntu 24.04 (noble); PyPI and the Ubuntu archive must be reachable (a proxy in HTTPS_PROXY is fine).
# What goes into PREFIX:
#   cuda13/   CUDA 13 from PyPI (nvidia-cuda-nvcc, which brings nvidia-nvvm, nvidia-cuda-crt and nvidia-cuda-runtime,
#             plus nvidia-cuda-cccl): a complete nvcc for sm_75 ... sm_121. CUDA 13 no longer compiles for sm_70.
#   cuda12/   CUDA 12.0 for sm_70 ... sm_90, the oldest toolkit the kernels must build with. The PyPI wheels
#             nvidia-cuda-nvcc-cu12, nvidia-cuda-runtime-cu12 and nvidia-cuda-cccl-cu12 (12.0.x) give ptxas, libdevice
#             and the headers, but no Linux nvcc-cu12 wheel carries the nvcc driver, so the driver programs (nvcc, cicc,
#             cudafe++, fatbinary, nvlink, bin2c) come from Ubuntu's nvidia-cuda-toolkit 12.0.140 package, nv/target
#             from Ubuntu's libcu++-dev (the 12.0 cccl wheel lacks it), and the host compiler is g++-12 (nvcc 12.0
#             refuses gcc 13): the system's if it has one, else unpacked into gcc12/.
#   rocm/     HIP 5.7.1 from the Ubuntu archive: hipcc, clang-17, lld-17, libamdhip64-dev, rocm-device-libs-17 and the
#             rest of their dependency closure that this machine lacks, unpacked from the .debs (not installed).
#             Targets gfx906 gfx90a gfx942 gfx1030 gfx1100 gfx1101 gfx1102 gfx1150 gfx1151.
#   rocm/gfx12-bitcode/  clang-17 does not know RDNA4 (gfx1200, gfx1201). As a compile-only stand-in, the system's
#             clang >= 18 (apt-get install clang-18 lld-18 llvm-18) compiles the same HIP 5.7 headers against these
#             device libraries plus ISA-version stubs for gfx1200/gfx1201. Real RDNA4 builds need ROCm >= 6.3.
#   env.sh    `source PREFIX/env.sh` sets Q4_* (read by gpu_compile_check.sh), the variables hipcc needs, and PATH.
#
# Environment:
#   Q4_TC_ONLY=cuda13,cuda12,rocm   install only these parts (comma list; default all three)
#   Q4_CUDA13_NVCC=13.5.37          nvidia-cuda-nvcc version (pip brings the matching nvvm, crt and runtime)
#   Q4_CUDA13_CCCL=13.3.5.0.6       nvidia-cuda-cccl version
#   PYTHON=python3                  the Python whose pip installs the wheels
#
# Idempotent and safe to re-run: a part is skipped when the first line of its stamp (PREFIX/<part>/.q4-ok) names the
# versions this script pins and its compiler still runs. That check needs neither the network nor apt, so a prefix
# restored from a cache works without 'apt-get update'. The stamp's second line records the package versions that were
# actually installed. A part that must be (re)installed is built and self-tested in PREFIX/<part>.new and replaces the
# old directory only then, so a failed download leaves the previous install in place. Runs that share a prefix take
# turns (flock on PREFIX/.q4-lock). Delete a stamp, or a part's directory, to install it again.
# Download: about 400 MB; disk: about 1 GB.

set -euo pipefail

case "${1:-}" in
    -h | --help)
        awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
        exit 0
        ;;
esac

PREFIX_ARG=${1:-./.q4-toolchains}
LOCK_WAIT=${Q4_TC_LOCK_WAIT:-3600}  # seconds to wait for another run on the same prefix
ONLY=${Q4_TC_ONLY:-cuda13,cuda12,rocm}
CUDA13_NVCC=${Q4_CUDA13_NVCC:-13.5.37}
CUDA13_CCCL=${Q4_CUDA13_CCCL:-13.3.5.0.6}
# CUDA 12.0.1: the versions in Ubuntu noble's nvidia-cuda-toolkit 12.0.140~12.0.1, so the PyPI headers match its nvcc
CUDA12_NVCC=12.0.140
CUDA12_RT=12.0.146
CUDA12_CCCL=12.0.140
PY=${PYTHON:-python3}
# packages in the HIP closure that only matter at run time on a machine with a GPU (or for debconf)
SKIP_DEBS='^(kmod|pciutils|pci\.ids|libpci3|cdebconf|libdebian-installer4|libnewt0\.52|libtextwrap1|debconf)$'

say() { printf '[gpu_toolchains] %s\n' "$*"; }
die() { printf '[gpu_toolchains] error: %s\n' "$*" >&2; exit 1; }
want() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
need_cmd() { command -v "$1" >/dev/null 2>&1 || die "'$1' is needed: $2"; }

for part in ${ONLY//,/ }; do
    case "$part" in cuda13 | cuda12 | rocm) ;; *) die "Q4_TC_ONLY: unknown part '$part' (cuda13, cuda12, rocm)" ;; esac
done
[ "$(uname -s)" = Linux ] || die "this installer is for Linux (Windows: see docs/maya-core/GPU_DESIGN.md, Portability)"
[ "$(uname -m)" = x86_64 ] || die "this installer is for x86_64"

mkdir -p "$PREFIX_ARG"
P=$(cd "$PREFIX_ARG" && pwd)
# one run at a time per prefix (two CI jobs sharing a cache directory, say): the lock is released when this shell exits
if command -v flock >/dev/null 2>&1; then
    exec 9>"$P/.q4-lock"
    if ! flock -n 9; then
        say "waiting for another run on $P (up to $LOCK_WAIT s)"
        flock -w "$LOCK_WAIT" 9 || die "another gpu_toolchains.sh still holds $P/.q4-lock"
    fi
else
    say "no flock on this machine: runs that share $P are not serialised"
fi
WORK=$(mktemp -d "${TMPDIR:-/tmp}/q4tc.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

# --------------------------------------------------------------------------------------------------------------------
# helpers

pip_target() {  # pip_target DIR PIP-ARGS...: install wheels into DIR (a plain directory, not an environment)
    local dir=$1
    shift
    "$PY" -m pip install --quiet --disable-pip-version-check --no-warn-script-location --no-input --upgrade \
        --target "$dir" "$@" >"$WORK/pip.log" 2>&1 || { cat "$WORK/pip.log" >&2; die "pip install failed"; }
}

apt_candidate() {  # apt_candidate PKG: the version apt would install, empty if none
    apt-cache policy "$1" 2>/dev/null | awk '/Candidate:/ { if ($2 != "(none)") print $2 }'
}

deb_closure() {  # deb_closure PKG...: PKG... and the packages of their dependency closure this machine has not installed
    {
        printf '%s\n' "$@"
        apt-cache depends --recurse --no-recommends --no-suggests --no-conflicts --no-breaks --no-replaces \
            --no-enhances "$@" 2>/dev/null | grep -v '^[[:space:]<]' | sort -u | while read -r p; do
            dpkg-query -W -f='${Status}\n' "$p" 2>/dev/null | grep -q '^install ok installed$' || printf '%s\n' "$p"
        done
    } | grep -Ev "$SKIP_DEBS" | sort -u
}

deb_unpack() {  # deb_unpack DEST PKG...: download the .debs (no root needed) and unpack them into DEST
    local dest=$1
    shift
    [ $# -gt 0 ] || return 0
    local dl
    dl=$(mktemp -d "$WORK/debs.XXXXXX")
    mkdir -p "$dest"
    (cd "$dl" && apt-get download "$@") >"$WORK/apt.log" 2>&1 || {
        cat "$WORK/apt.log" >&2
        die "apt-get download failed (out-of-date package lists? 'sudo apt-get update')"
    }
    local d
    for d in "$dl"/*.deb; do
        dpkg-deb -x "$d" "$dest"
        # what was installed (not what apt offers today): one package=version per line
        dpkg-deb --show --showformat='${Package}=${Version}\n' "$d" >>"$dest/.q4-debs"
    done
    sort -u -o "$dest/.q4-debs" "$dest/.q4-debs"
    say "  unpacked $# packages ($(du -sm "$dl" | cut -f1) MB of .debs)"
    rm -rf "$dl"
    # an absolute symlink in a package points into the system: point it into DEST instead
    local l t
    while IFS= read -r l; do
        t=$(readlink "$l")
        if [ -e "$dest$t" ] || [ -L "$dest$t" ]; then
            ln -sfn "$(realpath -m --relative-to="$(dirname "$l")" "$dest$t")" "$l"
        fi
    done < <(find "$dest" -type l -lname '/*' 2>/dev/null)
}

deb_versions() {  # deb_versions DIR PKG...: "pkg=version ..." of these packages, as deb_unpack recorded them in DIR
    local dir=$1 p v out=""
    shift
    for p in "$@"; do
        v=$(awk -F= -v p="$p" '$1 == p { print $2 }' "$dir/.q4-debs" 2>/dev/null)
        out="$out $p=${v:-?}"
    done
    printf '%s' "${out# }"
}

pip_versions() {  # pip_versions DIR: "name=version ..." of the wheels pip installed into DIR
    local m out=""
    for m in "$1"/*.dist-info/METADATA; do
        [ -f "$m" ] || continue
        out="$out $(awk '/^Name: / { n = $2 } /^Version: / { v = $2 } END { print n "=" v }' "$m")"
    done
    printf '%s' "${out# }"
}

need_apt() {  # the tools a (re)install from the Ubuntu archive needs; not needed when the stamps are good
    need_cmd apt-cache "$1"
    need_cmd apt-get "$1"
    need_cmd dpkg-deb "$1"
}

stamp_ok() {  # stamp_ok FILE SPEC: the part was installed for SPEC (the stamp's first line)
    [ -f "$1" ] && [ "$(head -n 1 "$1")" = "$2" ]
}

stamp_installed() {  # stamp_installed FILE: the versions the stamp's second line records
    sed -n '2s/^installed: //p' "$1" 2>/dev/null
}

write_stamp() {  # write_stamp FILE SPEC INSTALLED
    printf '%s\ninstalled: %s\n' "$2" "$3" >"$1.tmp"
    mv "$1.tmp" "$1"
}

swap_in() {  # swap_in DIR: DIR.new (built and self-tested) replaces DIR
    rm -rf "$1.old"
    if [ -e "$1" ]; then mv "$1" "$1.old"; fi
    mv "$1.new" "$1"
    rm -rf "$1.old"
}

write_probe() {  # a small kernel for the self-tests: a warp shuffle, bf16, a math function
    cat >"$WORK/probe.cu" <<'EOF'
// Project Maya - qwen4moe: toolchain self-test kernel
#if defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
typedef __hip_bfloat16 q4p_bf16;
#define Q4P_SHFL_XOR(v, o) __shfl_xor((v), (o))
#else
#include <cuda_runtime.h>
#include <cuda_bf16.h>
typedef __nv_bfloat16 q4p_bf16;
#define Q4P_SHFL_XOR(v, o) __shfl_xor_sync(0xffffffffu, (v), (o))
#endif
__global__ void q4_probe(float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) {
        v += Q4P_SHFL_XOR(v, o);
    }
    const q4p_bf16 b = __float2bfloat16(v);
    if (i < n) {
        x[i] = expf(__bfloat162float(b));
    }
}
EOF
}

nvcc_release() {  # nvcc_release NVCC: "13.5" or similar
    "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p'
}

# --------------------------------------------------------------------------------------------------------------------
# CUDA 13 (PyPI)

install_cuda13() {
    local d="$P/cuda13" st="cuda13 nvcc=$CUDA13_NVCC cccl=$CUDA13_CCCL"
    local nvcc="$d/nvidia/cu13/bin/nvcc"
    if stamp_ok "$d/.q4-ok" "$st" && [ -n "$(nvcc_release "$nvcc")" ]; then
        say "cuda13: already installed (nvcc $(nvcc_release "$nvcc"))"
        return 0
    fi
    need_cmd "$PY" "Python 3 with pip installs the CUDA wheels"
    "$PY" -m pip --version >/dev/null 2>&1 || die "cuda13: '$PY -m pip' does not run (apt-get install python3-pip)"
    need_cmd g++ "nvcc 13 uses the system C++ compiler (gcc 13 on Ubuntu 24.04) as its host compiler"
    say "cuda13: pip nvidia-cuda-nvcc==$CUDA13_NVCC (+ nvvm, crt, runtime) and nvidia-cuda-cccl==$CUDA13_CCCL"
    local n="$d.new"
    rm -rf "$n"
    pip_target "$n" "nvidia-cuda-nvcc==$CUDA13_NVCC" "nvidia-cuda-cccl==$CUDA13_CCCL"
    [ -x "$n/nvidia/cu13/bin/nvcc" ] || die "cuda13: the wheels did not provide nvidia/cu13/bin/nvcc"
    write_probe
    "$n/nvidia/cu13/bin/nvcc" -c "$WORK/probe.cu" -o "$WORK/probe13.o" -gencode arch=compute_75,code=sm_75 \
        -gencode arch=compute_120,code=sm_120 -Werror all-warnings -Xcompiler -Wall,-Werror >"$WORK/cc.log" 2>&1 ||
        { cat "$WORK/cc.log" >&2; die "cuda13: self-test failed"; }
    write_stamp "$n/.q4-ok" "$st" "$(pip_versions "$n")"
    swap_in "$d"
    say "cuda13: ok (nvcc $(nvcc_release "$nvcc"); sm_75 + sm_120 self-test passed)"
}

# --------------------------------------------------------------------------------------------------------------------
# CUDA 12.0 (PyPI headers + Ubuntu nvcc driver + g++-12)

# g++-12 for nvcc 12.0 (which refuses gcc 13): the system's if it has one, else unpacked into PREFIX/gcc12 (with its
# own stamp, so that a reinstall of cuda12 reuses it). Sets GCC12: the host compiler, relative to PREFIX when it is
# in there.
GCC12=""
install_gcc12() {
    if command -v g++-12 >/dev/null 2>&1; then
        GCC12=$(command -v g++-12)
        return 0
    fi
    local g="$P/gcc12" rel=gcc12/usr/bin/x86_64-linux-gnu-g++-12 st="gcc12 g++-12 from the Ubuntu archive"
    if stamp_ok "$g/.q4-ok" "$st" && "$P/$rel" --version >/dev/null 2>&1; then
        GCC12=$rel
        return 0
    fi
    need_apt "g++-12 comes from the Ubuntu archive"
    say "cuda12: no g++-12 on this machine; unpacking it from the Ubuntu archive into $g"
    rm -rf "$g.new"
    local pkgs
    pkgs=$(deb_closure cpp-12 gcc-12 g++-12 gcc-12-base libgcc-12-dev libstdc++-12-dev)
    # shellcheck disable=SC2086
    deb_unpack "$g.new" $pkgs
    "$g.new/usr/bin/x86_64-linux-gnu-g++-12" --version >/dev/null 2>&1 || die "cuda12: g++-12 did not unpack"
    write_stamp "$g.new/.q4-ok" "$st" "$(deb_versions "$g.new" g++-12 libstdc++-12-dev)"
    swap_in "$g"
    GCC12=$rel
}

install_cuda12() {
    local d="$P/cuda12"
    # the spec: the PyPI pins plus the Ubuntu toolkit series they pair with (the exact .deb version goes on line 2)
    local st="cuda12 nvcc-cu12=$CUDA12_NVCC runtime-cu12=$CUDA12_RT cccl-cu12=$CUDA12_CCCL toolkit=12.0.140"
    local ccbin=""
    if [ -f "$d/ccbin" ]; then
        ccbin=$(cat "$d/ccbin")
        case "$ccbin" in /*) ;; *) ccbin="$P/$ccbin" ;; esac
    fi
    if stamp_ok "$d/.q4-ok" "$st" && [ -n "$(nvcc_release "$d/bin/nvcc")" ] && "$ccbin" --version >/dev/null 2>&1; then
        say "cuda12: already installed (nvcc $(nvcc_release "$d/bin/nvcc"), host compiler $ccbin)"
        return 0
    fi
    need_apt "the CUDA 12 nvcc driver comes from the Ubuntu archive"
    need_cmd "$PY" "Python 3 with pip installs the CUDA wheels"
    local tk_ver
    tk_ver=$(apt_candidate nvidia-cuda-toolkit)
    case "$tk_ver" in
        12.0.140*) ;;
        "") die "cuda12: apt has no nvidia-cuda-toolkit (Ubuntu 24.04 with multiverse enabled; 'sudo apt-get update')" ;;
        *) die "cuda12: apt offers nvidia-cuda-toolkit $tk_ver; this script pairs 12.0.140 (Ubuntu 24.04) with PyPI" ;;
    esac
    install_gcc12
    local rel=$GCC12
    case "$rel" in /*) ccbin=$rel ;; *) ccbin="$P/$rel" ;; esac
    say "cuda12: pip nvidia-cuda-nvcc-cu12==$CUDA12_NVCC nvidia-cuda-runtime-cu12==$CUDA12_RT nvidia-cuda-cccl-cu12==$CUDA12_CCCL"
    local n="$d.new"
    rm -rf "$n"
    mkdir -p "$n/bin/crt" "$n/nvvm/bin" "$n/nvvm/libdevice" "$n/include"
    local py="$WORK/cu12py" deb="$WORK/cu12deb"
    pip_target "$py" --no-deps "nvidia-cuda-nvcc-cu12==$CUDA12_NVCC" "nvidia-cuda-runtime-cu12==$CUDA12_RT" \
        "nvidia-cuda-cccl-cu12==$CUDA12_CCCL"
    say "cuda12: apt nvidia-cuda-toolkit $tk_ver (the nvcc driver programs) and libcu++-dev (nv/target)"
    deb_unpack "$deb" nvidia-cuda-toolkit libcu++-dev
    # the driver programs from the .deb; ptxas and libdevice from the wheel
    cp "$deb/usr/lib/nvidia-cuda-toolkit/bin/nvcc" "$deb/usr/bin/cudafe++" "$deb/usr/bin/fatbinary" \
        "$deb/usr/bin/nvlink" "$deb/usr/bin/bin2c" "$n/bin/"
    cp "$deb/usr/lib/nvidia-cuda-toolkit/bin/crt/"* "$n/bin/crt/"
    cp "$deb/usr/lib/nvidia-cuda-toolkit/bin/cicc" "$n/nvvm/bin/"
    cp "$py/nvidia/cuda_nvcc/bin/ptxas" "$n/bin/"
    cp "$py/nvidia/cuda_nvcc/nvvm/libdevice/libdevice.10.bc" "$n/nvvm/libdevice/"
    # headers: runtime, crt, cccl (cub, thrust, cuda/), then libcu++ only where the wheels have nothing (nv/)
    local s
    for s in cuda_runtime cuda_nvcc cuda_cccl; do
        cp -r "$py/nvidia/$s/include/." "$n/include/"
    done
    [ -e "$n/include/nv" ] || cp -r "$deb/usr/include/nv" "$n/include/"
    rm -f "$n/include/__init__.py"
    cat >"$n/bin/nvcc.profile" <<'EOF'
TOP              = $(_HERE_)/..
NVVMIR_LIBRARY_DIR = $(TOP)/nvvm/libdevice
LD_LIBRARY_PATH += $(TOP)/lib:
PATH            += $(TOP)/nvvm/bin:$(_HERE_):
INCLUDES        +=  "-I$(TOP)/include" $(_SPACE_)
LIBRARIES        =+ $(_SPACE_) "-L$(TOP)/lib/stubs" "-L$(TOP)/lib"
CUDAFE_FLAGS    +=
PTXAS_FLAGS     +=
EOF
    printf '%s' "$rel" >"$n/ccbin"
    write_probe
    "$n/bin/nvcc" -ccbin "$ccbin" -c "$WORK/probe.cu" -o "$WORK/probe12.o" -gencode arch=compute_70,code=sm_70 \
        -gencode arch=compute_90,code=sm_90 -Werror all-warnings -Xcompiler -Wall,-Werror >"$WORK/cc.log" 2>&1 ||
        { cat "$WORK/cc.log" >&2; die "cuda12: self-test failed"; }
    write_stamp "$n/.q4-ok" "$st" \
        "$(deb_versions "$deb" nvidia-cuda-toolkit libcu++-dev) $(pip_versions "$py") host=$("$ccbin" -dumpfullversion)"
    swap_in "$d"
    say "cuda12: ok (nvcc $(nvcc_release "$d/bin/nvcc"); sm_70 + sm_90 self-test passed; host compiler $ccbin)"
}

# --------------------------------------------------------------------------------------------------------------------
# HIP 5.7.1 (Ubuntu) and the gfx12 stand-in

find_llvm_ge18() {  # the bin directory of a system LLVM >= 18 with clang++, llvm-dis, llvm-as and ld.lld
    local v b
    for v in 22 21 20 19 18; do
        b=/usr/lib/llvm-$v/bin
        if [ -x "$b/clang++" ] && [ -x "$b/llvm-dis" ] && [ -x "$b/llvm-as" ] && [ -x "$b/ld.lld" ]; then
            printf '%s' "$b"
            return 0
        fi
    done
    return 1
}

rocm_selftest() {  # rocm_selftest ROOT: compile the probe the way CMake's HIP language calls clang, then as hipcc does
    local r=$1 clang="$1/lib/llvm-17/bin/clang++" bc="$1/lib/llvm-17/lib/clang/17/amdgcn/bitcode"
    (
        export LD_LIBRARY_PATH="$r/lib/x86_64-linux-gnu:$r/lib/llvm-17/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        "$clang" -x hip --offload-arch=gfx1100 --offload-arch=gfx906 -c "$WORK/probe.cu" -o "$WORK/probe_hip.o" \
            --rocm-path="$r" --rocm-device-lib-path="$bc" -Wall -Werror >"$WORK/cc.log" 2>&1 ||
            { cat "$WORK/cc.log" >&2; die "rocm: clang-17 self-test failed"; }
        if command -v perl >/dev/null 2>&1; then
            HIP_PATH="$r" ROCM_PATH="$r" HIP_CLANG_PATH="$r/lib/llvm-17/bin" HIP_PLATFORM=amd DEVICE_LIB_PATH="$bc" \
                PERL5LIB="$r/share/perl5${PERL5LIB:+:$PERL5LIB}" "$r/bin/hipcc" -x hip --offload-arch=gfx1030 \
                -c "$WORK/probe.cu" -o "$WORK/probe_hipcc.o" -Wall -Werror >"$WORK/cc.log" 2>&1 ||
                { cat "$WORK/cc.log" >&2; die "rocm: hipcc self-test failed"; }
        fi
    )
}

install_rocm() {
    local d="$P/rocm" devlibs="rocm-device-libs-17"
    # the spec: the HIP release and the LLVM this script lays out (the exact .deb versions go on the stamp's line 2)
    local st="rocm hip=5.7 $devlibs clang-17 lld-17"
    local r="$d/usr"
    local clang="$r/lib/llvm-17/bin/clang++" bc="$r/lib/llvm-17/lib/clang/17/amdgcn/bitcode"
    if stamp_ok "$d/.q4-ok" "$st" && [ -d "$bc" ] &&
        LD_LIBRARY_PATH="$r/lib/x86_64-linux-gnu:$r/lib/llvm-17/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$clang" --version >/dev/null 2>&1; then
        say "rocm: already installed ($(stamp_installed "$d/.q4-ok" | cut -d' ' -f1-2))"
    else
        need_apt "HIP comes from the Ubuntu archive"
        local hip_ver dl_ver
        hip_ver=$(apt_candidate hipcc)
        dl_ver=$(apt_candidate "$devlibs")
        case "$hip_ver" in
            5.7.*) ;;
            "") die "rocm: apt has no hipcc (Ubuntu 24.04 with universe enabled; 'sudo apt-get update')" ;;
            *) die "rocm: apt offers hipcc $hip_ver; this script lays out Ubuntu 24.04's HIP 5.7 with clang 17" ;;
        esac
        [ -n "$dl_ver" ] || die "rocm: apt has no $devlibs (this script follows Ubuntu 24.04's HIP 5.7)"
        say "rocm: apt hipcc $hip_ver, libamdhip64-dev, $devlibs, clang-17, lld-17 and the dependencies this machine lacks"
        local n="$d.new" pkgs
        rm -rf "$n"
        pkgs=$(deb_closure hipcc libamdhip64-dev "$devlibs" clang-17 clang-tools-17 libclang-common-17-dev lld-17)
        # shellcheck disable=SC2086
        deb_unpack "$n" $pkgs
        [ -x "$n/usr/lib/llvm-17/bin/clang++" ] || die "rocm: clang-17 did not unpack"
        [ -d "$n/usr/lib/llvm-17/lib/clang/17/amdgcn/bitcode" ] || die "rocm: the device libraries did not unpack"
        write_probe
        rocm_selftest "$n/usr"
        write_stamp "$n/.q4-ok" "$st" "$(deb_versions "$n" hipcc "$devlibs" clang-17 lld-17 libamdhip64-dev)"
        swap_in "$d"
        say "rocm: ok (hipcc $hip_ver, clang 17; gfx1100 + gfx906 self-test passed)"
    fi

    # gfx1200/gfx1201: a newer clang with the same headers and device libraries
    local llvm g12="$d/gfx12-bitcode"
    if ! llvm=$(find_llvm_ge18); then
        say "rocm: no clang >= 18 with lld (apt-get install clang-18 lld-18 llvm-18): gfx1200/gfx1201 will be skipped"
        rm -rf "$g12"
        return 0
    fi
    if [ ! -f "$g12/oclc_isa_version_1201.bc" ] || [ "$(cat "$g12/.llvm" 2>/dev/null)" != "$llvm" ]; then
        rm -rf "$g12.new"
        mkdir -p "$g12.new"
        cp "$bc"/*.bc "$g12.new/"
        local v
        for v in 1200:12000 1201:12001; do
            "$llvm/llvm-dis" "$bc/oclc_isa_version_1100.bc" -o - | sed "s/i32 11000/i32 ${v#*:}/" |
                "$llvm/llvm-as" -o "$g12.new/oclc_isa_version_${v%%:*}.bc"
        done
        printf '%s' "$llvm" >"$g12.new/.llvm"
        swap_in "$g12"
    fi
    write_probe
    if "$llvm/clang++" -x hip --offload-arch=gfx1200 --offload-arch=gfx1201 -c "$WORK/probe.cu" \
        -o "$WORK/probe_g12.o" --rocm-path="$r" --rocm-device-lib-path="$g12" -Wall -Werror >"$WORK/cc.log" 2>&1; then
        say "rocm: gfx12 stand-in ok ($("$llvm/clang++" --version | head -1))"
    else
        cat "$WORK/cc.log" >&2
        say "rocm: the gfx12 stand-in does not compile; gfx1200/gfx1201 will be skipped"
        rm -rf "$g12"
    fi
}

# --------------------------------------------------------------------------------------------------------------------

write_env() {
    # no absolute paths into the prefix: the file finds its prefix when it is sourced; written next to it and renamed,
    # so a reader never sees half a file
    cat >"$P/env.sh.tmp" <<'EOF'
# Project Maya - qwen4moe
# Written by tools/qwen4/gpu_toolchains.sh. Source it (bash) to use the GPU toolchains of this prefix:
#   source PREFIX/env.sh
unset Q4_CUDA13_HOME Q4_CUDA12_HOME Q4_CUDA12_CCBIN Q4_ROCM_HOME Q4_ROCM_CLANG Q4_ROCM_DEVICE_LIBS Q4_GFX12_BITCODE Q4_GFX12_CLANG
Q4_TOOLCHAINS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export Q4_TOOLCHAINS
if [ -f "$Q4_TOOLCHAINS/cuda13/.q4-ok" ]; then
    export Q4_CUDA13_HOME="$Q4_TOOLCHAINS/cuda13/nvidia/cu13"           # nvcc 13: sm_75 ... sm_121
    export PATH="$Q4_CUDA13_HOME/bin:$PATH"
fi
if [ -f "$Q4_TOOLCHAINS/cuda12/.q4-ok" ]; then
    export Q4_CUDA12_HOME="$Q4_TOOLCHAINS/cuda12"                       # nvcc 12.0: sm_70 ... sm_90
    Q4_CUDA12_CCBIN=$(cat "$Q4_TOOLCHAINS/cuda12/ccbin")                 # its host compiler (g++-12)
    case "$Q4_CUDA12_CCBIN" in /*) ;; *) Q4_CUDA12_CCBIN="$Q4_TOOLCHAINS/$Q4_CUDA12_CCBIN" ;; esac
    export Q4_CUDA12_CCBIN
fi
if [ -f "$Q4_TOOLCHAINS/rocm/.q4-ok" ]; then
    export Q4_ROCM_HOME="$Q4_TOOLCHAINS/rocm/usr"                       # HIP 5.7.1, clang 17
    export Q4_ROCM_CLANG="$Q4_ROCM_HOME/lib/llvm-17/bin/clang++"
    export Q4_ROCM_DEVICE_LIBS="$Q4_ROCM_HOME/lib/llvm-17/lib/clang/17/amdgcn/bitcode"
    export HIP_PATH="$Q4_ROCM_HOME" ROCM_PATH="$Q4_ROCM_HOME" HIP_PLATFORM=amd
    export HIP_CLANG_PATH="$Q4_ROCM_HOME/lib/llvm-17/bin" DEVICE_LIB_PATH="$Q4_ROCM_DEVICE_LIBS"
    export PERL5LIB="$Q4_ROCM_HOME/share/perl5${PERL5LIB:+:$PERL5LIB}"
    export LD_LIBRARY_PATH="$Q4_ROCM_HOME/lib/x86_64-linux-gnu:$Q4_ROCM_HOME/lib/llvm-17/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PATH="$Q4_ROCM_HOME/bin:$PATH"                               # hipcc
    if [ -f "$Q4_TOOLCHAINS/rocm/gfx12-bitcode/.llvm" ]; then
        export Q4_GFX12_BITCODE="$Q4_TOOLCHAINS/rocm/gfx12-bitcode"      # gfx1200/gfx1201 stand-in
        Q4_GFX12_CLANG="$(cat "$Q4_GFX12_BITCODE/.llvm")/clang++"
        export Q4_GFX12_CLANG
    fi
fi
EOF
    mv "$P/env.sh.tmp" "$P/env.sh"
}

failed=""
run_part() {  # each part in its own subshell with errexit on, so one failing part leaves the others
    local rc
    set +e
    (
        set -e
        "install_$1"
    )
    rc=$?
    set -e
    if [ $rc -ne 0 ]; then
        failed="$failed $1"
        # a half-built replacement goes; the previous install, if any, stays as it was
        rm -rf "$P/$1.new" "$P/gcc12.new" "$P/rocm/gfx12-bitcode.new"
    fi
}

say "prefix $P (parts: $ONLY)"
for part in cuda13 cuda12 rocm; do
    if want "$part"; then run_part "$part"; fi
done
write_env

# --------------------------------------------------------------------------------------------------------------------
# how to use them

echo
echo "GPU toolchains in $P"
if [ -f "$P/cuda13/.q4-ok" ]; then
    echo "  CUDA 13.x  $P/cuda13/nvidia/cu13/bin/nvcc -gencode arch=compute_120,code=sm_120 -c k.cu"
fi
if [ -f "$P/cuda12/.q4-ok" ]; then
    cc=$(cat "$P/cuda12/ccbin")
    case "$cc" in /*) ;; *) cc="$P/$cc" ;; esac
    echo "  CUDA 12.0  $P/cuda12/bin/nvcc -ccbin $cc -gencode arch=compute_70,code=sm_70 -c k.cu"
fi
if [ -f "$P/rocm/.q4-ok" ]; then
    echo "  HIP 5.7.1  $P/rocm/usr/lib/llvm-17/bin/clang++ -x hip --offload-arch=gfx1100 -c k.cu \\"
    echo "               --rocm-path=$P/rocm/usr --rocm-device-lib-path=$P/rocm/usr/lib/llvm-17/lib/clang/17/amdgcn/bitcode"
    echo "             or, after 'source $P/env.sh': hipcc -x hip --offload-arch=gfx1100 -c k.cu"
    if [ -f "$P/rocm/gfx12-bitcode/.llvm" ]; then
        echo "  gfx12      $(cat "$P/rocm/gfx12-bitcode/.llvm")/clang++ -x hip --offload-arch=gfx1201 -c k.cu \\"
        echo "               --rocm-path=$P/rocm/usr --rocm-device-lib-path=$P/rocm/gfx12-bitcode   (compile-only stand-in)"
    fi
fi
cat <<EOF

  Every kernel for every architecture:   tools/qwen4/gpu_compile_check.sh --toolchains $P
  The compilers in a shell (Q4_* set, nvcc 13 and hipcc on PATH):   source $P/env.sh
  Remove them:   rm -rf $P
EOF
if [ -n "$failed" ]; then
    say "failed:$failed (see the messages above)"
    exit 1
fi
