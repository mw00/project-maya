#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# GPU compilers for the compile-only checks of the qwen4moe kernels (tools/qwen4/gpu_compile_check.sh), installed on a
# machine without a GPU, without root and without touching the system: everything goes under one prefix, and
# `rm -rf PREFIX` removes it again.
#
#   tools/qwen4/gpu_toolchains.sh [PREFIX]        PREFIX defaults to ./.q4-toolchains (relative to the current directory)
#
# What it puts there (Ubuntu 24.04 "noble", x86_64; PyPI and the Ubuntu archive must be reachable):
#   cuda13/   CUDA 13 from PyPI: nvidia-cuda-nvcc, nvidia-nvvm, nvidia-cuda-crt, nvidia-cuda-runtime, nvidia-cuda-cccl.
#             A complete nvcc; targets sm_75 ... sm_121. CUDA 13 no longer compiles for sm_70 (Volta).
#   cuda12/   CUDA 12.0 for sm_70 ... sm_90, the oldest toolkit the kernels must build with. The PyPI wheels
#             nvidia-cuda-nvcc-cu12, nvidia-cuda-runtime-cu12 and nvidia-cuda-cccl-cu12 (12.0.x) give ptxas, libdevice
#             and the headers, but the Linux nvcc-cu12 wheel carries no nvcc driver, so the driver programs (nvcc,
#             cicc, cudafe++, fatbinary, nvlink) come from Ubuntu's nvidia-cuda-toolkit 12.0.140 package, nv/target
#             from Ubuntu's libcu++-dev (the 12.0 cccl wheel lacks it), and the host compiler is g++-12 (nvcc 12.0
#             refuses gcc 13): the system's if it has one, else unpacked into gcc12/.
#   rocm/     HIP 5.7.1 from the Ubuntu archive: hipcc, clang-17, lld-17, libamdhip64-dev, rocm-device-libs-17 and the
#             rest of their dependency closure that this machine lacks, unpacked from the .debs (not installed).
#             Targets gfx906 gfx90a gfx942 gfx1030 gfx1100 gfx1101 gfx1102 gfx1150 gfx1151.
#   rocm/gfx12-bitcode/  clang-17 does not know RDNA4 (gfx1200, gfx1201). For a compile-only stand-in, a clang >= 18
#             (the system's, else clang-18 unpacked into llvm18/) compiles the same HIP 5.7 headers against these
#             device libraries plus ISA-version stubs for gfx1200/gfx1201. Real RDNA4 builds use ROCm >= 6.3.
#   env.sh    `source PREFIX/env.sh` sets Q4_* (read by gpu_compile_check.sh), the variables hipcc needs, and PATH.
#
# Environment:
#   Q4_TC_ONLY=cuda13,cuda12,rocm   install only these parts (comma list; default all three)
#   Q4_CUDA13_NVCC=13.5.37          nvidia-cuda-nvcc version (nvvm/crt/runtime follow it)
#   Q4_CUDA13_CCCL=13.3.5.0.6       nvidia-cuda-cccl version
#   PYTHON=python3                  the Python whose pip installs the wheels
#
# Idempotent: a part is skipped when its stamp file (PREFIX/<part>/.q4-ok) records the same versions and its compiler
# still runs. Delete the stamp, or the part's directory, to install it again.

set -euo pipefail

PREFIX_ARG=${1:-./.q4-toolchains}
ONLY=${Q4_TC_ONLY:-cuda13,cuda12,rocm}
CUDA13_NVCC=${Q4_CUDA13_NVCC:-13.5.37}
CUDA13_CCCL=${Q4_CUDA13_CCCL:-13.3.5.0.6}
# CUDA 12.0.1: the versions of Ubuntu noble's nvidia-cuda-toolkit 12.0.140~12.0.1, so the PyPI headers match its nvcc
CUDA12_NVCC=12.0.140
CUDA12_RT=12.0.146
CUDA12_CCCL=12.0.140
PY=${PYTHON:-python3}

say() { printf '[gpu_toolchains] %s\n' "$*"; }
die() { printf '[gpu_toolchains] error: %s\n' "$*" >&2; exit 1; }
want() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
need_cmd() { command -v "$1" >/dev/null 2>&1 || die "'$1' is needed: $2"; }

mkdir -p "$PREFIX_ARG"
P=$(cd "$PREFIX_ARG" && pwd)
WORK=$(mktemp -d "${TMPDIR:-/tmp}/q4tc.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

[ "$(uname -s)" = Linux ] || die "this installer is for Linux (see docs/qwen4moe/GPU_DESIGN.md for Windows)"
[ "$(uname -m)" = x86_64 ] || die "this installer is for x86_64"

# --------------------------------------------------------------------------------------------------------------------
# helpers

pip_target() {  # pip_target DIR SPEC...: install wheels (no deps unless asked) into DIR
    local dir=$1
    shift
    "$PY" -m pip install --quiet --disable-pip-version-check --no-warn-script-location --no-input \
        --upgrade --target "$dir" "$@" 2>"$WORK/pip.log" || { cat "$WORK/pip.log" >&2; die "pip install failed"; }
}

apt_candidate() {  # apt_candidate PKG: the version apt would install, empty if none
    apt-cache policy "$1" 2>/dev/null | awk '/Candidate:/ { if ($2 != "(none)") print $2 }'
}

deb_missing_closure() {  # the packages of the dependency closure of "$@" that this machine has not installed
    apt-cache depends --recurse --no-recommends --no-suggests --no-conflicts --no-breaks --no-replaces \
        --no-enhances "$@" 2>/dev/null | grep -v '^[[:space:]<]' | sort -u | while read -r p; do
        [ -n "$p" ] || continue
        dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed' || printf '%s\n' "$p"
    done
}

deb_unpack() {  # deb_unpack DEST PKG...: download the .debs (no root needed) and unpack them into DEST
    local dest=$1
    shift
    [ $# -gt 0 ] || return 0
    local dl="$WORK/debs.$RANDOM"
    mkdir -p "$dl" "$dest"
    (cd "$dl" && apt-get download "$@") >"$WORK/apt.log" 2>&1 || {
        cat "$WORK/apt.log" >&2
        die "apt-get download failed (package lists out of date? run 'sudo apt-get update')"
    }
    local d
    for d in "$dl"/*.deb; do
        dpkg-deb -x "$d" "$dest"
    done
    rm -rf "$dl"
    # an absolute symlink in a package points at the system: point it into DEST instead
    local l t
    find "$dest" -type l -lname '/*' 2>/dev/null | while read -r l; do
        t=$(readlink "$l")
        if [ -e "$dest$t" ]; then ln -sfn "$(realpath --relative-to="$(dirname "$l")" "$dest$t")" "$l"; fi
    done
}

stamp_ok() {  # stamp_ok FILE TEXT: the part is installed with these versions
    [ -f "$1" ] && [ "$(cat "$1")" = "$2" ]
}

probe_cu() {  # a small kernel for the self-tests: warp shuffles, bf16, a math function
    cat >"$WORK/probe.cu" <<'EOF'
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#define Q4P_SHFL(v, o) __shfl_xor((v), (o))
#else
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#define Q4P_SHFL(v, o) __shfl_xor_sync(0xffffffffu, (v), (o))
#endif
__global__ void q4_probe(float * x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += Q4P_SHFL(v, o);
    const __nv_bfloat16 b = __float2bfloat16(v);
    if (i < n) x[i] = expf(__bfloat162float(b));
}
EOF
    # hip_bf16.h names the type __hip_bfloat16
    sed -i 's/#include <hip\/hip_bf16.h>/#include <hip\/hip_bf16.h>\ntypedef __hip_bfloat16 __nv_bfloat16;/' "$WORK/probe.cu"
}

# --------------------------------------------------------------------------------------------------------------------
# CUDA 13 (PyPI)

install_cuda13() {
    local d="$P/cuda13" st="cuda13 nvcc=$CUDA13_NVCC cccl=$CUDA13_CCCL"
    if stamp_ok "$d/.q4-ok" "$st" && "$d/nvidia/cu13/bin/nvcc" --version >/dev/null 2>&1; then
        say "cuda13: already installed ($("$d/nvidia/cu13/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'))"
        return 0
    fi
    need_cmd "$PY" "Python 3 with pip installs the CUDA wheels"
    need_cmd g++ "nvcc 13 uses the system C++ compiler as its host compiler"
    say "cuda13: installing nvidia-cuda-nvcc==$CUDA13_NVCC (+ nvvm, crt, runtime) and nvidia-cuda-cccl==$CUDA13_CCCL"
    rm -rf "$d"
    pip_target "$d" "nvidia-cuda-nvcc==$CUDA13_NVCC" "nvidia-cuda-cccl==$CUDA13_CCCL"
    local nvcc="$d/nvidia/cu13/bin/nvcc"
    [ -x "$nvcc" ] || die "cuda13: the wheels did not provide nvidia/cu13/bin/nvcc"
    probe_cu
    "$nvcc" -c "$WORK/probe.cu" -o "$WORK/probe13.o" -gencode arch=compute_75,code=sm_75 \
        -Werror all-warnings >"$WORK/cc.log" 2>&1 || { cat "$WORK/cc.log" >&2; die "cuda13: self-test failed"; }
    printf '%s' "$st" >"$d/.q4-ok"
    say "cuda13: ok ($("$nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'))"
}

# --------------------------------------------------------------------------------------------------------------------
# CUDA 12.0 (PyPI headers + Ubuntu nvcc driver + g++-12)

install_cuda12() {
    local d="$P/cuda12"
    need_cmd apt-cache "the CUDA 12 nvcc driver comes from the Ubuntu archive"
    local tk_ver
    tk_ver=$(apt_candidate nvidia-cuda-toolkit)
    case "$tk_ver" in
        12.0.140*) ;;
        "") die "cuda12: apt has no nvidia-cuda-toolkit (Ubuntu 24.04 with multiverse; 'sudo apt-get update')" ;;
        *) die "cuda12: apt offers nvidia-cuda-toolkit $tk_ver, this script pairs 12.0.140 (Ubuntu 24.04) with PyPI" ;;
    esac
    local st="cuda12 nvcc-cu12=$CUDA12_NVCC runtime-cu12=$CUDA12_RT cccl-cu12=$CUDA12_CCCL toolkit=$tk_ver"
    if stamp_ok "$d/.q4-ok" "$st" && [ -x "$d/bin/nvcc" ] && "$d/bin/nvcc" --version >/dev/null 2>&1 &&
        [ -x "$(cat "$d/ccbin" 2>/dev/null)" ]; then
        say "cuda12: already installed (12.0, host compiler $(cat "$d/ccbin"))"
        return 0
    fi
    need_cmd "$PY" "Python 3 with pip installs the CUDA wheels"
    say "cuda12: PyPI nvidia-cuda-nvcc-cu12==$CUDA12_NVCC nvidia-cuda-runtime-cu12==$CUDA12_RT nvidia-cuda-cccl-cu12==$CUDA12_CCCL"
    rm -rf "$d"
    mkdir -p "$d/bin/crt" "$d/nvvm/bin" "$d/nvvm/libdevice" "$d/include"
    local py="$WORK/cu12py" deb="$WORK/cu12deb"
    pip_target "$py" --no-deps "nvidia-cuda-nvcc-cu12==$CUDA12_NVCC" "nvidia-cuda-runtime-cu12==$CUDA12_RT" \
        "nvidia-cuda-cccl-cu12==$CUDA12_CCCL"
    say "cuda12: Ubuntu nvidia-cuda-toolkit $tk_ver (the nvcc driver programs) and libcu++-dev (nv/target)"
    deb_unpack "$deb" nvidia-cuda-toolkit libcu++-dev
    # driver programs from the .deb, ptxas and libdevice from the wheel
    cp "$deb/usr/lib/nvidia-cuda-toolkit/bin/nvcc" "$deb/usr/bin/cudafe++" "$deb/usr/bin/fatbinary" \
        "$deb/usr/bin/nvlink" "$deb/usr/bin/bin2c" "$d/bin/"
    cp "$deb/usr/lib/nvidia-cuda-toolkit/bin/crt/"* "$d/bin/crt/"
    cp "$deb/usr/lib/nvidia-cuda-toolkit/bin/cicc" "$d/nvvm/bin/"
    cp "$py/nvidia/cuda_nvcc/bin/ptxas" "$d/bin/"
    cp "$py/nvidia/cuda_nvcc/nvvm/libdevice/libdevice.10.bc" "$d/nvvm/libdevice/"
    # headers: runtime, crt, cccl (cub, thrust, cuda/), then libcu++ for nv/target
    local s
    for s in cuda_runtime cuda_nvcc cuda_cccl; do
        cp -r "$py/nvidia/$s/include/." "$d/include/"
    done
    cp -rn "$deb/usr/include/." "$d/include/"
    rm -f "$d/include/__init__.py" "$d/include/nvvm.h"
    cat >"$d/bin/nvcc.profile" <<'EOF'
TOP              = $(_HERE_)/..
NVVMIR_LIBRARY_DIR = $(TOP)/nvvm/libdevice
LD_LIBRARY_PATH += $(TOP)/lib:
PATH            += $(TOP)/nvvm/bin:$(_HERE_):
INCLUDES        +=  "-I$(TOP)/include" $(_SPACE_)
LIBRARIES        =+ $(_SPACE_) "-L$(TOP)/lib/stubs" "-L$(TOP)/lib"
CUDAFE_FLAGS    +=
PTXAS_FLAGS     +=
EOF
    # host compiler: nvcc 12.0 accepts gcc <= 12
    local ccbin=""
    if command -v g++-12 >/dev/null 2>&1; then
        ccbin=$(command -v g++-12)
    else
        say "cuda12: unpacking g++-12 from the Ubuntu archive into $P/gcc12"
        rm -rf "$P/gcc12"
        # shellcheck disable=SC2046
        deb_unpack "$P/gcc12" $(deb_missing_closure g++-12)
        ccbin="$P/gcc12/usr/bin/x86_64-linux-gnu-g++-12"
        [ -x "$ccbin" ] || die "cuda12: g++-12 did not unpack"
    fi
    printf '%s' "$ccbin" >"$d/ccbin"
    probe_cu
    "$d/bin/nvcc" -ccbin "$ccbin" -c "$WORK/probe.cu" -o "$WORK/probe12.o" -gencode arch=compute_70,code=sm_70 \
        -Werror all-warnings >"$WORK/cc.log" 2>&1 || { cat "$WORK/cc.log" >&2; die "cuda12: self-test failed"; }
    printf '%s' "$st" >"$d/.q4-ok"
    say "cuda12: ok (12.0, sm_70 self-test passed, host compiler $ccbin)"
}

# --------------------------------------------------------------------------------------------------------------------
# HIP 5.7.1 (Ubuntu) and the gfx12 stand-in

find_llvm_ge18() {  # prints the bin dir of a system LLVM >= 18 with clang++, llvm-dis, llvm-as and ld.lld
    local v b
    for v in 20 19 18; do
        b=/usr/lib/llvm-$v/bin
        if [ -x "$b/clang++" ] && [ -x "$b/llvm-dis" ] && [ -x "$b/llvm-as" ] && [ -x "$b/ld.lld" ]; then
            printf '%s' "$b"
            return 0
        fi
    done
    return 1
}

install_rocm() {
    local d="$P/rocm"
    need_cmd apt-cache "HIP comes from the Ubuntu archive"
    local hip_ver
    hip_ver=$(apt_candidate hipcc)
    [ -n "$hip_ver" ] || die "rocm: apt has no hipcc (Ubuntu 24.04 with universe; 'sudo apt-get update')"
    local devlibs=rocm-device-libs-17
    [ -n "$(apt_candidate $devlibs)" ] || devlibs=rocm-device-libs
    local st="rocm hipcc=$hip_ver devlibs=$devlibs:$(apt_candidate $devlibs)"
    local bc="$d/usr/lib/llvm-17/lib/clang/17/amdgcn/bitcode"
    if stamp_ok "$d/.q4-ok" "$st" && [ -x "$d/usr/lib/llvm-17/bin/clang++" ] && [ -d "$bc" ]; then
        say "rocm: already installed (hipcc $hip_ver)"
    else
        say "rocm: unpacking hipcc $hip_ver, libamdhip64-dev, $devlibs and their missing dependencies into $d"
        rm -rf "$d"
        local pkgs
        # runtime-only system packages the compiler never uses
        pkgs=$(deb_missing_closure hipcc libamdhip64-dev "$devlibs" |
            grep -Ev '^(kmod|pciutils|pci\.ids|libpci3|cdebconf|libdebian-installer4|libnewt0\.52|libtextwrap1)$' || true)
        # shellcheck disable=SC2086
        deb_unpack "$d" $pkgs
        [ -x "$d/usr/lib/llvm-17/bin/clang++" ] || die "rocm: clang-17 did not unpack (is it installed system-wide? then its files are not in the closure)"
        [ -d "$bc" ] || die "rocm: the device libraries did not unpack"
        probe_cu
        rocm_env "$d"
        "$d/usr/bin/hipcc" -x hip --offload-arch=gfx1100 --offload-arch=gfx906 -c "$WORK/probe.cu" \
            -o "$WORK/probe_hip.o" -Wall -Werror >"$WORK/cc.log" 2>&1 ||
            { cat "$WORK/cc.log" >&2; die "rocm: hipcc self-test failed"; }
        printf '%s' "$st" >"$d/.q4-ok"
        say "rocm: ok (hipcc $hip_ver; gfx1100 + gfx906 self-test passed)"
    fi

    # gfx1200/gfx1201: a newer clang with the same headers and device libraries
    local llvm
    if ! llvm=$(find_llvm_ge18); then
        llvm="$P/llvm18/usr/lib/llvm-18/bin"
        if [ ! -x "$llvm/clang++" ]; then
            say "rocm: no system clang >= 18 for the gfx12 stand-in; unpacking clang-18 into $P/llvm18"
            rm -rf "$P/llvm18"
            # shellcheck disable=SC2046
            deb_unpack "$P/llvm18" $(deb_missing_closure clang-18 llvm-18 lld-18)
        fi
        [ -x "$llvm/clang++" ] || { say "rocm: no clang >= 18; gfx1200/gfx1201 will be skipped"; return 0; }
    fi
    local g12="$d/gfx12-bitcode"
    if [ ! -f "$g12/oclc_isa_version_1201.bc" ] || [ "$(cat "$g12/.llvm" 2>/dev/null)" != "$llvm" ]; then
        rm -rf "$g12"
        mkdir -p "$g12"
        cp "$bc"/*.bc "$g12/"
        local v
        for v in 1200:12000 1201:12001; do
            "$llvm/llvm-dis" "$bc/oclc_isa_version_1100.bc" -o - | sed "s/i32 11000/i32 ${v#*:}/" |
                "$llvm/llvm-as" -o "$g12/oclc_isa_version_${v%%:*}.bc"
        done
        printf '%s' "$llvm" >"$g12/.llvm"
    fi
    probe_cu
    "$llvm/clang++" -x hip --offload-arch=gfx1200 -c "$WORK/probe.cu" -o "$WORK/probe_g12.o" \
        --rocm-path="$d/usr" --rocm-device-lib-path="$g12" -Wall -Werror >"$WORK/cc.log" 2>&1 ||
        { cat "$WORK/cc.log" >&2; say "rocm: the gfx12 stand-in does not compile; gfx1200/gfx1201 will be skipped"; rm -rf "$g12"; return 0; }
    say "rocm: gfx12 stand-in ok ($("$llvm/clang++" --version | head -1))"
}

rocm_env() {  # the variables hipcc (perl) reads, for a ROCm tree unpacked at $1
    local r="$1/usr"
    export HIP_PATH="$r" ROCM_PATH="$r" HIP_CLANG_PATH="$r/lib/llvm-17/bin" HIP_PLATFORM=amd
    export DEVICE_LIB_PATH="$r/lib/llvm-17/lib/clang/17/amdgcn/bitcode"
    export PERL5LIB="$r/share/perl5${PERL5LIB:+:$PERL5LIB}"
    export LD_LIBRARY_PATH="$r/lib/x86_64-linux-gnu:$r/lib/llvm-17/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
}

# --------------------------------------------------------------------------------------------------------------------

write_env() {
    # no absolute paths: the file finds its prefix when it is sourced, so the prefix can move
    cat >"$P/env.sh" <<'EOF'
# Project Maya - qwen4moe
# Written by tools/qwen4/gpu_toolchains.sh. Source it (bash) to use the GPU toolchains of this prefix:
#   source PREFIX/env.sh
Q4_TOOLCHAINS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export Q4_TOOLCHAINS
if [ -x "$Q4_TOOLCHAINS/cuda13/nvidia/cu13/bin/nvcc" ]; then
    export Q4_CUDA13_HOME="$Q4_TOOLCHAINS/cuda13/nvidia/cu13"          # nvcc 13: sm_75 ... sm_121
fi
if [ -x "$Q4_TOOLCHAINS/cuda12/bin/nvcc" ]; then
    export Q4_CUDA12_HOME="$Q4_TOOLCHAINS/cuda12"                      # nvcc 12.0: sm_70 ... sm_90
    Q4_CUDA12_CCBIN=$(cat "$Q4_TOOLCHAINS/cuda12/ccbin")                # its host compiler (g++-12)
    case "$Q4_CUDA12_CCBIN" in /*) ;; *) Q4_CUDA12_CCBIN="$Q4_TOOLCHAINS/$Q4_CUDA12_CCBIN" ;; esac
    export Q4_CUDA12_CCBIN
fi
if [ -x "$Q4_TOOLCHAINS/rocm/usr/bin/hipcc" ]; then
    export Q4_ROCM_HOME="$Q4_TOOLCHAINS/rocm/usr"                      # hipcc 5.7.1 (clang-17)
    export HIP_PATH="$Q4_ROCM_HOME" ROCM_PATH="$Q4_ROCM_HOME" HIP_PLATFORM=amd
    export HIP_CLANG_PATH="$Q4_ROCM_HOME/lib/llvm-17/bin"
    export DEVICE_LIB_PATH="$Q4_ROCM_HOME/lib/llvm-17/lib/clang/17/amdgcn/bitcode"
    export PERL5LIB="$Q4_ROCM_HOME/share/perl5${PERL5LIB:+:$PERL5LIB}"
    export LD_LIBRARY_PATH="$Q4_ROCM_HOME/lib/x86_64-linux-gnu:$Q4_ROCM_HOME/lib/llvm-17/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PATH="$Q4_ROCM_HOME/bin:$PATH"
    if [ -f "$Q4_TOOLCHAINS/rocm/gfx12-bitcode/.llvm" ]; then
        export Q4_GFX12_BITCODE="$Q4_TOOLCHAINS/rocm/gfx12-bitcode"     # gfx1200/gfx1201 stand-in
        export Q4_GFX12_CLANG="$(cat "$Q4_GFX12_BITCODE/.llvm")/clang++"
    fi
fi
[ -n "${Q4_CUDA13_HOME:-}" ] && export PATH="$Q4_CUDA13_HOME/bin:$PATH"
EOF
}

say "prefix $P (parts: $ONLY)"
want cuda13 && install_cuda13
want cuda12 && install_cuda12
want rocm && install_rocm
write_env

# --------------------------------------------------------------------------------------------------------------------
# how to use them

cat <<EOF

GPU toolchains in $P
EOF
if [ -x "$P/cuda13/nvidia/cu13/bin/nvcc" ]; then
    echo "  CUDA 13   $P/cuda13/nvidia/cu13/bin/nvcc -gencode arch=compute_120,code=sm_120 -c k.cu"
fi
if [ -x "$P/cuda12/bin/nvcc" ]; then
    echo "  CUDA 12.0 $P/cuda12/bin/nvcc -ccbin $(cat "$P/cuda12/ccbin") -gencode arch=compute_70,code=sm_70 -c k.cu"
fi
if [ -x "$P/rocm/usr/bin/hipcc" ]; then
    echo "  HIP 5.7.1 source $P/env.sh; hipcc -x hip --offload-arch=gfx1100 -c k.cu"
    if [ -f "$P/rocm/gfx12-bitcode/.llvm" ]; then
        echo "  gfx12     $(cat "$P/rocm/gfx12-bitcode/.llvm")/clang++ -x hip --offload-arch=gfx1201 \\"
        echo "              --rocm-path=$P/rocm/usr --rocm-device-lib-path=$P/rocm/gfx12-bitcode -c k.cu"
    fi
fi
cat <<EOF

  Check every kernel for every architecture:
    tools/qwen4/gpu_compile_check.sh --toolchains $P
  Use the compilers in a shell (Q4_* variables, hipcc and nvcc 13 on PATH):
    source $P/env.sh
  Remove them:
    rm -rf $P
EOF
