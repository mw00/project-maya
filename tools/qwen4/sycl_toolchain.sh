#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# A SYCL 2020 toolchain for the engine's Intel backend (src/qwen4moe/sycl), installed on a Linux x86_64 machine without
# a GPU, without root and without touching the system: everything goes under one prefix.
#
#   tools/qwen4/sycl_toolchain.sh PREFIX
#   source PREFIX/sycl_env.sh          # icpx, sycl-ls and ocloc on PATH; Q4_SYCL_HOME, Q4_OCLOC, Q4_ACPP
#
# Everything comes from conda-forge (conda.anaconda.org) through a pinned, sha256-checked micromamba. Intel's own
# servers (apt.repos.intel.com, registrationcenter-download.intel.com) are not used. What goes into PREFIX:
#   micromamba/  micromamba 2.10.0 and its package cache
#   dpcpp/       Intel oneAPI DPC++/C++ compiler 2026.2.0 (icpx -fsycl), its SYCL runtime, the Intel OpenCL CPU runtime
#                (a SYCL device on any x86-64 CPU, so kernels run without a GPU) and the Level Zero loader
#   neo/         ocloc 24.52 (Intel compute runtime + IGC) for ahead-of-time GPU code: Arc A (dg2 = acm-g10/g11/g12),
#                Arc B (bmg = bmg-g21), Lunar Lake (lnl-m), Meteor / Arrow Lake (mtl, arl); also spirv-dis, spirv-val
#   acpp/        AdaptiveCpp 25.10.0 (acpp), a second SYCL implementation; its generic (SSCP) target runs on the CPU
#                through OpenMP or through the OpenCL CPU runtime
#   sycl_env.sh  `source PREFIX/sycl_env.sh`
#   selftest/    tools/qwen4/sycl_probe.cpp built four ways and run five ways on the CPU (repeated on every run)
# Download about 1.1 GB; on disk about 6.1 GB: dpcpp 3.6, acpp 1.0, neo 0.3, and 1.1 GB of downloaded archives in
# micromamba/pkgs (Q4_SYCL_CLEAN=1 removes those). dpcpp alone (Q4_SYCL_PARTS=dpcpp) compiles SPIR-V and runs it on
# the CPU: 0.8 GB download. The names do not clash with tools/qwen4/gpu_toolchains.sh, so both can share one prefix.
#
# Environment:
#   Q4_SYCL_PARTS=dpcpp,neo,acpp   install only these parts (comma list; default all three)
#   Q4_SYCL_SELFTEST=0             skip the self-test
#   Q4_SYCL_CLEAN=1                delete the downloaded package archives afterwards (an update downloads again)
#   Q4_CONDA_CHANNEL=URL           a conda-forge mirror (default https://conda.anaconda.org/conda-forge)
#   Q4_CA_BUNDLE=FILE              CA bundle for a TLS-intercepting proxy (else SSL_CERT_FILE / REQUESTS_CA_BUNDLE)
#
# Idempotent: a part is skipped when its stamp (PREFIX/<part>/.q4-ok) records the same packages and the same prefix
# (as a hash) and its tool still runs. Delete the stamp, or the part's directory, to install it again. The conda
# environments are not relocatable: after moving the prefix, delete it and install again.
#
# Licences (conda-forge metadata): the Intel compiler and runtimes are under the Intel End User License Agreement for
# Developer Tools; the compute runtime (ocloc) MIT; AdaptiveCpp BSD-2-Clause; micromamba BSD-3-Clause.

set -euo pipefail

say() { printf '[sycl_toolchain] %s\n' "$*"; }
die() { printf '[sycl_toolchain] error: %s\n' "$*" >&2; exit 1; }

if [ $# -ne 1 ] || [ -z "$1" ] || [ "${1#-}" != "$1" ]; then
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
    exit 2
fi
[ "$(uname -s)" = Linux ] || die "this installer is for Linux (see tools/qwen4/SYCL_TOOLCHAIN.md for Windows)"
[ "$(uname -m)" = x86_64 ] || die "this installer is for x86_64"
for t in curl tar bzip2 sha256sum; do command -v "$t" >/dev/null 2>&1 || die "'$t' is needed"; done

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$1"
P=$(cd "$1" && pwd -P)
PARTS=${Q4_SYCL_PARTS:-dpcpp,neo,acpp}
CHANNEL=${Q4_CONDA_CHANNEL:-https://conda.anaconda.org/conda-forge}
want() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
for part in ${PARTS//,/ }; do
    case $part in dpcpp | neo | acpp) ;; *) die "Q4_SYCL_PARTS: unknown part '$part' (dpcpp, neo, acpp)" ;; esac
done
if want acpp && ! command -v python3 >/dev/null 2>&1; then
    die "'python3' is needed by acpp (or leave acpp out of Q4_SYCL_PARTS)"
fi
# the stamps record the prefix as a hash, so that moving the prefix invalidates them
PREFIX_ID=$(printf '%s' "$P" | sha256sum | cut -c1-16)

WORK=$(mktemp -d "${TMPDIR:-/tmp}/q4sycl.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

# --------------------------------------------------------------------------------------------------------------------
# pins (conda-forge linux-64; name=version=build)

MM_VERSION=2.10.0
MM_FILE=micromamba-2.10.0-0.tar.bz2
MM_SHA256=9a97976244929bbae28fb1fae504e74a3e7e6d1932870e3a03321f01b7fbd07b

DPCPP_SPECS="dpcpp_linux-64=2026.2.0=hf83752f_863 dpcpp_impl_linux-64=2026.2.0=h2a08c78_863
intel-sycl-rt=2026.2.0=h7a4b287_863 intel-opencl-rt=2026.2.0=h5355738_863 level-zero=1.36.0=h7148c6a_0"
NEO_SPECS="intel-compute-runtime=24.52.32224.14=h84d6215_0 intel-graphics-compiler=1.0.17537.20=h4e6620b_2"
ACPP_SPECS="adaptivecpp=25.10.0=cpu_llvm19_h8255587_10"

# --------------------------------------------------------------------------------------------------------------------
# helpers

CA=${Q4_CA_BUNDLE:-${SSL_CERT_FILE:-${REQUESTS_CA_BUNDLE:-}}}
MM_TLS=()
CURL_TLS=()
if [ -n "$CA" ] && [ -f "$CA" ]; then
    MM_TLS=(--ssl-verify "$CA")
    CURL_TLS=(--cacert "$CA")
fi

mm() { "$P/micromamba/bin/micromamba" --root-prefix "$P/micromamba" --no-rc "$@"; }

part_runs() {  # part_runs PART: its main tool starts
    case $1 in
        dpcpp) "$P/dpcpp/bin/icpx" --version >/dev/null 2>&1 ;;
        neo) "$P/neo/bin/ocloc" compile --help >/dev/null 2>&1 ;;
        acpp) "$P/acpp/bin/acpp" --acpp-version >/dev/null 2>&1 ;;
    esac
}

MM_READY=0
install_micromamba() {
    local mmbin="$P/micromamba/bin/micromamba"
    [ $MM_READY -eq 0 ] || return 0
    MM_READY=1
    if [ -x "$mmbin" ] && [ "$("$mmbin" --version 2>/dev/null)" = "$MM_VERSION" ]; then
        say "micromamba $MM_VERSION: present"
        return
    fi
    say "micromamba $MM_VERSION: downloading"
    mkdir -p "$WORK/mm" "$P/micromamba/bin"
    curl -fsSL ${CURL_TLS[@]+"${CURL_TLS[@]}"} -o "$WORK/mm/$MM_FILE" "$CHANNEL/linux-64/$MM_FILE" ||
        die "cannot download $CHANNEL/linux-64/$MM_FILE"
    echo "$MM_SHA256  $WORK/mm/$MM_FILE" | sha256sum -c --quiet - || die "micromamba: sha256 mismatch"
    tar -xjf "$WORK/mm/$MM_FILE" -C "$WORK/mm" bin/micromamba
    install -m 0755 "$WORK/mm/bin/micromamba" "$mmbin"
    [ "$("$mmbin" --version)" = "$MM_VERSION" ] || die "micromamba does not run"
}

install_env() {  # install_env PART SPECS: a conda environment PREFIX/PART holding exactly these pins
    local part=$1 specs stamp="$P/$1/.q4-ok" stamp_want
    specs=$(echo "$2" | tr '\n' ' ' | sed 's/ *$//')
    stamp_want="$specs prefix-id=$PREFIX_ID"
    if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$stamp_want" ] && part_runs "$part"; then
        say "$part: up to date"
        return
    fi
    install_micromamba
    # shellcheck disable=SC2086 # specs is a word list
    if [ -d "$P/$part/conda-meta" ]; then
        say "$part: updating ($specs)"
        mm install -y -q -p "$P/$part" --override-channels -c "$CHANNEL" ${MM_TLS[@]+"${MM_TLS[@]}"} $specs
    else
        say "$part: installing ($specs)"
        mm create -y -q -p "$P/$part" --override-channels -c "$CHANNEL" ${MM_TLS[@]+"${MM_TLS[@]}"} $specs
    fi
    if [ "$part" = neo ]; then  # icpx calls `ocloc`; the package ships it as ocloc-<version>
        local oc="" f
        for f in "$P/neo/bin"/ocloc-*; do
            [ -x "$f" ] && oc=${f##*/} && break
        done
        [ -n "$oc" ] || die "neo: no ocloc-* in $P/neo/bin"
        ln -sfn "$oc" "$P/neo/bin/ocloc"
    fi
    part_runs "$part" || die "$part: installed, but its tool does not start (delete $P/$part and run again)"
    printf '%s\n' "$stamp_want" >"$stamp"
}

write_env() {
    # no absolute paths: the file finds its prefix when it is sourced
    cat >"$P/sycl_env.sh" <<'EOF'
# Project Maya - qwen4moe
# Written by tools/qwen4/sycl_toolchain.sh. Source it (bash) to use the SYCL toolchain of this prefix:
#   source PREFIX/sycl_env.sh
Q4_SYCL_PREFIX=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export Q4_SYCL_PREFIX
if [ -x "$Q4_SYCL_PREFIX/dpcpp/bin/icpx" ]; then
    export Q4_SYCL_HOME="$Q4_SYCL_PREFIX/dpcpp"                  # icpx 2026.2, sycl-ls, SYCL + OpenCL CPU runtimes
    export PATH="$Q4_SYCL_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$Q4_SYCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export OCL_ICD_VENDORS="$Q4_SYCL_HOME/etc/OpenCL/vendors"    # the Intel OpenCL CPU runtime (acpp reads it too);
    # an Intel GPU is reached through Level Zero (the loader is in dpcpp/lib, the driver comes from the system)
fi
if [ -x "$Q4_SYCL_PREFIX/neo/bin/ocloc" ]; then
    export Q4_OCLOC="$Q4_SYCL_PREFIX/neo/bin/ocloc"              # ocloc 24.52: dg2, bmg, lnl, mtl, arl
    export PATH="$Q4_SYCL_PREFIX/neo/bin:$PATH"
fi
if [ -x "$Q4_SYCL_PREFIX/acpp/bin/acpp" ]; then
    export Q4_ACPP="$Q4_SYCL_PREFIX/acpp/bin/acpp"               # AdaptiveCpp 25.10 (left off PATH: its clang 19)
fi
EOF
}

# --------------------------------------------------------------------------------------------------------------------
# self-test: tools/qwen4/sycl_probe.cpp, built with each compiler and run on the CPU

ST_FAIL=0
ST_LINES=()

st_run() {  # st_run LABEL LOG CMD...: run a probe binary, record its verdict
    local label=$1 log=$2
    shift 2
    local rc=0 pass line
    "$@" >"$log" 2>&1 || rc=$?
    pass=$(grep -c '^PASS' "$log" || true)
    if [ $rc -eq 0 ] && grep -q '^OK: 0 check' "$log"; then
        ST_LINES+=("PASS  $label: $pass checks passed ($(sed -n 's/^device *: //p' "$log" | head -n 1))")
    else
        ST_LINES+=("FAIL  $label: exit $rc, see $log")
        ST_FAIL=1
    fi
    while IFS= read -r line; do
        ST_LINES+=("      $line")
    done < <(grep '^INFO' "$log" | sed 's/^INFO */info: /; s/  */ /g')
}

st_build() {  # st_build LABEL LOG CMD...: compile, record a failure
    local label=$1 log=$2 t0 rc=0
    shift 2
    t0=$(date +%s)
    "$@" >"$log" 2>&1 || rc=$?
    if [ $rc -ne 0 ]; then
        ST_LINES+=("FAIL  build $label: exit $rc, see $log")
        ST_FAIL=1
        return 1
    fi
    ST_LINES+=("ok    build $label ($(($(date +%s) - t0)) s)")
}

st_images() {  # st_images BINARY DIR: count the device images of a fat binary; SIMD width per kernel and GPU
    local bin=$1 dir=$2 spv=0 gpu=0 f magic fam dev rows=""
    rm -rf "$dir"
    mkdir -p "$dir"
    (cd "$dir" && "$Q4_SYCL_HOME/bin/compiler/clang-offload-extract" --stem=img "$bin" >/dev/null 2>&1) || return 0
    for f in "$dir"/img.*; do
        [ -f "$f" ] || continue
        magic=$(od -A n -t x1 -N 4 "$f" | tr -d ' \n')
        case $magic in
            03022307) spv=$((spv + 1)) ;;
            7f454c46)
                gpu=$((gpu + 1))
                command -v readelf >/dev/null 2>&1 || continue
                # IntelGT note 1 is the product family: 1270 DG2 (Arc A), 1274 BMG (Arc B)
                fam=$(readelf -n "$f" 2>/dev/null |
                    awk '/NT_VERSION|Unknown note type: \(0x00000001\)/ { getline; print $3 $4; exit }')
                case $fam in f604) dev=dg2 ;; fa04) dev=bmg ;; *) dev="family:$fam" ;; esac
                rows+=$(strings -n 6 "$f" | awk -v d="$dev" '
                    /^ *- name: / { n = $3 }
                    /^ *simd_size: / && n != "" { printf "    %-4s %s simd %s\n", d, n, $2; n = "" }')$'\n'
                ;;
        esac
    done
    if [ -n "$rows" ]; then
        printf '%s' "$rows" | { if command -v c++filt >/dev/null 2>&1; then c++filt; else cat; fi; } |
            sed 's/typeinfo name for //; s/(anonymous namespace):://g' | grep -v '__pf_kernel_wrapper' | sort -u
    fi
    echo "    device images: $spv SPIR-V (JIT) + $gpu Intel GPU binaries (AOT); SIMD width per kernel above"
}

selftest() {
    local d="$P/selftest" src="$HERE/sycl_probe.cpp"
    [ -f "$src" ] || die "self-test: $src is missing"
    mkdir -p "$d/tmp"
    cp "$src" "$d/sycl_probe.cpp"
    # shellcheck disable=SC1091
    source "$P/sycl_env.sh"
    export TMPDIR="$d/tmp"  # the compilers' temporary files stay in the prefix
    # the float flags SYCL_TOOLCHAIN.md proposes for the engine: IEEE, no contraction, correctly rounded fp32 / and sqrt
    local flags=(-fsycl -O2 -fno-fast-math -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
    flags+=(-Wall -Wextra)
    cd "$d"
    if [ -n "${Q4_SYCL_HOME:-}" ]; then
        say "self-test: icpx $("$Q4_SYCL_HOME/bin/icpx" --version | head -n 1 | sed 's/.*Compiler //')"
        sycl-ls >"$d/sycl-ls.txt" 2>&1 || true
        sed 's/^/      /' "$d/sycl-ls.txt"
        if st_build "icpx SPIR-V (JIT)" build_jit.log icpx "${flags[@]}" sycl_probe.cpp -o probe_jit; then
            st_run "icpx SPIR-V (JIT) on opencl:cpu" run_jit.log env ONEAPI_DEVICE_SELECTOR=opencl:cpu ./probe_jit
        fi
        if st_build "icpx spir64_x86_64 (CPU AOT)" build_cpu.log \
            icpx "${flags[@]}" -fsycl-targets=spir64_x86_64 sycl_probe.cpp -o probe_cpu_aot; then
            st_run "icpx CPU AOT on opencl:cpu" run_cpu.log env ONEAPI_DEVICE_SELECTOR=opencl:cpu ./probe_cpu_aot
        fi
        if [ -n "${Q4_OCLOC:-}" ]; then
            if st_build "icpx spir64 + intel_gpu_bmg_g21 + intel_gpu_acm_g10 (GPU AOT)" build_gpu.log \
                icpx "${flags[@]}" -fsycl-targets=spir64,intel_gpu_bmg_g21,intel_gpu_acm_g10 sycl_probe.cpp \
                -o probe_gpu_aot; then
                st_run "same fat binary on opencl:cpu (its SPIR-V image)" run_gpu.log \
                    env ONEAPI_DEVICE_SELECTOR=opencl:cpu ./probe_gpu_aot
                local line
                while IFS= read -r line; do
                    ST_LINES+=("$line")
                done < <(st_images "$d/probe_gpu_aot" "$d/images")
            fi
        fi
    fi
    if [ -n "${Q4_ACPP:-}" ]; then
        say "self-test: $("$Q4_ACPP" --acpp-version 2>/dev/null | sed -n 's/^ *AdaptiveCpp version: /AdaptiveCpp /p')"
        if st_build "acpp --acpp-targets=generic" build_acpp.log \
            "$Q4_ACPP" --acpp-targets=generic -O2 -Wall -Wextra sycl_probe.cpp -o probe_acpp; then
            # ACPP_DEBUG_LEVEL=1: errors only (without it, every run warns that the HIP backend has no ROCm here)
            st_run "acpp generic on the OpenMP host device" run_acpp_omp.log \
                env ACPP_DEBUG_LEVEL=1 ACPP_VISIBILITY_MASK=omp ./probe_acpp
            if [ -n "${Q4_SYCL_HOME:-}" ]; then
                st_run "acpp generic on the OpenCL CPU runtime (SPIR-V)" run_acpp_ocl.log \
                    env ACPP_DEBUG_LEVEL=1 ACPP_VISIBILITY_MASK=ocl ./probe_acpp
            fi
        fi
    fi
    cd - >/dev/null
    echo
    echo "Self-test (tools/qwen4/sycl_probe.cpp on this CPU; logs in $d):"
    printf '  %s\n' "${ST_LINES[@]}"
}

# --------------------------------------------------------------------------------------------------------------------

say "prefix $P (parts: $PARTS)"
want dpcpp && install_env dpcpp "$DPCPP_SPECS"
want neo && install_env neo "$NEO_SPECS"
want acpp && install_env acpp "$ACPP_SPECS"
write_env
if [ "${Q4_SYCL_CLEAN:-0}" = 1 ] && [ -x "$P/micromamba/bin/micromamba" ]; then
    say "deleting the downloaded package archives (micromamba clean)"
    mm clean -a -y -q >/dev/null
fi

if [ "${Q4_SYCL_SELFTEST:-1}" != 0 ]; then
    selftest
    [ $ST_FAIL -eq 0 ] || die "self-test failed"
fi

echo
echo "SYCL toolchain in $P"
echo "  source $P/sycl_env.sh"
if [ -x "$P/dpcpp/bin/icpx" ]; then
    echo "  icpx -fsycl -fno-fast-math -ffp-contract=off k.cpp                       SPIR-V, JIT-compiled by the driver"
    echo "  ONEAPI_DEVICE_SELECTOR=opencl:cpu ./a.out                                run SYCL kernels on this CPU"
    if [ -x "$P/neo/bin/ocloc" ]; then
        echo "  icpx -fsycl -fsycl-targets=spir64,intel_gpu_bmg_g21,intel_gpu_acm_g10 ... + Arc B / Arc A binaries"
    fi
fi
if [ -x "$P/acpp/bin/acpp" ]; then
    echo "  \$Q4_ACPP --acpp-targets=generic k.cpp; ACPP_VISIBILITY_MASK=omp ./a.out  AdaptiveCpp, CPU via OpenMP"
fi
echo "See tools/qwen4/SYCL_TOOLCHAIN.md. Remove it: rm -rf $P"
