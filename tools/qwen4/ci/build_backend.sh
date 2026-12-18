#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# The CI build of the qwen4moe engine (src/qwen4moe) for one backend: configure and build maya-qwen4moe and its test
# programs with the backend switched on, then compile every GPU kernel for the backend's targets. Used by
# .github/workflows/qwen4moe-gpu-build.yml (Linux, compile-only, in the vendors' devel containers) and by the qwen4moe
# job of .github/workflows/tests.yml (cpu, with the unit tests). tools/qwen4/ci/build_backend.ps1 is its Windows twin:
# the same arguments, steps, summary line and exit status.
#
#   tools/qwen4/ci/build_backend.sh BACKEND TARGETS BUILD_DIR
#
#   BACKEND    cpu, cuda, hip or sycl
#   TARGETS    the backend's GPU targets, separated by ';' or ',' ('-' or '' for cpu):
#                cuda  CUDA architectures: "70;60;61" (CUDA 12.x), "75;80;86;89;90;100;120" (CUDA 13.x)
#                hip   AMD targets: "gfx1151;gfx1100;gfx1201;gfx942"
#                sycl  SYCL targets: "spir64" (intel_gpu_* targets need ocloc)
#   BUILD_DIR  the CMake build directory, created when missing (relative to the current directory)
#
# The steps, in order. A failing step does not stop the ones that do not need it, so one failure hides no other:
#   toolchain  find the backend's compiler and check that it knows every target (exit 2 when not)
#   configure  cmake -DCMAKE_BUILD_TYPE=Release (Ninja when installed) with MAYA_ENABLE_CUDA / _HIP / _SYCL=ON and the
#              targets (CMAKE_CUDA_ARCHITECTURES, CMAKE_HIP_ARCHITECTURES, Q4_SYCL_TARGETS). The source is the
#              top-level CMakeLists.txt with MAYA_QWEN4MOE_ONLY=ON and MAYA_BUILD_TESTS=ON once it defines that
#              option, else tests/qwen4moe (the standalone build). cmake/qwen4moe.cmake builds the GPU library
#              (q4_gpu, q4_sycl) as soon as kernel sources exist, and its configure-time checks run here.
#   build      every target: maya-qwen4moe, the test programs and the GPU library. Nothing is run.
#   tests      only with Q4_CI_TEST=1 (CI sets it for cpu: the runners have no GPU): ctest, which needs the tiny
#              GGUFs in bench/qwen4moe (tools/qwen4/make_tiny_gguf.py)
#   kernels    cuda, hip, sycl: tools/qwen4/gpu_compile_check.sh (its lint first) with the same compiler and targets
#
# Compilers, the first one found:
#   cpu   CMake's default C++ compiler ($CXX)
#   cuda  $CUDACXX, nvcc on PATH, /usr/local/cuda/bin/nvcc; one host compiler for the C++ files and nvcc's host pass:
#         $CUDAHOSTCXX when set, else the C++ compiler ($CXX) when nvcc takes it, else the C++ driver beside the one
#         nvcc picks itself (nvcc -v names its C driver: gcc-13 is used as g++-13) - a gcc name never reaches CMake
#   hip   $HIPCXX, $Q4_ROCM_CLANG, $(hipconfig -l)/clang++, ROCM/llvm/bin/clang++, ROCM/lib/llvm/bin/clang++, where
#         ROCM is $ROCM_PATH (default /opt/rocm); the gfx12 stand-in of tools/qwen4/gpu_toolchains.sh when its env.sh
#         is sourced
#   sycl  $Q4_SYCL_HOME/bin/icpx, icpx on PATH, else after sourcing /opt/intel/oneapi/setvars.sh
#
# Environment: Q4_CI_JOBS (parallel jobs; default the CPU count), Q4_CI_TEST=1 (run the tests),
#   Q4_CI_ENTRY=auto|top|standalone (which CMakeLists.txt; default auto, as above),
#   Q4_CI_EMU_TESTS=0|1 (build CPU-emulated GPU kernel tests; default 1 for cpu, 0 for GPU compile-only jobs),
#   Q4_CI_CCACHE=1 (use ccache as CMAKE_CXX_COMPILER_LAUNCHER when ccache is installed),
#   Q4_CI_CTEST_EXCLUDE (a ctest -E regular expression of tests left out of this run).
#
# Output: the log of each step (also kept in BUILD_DIR/q4-ci-<step>.log), then one summary line, which is written to
# BUILD_DIR/q4-ci-summary.txt as well and, under GitHub Actions, to the step outputs `summary` and `engine` (the path
# of the built maya-qwen4moe, empty when it was not built). The workflows append the summary line to the job summary.
#
# Local runs: cpu with the tests (after tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all), then the GPU
# backends with the compilers of tools/qwen4/gpu_toolchains.sh PREFIX and tools/qwen4/sycl_toolchain.sh SPREFIX:
#   Q4_CI_TEST=1 tools/qwen4/ci/build_backend.sh cpu - build-q4
#   source PREFIX/env.sh
#   CUDACXX=$Q4_CUDA12_HOME/bin/nvcc CUDAHOSTCXX=$Q4_CUDA12_CCBIN \
#       tools/qwen4/ci/build_backend.sh cuda "70;60;61" build-q4-cu12
#   CUDACXX=$Q4_CUDA13_HOME/bin/nvcc tools/qwen4/ci/build_backend.sh cuda "75;80;86;89;90;100;120" build-q4-cu13
#   tools/qwen4/ci/build_backend.sh hip "gfx1151;gfx1100;gfx1201;gfx942" build-q4-hip
#   source SPREFIX/sycl_env.sh; tools/qwen4/ci/build_backend.sh sycl spir64 build-q4-sycl
# The cuda and hip compilers of PREFIX are enough for the kernels step, not for CMake's GPU library (built once
# src/qwen4moe/gpu/*.cu exist), which needs a full CUDA toolkit or ROCm install, as in CI's containers.
#
# Exit status: 0 when every step passed, 1 when a step failed, 2 for a usage error or a missing compiler or target.

set -uo pipefail

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

case "${1:-}" in
    -h | --help) usage; exit 0 ;;
esac
if [ $# -ne 3 ]; then
    echo "usage: tools/qwen4/ci/build_backend.sh BACKEND TARGETS BUILD_DIR   (--help for more)" >&2
    exit 2
fi

BACKEND=$1
TARGETS_ARG=$2
BUILD_ARG=$3
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
JOBS=${Q4_CI_JOBS:-$(nproc 2>/dev/null || echo 2)}
RUN_TESTS=${Q4_CI_TEST:-0}
ENTRY=${Q4_CI_ENTRY:-auto}
T0=$SECONDS

say() { printf '[build_backend] %s\n' "$*"; }
on_gha() { [ "${GITHUB_ACTIONS:-}" = true ]; }
group() { if on_gha; then echo "::group::$*"; else say "--- $*"; fi; }
endgroup() { if on_gha; then echo "::endgroup::"; fi; }
annotate() { if on_gha; then echo "::error title=qwen4moe $BACKEND::$*"; fi; }
dur() {  # dur SECONDS: "42 s" or "3 min 7 s"
    if [ "$1" -ge 60 ]; then printf '%d min %d s' $(($1 / 60)) $(($1 % 60)); else printf '%d s' "$1"; fi
}

# ------------------------------------------------------------------------------------------------------------------
# arguments

case "$BACKEND" in cpu | cuda | hip | sycl) ;; *)
    echo "build_backend: unknown backend '$BACKEND' (cpu, cuda, hip or sycl)" >&2
    exit 2
    ;;
esac
case "$JOBS" in '' | *[!0-9]* | 0)
    echo "build_backend: Q4_CI_JOBS must be a positive number, not '$JOBS'" >&2
    exit 2
    ;;
esac
case "$ENTRY" in auto | top | standalone) ;; *)
    echo "build_backend: Q4_CI_ENTRY must be auto, top or standalone, not '$ENTRY'" >&2
    exit 2
    ;;
esac

TARGETS=()
t=${TARGETS_ARG//,/;}
t=${t// /}
[ "$t" = - ] && t=""
IFS=';' read -r -a parts <<<"$t"
for p in "${parts[@]+"${parts[@]}"}"; do
    [ -n "$p" ] && TARGETS+=("$p")
done
bad=""
for p in "${TARGETS[@]+"${TARGETS[@]}"}"; do
    case "$BACKEND" in
        cuda) [[ $p =~ ^[0-9]+[af]?$ ]] || bad="$bad $p" ;;
        hip) [[ $p =~ ^gfx[0-9a-f]+$ ]] || bad="$bad $p" ;;
        sycl) [[ $p =~ ^[a-z0-9_]+$ ]] || bad="$bad $p" ;;
        cpu) bad="$bad $p" ;;
    esac
done
if [ -n "$bad" ]; then
    echo "build_backend: targets that $BACKEND does not take:$bad" >&2
    exit 2
fi
if [ "$BACKEND" != cpu ] && [ ${#TARGETS[@]} -eq 0 ]; then
    echo "build_backend: $BACKEND needs at least one target" >&2
    exit 2
fi
TLIST=$(IFS=';'; echo "${TARGETS[*]+"${TARGETS[*]}"}")   # "70;60;61", for CMake
TCOMMA=${TLIST//;/,}                                      # "70,60,61", for gpu_compile_check.sh

mkdir -p "$BUILD_ARG" || { echo "build_backend: cannot create $BUILD_ARG" >&2; exit 2; }
BUILD=$(cd "$BUILD_ARG" && pwd)
SUMMARY_FILE="$BUILD/q4-ci-summary.txt"
rm -f "$SUMMARY_FILE"

ST_CONFIGURE="-" ST_BUILD="-" ST_TESTS="-" ST_KERNELS="-"
D_CONFIGURE=0 D_BUILD=0 D_TESTS=0 D_KERNELS=0
TC_DESC="" TC_NOTE="" BUILT_DESC="" TESTS_DESC="" KERNELS_DESC="" ENGINE=""

finish() {  # finish EXIT-STATUS [NOTE]: the summary line, its copies, and exit
    local rc=$1 note=${2:-} result line parts=()
    case "$rc" in 0) result=PASS ;; 1) result=FAIL ;; *) result=ERROR ;; esac
    [ "$ST_CONFIGURE" != - ] && parts+=("configure $ST_CONFIGURE ($(dur "$D_CONFIGURE"))")
    [ "$ST_BUILD" != - ] && parts+=("build $ST_BUILD ($(dur "$D_BUILD")${BUILT_DESC:+: $BUILT_DESC})")
    [ "$ST_TESTS" != - ] && parts+=("tests $ST_TESTS ($(dur "$D_TESTS")${TESTS_DESC:+: $TESTS_DESC})")
    [ "$ST_KERNELS" != - ] && parts+=("kernels $ST_KERNELS ($(dur "$D_KERNELS")${KERNELS_DESC:+: $KERNELS_DESC})")
    [ -n "$note" ] && parts+=("$note")
    line="**$BACKEND** ${TLIST:+$TLIST }(${TC_DESC:-no compiler}): $result"
    if [ ${#parts[@]} -gt 0 ]; then
        line="$line - $(printf '%s, ' "${parts[@]}")"
        line=${line%, }
    fi
    line="$line; $(dur $((SECONDS - T0)))"
    echo
    echo "$line"
    echo "$line" >"$SUMMARY_FILE"
    if [ -n "${GITHUB_OUTPUT:-}" ]; then
        {
            echo "summary=$line"
            echo "engine=$ENGINE"
        } >>"$GITHUB_OUTPUT"
    fi
    exit "$rc"
}

setup_error() {  # setup_error MESSAGE: a usage or toolchain problem (exit 2)
    echo "build_backend: $*" >&2
    annotate "$*"
    finish 2 "$*"
}

# ------------------------------------------------------------------------------------------------------------------
# toolchain

first_line() { "$@" 2>/dev/null | sed -n '/[^[:space:]]/{p;q}'; }

clang_knows() {  # clang_knows CLANG GFX: the compiler can target GFX
    "$1" --target=amdgcn-amd-amdhsa -mcpu="$2" -nogpulib -x c -c /dev/null -o /dev/null >/dev/null 2>&1
}

nvcc_host_ok() {  # nvcc_host_ok NVCC CXX: nvcc compiles one file with CXX as its host compiler (-ccbin)
    local dir rc
    dir=$(mktemp -d "${TMPDIR:-/tmp}/q4-ci-ccbin.XXXXXX") || return 1
    printf 'int main(void) { return 0; }\n' >"$dir/probe.cu"
    "$1" -ccbin "$2" -c "$dir/probe.cu" -o "$dir/probe.o" >"$dir/nvcc.log" 2>&1
    rc=$?
    rm -rf "$dir"
    return $rc
}

nvcc_host_link_ok() {  # nvcc_host_link_ok NVCC CXX: nvcc compiles AND links a C++ file (std::string) with CXX as host
    local dir rc
    dir=$(mktemp -d "${TMPDIR:-/tmp}/q4-ci-ccbin.XXXXXX") || return 1
    printf '#include <string>\nint main(void) { std::string s("q4"); return s.size() == 2 ? 0 : 1; }\n' >"$dir/probe.cu"
    "$1" -ccbin "$2" "$dir/probe.cu" -o "$dir/probe" >"$dir/nvcc.log" 2>&1
    rc=$?
    rm -rf "$dir"
    return $rc
}

nvcc_default_host() {  # nvcc_default_host NVCC: the C driver nvcc picks as its host (the "$ gcc-13 ..." of nvcc -v)
    local dir out word path
    dir=$(mktemp -d "${TMPDIR:-/tmp}/q4-ci-ccbin.XXXXXX") || return 1
    printf 'int main(void) { return 0; }\n' >"$dir/probe.cu"
    out=$("$1" -v -c "$dir/probe.cu" -o "$dir/probe.o" 2>&1 | sed -n 's/^#\$ \(.*\)$/\1/p' | tail -n 1)
    rm -rf "$dir"
    word=${out%% *}
    [ -n "$word" ] || return 1
    path=$(command -v "$word" 2>/dev/null) || return 1
    printf '%s\n' "$path"
}

cxx_twin() {  # cxx_twin PATH: the C++ driver beside a C one (gcc-13 -> g++-13, clang -> clang++); other names as they are
    local dir base
    [ -n "${1:-}" ] || return 1
    dir=$(dirname -- "$1") base=$(basename -- "$1")
    case "$base" in
        gcc) base='g++' ;;
        gcc-[0-9]*) base=g++-${base#gcc-} ;;
        *-gcc) base=${base%-gcc}-g++ ;;
        *-gcc-[0-9]*) base=${base%-gcc-*}-g++-${base##*-gcc-} ;;
        clang) base='clang++' ;;
        clang-[0-9]*) base=clang++-${base#clang-} ;;
        cc) base='c++' ;;
    esac
    printf '%s/%s\n' "$dir" "$base"
}

NVCC="" HIPCLANG="" ROCM="" ICPX="" CXX_USED="" HOSTCXX="" HOSTCXX_FOR_CXX=""
group "toolchain ($BACKEND${TLIST:+ $TLIST})"
case "$BACKEND" in
    cpu)
        CXX_USED=${CXX:-$(command -v c++ || command -v g++ || command -v clang++ || true)}
        if [ -z "$CXX_USED" ]; then setup_error "no C++ compiler (set CXX)"; fi
        TC_DESC=$(basename "$CXX_USED")   # CMake's name for it after the configure
        ;;
    cuda)
        NVCC=${CUDACXX:-$(command -v nvcc || true)}
        if [ -z "$NVCC" ] && [ -x /usr/local/cuda/bin/nvcc ]; then NVCC=/usr/local/cuda/bin/nvcc; fi
        if [ -z "$NVCC" ] || [ ! -x "$NVCC" ]; then setup_error "no nvcc (set CUDACXX, or put nvcc on PATH)"; fi
        rel=$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\), V\([0-9.]*\).*/\2/p')
        TC_DESC="nvcc ${rel:-?}"
        known=" $("$NVCC" --list-gpu-code 2>/dev/null | tr '\n' ' ') "
        missing=""
        for a in "${TARGETS[@]}"; do
            case "$known" in *" sm_$a "*) ;; *) missing="$missing sm_$a" ;; esac
        done
        if [ -n "$missing" ]; then setup_error "$TC_DESC ($NVCC) cannot compile for$missing"; fi
        # ONE host compiler for the C++ files and nvcc's host pass.  A PC whose default c++ is newer than nvcc takes
        # (GCC 15 against CUDA 13's GCC 13) otherwise builds two libstdc++: nvcc's link line puts its own GCC's -L
        # first and the test program q4_test_draft fails on undefined __cxa_call_terminate.  CUDAHOSTCXX set by hand
        # wins; else the C++ compiler when nvcc takes it; else nvcc's own, whose C++ twin the C++ files follow.
        cxx_host=${CXX:-$(command -v c++ || command -v g++ || command -v clang++ || true)}
        HOSTCXX=${CUDAHOSTCXX:-}
        if [ -z "$HOSTCXX" ]; then
            if [ -n "$cxx_host" ] && nvcc_host_ok "$NVCC" "$cxx_host"; then
                HOSTCXX=$cxx_host
            else
                # nvcc -v names its C driver (gcc, gcc-13, clang), which cannot link C++: as CMAKE_CXX_COMPILER or
                # CMAKE_CUDA_HOST_COMPILER it links without libstdc++ and every C++ target fails on
                # std::__cxx11::basic_string.  Take the C++ driver beside it (g++-13) and link-probe that one.
                nvcc_cc=$(nvcc_default_host "$NVCC" || true)
                HOSTCXX=$(cxx_twin "$nvcc_cc" || true)
                if [ -z "$HOSTCXX" ] || ! nvcc_host_link_ok "$NVCC" "$HOSTCXX"; then
                    setup_error "nvcc ${rel:-?} takes neither the C++ compiler ${cxx_host:-none} nor the C++ twin of its own ${nvcc_cc:-none} (${HOSTCXX:-none}): set CUDAHOSTCXX to a compiler nvcc takes"
                fi
                if [ -z "$cxx_host" ]; then
                    say "host compiler  $HOSTCXX (the C++ twin of nvcc's own ${nvcc_cc}: no C++ compiler was found for it to take)"
                else
                    say "host compiler  $HOSTCXX (the C++ twin of nvcc's own ${nvcc_cc}: it does not take $cxx_host)"
                fi
            fi
        fi
        # (-DCMAKE_CXX_COMPILER only when it must change: a configure that keeps the C++ compiler keeps its cache)
        if [ -n "$HOSTCXX" ] && [ "$HOSTCXX" != "$cxx_host" ]; then HOSTCXX_FOR_CXX=1; fi
        ;;
    hip)
        ROCM=${ROCM_PATH:-${Q4_ROCM_HOME:-/opt/rocm}}
        HIPCLANG=${HIPCXX:-${Q4_ROCM_CLANG:-}}
        if [ -z "$HIPCLANG" ]; then
            hc=$(command -v hipconfig || true)
            if [ -z "$hc" ] && [ -x "$ROCM/bin/hipconfig" ]; then hc="$ROCM/bin/hipconfig"; fi
            d=""
            if [ -n "$hc" ]; then d=$("$hc" -l 2>/dev/null || true); fi
            if [ -n "$d" ] && [ -x "$d/clang++" ]; then HIPCLANG="$d/clang++"; fi
        fi
        for c in "$ROCM/llvm/bin/clang++" "$ROCM/lib/llvm/bin/clang++"; do
            if [ -z "$HIPCLANG" ] && [ -x "$c" ]; then HIPCLANG=$c; fi
        done
        if [ -z "$HIPCLANG" ] || [ ! -x "$HIPCLANG" ]; then setup_error "no HIP compiler (set HIPCXX or ROCM_PATH)"; fi
        ver=$(first_line "$HIPCLANG" --version | sed -n 's/.*clang version \([0-9][0-9.]*\).*/\1/p')
        rver=""
        if [ -f "$ROCM/.info/version" ]; then rver=$(head -n 1 "$ROCM/.info/version"); rver=${rver%%-*}; fi
        TC_DESC="${rver:+ROCm $rver, }clang ${ver:-?}"
        missing="" standin=""
        for a in "${TARGETS[@]}"; do
            if clang_knows "$HIPCLANG" "$a"; then continue; fi
            # gpu_compile_check.sh compiles a gfx12 target the HIP compiler lacks with the stand-in of
            # tools/qwen4/gpu_toolchains.sh (a workspace without ROCm >= 6.3; CI's ROCm knows them)
            case "$a" in gfx12*)
                if [ -n "${Q4_GFX12_CLANG:-}" ] && [ -n "${Q4_GFX12_BITCODE:-}" ] &&
                    clang_knows "$Q4_GFX12_CLANG" "$a"; then
                    standin="$standin $a"
                    continue
                fi
                ;;
            esac
            missing="$missing $a"
        done
        if [ -n "$missing" ]; then setup_error "$TC_DESC ($HIPCLANG) does not know$missing"; fi
        if [ -n "$standin" ]; then TC_NOTE="stand-in clang for$standin"; fi
        ;;
    sycl)
        if [ -n "${Q4_SYCL_HOME:-}" ] && [ -x "$Q4_SYCL_HOME/bin/icpx" ]; then
            ICPX="$Q4_SYCL_HOME/bin/icpx"
        elif command -v icpx >/dev/null 2>&1; then
            ICPX=$(command -v icpx)
        elif [ -f /opt/intel/oneapi/setvars.sh ]; then
            say "sourcing /opt/intel/oneapi/setvars.sh"
            set +u
            # shellcheck disable=SC1091
            source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
            set -u
            ICPX=$(command -v icpx || true)
        fi
        if [ -z "$ICPX" ] || [ ! -x "$ICPX" ]; then
            setup_error "no icpx (oneAPI DPC++; set Q4_SYCL_HOME or source setvars.sh)"
        fi
        ver=$(first_line "$ICPX" --version | sed -n 's/.*Compiler \([0-9][0-9.]*\).*/\1/p')
        TC_DESC="icpx ${ver:-?}"
        for a in "${TARGETS[@]}"; do
            case "$a" in
                spir64 | spir64_x86_64) ;;
                intel_gpu_*)
                    if [ -z "${Q4_OCLOC:-}" ] && ! command -v ocloc >/dev/null 2>&1; then
                        setup_error "$a needs ocloc (Intel's offline GPU compiler), which this machine lacks"
                    fi
                    ;;
                *) setup_error "$TC_DESC: unknown SYCL target $a (spir64, spir64_x86_64 or intel_gpu_*)" ;;
            esac
        done
        ;;
esac
CMAKE_VER=$(cmake --version 2>/dev/null | sed -n 's/^cmake version //p')
if [ -z "$CMAKE_VER" ]; then setup_error "no cmake"; fi
GEN=()
if [ ! -f "$BUILD/CMakeCache.txt" ] && command -v ninja >/dev/null 2>&1; then GEN=(-G Ninja); fi
say "root      $ROOT"
say "compiler  $TC_DESC${TC_NOTE:+; $TC_NOTE} (${NVCC:-${HIPCLANG:-${ICPX:-$CXX_USED}}})"
say "cmake     $CMAKE_VER${GEN[1]:+, ${GEN[1]}}"
say "build     $BUILD, -j$JOBS"
endgroup

# ------------------------------------------------------------------------------------------------------------------
# configure

if [ "$ENTRY" = auto ]; then
    ENTRY=standalone
    if grep -Eiq '^[[:space:]]*(option|set)[[:space:]]*\([[:space:]]*MAYA_QWEN4MOE_ONLY([[:space:]]|\))' \
        "$ROOT/CMakeLists.txt" 2>/dev/null; then
        ENTRY=top
    fi
fi
if [ "$ENTRY" = top ]; then
    SRC_DIR=$ROOT
    SRC_DESC="CMakeLists.txt, MAYA_QWEN4MOE_ONLY=ON"
    args=(-DMAYA_QWEN4MOE_ONLY=ON -DMAYA_BUILD_TESTS=ON)
else
    SRC_DIR="$ROOT/tests/qwen4moe"
    SRC_DESC="tests/qwen4moe"
    args=()
fi
args=(-S "$SRC_DIR" -B "$BUILD" "${GEN[@]+"${GEN[@]}"}" -DCMAKE_BUILD_TYPE=Release "${args[@]+"${args[@]}"}")
if [ "${Q4_CI_EMU_TESTS:-$([ "$BACKEND" = cpu ] && echo 1 || echo 0)}" = 0 ]; then
    args+=(-DQ4_BUILD_EMU_TESTS=OFF)
fi
if [ "${Q4_CI_CCACHE:-0}" = 1 ] && command -v ccache >/dev/null 2>&1; then
    args+=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DQ4_VERSION=0.1.0-ci)
fi
case "$BACKEND" in
    cuda)
        args+=(-DMAYA_ENABLE_CUDA=ON "-DCMAKE_CUDA_COMPILER=$NVCC" "-DCMAKE_CUDA_ARCHITECTURES=$TLIST")
        if [ "$JOBS" -ge 2 ] && [ -z "${Q4_CUDA_NVCC_THREADS:-}" ]; then
            # Ninja already runs JOBS compiles in parallel; keep nvcc single-threaded per file to avoid oversubscription
            args+=(-DQ4_CUDA_NVCC_THREADS=1)
        fi
        if [ -n "${HOSTCXX:-}" ]; then
            # the same compiler for the C++ files and for nvcc: two libstdc++ otherwise (see the toolchain step)
            args+=("-DCMAKE_CUDA_HOST_COMPILER=$HOSTCXX")
            if [ -n "${HOSTCXX_FOR_CXX:-}" ]; then args+=("-DCMAKE_CXX_COMPILER=$HOSTCXX"); fi
        fi
        ;;
    hip)
        args+=(-DMAYA_ENABLE_HIP=ON "-DCMAKE_HIP_COMPILER=$HIPCLANG" "-DCMAKE_HIP_ARCHITECTURES=$TLIST"
            "-DCMAKE_PREFIX_PATH=$ROCM")
        ;;
    sycl)
        args+=(-DMAYA_ENABLE_SYCL=ON "-DCMAKE_CXX_COMPILER=$ICPX" "-DQ4_SYCL_TARGETS=$TLIST")
        ;;
esac

group "configure ($SRC_DESC)"
echo "+ cmake ${args[*]}"
t=$SECONDS
cmake "${args[@]}" 2>&1 | tee "$BUILD/q4-ci-configure.log"
rc=${PIPESTATUS[0]}
D_CONFIGURE=$((SECONDS - t))
endgroup
# the C++ compiler as CMake names it ("GNU 13.3.0", "IntelLLVM 2026.2.0"), for the summary
cxx_id=$(sed -n 's/^-- The CXX compiler identification is //p' "$BUILD/q4-ci-configure.log" | head -n 1)
if [ -n "$cxx_id" ]; then
    case "$BACKEND" in
        cpu) TC_DESC=$cxx_id ;;
        cuda | hip) TC_DESC="$TC_DESC, C++ $cxx_id" ;;
    esac
fi
if [ -n "$TC_NOTE" ]; then TC_DESC="$TC_DESC; $TC_NOTE"; fi
if [ "$rc" = 0 ]; then
    ST_CONFIGURE=ok
else
    ST_CONFIGURE=FAILED
    annotate "configure failed (cmake exit $rc); see the configure step of the log"
fi

# ------------------------------------------------------------------------------------------------------------------
# build

if [ "$ST_CONFIGURE" = ok ]; then
    group "build"
    echo "+ cmake --build $BUILD --parallel $JOBS"
    t=$SECONDS
    cmake --build "$BUILD" --parallel "$JOBS" 2>&1 | tee "$BUILD/q4-ci-build.log"
    rc=${PIPESTATUS[0]}
    D_BUILD=$((SECONDS - t))
    endgroup
    if [ "$rc" = 0 ]; then ST_BUILD=ok; else ST_BUILD=FAILED; annotate "build failed (exit $rc)"; fi

    ENGINE=$(find "$BUILD" -type f -name maya-qwen4moe -perm -u+x -not -path '*/CMakeFiles/*' 2>/dev/null | head -n 1)
    n_progs=$(find "$BUILD" -type f -name 'q4_*' -perm -u+x -not -path '*/CMakeFiles/*' 2>/dev/null | wc -l)
    libs=$(find "$BUILD" -type f \( -name 'libq4_gpu.*' -o -name 'libq4_sycl.*' \) -not -path '*/CMakeFiles/*' \
        2>/dev/null | sed 's@.*/lib\(q4_[a-z]*\)\..*@\1@' | sort -u | tr '\n' ' ')
    libs=${libs% }
    BUILT_DESC="${ENGINE:+maya-qwen4moe, }$((n_progs + 0)) test programs"
    if [ "$BACKEND" != cpu ]; then
        if [ "$BACKEND" = sycl ]; then kpat="$ROOT/src/qwen4moe/sycl/*.cpp"; else kpat="$ROOT/src/qwen4moe/gpu/*.cu"; fi
        if [ -n "$libs" ]; then
            BUILT_DESC="$BUILT_DESC, GPU library $libs"
        elif compgen -G "$kpat" >/dev/null; then
            BUILT_DESC="$BUILT_DESC, no GPU library although ${kpat#"$ROOT"/} exist"
            if on_gha; then
                echo "::warning title=qwen4moe $BACKEND::kernel sources exist but CMake built no GPU library"
            fi
        else
            BUILT_DESC="$BUILT_DESC, no GPU library yet (no ${kpat#"$ROOT"/})"
        fi
    fi
    if [ "$ST_BUILD" = ok ] && [ -z "$ENGINE" ]; then
        ST_BUILD=FAILED
        annotate "the build passed but made no maya-qwen4moe"
    fi
else
    ST_BUILD=skipped
fi

# ------------------------------------------------------------------------------------------------------------------
# tests

if [ "$RUN_TESTS" = 1 ]; then
    if [ "$ST_BUILD" = ok ]; then
        group "tests (ctest)"
        t=$SECONDS
        excl=()
        if [ -n "${Q4_CI_CTEST_EXCLUDE:-}" ]; then
            excl=(-E "$Q4_CI_CTEST_EXCLUDE")
            say "tests left out of this run (Q4_CI_CTEST_EXCLUDE): $Q4_CI_CTEST_EXCLUDE"
        fi
        ctest --test-dir "$BUILD" --parallel "$JOBS" --output-on-failure --timeout 900 --no-tests=error \
            ${excl[@]+"${excl[@]}"} 2>&1 | tee "$BUILD/q4-ci-tests.log"
        rc=${PIPESTATUS[0]}
        D_TESTS=$((SECONDS - t))
        endgroup
        TESTS_DESC=$(sed -n 's/.*tests passed, \([0-9]*\) tests* failed out of \([0-9]*\).*/\1 of \2 failed/p' \
            "$BUILD/q4-ci-tests.log" | tail -n 1)
        case "$TESTS_DESC" in "0 of "*) TESTS_DESC="${TESTS_DESC#0 of }"; TESTS_DESC="${TESTS_DESC% failed} passed" ;; esac
        if [ -z "$TESTS_DESC" ]; then
            TESTS_DESC=$(sed -n 's/.*tests passed out of \([0-9]*\).*/\1 passed/p' "$BUILD/q4-ci-tests.log" | tail -n 1)
        fi
        if [ -n "${Q4_CI_CTEST_EXCLUDE:-}" ]; then
            TESTS_DESC="${TESTS_DESC:+$TESTS_DESC; }left out: $Q4_CI_CTEST_EXCLUDE"
        fi
        if [ "$rc" = 0 ]; then
            ST_TESTS=ok
        else
            ST_TESTS=FAILED
            annotate "tests failed${TESTS_DESC:+: $TESTS_DESC}"
        fi
    else
        ST_TESTS=skipped
    fi
fi

# ------------------------------------------------------------------------------------------------------------------
# kernels: tools/qwen4/gpu_compile_check.sh with the compiler found above and nothing else

if [ "$BACKEND" != cpu ]; then
    check=(bash "$ROOT/tools/qwen4/gpu_compile_check.sh" -j "$JOBS")
    envs=(env)
    case "$BACKEND" in
        cuda)
            # its "nvcc" toolchain is the nvcc on PATH when no Q4_CUDA*_HOME is set
            envs+=(-u Q4_CUDA12_HOME -u Q4_CUDA13_HOME -u Q4_CUDA12_CCBIN "PATH=$(dirname "$NVCC"):$PATH")
            if [ -n "${HOSTCXX:-}" ]; then envs+=("NVCC_PREPEND_FLAGS=-ccbin $HOSTCXX"); fi
            check+=(--only nvcc --cuda-arch "$TCOMMA")
            ;;
        hip)
            envs+=("Q4_ROCM_CLANG=$HIPCLANG" "Q4_ROCM_HOME=$ROCM" "Q4_ROCM_DEVICE_LIBS=${Q4_ROCM_DEVICE_LIBS:-}")
            check+=(--only "hip,gfx12" --hip-arch "$TCOMMA")
            ;;
        sycl)
            envs+=(-u Q4_SYCL_HOME "PATH=$(dirname "$ICPX"):$PATH")
            check+=(--only "sycl16,sycl32" --sycl-targets "$TCOMMA")
            ;;
    esac
    group "kernels (tools/qwen4/gpu_compile_check.sh)"
    echo "+ ${check[*]}"
    t=$SECONDS
    "${envs[@]}" "${check[@]}" 2>&1 | tee "$BUILD/q4-ci-kernels.log"
    rc=${PIPESTATUS[0]}
    D_KERNELS=$((SECONDS - t))
    endgroup
    KERNELS_DESC=$(sed -n 's/^\[gpu_compile_check\] all \([0-9]*\) compiles* passed.*/\1 compiles/p' \
        "$BUILD/q4-ci-kernels.log" | tail -n 1)
    if [ "$KERNELS_DESC" = "1 compiles" ]; then KERNELS_DESC="1 compile"; fi
    case "$rc" in
        0) ST_KERNELS=ok ;;
        1) ST_KERNELS=FAILED; annotate "a kernel does not compile, or breaks the kernel rules (gpu_compile_check.sh)" ;;
        *)
            ST_KERNELS=FAILED
            KERNELS_DESC="setup error $rc"
            annotate "gpu_compile_check.sh could not run (exit $rc)"
            ;;
    esac
fi

# ------------------------------------------------------------------------------------------------------------------

for s in "$ST_CONFIGURE" "$ST_BUILD" "$ST_TESTS" "$ST_KERNELS"; do
    if [ "$s" = FAILED ]; then finish 1; fi
done
finish 0
