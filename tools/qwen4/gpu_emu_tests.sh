#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# Builds and runs the qwen4moe kernel tests on a machine without a GPU (docs/qwen4moe/GPU_DESIGN.md, sections 7.2 to
# 7.4):
#   emu    every tests/qwen4moe/gpu/test_*.cpp under the CPU emulation at sub-group widths 16, 32 and 64
#          (-DQ4_GPU_EMU -DQ4_EMU_WARP=W -ffp-contract=off), linked with the engine core (src/qwen4moe/*.cpp but
#          q4_main.cpp; never with the GPU libraries)
#   sycl   every tests/qwen4moe/sycl/test_*.cpp with icpx -fsycl at sub-groups 16 and 32 (-fno-fast-math
#          -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt), run on the OpenCL CPU device
#          (ONEAPI_DEVICE_SELECTOR=opencl:cpu), when a SYCL toolchain is found (tools/qwen4/sycl_toolchain.sh)
#   asan   the emulation tests at width 32 with AddressSanitizer and UndefinedBehaviorSanitizer (the emulation then
#          runs each GPU thread as an OS thread, so the sanitizers see every access of the kernels)
#   tsan   test_layer at width 32 with ThreadSanitizer: the cases built on barriers and shuffles must run without a
#          report, and the planted missing barrier (layer_race) must be reported as a data race
#   exact  tests/qwen4moe/test_exact.cpp: the exact functions on a sample and at the edges (--exact-full: every one of
#          the 2^32 inputs, minutes per thread)
#   lint   the lint's negative test: planted rule breaks in scratch files, each of which tools/qwen4/
#          gpu_compile_check.sh must reject while a clean file passes (needs one GPU toolchain for the gate to start;
#          skipped without one)
# Builds run in parallel (-j); test programs run one at a time. Logs and binaries stay in the work directory: the
# engine core is compiled once and rebuilt when a source or a header of src/qwen4moe changes, a test program is
# rebuilt when its command, its source, the core or any header of src/qwen4moe or tests/qwen4moe is newer.
#
#   tools/qwen4/gpu_emu_tests.sh [options] [NAME...]      NAME: test names to run (test_layer, test_decode, ...;
#                                                         default all)
#     --work DIR            build and log directory (default: ${TMPDIR:-/tmp}/q4emu-tests)
#     --only LIST           parts to run, comma list of: emu sycl asan tsan exact lint (default: all)
#     --widths LIST         emulation widths (default 16,32,64)
#     --sg LIST             SYCL sub-groups (default 16,32)
#     --sycl PREFIX         the SYCL toolchain of tools/qwen4/sycl_toolchain.sh PREFIX (default: a sourced
#                           sycl_env.sh, else icpx on PATH)
#     --toolchains PREFIX   the GPU toolchains of tools/qwen4/gpu_toolchains.sh PREFIX, for the lint test (default:
#                           a sourced env.sh)
#     --exact-full          test_exact over all 2^32 inputs
#     --build-only          build the test programs, run nothing
#     --timeout SEC         per test program (default 1800)
#     -j N                  parallel compiles, and test_exact's threads (default 2)
#     -h, --help
#   Environment: CXX (default g++); test arguments after `--` are passed to every test program (case filters, -v).
#
# Exit status: 0 when every build and test passed, 1 otherwise, 2 for a usage or setup error.

set -uo pipefail

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WORK="${TMPDIR:-/tmp}/q4emu-tests"
ONLY="emu,sycl,asan,tsan,exact,lint"
WIDTHS="16,32,64"
SGS="16,32"
SYCL_PREFIX=""
TC_PREFIX=""
EXACT_FULL=0
BUILD_ONLY=0
TIMEOUT=1800
JOBS=2
NAMES=()
TEST_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --work) WORK=${2:?}; shift 2 ;;
        --only) ONLY=${2:?}; shift 2 ;;
        --widths) WIDTHS=${2:?}; shift 2 ;;
        --sg) SGS=${2:?}; shift 2 ;;
        --sycl) SYCL_PREFIX=${2:?}; shift 2 ;;
        --toolchains) TC_PREFIX=${2:?}; shift 2 ;;
        --exact-full) EXACT_FULL=1; shift ;;
        --build-only) BUILD_ONLY=1; shift ;;
        --timeout) TIMEOUT=${2:?}; shift 2 ;;
        -j) JOBS=${2:?}; shift 2 ;;
        -j*) JOBS=${1#-j}; shift ;;
        -h | --help) usage; exit 0 ;;
        --) shift; TEST_ARGS=("$@"); break ;;
        -*) echo "gpu_emu_tests: unknown option $1 (see --help)" >&2; exit 2 ;;
        *) NAMES+=("$1"); shift ;;
    esac
done

say() { printf '[gpu_emu_tests] %s\n' "$*"; }
die() { printf '[gpu_emu_tests] error: %s\n' "$*" >&2; exit 2; }

case "$JOBS" in '' | *[!0-9]*) die "-j needs a number" ;; esac
[ "$JOBS" -ge 1 ] || JOBS=1
case "$TIMEOUT" in '' | *[!0-9]*) die "--timeout needs a number of seconds" ;; esac
for w in ${WIDTHS//,/ }; do case "$w" in 16 | 32 | 64) ;; *) die "--widths: 16, 32 or 64" ;; esac; done
for s in ${SGS//,/ }; do case "$s" in 16 | 32) ;; *) die "--sg: 16 or 32" ;; esac; done
want() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
named() {  # named TEST: true when TEST is selected
    [ ${#NAMES[@]} -eq 0 ] && return 0
    local n
    for n in "${NAMES[@]}"; do [ "$1" = "$n" ] || [ "$1" = "${n}_sycl" ] && return 0; done
    return 1
}

CXX=${CXX:-g++}
command -v "$CXX" >/dev/null 2>&1 || die "no C++ compiler ($CXX)"
mkdir -p "$WORK" || die "cannot create $WORK"
WORK=$(cd "$WORK" && pwd)
mkdir -p "$WORK/bin" "$WORK/log" "$WORK/job"

SRC="$ROOT/src/qwen4moe"
TESTS="$ROOT/tests/qwen4moe"
INC=(-I "$SRC" -I "$TESTS")
CXXFLAGS=(-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror)
CORE_FLAGS=(-std=c++17 -O2 -ffp-contract=off -Wall -Wextra)
SAN_FLAGS=(-O1 -g -fno-omit-frame-pointer "-fsanitize=address,undefined" -fno-sanitize-recover=undefined)
TSAN_FLAGS=(-O1 -g -fno-omit-frame-pointer -fsanitize=thread)

# the SYCL toolchain
ICPX=""
if want sycl; then
    if [ -n "$SYCL_PREFIX" ]; then
        [ -f "$SYCL_PREFIX/sycl_env.sh" ] || die "$SYCL_PREFIX/sycl_env.sh not found (tools/qwen4/sycl_toolchain.sh)"
        # shellcheck disable=SC1091
        source "$SYCL_PREFIX/sycl_env.sh"
    fi
    if [ -n "${Q4_SYCL_HOME:-}" ] && [ -x "$Q4_SYCL_HOME/bin/icpx" ]; then
        ICPX="$Q4_SYCL_HOME/bin/icpx"
    elif command -v icpx >/dev/null 2>&1; then
        ICPX=$(command -v icpx)
    fi
fi

# ------------------------------------------------------------------------------------------------------------------
# the engine core: one archive per flavour (plain, sanitized), rebuilt per object when its source or any header of
# src/qwen4moe is newer

build_core() {  # build_core DIR FLAGS...: prints nothing, returns non-zero on a failed compile
    local dir=$1
    shift
    mkdir -p "$dir"
    local newest_h
    newest_h=$(find "$SRC" "$SRC/cpu" -maxdepth 1 -name '*.h' -printf '%T@\n' | sort -n | tail -n 1)
    local list="$dir/sources.txt"
    : >"$list"
    local f n o
    for f in "$SRC"/*.cpp "$SRC"/cpu/q4_cpu.cpp; do  # and the CPU lane's generic kernels (the reference calls them)
        n=$(basename "$f" .cpp)
        [ "$n" = q4_main ] && continue
        o="$dir/$n.o"
        if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || awk -v a="$(stat -c %Y "$o")" -v b="${newest_h%.*}" 'BEGIN { exit !(b >= a) }'; then
            printf '%s\n' "$f" >>"$list"
        fi
    done
    # objects of sources that are gone
    for o in "$dir"/*.o; do
        [ -e "$o" ] || continue
        [ -f "$SRC/$(basename "$o" .o).cpp" ] || [ -f "$SRC/cpu/$(basename "$o" .o).cpp" ] || rm -f "$o"
    done
    if [ -s "$list" ]; then
        say "core ($(basename "$dir")): compiling $(wc -l <"$list") sources"
        local flags
        flags=$(printf '%q ' "$@")
        # shellcheck disable=SC2016  # the inner script expands its own arguments
        if ! xargs -P "$JOBS" -I{} bash -c 'n=$(basename "$1" .cpp); '"$CXX $flags"' -I "$2" -c "$1" -o "$3/$n.o" >"$3/$n.log" 2>&1 || { echo "core: $1 failed:"; head -n 20 "$3/$n.log"; exit 255; }' _ {} "$SRC" "$dir" <"$list"; then
            return 1
        fi
        rm -f "$dir/libq4_core.a"
    fi
    if [ ! -f "$dir/libq4_core.a" ]; then
        ar rcs "$dir/libq4_core.a" "$dir"/*.o || return 1
    fi
    return 0
}

# ------------------------------------------------------------------------------------------------------------------
# the jobs: one compile per (test, variant), run in parallel; then the programs, one at a time

RESULTS=()  # "name|variant|status|seconds|log"
fail=0
record() { RESULTS+=("$1|$2|$3|$4|$5"); [ "$3" = ok ] || [ "$3" = skipped ] || fail=1; }

BUILDS=()  # "name|variant|binary|command file|inputs (;-separated)"
add_build() {  # add_build NAME VARIANT BINARY INPUTS ARG...: INPUTS, the sources and libraries besides the headers
    local name=$1 variant=$2 bin=$3 inputs=$4 id="$1.$2"
    shift 4
    local args="$WORK/job/$id.args"
    # the command file keeps its time while the command is unchanged (a changed command rebuilds)
    printf '%s\n' "$@" >"$args.new"
    if cmp -s "$args.new" "$args"; then rm -f "$args.new"; else mv -f "$args.new" "$args"; fi
    BUILDS+=("$name|$variant|$bin|$args|$inputs")
}

up_to_date() {  # up_to_date BINARY ARGS-FILE INPUT...: the binary is newer than its command, inputs and every header
    local bin=$1 args=$2 f
    shift 2
    [ -x "$bin" ] && [ "$bin" -nt "$args" ] || return 1
    for f in "$@"; do
        if [ -e "$f" ] && [ "$f" -nt "$bin" ]; then return 1; fi
    done
    [ -z "$(find "$SRC" "$TESTS" -name '*.h' -newer "$bin" -print -quit 2>/dev/null)" ]
}

# shellcheck disable=SC2317  # called through xargs
run_build() {  # run_build ARGS-FILE LOG
    local args
    mapfile -t args <"$1"
    "${args[@]}" >"$2" 2>&1
}
export -f run_build

core_ok=0
core_san_ok=0
if want emu || want sycl || want asan || want tsan; then
    if build_core "$WORK/core" "${CORE_FLAGS[@]}"; then core_ok=1; else record core plain FAIL 0 "$WORK/core"; fi
fi
if want asan; then
    if build_core "$WORK/core-san" "${CORE_FLAGS[@]}" "${SAN_FLAGS[@]}"; then core_san_ok=1; else
        record core sanitized FAIL 0 "$WORK/core-san"
    fi
fi

shopt -s nullglob
emu_srcs=("$TESTS"/gpu/test_*.cpp)
sycl_srcs=("$TESTS"/sycl/test_*.cpp)
shopt -u nullglob

for f in "${emu_srcs[@]+"${emu_srcs[@]}"}"; do
    name=$(basename "$f" .cpp)
    named "$name" || continue
    if want emu && [ "$core_ok" = 1 ]; then
        for w in ${WIDTHS//,/ }; do
            add_build "$name" "emu$w" "$WORK/bin/$name.emu$w" "$f;$WORK/core/libq4_core.a" \
                "$CXX" "${CXXFLAGS[@]}" -DQ4_GPU_EMU "-DQ4_EMU_WARP=$w" "${INC[@]}" "$f" "$WORK/core/libq4_core.a" \
                -pthread -o "$WORK/bin/$name.emu$w"
        done
    fi
    if want asan && [ "$core_san_ok" = 1 ]; then
        add_build "$name" "asan32" "$WORK/bin/$name.asan32" "$f;$WORK/core-san/libq4_core.a" \
            "$CXX" "${CXXFLAGS[@]}" "${SAN_FLAGS[@]}" -DQ4_GPU_EMU -DQ4_EMU_WARP=32 "${INC[@]}" "$f" \
            "$WORK/core-san/libq4_core.a" -pthread -o "$WORK/bin/$name.asan32"
    fi
    # the core stays uninstrumented: the races looked for are in the kernels and the emulation (headers)
    if want tsan && [ "$core_ok" = 1 ] && [ "$name" = test_layer ]; then
        add_build "$name" "tsan32" "$WORK/bin/$name.tsan32" "$f;$WORK/core/libq4_core.a" \
            "$CXX" "${CXXFLAGS[@]}" "${TSAN_FLAGS[@]}" -DQ4_GPU_EMU -DQ4_EMU_WARP=32 "${INC[@]}" "$f" \
            "$WORK/core/libq4_core.a" -pthread -o "$WORK/bin/$name.tsan32"
    fi
done
if want sycl; then
    if [ -z "$ICPX" ]; then
        record sycl - skipped 0 "no icpx (tools/qwen4/sycl_toolchain.sh PREFIX, then --sycl PREFIX)"
    elif [ "$core_ok" = 1 ]; then
        for f in "${sycl_srcs[@]+"${sycl_srcs[@]}"}"; do
            name=$(basename "$f" .cpp)
            named "$name" || continue
            # a SYCL test may include its emulation twin (tests/qwen4moe/gpu/test_NAME.cpp)
            for sg in ${SGS//,/ }; do
                add_build "$name" "sycl$sg" "$WORK/bin/$name.sycl$sg" \
                    "$f;$TESTS/gpu/${name%_sycl}.cpp;$WORK/core/libq4_core.a" "$ICPX" -fsycl -std=c++17 -O2 \
                    -fno-fast-math -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wall -Wextra \
                    -Werror "-DQ4_SYCL_SG=$sg" "${INC[@]}" "$f" "$WORK/core/libq4_core.a" -pthread \
                    -o "$WORK/bin/$name.sycl$sg"
            done
        done
    fi
fi
if want exact; then
    add_build test_exact host "$WORK/bin/test_exact" "$TESTS/test_exact.cpp" "$CXX" "${CXXFLAGS[@]}" "${INC[@]}" \
        "$TESTS/test_exact.cpp" -pthread -o "$WORK/bin/test_exact"
fi

TODO=()
for b in "${BUILDS[@]+"${BUILDS[@]}"}"; do
    IFS='|' read -r name variant bin args inputs <<<"$b"
    # shellcheck disable=SC2086
    if up_to_date "$bin" "$args" ${inputs//;/ }; then continue; fi
    rm -f "$bin"  # a failed build leaves no program
    TODO+=("$b")
done
if [ ${#TODO[@]} -gt 0 ]; then
    say "building ${#TODO[@]} of ${#BUILDS[@]} test programs (-j$JOBS) in $WORK"
    t0=$SECONDS
    # shellcheck disable=SC2016  # the inner script expands its own arguments
    for b in "${TODO[@]}"; do
        IFS='|' read -r name variant bin args _ <<<"$b"
        printf '%s\0%s\0' "$args" "$WORK/log/$name.$variant.build.log"
    done | xargs -0 -n 2 -P "$JOBS" bash -c 'run_build "$1" "$2" || true' _
    say "builds took $((SECONDS - t0)) s"
elif [ ${#BUILDS[@]} -gt 0 ]; then
    say "${#BUILDS[@]} test programs up to date in $WORK"
fi

# ------------------------------------------------------------------------------------------------------------------
# runs

run_test() {  # run_test NAME VARIANT BINARY [ENV=VALUE...] -- ARGS...
    local name=$1 variant=$2 bin=$3
    shift 3
    local envs=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
    [ $# -gt 0 ] && shift
    local log="$WORK/log/$name.$variant.log" t0=$SECONDS st=ok rc=0
    (cd "$ROOT" && env "${envs[@]+"${envs[@]}"}" timeout "$TIMEOUT" "$bin" "$@") >"$log" 2>&1 || rc=$?
    if [ "$rc" -ne 0 ]; then
        st=FAIL
        [ "$rc" -ne 124 ] || st=TIMEOUT
    fi
    record "$name" "$variant" "$st" $((SECONDS - t0)) "$log"
    printf '[gpu_emu_tests] %-22s %-8s %-7s %4d s  %s\n' "$name" "$variant" "$st" $((SECONDS - t0)) "$(grep -E ': [0-9]+ cases, [0-9]+ failures|^test_exact: (pass|FAILED)' "$log" | tail -n 1)"
}

tsan_test() {  # tsan_test NAME BINARY: barrier and shuffle cases without a report, the planted race reported
    local name=$1 bin=$2 clean="$WORK/log/$1.tsan32.clean.log" race="$WORK/log/$1.tsan32.race.log" t0=$SECONDS
    local rc1=0 rc2=0 clean_ok=0 caught=0 st=ok
    (cd "$ROOT" && env Q4_EMU_THREADS=1 "TSAN_OPTIONS=halt_on_error=1:exitcode=66" timeout "$TIMEOUT" "$bin" \
        layer_lds layer_sum16 layer_lanes layer_atomic) >"$clean" 2>&1 || rc1=$?
    (cd "$ROOT" && env Q4_EMU_THREADS=1 "TSAN_OPTIONS=exitcode=66" timeout "$TIMEOUT" "$bin" layer_race) >"$race" 2>&1 ||
        rc2=$?
    if [ "$rc1" -eq 0 ] && ! grep -q 'ThreadSanitizer' "$clean"; then clean_ok=1; fi
    if [ "$rc2" -ne 124 ] && grep -q 'WARNING: ThreadSanitizer: data race' "$race" && grep -q 'q4tk_bad_race' "$race"; then
        caught=1
    fi
    if [ "$clean_ok" = 0 ] || [ "$caught" = 0 ]; then st=FAIL; fi
    record "$name" tsan32 "$st" $((SECONDS - t0)) "$clean $race"
    printf '[gpu_emu_tests] %-22s %-8s %-7s %4d s  barrier, shuffle and atomic cases: %s (rc %d); planted race: %s (data races reported: %d)\n' \
        "$name" tsan32 "$st" $((SECONDS - t0)) "$([ "$clean_ok" = 1 ] && echo clean || echo REPORTED)" "$rc1" \
        "$([ "$caught" = 1 ] && echo caught || echo MISSED)" "$(grep -c 'WARNING: ThreadSanitizer: data race' "$race")"
}

for b in "${BUILDS[@]+"${BUILDS[@]}"}"; do
    IFS='|' read -r name variant bin args _ <<<"$b"
    if [ ! -x "$bin" ]; then
        record "$name" "$variant" "BUILD-FAIL" 0 "$WORK/log/$name.$variant.build.log"
        printf '[gpu_emu_tests] %-22s %-8s BUILD-FAIL (%s)\n' "$name" "$variant" "$WORK/log/$name.$variant.build.log"
        head -n 25 "$WORK/log/$name.$variant.build.log" | sed 's/^/    /'
        continue
    fi
    if [ "$BUILD_ONLY" = 1 ]; then
        record "$name" "$variant" ok 0 "$bin"
        printf '[gpu_emu_tests] %-22s %-8s built   %s\n' "$name" "$variant" "$bin"
        continue
    fi
    case "$variant" in
        emu*) run_test "$name" "$variant" "$bin" -- "${TEST_ARGS[@]+"${TEST_ARGS[@]}"}" ;;
        asan*) run_test "$name" "$variant" "$bin" Q4_EMU_THREADS=1 "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1" \
            "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1" -- "${TEST_ARGS[@]+"${TEST_ARGS[@]}"}" ;;
        tsan*) tsan_test "$name" "$bin" ;;
        sycl*) run_test "$name" "$variant" "$bin" ONEAPI_DEVICE_SELECTOR=opencl:cpu -- \
            "${TEST_ARGS[@]+"${TEST_ARGS[@]}"}" ;;
        host)
            if [ "$EXACT_FULL" = 1 ]; then
                run_test "$name" full "$bin" -- --full -j "$JOBS"
            else
                run_test "$name" sample "$bin" -- -j "$JOBS"
            fi
            ;;
    esac
done

# ------------------------------------------------------------------------------------------------------------------
# the lint's negative test

lint_test() {
    local gate="$ROOT/tools/qwen4/gpu_compile_check.sh" dir="$WORK/lint" tc_args=() only=""
    rm -rf "$dir"
    mkdir -p "$dir/k" "$dir/sycl"
    if [ -n "$TC_PREFIX" ]; then
        [ -f "$TC_PREFIX/env.sh" ] || die "$TC_PREFIX/env.sh not found (tools/qwen4/gpu_toolchains.sh)"
        tc_args+=(--toolchains "$TC_PREFIX")
        # shellcheck disable=SC1091
        source "$TC_PREFIX/env.sh"
    fi
    [ -n "$SYCL_PREFIX" ] && tc_args+=(--sycl "$SYCL_PREFIX")
    # the cheapest toolchain the gate will find: the lint runs before any compile, the planted files then fail to
    # compile (that is not what is tested)
    if [ -n "${Q4_ROCM_CLANG:-}" ]; then only=hip
    elif [ -n "${Q4_CUDA12_HOME:-}" ]; then only=cuda12
    elif [ -n "${Q4_CUDA13_HOME:-}" ]; then only=cuda13
    elif command -v nvcc >/dev/null 2>&1; then only=nvcc
    elif [ -n "$ICPX" ]; then only=sycl16
    else
        record lint - skipped 0 "no GPU toolchain for the gate to start (--toolchains PREFIX)"
        say "lint: skipped (no GPU toolchain; --toolchains PREFIX)"
        return
    fi
    # one rule break per file (kernel files: the vendor runtime, launches, shuffles, ballots, the width, warp sync,
    # vendor headers, unroll pragmas, __shared__, built-in indices, barriers, double; SYCL files: dpct, the legacy
    # compat layer, Maya's SYCL headers, unroll pragmas)
    local -A planted=(
        [k/r_runtime.h]='inline void f(float ** p) { cudaMalloc((void **) p, 4); }'
        [k/r_hipruntime.h]='inline void f(void * p) { hipFree(p); }'
        [k/r_launch.h]='inline void f() { k<<<1, 64>>>(); }'
        [k/r_shfl.h]='inline float f(float v) { return __shfl_xor_sync(0xffffffffu, v, 1); }'
        [k/r_ballot.h]='inline unsigned f(bool p) { return __ballot_sync(0xffffffffu, p); }'
        [k/r_warpsize.h]='inline int f() { return warpSize; }'
        [k/r_syncwarp.h]='inline void f() { __syncwarp(); }'
        [k/r_include.h]='#include <cuda_fp16.h>'
        [k/r_include_hip.h]='#include <hip/hip_runtime.h>'
        [k/r_unroll.h]='inline int f(const int * a) { int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { s += a[i]; } return s; }'
        [k/r_shared.h]='inline void f() { __shared__ float xs[64]; xs[0] = 0.0f; }'
        [k/r_threadidx.h]='inline int f() { return (int) threadIdx.x; }'
        [k/r_blockidx.h]='inline int f() { return (int) blockIdx.y + (int) gridDim.x + (int) blockDim.x; }'
        [k/r_syncthreads.h]='inline void f() { __syncthreads(); }'
        [k/r_double.h]='inline float f(float x) { double d = x; return (float) (d * d); }'
        [sycl/r_dpct.h]='inline void f() { dpct::get_default_queue(); }'
        [sycl/r_compat.h]='#include "sycl_compat.hpp"'
        [sycl/r_maya.h]='#include "maya/sycl_common.h"'
        [sycl/r_unroll.h]='inline int f(const int * a) { int s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { s += a[i]; } return s; }'
    )
    local f
    for f in "${!planted[@]}"; do
        printf '// Project Maya - qwen4moe\n// a planted rule break for the lint test of tools/qwen4/gpu_emu_tests.sh\n#pragma once\n%s\n' \
            "${planted[$f]}" >"$dir/$f"
    done
    # clean files: the rules' names in comments only, and the real proof kernels
    printf '%s\n' '// Project Maya - qwen4moe' '// clean: threadIdx, __syncthreads, double and cudaMalloc in a comment are fine' \
        '#pragma once' '#include "gpu/q4_gpu.h"' \
        'Q4_DEV float clean_sum(const q4_item & it, float v) { return q4_sum16(it, v); }' >"$dir/k/clean.h"
    cp "$TESTS/gpu/q4t_layer.h" "$TESTS/gpu/q4t_hash.h" "$dir/k/"
    local out="$WORK/log/lint.log" t0=$SECONDS
    (cd "$ROOT" && bash "$gate" "${tc_args[@]+"${tc_args[@]}"}" --only "$only" --cuda-arch 75 --hip-arch gfx1100 \
        -j "$JOBS" -I "$TESTS" "$dir"/k/*.h "$dir"/sycl/*.h) >"$out" 2>&1
    local missed=() wrong=()
    for f in "${!planted[@]}"; do
        grep -qE "lint: .*/$f (breaks|uses)" "$out" || missed+=("$f")
    done
    for f in clean.h q4t_layer.h q4t_hash.h; do
        if grep -qE "lint: .*/k/$f (breaks|uses)" "$out"; then wrong+=("$f"); fi
    done
    local st=ok
    if [ ${#missed[@]} -gt 0 ] || [ ${#wrong[@]} -gt 0 ]; then st=FAIL; fi
    record lint "$only" "$st" $((SECONDS - t0)) "$out"
    printf '[gpu_emu_tests] %-22s %-8s %-7s %4d s  %d planted rule breaks, %d caught; %d clean files, %d flagged\n' \
        lint "$only" "$st" $((SECONDS - t0)) "${#planted[@]}" $((${#planted[@]} - ${#missed[@]})) 3 "${#wrong[@]}"
    [ ${#missed[@]} -eq 0 ] || say "lint missed: ${missed[*]}"
    [ ${#wrong[@]} -eq 0 ] || say "lint flagged clean files: ${wrong[*]}"
}
if want lint && [ "$BUILD_ONLY" = 0 ]; then lint_test; fi

# ------------------------------------------------------------------------------------------------------------------
# summary

echo
n_ok=0
n_all=0
for r in "${RESULTS[@]+"${RESULTS[@]}"}"; do
    IFS='|' read -r name variant st _ log <<<"$r"
    n_all=$((n_all + 1))
    case "$st" in ok | skipped) n_ok=$((n_ok + 1)) ;; *) say "FAILED: $name $variant ($st): $log" ;; esac
done
if [ "$fail" = 0 ]; then
    say "all $n_all passed (logs in $WORK/log)"
    exit 0
fi
say "$((n_all - n_ok)) of $n_all FAILED (logs in $WORK/log)"
exit 1
