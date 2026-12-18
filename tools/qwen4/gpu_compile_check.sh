#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# Compile-only check of the qwen4moe GPU kernels for every target architecture, on a machine with or without a GPU.
# Each src/qwen4moe/gpu/*.cu is compiled to an object file (nothing is linked, no GPU runtime is needed), and each
# src/qwen4moe/gpu/*.h is compiled on its own (a one-line file that includes it), for:
#   CUDA   sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 sm_120      every nvcc found compiles the ones it supports: CUDA 12.0
#          (sm_60 sm_61 sm_100 on request)                  sm_60..sm_90, CUDA 13 sm_75..sm_120 (the oldest and the
#                                                           newest toolkit, so the overlap is compiled twice)
#   HIP    gfx906 gfx90a gfx942 (wave64) gfx1030 gfx1100 (wave32), and gfx1101 gfx1102 gfx1150 gfx1151 gfx1200
#          gfx1201 when the compiler knows them; gfx1200/gfx1201 fall back to the gfx12 stand-in of gpu_toolchains.sh
#   SYCL   when icpx is found (tools/qwen4/sycl_toolchain.sh): every src/qwen4moe/sycl/*.cpp and *.h, and the headers
#          of src/qwen4moe/gpu but those that declare CUDA/HIP launchers, at sub-groups 16 and 32, for spir64 and,
#          when ocloc is there, ahead of time for the Arc B580 and A770 (intel_gpu_bmg_g21, intel_gpu_acm_g10; linked
#          into a shared object, since DPC++ compiles the device code at the link)
# with the engine's flags (-O3, no implicit FMA contraction: nvcc --fmad=false, clang -ffp-contract=off, icpx
# -fno-fast-math -ffp-contract=off with correctly rounded divide and sqrt) and warnings as errors: nvcc -Werror
# all-warnings, ptxas --warning-as-error, host -Wall -Wextra -Werror -Wdouble-promotion; clang and icpx -Wall -Wextra
# -Werror -Wdouble-promotion (an implicit float -> double promotion is an error; SYCL kernels also carry device_has(),
# so any FP64 in one fails the compile). q4g_selftest.cu and sycl/q4s_selftest.cpp instantiate every helper of
# q4_gpu.h as device code. A lint pass first checks the kernel rules of docs/qwen4moe/GPU_DESIGN.md section 5:
#   - no vendor API, built-in index, barrier, __shared__ or #pragma unroll in kernel files (everything goes through
#     q4_gpu.h), no legacy or migration layer (dpct, sycl_compat, maya/ headers) in SYCL files;
#   - no double and no long (32 bits on Windows) anywhere, and no floating literal without the f suffix (0.5 is a
#     double: write 0.5f);
#   - no Q4_WARP in launch code (q4g_*.cu, q4s_*.cpp, q4a_*.h): host-side sizes use Q4_RED_FLOATS(NT) and the like;
#   - every __global__ entry point declares its work-group size (Q4_LAUNCH_BOUNDS(NT) on the same line), and every
#     SYCL kernel carries Q4S_KERNEL(NT) (within two lines of its parallel_for), never the bare attributes.
#
#   tools/qwen4/gpu_compile_check.sh [options] [FILE...]       FILE: .cu or .h files (default: all of --src)
#     --toolchains PREFIX   use the compilers installed by tools/qwen4/gpu_toolchains.sh PREFIX, and the SYCL ones
#                           of tools/qwen4/sycl_toolchain.sh when PREFIX/sycl_env.sh exists (default: the Q4_*
#                           variables of a sourced env.sh, else nvcc on PATH and /opt/rocm or hipcc on PATH)
#     --sycl PREFIX         use the SYCL toolchain of tools/qwen4/sycl_toolchain.sh PREFIX (default: a sourced
#                           sycl_env.sh, else icpx on PATH)
#     --src DIR             kernel directory (default: src/qwen4moe/gpu of this checkout)
#     --sycl-src DIR        SYCL directory (default: the sycl directory beside --src)
#     --only LIST           toolchains to use, comma list of: cuda12 cuda13 nvcc hip gfx12 sycl16 sycl32 (default:
#                           all found)
#     --cuda-arch LIST      CUDA architectures (default: 70,75,80,86,89,90,120; 60, 61 and 100 on request)
#     --sycl-targets LIST   SYCL targets (default: spir64, plus intel_gpu_bmg_g21,intel_gpu_acm_g10 with ocloc)
#     --hip-arch LIST       AMD architectures (default: gfx906,gfx90a,gfx942,gfx1030,gfx1100,gfx1101,gfx1102,
#                           gfx1150,gfx1151,gfx1200,gfx1201)
#     -j N                  parallel compiles (default 2)
#     -I DIR                extra include directory (repeatable)
#     -D NAME[=VALUE]       extra macro definition (repeatable)
#     -O LEVEL              optimisation level for host and device code (default 3)
#     --keep DIR            keep the objects and logs in DIR
#     --resource-usage      print registers / shared memory / spills per kernel (ptxas -v, clang remarks)
#     --no-lint             skip the lint pass
#     -h, --help
#
# Exit status: 0 when every compile and the lint pass succeed, 1 otherwise, 2 for a usage or setup error.

set -uo pipefail

usage() {
    awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
}

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
SRC="$ROOT/src/qwen4moe/gpu"
TC_PREFIX=""
SYCL_PREFIX=""
SYCL_SRC=""
SYCL_TARGETS=""
ONLY=""
CUDA_ARCHS="70,75,80,86,89,90,120"
HIP_ARCHS="gfx906,gfx90a,gfx942,gfx1030,gfx1031,gfx1100,gfx1101,gfx1102,gfx1150,gfx1151,gfx1200,gfx1201"
JOBS=2
KEEP=""
RES_USAGE=0
LINT=1
EXTRA_INC=()
EXTRA_DEF=()
OPT=3
FILES=()

while [ $# -gt 0 ]; do
    case "$1" in
        --toolchains) TC_PREFIX=${2:?}; shift 2 ;;
        --src) SRC=${2:?}; shift 2 ;;
        --sycl) SYCL_PREFIX=${2:?}; shift 2 ;;
        --sycl-src) SYCL_SRC=${2:?}; shift 2 ;;
        --sycl-targets) SYCL_TARGETS=${2:?}; shift 2 ;;
        --only) ONLY=${2:?}; shift 2 ;;
        --cuda-arch) CUDA_ARCHS=${2:?}; shift 2 ;;
        --hip-arch) HIP_ARCHS=${2:?}; shift 2 ;;
        -j) JOBS=${2:?}; shift 2 ;;
        -j*) JOBS=${1#-j}; shift ;;
        -I) EXTRA_INC+=("$(cd "${2:?}" && pwd)"); shift 2 ;;
        -D) EXTRA_DEF+=("-D${2:?}"); shift 2 ;;
        -D*) EXTRA_DEF+=("$1"); shift ;;
        -O) OPT=${2:?}; shift 2 ;;
        -O*) OPT=${1#-O}; shift ;;
        --keep) KEEP=${2:?}; shift 2 ;;
        --resource-usage) RES_USAGE=1; shift ;;
        --no-lint) LINT=0; shift ;;
        -h | --help) usage; exit 0 ;;
        -*) echo "gpu_compile_check: unknown option $1 (see --help)" >&2; exit 2 ;;
        *) FILES+=("$1"); shift ;;
    esac
done

say() { printf '[gpu_compile_check] %s\n' "$*"; }
die() { printf '[gpu_compile_check] error: %s\n' "$*" >&2; exit 2; }

[ -d "$SRC" ] || die "no kernel directory $SRC"
SRC=$(cd "$SRC" && pwd)
case "$JOBS" in '' | *[!0-9]*) die "-j needs a number" ;; esac
case "$OPT" in 0 | 1 | 2 | 3) ;; *) die "-O needs 0, 1, 2 or 3" ;; esac
[ "$JOBS" -ge 1 ] || JOBS=1

if [ -n "$TC_PREFIX" ]; then
    [ -f "$TC_PREFIX/env.sh" ] || die "$TC_PREFIX/env.sh not found (run tools/qwen4/gpu_toolchains.sh $TC_PREFIX)"
    # shellcheck disable=SC1091
    source "$TC_PREFIX/env.sh"
    if [ -z "$SYCL_PREFIX" ] && [ -f "$TC_PREFIX/sycl_env.sh" ]; then SYCL_PREFIX=$TC_PREFIX; fi
fi
if [ -n "$SYCL_PREFIX" ]; then
    [ -f "$SYCL_PREFIX/sycl_env.sh" ] || die "$SYCL_PREFIX/sycl_env.sh not found (run tools/qwen4/sycl_toolchain.sh $SYCL_PREFIX)"
    # shellcheck disable=SC1091
    source "$SYCL_PREFIX/sycl_env.sh"
fi
[ -n "$SYCL_SRC" ] || SYCL_SRC="$SRC/../sycl"

SYCL_FILES=()
if [ ${#FILES[@]} -eq 0 ]; then
    shopt -s nullglob
    FILES=("$SRC"/*.cu "$SRC"/*.h)
    if [ -d "$SYCL_SRC" ]; then SYCL_FILES=("$SYCL_SRC"/*.cpp "$SYCL_SRC"/*.h); fi
    shopt -u nullglob
else
    sel=()
    for f in "${FILES[@]}"; do
        case "$f" in *.cpp | */sycl/*.h) SYCL_FILES+=("$f") ;; *) sel+=("$f") ;; esac
    done
    FILES=("${sel[@]+"${sel[@]}"}")
fi
if [ -d "$SYCL_SRC" ]; then SYCL_SRC=$(cd "$SYCL_SRC" && pwd); fi
[ $((${#FILES[@]} + ${#SYCL_FILES[@]})) -gt 0 ] || die "nothing to compile in $SRC"

if [ -n "$KEEP" ]; then
    mkdir -p "$KEEP"
    WORK=$(cd "$KEEP" && pwd)
else
    WORK=$(mktemp -d "${TMPDIR:-/tmp}/q4cc.XXXXXX")
    trap 'rm -rf "$WORK"' EXIT
fi
mkdir -p "$WORK/obj" "$WORK/log" "$WORK/job" "$WORK/tu"

want_tc() { [ -z "$ONLY" ] && return 0; case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# ------------------------------------------------------------------------------------------------------------------
# toolchains: name|kind|compiler|extra flags|architectures (kind: cuda, hip or sycl)

TCS=()
tc_note=()

add_cuda() {  # add_cuda NAME NVCC [CCBIN]
    local name=$1 nvcc=$2 ccbin=${3:-} have archs="" a
    "$nvcc" --version >/dev/null 2>&1 || { tc_note+=("$name: $nvcc does not run"); return; }
    have=$("$nvcc" --list-gpu-code 2>/dev/null | tr '\n' ' ')
    for a in ${CUDA_ARCHS//,/ }; do
        case " $have " in *" sm_$a "*) archs="$archs $a" ;; esac
    done
    if [ -z "$archs" ]; then
        tc_note+=("$name: knows none of sm_${CUDA_ARCHS//,/ sm_}")
        return
    fi
    TCS+=("$name|cuda|$nvcc|$ccbin|${archs# }")
}

clang_knows() {  # clang_knows CLANG GFX
    "$1" --target=amdgcn-amd-amdhsa -mcpu="$2" -nogpulib -x c -c /dev/null -o /dev/null >/dev/null 2>&1
}

add_hip() {  # add_hip NAME CLANG ROCM_PATH DEVICE_LIB_PATH ARCH...
    local name=$1 clang=$2 rocm=$3 dl=$4 archs="" a
    shift 4
    "$clang" --version >/dev/null 2>&1 || { tc_note+=("$name: $clang does not run"); return; }
    for a in "$@"; do
        if clang_knows "$clang" "$a"; then archs="$archs $a"; fi
    done
    [ -n "$archs" ] || { tc_note+=("$name: knows none of $*"); return; }
    TCS+=("$name|hip|$clang|$rocm;$dl|${archs# }")
}

# CUDA
if [ -n "${Q4_CUDA12_HOME:-}" ] && want_tc cuda12; then add_cuda cuda12 "$Q4_CUDA12_HOME/bin/nvcc" "${Q4_CUDA12_CCBIN:-}"; fi
if [ -n "${Q4_CUDA13_HOME:-}" ] && want_tc cuda13; then add_cuda cuda13 "$Q4_CUDA13_HOME/bin/nvcc"; fi
if [ -z "${Q4_CUDA12_HOME:-}${Q4_CUDA13_HOME:-}" ] && want_tc nvcc && command -v nvcc >/dev/null 2>&1; then
    add_cuda nvcc "$(command -v nvcc)"
fi

# HIP: the toolchain prefix, else a ROCm install
hip_wanted=()
for a in ${HIP_ARCHS//,/ }; do hip_wanted+=("$a"); done
HIP_CLANG="" HIP_ROCM="" HIP_DL=""
if [ -n "${Q4_ROCM_CLANG:-}" ]; then
    HIP_CLANG=$Q4_ROCM_CLANG HIP_ROCM=$Q4_ROCM_HOME HIP_DL=$Q4_ROCM_DEVICE_LIBS
elif [ -x "${ROCM_PATH:-/opt/rocm}/llvm/bin/clang++" ]; then
    HIP_ROCM=${ROCM_PATH:-/opt/rocm}
    HIP_CLANG="$HIP_ROCM/llvm/bin/clang++"
fi
hip_known=()
if [ -n "$HIP_CLANG" ] && want_tc hip; then
    add_hip hip "$HIP_CLANG" "$HIP_ROCM" "$HIP_DL" "${hip_wanted[@]}"
    for a in "${hip_wanted[@]}"; do
        if clang_knows "$HIP_CLANG" "$a"; then hip_known+=("$a"); fi
    done
fi
# gfx12 stand-in for the architectures the HIP compiler does not know (gpu_toolchains.sh)
if [ -n "${Q4_GFX12_CLANG:-}" ] && [ -n "${Q4_GFX12_BITCODE:-}" ] && want_tc gfx12; then
    g12=()
    for a in "${hip_wanted[@]}"; do
        case "$a" in gfx12*) ;; *) continue ;; esac
        case " ${hip_known[*]:-} " in *" $a "*) continue ;; esac
        g12+=("$a")
    done
    if [ ${#g12[@]} -gt 0 ]; then
        add_hip gfx12 "$Q4_GFX12_CLANG" "$Q4_ROCM_HOME" "$Q4_GFX12_BITCODE" "${g12[@]}"
    fi
fi

# SYCL: icpx (sycl_toolchain.sh's, else one on PATH), at sub-groups 16 and 32
SYCL_CC=""
if [ -n "${Q4_SYCL_HOME:-}" ] && [ -x "$Q4_SYCL_HOME/bin/icpx" ]; then
    SYCL_CC="$Q4_SYCL_HOME/bin/icpx"
elif command -v icpx >/dev/null 2>&1; then
    SYCL_CC=$(command -v icpx)
fi
if [ -n "$SYCL_CC" ] && [ ${#SYCL_FILES[@]} -gt 0 ] && { want_tc sycl16 || want_tc sycl32; }; then
    if [ -z "$SYCL_TARGETS" ]; then
        SYCL_TARGETS=spir64
        if [ -n "${Q4_OCLOC:-}" ] || command -v ocloc >/dev/null 2>&1; then
            SYCL_TARGETS="spir64,intel_gpu_bmg_g21,intel_gpu_acm_g10"
        fi
    fi
    if "$SYCL_CC" --version >/dev/null 2>&1; then
        for sg in 16 32; do
            if want_tc "sycl$sg"; then TCS+=("sycl$sg|sycl|$SYCL_CC|$sg|${SYCL_TARGETS//,/ }"); fi
        done
    else
        tc_note+=("sycl: $SYCL_CC does not run")
    fi
fi

[ ${#TCS[@]} -gt 0 ] || die "no GPU compiler found (tools/qwen4/gpu_toolchains.sh PREFIX, then --toolchains PREFIX)"

# ------------------------------------------------------------------------------------------------------------------
# lint: the kernel rules (docs/qwen4moe/GPU_DESIGN.md, section 5)

lint_fail=0
lint_report() {  # lint_report FILE WHAT HITS
    printf '[gpu_compile_check] lint: %s %s:\n%s\n' "$1" "$2" "$3" | sed '2,$s/^/    /'
    lint_fail=1
}

lint_text() {  # lint_text FILE: the file without // comments, line numbers kept
    sed 's@//.*$@@' "$1"
}

lint_code() {  # lint_code FILE: the file without // comments and string literals, line numbers kept
    sed -e 's@//.*$@@' -e 's/"\([^"\\]\|\\.\)*"/""/g' "$1"
}

# a floating literal without the f suffix (a double), or with the l suffix (a long double)
FLOAT_LITERAL='(?<![\w.])(?:\d+\.\d*|\.\d+|\d+(?=[eE][-+]?\d))(?:[eE][-+]?\d+)?(?:[lL]\b|(?![\w.]))'

lint_numbers() {  # lint_numbers FILE: the checks every GPU file gets (kernel bodies, entry points, launchers)
    local f=$1 hits
    hits=$(lint_code "$f" | grep -nE '\b(double|long)\b' || true)
    [ -z "$hits" ] || lint_report "$f" "uses double or long (no FP64 on Intel Arc; long is 32 bits on Windows: use float, int64_t, size_t)" "$hits"
    hits=$(lint_code "$f" | grep -nP "$FLOAT_LITERAL" || true)
    [ -z "$hits" ] || lint_report "$f" "has floating literals without the f suffix (doubles: write 0.5f, 1e-6f)" "$hits"
    case "$(basename "$f")" in
        q4g_*.cu | q4s_*.cpp | q4a_*.h)
            hits=$(lint_code "$f" | grep -nE '\bQ4_WARP\b' || true)
            [ -z "$hits" ] || lint_report "$f" "uses Q4_WARP in launch code (a device-pass constant: size host-side buffers with Q4_RED_FLOATS(NT) and other NT-only formulas)" "$hits"
            ;;
    esac
}

if [ "$LINT" = 1 ]; then
    for f in "${FILES[@]+"${FILES[@]}"}"; do
        [ -f "$f" ] || continue
        b=$(basename "$f")
        case "$b" in q4_gpu.h | q4_gpu_emu.h) continue ;; esac
        # vendor names and constructs, built-in indices, barriers, __shared__: everything goes through q4_gpu.h
        hits=$(lint_text "$f" | grep -nE \
            '\b(cuda|hip)[A-Z][A-Za-z0-9_]*\b|<<<|\b__shfl[a-z_]*\b|\b__ballot[a-z_]*\b|\bwarpSize\b|\b__syncwarp\b|#[[:space:]]*include[[:space:]]*<(cuda|hip)|#[[:space:]]*pragma[[:space:]]+unroll|\b__shared__\b|\b(threadIdx|blockIdx|blockDim|gridDim)\b|\b__syncthreads\b' ||
            true)
        # exception: these files hold backend-specific kernels (CUDA sm_80+ TC, sm_70 Volta, sm_6x Pascal, or HIP-only fast paths) in vendor spelling
        case "$b" in
            q4g_gemvx.cu | q4g_moefast.cu | q4k_gemm_tc.h | q4g_ctx.cu | q4g_head.cu | q4g_p4.cu | \
                q4k_attn_p4.h | q4k_fitq_tc_f16.h | q4k_head_p4.h | q4k_moe.h)
                hits= ;;
        esac
        [ -z "$hits" ] || lint_report "$f" "breaks the kernel rules (use q4_gpu.h: q4_item, q4_sync, Q4G(...), Q4_LAUNCH, q4_shfl*, q4_ballot, Q4_UNROLL, Q4_DYNAMIC_SMEM in entry points)" "$hits"
        # exception: host-side std::chrono::duration<double> BW probe (q4g_ctx.cu) and CUDA sm_70-only 64-bit atomicMax(unsigned long long *) (q4k_fitq_tc_f16.h)
        case "$b" in
            q4g_ctx.cu | q4k_fitq_tc_f16.h) ;;
            *) lint_numbers "$f" ;;
        esac
        # every entry point declares its work-group size, so the compilers budget registers for it (rule R4)
        hits=$(lint_code "$f" | grep -nE '\b__global__\b' | grep -vE 'Q4_LAUNCH_BOUNDS\(|Q4_V70_BN128_LB' || true)
        [ -z "$hits" ] || lint_report "$f" "has __global__ entry points without Q4_LAUNCH_BOUNDS(NT) on the same line" "$hits"
    done
    for f in "${SYCL_FILES[@]+"${SYCL_FILES[@]}"}"; do
        [ -f "$f" ] || continue
        hits=$(lint_text "$f" | grep -nE '\bdpct\b|sycl_compat|#[[:space:]]*include[[:space:]]*[<"]maya/|#[[:space:]]*pragma[[:space:]]+unroll' || true)
        [ -z "$hits" ] || lint_report "$f" "uses a legacy or migration layer (use q4_sycl.h and q4_gpu.h)" "$hits"
        lint_numbers "$f"
        [ "$(basename "$f")" = q4_sycl.h ] && continue  # it defines Q4S_KERNEL
        # every kernel carries Q4S_KERNEL(NT): sub-group, work-group size and device_has(), never the bare attributes
        hits=$(lint_code "$f" | awk '
            /parallel_for/ { pend[NR] = $0 }
            /Q4S_KERNEL(_GRF256)?\(/ { for (n in pend) if (NR - n <= 2) delete pend[n] }
            /reqd_sub_group_size|reqd_work_group_size|device_has/ { bare[NR] = $0 }
            END {
                for (n in pend) printf "%d:%s (no Q4S_KERNEL)\n", n, pend[n]
                for (n in bare) printf "%d:%s (use Q4S_KERNEL)\n", n, bare[n]
            }' | sort -n || true)
        [ -z "$hits" ] || lint_report "$f" "has SYCL kernels without Q4S_KERNEL(NT)" "$hits"
    done
fi

# ------------------------------------------------------------------------------------------------------------------
# jobs: one per (file, toolchain), all of the toolchain's architectures in one compile; a failing job is retried
# per architecture so that the report names the architectures that fail

inc_flags=(-I "$SRC" -I "$SRC/..")
if [ -d "$SYCL_SRC" ]; then inc_flags+=(-I "$SYCL_SRC"); fi
for d in "${EXTRA_INC[@]+"${EXTRA_INC[@]}"}"; do inc_flags+=(-I "$d"); done

tu_for() {  # tu_for FILE EXT: the translation unit to compile (a header gets a one-line .EXT that includes it)
    local f=$1 ext=$2 b
    b=$(basename "$f")
    case "$b" in
        *.cu | *.cpp) (cd "$(dirname "$f")" && printf '%s/%s' "$(pwd)" "$b") ;;
        *.h | *.cuh)
            printf '// header check\n#include "%s/%s"\n' "$(cd "$(dirname "$f")" && pwd)" "$b" >"$WORK/tu/${b%.*}.hdr.$ext"
            printf '%s' "$WORK/tu/${b%.*}.hdr.$ext"
            ;;
    esac
}

cmd_for() {  # cmd_for TOOLCHAIN-ENTRY TU OUT ARCH...: prints the compile command, one argument per line
    local entry=$1 tu=$2 out=$3
    shift 3
    local name kind cc extra archs
    IFS='|' read -r name kind cc extra archs <<<"$entry"
    if [ "$kind" = sycl ]; then
        local tl
        tl=$(printf '%s,' "$@")
        tl=${tl%,}
        printf '%s\n' "$cc" -fsycl -std=c++17 "-O$OPT" -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
            -Wdouble-promotion "-DQ4_SYCL_SG=$extra" "-fsycl-targets=$tl"
        if [ "$tl" = spir64 ]; then
            printf '%s\n' -c "$tu" -o "$out"
        else  # ahead of time: DPC++ compiles the device code at the link
            printf '%s\n' -fPIC -shared -foffload-fp32-prec-div -foffload-fp32-prec-sqrt "$tu" -o "${out%.o}.so"
        fi
    elif [ "$kind" = cuda ]; then
        printf '%s\n' "$cc" -std=c++17 "-O$OPT" --fmad=false -c "$tu" -o "$out" -Werror all-warnings \
            -Xptxas --warning-as-error -Xcompiler -Wall,-Wextra,-Werror,-Wdouble-promotion
        [ -n "$extra" ] && printf '%s\n' -ccbin "$extra"
        [ "$RES_USAGE" = 1 ] && printf '%s\n' -Xptxas -v
        local a
        for a in "$@"; do printf '%s\n' -gencode "arch=compute_$a,code=sm_$a"; done
    else
        local rocm=${extra%%;*} dl=${extra#*;}
        printf '%s\n' "$cc" -x hip -std=c++17 "-O$OPT" -ffp-contract=off -c "$tu" -o "$out" -Wall -Wextra -Werror \
            -Wdouble-promotion
        [ -n "$rocm" ] && printf '%s\n' "--rocm-path=$rocm"
        [ -n "$dl" ] && printf '%s\n' "--rocm-device-lib-path=$dl"
        [ "$RES_USAGE" = 1 ] && printf '%s\n' -Rpass-analysis=kernel-resource-usage
        local a
        for a in "$@"; do printf '%s\n' "--offload-arch=$a"; done
    fi
    printf '%s\n' "${inc_flags[@]}"
    for d in "${EXTRA_DEF[@]+"${EXTRA_DEF[@]}"}"; do printf '%s\n' "$d"; done
}

n_jobs=0
add_jobs() {  # add_jobs FILE KIND...: one job for each toolchain of these kinds
    local f=$1 tu entry name kind cc extra archs id a
    shift
    for entry in "${TCS[@]}"; do
        IFS='|' read -r name kind cc extra archs <<<"$entry"
        case " $* " in *" $kind "*) ;; *) continue ;; esac
        if [ "$kind" = sycl ]; then tu=$(tu_for "$f" cpp); else tu=$(tu_for "$f" cu); fi
        [ -n "$tu" ] || continue
        id="$(basename "$f" | tr '.' '_')__$name"
        # shellcheck disable=SC2086
        cmd_for "$entry" "$tu" "$WORK/obj/$id.o" $archs >"$WORK/job/$id.args"
        printf '%s\n%s\n%s\n' "$f" "$name" "$archs" >"$WORK/job/$id.meta"
        for a in $archs; do
            cmd_for "$entry" "$tu" "$WORK/obj/$id.$a.o" "$a" >"$WORK/job/$id.$a.args"
        done
        n_jobs=$((n_jobs + 1))
    done
}
for f in "${FILES[@]+"${FILES[@]}"}"; do
    [ -f "$f" ] || { say "no such file: $f"; lint_fail=1; continue; }
    case "$(basename "$f")" in q4_gpu_emu.h) continue ;; esac  # the CPU emulation header is not a GPU file
    case "$f" in
        # Pascal sm_6x CUDA-only files (excluded from HIP/SYCL in cmake/qwen4moe.cmake)
        */q4g_p4.cu | */q4g_p4.h | */q4k_attn_p4.h | */q4k_f32_p4.h | */q4k_fitq_p4_gemm.h | \
            */q4k_head_p4.h | */q4k_i8g128_p4.h | */q4k_qsa_p4.h)
            add_jobs "$f" cuda ;;
        # headers that declare CUDA/HIP launchers (q4g_stream_t) do not compile on their own under SYCL: they reach a
        # SYCL build only through the sycl/*.cpp that include them (compiled below), or never
        */q4k_attn_fast.h | */q4k_attn_pf.h | */q4k_dec_mm.h | */q4k_gdn_fast.h | */q4k_gemvp.h | */q4k_gemvx.h | \
            */q4k_hcfast.h | */q4k_i8g128_imma.h | */q4k_i8g128_imma_check.h | */q4k_moefast.h | */q4k_pfil_amd.h)
            add_jobs "$f" cuda hip ;;
        *.h) add_jobs "$f" cuda hip sycl ;;  # headers compile under SYCL too (q4_gpu.h's SYCL half)
        *) add_jobs "$f" cuda hip ;;          # kernel files reach SYCL through the sycl/*.cpp that include them
    esac
done
for f in "${SYCL_FILES[@]+"${SYCL_FILES[@]}"}"; do
    [ -f "$f" ] || { say "no such file: $f"; lint_fail=1; continue; }
    add_jobs "$f" sycl
done

run_job() {  # run_job WORK ID: the compile, then per architecture if it failed
    local work=$1 id=$2 a args
    mapfile -t args <"$work/job/$id.args"
    local t0=$SECONDS
    if "${args[@]}" >"$work/log/$id.log" 2>&1; then
        echo "ok $((SECONDS - t0))" >"$work/job/$id.status"
        return 0
    fi
    local bad=""
    for a in $(sed -n 3p "$work/job/$id.meta"); do
        mapfile -t args <"$work/job/$id.$a.args"
        if ! "${args[@]}" >"$work/log/$id.$a.log" 2>&1; then bad="$bad $a"; fi
    done
    echo "FAIL $((SECONDS - t0))${bad:+ :$bad}" >"$work/job/$id.status"
}
export -f run_job

say "kernels: $SRC (${#FILES[@]} files), SYCL: $SYCL_SRC (${#SYCL_FILES[@]} files), $n_jobs compiles, -j$JOBS"
for entry in "${TCS[@]}"; do
    IFS='|' read -r name kind cc extra archs <<<"$entry"
    ver=$("$cc" --version 2>/dev/null | grep -m1 -oE '(release [0-9.]+|clang version [0-9.]+|Compiler [0-9.]+)' || true)
    if [ "$kind" = sycl ]; then ver="$ver, sub-group $extra"; fi
    say "  $name: $ver: $archs"
done
for n in "${tc_note[@]+"${tc_note[@]}"}"; do say "  ($n)"; done

t_start=$SECONDS
if [ "$n_jobs" -gt 0 ]; then
    find "$WORK/job" -name '*.meta' -printf '%f\n' | sed 's/\.meta$//' | sort |
        xargs -P "$JOBS" -I{} bash -c 'run_job "$0" "$1"' "$WORK" {}
fi

# ------------------------------------------------------------------------------------------------------------------
# report

fail=0
printf '\n%-34s %-8s %-6s %s\n' "file" "compiler" "result" "architectures"
for meta in "$WORK"/job/*.meta; do
    [ -e "$meta" ] || continue
    id=$(basename "$meta" .meta)
    f=$(sed -n 1p "$meta")
    name=$(sed -n 2p "$meta")
    archs=$(sed -n 3p "$meta")
    st=$(cat "$WORK/job/$id.status" 2>/dev/null || echo "FAIL ? : not run")
    res=${st%% *}
    secs=$(echo "$st" | awk '{print $2}')
    printf '%-34s %-8s %-6s %s (%ss)\n' "$(basename "$f")" "$name" "$res" "$archs" "$secs"
    if [ "$res" != ok ]; then
        fail=1
        printf '    failing: %s\n' "${st#*:}"
        for a in $archs; do
            if [ -s "$WORK/log/$id.$a.log" ] && grep -qE 'error|warning' "$WORK/log/$id.$a.log"; then
                printf '    --- %s %s:\n' "$name" "$a"
                head -n 30 "$WORK/log/$id.$a.log" | sed 's/^/    /'
                break
            fi
        done
        [ -s "$WORK/log/$id.log" ] && head -n 30 "$WORK/log/$id.log" | sed 's/^/    /'
    elif [ "$RES_USAGE" = 1 ]; then
        grep -E 'registers|spill|smem|Function properties|SGPRs|VGPRs|ScratchSize|Occupancy|LDS' \
            "$WORK/log/$id.log" | sed 's/^/    /' | head -n 60
    fi
done

echo
if [ "$lint_fail" = 1 ]; then say "lint: FAILED"; fi
if [ "$fail" = 0 ] && [ "$lint_fail" = 0 ]; then
    say "all $n_jobs compiles passed in $((SECONDS - t_start)) s"
    [ -n "$KEEP" ] && say "objects and logs in $WORK"
    exit 0
fi
say "FAILED (objects and logs: ${KEEP:-re-run with --keep DIR})"
exit 1
