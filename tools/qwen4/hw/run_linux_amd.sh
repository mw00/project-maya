#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# Hardware validation of maya-qwen4moe on a Linux PC with an AMD GPU through ROCm (docs/QWEN4MOE_PLAN.md, Step 9
# and section 8), in one command: it checks that the machine is free, builds the engine and its tests for the CPU
# and for HIP, runs the harness rows the engine has (tools/qwen4/hw_validate.py), holds a lock file while a GPU
# item runs, and leaves one folder with the report (markdown and JSON). Nothing here names a machine, a user or an
# address: every value is an option or an environment variable.
#
# A service of the owner's may hold port 8080 on this machine and much of the unified memory with it. This script
# never stops, restarts or reconfigures it: when the port is in use it refuses to start, unless --server-in-use-ok
# says the service is meant to stay up during the run (the same flag leaves it alone, it does not touch it).
#
#   tools/qwen4/hw/run_linux_amd.sh [options] [-- extra hw_validate.py options]
#     --repo DIR        the checkout to build (default: this repository)
#     --out DIR         where the run folder goes (default: <repo>/hw-results)
#     --label NAME      the report's label (default: linux-amd)
#     --rows LIST       harness rows (default: build,a,b,c,f,j,api,speed, plus d with --model)
#     --backends LIST   cpu,hip (default: cpu,hip)
#     --gpus LIST       the GPU indices rocminfo prints (default: 0)
#     --never-gpu LIST  GPU indices never to use (default: none)
#     --hip-arch ARCH   CMAKE_HIP_ARCHITECTURES (default: the gfx target rocminfo shows)
#     --lock-dir DIR    hold <DIR>/gpu<N> while a GPU item runs (default: $Q4_HW_LOCK_DIR, else ~/q4hw-locks)
#     --lock FILE       hold this lock file instead (repeatable; for the machine's own lock file, plan 9.0c)
#     --no-lock         hold no lock file
#     --lock-held-ok    a lock file that already exists was taken by hand: run anyway
#     --max-temp C      stop the whole run when a GPU in use reaches C degrees (default: off; sysfs hwmon reads it)
#     --temp-cmd CMD    read the temperatures with CMD
#     --hot-flag FILE   stop while FILE exists (repeatable)
#     --server-port N   the owner's service port to check before a GPU run (default: 8080; 0 = no check)
#     --server-in-use-ok  the service may stay up: run anyway, and never touch it
#     --model PATH      the real model: a quant folder or its first .gguf (adds row d)
#     --mmproj PATH     the vision projector for row j (default: the harness's tiny one)
#     --jobs N          build parallelism (default: 8)
#     --build-root DIR  where build-q4-hw-<backend> go (default: the repository)
#     --cmake-arg ARG   an extra -D argument for the configure step (repeatable; -D values are fine)
#     --min-free-gb N   free disk to keep from the start to the end (default: 10)
#     --python EXE      the interpreter for the harness (default: $Q4_PYTHON, else python3)
#     --clean-builds    delete the build-q4-hw-* folders this run made, at the end
#     --dry-run         print the plan, build nothing, run nothing
#     --run DIR         continue in this run folder (an earlier run's folder)
#     --resume          keep the items that passed on this commit; the newest folder of this label when --run is
#                       not given, a new one otherwise
#     -h, --help        this text
#     --                everything after it goes to tools/qwen4/hw_validate.py unchanged
#
# The run folder is <out>/<label>-<UTC stamp>/: report.md and report.json at its top, a subfolder run/ with the
# harness's per-item results and logs, and harness.log with everything that was printed.
#
# Exit status: 0 every item passed or is not available on this engine; 1 an item failed or the run stopped
# (temperature, hot flag, disk); 2 a setup or usage error; 3 the machine was not free to use.
#
# The iGPU shares the system memory, so the unified-memory size is MemAvailable: with the owner's service holding
# most of it, only the CPU rows are worth a run. Check the free memory the harness prints in --dry-run first.

set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 2
ROOT=$(cd -- "$HERE/../../.." && pwd) || exit 2
TOOL=hw-amd

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
say() { printf '[%s] %s\n' "$TOOL" "$*"; }
die() { printf '[%s] error: %s\n' "$TOOL" "$*" >&2; exit 2; }
busy() { printf '[%s] the machine is not free: %s\n' "$TOOL" "$*" >&2; exit 3; }

REPO=$ROOT
OUT=""
LABEL=linux-amd
ROWS=""
BACKENDS="cpu,hip"
GPUS="0"
NEVER_GPU=""
HIP_ARCH=""
LOCK_DIR=${Q4_HW_LOCK_DIR:-$HOME/q4hw-locks}
LOCK_FILES=()
NO_LOCK=0
LOCK_HELD_OK=0
MAX_TEMP=""
TEMP_CMD=""
HOT_FLAGS=()
SERVER_PORT=8080
SERVER_OK=0
MODEL=""
MMPROJ=""
JOBS=8
BUILD_ROOT=""
CMAKE_ARGS=()
MIN_FREE=10
PY=${Q4_PYTHON:-python3}
CLEAN_BUILDS=0
DRY_RUN=0
RESUME=0
RUN_DIR=""
EXTRA=()

while [ $# -gt 0 ]; do
    case "$1" in
        --repo) REPO=${2:?}; shift 2 ;;
        --out) OUT=${2:?}; shift 2 ;;
        --label) LABEL=${2:?}; shift 2 ;;
        --rows) ROWS=${2:?}; shift 2 ;;
        --backends) BACKENDS=${2:?}; shift 2 ;;
        --gpus) GPUS=${2:?}; shift 2 ;;
        --never-gpu) NEVER_GPU=${2-}; shift 2 ;;
        --hip-arch) HIP_ARCH=${2:?}; shift 2 ;;
        --lock-dir) LOCK_DIR=${2:?}; shift 2 ;;
        --lock) LOCK_FILES+=("${2:?}"); shift 2 ;;
        --no-lock) NO_LOCK=1; shift ;;
        --lock-held-ok) LOCK_HELD_OK=1; shift ;;
        --max-temp) MAX_TEMP=${2:?}; shift 2 ;;
        --temp-cmd) TEMP_CMD=${2:?}; shift 2 ;;
        --hot-flag) HOT_FLAGS+=("${2:?}"); shift 2 ;;
        --server-port) SERVER_PORT=${2:?}; shift 2 ;;
        --server-in-use-ok) SERVER_OK=1; shift ;;
        --model) MODEL=${2:?}; shift 2 ;;
        --mmproj) MMPROJ=${2:?}; shift 2 ;;
        --jobs) JOBS=${2:?}; shift 2 ;;
        --build-root) BUILD_ROOT=${2:?}; shift 2 ;;
        --cmake-arg) CMAKE_ARGS+=("${2:?}"); shift 2 ;;
        --min-free-gb) MIN_FREE=${2:?}; shift 2 ;;
        --python) PY=${2:?}; shift 2 ;;
        --clean-builds) CLEAN_BUILDS=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --run) RUN_DIR=${2:?}; shift 2 ;;
        --resume) RESUME=1; shift ;;
        -h | --help) usage; exit 0 ;;
        --) shift; EXTRA=("$@"); break ;;
        -*) echo "$TOOL: unknown option $1 (see --help)" >&2; exit 2 ;;
        *) echo "$TOOL: unexpected argument $1 (see --help)" >&2; exit 2 ;;
    esac
done

case "$MAX_TEMP" in off | none | no | "") MAX_TEMP="" ;; esac

# -------------------------------------------------------------------------------------------------------------------
# the setup
# -------------------------------------------------------------------------------------------------------------------
REPO=$(cd -- "$REPO" 2>/dev/null && pwd) || die "no such checkout: $REPO"
HARNESS=$REPO/tools/qwen4/hw_validate.py
[ -f "$HARNESS" ] || die "no harness at $HARNESS (is --repo the qwen4moe checkout?)"
[ -f "$REPO/tests/qwen4moe/CMakeLists.txt" ] || die "no tests/qwen4moe/CMakeLists.txt in $REPO"
[ -n "$OUT" ] || OUT=$REPO/hw-results

command -v "$PY" >/dev/null 2>&1 || die "no interpreter: $PY (--python EXE, or Q4_PYTHON)"
missing=()
for t in cmake ctest; do
    command -v "$t" >/dev/null 2>&1 || missing+=("$t")
done
if ! command -v ninja >/dev/null 2>&1 &&
    ! "$PY" -c 'import shutil, sys; sys.exit(0 if shutil.which("ninja") else 1)' >/dev/null 2>&1; then
    missing+=("ninja")
fi
# the HIP rows need ROCm, the CPU rows do not
case ",$BACKENDS," in
    *,hip,*) USE_GPU=1 ;;
    *) USE_GPU=0 ;;
esac
if [ "$USE_GPU" -eq 1 ] && [ "$DRY_RUN" -eq 0 ]; then
    if ! command -v hipcc >/dev/null 2>&1 && ! command -v hipconfig >/dev/null 2>&1; then
        missing+=("hipcc")
    fi
fi
[ ${#missing[@]} -eq 0 ] || die "not on PATH: ${missing[*]} (cmake and Ninja build the trees; hipcc builds the HIP backend)"

for h in "${HOT_FLAGS[@]:-}"; do
    [ -z "$h" ] || [ ! -e "$h" ] || {
        if [ "$DRY_RUN" -eq 1 ]; then
            say "warning: the hot flag $h is set; a real run would stop here"
        else
            busy "the hot flag $h is set"
        fi
    }
done

IFS=, read -r -a GPU_LIST <<< "$GPUS"
IFS=, read -r -a NEVER_LIST <<< "$NEVER_GPU"
for i in "${GPU_LIST[@]:-}"; do
    [ -n "$i" ] || continue
    for n in "${NEVER_LIST[@]:-}"; do
        if [ -n "$n" ] && [ "$i" = "$n" ]; then
            die "--gpus $GPUS names GPU $i, which --never-gpu forbids"
        fi
    done
done

# the owner's service: it is never touched, and a run next to it needs the flag
port_held() {
    local p=$1
    if command -v ss >/dev/null 2>&1; then
        ss -ltn "sport = :$p" 2>/dev/null | awk 'NR > 1 { found = 1 } END { exit !found }'
    elif command -v lsof >/dev/null 2>&1; then
        lsof -nP -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1
    else
        timeout 2 bash -c "exec 3<>/dev/tcp/127.0.0.1/$p" 2>/dev/null
    fi
}
if [ "$USE_GPU" -eq 1 ] && [ "$SERVER_PORT" != "0" ] && port_held "$SERVER_PORT" && [ "$SERVER_OK" -eq 0 ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
        say "warning: a service is listening on port $SERVER_PORT; a real run would stop here (or need \
--server-in-use-ok)"
    else
        busy "a service is listening on port $SERVER_PORT (it holds unified memory too); stop it by PID yourself if that \
is allowed, or pass --server-in-use-ok to leave it running during the run (this script never touches it)"
    fi
fi
if [ "$USE_GPU" -eq 1 ] && [ "$SERVER_PORT" != "0" ] && port_held "$SERVER_PORT"; then
    say "port $SERVER_PORT is in use: the service stays up and is not touched; the GPU rows may find little memory"
fi

avail_gb=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo 2>/dev/null)
say "MemAvailable ${avail_gb:-?} GB (the iGPU shares it)"

# ROCm often keeps its CMake package where CMake does not look (a versioned core-N.N folder): give it to
# configure when the run did not already name one, so the HIP build does not fail at find_package(hip)
have_rocm_arg=0
for a in "${CMAKE_ARGS[@]:-}"; do
    case "$a" in *CMAKE_PREFIX_PATH* | *hip_DIR*) have_rocm_arg=1 ;; esac
done
rocm_cmake() {
    local p=""
    if [ -n "${HIP_PATH:-}" ]; then
        p=$HIP_PATH
    elif [ -n "${ROCM_PATH:-}" ]; then
        p=$ROCM_PATH
    elif command -v hipconfig >/dev/null 2>&1; then
        p=$(hipconfig 2>/dev/null | sed -n 's/^HIP_PATH[[:space:]]*:[[:space:]]*//p' | head -1)
    fi
    for d in "$p/lib/cmake" "$p/lib64/cmake" /opt/rocm/lib/cmake /opt/rocm/lib64/cmake /opt/rocm/core-*/lib/cmake; do
        [ -n "$d" ] && [ -f "$d/hip/hip-config.cmake" ] && { printf '%s\n' "$d"; return 0; }
    done
    return 1
}
if [ "$USE_GPU" -eq 1 ] && [ "$have_rocm_arg" -eq 0 ]; then
    if rdir=$(rocm_cmake); then
        say "ROCm CMake package: $rdir"
        CMAKE_ARGS+=("-DCMAKE_PREFIX_PATH=$rdir")
    fi
fi

# the lock directory
LOCK_ARGS=()
if [ "$NO_LOCK" -eq 0 ] && [ "$USE_GPU" -eq 1 ]; then
    if [ ${#LOCK_FILES[@]} -gt 0 ]; then
        for f in "${LOCK_FILES[@]}"; do
            d=$(dirname -- "$f")
            mkdir -p -- "$d" || die "cannot create the lock directory $d"
            [ -w "$d" ] || die "the lock directory $d is not writable"
            LOCK_ARGS+=(--lock "$f")
        done
    else
        mkdir -p -- "$LOCK_DIR" || die "cannot create the lock directory $LOCK_DIR"
        [ -w "$LOCK_DIR" ] || die "the lock directory $LOCK_DIR is not writable"
        for i in "${GPU_LIST[@]:-}"; do
            [ -z "$i" ] || LOCK_ARGS+=(--lock "$LOCK_DIR/gpu$i")
        done
    fi
fi
LOCK_TEXT=""
if [ ${#LOCK_ARGS[@]} -gt 0 ]; then
    for a in "${LOCK_ARGS[@]}"; do [ "$a" = "--lock" ] || LOCK_TEXT+=" $a"; done
    LOCK_TEXT=${LOCK_TEXT# }
fi
[ -n "$LOCK_TEXT" ] || LOCK_TEXT="none"

[ -n "$ROWS" ] || ROWS="build,a,b,c,f,j,api,speed"
if [ -n "$MODEL" ]; then
    case ",$ROWS," in
        *,d,*) ;;
        *) ROWS="$ROWS,d" ;;
    esac
    [ -e "$MODEL" ] || die "no such model: $MODEL"
fi

mkdir -p -- "$OUT" || die "cannot create $OUT"
free_gb=$(df -Pk -- "$OUT" | awk 'NR == 2 { printf "%d", $4 / 1048576 }')
[ -n "$free_gb" ] || die "cannot read the free space at $OUT"
# a GPU build and its results need the full rule's figure; the CPU rows alone need about 5 GB
if [ "$USE_GPU" -eq 1 ]; then NEED=$MIN_FREE; else NEED=5; fi
if [ "$free_gb" -lt "$NEED" ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
        say "warning: only ${free_gb} GB free at $OUT; a real run would stop here (${NEED} GB is the figure)"
    else
        die "only ${free_gb} GB free at $OUT; ${NEED} GB is the figure here (--min-free-gb $MIN_FREE)"
    fi
fi

# the run folder: a new one, or the one an earlier attempt of this label used when --resume says to go on
if [ -z "$RUN_DIR" ] && [ "$RESUME" -eq 1 ]; then
    RUN_DIR=$(ls -1d -- "$OUT/$LABEL"-* 2>/dev/null | sort | tail -1)
fi
if [ -n "$RUN_DIR" ]; then
    RUN=$RUN_DIR
    [ -d "$RUN" ] || die "no such run folder: $RUN"
    say "continuing in $RUN"
else
    STAMP=$(date -u +%Y%m%dT%H%M%SZ)
    RUN=$OUT/$LABEL-$STAMP
fi
mkdir -p -- "$RUN" || die "cannot create the run folder $RUN"
LOG=$RUN/harness.log
: >> "$LOG"

HARGS=(--repo "$REPO" --label "$LABEL" --backends "$BACKENDS" --rows "$ROWS" --out "$RUN/run"
       --jobs "$JOBS" --min-free-gb "$NEED" --gpus "$GPUS")
[ -n "$NEVER_GPU" ] && HARGS+=(--never-gpu "$NEVER_GPU")
[ -n "$HIP_ARCH" ] && HARGS+=(--hip-arch "$HIP_ARCH")
[ -n "$TEMP_CMD" ] && HARGS+=(--temp-cmd "$TEMP_CMD")
[ -n "$MAX_TEMP" ] && HARGS+=(--max-temp "$MAX_TEMP")
[ -n "$MODEL" ] && HARGS+=(--model "$MODEL")
[ -n "$MMPROJ" ] && HARGS+=(--mmproj "$MMPROJ")
[ -n "$BUILD_ROOT" ] && HARGS+=(--build-root "$BUILD_ROOT")
for a in "${CMAKE_ARGS[@]:-}"; do [ -z "$a" ] || HARGS+=("--cmake-arg=$a"); done
for h in "${HOT_FLAGS[@]:-}"; do [ -z "$h" ] || HARGS+=(--hot-flag "$h"); done
[ ${#LOCK_ARGS[@]} -eq 0 ] || HARGS+=("${LOCK_ARGS[@]}")
[ "$LOCK_HELD_OK" -eq 1 ] && HARGS+=(--lock-held-ok)
[ "$RESUME" -eq 1 ] && HARGS+=(--resume)
[ "$DRY_RUN" -eq 1 ] && HARGS+=(--dry-run)
for a in "${EXTRA[@]:-}"; do [ -z "$a" ] || HARGS+=("$a"); done

say "commit $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo 'unknown (no git)'); backends $BACKENDS; rows $ROWS"
say "GPUs $GPUS (never ${NEVER_GPU:-none}); locks $LOCK_TEXT; temperature stop ${MAX_TEMP:-off} C; ${free_gb} GB free"
say "run folder $RUN"

"$PY" "$HARNESS" "${HARGS[@]}" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}

if [ "$DRY_RUN" -eq 1 ]; then
    say "dry run: nothing was built or run (the plan is in $LOG)"
    exit "$rc"
fi

[ -f "$RUN/run/report.md" ] || { say "no report at $RUN/run/report.md (harness exit $rc)"; exit "$rc"; }
if "$PY" "$HERE/collect.py" "$RUN" >>"$LOG" 2>&1; then
    say "report: $RUN/report.md and $RUN/report.json"
    say "$(grep -m1 '^- result: ' "$RUN/report.md" | sed 's/^- result: //')"
else
    say "the runs are in $RUN/run/ (the combined report failed; see $LOG)"
fi

if [ "$CLEAN_BUILDS" -eq 1 ]; then
    broot=${BUILD_ROOT:-$REPO}
    for b in ${BACKENDS//,/ }; do
        if [ -d "$broot/build-q4-hw-$b" ]; then
            rm -rf -- "$broot/build-q4-hw-$b" && say "deleted $broot/build-q4-hw-$b"
        fi
    done
fi

exit "$rc"
