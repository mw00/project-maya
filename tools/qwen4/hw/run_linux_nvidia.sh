#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# Hardware validation of maya-qwen4moe on a Linux PC with NVIDIA GPUs (docs/QWEN4MOE_PLAN.md, Step 9 and
# section 8), in one command: it checks that the machine is free, builds the engine and its tests for the CPU and
# for CUDA, runs the harness rows the engine has (tools/qwen4/hw_validate.py), holds a lock file per GPU while a
# GPU item runs, and leaves one folder with the report (markdown and JSON). Nothing here names a machine, a user
# or an address: every value is an option or an environment variable, and the lock directory is one of them.
#
#   tools/qwen4/hw/run_linux_nvidia.sh [options] [-- extra hw_validate.py options]
#     --repo DIR        the checkout to build (default: this repository)
#     --out DIR         where the run folder goes (default: <repo>/hw-results)
#     --label NAME      the report's label (default: linux-nvidia)
#     --rows LIST       harness rows (default: build,a,b,c,f,j,api,speed, plus d with --model)
#     --backends LIST   cpu,cuda (default: cpu,cuda)
#     --gpus LIST       the GPU indices nvidia-smi prints, in PCI bus order (default: 0,1,2)
#     --never-gpu LIST  GPU indices never to use (default: 3)
#     --lock-dir DIR    hold <DIR>/gpu<N> while a GPU item runs (default: $Q4_HW_LOCK_DIR, else ~/q4hw-locks)
#     --lock FILE       hold this lock file instead (repeatable; for the machine's own lock file, plan 9.0c)
#     --no-lock         hold no lock file (a machine where nothing else uses the GPUs)
#     --lock-held-ok    a lock file that already exists was taken by hand: run anyway
#     --max-temp C      stop the whole run when a GPU in use reaches C degrees (default: 80; off = no stop)
#     --temp-cmd CMD    read the temperatures with CMD instead of nvidia-smi
#     --hot-flag FILE   stop while FILE exists (repeatable)
#     --model PATH      the real model: a quant folder or its first .gguf (adds row d)
#     --mmproj PATH     the vision projector for row j (default: the harness's tiny one)
#     --jobs N          build parallelism (default: 8)
#     --build-root DIR  where build-q4-hw-<backend> go (default: the repository)
#     --cuda-arch LIST  CMAKE_CUDA_ARCHITECTURES (default: the compute capability of --gpus)
#     --cmake-arg ARG   an extra -D argument for the configure step (repeatable; -D values are fine)
#     --min-free-gb N   free disk to keep from the start to the end (default: 50)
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
# GPU indices are nvidia-smi's, which are PCI bus order; the harness exports CUDA_DEVICE_ORDER=PCI_BUS_ID and
# CUDA_VISIBLE_DEVICES for every GPU item. A GPU item runs only when the machine is quiet (CPU load, no other GPU
# process, no held lock) and stops at once at --max-temp.

set -uo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit 2
ROOT=$(cd -- "$HERE/../../.." && pwd) || exit 2
TOOL=hw-nvidia

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
say() { printf '[%s] %s\n' "$TOOL" "$*"; }
die() { printf '[%s] error: %s\n' "$TOOL" "$*" >&2; exit 2; }
busy() { printf '[%s] the machine is not free: %s\n' "$TOOL" "$*" >&2; exit 3; }

REPO=$ROOT
OUT=""
LABEL=linux-nvidia
ROWS=""
BACKENDS="cpu,cuda"
GPUS="0,1,2"
NEVER_GPU="3"
LOCK_DIR=${Q4_HW_LOCK_DIR:-$HOME/q4hw-locks}
LOCK_FILES=()
NO_LOCK=0
LOCK_HELD_OK=0
MAX_TEMP=80
TEMP_CMD=""
HOT_FLAGS=()
MODEL=""
MMPROJ=""
JOBS=8
BUILD_ROOT=""
CUDA_ARCH=""
CMAKE_ARGS=()
MIN_FREE=50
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
        --lock-dir) LOCK_DIR=${2:?}; shift 2 ;;
        --lock) LOCK_FILES+=("${2:?}"); shift 2 ;;
        --no-lock) NO_LOCK=1; shift ;;
        --lock-held-ok) LOCK_HELD_OK=1; shift ;;
        --max-temp) MAX_TEMP=${2:?}; shift 2 ;;
        --temp-cmd) TEMP_CMD=${2:?}; shift 2 ;;
        --hot-flag) HOT_FLAGS+=("${2:?}"); shift 2 ;;
        --model) MODEL=${2:?}; shift 2 ;;
        --mmproj) MMPROJ=${2:?}; shift 2 ;;
        --jobs) JOBS=${2:?}; shift 2 ;;
        --build-root) BUILD_ROOT=${2:?}; shift 2 ;;
        --cuda-arch) CUDA_ARCH=${2:?}; shift 2 ;;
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
# the setup: what must be on this PC before a build of about a quarter of an hour starts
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
[ ${#missing[@]} -eq 0 ] || die "not on PATH: ${missing[*]} (the harness configures with cmake and Ninja)"

if [ "$DRY_RUN" -eq 1 ]; then
    for h in "${HOT_FLAGS[@]:-}"; do
        [ -z "$h" ] || [ ! -e "$h" ] || say "warning: the hot flag $h is set; a real run would stop here"
    done
else
    for h in "${HOT_FLAGS[@]:-}"; do
        [ -z "$h" ] || [ ! -e "$h" ] || busy "the hot flag $h is set"
    done
fi

# the plan's rule: the GPUs we may use, never one of --never-gpu, and each index must exist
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
case ",$BACKENDS," in
    *,cuda,*) USE_GPU=1 ;;
    *) USE_GPU=0 ;;
esac
if [ "$USE_GPU" -eq 1 ] && [ "$DRY_RUN" -eq 0 ]; then
    command -v nvidia-smi >/dev/null 2>&1 || die "no nvidia-smi on PATH: this machine has no NVIDIA driver for cuda"
    smi=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ')
    [ -n "$smi" ] || die "nvidia-smi lists no GPU (a driver problem, or no GPU in this session)"
    for i in "${GPU_LIST[@]:-}"; do
        [ -z "$i" ] && continue
        printf '%s\n' "$smi" | grep -qx -- "$i" ||
            die "GPU index $i is not in nvidia-smi's list ($(printf '%s' "$smi" | tr '\n' ',' | sed 's/,$//')); --gpus takes those indices"
    done
fi

# the lock directory: one file per GPU index, shared with whatever else uses this machine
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
[ -n "$TEMP_CMD" ] && HARGS+=(--temp-cmd "$TEMP_CMD")
[ -n "$MAX_TEMP" ] && HARGS+=(--max-temp "$MAX_TEMP")
[ -n "$MODEL" ] && HARGS+=(--model "$MODEL")
[ -n "$MMPROJ" ] && HARGS+=(--mmproj "$MMPROJ")
[ -n "$BUILD_ROOT" ] && HARGS+=(--build-root "$BUILD_ROOT")
[ -n "$CUDA_ARCH" ] && HARGS+=(--cuda-arch "$CUDA_ARCH")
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
