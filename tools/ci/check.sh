#!/bin/bash
# tools/ci/check.sh - the shared T1 quick check of a test box (see tools/ci/README.md).
#
#   check.sh --tree DIR --config FILE.json --gpus 0[,1,2] [--env K=V]... [--arg "--name value"]... [--drop --name]...
#            [--ctx 16384] [--label TEXT] [--lock NAME]... [--target NAME]... [--no-build] [--build-only]
#            [--timeout SECONDS] [--keep-learned]
#
# 1. builds the config's engine in DIR/build with ninja (only what changed; one build a tree at a time),
# 2. takes each GPU's lane: flock on $MAYA_CI/locks/gpuN (waits its turn; the kernel frees it when this script ends,
#    however it ends) - and any --lock NAME the same way (e.g. --lock ram for a model that fills the RAM),
# 3. runs tools/ci/t1.py: the model loaded once at a small context, 3 fixed greedy requests, the token ids' hash and
#    the engine's own speed figures, one line appended to $MAYA_CI/results.tsv.
# Never a publishable speed: that is ./maya.sh --bench.
set -u
CI=${MAYA_CI:-$HOME/maya-ci}
HERE=$(cd "$(dirname "$0")" && pwd)
TREE="" CFG="" GPUS="" CTX=16384 LABEL="" BUILD=1 RUN=1 TMO=2400
T1ARGS=() LOCKS=() TARGETS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --tree) TREE=$2; shift 2;;
    --config) CFG=$2; shift 2;;
    --gpus) GPUS=$2; shift 2;;
    --ctx) CTX=$2; shift 2;;
    --label) LABEL=$2; shift 2;;
    --env|--arg|--drop) T1ARGS+=("$1=$2"); shift 2;;   # (one word: a value that begins with -- is no option)
    --keep-learned) T1ARGS+=("$1"); shift;;
    --lock) LOCKS+=("$2"); shift 2;;
    --target) TARGETS+=("$2"); shift 2;;
    --timeout) TMO=$2; shift 2;;
    --no-build) BUILD=0; shift;;
    --build-only) RUN=0; shift;;
    -h|--help) sed -n 2,14p "$0"; exit 0;;
    *) echo "check.sh: unknown option $1" >&2; exit 64;;
  esac
done
[ -n "$TREE" ] || { echo "check.sh: --tree is needed" >&2; exit 64; }
TREE=$(cd "$TREE" && pwd) || exit 64
if [ $RUN = 1 ]; then
  [ -f "$CFG" ] && [ -n "$GPUS" ] || { echo "check.sh: --config FILE and --gpus LIST are needed" >&2; exit 64; }
fi
mkdir -p "$CI/locks" "$CI/logs"
PY=${MAYA_CI_PYTHON:-python3}
[ -z "${MAYA_CI_PYTHON:-}" ] && [ -x "$CI/python" ] && PY=$CI/python   # (a venv with the server's packages)
say() { echo "[check $(date +%H:%M:%S)] $*"; }

# ---- 1. the build (incremental; a lock a tree, so two lanes of one tree never compile at once)
if [ $BUILD = 1 ]; then
  if [ ${#TARGETS[@]} = 0 ] && [ -f "$CFG" ]; then
    TARGETS=("$($PY -c 'import json,sys,os; print(os.path.basename(json.load(open(sys.argv[1]))["exe"]))' "$CFG")")
  fi
  exec {BFD}>>"$CI/locks/build-$(echo "$TREE" | md5sum | cut -c1-10)"
  flock "$BFD"
  if [ ! -f "$TREE/build/build.ninja" ]; then
    # (the box's own cmake options, a line: $MAYA_CI/cmake.args - the CUDA architecture, llama.cpp's source ...)
    say "configuring $TREE/build"
    # shellcheck disable=SC2046
    cmake -S "$TREE" -B "$TREE/build" -G Ninja -DCMAKE_BUILD_TYPE=Release $(cat "$CI/cmake.args" 2>/dev/null) \
      > "$TREE/build-ci-configure.log" 2>&1 || { say "CONFIGURE FAILED ($TREE/build-ci-configure.log)"; exit 3; }
  fi
  t=$(date +%s)
  if ! ninja -C "$TREE/build" "${TARGETS[@]}" > "$TREE/build-ci.log" 2>&1; then
    say "BUILD FAILED ($TREE/build-ci.log):"; grep -E "error|FAILED" "$TREE/build-ci.log" | head -20; exit 3
  fi
  say "built ${TARGETS[*]:-all} in $(( $(date +%s) - t )) s"
  flock -u "$BFD"
fi
[ $RUN = 1 ] || exit 0

# ---- 2. the lanes (always in the same order, so two runs can never wait on each other)
for name in $(echo "$GPUS" | tr ',' '\n' | sort -n | sed 's/^/gpu/') $(printf '%s\n' "${LOCKS[@]:-}" | sort); do
  [ -n "$name" ] || continue
  exec {FD}>>"$CI/locks/$name"
  flock -n "$FD" || { say "waiting for the lane $name"; flock "$FD"; }
done

# ---- 3. the check
timeout "$TMO" "$PY" "$HERE/t1.py" --tree "$TREE" --config "$CFG" --gpus "$GPUS" --ctx "$CTX" \
  --label "${LABEL:-$(basename "$CFG" .json)}" --results "$CI/results.tsv" --logs "$CI/logs" "${T1ARGS[@]}"
rc=$?
[ $rc = 124 ] && say "TIMEOUT after $TMO s (engine killed)"
exit $rc
