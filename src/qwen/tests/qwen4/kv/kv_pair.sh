#!/bin/bash
# Two formats at the same time, one per GPU of the box (xargs -P 2, no shell background): kv_pair.sh <root> <python> <outroot> <fmtA> <fmtB> [<exe>]
set -u
export KV_R=$1 KV_PY=$2 KV_OUTR=$3
A=$4; B=$5
export KV_EXE=${6:-$1/a/b/strata}
mkdir -p "$KV_OUTR"
printf '%s 0\n%s 1\n' "$A" "$B" | xargs -P 2 -L 1 bash -c 'bash "$KV_R/kv/kv_run.sh" "$KV_R" "$KV_PY" "$0" "$1" "$KV_OUTR/$0" "$KV_EXE" > "$KV_OUTR/$0.log" 2>&1' || true
echo PAIR-DONE "$A" "$B"
