#!/bin/bash
# strata-q4-lite, one tier, all formats, two at a time (one per GPU; xargs -P 2, no shell background).
# usage: kvq4_all.sh <exe> <tier> <outroot> <fmt> [<fmt> ...]
set -u
export KV_EXE=$1 KV_TIER=$2 KV_OUTR=$3
shift 3
mkdir -p "$KV_OUTR"
i=0
for f in "$@"; do echo "$f $((i % 2))"; i=$((i + 1)); done | xargs -P 2 -L 1 bash -c 'bash /data/external/niko/q4gguf/kv/kvq4_run.sh "$KV_EXE" "$KV_TIER" "$0" "$1" "$KV_OUTR/$KV_TIER-$0" > "$KV_OUTR/$KV_TIER-$0.log" 2>&1' || true
echo ALL-DONE "$KV_TIER" "$@"
