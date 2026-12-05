#!/bin/bash
# One KV format of strata-q4-lite (.strata tier) on one GPU: the 36 golden probes, then speed + needle + long teacher-forced rows at 4K and 32K.
# usage: kvq4_run.sh <exe> <tier Compact|Ultra> <fmt> <gpu> <outdir>
set -u
EXE=$1; TIER=$2; FMT=$3; GPU=$4; OUT=$5
F=/data/external/niko/q4/files
IDS=/data/external/niko/q4kv/ids
JOBS=/data/external/niko/q4core/jobs_all.jsonl
export CUDA_VISIBLE_DEVICES=$GPU
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
mkdir -p "$OUT/golden" "$OUT/long"
C="--model $F/Qwen4-35B-A3B-$TIER.strata --ple-gguf $F/Qwen4-35B-A3B-PLE-Q4.gguf --kv $FMT"
date
echo "== golden $TIER $FMT"
"$EXE" $C --jobs "$JOBS" --out "$OUT/golden" 2>&1 | tail -4
nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader
for L in L4k L32k; do
  echo "== speed $L"
  "$EXE" $C --max-ctx 40960 --ids-file "$IDS/ids_gen_$L.txt" --gen 128 2>&1 | grep -v "^ids:" | tail -6
  echo "== needle $L"
  "$EXE" $C --max-ctx 40960 --ids-file "$IDS/ids_needle_$L.txt" --gen 24 2>&1 | grep "^ids:\|decode\|prefill" | tail -3
done
echo "== long rows"
"$EXE" $C --max-ctx 40960 --jobs "$IDS/jobs_long.jsonl" --out "$OUT/long" 2>&1 | tail -4
date
echo KVQ4-DONE "$TIER" "$FMT"
