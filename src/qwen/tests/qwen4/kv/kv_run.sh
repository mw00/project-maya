#!/bin/bash
# One KV format of the UD-Q4_K_XL GGUF path on one GPU: speed/VRAM/needle/long logits (kv_bench.py), then the 36 golden probes (q4g_tf.py, step mode).
# usage: kv_run.sh <root> <python> <fmt> <gpu> <outdir> [<exe, default root/a/b/strata>]
set -u
R=$1; PY=$2; FMT=$3; GPU=$4; OUT=$5; EXE=${6:-$R/a/b/strata}
TAG=UD-Q4_K_XL
PLE=$R/gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
export CUDA_VISIBLE_DEVICES=$GPU
export STRATA_NO_ARENA_THP=1
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
mkdir -p "$OUT"
ARGS="--pack $R/a/pack-$TAG --native $R/a/trunk40-$TAG.gguf --native-dense-gguf $R/a/trunk40-$TAG.gguf --ple-gguf $PLE --expert-profile $R/a/expert-profile-40x256.bin --expert-cache auto --prefill 4096 --max-context 40960 --kv $FMT --vram-reserve-mib 512 --spec 2"
date
echo "== bench $FMT gpu $GPU"
"$PY" -I -B "$R/kv/kv_bench.py" "$R/jobs36.jsonl" "$R/kv/long32.jsonl" "$OUT/bench" --exe "$EXE" --smi-idx "$GPU" -- $ARGS
echo "BENCH-EXIT $?"
date
if [ "${SKIP_GOLDEN:-0}" != "1" ]; then
  echo "== golden36 $FMT"
  P=$("$PY" -I -B -c "print(','.join('p%02d' % i for i in range(36)))")
  "$PY" -I -B "$R/q4g_tf.py" "$R/jobs36.jsonl" "$OUT/golden" --exe "$EXE" --probes "$P" --k 256 --mode step -- $ARGS
  echo "GOLDEN-EXIT $?"
  date
fi
