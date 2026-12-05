#!/bin/bash
# The GPU part of the second round, one jobq job: GGUF fp8 + int8 (new binary), then strata-q4-lite Compact and Ultra with five formats each.
R=/data/external/niko/q4gguf
B=/data/external/niko/q4kv/b2
PY=/data/external/niko/refpy/venv/bin/python
date
SKIP_GOLDEN=0 bash $R/kv/kv_pair.sh $R $PY $R/kv/out4 fp8 int8 $B/gguf/strata
date
bash $R/kv/kvq4_all.sh $B/q4lite/strata-q4-lite Compact /data/external/niko/q4kv/outq4 fp16 int8 fp8 k8v4 q4_0
date
bash $R/kv/kvq4_all.sh $B/q4lite/strata-q4-lite Ultra /data/external/niko/q4kv/outq4 fp16 int8 fp8 k8v4 q4_0
date
echo CHAIN-DONE
