#!/bin/bash
# The quantized formats of strata-q4-lite (build b3): Compact and Ultra, int8 fp8 k8v4 q4_0 (the fp16 references come from kv_chain.sh).
R=/data/external/niko/q4gguf
B=/data/external/niko/q4kv/b3
date
bash $R/kv/kvq4_all.sh $B/strata-q4-lite Compact /data/external/niko/q4kv/outq4 int8 fp8 k8v4 q4_0
date
bash $R/kv/kvq4_all.sh $B/strata-q4-lite Ultra /data/external/niko/q4kv/outq4 int8 fp8 k8v4 q4_0
date
echo CHAIN2-DONE
