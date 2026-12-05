#!/bin/bash
# nvprep.sh MODEL_DIR [BASE_DIR] : the gate's NVIDIA side ready - Hy4-Flash Maya-XS's two GGUF parts in MODEL_DIR (a
# FAST SSD, never a hard drive; checked against the HF manifest's sums, the same files the Intel side runs), the maya-hy4
# pack made exactly as the Intel side's (text only: no picture tower, no MTP block, no drafter) into MODEL_DIR/maya-hy4,
# and the gate's two bases into BASE_DIR (default ~/rh2/base).  Run from the branch's checkout (tools/hy4/pack_gguf.py,
# this folder's seqs/).  Then nv.sh.
set -e
PY=${PY:-python3}
M=$1; B=${2:-$HOME/rh2/base}; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
[ -d "$M" ] || { echo "usage: nvprep.sh MODEL_DIR [BASE_DIR]"; exit 1; }
dev=$(df --output=source "$M" | tail -1)
[ "$(lsblk -no ROTA "$dev" | head -1 | tr -d ' ')" = 0 ] || { echo "$M is on a hard drive: not for inference"; exit 1; }
p1=$(ls "$M"/*-00001-of-00002.gguf | head -1); p2=$(ls "$M"/*-00002-of-00002.gguf | head -1)
s1=$(sha256sum "$p1" | cut -c1-8); s2=$(sha256sum "$p2" | cut -c1-8)
[ "$s1 $s2" = "18fcc522 5819578b" ] || { echo "sums $s1 $s2: not the manifest's (18fcc522 5819578b)"; exit 1; }
echo "parts ok: $p1 $p2"
$PY -I "$ROOT/tools/hy4/pack_gguf.py" --model "$M" --mmproj none --mtp none --drafter none
mkdir -p "$B"; cd "$HERE"
$PY -I mkbase.py base 2048 "$B/g6.base" readme ja changelog cpp py models
$PY -I mkbase.py base 4096 "$B/g4k.base" setup4k
echo "NVPREP_DONE: pack $M/maya-hy4, bases $B/g6.base $B/g4k.base"
