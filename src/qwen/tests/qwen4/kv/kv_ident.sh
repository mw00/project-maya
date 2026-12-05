#!/bin/bash
# Flash-Next identity of the touched kernels: build the default geometry's objects in a base tree and in the kv tree, compare the SASS and the host code.
# usage: kv_ident.sh <base_src> <kv_src> <outdir>
set -u
BASE=$1; KVT=$2; OUT=$3
export PATH=/usr/local/cuda-13.1/bin:$PATH
mkdir -p "$OUT"
OBJS="kv_q8.cu qsa_decode_attn.cu qsa_prompt_attn.cu qsa_pattn.cu"
for T in base kv; do
  if [ $T = base ]; then S=$BASE; else S=$KVT; fi
  cmake -G Ninja -S "$S/engine" -B "$OUT/$T" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON \
    -DSTRATA_Q6K_EXPERTS=ON "-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual" > "$OUT/$T.cfg.log" 2>&1 || { tail -5 "$OUT/$T.cfg.log"; exit 1; }
  TG=$(cd "$OUT/$T" && ninja -t targets all | grep -E "(kv_q8|qsa_decode_attn|qsa_prompt_attn|qsa_pattn)\.cu\.o:|(prefill/kernels|conversation_snapshot|program/generate)\.(cu|cpp)\.o:" | cut -d: -f1 | tr '\n' ' ')
  echo "$T targets: $TG"
  (cd "$OUT/$T" && nice -n 10 ninja -j 12 $TG 2>&1 | tail -3)
done
for f in $(cd "$OUT/base" && ninja -t targets all | grep -E "(kv_q8|qsa_decode_attn|qsa_prompt_attn|qsa_pattn)\.cu\.o:|(prefill/kernels)\.cu\.o:" | cut -d: -f1); do
  a="$OUT/base/$f"; b="$OUT/kv/$f"
  ha=$(cuobjdump -sass "$a" 2>/dev/null | grep -v "^\s*\.headerflags\|Function :" | sha256sum | cut -c1-16)
  hb=$(cuobjdump -sass "$b" 2>/dev/null | grep -v "^\s*\.headerflags\|Function :" | sha256sum | cut -c1-16)
  na=$(cuobjdump -sass "$a" 2>/dev/null | grep -c "Function :")
  nb=$(cuobjdump -sass "$b" 2>/dev/null | grep -c "Function :")
  [ "$ha" = "$hb" ] && r=SASS-IDENTICAL || r=SASS-DIFFERS
  echo "$r $f kernels $na/$nb base $ha kv $hb"
done
for f in $(cd "$OUT/base" && ninja -t targets all | grep -E "(conversation_snapshot|program/generate)\.cpp\.o:" | cut -d: -f1); do
  ha=$(objdump -d --no-show-raw-insn "$OUT/base/$f" | sed 's/^ *[0-9a-f]*://' | sha256sum | cut -c1-16)
  hb=$(objdump -d --no-show-raw-insn "$OUT/kv/$f" | sed 's/^ *[0-9a-f]*://' | sha256sum | cut -c1-16)
  [ "$ha" = "$hb" ] && r=HOST-IDENTICAL || r=HOST-DIFFERS
  echo "$r $f base $ha kv $hb"
done
echo IDENT-DONE
