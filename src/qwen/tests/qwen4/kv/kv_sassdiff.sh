#!/bin/bash
# Which functions of qsa_decode_attn.cu.o differ between the base and the kv build (after kv_ident.sh): kv_sassdiff.sh <identdir>
set -u
O=$1
export PATH=/usr/local/cuda-13.1/bin:$PATH
f=CMakeFiles/strata_kernels.dir/src/kernels/cuda/qsa_decode_attn.cu.o
cuobjdump -sass "$O/base/$f" > "$O/a.sass"
cuobjdump -sass "$O/kv/$f" > "$O/b.sass"
# strip the instruction encodings and offsets, keep the mnemonics, and compare per function
for t in a b; do
  awk '/Function :/ {fn=$3; next} /^\s+\/\*[0-9a-f]{4}\*\// {sub(/\/\* 0x[0-9a-f]+ \*\//, ""); sub(/^\s*\/\*[0-9a-f]+\*\/\s*/, ""); print fn "\t" $0}' "$O/$t.sass" > "$O/$t.ops"
done
cut -f1 "$O/a.ops" | sort | uniq -c | sort -rn | head -50 > "$O/a.cnt"
cut -f1 "$O/b.ops" | sort | uniq -c | sort -rn | head -50 > "$O/b.cnt"
diff "$O/a.cnt" "$O/b.cnt" | head -20
echo "--- first differing ops"
diff "$O/a.ops" "$O/b.ops" | head -30
echo SASSDIFF-DONE
