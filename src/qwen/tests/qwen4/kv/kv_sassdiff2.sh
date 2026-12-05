#!/bin/bash
# kv_sassdiff2.sh <identdir>: per function, op counts and first differing op of qsa_decode_attn.cu.o base vs kv, symbol hashes of the anonymous namespace removed.
set -u
O=$1
for t in a b; do
  sed -E 's/_GLOBAL__N__[0-9a-f]+_[0-9]+_qsa_decode_attn_cu_[0-9a-f]+/G/g' "$O/$t.ops" > "$O/$t.nops"
done
cut -f1 "$O/a.nops" | sort | uniq -c > "$O/a.c2"
cut -f1 "$O/b.nops" | sort | uniq -c > "$O/b.c2"
diff "$O/a.c2" "$O/b.c2" | cut -c1-220
echo "--- first differing op"
diff "$O/a.nops" "$O/b.nops" | head -16 | cut -c1-260
echo DONE2
