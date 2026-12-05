#!/bin/bash
# Interleaved speed pairs of the old and the new dot_avx2 (libraries qb = old, qbn = new, see build_quant_manual.sh), one core, from the directory holding engine/.
# usage: bash engine/tests/clean_p2/run_dot_bench.sh [pairs] [cpu] [rows: 1024 = from L3/RAM, 96 = from L2]
PAIRS=${1:-7}
CPU=${2:-3}
ROWS=${3:-1024}
OPTS="-std=c++20 -O2 -mfma -ffp-contract=off -Iengine/include -Iengine/src/quant -Iengine/tests/clean_p2"
g++ $OPTS engine/tests/clean_p2/dot_avx2_bench.cpp qb/libstrata_quant.a -o bench_old
g++ $OPTS engine/tests/clean_p2/dot_avx2_bench.cpp qbn/libstrata_quant.a -o bench_new
rm -f bench_old.txt bench_new.txt
for i in $(seq 1 $PAIRS); do
  if [ $((i % 2)) -eq 1 ]; then
    taskset -c $CPU ./bench_old 12 $ROWS >> bench_old.txt
    taskset -c $CPU ./bench_new 12 $ROWS >> bench_new.txt
  else
    taskset -c $CPU ./bench_new 12 $ROWS >> bench_new.txt
    taskset -c $CPU ./bench_old 12 $ROWS >> bench_old.txt
  fi
done
# per type: median over pairs; "pairs faster" = how often the new one-row kernel was faster than the old one in the same pair
for ty in q8_0 q4_K q5_K q6_K iq3_xxs iq4_xs; do
  grep "^$ty " bench_old.txt | awk '{print $3, $5, $7}' > o.tmp
  grep "^$ty " bench_new.txt | awk '{print $3, $5, $7}' > n.tmp
  paste o.tmp n.tmp | awk -v ty=$ty '{o[NR]=$1; op[NR]=$2; ox[NR]=$3; n[NR]=$4; np[NR]=$5; nx[NR]=$6; if ($4 <= $1) f++; if ($4 <= $2) fp++; N=NR}
    function med(a,N,  i,j,t,b){for(i=1;i<=N;i++)b[i]=a[i]; for(i=1;i<=N;i++)for(j=i+1;j<=N;j++)if(b[j]<b[i]){t=b[i];b[i]=b[j];b[j]=t}; return b[int((N+1)/2)]}
    END{printf "%-8s old_opt %.1f  new_opt %.1f  plain(old tu) %.1f  plain(new tu) %.1f  ns/row-dot ; new faster than old in %d/%d pairs, not slower than its plain kernel in %d/%d; x4 old %.1f new %.1f\n", ty, med(o,N), med(n,N), med(op,N), med(np,N), f, N, fp, N, med(ox,N), med(nx,N)}'
done
