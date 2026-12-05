#!/bin/bash
# jr7.sh GPU GROUP MODE PREFILL BLAS EXTRA SEQ...  - one hold of the lanes gpuN + ram (+ cpu when the CPU lane is on),
# the teacher-forced score runs of one group.  MODE tok = every position through the token path (MAYA_GLM_SCORE=0);
# bat = the context of list.txt through the prompt path (MAYA_GLM_SCORE_PREFILL=1), the tail scored token by token.
# BLAS def|0|1 = MAYA_GLM_PREFILL_BLAS; EXTRA = "-" or NAME=VALUE pairs joined by commas (LANE=1 turns the CPU lane on).
# The dump goes through a FIFO into red.py (top 64 a position): no big file is ever written.
CI=$HOME/maya-ci; R=$HOME/r26g/r7; G=$1; GRP=$2; MODE=$3; PF=$4; BLAS=$5; EXTRA=$6; shift 6
PACK=$HOME/models/GLM-5.3-Flash-Maya-GGUF/Maya-XS/pack
mkdir -p $R/out $R/work; cd $R/work
LANES="gpu$G ram"; LANE=0
case ",$EXTRA," in *,LANE=1,*) LANE=1; LANES="gpu$G ram cpu";; esac
for name in $LANES; do exec {FD}>>"$CI/locks/$name"; flock "$FD"; done
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G MAYA_GLM_NO_MTP=1 MAYA_GLM_NO_SPEC=1
[ $LANE = 0 ] && export MAYA_GLM_CPU_LANE=0
[ "$BLAS" != def ] && export MAYA_GLM_PREFILL_BLAS=$BLAS
if [ "$EXTRA" != "-" ]; then
  for kv in ${EXTRA//,/ }; do [ "$kv" != "LANE=1" ] && export "$kv"; done
fi
for p in "$@"; do
  o=$R/out/${GRP}_$p.out; t=$R/out/${GRP}_$p.t64; ff=$R/work/$GRP.$p.fifo
  read -r _ n c < <(grep "^$p " $R/seqs/list.txt)
  [ $MODE = tok ] && c=0
  rm -f $ff; mkfifo $ff
  $CI/python $R/red.py $ff $t > $R/out/${GRP}_$p.red 2>&1 &
  RP=$!
  echo "run $GRP $p start $(date +%T) mode=$MODE c=$c n=$n pf=$PF blas=$BLAS extra=$EXTRA gpu=$G" > $o
  if [ $MODE = tok ]; then
    MAYA_GLM_SCORE=$c MAYA_GLM_SCORE_DUMP=$ff timeout 3000 $CI/trees/r1190B/build/maya --glm-pack $PACK \
      --tokens-file $R/seqs/$p.ids --max-new 1 --max-context 16384 --expert-cache auto --prefill $PF \
      --kv-streaming off --kv int8 >> $o 2>&1
  else
    MAYA_GLM_SCORE=$c MAYA_GLM_SCORE_PREFILL=1 MAYA_GLM_SCORE_DUMP=$ff timeout 3000 $CI/trees/r1190B/build/maya \
      --glm-pack $PACK --tokens-file $R/seqs/$p.ids --max-new 1 --max-context 16384 --expert-cache auto \
      --prefill $PF --kv-streaming off --kv int8 >> $o 2>&1
  fi
  echo "RUN_EXIT $? $(date +%T)" >> $o
  # a run that ended before it opened the dump leaves the reducer waiting on the FIFO: open and close it once
  if kill -0 $RP 2>/dev/null; then timeout 5 bash -c ": >> $ff" 2>/dev/null; fi
  wait $RP
  rm -f $ff
  cat $R/out/${GRP}_$p.red >> $o
done
echo done > $R/out/$GRP.done
