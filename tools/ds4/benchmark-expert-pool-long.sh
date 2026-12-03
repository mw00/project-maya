#!/usr/bin/env bash
# Run from the workstation with the source OpenCode session.
set -euo pipefail
host=${MAYA_BENCH_SSH_HOST:-threefcata@192.168.2.116}
bench=${MAYA_SESSION_BENCH:-"$HOME/Code/AI/session_benchmark.py"}
out=${1:?Usage: benchmark-expert-pool-long.sh OUTPUT_DIR}
helpers=${MAYA_POOL_HELPERS:-1,2,3,4,5,6,7}
[[ $helpers =~ ^[1-7](,[1-7])*$ ]]
IFS=, read -ra helper_ids <<< "$helpers"
helper_count=${#helper_ids[@]}
wire=${MAYA_POOL_PREFILL_WIRE:-f32}
chunk=${MAYA_POOL_PREFILL_CHUNK:-1024}
swap=${MAYA_POOL_PREFILL_SWAP:-4}
pin=
[[ ${MAYA_POOL_PIN_OUT:-0} != 1 ]] || pin=--pin-helper-outputs
profile=
[[ ${MAYA_POOL_PROFILE:-0} != 1 ]] || profile=--profile-prefill
layout=${MAYA_POOL_PREFILL_LAYOUT:-auto}
[[ $layout == auto || $layout == chunk-major ]]
[[ $wire == f32 || $wire == f16 ]]
[[ $chunk =~ ^(512|1024|2048|2560|3072|3584|4096)$ ]]
[[ $swap =~ ^([0-9]|[1-5][0-9]|6[0-4])$ ]]
stamp=$(date +%Y%m%d-%H%M%S)-$$
name=maya-expert-pool-long-$stamp
state=/home/threefcata/code/project-maya-multi-helper/state/long-$stamp
mkdir "$out"
printf 'Results: %s\nRemote engine log: %s/engine.log\n' "$out" "$state"
remote() { ssh -o BatchMode=yes -o ServerAliveInterval=30 "$host" "$@"; }
remote 'if ss -H -ltn sport = :8090 | grep -q . || ps -C maya-ds4 -o stat= | grep -q "^[^Z]"; then echo "Maya already running" >&2; exit 1; fi'
cleanup() {
    remote "if screen -S '$name' -Q select . >/dev/null 2>&1; then screen -S '$name' -X quit; fi" || true
    remote "timeout 35 sh -c 'while ss -H -ltn sport = :8090 | grep -q . || ps -C maya-ds4 -o stat= | grep -q \"^[^Z]\"; do sleep 1; done'" || true
}
trap cleanup EXIT
remote "cd ~/code/project-maya-multi-helper && screen -L -Logfile '$state-launch.log' -dmS '$name' ../project-maya/.venv/bin/python tools/ds4/run-expert-pool.py --helpers '$helpers' --context 524288 --dspark on --host 0.0.0.0 --prefill-wire '$wire' --prefill-chunk '$chunk' --prefill-swap '$swap' --prefill-layout '$layout' $pin $profile --state '$state'"
if ! remote "timeout 360 bash -c 'until curl -fsS --max-time 2 http://127.0.0.1:8090/v1/models 2>/dev/null | grep -q 524288; do screen -S \"$name\" -Q select . >/dev/null 2>&1 || exit 1; sleep 2; done' && test \"\$(grep -Ec 'expert pool: .* assigned [1-9][0-9]* nonresident experts' '$state/engine.log')\" = '$helper_count'"; then
    remote "tail -40 '$state-launch.log' '$state/engine.log' '$state'/worker-*.log" >&2 || true
    exit 1
fi
"$bench" --host "$host" --log "$state/engine.log" --direct-generate --timeout 3600 --output "$out/expert-pool.json"
remote "grep -E 'expert pool prefill:|completed its first (prompt|swap) job|missed a prompt job|stopped answering' '$state/engine.log'" | tee "$out/helper-check.log"
if [[ -n $profile ]]; then
    remote "grep -E 'ds4 prompt (GPU time|attention GPU time|host time|stream)' '$state/engine.log'" | tee "$out/gpu-stages.log"
fi
test "$(grep -c 'completed its first prompt job' "$out/helper-check.log")" = "$helper_count"
if [[ -n ${MAYA_POOL_BASELINE:-} ]]; then
    python3 - "$MAYA_POOL_BASELINE" "$out/expert-pool.json" <<'PY'
import json
from pathlib import Path
import sys

baseline, pool = [json.loads(Path(p).read_text())["maya"] for p in sys.argv[1:]]
if baseline["reused_tokens"] or pool["reused_tokens"] or baseline["prompt_tokens"] != pool["prompt_tokens"]:
    raise SystemExit("not comparable: the two runs need equal uncached prompt lengths")
for metric in ("prefill_tok_s", "decode_tok_s"):
    old, new = baseline[metric], pool[metric]
    print(f"{metric}: {new:.2f} vs {old:.2f} ({100 * (new / old - 1):+.1f}%)")
if pool["prefill_tok_s"] < baseline["prefill_tok_s"]:
    raise SystemExit("Prefill target not met")
print("Prefill target met")
PY
fi
