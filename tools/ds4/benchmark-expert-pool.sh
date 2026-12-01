#!/usr/bin/env bash
# Run on the workstation that owns the OpenCode session. Needs SSH to 116.
set -euo pipefail

host=${MAYA_BENCH_SSH_HOST:-threefcata@192.168.2.116}
bench=${MAYA_SESSION_BENCH:-"$HOME/Code/AI/session_benchmark.py"}
output=${1:?Usage: benchmark-expert-pool.sh OUTPUT_DIR [HELPERS_FOR_BENCHMARK]}
helpers=${2:-1,2,3,4,5,6,7}
[[ $helpers =~ ^[1-7](,[1-7])*$ ]]
wire=${MAYA_POOL_PREFILL_WIRE:-f32}
[[ $wire == f32 || $wire == f16 ]]
mkdir "$output"
stamp=$(date +%Y%m%d-%H%M%S)-$$
screen_name=maya-expert-pool-test-$stamp
state=/home/threefcata/code/project-maya-multi-helper/state/$stamp
old_log=/home/threefcata/code/project-maya/maya-deepseek-hip-t10/state/front/engine.log
baseline_started=0

remote() { ssh -o BatchMode=yes -o ServerAliveInterval=30 "$host" "$@"; }
stop_pool() {
    remote "if screen -S '$screen_name' -Q select . >/dev/null 2>&1; then screen -S '$screen_name' -X quit; fi"
    remote "timeout 35 sh -c 'while ss -H -ltn sport = :8090 | grep -q . || pgrep -f \"^/home/threefcata/code/project-maya-multi-helper/build-(hip|cuda)/maya-ds4 \" >/dev/null; do sleep 1; done'"
}
cleanup() {
    stop_pool || true
    if (( baseline_started )); then
        remote '~/code/ds-hip-t10-screen stop' || true
    fi
}

# Never stop or compete with a server the caller has already started.
remote 'if ss -H -ltn sport = :8090 | grep -q . || pgrep -x maya-ds4 >/dev/null; then echo "Maya already running; stop it before benchmarking" >&2; exit 1; fi'
trap cleanup EXIT

start_pool() {
    local selection=$1 context=$2 dspark=$3 label=$4
    remote "cd ~/code/project-maya-multi-helper && mkdir -p '$state' && screen -L -Logfile '$state/$label-launch.log' -dmS '$screen_name' ../project-maya/.venv/bin/python tools/ds4/run-expert-pool.py --helpers '$selection' --context '$context' --dspark '$dspark' --host 0.0.0.0 --prefill-wire '$wire' --state '$state/$label'"
}
wait_ready() {
    local log=$1 pattern=$2 session=$3
    remote "timeout 360 bash -c 'until curl -fsS --max-time 2 http://127.0.0.1:8090/v1/models 2>/dev/null | grep -q 524288; do screen -S \"$session\" -Q select . >/dev/null 2>&1 || exit 1; sleep 2; done' && grep -Eq '$pattern' '$log'"
}

for entry in one:1 two:1,6; do
    label=${entry%%:*}
    selection=${entry#*:}
    count=1
    [[ $label != two ]] || count=2
    start_pool "$selection" 32768 none "$label"
    if ! remote "cd ~/code/project-maya-multi-helper && python3 tools/ds4/check-expert-pool.py '$state/$label' --expect-workers '$count' --expect-prefill" | tee "$output/$label-smoke.json"; then
        remote "tail -40 '$state/$label-launch.log' '$state/$label/engine.log' '$state/$label'/worker-*.log" >&2 || true
        exit 1
    fi
    stop_pool
done

if [[ ${MAYA_POOL_SMOKE_ONLY:-0} == 1 ]]; then
    exit 0
fi

remote '~/code/ds-hip-t10-screen start'
baseline_started=1
wait_ready "$old_log" 'pool: layers 0-6 here, 7-39' maya-ds-hip-t10
"$bench" --host "$host" --log "$old_log" --output "$output/hip-split.json"
remote '~/code/ds-hip-t10-screen stop && timeout 35 sh -c "while ! flock -n ~/code/project-maya/maya-deepseek-hip-t10/state/run.lock true; do sleep 1; done"'
baseline_started=0

start_pool "$helpers" 524288 on benchmark
pool_log=$state/benchmark/engine.log
wait_ready "$pool_log" 'expert pool: .* assigned [1-9][0-9]* nonresident experts' "$screen_name"
"$bench" --host "$host" --log "$pool_log" --direct-generate --timeout 3600 --output "$output/expert-pool.json"
