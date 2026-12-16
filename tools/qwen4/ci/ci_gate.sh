#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# The minutes policy of the qwen4moe workflows (plan 4.8, decision D1): decides whether a run of
# .github/workflows/qwen4moe-gpu-build.yml or qwen4moe-windows-build.yml builds anything. Each workflow's first job (one
# Linux minute) runs it; the build jobs run only when it says run=true.
#
#   tools/qwen4/ci/ci_gate.sh EVENT [--word WORD] [--marker MARKER] [--label LABEL]
#
#   EVENT      github.event_name: push, pull_request or workflow_dispatch
#   --word     push: build when the head commit message holds WORD as a whole word, any letter case ("milestone")
#   --marker   push: build when the head commit message contains MARKER, any letter case ("[qwen4-gpu]")
#   --label    pull_request: build when the label just added (Q4_CI_LABEL) is LABEL
#   workflow_dispatch always builds, except as below.
#
# Never builds when the head commit message holds a skip marker GitHub knows ([skip ci], [ci skip], [no ci],
# [skip actions], [actions skip]; any letter case). GitHub already drops push and pull_request runs for those; this
# applies the same rule to runs started by hand, which GitHub does not skip.
#
# The message: $Q4_CI_MESSAGE when set, else `git log -1 --format=%B` in the current directory (the workflow checks out
# the commit to build: the pull request's head, or the dispatched ref's head).
#
# Output: one line "run=true|false - reason" on stdout; under GitHub Actions also the step outputs `run` and `reason`
# and, when nothing is built, the reason in the job summary.
# Exit status: 0 when it decided (either way), 2 for a usage error or a message it cannot read.

set -uo pipefail

usage() { sed -n '8,14p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

[ $# -ge 1 ] || usage
event=$1; shift
word=''; marker=''; label=''
while [ $# -gt 0 ]; do
    case $1 in
        --word) [ $# -ge 2 ] || usage; word=$2; shift 2 ;;
        --marker) [ $# -ge 2 ] || usage; marker=$2; shift 2 ;;
        --label) [ $# -ge 2 ] || usage; label=$2; shift 2 ;;
        -h|--help) sed -n '8,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "ci_gate.sh: unknown argument: $1" >&2; usage ;;
    esac
done

if [ -n "${Q4_CI_MESSAGE+set}" ]; then
    msg=$Q4_CI_MESSAGE
elif ! msg=$(git log -1 --format=%B 2>/dev/null); then
    echo "ci_gate.sh: no Q4_CI_MESSAGE and no git commit here to read the message from" >&2
    exit 2
fi
lower=$(printf '%s' "$msg" | tr '[:upper:]' '[:lower:]')

decide() {  # run reason
    echo "run=$1 - $2"
    if [ -n "${GITHUB_OUTPUT:-}" ]; then
        { echo "run=$1"; echo "reason=$2"; } >>"$GITHUB_OUTPUT"
    fi
    if [ "$1" = false ] && [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
        echo "Nothing built: $2" >>"$GITHUB_STEP_SUMMARY"
    fi
    exit 0
}

for skip in '[skip ci]' '[ci skip]' '[no ci]' '[skip actions]' '[actions skip]'; do
    case $lower in *"$skip"*) decide false "the head commit message holds $skip" ;; esac
done

case $event in
    workflow_dispatch)
        decide true "started by hand" ;;
    push)
        if [ -n "$marker" ]; then
            m=$(printf '%s' "$marker" | tr '[:upper:]' '[:lower:]')
            case $lower in *"$m"*) decide true "the head commit message contains $marker" ;; esac
        fi
        if [ -n "$word" ] && printf '%s\n' "$msg" | grep -qiw -- "$word"; then
            decide true "the head commit message holds the word $word"
        fi
        want=${word:+\"$word\"}; want=${want:+$want${marker:+ or }}${marker}
        decide false "a push whose head commit message has no ${want:-build request}" ;;
    pull_request)
        if [ -n "$label" ] && [ "${Q4_CI_LABEL:-}" = "$label" ]; then
            decide true "the label $label was added"
        fi
        decide false "pull request event without the label${label:+ $label} just added" ;;
    *)
        decide false "event $event does not build" ;;
esac
