#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# The morning release check of maya-qwen4moe, on this PC (Windows runs run.ps1, the same checks in the same order):
# the engine on a quant in MODEL_DIR, the three answers every release gives (chat, code, a tool call) through the
# server's OpenAI API, and the speed standard of maya.py --bench.
#
#   tools/qwen4/smoke/run.sh MODEL_DIR BACKEND [options] [-- more engine arguments]
#
#   MODEL_DIR  the model folder (unsloth's layout: the quant's parts, engram/ for the n-gram table, MTP/ for the
#              drafter, mmproj-*.gguf for the vision projector) or one of its GGUFs
#   BACKEND    cpu | cuda | hip | sycl - the backend the engine was built for
#
#   --build DIR          the build folder (default: build-q4-<BACKEND>, then build-q4)
#   --engine FILE        the engine binary (default: maya-qwen4moe in the build folder)
#   --mmproj FILE        the vision projector (default: beside the model, mmproj-*.gguf)
#   --ple FILE           the n-gram table (default: engram/*.gguf_file in the model folder; without one the quant's
#                        own last part is the table)
#   --mtp FILE           the drafter (default: MTP/*.gguf in the model folder); passed only when the engine's --help
#                        lists --mtp - this engine drafts from the MTP block inside the model file, so today it is not
#   --vram-cap MIB       MAYA_Q4_GPU_VRAM_MIB: the device memory the engine may take (forces the rest to RAM)
#   --drive [PCT]        MAYA_Q4_GPU_EXPERTS_RAM=PCT: at most PCT percent of the experts in RAM, the rest read from
#                        the mapped file on the drive (no value: 0 - every expert above VRAM on the drive)
#   --devices 0,1        CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES: the GPUs the engine uses
#   --port N             the server's port (default 18096)
#   --ctx N              --max-context (default 16384: the bench's 2K and 8K prompts both fit)
#   --kv f16|q8          the KV cache's format (default f16)
#   --drafting X         --drafting (default auto: what this PC measured)
#   --bench-wait MIN     minutes to wait for a quiet machine before the bench (default 10)
#   --no-bench           the answers only (the summary line then has no speed figures)
#   --work DIR           the run folder (default: a new one under the system's temp folder)
#   --keep               keep the run folder (a failed run always keeps it)
#   --verbose            the whole log on the terminal too
#
# ONE line goes to stdout (platform, backend, devices, quant, where the experts live, prompt and decode tokens/s,
# drafting acceptance, PASS/FAIL); the run's log, the config, the server's log and the bench's log stay in the run
# folder. Exit status: 0 PASS, 1 FAIL, 2 a usage error.
#
# Python: $Q4_PYTHON, else the checkout's .venv, else ~/q4venv, else python3 (3.10 or newer).

set -uo pipefail

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
case "${1:-}" in -h | --help) usage; exit 0 ;; esac
if [ $# -lt 2 ]; then
    echo "usage: tools/qwen4/smoke/run.sh MODEL_DIR BACKEND [options] [-- more engine arguments]   (--help for more)" >&2
    exit 2
fi

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
PY=""
for c in "${Q4_PYTHON:-}" "$ROOT/.venv/bin/python" "$HOME/q4venv/bin/python" python3 python; do
    [ -n "$c" ] || continue
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PY=$c
        break
    fi
done
if [ -z "$PY" ]; then
    echo "run.sh: no Python 3.10 or newer found (set Q4_PYTHON, or make ~/q4venv)" >&2
    exit 2
fi

exec "$PY" "$ROOT/tools/qwen4/smoke/smoke.py" "$@"
