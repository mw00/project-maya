#!/usr/bin/env bash
# tools/nb43_launch.sh - Launch maya-nb43 OpenAI server under a vramorama GPU lease (RTX 5080 safe).
#
# Usage:
#   MAYA_NB43_BIN=/path/to/maya-nb43 \
#   MAYA_NB43_MODEL=/path/to/Nanbeige4.3-3B-Q4_K_M.gguf \
#   MAYA_NB43_DRAFT=/path/to/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
#   bash tools/nb43_launch.sh [PORT] [extra nb43_serve.py args...]
set -euo pipefail

PORT="${1:-18091}"
shift 2>/dev/null || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE="${MAYA_NB43_BIN:-maya-nb43}"
MODEL="${MAYA_NB43_MODEL:?Set MAYA_NB43_MODEL to Nanbeige4.3-3B GGUF path}"
DRAFT="${MAYA_NB43_DRAFT:-}"
VRAM="${MAYA_NB43_VRAM:-4600M}"
OWNER="${MAYA_NB43_OWNER:-maya-nb43-serve}"

if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
  echo "[maya-nb43] already serving on http://127.0.0.1:${PORT}/v1"
  exit 0
fi

EXTRA=()
if [ -n "${DRAFT}" ]; then
  EXTRA+=(--draft "${DRAFT}")
fi

if command -v vramorama >/dev/null 2>&1; then
  exec vramorama run --vram "${VRAM}" --owner "${OWNER}" --guard-power 120 --guard-idle 1800 -- \
    python "${SCRIPT_DIR}/nb43_serve.py" --engine "${ENGINE}" --model "${MODEL}" --port "${PORT}" "${EXTRA[@]}" "$@"
else
  exec python "${SCRIPT_DIR}/nb43_serve.py" --engine "${ENGINE}" --model "${MODEL}" --port "${PORT}" "${EXTRA[@]}" "$@"
fi
