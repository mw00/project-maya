#!/bin/sh
# SPDX-License-Identifier: MIT
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

for python in .venv/bin/python python3 python; do
  if "$python" -c 'import sys; sys.exit(sys.version_info < (3, 10) or sys.maxsize <= 2**32)' 2>/dev/null; then
    if [ -t 0 ] && [ -t 1 ] && "$python" -I -X utf8 maya_app/tui/__init__.py --source "$@"; then
      python=.venv/bin/python
    fi
    exec "$python" -X utf8 maya.py "$@"
  fi
done
echo "MayaEngine requires 64-bit Python 3.10 or newer." >&2
exit 1
