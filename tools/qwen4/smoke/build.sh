#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# The release check's build (docs/qwen4moe, the morning check): maya-qwen4moe for one backend, into one folder.
#
#   tools/qwen4/smoke/build.sh BACKEND [BUILD_DIR]
#
#   BACKEND    cpu | cuda | hip | sycl - the one the check runs on, with the release's own targets:
#                cpu   no target (the engine and its test programs)
#                cuda  sm_70 (V100 / Turing: the reference card of the release check)
#                hip   gfx1151 (Strix Halo; the engine's wave32 kernels)
#                sycl  spir64 (the compile gate; the SYCL backend is not in the engine yet)
#   BUILD_DIR  where the build goes (default: build-q4-<BACKEND> in this checkout)
#
# It is tools/qwen4/ci/build_backend.sh under a fixed recipe: the same steps, the same log files and the same summary
# line, so a release day's build and a CI build cannot disagree. The kernels step compiles every GPU kernel for the
# target; a build that cannot find its compiler stops with exit 2 and says which one.
#
# Environment: Q4_CI_JOBS (parallel jobs, default the CPU count), Q4_CI_TEST=1 (run ctest too: the tiny GGUFs must be
# in bench/qwen4moe), and the compilers build_backend.sh documents (CUDACXX, HIPCXX / ROCM_PATH, Q4_SYCL_HOME).
#
# Exit status: 0 when the build is there, 1 when a step failed, 2 for a usage error or a missing compiler.

set -uo pipefail

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
case "${1:-}" in -h | --help) usage; exit 0 ;; esac
if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "usage: tools/qwen4/smoke/build.sh BACKEND [BUILD_DIR]   (--help for more)" >&2
    exit 2
fi

BACKEND=$1
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
BUILD=${2:-build-q4-$BACKEND}

case "$BACKEND" in
    cpu) TARGETS=- ;;
    cuda) TARGETS=70 ;;
    hip) TARGETS=gfx1151 ;;
    sycl) TARGETS=spir64 ;;
    *)
        echo "build.sh: unknown backend '$BACKEND' (cpu, cuda, hip or sycl)" >&2
        exit 2
        ;;
esac

bash "$ROOT/tools/qwen4/ci/build_backend.sh" "$BACKEND" "$TARGETS" "$BUILD"
rc=$?
if [ "$rc" = 0 ]; then
    exe=$BUILD/maya-qwen4moe
    [ -f "$exe" ] || exe=$ROOT/$BUILD/maya-qwen4moe
    if [ -f "$exe" ]; then
        echo "[smoke] engine: $exe"
    else
        echo "[smoke] the build passed but maya-qwen4moe is not in $BUILD: say so in the release note" >&2
        exit 1
    fi
fi
exit "$rc"
