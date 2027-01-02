#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Unified Sun RC verification gate + Linux GCC 13 host toolchain pin.
#
# Runs once per release candidate on Sun (CPU-only, nice -n 19):
#   1. 4 repo guards:
#      - tools/ci/check_clean.py --structural-only
#      - tools/check_version_consistency.py
#      - tools/check_legacy_retirement.py
#      - tools/maya_core_pr_hygiene.py
#   2. Optional Linux ELF ABI floor check (when --build-dir <dir> is passed)
#   3. Consolidated Python test suite (once per RC, zero duplicate reruns)
#
# Also provides GCC 13 host toolchain pinning (/usr/bin/gcc-13, /usr/bin/g++-13)
# so Ubuntu 26.04 default g++-15 never emits CXXABI_1.3.15 in Linux host binaries.

set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)"

PINNED_CC="${MAYA_LINUX_HOST_CC:-/usr/bin/gcc-13}"
PINNED_CXX="${MAYA_LINUX_HOST_CXX:-/usr/bin/g++-13}"

maya_require_gcc13_host_toolchain() {
  if [ ! -x "$PINNED_CC" ] || [ ! -x "$PINNED_CXX" ]; then
    echo "ERROR: pinned Linux host compilers missing: CC=$PINNED_CC CXX=$PINNED_CXX" >&2
    echo "Install gcc-13 and g++-13 so Linux host builds stay at CXXABI <= 1.3.14 (never Ubuntu 26.04 g++-15 CXXABI_1.3.15)." >&2
    return 1
  fi
  export CC="$PINNED_CC"
  export CXX="$PINNED_CXX"
}

maya_print_host_cmake_args() {
  maya_require_gcc13_host_toolchain
  printf '%s\n' \
    "-DCMAKE_C_COMPILER=${PINNED_CC}" \
    "-DCMAKE_CXX_COMPILER=${PINNED_CXX}"
}

maya_configure_linux_host_build() {
  local repo_root="$1"
  local build_dir="$2"
  shift 2
  maya_require_gcc13_host_toolchain
  local cmake_bin="${CMAKE_BIN:-cmake}"
  echo "[sun-gate] Configuring Linux decoupled host build in $build_dir with CC=$CC CXX=$CXX"
  nice -n 19 "$cmake_bin" \
    -S "$repo_root" \
    -B "$build_dir" \
    -DCMAKE_C_COMPILER="$PINNED_CC" \
    -DCMAKE_CXX_COMPILER="$PINNED_CXX" \
    -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" \
    "$@"
}

usage() {
  cat <<'EOF'
Usage:
  run_sun_unified_gate.sh [options]

Options:
  --repo-root <dir>         Repository root (default: auto-detected from script path)
  --build-dir <dir>         Optional Linux build dir to check with test_linux_elf_abi_floor.py
  --require-pack <id>       Repeatable pack ID required during ELF ABI floor check
  --python <exe>            Python 3 interpreter (default: python3)
  --pytest-target <path>    Repeatable pytest/unittest target (default: consolidated core suites)
  --guards-only             Run the 4 repo guards (and optional ELF ABI check) without Python suite
  --skip-playwright         Skip tests/test_webui_v1_parity_smoke.py in the consolidated suite
  --print-host-cmake-args   Verify /usr/bin/gcc-13 and /usr/bin/g++-13 and print CMake compiler flags
  --configure-host-build <build_dir> [-- <extra cmake args...>]
                            Configure a Linux decoupled host build pinned to gcc-13/g++-13
  -h, --help                Show this help text
EOF
}

if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
  # Sourced for helper functions (maya_require_gcc13_host_toolchain, maya_print_host_cmake_args, maya_configure_linux_host_build).
  return 0
fi

REPO_ROOT="$DEFAULT_REPO_ROOT"
BUILD_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
GUARDS_ONLY=0
SKIP_PLAYWRIGHT=0
PRINT_HOST_CMAKE_ARGS=0
CONFIGURE_BUILD_DIR=""
REQUIRE_PACKS=()
PYTEST_TARGETS=()
EXTRA_CMAKE_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --repo-root) REPO_ROOT="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --require-pack) REQUIRE_PACKS+=("$2"); shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --pytest-target) PYTEST_TARGETS+=("$2"); shift 2 ;;
    --guards-only) GUARDS_ONLY=1; shift 1 ;;
    --skip-playwright) SKIP_PLAYWRIGHT=1; shift 1 ;;
    --print-host-cmake-args) PRINT_HOST_CMAKE_ARGS=1; shift 1 ;;
    --configure-host-build)
      CONFIGURE_BUILD_DIR="$2"
      shift 2
      if [ $# -gt 0 ] && [ "$1" = "--" ]; then
        shift 1
        EXTRA_CMAKE_ARGS=("$@")
        break
      fi
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

REPO_ROOT="$(CDPATH= cd -- "$REPO_ROOT" && pwd)"

if [ "$PRINT_HOST_CMAKE_ARGS" -eq 1 ]; then
  maya_print_host_cmake_args
  exit 0
fi

if [ -n "$CONFIGURE_BUILD_DIR" ]; then
  maya_configure_linux_host_build "$REPO_ROOT" "$CONFIGURE_BUILD_DIR" "${EXTRA_CMAKE_ARGS[@]}"
  exit 0
fi

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1

START_TS="$(date +%s)"
echo "[sun-gate] Repo root: $REPO_ROOT"
echo "[sun-gate] Python:    $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

# Verify pinned GCC 13 host compilers exist on Linux build hosts (warn only if non-Linux).
if [ "$(uname -s)" = "Linux" ]; then
  maya_require_gcc13_host_toolchain
  echo "[sun-gate] Host C/C++ pin verified: CC=$CC CXX=$CXX"
fi

# 1. Run the 4 repo guards ONCE.
CLEAN_ARGS=("--structural-only" "--root" "$REPO_ROOT")
HYGIENE_ARGS=("--repo" "$REPO_ROOT")
if [ ! -e "$REPO_ROOT/.git" ]; then
  CLEAN_ARGS+=("--no-git")
  HYGIENE_ARGS+=("--skip-git")
fi

echo "[sun-gate] [1/4] check_clean.py --structural-only"
nice -n 19 "$PYTHON_BIN" "$REPO_ROOT/tools/ci/check_clean.py" "${CLEAN_ARGS[@]}"

echo "[sun-gate] [2/4] check_version_consistency.py"
nice -n 19 "$PYTHON_BIN" "$REPO_ROOT/tools/check_version_consistency.py" --root "$REPO_ROOT"

echo "[sun-gate] [3/4] check_legacy_retirement.py"
nice -n 19 "$PYTHON_BIN" "$REPO_ROOT/tools/check_legacy_retirement.py" --root "$REPO_ROOT"

echo "[sun-gate] [4/4] maya_core_pr_hygiene.py"
nice -n 19 "$PYTHON_BIN" "$REPO_ROOT/tools/maya_core_pr_hygiene.py" "${HYGIENE_ARGS[@]}"

# 2. Optional Linux ELF ABI floor check when --build-dir is supplied.
if [ -n "$BUILD_DIR" ]; then
  echo "[sun-gate] Checking Linux ELF ABI floor in $BUILD_DIR"
  ELF_ARGS=("--check-dir" "$BUILD_DIR")
  for p in "${REQUIRE_PACKS[@]}"; do
    ELF_ARGS+=("--require-pack" "$p")
  done
  nice -n 19 "$PYTHON_BIN" "$REPO_ROOT/tests/maya-core/test_linux_elf_abi_floor.py" "${ELF_ARGS[@]}"
fi

if [ "$GUARDS_ONLY" -eq 1 ]; then
  END_TS="$(date +%s)"
  echo "[sun-gate] PASS (guards-only) in $((END_TS - START_TS))s"
  exit 0
fi

# 3. Run the consolidated Python test suite ONCE per RC.
if [ "${#PYTEST_TARGETS[@]}" -eq 0 ]; then
  PYTEST_TARGETS=(
    "tests/test_maya_core_release_pack_streamlining.py"
    "tests/test_v202_v1_webui_parity.py"
    "tests/maya-core/test_v2_phase6_delivery_chat.py"
    "tests/maya-core/test_v2_phase6_ui_upgrade_e2e.py"
  )
  if [ "$SKIP_PLAYWRIGHT" -eq 0 ] && [ -f "$REPO_ROOT/tests/test_webui_v1_parity_smoke.py" ]; then
    PYTEST_TARGETS+=("tests/test_webui_v1_parity_smoke.py")
  fi
fi

echo "[sun-gate] Running consolidated Python test suite (${#PYTEST_TARGETS[@]} target(s))"
(
  cd "$REPO_ROOT"
  if "$PYTHON_BIN" -m pytest --version >/dev/null 2>&1; then
    nice -n 19 "$PYTHON_BIN" -m pytest -q "${PYTEST_TARGETS[@]}"
  else
    nice -n 19 "$PYTHON_BIN" -m unittest -v "${PYTEST_TARGETS[@]}"
  fi
)

END_TS="$(date +%s)"
echo "[sun-gate] PASS in $((END_TS - START_TS))s"
