#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# build.sh: builds the libmtmd oracle of the qwen4moe vision tests (tools/qwen4/vision/mtmd_oracle.cpp).
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# usage: tools/qwen4/vision/build.sh LLAMA_DIR [LLAMA_BUILD_DIR] [ORACLE_BUILD_DIR]
#   LLAMA_DIR         the llama.cpp checkout. When it does not exist or is empty, https://github.com/ggml-org/llama.cpp
#                     is cloned there at commit c1ba741d (the head of PR #33626). An existing checkout is used as it
#                     is and never modified; it must be at that commit.
#   LLAMA_BUILD_DIR   its CPU build, default LLAMA_DIR/build-cpu. The targets mtmd and llama-mtmd-cli are built
#                     there (shared libraries, GGML_NATIVE) when it holds no libmtmd or no llama-mtmd-cli yet.
#   ORACLE_BUILD_DIR  default <repo>/build/qwen4-mtmd-oracle. The binary is ORACLE_BUILD_DIR/mtmd_oracle.
# environment: JOBS (default 2, at most 3 on the 4-CPU machines) parallel build jobs; Q4O_ALLOW_OTHER_COMMIT=1
# accepts a checkout at another commit.
#
# Then make the fixtures and the goldens (tools/qwen4/vision/README.md, tests/maya-core/vision/README.md).

set -euo pipefail

COMMIT=c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06
REMOTE=https://github.com/ggml-org/llama.cpp
PR_REF=pull/33626/head
JOBS=${JOBS:-2}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)

if [ $# -lt 1 ] || [ $# -gt 3 ] || [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '4,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
fi

LLAMA_DIR=$1
LLAMA_BUILD=${2:-$LLAMA_DIR/build-cpu}
ORACLE_BUILD=${3:-$REPO/build/qwen4-mtmd-oracle}

say() { printf 'build.sh: %s\n' "$*"; }
die() { printf 'build.sh: error: %s\n' "$*" >&2; exit 1; }

# 1. the checkout (a missing or empty directory is cloned into)
if [ ! -e "$LLAMA_DIR" ] || { [ -d "$LLAMA_DIR" ] && [ -z "$(ls -A "$LLAMA_DIR")" ]; }; then
    command -v git >/dev/null || die "git is needed to clone $REMOTE"
    say "cloning $REMOTE at $COMMIT into $LLAMA_DIR"
    mkdir -p "$LLAMA_DIR"
    git -C "$LLAMA_DIR" init -q
    git -C "$LLAMA_DIR" remote add origin "$REMOTE"
    # a bare commit id is fetchable from GitHub; the PR head ref is the fallback
    if ! git -C "$LLAMA_DIR" fetch -q --depth 1 origin "$COMMIT"; then
        say "fetching $PR_REF instead"
        git -C "$LLAMA_DIR" fetch -q origin "$PR_REF"
    fi
    git -C "$LLAMA_DIR" -c advice.detachedHead=false checkout -q "$COMMIT"
fi
[ -f "$LLAMA_DIR/tools/mtmd/mtmd.h" ] || die "$LLAMA_DIR is not a llama.cpp checkout (no tools/mtmd/mtmd.h)"
LLAMA_DIR=$(cd "$LLAMA_DIR" && pwd)

if HEAD=$(git -C "$LLAMA_DIR" rev-parse HEAD 2>/dev/null); then
    if [ "$HEAD" != "$COMMIT" ]; then
        [ "${Q4O_ALLOW_OTHER_COMMIT:-0}" = 1 ] || die "$LLAMA_DIR is at $HEAD, the oracle needs $COMMIT"
        say "warning: $LLAMA_DIR is at $HEAD, not $COMMIT"
    fi
    if [ -n "$(git -C "$LLAMA_DIR" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
        say "warning: $LLAMA_DIR has local changes; the oracle should run on the unmodified commit"
    fi
else
    say "warning: $LLAMA_DIR is not a git checkout; its commit cannot be checked"
fi

# 2. the CPU libraries and llama-mtmd-cli
have() {
    local d
    for d in "$LLAMA_BUILD/bin" "$LLAMA_BUILD/bin/Release" "$LLAMA_BUILD/lib" "$LLAMA_BUILD/tools/mtmd"; do
        if compgen -G "$d/$1" >/dev/null; then
            return 0
        fi
    done
    return 1
}
if have 'libmtmd.*' && have 'llama-mtmd-cli*'; then
    say "reusing the llama.cpp build in $LLAMA_BUILD"
else
    say "building mtmd and llama-mtmd-cli (CPU) in $LLAMA_BUILD with $JOBS jobs"
    # the configure cache of an existing build (for example one made by tools/qwen4/oracle/build.sh) is kept; only
    # the switches the mtmd targets need are turned on
    cmake -S "$LLAMA_DIR" -B "$LLAMA_BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
        -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_SYCL=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF \
        -DGGML_BLAS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF
    cmake --build "$LLAMA_BUILD" --config Release --target mtmd llama-mtmd-cli -j "$JOBS"
    have 'libmtmd.*' || die "no libmtmd in $LLAMA_BUILD after the build"
fi
LLAMA_BUILD=$(cd "$LLAMA_BUILD" && pwd)

# 3. the oracle
cmake -S "$HERE" -B "$ORACLE_BUILD" -DCMAKE_BUILD_TYPE=Release -DLLAMA_SRC="$LLAMA_DIR" -DLLAMA_BUILD="$LLAMA_BUILD" >/dev/null
cmake --build "$ORACLE_BUILD" --config Release -j "$JOBS"
BIN="$ORACLE_BUILD/mtmd_oracle"
[ -x "$BIN" ] || BIN="$ORACLE_BUILD/Release/mtmd_oracle.exe"
say "oracle: $BIN"
CLI=$(ls "$LLAMA_BUILD"/bin/llama-mtmd-cli* "$LLAMA_BUILD"/bin/Release/llama-mtmd-cli* 2>/dev/null | head -1 || true)
[ -n "$CLI" ] && say "llama-mtmd-cli: $CLI"
exit 0
