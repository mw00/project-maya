#!/usr/bin/env bash
# Project Maya - qwen4moe
#
# quant_goldens.sh: rebuilds tests/maya-core/quant/ggml_goldens.bin with tools/qwen4/quant_goldens.cpp.
# Specification: llama.cpp PR #33626 (commit c1ba741d), MIT
#
# usage: tools/qwen4/quant_goldens.sh LLAMA_DIR [LLAMA_BUILD_DIR] [OUT]
#   LLAMA_DIR        a llama.cpp checkout at commit c1ba741d (used as it is, never modified)
#   LLAMA_BUILD_DIR  its CPU build with shared libraries, default LLAMA_DIR/build-cpu. The targets ggml-base and
#                    ggml-cpu are built there when their libraries are missing (configured first if needed).
#   OUT              default tests/maya-core/quant/ggml_goldens.bin
# environment: Q4_QUANT_CACHE (default <repo>/build/qwen4-quant-rows) keeps the fetched rows; Q4_QUANT_WORK
#              (default <repo>/build/qwen4-quant-goldens) the generator and its two outputs; JOBS (default 2) parallel
#              build jobs; CXX (default g++); Q4O_ALLOW_OTHER_COMMIT=1 accepts a checkout at another commit.
#
# Steps: fetch the rows listed in tests/maya-core/quant/real_samples.tsv from unsloth/Qwen4-35B-A3B-GGUF at a pinned
# revision with HTTP range requests (about 180 KB in all; a response larger than the range asked for is refused, so
# a server that ignores the range cannot start a whole-file download) and check each row's sha256; compile the
# generator against ggml-base and ggml-cpu; run it twice and require byte-identical output; install OUT.
# The goldens depend on the CPU features ggml-cpu was built for (they are recorded in the file); see
# tests/maya-core/quant/README.md.

set -euo pipefail

COMMIT=c1ba741d4b2f9f4a05b3689f21ccfd74c59e3b06
HF_REPO=unsloth/Qwen4-35B-A3B-GGUF
HF_REV=85a51187d937d87d799be9a10fa30732ee31432c
MAX_BYTES=2097152
JOBS=${JOBS:-2}
CXX=${CXX:-g++}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
TSV=$REPO/tests/maya-core/quant/real_samples.tsv

usage() { awk 'NR < 4 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "${BASH_SOURCE[0]}"; }
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi
if [ $# -lt 1 ] || [ $# -gt 3 ]; then
    usage >&2
    exit 2
fi

LLAMA_DIR=$1
LLAMA_BUILD=${2:-$LLAMA_DIR/build-cpu}
OUT=${3:-$REPO/tests/maya-core/quant/ggml_goldens.bin}
CACHE=${Q4_QUANT_CACHE:-$REPO/build/qwen4-quant-rows}
WORK=${Q4_QUANT_WORK:-$REPO/build/qwen4-quant-goldens}

say() { printf 'quant_goldens.sh: %s\n' "$*"; }
die() { printf 'quant_goldens.sh: error: %s\n' "$*" >&2; exit 1; }

sha256_of() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# 1. the checkout
[ -f "$LLAMA_DIR/ggml/include/ggml-cpu.h" ] || die "$LLAMA_DIR is not a llama.cpp checkout (no ggml/include/ggml-cpu.h)"
LLAMA_DIR=$(cd "$LLAMA_DIR" && pwd)
if HEAD=$(git -C "$LLAMA_DIR" rev-parse HEAD 2>/dev/null); then
    if [ "$HEAD" != "$COMMIT" ]; then
        [ "${Q4O_ALLOW_OTHER_COMMIT:-0}" = 1 ] || die "$LLAMA_DIR is at $HEAD, the goldens need $COMMIT"
        say "warning: $LLAMA_DIR is at $HEAD, not $COMMIT"
    fi
    if [ -n "$(git -C "$LLAMA_DIR" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
        say "warning: $LLAMA_DIR has local changes; the goldens should come from the unmodified commit"
    fi
else
    say "warning: $LLAMA_DIR is not a git checkout; its commit cannot be checked"
fi

# 2. ggml-base and ggml-cpu
lib_dir() {
    local d
    for d in "$LLAMA_BUILD/bin" "$LLAMA_BUILD/lib" "$LLAMA_BUILD/ggml/src"; do
        if compgen -G "$d/libggml-cpu.*" >/dev/null && compgen -G "$d/libggml-base.*" >/dev/null; then
            echo "$d"
            return 0
        fi
    done
    return 1
}
if ! LIB=$(lib_dir); then
    if [ ! -f "$LLAMA_BUILD/CMakeCache.txt" ]; then
        say "configuring $LLAMA_BUILD"
        cmake -S "$LLAMA_DIR" -B "$LLAMA_BUILD" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON \
            -DLLAMA_CURL=OFF >/dev/null
    fi
    say "building ggml-base and ggml-cpu in $LLAMA_BUILD"
    cmake --build "$LLAMA_BUILD" --target ggml-base ggml-cpu -j "$JOBS" >/dev/null
    LIB=$(lib_dir) || die "no libggml-base / libggml-cpu under $LLAMA_BUILD (a shared-library build is needed)"
fi
say "ggml libraries: $LIB"

# 3. the real rows (byte ranges of the published files, checked against the sha256 in the list)
mkdir -p "$CACHE" "$WORK"
n_rows=0
n_fetched=0
while IFS=$'\t' read -r id _type file _tensor _dims _row _rows _values _per_row _role _header _toff offset bytes sha; do
    case "$id" in '#'* | '' | id) continue ;; esac
    n_rows=$((n_rows + 1))
    dest=$CACHE/$id.bin
    if [ -f "$dest" ] && [ "$(sha256_of "$dest")" = "$sha" ]; then
        continue
    fi
    url="https://huggingface.co/$HF_REPO/resolve/$HF_REV/$file"
    last=$((offset + bytes - 1))
    curl -sSfL --retry 3 -m 300 --max-filesize $((bytes + 4096)) -r "$offset-$last" -o "$dest.part" "$url" ||
        die "fetching $id ($file bytes $offset-$last) failed"
    got=$(wc -c <"$dest.part" | tr -d ' ')
    [ "$got" = "$bytes" ] || die "$id: got $got bytes for a range of $bytes"
    [ "$(sha256_of "$dest.part")" = "$sha" ] || die "$id: sha256 mismatch ($file bytes $offset-$last)"
    mv "$dest.part" "$dest"
    n_fetched=$((n_fetched + 1))
done <"$TSV"
say "real rows: $n_rows in $CACHE ($n_fetched fetched now)"

# 4. the generator
"$CXX" -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I"$LLAMA_DIR/ggml/include" "$HERE/quant_goldens.cpp" \
    -L"$LIB" -lggml-cpu -lggml-base -Wl,-rpath,"$LIB" -o "$WORK/quant_goldens"

# 5. two runs, one thread each, must agree byte for byte
export OMP_NUM_THREADS=1
"$WORK/quant_goldens" "$TSV" "$CACHE" "$WORK/goldens.1.bin"
"$WORK/quant_goldens" "$TSV" "$CACHE" "$WORK/goldens.2.bin" >/dev/null
cmp -s "$WORK/goldens.1.bin" "$WORK/goldens.2.bin" || die "two runs gave different bytes"
size=$(wc -c <"$WORK/goldens.1.bin" | tr -d ' ')
[ "$size" -le "$MAX_BYTES" ] || die "the goldens are $size bytes, over the $MAX_BYTES-byte budget"
mkdir -p "$(dirname "$OUT")"
cp "$WORK/goldens.1.bin" "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
say "wrote $OUT ($size bytes, sha256 $(sha256_of "$OUT")); two runs were identical"
