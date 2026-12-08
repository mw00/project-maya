#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=/tmp/kv-prefix-tests
mkdir -p "$BIN"
CXX=${CXX:-g++}

echo "[build] ling_cache_test"
"$CXX" -std=c++17 -O2 -I src/ling tests/ling_cache_test.cpp -o "$BIN/ling_cache_test"

echo "[build] ling_kv_prefix_cpu_test"
"$CXX" -std=c++17 -O2 -I src -I src/ling tests/ling_kv_prefix_cpu_test.cpp \
    -lsqlite3 -o "$BIN/ling_kv_prefix_cpu_test"

echo "[build] ling_kv_index_test"
"$CXX" -std=c++20 -O2 -I src/ling tests/ling_kv_index_test.cpp \
    -lsqlite3 -o "$BIN/ling_kv_index_test"

echo "[build] ling_kv_index_gc_test"
"$CXX" -std=c++20 -O2 -I src/ling tests/ling_kv_index_gc_test.cpp \
    -lsqlite3 -o "$BIN/ling_kv_index_gc_test"

echo "[build] ling_kv_store_test"
"$CXX" -std=c++17 -O2 -I src tests/ling_kv_store_test.cpp \
    -lsqlite3 -o "$BIN/ling_kv_store_test"

echo "[build] ling_kv_store_ram_pin_test"
"$CXX" -std=c++17 -O2 -I src tests/ling_kv_store_ram_pin_test.cpp \
    -lsqlite3 -pthread -o "$BIN/ling_kv_store_ram_pin_test"

echo "[build] ling_kv_lock_test"
"$CXX" -std=c++17 -O2 -I src tests/ling_kv_lock_test.cpp \
    -o "$BIN/ling_kv_lock_test"

for t in ling_cache_test ling_kv_prefix_cpu_test ling_kv_index_test \
         ling_kv_index_gc_test ling_kv_store_test ling_kv_store_ram_pin_test \
         ling_kv_lock_test; do
    echo "[run] $t"
    "$BIN/$t"
done
echo "ALL KV PREFIX CPU TESTS OK"
