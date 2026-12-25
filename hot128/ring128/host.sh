#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
out=$(cd "$1" && pwd)
sed '/extern "C" __attribute__((visibility("default")))/,$d' ring128/chunk_commit.asc > "$out/commit.inc"
c++ -std=c++17 -O2 -shared -fPIC -D__NPU_ARCH__=3510 -D__DAV_C310_VEC__=1 \
  -I host_test -I ring128 -I "$out" ring128/host.cpp -o "$out/libcpu.so"
