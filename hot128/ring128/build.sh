#!/usr/bin/env bash
# Build only in a fresh directory. The base library/launchers remain untouched.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ $# == 1 ]] || { echo "Usage: build.sh fresh-out" >&2; exit 2; }
base=$(cd "$here/../.." && pwd)
deps="$base"
mkdir "${1:?new build directory}"
out=$(cd "$1" && pwd)
sdk=$(readlink -f "${ASCEND_HOME_PATH:?}")
if [[ "$sdk" == */aarch64-linux ]]; then sdk=${sdk%/aarch64-linux}; fi
python3 -B "$here/build_src.py" "$base" "$out/src" "$deps"
src="$out/src/experimental/single_pass"
cmp "$here/../base-inputs.json" "$out/src/inputs.json"
python3 -B "$here/p_fast/device.py" "$out/src"
cmake -S "$src" -B "$out/build" -DCMAKE_ASC_ARCHITECTURES=dav-3510 "-DSFA_SDK_ROOT=$sdk" \
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_MODULE_PATH=$sdk/aarch64-linux/tikcpp/ascendc_kernel_cmake/asc_modules" \
    "-DCMAKE_PREFIX_PATH=$sdk;$sdk/lib64/cmake"
cmake --build "$out/build" -j2 --target hot128_chunk
cp "$out/build/libhot128_chunk.so" "$src"/chunk_*bridge.cpp "$out/src/inputs.json" "$out/"
nm -D --defined-only "$out/libhot128_chunk.so" > "$out/exports.txt"
for abi in Hot128ChunkLaunchPacked Hot128ChunkLaunchNoPack Hot128ChunkLaunchPackedSplit Hot128ChunkLaunchNoPackSplit Hot128FixedCommit Hot128FixedCapture; do
    grep " $abi$" "$out/exports.txt"
done
grep -q " Hot128PrefillLaunchNoPack$" "$out/exports.txt"
bash "$out/src/queue.sh" "$out"
(cd "$out" && sha256sum libhot128_chunk*.so chunk_*bridge.cpp inputs.json > build.sha256)
echo "BUILT $out, no services started"
