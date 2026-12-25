#!/usr/bin/env bash
# Parse both generated host bridges with installed PyTorch headers. Only the
# four Ascend stream/format interfaces are stubbed on a CPU-only developer host.
set -euo pipefail
dir="$1"
stubs=$(mktemp -d)
trap 'rm -rf "$stubs"' EXIT
mkdir -p "$stubs/acl" "$stubs/torch_npu/csrc/core/npu"
printf '%s\n' '#pragma once' 'enum { ACL_FORMAT_ND=2, ACL_FORMAT_NCHW=0 };' > "$stubs/acl/acl_base.h"
cat > "$stubs/torch_npu/csrc/core/npu/NPUGuard.h" <<'HDR'
#pragma once
namespace c10_npu {
struct NPUGuard { explicit NPUGuard(c10::Device); };
struct NPUStream { void* stream() const; };
NPUStream getCurrentNPUStream(int);
namespace NPUCachingAllocator { void recordStream(const at::DataPtr&,NPUStream); }
}
namespace at_npu { namespace native { int get_npu_format(const at::Tensor&); } }
HDR
for f in NPUFormat NPUStream NPUCachingAllocator; do touch "$stubs/torch_npu/csrc/core/npu/$f.h"; done
inc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
for f in "$dir"/chunk*.asc; do
    sed -E 's/<<<[^>]*>>>//g' "$f" | c++ -x c++ -std=c++17 -I"$dir" -I host_test -fsyntax-only -
done
torch=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib")+"/torch/include")')
for f in "$dir"/chunk_*bridge.cpp; do
    c++ -std=c++17 -fsyntax-only -DTORCH_EXTENSION_NAME=hot128_chunk_host_check \
        -I"$stubs" -I"$dir" -I"$inc" -isystem "$torch" -isystem "$torch/torch/csrc/api/include" "$f"
done
