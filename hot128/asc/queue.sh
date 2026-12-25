#!/bin/bash
set -euo pipefail
out=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
sdk=$(readlink -f "${ASCEND_HOME_PATH:?}")
if [[ "$sdk" == */aarch64-linux ]];then sdk=${sdk%/aarch64-linux};fi
p=$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
abi=$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
c++ -std=c++17 -Wall -Wno-unused-parameter -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI="$abi" \
  -I"$p/torch/include" -I"$p/torch/include/torch/csrc/api/include" -I"$p/torch_npu/include" \
  -I"$sdk/include" -I"$sdk/aarch64-linux/include" -I"$p/torch_npu/include/third_party/acl/inc" \
  "$here/queue.cpp" -L"$out" -L"$p/torch_npu/lib" -L"$p/torch/lib" \
  '-Wl,-rpath,$ORIGIN' -Wl,-z,defs -lshared_p -ltorch_npu -ltorch -ltorch_cpu -lc10 -o "$out/libshared_p_queue.so"
nm -D --defined-only "$out/libshared_p_queue.so" |grep ' Hot128SharedPV2Queue$'
