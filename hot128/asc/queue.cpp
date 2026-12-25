// Preserve TASK_QUEUE_ENABLE=1 ordering without draining the Python launch
// queue before each layer. P has fixed owner buffers, same-stream temporary
// tables/inputs and the reader's event guard for changes of execution stream.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
extern "C" int Hot128SharedPV2(void*, uint8_t**, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" int Hot128SharedPV2Queue(void*, uint8_t** ptrs, uint32_t pools,
                                 uint32_t rows, uint32_t ls, uint32_t rs, uint32_t active) noexcept {
    if (!ptrs) return 1;
    std::array<uint8_t*,11> args;
    std::copy_n(ptrs, args.size(), args.begin());
    try {
        // The launcher runs later on the NPU task queue. Snapshot both
        // the stream and arguments now. Never queue a reference to ctypes.
        const auto stream = c10_npu::getCurrentNPUStream().stream(false);
        at_npu::native::OpCommand::RunOpApi("Hot128SharedPrefill", [=]() mutable {
            return Hot128SharedPV2(stream,args.data(),pools,rows,ls,rs,active);
        });
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr, "Hot128SharedPV2Queue: %s\n",ex.what());
        return 3;
    } catch (...) {
        return 4;
    }
}
