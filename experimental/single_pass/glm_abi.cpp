// Narrow, standalone ABI. No installed ACLNN tiling or torch extension changes.
#include "glm_abi.h"
#include <cstring>

extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t GlmRecentAbi() { return 0x474c4d01; }

#ifndef GLM_FP8_MASKED
#define GLM_FP8_MASKED 0
#endif
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t GlmRecentFp8Masked() { return GLM_FP8_MASKED; }
#ifndef GLM_FP8_LOAD_ROWS
#define GLM_FP8_LOAD_ROWS 32
#endif
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t GlmRecentFp8Rows() { return GLM_FP8_LOAD_ROWS; }

// Serialize using the actual host compiler and the exact device-side POD.
// Return the required FP32 workspace size in bytes, zero on invalid input.
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t GlmRecentPlanK(
    uint8_t *dst, uint32_t bytes, uint32_t splits, float scale, uint32_t keys)
{
    if (!dst || (keys != 4096 && keys != 8192) || bytes != sizeof(recent128_single_pass::SplitTiling) ||
        (splits != 2 && splits != 4) || !(scale > 0) || !std::isfinite(scale)) return 0;
    const auto plan = recent128_single_pass::MakeBatchedKvSplitTiling(4, 1, keys, keys / 128, splits, scale);
    std::memcpy(dst, &plan, sizeof(plan));
    return static_cast<uint32_t>(plan.splitParams.workspaceBytes);
}

// Keep the original K8192 interface for existing fixed-shape callers.
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t GlmRecentPlan(
    uint8_t *dst, uint32_t bytes, uint32_t splits, float scale)
{
    return GlmRecentPlanK(dst, bytes, splits, scale, 8192);
}

// Fields are ordered explicitly to keep the Python side free of C++ padding.
// mode 0 = W0, 1 = BF16 W128, 2 = E4M3FN/128 W128, 3 = BF16 early prefetch W128.
extern "C" QSFA_SINGLE_PASS_EXPORT int32_t GlmRecentRun(
    void *stream, uint8_t *const *p, uint32_t count, uint32_t mode, uint32_t splits)
{
    if (!stream || !p || count != 19 || mode > 3 || (splits != 2 && splits != 4)) return -1;
    for (uint32_t i = 0; i < count; ++i) {
        if (!p[i] || reinterpret_cast<uintptr_t>(p[i]) % 32) return -2;
    }
    BatchedSeparateQueryBuffers s{};
    auto &b = s.serving.base;
    b.query = p[0]; s.queryRope = p[1]; b.cold = p[2]; b.indices = p[3];
    b.blockTable = p[4]; b.actualQuery = p[5]; b.actualKv = p[6];
    b.hotLatent = p[7]; b.hotRope = p[8]; b.ringTags = p[9]; b.queryPositions = p[10];
    s.serving.requestBanks = p[11]; s.serving.requestEpochs = p[12];
    s.serving.ringEpochs = p[13]; s.serving.queryValid = p[14]; s.serving.faults = p[15];
    b.output = p[16]; b.workspace = p[17]; b.tiling = p[18];
    s.queryHeadStride = 512; s.queryTokenStride = 64 * 512;
    s.ropeHeadStride = 64; s.ropeTokenStride = 64 * 64; s.headCount = 64;
    if (mode == 3) return GlmLaunchBf16Early(stream, &s, splits, 128);
    return mode == 2 ? GlmLaunchFp8(stream, &s, splits, 128)
                     : GlmLaunchBf16(stream, &s, splits, mode == 1 ? 128 : 0);
}
