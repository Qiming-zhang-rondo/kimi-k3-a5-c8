#pragma once
#include "batched_kv_split_api.h"
#include "batched_separate_query_layout.h"

// Additive separate-Q ABI3. Never pass this object to the old ABI2 launcher.
// The embedded descriptor retains all existing C4/hot/epoch/fault pointers.
// queryNoPE is serving.base.query; all strides are BF16 ELEMENTS, feature
// strides are exactly one. headCount is the original total local head count.
struct BatchedSeparateQueryBuffers {
    BatchedServingBuffers serving;
    uint8_t *queryRope;
    uint64_t queryTokenStride;
    uint64_t queryHeadStride;
    uint64_t ropeTokenStride;
    uint64_t ropeHeadStride;
    uint32_t headBegin;
    uint32_t headCount;
};
static_assert(sizeof(BatchedSeparateQueryBuffers) == 208, "Separate-Q descriptor must be 208B");
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitNoPackAbiVersion();
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitNoPackBuffersBytes();
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitNoPackTilingBytes();
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitNoPackTagPrefetchEnabled();
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitNoPackReduceHead4Enabled();
extern "C" QSFA_SINGLE_PASS_EXPORT int32_t QsfaBatchedKvSplitLaunchNoPack(
    void *stream, const BatchedSeparateQueryBuffers *buffers, uint32_t aic,
    uint32_t capacity, uint32_t pools, uint32_t queries, uint32_t splits);

namespace recent128_single_pass {
// Conservative candidate eligibility, not a claim about all legal SDK ND2NZ
// strides. Unsupported views retain the existing packed-query serving path.
inline bool SeparateQuerySourceLayoutValid(const BatchedSeparateQueryBuffers &b,
    uint32_t queries)
{
    if (!queries || queries > 8 || !b.headCount || b.headCount > INT32_MAX ||
        b.headBegin % 64 != 0 || static_cast<uint64_t>(b.headBegin) + 64 > b.headCount ||
        !b.serving.base.query || !b.queryRope ||
        reinterpret_cast<uintptr_t>(b.serving.base.query) % 32 != 0 ||
        reinterpret_cast<uintptr_t>(b.queryRope) % 32 != 0 ||
        !b.queryTokenStride || !b.ropeTokenStride ||
        b.queryTokenStride > INT64_MAX || b.ropeTokenStride > INT64_MAX ||
        b.queryHeadStride < 512 || b.ropeHeadStride < 64 ||
        b.queryHeadStride > UINT32_MAX || b.ropeHeadStride > UINT32_MAX ||
        b.queryTokenStride % 16 || b.queryHeadStride % 16 ||
        b.ropeTokenStride % 16 || b.ropeHeadStride % 16) return false;
    const uint64_t row = queries - 1;
    const uint64_t head = static_cast<uint64_t>(b.headBegin) + 63;
    const uint64_t tokenStrides[2] = {b.queryTokenStride, b.ropeTokenStride};
    const uint64_t headStrides[2] = {b.queryHeadStride, b.ropeHeadStride};
    const uint64_t widths[2] = {512, 64};
    const uintptr_t pointers[2] = {reinterpret_cast<uintptr_t>(b.serving.base.query),
                                 reinterpret_cast<uintptr_t>(b.queryRope)};
    for (uint32_t source = 0; source < 2; ++source) {
        const uint64_t limit = UINT64_MAX / sizeof(uint16_t) - (widths[source] - 1);
        if (row != 0 && tokenStrides[source] > limit / row) return false;
        const uint64_t tokenOffset = row * tokenStrides[source];
        if (headStrides[source] > (limit - tokenOffset) / head) return false;
        const uint64_t lastElement = tokenOffset + head * headStrides[source] + widths[source] - 1;
        if (lastElement > (UINTPTR_MAX - pointers[source]) / sizeof(uint16_t)) return false;
    }
    return true;
}
}
