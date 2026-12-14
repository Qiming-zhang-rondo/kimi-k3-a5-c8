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
// Native (non KV-split) batched scheduling: same ABI3/208B descriptor, native
// Tiling/72B, one attention launch and no external reduction.
// The host bridge overrides ONLY these additive imports to weak declarations;
// device translation units retain the normal strong exported definitions.
#ifndef QSFA_NOPACK_NATIVE_EXPORT
#define QSFA_NOPACK_NATIVE_EXPORT QSFA_SINGLE_PASS_EXPORT
#define QSFA_NOPACK_NATIVE_EXPORT_LOCAL
#endif
extern "C" QSFA_NOPACK_NATIVE_EXPORT uint32_t QsfaBatchedKvSplitNoPackLargeTEnabled();
extern "C" QSFA_NOPACK_NATIVE_EXPORT uint32_t QsfaBatchedServingNoPackTilingBytes();
extern "C" QSFA_NOPACK_NATIVE_EXPORT uint32_t QsfaBatchedServingNoPackTagPrefetchEnabled();
extern "C" QSFA_NOPACK_NATIVE_EXPORT uint32_t QsfaBatchedServingNoPackMaxAic();
extern "C" QSFA_NOPACK_NATIVE_EXPORT int32_t QsfaBatchedServingLaunchNoPack(
    void *stream, const BatchedSeparateQueryBuffers *buffers, uint32_t aic,
    uint32_t capacity, uint32_t pools, uint32_t queries);
#ifdef QSFA_NOPACK_NATIVE_EXPORT_LOCAL
#undef QSFA_NOPACK_NATIVE_EXPORT
#undef QSFA_NOPACK_NATIVE_EXPORT_LOCAL
#endif

namespace recent128_single_pass {
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 0
// The additive S1 entry retains the native 72B tiling. Hardware availability
// must be queried by the host; this bound is not a claim every device has 32.
inline Tiling MakeBatchedServingNoPackTiling(uint32_t queries, uint32_t batches,
    uint32_t keys, uint32_t columns, uint32_t aic, float scale)
{
    if (queries > INT32_MAX || !aic || aic > 32 || aic > queries)
        throw std::invalid_argument("Invalid additive S1 NoPack core geometry");
    auto result = MakeBatchedServingTiling(queries,batches,keys,columns,aic > 16 ? 16 : aic,scale);
    result.singleCoreParams.usedCoreNum = aic;
    return result;
}
#endif
// Conservative candidate eligibility, not a claim about all legal SDK ND2NZ
// strides. Unsupported views retain the existing packed-query serving path.
inline bool SeparateQuerySourceLayoutValid(const BatchedSeparateQueryBuffers &b,
    uint32_t queries, uint32_t maximumQueries = 8)
{
    if (!queries || queries > maximumQueries || !b.headCount || b.headCount > INT32_MAX ||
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
