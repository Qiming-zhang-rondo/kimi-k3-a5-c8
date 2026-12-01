#pragma once
#include "batched_serving_api.h"
#include "kv_split_tiling.h"

// Separate ABI2 entry. The 160-byte pointer descriptor is retained, but its
// tiling/workspace contract is SplitTiling/112B rather than ABI1 Tiling/72B.
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitAbiVersion();
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitBuffersBytes();
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitTilingBytes();
// Optional additive capability marker; buffers/tiling ABI2 remain unchanged.
extern "C" QSFA_SINGLE_PASS_EXPORT uint32_t QsfaBatchedKvSplitTagPrefetchEnabled();
extern "C" QSFA_SINGLE_PASS_EXPORT int32_t QsfaBatchedKvSplitLaunch(
    void *stream, const BatchedServingBuffers *buffers, uint32_t aicCount,
    uint32_t ringCapacity, uint32_t pools, uint32_t queries, uint32_t splits);

#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 0
namespace recent128_single_pass {
inline uint32_t BatchedKvSplitCount(uint32_t queries)
{
    if (!queries) throw std::invalid_argument("Batched split requires nonzero T");
    return queries <= 4 ? 4 : queries <= 8 ? 2 : 1;
}

inline SplitTiling MakeBatchedKvSplitTiling(uint32_t queries, uint32_t batches,
    uint32_t keys, uint32_t tableColumns, uint32_t splits, float scale)
{
    if (!batches || !tableColumns || tableColumns > keys / 128 ||
        (splits != 2 && splits != 4) || !queries || queries > 16 / splits)
        throw std::invalid_argument("Batched split requires S2/4, T*S<=16 and valid B/table");
    auto result = MakeSplitTiling(queries, keys, splits, scale, false);
    result.baseParams.batchSize = batches;
    result.baseParams.maxBlockNumPerBatch = tableColumns;
    return result;
}
}
#endif
