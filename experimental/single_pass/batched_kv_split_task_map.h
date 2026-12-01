#pragma once
#include <stdint.h>

// Same mapping routine in host contract tests and the separate device entry.
// It consumes the native cumulative TND input, not per-request ring bank IDs.
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define QSFA_BATCHED_MAP_INLINE __aicore__ inline
#define QSFA_BATCHED_MAP_GM __gm__
#else
#define QSFA_BATCHED_MAP_INLINE inline
#define QSFA_BATCHED_MAP_GM
#endif

namespace recent128_single_pass {
struct BatchedKvSplitQuery {
    int32_t batch;
    uint32_t localQuery;
    bool valid;
};

QSFA_BATCHED_MAP_INLINE BatchedKvSplitQuery MapBatchedKvSplitQuery(
    QSFA_BATCHED_MAP_GM const int32_t *cumulative, uint32_t batches,
    uint32_t queries, uint32_t globalRow)
{
    BatchedKvSplitQuery result{-1,0,false};
    if (!cumulative || !batches || !queries || globalRow >= queries) return result;
    int64_t begin = 0;
    bool cumulativeValid = true;
    for (uint32_t batch = 0; batch < batches; ++batch) {
        const int64_t end = cumulative[batch];
        if (end < begin || end > queries) cumulativeValid = false;
        if (globalRow >= begin && globalRow < end) {
            result.batch = static_cast<int32_t>(batch);
            result.localQuery = static_cast<uint32_t>(globalRow - begin);
        }
        begin = end;
    }
    result.valid = cumulativeValid && result.batch >= 0;
    return result;
}

QSFA_BATCHED_MAP_INLINE bool BatchedKvSplitHasSelectedPrefix(
    QSFA_BATCHED_MAP_GM const int32_t *selected, uint32_t queries,
    uint32_t globalRow, uint32_t splitColumnBegin)
{
    if (!selected || globalRow >= queries || splitColumnBegin >= 2048) return false;
    // The real TopK contract is valid nonnegative IDs followed by -1. Thus
    // the first -1 at a split's start proves the WHOLE split is empty; token
    // IDs are not offset or reconstructed. Keep the full GLOBAL row stride.
    return selected[static_cast<uint64_t>(globalRow) * 2048 + splitColumnBegin] != -1;
}
}

#undef QSFA_BATCHED_MAP_INLINE
#undef QSFA_BATCHED_MAP_GM
