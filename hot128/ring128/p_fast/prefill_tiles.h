#pragma once
// Private to the fixed-history, separate-query S1 instantiation. No new UB,
// workspace, cross-core events or output format. Also used by the host tests.
#include <stdint.h>
namespace hot128_prefill {
constexpr uint32_t WIDTH = 2048, TILE = 128;

// The QLI contract is an unsorted prefix of token IDs followed by -1.
// Never use token values to infer position / sort order. All three cores
// see the same immutable *global* TND row (qcum is cumulative after DSACP).
// Keep the existing final-partial-tile softmax and V masking unchanged.
__aicore__ inline uint32_t End(const __gm__ int32_t *indices,
    const __gm__ uint8_t *valid, uint32_t rows, uint64_t row, uint32_t bound)
{
    if (row >= rows || !bound || bound > WIDTH || !valid[row]) return 0;
    const __gm__ int32_t *ids = indices + row * WIDTH;
    uint32_t last = (bound - 1) / TILE;
    if (ids[last * TILE] >= 0) return bound;
    // last is known empty, find the first empty tile. Includes empty rows.
    uint32_t lo = 0;
    while (lo < last) {
        const uint32_t mid = (last + lo) >> 1;
        if (ids[mid * TILE] >= 0) lo = mid + 1;
        else last = mid;
    }
    return lo * TILE;
}

// Only the partial tile needs this search. AIV Vec1 consumes the preceding
// tile, so its row comes from its own RunInfo, never the current Vec0 cache.
template<class Indices>
__aicore__ inline uint32_t Valid(Indices &ids, uint64_t base, uint32_t size)
{
    if (!size || ids.GetValue(base + size - 1) >= 0) return size;
    uint32_t lo = 0, hi = size - 1;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (ids.GetValue(base + mid) >= 0) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Page size and packed stride are fixed by the BatchedServing ABI.
// Preserve the native pair's physical ordering even for two hot IDs.
template<class Table>
__aicore__ inline void Pair(Table &pages, uint64_t tableRow,
    int64_t id0, int64_t id1, int64_t &addr0, int64_t &addr1)
{
    addr0 = addr1 = -1;
    int64_t page0 = -1;
    if (id0 >= 0) {
        page0 = pages.GetValue(tableRow + (id0 >> 7));
        addr0 = (page0 * 128 + (id0 & 127)) * 400;
    }
    if (id1 >= 0) {
        const int64_t page1 = (id0 >= 0 && (id0 >> 7) == (id1 >> 7))
            ? page0 : pages.GetValue(tableRow + (id1 >> 7));
        addr1 = (page1 * 128 + (id1 & 127)) * 400;
    }
}
} // namespace hot128_prefill
