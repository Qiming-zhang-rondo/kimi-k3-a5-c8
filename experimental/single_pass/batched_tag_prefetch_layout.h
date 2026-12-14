#pragma once
#include <stdint.h>

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define QSFA_TAG_LAYOUT_INLINE __aicore__ inline
#else
#define QSFA_TAG_LAYOUT_INLINE inline
#endif

namespace recent128_single_pass {
// Each int64 array starts on a 32B boundary. Rounding the physical window
// outward adds at most three entries on each side: <=132 entries in total.
static constexpr uint32_t kBatchedTagPrefetchWords = 132;
struct BatchedTagPrefetchLayout {
    int64_t firstToken = 0;
    int64_t firstSlot = 0;
    uint32_t tokenOffset = 0;
    uint32_t firstWords = 0;
    uint32_t secondWords = 0;
    bool valid = false;
};

QSFA_TAG_LAYOUT_INLINE BatchedTagPrefetchLayout MakeBatchedTagPrefetchLayout(
    int64_t position, int64_t capacity)
{
    BatchedTagPrefetchLayout result;
    if (position < 0 || capacity < 128 || capacity % 128 != 0) return result;
    result.firstToken = position >= 127 ? position - 127 : 0;
    const int64_t firstSlot = result.firstToken % capacity;
    result.tokenOffset = static_cast<uint32_t>(firstSlot % 4);
    result.firstSlot = firstSlot - result.tokenOffset;
    const uint32_t count = static_cast<uint32_t>(position - result.firstToken + 1);
    const uint32_t words = (count + result.tokenOffset + 3) & ~uint32_t(3);
    const int64_t beforeWrap = capacity - result.firstSlot;
    result.firstWords = beforeWrap < words ? static_cast<uint32_t>(beforeWrap) : words;
    result.secondWords = words - result.firstWords;
    result.valid = true;
    return result;
}
}

#undef QSFA_TAG_LAYOUT_INLINE
