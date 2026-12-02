#pragma once
#include <stdint.h>

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
#define QSFA_SEPARATE_Q_INLINE __aicore__ inline
#else
#define QSFA_SEPARATE_Q_INLINE inline
#endif
namespace recent128_single_pass {
// Native TND query offset is measured in the hypothetical merged D576,
// G64 tensor even when raw NoPE/RoPE are read from different source strides.
QSFA_SEPARATE_Q_INLINE uint32_t GlobalQueryRowFromMergedOffset(uint64_t mergedOffset)
{
    return static_cast<uint32_t>(mergedOffset / (64U * 576U));
}
struct SeparateQueryCopyOffsets {
    uint64_t queryOffset;
    uint64_t ropeOffset;
    uint32_t ropeL1OffsetElements;
};
// Inputs are BF16 ELEMENT strides. Full 64-head source groups are validated
// by the separate host launch/bridge; no local request row is used here.
QSFA_SEPARATE_Q_INLINE SeparateQueryCopyOffsets MakeSeparateQueryOffsets(
    uint32_t globalRow, uint32_t headBegin, uint64_t queryTokenStride,
    uint64_t queryHeadStride, uint64_t ropeTokenStride,
    uint64_t ropeHeadStride, uint32_t rows = 64)
{
    return {static_cast<uint64_t>(globalRow) * queryTokenStride +
                static_cast<uint64_t>(headBegin) * queryHeadStride,
            static_cast<uint64_t>(globalRow) * ropeTokenStride +
                static_cast<uint64_t>(headBegin) * ropeHeadStride,
            512U * ((rows + 15U) & ~15U)};
}
}
#undef QSFA_SEPARATE_Q_INLINE
