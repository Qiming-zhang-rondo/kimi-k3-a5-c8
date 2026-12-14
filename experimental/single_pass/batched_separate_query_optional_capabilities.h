#pragma once

// Additive native-S1 exports are absent in already validated ABI3 S4/S2
// libraries. The new bridge must keep loading those libraries unchanged.
#if defined(__APPLE__)
#define QSFA_NOPACK_NATIVE_EXPORT __attribute__((weak_import))
#else
#define QSFA_NOPACK_NATIVE_EXPORT __attribute__((weak))
#endif

// Weak declarations must be the FIRST declarations seen by the host bridge.
// A prior strong declaration is not weakened retroactively by Mach-O clang.
#include "batched_separate_query_api.h"
extern "C" QSFA_NOPACK_NATIVE_EXPORT uint32_t QsfaVaBReaderVersion();
#undef QSFA_NOPACK_NATIVE_EXPORT

namespace recent128_single_pass {
inline uint32_t VaBReaderVersion()
{
    return QsfaVaBReaderVersion ? QsfaVaBReaderVersion() : 0;
}
inline const char *SeparateQuerySplitEntry()
{
    return VaBReaderVersion() == 1 ? "qsfa_recent128_batched_kv_split_attention_nopack_b_reader" :
                                      "qsfa_recent128_batched_kv_split_attention_nopack";
}
inline bool SeparateQueryLargeTAvailable()
{
    return QsfaBatchedKvSplitNoPackLargeTEnabled != nullptr &&
        QsfaBatchedServingNoPackTilingBytes != nullptr &&
        QsfaBatchedServingLaunchNoPack != nullptr &&
        QsfaBatchedKvSplitNoPackLargeTEnabled() == 1 &&
        QsfaBatchedServingNoPackTilingBytes() == 72;
}
inline bool SeparateQueryServingTagPrefetchEnabled()
{
    return QsfaBatchedServingNoPackTagPrefetchEnabled != nullptr &&
        QsfaBatchedServingNoPackTagPrefetchEnabled() == 1;
}
inline uint32_t SeparateQueryServingMaxAic()
{
    if (QsfaBatchedServingNoPackMaxAic == nullptr) return 16;
    const auto limit = QsfaBatchedServingNoPackMaxAic();
    return limit > 0 && limit <= 32 ? limit : 16;
}
}
