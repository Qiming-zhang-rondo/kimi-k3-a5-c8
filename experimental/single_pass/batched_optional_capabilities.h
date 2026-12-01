#pragma once
#include "batched_kv_split_api.h"

// These additive exports are absent in older ABI2 libraries. Weak references
// keep those libraries loadable; no optional probe occurs inside Plan::Run.
#if defined(__APPLE__)
#define QSFA_OPTIONAL_MARKER __attribute__((weak_import))
#else
#define QSFA_OPTIONAL_MARKER __attribute__((weak))
#endif
extern "C" uint32_t QsfaBatchedKvSplitReduceHead4Enabled() QSFA_OPTIONAL_MARKER;
extern "C" uint32_t QsfaBatchedKvSplitTagPrefetchEnabled() QSFA_OPTIONAL_MARKER;
#undef QSFA_OPTIONAL_MARKER
namespace recent128_single_pass {
inline bool BatchedReduceHead4Enabled()
{
    return QsfaBatchedKvSplitReduceHead4Enabled != nullptr &&
        QsfaBatchedKvSplitReduceHead4Enabled() == 1;
}
inline bool BatchedTagPrefetchEnabled()
{
    return QsfaBatchedKvSplitTagPrefetchEnabled != nullptr &&
        QsfaBatchedKvSplitTagPrefetchEnabled() == 1;
}
inline const char *BatchedReductionEntry(bool head4)
{
    return head4 ? "qsfa_kv_split_reduce_head4_fp32_states" : "qsfa_kv_split_reduce_fp32_states";
}
}
