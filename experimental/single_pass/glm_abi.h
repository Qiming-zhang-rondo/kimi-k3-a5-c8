#pragma once
#include "batched_separate_query_api.h"

extern "C" QSFA_SINGLE_PASS_EXPORT int32_t GlmLaunchFp8(
    void *stream, const BatchedSeparateQueryBuffers *s, uint32_t splits, uint32_t window);
extern "C" QSFA_SINGLE_PASS_EXPORT int32_t GlmLaunchBf16(
    void *stream, const BatchedSeparateQueryBuffers *s, uint32_t splits, uint32_t window);
extern "C" QSFA_SINGLE_PASS_EXPORT int32_t GlmLaunchBf16Early(
    void *stream, const BatchedSeparateQueryBuffers *s, uint32_t splits, uint32_t window);
