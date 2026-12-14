/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kv_quant_sparse_flash_attention_service_vector_mla.h
 * \brief
 */
#ifndef RECENT128_C4_SPARSE_FLASH_ATTENTION_SERVICE_VECTOR_MLA_H
#define RECENT128_C4_SPARSE_FLASH_ATTENTION_SERVICE_VECTOR_MLA_H

#ifndef QSFA_RECENT_BATCHED
#define QSFA_RECENT_BATCHED 0
#endif
#ifndef QSFA_RECENT_ROUTE_HOT
#define QSFA_RECENT_ROUTE_HOT 0
#endif
#ifndef QSFA_RECENT_ROUTE_FAST_PAIR
#define QSFA_RECENT_ROUTE_FAST_PAIR 0
#endif
#ifndef QSFA_RECENT_EARLY_HOT
#define QSFA_RECENT_EARLY_HOT 0
#endif
#ifndef GLM_B_GROUPED_META
#define GLM_B_GROUPED_META 0
#endif
#ifndef GLM_B_OVERLAP_HOT
#define GLM_B_OVERLAP_HOT 0
#endif
#if GLM_B_OVERLAP_HOT && (!QSFA_RECENT_EARLY_HOT || GLM_FP8_RECENT)
#error "GLM BF16 overlap requires early, independent hot NZ writes"
#endif
#ifndef GLM_B_COALESCE_ROPE
#define GLM_B_COALESCE_ROPE 0
#endif
#if GLM_B_COALESCE_ROPE && GLM_FP8_RECENT
#error "GLM BF16 coalesced RoPE requires a BF16 ring"
#endif
#ifndef GLM_B_SPARSE_ROWS
#define GLM_B_SPARSE_ROWS 0
#endif
#ifndef QSFA_RECENT_KV_SPLIT
#define QSFA_RECENT_KV_SPLIT 0
#endif
#ifndef QSFA_BATCHED_PREFETCH_TAGS
#define QSFA_BATCHED_PREFETCH_TAGS 0
#endif
#if QSFA_BATCHED_PREFETCH_TAGS
#if !QSFA_RECENT_BATCHED
#error "Tag-prefetch candidate is restricted to an additive batched serving entry"
#endif
#include "../batched_tag_prefetch_layout.h"
#endif
#include "../load_tile_config.h"

// Experimental single-pass Recent128 candidate, derived from the matched C4 source
// exported at 42178380e76cbe3b10605e2c10cf17c0135b8a0e. Not SDK/device validated.
// The original C4 gather/dequant and shared attention pipeline are preserved.
// Hot BF16 rows replace decoded rows before QK/PV, not final attention outputs.
// Initial scope: B1, BF16 Q, packed int8 MXFP4 D512/R64, PA page128,
// sparseBlockSize1, original TopK order/valid-prefix contract, W128.
#include <limits>
#include "../../../native_c4_source/source/ascendc/kv_quant_sparse_flash_attention/arch35/kv_quant_sparse_flash_attention_common_arch35.h"
#include "kernel_operator_list_tensor_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "lib/matmul_intf.h"
#if __has_include("common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h")
#include "common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h"
#elif __has_include("common/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h")
#include "common/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h"
#else
#include "../../../native_c4_source/source/ascendc/common/op_kernel/arch35/vf/vf_mul_sel_softmaxflashv2_cast_nz_sfa.h"
#endif
#if __has_include("common/op_kernel/arch35/vf/vf_flashupdate_new.h")
#include "common/op_kernel/arch35/vf/vf_flashupdate_new.h"
#elif __has_include("common/arch35/vf/vf_flashupdate_new.h")
#include "common/arch35/vf/vf_flashupdate_new.h"
#else
#include "../../../native_c4_source/source/ascendc/common/op_kernel/arch35/vf/vf_flashupdate_new.h"
#endif

using namespace AscendC;
using namespace FaVectorApi;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace matmul;

namespace BaseApi {

// Per-row UB destination distance. Keep packed400 unchanged in GM. In
// the FP8 TU each hot row owns the same slot as the skipped cold row.
// 512 E4M3FN + 4 float scales + 16 padding = 17 aligned blocks.
static constexpr uint32_t kGlmRowBytes = GLM_FP8_RECENT ? 544 : 416;
static constexpr uint32_t kGlmRowBlocks = kGlmRowBytes / 32;
static_assert(kGlmRowBytes <= QSFA_RECENT_INPUT_ROW_BYTES, "short gather buffer");

TEMPLATES_DEF
class Recent128QSFAVectorService {
public:
    // BUFFER的字节数
    static constexpr uint32_t BUFFER_SIZE_BYTE_32B = 32;
    /* =================编译期常量的基本块信息================= */
    static constexpr uint32_t s1BaseSize = 64;
    static constexpr uint32_t s2BaseSize = 128;
    static constexpr uint32_t vec1Srcstride = (s1BaseSize >> 1) + 1;
    static constexpr uint32_t dVTemplateType = 512;
    static constexpr uint32_t qsfaDTemplateAlign64 = Align64Func(dVTemplateType);
    static constexpr uint32_t dVTemplateTypeInput = QSFA_RECENT_INPUT_ROW_BYTES;
    static constexpr float R0 = 1.0f;
    static constexpr uint64_t SYNC_SINKS_BUF_FLAG = 6;

    // ==================== Functions ======================
    __aicore__ inline Recent128QSFAVectorService() {};
    __aicore__ inline void InitVecBlock(TPipe *pipe, const KvQuantSparseFlashAttentionTilingDataMla *__restrict tiling,
        CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths)
    {
        if ASCEND_IS_AIV {
            tilingData = tiling;
            tPipe = pipe;
#if QSFA_RECENT_KV_SPLIT
            kvSplitTaskId = static_cast<uint32_t>(aicIdx);
#endif
            if (actualSeqLengths != nullptr) {
                actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengths);
            }
            if (actualSeqLengthsQ != nullptr) {
                cuSeqlensQGm.SetGlobalBuffer((__gm__ int32_t *)actualSeqLengthsQ);
            }

            this->InitCubeVecSharedParams(sharedParams, aicIdx, subBlockIdx);
            this->GetExtremeValue(this->negativeFloatScalar);
        }
    }

    // Called after ordinary Init and before Process. No extra tiling fields;
    // the prototype host/device POD is standalone ABI1, not installed ABI.
    // B1 ring: slot=absolute_token % capacity; tags[slot] must equal that token.
    // queryPositions[q] is the inclusive absolute query token position.
    __aicore__ inline void InitRecentHot(__gm__ uint8_t *hotLatent,
        __gm__ uint8_t *hotRope, __gm__ uint8_t *ringTags,
        __gm__ uint8_t *queryPositions, int64_t ringCapacity, int64_t window)
    {
        static_assert(std::is_same<Q_T, bfloat16_t>::value,
            "Recent128 initial candidate requires BF16 query/hot tensors");
        static_assert(std::is_same<KV_T, int8_t>::value,
            "Recent128 initial candidate requires packed int8 MXFP4 cache");
        recentEnabled = hotLatent != nullptr && hotRope != nullptr &&
            ringTags != nullptr && queryPositions != nullptr &&
            ringCapacity >= 128 && window == 128;
        recentRingCapacity = ringCapacity;
        recentWindow = window;
        if (!recentEnabled) {
            return;
        }
#if GLM_FP8_RECENT
        recentFp8Gm.SetGlobalBuffer((__gm__ KV_T *)hotLatent);
#else
        recentLatentGm.SetGlobalBuffer((__gm__ Q_T *)hotLatent);
#endif
        recentRopeGm.SetGlobalBuffer((__gm__ Q_T *)hotRope);
        recentTagsGm.SetGlobalBuffer((__gm__ int64_t *)ringTags);
        recentPositionsGm.SetGlobalBuffer((__gm__ int64_t *)queryPositions);
        recentVToMte2 = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
#if !QSFA_RECENT_EARLY_HOT || GLM_B_OVERLAP_HOT
        recentMte2ToMte3 = GetTPipePtr()->AllocEventID<HardEvent::MTE2_MTE3>();
#endif
    }

#if QSFA_RECENT_BATCHED
    // Additive serving entry only. The legacy fifteen-pointer ABI is unchanged.
    __aicore__ inline void InitServingBatch(__gm__ uint8_t *requestBanks,
        __gm__ uint8_t *requestEpochs, __gm__ uint8_t *ringEpochs,
        __gm__ uint8_t *queryValid, __gm__ uint8_t *faults,
        uint32_t pools, uint32_t queries)
    {
        recentRequestBanksGm.SetGlobalBuffer((__gm__ int32_t *)requestBanks);
        recentRequestEpochsGm.SetGlobalBuffer((__gm__ int64_t *)requestEpochs);
        recentEpochTagsGm.SetGlobalBuffer((__gm__ int64_t *)ringEpochs);
        recentQueryValidGm.SetGlobalBuffer((__gm__ uint8_t *)queryValid);
        recentFaultsGm.SetGlobalBuffer((__gm__ int32_t *)faults);
        recentServingPools = pools;
        recentServingQueries = queries;
#if GLM_B_GROUPED_META
        // 32B each for valid, sticky-fault scratch, position, bank and epoch.
        tPipe->InitBuffer(recentServingMeta, 5 * 32);
#else
        tPipe->InitBuffer(recentServingMeta, 64);
#endif
#if QSFA_BATCHED_PREFETCH_TAGS
        // Dedicated storage; never alias KV tiles or the scalar fault buffer.
        tPipe->InitBuffer(recentServingTagCache,
            2 * recent128_single_pass::kBatchedTagPrefetchWords * sizeof(int64_t));
#endif
        recentMetaMte2S = tPipe->AllocEventID<HardEvent::MTE2_S>();
        recentMetaSMte2 = tPipe->AllocEventID<HardEvent::S_MTE2>();
        recentMetaSMte3 = tPipe->AllocEventID<HardEvent::S_MTE3>();
        recentMetaMte3S = tPipe->AllocEventID<HardEvent::MTE3_S>();
    }
#endif
    // 初始化LocalTensor
    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo);
#if QSFA_RECENT_KV_SPLIT
    // New split entry owns this workspace; it is not the old one-byte ABI1
    // placeholder. Host validates Q*S tasks and every byte offset beforehand.
    __aicore__ inline void InitKvSplitWorkspace(__gm__ uint8_t *workspace)
    {
        const auto &split = tilingData->splitParams;
        kvSplitCount = split.splitCount;
        kvSplitColumns = tilingData->baseParams.sparseBlockCount / kvSplitCount;
        kvSplitColumnBegin = (kvSplitTaskId % kvSplitCount) * kvSplitColumns;
        kvSplitOutputGm.SetGlobalBuffer(
            (__gm__ float *)(workspace + split.partialOutputOffsetBytes));
        softmaxMaxGm.SetGlobalBuffer(
            (__gm__ float *)(workspace + split.partialMaximumOffsetBytes));
        softmaxSumGm.SetGlobalBuffer(
            (__gm__ float *)(workspace + split.partialSumOffsetBytes));
    }

    __aicore__ inline void InitEmptyKvSplit(const ConstInfo &constInfo)
    {
        const uint64_t row = static_cast<uint64_t>(kvSplitTaskId) * s1BaseSize +
            constInfo.subBlockIdx * (s1BaseSize / CV_RATIO);
        matmul::InitOutput<float>(kvSplitOutputGm[row * dVTemplateType],
            (s1BaseSize / CV_RATIO) * dVTemplateType, 0.0f);
        // Empty pieces have zero mass. The independent reducer must gate by
        // sum>0 before taking exponent differences; max=0 matches native stats.
        matmul::InitOutput<float>(softmaxMaxGm[row], s1BaseSize / CV_RATIO, 0.0f);
        matmul::InitOutput<float>(softmaxSumGm[row], s1BaseSize / CV_RATIO, 0.0f);
    }
#if QSFA_RECENT_BATCHED
    __aicore__ inline void ValidateBatchedKvSplitQuery(uint32_t globalRow, bool mapped)
    {
        // A valid query without a real TND owner is a contract failure, not
        // a normal empty/padding row. Preserve the serving sticky fault path.
        if (globalRow < recentServingQueries && !mapped &&
            ReadServingScalar(recentQueryValidGm, globalRow) != 0) {
            recentServingRow = globalRow;
            MarkServingFault();
        }
    }
#endif
#endif
    // 初始化attentionOutGM
    __aicore__ inline void CleanOutput(__gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
        __gm__ uint8_t *softmaxSum, ConstInfo &constInfo);
    __aicore__ inline void InitGlobalBuffer(__gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *sparseIndices,
        __gm__ uint8_t *blockTable);
    __aicore__ inline void InitOutputSingleCore(ConstInfo &constInfo);
    __aicore__ inline void ProcessVec0(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void ProcessVec1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
        Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo);
    using mm2ResPos = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    __aicore__ inline void ProcessVec2(mm2ResPos &bmm2ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo);

private:
    __aicore__ inline void ProcessVec1SoftmaxDispatchQSFA(LocalTensor<Q_T> &stage1CastTensor,
        LocalTensor<T> &mmRes, LocalTensor<float> &sumUb, LocalTensor<float> &maxUb,
        LocalTensor<T> &apiTmpBuffer, RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void ProcessSparseKv(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CalSparseCalSize(const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline int64_t GetkeyOffset(int64_t s2Idx, const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void GetRealCmpS2Idx(int64_t &token0Idx, int64_t &token1Idx, int64_t s2IdxInBase,
        const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline int64_t CalcSparseValidRows(const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CopyInKvNotSparse(LocalTensor<KV_T> kvMergUb, int64_t v0Loop, int64_t dealRow,
        int64_t s2StartIdx, const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline uint32_t CopyInKvSparse(LocalTensor<KV_T> kvInUb , int64_t startRow, int64_t token0Idx,
        int64_t token1Idx, const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void DequantKv(LocalTensor<Q_T> antiKvTensorAsB16, LocalTensor<KV_T> srcTensor, int64_t dealRow,
        ConstInfo &constInfo);
    __aicore__ inline void CopyOutKvUb2L1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        LocalTensor<Q_T> antiKvTensorAsB16, int64_t dealRow, int64_t s2StartIdx,
        const RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void CopyOutKvUb2Gm(Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
        LocalTensor<Q_T> antiKvTensorAsB16, int64_t dealRow, int64_t s2StartIdx, const RunInfo &runInfo,
        ConstInfo &constInfo);
    __aicore__ inline void CopyOutMrgeResult(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
        int64_t mte2Size, int64_t mte3Size, int64_t s2keyOffset, int64_t mergeMte3Idx, const RunInfo &runInfo);
    __aicore__ inline void CopyInSingleKv(LocalTensor<KV_T> kvInUb, int64_t startRow,
        int64_t keyOffset, uint32_t combineBytes);
    /* VEC2_RES_T 表示bmm2ResUb当前的类型，VEC2_RES_T = Q_T那么不需要做Cast。另外，无效行场景当前默认需要做Cast */
    using VEC2_RES_T = T;
    template <typename VEC2_RES_T>
    __aicore__ inline void Bmm2DataCopyOut(RunInfo &runInfo, ConstInfo &constInfo,
        LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, int64_t qsfaVec2CalcSize = 0);
    template <typename VEC2_RES_T>
    __aicore__ inline void CopyOutAttentionOut(
        RunInfo &runInfo, ConstInfo &constInfo, LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx,
        int64_t qsfaVec2CalcSize);
    __aicore__ inline void SoftmaxInitBuffer();
    __aicore__ inline void CopyFALseToGm(RunInfo &runInfo, ConstInfo &constInfo);
    __aicore__ inline void InitCubeVecSharedParams(CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx);
    __aicore__ inline void ComputeNeedInitQSFA(CVSharedParams &sharedParams) const;
    __aicore__ inline void GetExtremeValue(T &negativeScalar);

    // The C4 pair loader may swap logical tokens to coalesce physical DMA.
    // Track exactly that produced row order; never assume original TopK order.
#if !QSFA_RECENT_ROUTE_FAST_PAIR
    int64_t recentTileTokens[QSFA_RECENT_LOAD_ROWS];
#endif
    bool recentEnabled = false;
    int64_t recentRingCapacity = 0;
    int64_t recentWindow = 0;
#if GLM_FP8_RECENT
    GlobalTensor<KV_T> recentFp8Gm;
    __aicore__ inline void StageFp8(LocalTensor<KV_T> tile, int64_t row, int64_t slot)
    {
        // VECIN queue ownership is acquired before gathering, MTE2 -> V
        // is provided by the same EnQue/DeQue as for cold pairs.
        DataCopy(tile[row * kGlmRowBytes], recentFp8Gm[slot * kGlmRowBytes], kGlmRowBytes);
    }
#else
    GlobalTensor<Q_T> recentLatentGm;
#endif
    GlobalTensor<Q_T> recentRopeGm;
    GlobalTensor<int64_t> recentTagsGm;
    GlobalTensor<int64_t> recentPositionsGm;
#if QSFA_RECENT_BATCHED
    GlobalTensor<int32_t> recentRequestBanksGm;
    GlobalTensor<int64_t> recentRequestEpochsGm;
    GlobalTensor<int64_t> recentEpochTagsGm;
    GlobalTensor<uint8_t> recentQueryValidGm;
    GlobalTensor<int32_t> recentFaultsGm;
    TBuf<TPosition::VECCALC> recentServingMeta;
    TEventID recentMetaMte2S, recentMetaSMte2, recentMetaSMte3, recentMetaMte3S;
    uint32_t recentServingPools = 0, recentServingQueries = 0;
    int64_t recentServingRow = -1, recentServingBank = -1, recentServingEpoch = -1;
#if QSFA_BATCHED_PREFETCH_TAGS
    TBuf<TPosition::VECCALC> recentServingTagCache;
    recent128_single_pass::BatchedTagPrefetchLayout recentTagLayout;
    bool recentTagsReady = false;
    __aicore__ inline void PrefetchServingTags()
    {
        // This cache is refreshed within EVERY kernel invocation and query.
        // Lazy initialization leaves all-cold pieces without tag DMA overhead.
        if (recentTagsReady) return;
        recentTagLayout = recent128_single_pass::MakeBatchedTagPrefetchLayout(
            recentQueryPosition, recentRingCapacity);
        if (!recentTagLayout.valid) return;
        auto local = recentServingTagCache.template Get<int64_t>();
        constexpr uint32_t stride = recent128_single_pass::kBatchedTagPrefetchWords;
        const int64_t bankStart = recentServingBank * recentRingCapacity;
        SetFlag<HardEvent::S_MTE2>(recentMetaSMte2);
        WaitFlag<HardEvent::S_MTE2>(recentMetaSMte2);
        DataCopyExtParams copy{};
        copy.blockCount = 1;
        copy.blockLen = recentTagLayout.firstWords * sizeof(int64_t);
        DataCopyPadExtParams<int64_t> pad{};
        pad.isPad = false;
        DataCopyPad(local, recentTagsGm[bankStart + recentTagLayout.firstSlot], copy, pad);
        DataCopyPad(local[stride], recentEpochTagsGm[bankStart + recentTagLayout.firstSlot], copy, pad);
        if (recentTagLayout.secondWords != 0) {
            copy.blockLen = recentTagLayout.secondWords * sizeof(int64_t);
            DataCopyPad(local[recentTagLayout.firstWords], recentTagsGm[bankStart], copy, pad);
            DataCopyPad(local[stride + recentTagLayout.firstWords], recentEpochTagsGm[bankStart], copy, pad);
        }
        SetFlag<HardEvent::MTE2_S>(recentMetaMte2S);
        WaitFlag<HardEvent::MTE2_S>(recentMetaMte2S);
        recentTagsReady = true;
    }
#endif
#if GLM_B_GROUPED_META
    // Four independent, tiny GM reads need a single MTE2 -> S join. Give
    // every padded copy its own 32B block. Block 1 is reserved for faults.
    template <typename M>
    __aicore__ inline void QueueServingWord(GlobalTensor<M> &gm, uint64_t index, uint32_t block)
    {
        auto local = recentServingMeta.template Get<M>();
        DataCopyExtParams copy{};
        copy.blockCount = 1;
        copy.blockLen = sizeof(M);
        DataCopyPadExtParams<M> pad{};
        pad.isPad = false;
        DataCopyPad(local[block * (32 / sizeof(M))], gm[index], copy, pad);
    }

    __aicore__ inline void ReadBQueryMeta(uint64_t row, uint64_t batch)
    {
        // The batched Split-KV scheduler already checked the TND owner and
        // query bounds. Keep the fresh validity read on every invocation.
        QueueServingWord(recentQueryValidGm, row, 0);
        QueueServingWord(recentPositionsGm, row, 2);
        QueueServingWord(recentRequestBanksGm, batch, 3);
        QueueServingWord(recentRequestEpochsGm, batch, 4);
        SetFlag<HardEvent::MTE2_S>(recentMetaMte2S);
        WaitFlag<HardEvent::MTE2_S>(recentMetaMte2S);
        recentRouteActive = recentServingMeta.template Get<uint8_t>().GetValue(0) != 0;
        recentQueryPosition = recentServingMeta.template Get<int64_t>().GetValue(2 * 4);
        recentServingBank = recentServingMeta.template Get<int32_t>().GetValue(3 * 8);
        recentServingEpoch = recentServingMeta.template Get<int64_t>().GetValue(4 * 4);
        SetFlag<HardEvent::S_MTE2>(recentMetaSMte2);
        WaitFlag<HardEvent::S_MTE2>(recentMetaSMte2);
    }
#endif
    template <typename M>
    __aicore__ inline M ReadServingScalar(GlobalTensor<M> &gm, uint64_t index)
    {
        // Fresh GM->UB reads avoid reusing scalar-DCache metadata on replay.
        auto local = recentServingMeta.template Get<M>();
        DataCopyExtParams copy{};
        copy.blockCount = 1; copy.blockLen = sizeof(M);
        DataCopyPadExtParams<M> pad{};
        pad.isPad = false;
        DataCopyPad(local, gm[index], copy, pad);
        SetFlag<HardEvent::MTE2_S>(recentMetaMte2S);
        WaitFlag<HardEvent::MTE2_S>(recentMetaMte2S);
        const M result = local.GetValue(0);
        SetFlag<HardEvent::S_MTE2>(recentMetaSMte2);
        WaitFlag<HardEvent::S_MTE2>(recentMetaSMte2);
        return result;
    }
    __aicore__ inline void MarkServingFault()
    {
        if (recentServingRow < 0 || recentServingRow >= recentServingQueries) return;
        auto local = recentServingMeta.template Get<int32_t>()[8];
        local.SetValue(0, 1);
        SetFlag<HardEvent::S_MTE3>(recentMetaSMte3);
        WaitFlag<HardEvent::S_MTE3>(recentMetaSMte3);
        DataCopyExtParams copy{};
        copy.blockCount = 1; copy.blockLen = sizeof(int32_t);
        DataCopyPad(recentFaultsGm[recentServingRow], local, copy);
        SetFlag<HardEvent::MTE3_S>(recentMetaMte3S);
        WaitFlag<HardEvent::MTE3_S>(recentMetaMte3S);
    }
#endif
    TEventID recentVToMte2;
    TEventID recentMte2ToMte3;
#if !QSFA_RECENT_ROUTE_FAST_PAIR
    __aicore__ inline void OverlayRecentHotRows(LocalTensor<Q_T> kvNz,
        int64_t rows, const RunInfo &runInfo, const ConstInfo &constInfo);
#endif
#if QSFA_RECENT_ROUTE_HOT
    bool recentRouteActive = false;
    int64_t recentQueryPosition = -1;
    int64_t recentQueryFirst = 0;
    int64_t recentTileSlots[QSFA_RECENT_LOAD_ROWS];
    uint32_t recentHotMask = 0;
#if GLM_B_SPARSE_ROWS
    // Record rows at routing time. Keep the mask for the C4 vector decoder.
    static_assert(QSFA_RECENT_ROUTE_FAST_PAIR && !GLM_FP8_RECENT, "BF16 fast pair only");
    uint8_t recentHotRows[QSFA_RECENT_LOAD_ROWS];
    uint32_t recentHotCount = 0;
    __aicore__ inline void RecordBHotRow(uint32_t row, int64_t slot)
    {
        recentTileSlots[row] = slot;
        recentHotRows[recentHotCount++] = static_cast<uint8_t>(row);
        recentHotMask |= uint32_t(1) << row;
    }
#endif
    __aicore__ inline void PrepareRecentQuery(const RunInfo &runInfo, const ConstInfo &constInfo);
    __aicore__ inline int64_t ResolveRecentHotSlot(int64_t token);
    __aicore__ inline void ReadRecentHotRows(LocalTensor<Q_T> kvNz, int64_t rows);
    __aicore__ inline void WaitRecentHotRows();
    __aicore__ inline void DequantKvRouted(LocalTensor<Q_T> kvNz, LocalTensor<KV_T> packed,
        int64_t rows, ConstInfo &constInfo);
#endif

    TPipe *tPipe;
    const KvQuantSparseFlashAttentionTilingDataMla *__restrict tilingData;

    GlobalTensor<OUTPUT_T> attentionOutGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<int32_t> SparseIndicesGm;
    GlobalTensor<int32_t> blockTableGm;
    GlobalTensor<int32_t> cuSeqlensQGm;
    GlobalTensor<int32_t> actualSeqLengthsKVGm;
    GlobalTensor<float> softmaxMaxGm;
    GlobalTensor<float> softmaxSumGm;
#if QSFA_RECENT_KV_SPLIT
    uint32_t kvSplitTaskId = 0;
    uint32_t kvSplitCount = 1;
    uint32_t kvSplitColumns = 0;
    uint32_t kvSplitColumnBegin = 0;
    GlobalTensor<float> kvSplitOutputGm;
#endif

    TBuf<> commonTBuf; // common的复用空间
    TBuf<> lseBuf;
    LocalTensor<float> lseUb;
    TQue<QuePosition::VECOUT, 1> stage1OutQue[2]; // 2份表示可能存在pingpong
    TQue<QuePosition::VECIN, QSFA_RECENT_INPUT_BUFFERS> stage0InQue;
    TQue<QuePosition::VECOUT, QSFA_RECENT_OUTPUT_BUFFERS> stage0OutQue;
    TBuf<> stage2OutBuf;
    TEventID mte3ToVId[2]; // 存放MTE3_V的eventId, 2份表示可能存在pingpong
    TEventID vToMte3Id[2]; // 存放V_MTE3的eventId, 2份表示可能存在pingpong
    TEventID mte3ToVLseOutId; // 存放MTE3_V的eventId, 用于LSE拷出阶段的同步
    TEventID vToMte3LseOutId; // 存放V_MTE3的eventId, 用于LSE拷出阶段的同步
    TBuf<> softmaxMaxBuf[2];
    TBuf<> softmaxSumBuf[2];
    TBuf<> softmaxExpBuf[2];

    T negativeFloatScalar;
    uint32_t maxBlockNumPerBatch;
    uint32_t blockSize;
    int64_t qsfaSparseCalSize;
    int64_t sparseS2Start;
    int64_t sparseS2End;
};


TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::GetRealCmpS2Idx(int64_t &token0Idx, int64_t &token1Idx,
    int64_t s2IdxInBase, const RunInfo &runInfo, ConstInfo &constInfo)
{
    int64_t topkBS1Idx = 0;
    if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
        uint64_t actualSeqQPrefixSum = runInfo.boIdx == 0 ? 0 : cuSeqlensQGm.GetValue(runInfo.boIdx - 1);
        topkBS1Idx += (actualSeqQPrefixSum + runInfo.s1oIdx) * constInfo.sparseBlockCount; // T, N2(1), K
    } else {
        topkBS1Idx += runInfo.boIdx * constInfo.s1Size * constInfo.sparseBlockCount +
            runInfo.s1oIdx * constInfo.sparseBlockCount; // B, S1, N2(1), K
    }

    int64_t qsfaCmpS2LoopCnt = runInfo.s2LoopCount;
    int64_t qsfaTopkIdx = s2IdxInBase + qsfaCmpS2LoopCnt * constInfo.s2BaseSize;
#if QSFA_RECENT_KV_SPLIT
    // A split selects COLUMNS of the original TopK row, never offsets the
    // token IDs themselves. Keep sparseBlockCount as the full row stride.
    qsfaTopkIdx += kvSplitColumnBegin;
#endif

    if (unlikely(qsfaTopkIdx >= constInfo.sparseBlockCount)) {
        token0Idx = -1;
    } else {
        token0Idx = SparseIndicesGm.GetValue(topkBS1Idx + qsfaTopkIdx)
#if !QSFA_RECENT_KV_SPLIT
            + runInfo.s2StartIdx
#endif
            ;
    }
    qsfaTopkIdx += 1;
    if (unlikely((qsfaTopkIdx >= constInfo.sparseBlockCount) || (s2IdxInBase + 1 >= sparseS2End))) {
        token1Idx = -1;
    } else {
        token1Idx = SparseIndicesGm.GetValue(topkBS1Idx + qsfaTopkIdx)
#if !QSFA_RECENT_KV_SPLIT
            + runInfo.s2StartIdx
#endif
            ;
    }
}

// 统计当前s2块内有效(-1前)的topk索引数, 用于屏蔽未拷贝的陈旧score列
TEMPLATES_DEF_NO_DEFAULT __aicore__ inline int64_t Recent128QSFAVectorService<TEMPLATE_ARGS>::CalcSparseValidRows(
    const RunInfo &runInfo, ConstInfo &constInfo)
{
    int64_t topkBS1Idx = 0;
    if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
        uint64_t actualSeqQPrefixSum = runInfo.boIdx == 0 ? 0 : cuSeqlensQGm.GetValue(runInfo.boIdx - 1);
        topkBS1Idx += (actualSeqQPrefixSum + runInfo.s1oIdx) * constInfo.sparseBlockCount; // T, N2(1), K
    } else {
        topkBS1Idx += runInfo.boIdx * constInfo.s1Size * constInfo.sparseBlockCount +
            runInfo.s1oIdx * constInfo.sparseBlockCount; // B, S1, N2(1), K
    }

    int64_t chunkStart = runInfo.s2LoopCount * constInfo.s2BaseSize;
    // Upper bound must be s2RealSize (actual valid KV rows in this chunk),
    // not sparseBlockCount (2048). When aslk < s2BaseSize (e.g. aslk=66),
    // using sparseBlockCount causes chunkEnd=128 but only 66 rows have valid
    // KV data; rows 66..127 read stale/uninitialised L1 data → NaN in softmax.
    int64_t chunkEnd = Min(chunkStart + constInfo.s2BaseSize, runInfo.s2EndIdx);
#if QSFA_RECENT_KV_SPLIT
    chunkStart += kvSplitColumnBegin;
    chunkEnd += kvSplitColumnBegin;
#endif
    if (chunkEnd <= chunkStart) {
        return 0;
    }
    // 无效索引均为尾部填充, 末项有效则整块有效
    if (SparseIndicesGm.GetValue(topkBS1Idx + chunkEnd - 1) >= 0) {
        return chunkEnd - chunkStart;
    }
    int64_t validRows = 0;
    while (validRows < chunkEnd - chunkStart &&
           SparseIndicesGm.GetValue(topkBS1Idx + chunkStart + validRows) >= 0) {
        validRows++;
    }
    return validRows;
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline int64_t Recent128QSFAVectorService<TEMPLATE_ARGS>::GetkeyOffset(int64_t s2Idx, const RunInfo &runInfo, ConstInfo &constInfo)
{
    if (s2Idx < 0) {
        return -1;
    }
    int64_t realkeyOffset = 0;
    if constexpr (isPa) {
        int64_t blkTableIdx = s2Idx / blockSize;
        int64_t blkTableOffset = s2Idx % blockSize;
        realkeyOffset = blockTableGm.GetValue(runInfo.boIdx * maxBlockNumPerBatch + blkTableIdx) *
            static_cast<int64_t>(blockSize) * constInfo.dSizeVInput +
            blkTableOffset * constInfo.dSizeVInput; // BlockNum, BlockSize, N(1), D
    } else {
        if constexpr (LAYOUT_T == QSFA_LAYOUT::BSND) {
            realkeyOffset = (runInfo.boIdx * constInfo.s2Size + s2Idx) * constInfo.dSizeVInput; // BSN(1)D
        } else if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
            int64_t batchKvStart = (runInfo.boIdx == 0) ? 0 : actualSeqLengthsKVGm.GetValue(runInfo.boIdx - 1);
            realkeyOffset = (batchKvStart + s2Idx) * constInfo.dSizeVInput;
        }
    }
    return realkeyOffset;
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
Recent128QSFAVectorService<TEMPLATE_ARGS>::CopyInSingleKv(LocalTensor<KV_T> kvInUb, int64_t startRow,
    int64_t keyOffset, uint32_t combineBytes)
{
    if (keyOffset < 0) {
        return;
    }
    DataCopyExtParams intriParams;

    intriParams.blockCount = 1;
    intriParams.dstStride = 0;
    intriParams.srcStride = 0;
    DataCopyPadExtParams<KV_T> padParams;
    // 当前仅支持COMBINE模式
    intriParams.blockLen = combineBytes;
    uint32_t combineDim = combineBytes / sizeof(KV_T);
    uint32_t combineDimAlign = CeilAlign(combineBytes, BUFFER_SIZE_BYTE_32B) / sizeof(KV_T);
    padParams.isPad = true;
    padParams.leftPadding = 0;
    padParams.rightPadding = combineDimAlign - combineDim;
    padParams.paddingValue = 0;
    DataCopyPad(kvInUb[startRow * kGlmRowBytes], keyGm[keyOffset], intriParams, padParams);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline uint32_t Recent128QSFAVectorService<TEMPLATE_ARGS>::CopyInKvSparse(LocalTensor<KV_T> kvInUb , int64_t startRow,
    int64_t token0Idx, int64_t token1Idx, const RunInfo &runInfo, ConstInfo &constInfo)
{
    int64_t keyOffset0 = GetkeyOffset(token0Idx, runInfo, constInfo);
    int64_t keyOffset1 = GetkeyOffset(token1Idx, runInfo, constInfo);
    if (unlikely(keyOffset0 < 0 && keyOffset1 < 0)) {
        return 0;
    }
    uint32_t combineBytes = constInfo.dSizeVInput * sizeof(KV_T);
    int64_t keySrcStride = (keyOffset0 > keyOffset1 ? (keyOffset0 - keyOffset1) * sizeof(KV_T):
        (keyOffset1 - keyOffset0)) * sizeof(KV_T) - combineBytes;
    // W0 must not materialize the hot row map: preserve the native C4
    // gather/dequant path without per-token scalar array writes.
#if !QSFA_RECENT_ROUTE_FAST_PAIR
    if (recentEnabled) {
        recentTileTokens[startRow] = keyOffset0 >= 0 ? token0Idx : token1Idx;
        if (keyOffset0 >= 0 && keyOffset1 >= 0) {
            recentTileTokens[startRow + 1] = token1Idx;
        }
    }
#endif
#if QSFA_RECENT_ROUTE_FAST_PAIR
    if (recentRouteActive) {
        // Keep the overwhelmingly common cold pair on native DMA. In
        // particular, do not build token/slot arrays before issuing its copy.
        const bool candidate0 = token0Idx >= recentQueryFirst && token0Idx <= recentQueryPosition;
        const bool candidate1 = token1Idx >= recentQueryFirst && token1Idx <= recentQueryPosition;
        if (candidate0 || candidate1) {
            const int64_t slot0 = candidate0 ? ResolveRecentHotSlot(token0Idx) : -1;
            const int64_t slot1 = candidate1 ? ResolveRecentHotSlot(token1Idx) : -1;
            if (slot0 >= 0 || slot1 >= 0) {
                const bool canPair = keySrcStride < INT32_MAX && keySrcStride >= 0 &&
                    constInfo.sparseBlockSize <= 1;
                const bool swapPair = canPair && keyOffset1 >= 0 && keyOffset1 < keyOffset0;
                const int64_t count = (keyOffset0 >= 0) + (keyOffset1 >= 0);
                const int64_t firstSlot = keyOffset0 < 0 ? slot1 : (swapPair ? slot1 : slot0);
                const int64_t firstOffset = keyOffset0 < 0 ? keyOffset1 :
                    (swapPair ? keyOffset1 : keyOffset0);
                if (firstSlot >= 0) {
#if GLM_B_SPARSE_ROWS
                    RecordBHotRow(startRow, firstSlot);
#else
                    recentTileSlots[startRow] = firstSlot;
#if GLM_FP8_RECENT
                    StageFp8(kvInUb, startRow, firstSlot);
#endif
                    recentHotMask |= uint32_t(1) << startRow;
#endif
                } else {
                    CopyInSingleKv(kvInUb, startRow, firstOffset, combineBytes);
                }
                if (count == 2) {
                    const int64_t secondSlot = swapPair ? slot0 : slot1;
                    if (secondSlot >= 0) {
#if GLM_B_SPARSE_ROWS
                        RecordBHotRow(startRow + 1, secondSlot);
#else
                        recentTileSlots[startRow + 1] = secondSlot;
#if GLM_FP8_RECENT
                        StageFp8(kvInUb, startRow + 1, secondSlot);
#endif
                        recentHotMask |= uint32_t(1) << (startRow + 1);
#endif
                    } else {
                        CopyInSingleKv(kvInUb, startRow + 1,
                            swapPair ? keyOffset0 : keyOffset1, combineBytes);
                    }
                }
                return count;
            }
            // A stale tag falls back to native C4 for device safety. The
            // host must still reject missing required hot values before run.
        }
    }
#elif QSFA_RECENT_ROUTE_HOT
    if (recentRouteActive) {
        // Match the native pair's physical-address ordering exactly. No global
        // TopK sorting/partitioning and no extra attention/softmax are added.
        const bool canPair = keySrcStride < INT32_MAX && keySrcStride >= 0 &&
            constInfo.sparseBlockSize <= 1;
        const bool swapPair = canPair && keyOffset1 > -1 && keyOffset1 < keyOffset0;
        if (swapPair) {
            recentTileTokens[startRow] = token1Idx;
            recentTileTokens[startRow + 1] = token0Idx;
        }
        const int64_t count = (keyOffset0 >= 0) + (keyOffset1 >= 0);
        bool pairHasHot = false;
        for (int64_t i = 0; i < count; ++i) {
            const int64_t row = startRow + i;
            const int64_t slot = ResolveRecentHotSlot(recentTileTokens[row]);
            recentTileSlots[row] = slot;
            if (slot >= 0) {
                recentHotMask |= uint32_t(1) << row;
                pairHasHot = true;
            }
        }
        if (pairHasHot) {
            // Every hot row bypasses packed400 completely. The masked decoder
            // below must also skip it, including its BF16 RoPE payload.
            for (int64_t i = 0; i < count; ++i) {
                const int64_t row = startRow + i;
                if (recentTileSlots[row] < 0) {
                    const int64_t offset = count == 1 ?
                        (keyOffset0 >= 0 ? keyOffset0 : keyOffset1) :
                        ((i == 0) != swapPair ? keyOffset0 : keyOffset1);
                    CopyInSingleKv(kvInUb, row, offset, combineBytes);
                }
            }
            return count;
        }
        // An all-cold pair keeps the original coalesced DMA below.
    }
#endif
    if (keySrcStride >= INT32_MAX || keySrcStride < 0 || constInfo.sparseBlockSize > 1) {
        // stride溢出、stride为负数、s2超长等异常场景，还原成2条搬运指令
        CopyInSingleKv(kvInUb, startRow, keyOffset0, combineBytes);
        CopyInSingleKv(kvInUb, startRow + 1, keyOffset1, combineBytes);
    } else {
        DataCopyExtParams intriParams;
        intriParams.blockCount = (keyOffset0 >= 0) + (keyOffset1 >= 0);
        intriParams.blockLen = combineBytes;
        intriParams.dstStride = 0;
        intriParams.srcStride = keySrcStride;
        DataCopyPadExtParams<KV_T> padParams;

        int64_t keyOffset = keyOffset0 > -1 ? keyOffset0 : keyOffset1;
        if (keyOffset1 > -1 && keyOffset1 < keyOffset0) {
            keyOffset = keyOffset1;
#if !QSFA_RECENT_ROUTE_FAST_PAIR
            if (recentEnabled) {
                recentTileTokens[startRow] = token1Idx;
                recentTileTokens[startRow + 1] = token0Idx;
            }
#endif
        }

        // 当前仅支持COMBINE模式
        uint32_t combineDim = combineBytes / sizeof(KV_T);
        uint32_t combineDimAlign = CeilAlign(combineBytes, BUFFER_SIZE_BYTE_32B) / sizeof(KV_T);
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = combineDimAlign - combineDim;
        padParams.paddingValue = 0;
        // For GM -> UB the destination gap is measured in 32B blocks
        // after implicit rounding of the packed 400B row to 416B.
        intriParams.dstStride = kGlmRowBlocks - 13;
        DataCopyPad(kvInUb[startRow * kGlmRowBytes], keyGm[keyOffset], intriParams, padParams);
    }
    return (keyOffset0 > -1) + (keyOffset1 > -1);
}

#if !QSFA_RECENT_ROUTE_FAST_PAIR
// Replace only token rows proven resident in this query's recent window.
// The caller must reject future selections and missing/stale tags for selected
// recent tokens. Device-side C4 fallback below only prevents unsafe ring reads;
// it does not make invalid host inputs a passing Recent128 accuracy case.
TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
Recent128QSFAVectorService<TEMPLATE_ARGS>::OverlayRecentHotRows(
    LocalTensor<Q_T> kvNz, int64_t rows, const RunInfo &runInfo,
    const ConstInfo &constInfo)
{
    if (!recentEnabled || runInfo.boIdx != 0 || constInfo.dSizeVInput != 400 ||
        constInfo.dSizeNope != 512 || constInfo.dSizeRope != 64 ||
        constInfo.sparseBlockSize != 1 || rows <= 0 || rows > QSFA_RECENT_LOAD_ROWS) {
        return; // Host contract rejects unsupported shapes before launch.
    }
    const int64_t position = recentPositionsGm.GetValue(runInfo.s1oIdx);
    if (position < 0) {
        return;
    }
    const int64_t first = position >= recentWindow - 1 ?
        position - (recentWindow - 1) : 0;
    int64_t slots[QSFA_RECENT_LOAD_ROWS];
    bool hasHot = false;
    for (int64_t row = 0; row < rows; ++row) {
        const int64_t token = recentTileTokens[row];
        slots[row] = -1;
        if (token >= first && token <= position) {
            const int64_t slot = token % recentRingCapacity;
            if (recentTagsGm.GetValue(slot) == token) {
                slots[row] = slot;
                hasHot = true;
            }
        }
    }
    if (!hasHot) {
        return;
    }

    // Complete native VF dequant + Rope vector Copy before overwriting its NZ
    // destinations using MTE2. No additional full-sized UB buffer is allocated.
    SetFlag<HardEvent::V_MTE2>(recentVToMte2);
    WaitFlag<HardEvent::V_MTE2>(recentVToMte2);
    DataCopyExtParams p;
    p.blockCount = 32;  // 512 BF16 = 32 feature blocks of 16 elements.
    p.blockLen = 32;    // byte units; one feature block.
    p.srcStride = 0;    // contiguous BF16 source row.
    p.dstStride = QSFA_RECENT_LOAD_ROWS; // Skip padded NZ rows, in 32-byte units.
    DataCopyPadExtParams<Q_T> pad;
    pad.isPad = false;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = 0;
    for (int64_t row = 0; row < rows; ++row) {
        if (slots[row] < 0) {
            continue;
        }
        p.blockCount = 32;
        DataCopyPad(kvNz[row * 16], recentLatentGm[slots[row] * 512], p, pad);
        p.blockCount = 4;
        DataCopyPad(kvNz[512 * QSFA_RECENT_LOAD_NZ_ROWS + row * 16],
            recentRopeGm[slots[row] * 64], p, pad);
    }
    // Both GM->UB copies must finish before existing UB->L1/GM consumes tile.
    SetFlag<HardEvent::MTE2_MTE3>(recentMte2ToMte3);
    WaitFlag<HardEvent::MTE2_MTE3>(recentMte2ToMte3);
}
#endif

#if QSFA_RECENT_ROUTE_HOT
TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
Recent128QSFAVectorService<TEMPLATE_ARGS>::PrepareRecentQuery(
    const RunInfo &runInfo, const ConstInfo &constInfo)
{
#if QSFA_RECENT_BATCHED
    const int64_t globalRow = runInfo.attentionOutOffset / (constInfo.gSize * constInfo.dSizeV);
    if (recentServingRow != globalRow) {
        recentServingRow = globalRow;
#if QSFA_BATCHED_PREFETCH_TAGS
        recentTagsReady = false;
#endif
        recentRouteActive = recentEnabled && globalRow >= 0 && globalRow < recentServingQueries &&
            constInfo.dSizeVInput == 400 && constInfo.dSizeNope == 512 &&
            constInfo.dSizeRope == 64 && constInfo.sparseBlockSize == 1;
        if (recentRouteActive) {
#if GLM_B_GROUPED_META
            ReadBQueryMeta(globalRow, runInfo.boIdx);
#else
            recentRouteActive = ReadServingScalar(recentQueryValidGm, globalRow) != 0;
#endif
        }
        if (recentRouteActive) {
#if !GLM_B_GROUPED_META
            recentQueryPosition = ReadServingScalar(recentPositionsGm, globalRow);
            recentServingBank = ReadServingScalar(recentRequestBanksGm, runInfo.boIdx);
            recentServingEpoch = ReadServingScalar(recentRequestEpochsGm, runInfo.boIdx);
#endif
            if (recentQueryPosition < 0 || recentServingBank < 0 ||
                recentServingBank >= recentServingPools || recentServingEpoch < 0) {
                MarkServingFault();
                recentRouteActive = false;
            }
            recentQueryFirst = recentQueryPosition >= recentWindow - 1 ?
                recentQueryPosition - (recentWindow - 1) : 0;
        }
    }
#else
    recentRouteActive = recentEnabled && runInfo.boIdx == 0 &&
        constInfo.dSizeVInput == 400 && constInfo.dSizeNope == 512 &&
        constInfo.dSizeRope == 64 && constInfo.sparseBlockSize == 1;
    if (recentRouteActive) {
        recentQueryPosition = recentPositionsGm.GetValue(runInfo.s1oIdx);
        recentRouteActive = recentQueryPosition >= 0;
        recentQueryFirst = recentQueryPosition >= recentWindow - 1 ?
            recentQueryPosition - (recentWindow - 1) : 0;
    }
#endif
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline int64_t
Recent128QSFAVectorService<TEMPLATE_ARGS>::ResolveRecentHotSlot(int64_t token)
{
    if (token < recentQueryFirst || token > recentQueryPosition) {
        return -1;
    }
#if QSFA_RECENT_BATCHED
    const int64_t slot = recentServingBank * recentRingCapacity + token % recentRingCapacity;
#if QSFA_BATCHED_PREFETCH_TAGS
    PrefetchServingTags();
    const uint32_t index = static_cast<uint32_t>(token - recentQueryFirst) + recentTagLayout.tokenOffset;
    auto tags = recentServingTagCache.template Get<int64_t>();
    const bool present = recentTagsReady && tags.GetValue(index) == token &&
        tags.GetValue(recent128_single_pass::kBatchedTagPrefetchWords + index) == recentServingEpoch;
#else
    const bool present = ReadServingScalar(recentTagsGm, slot) == token &&
        ReadServingScalar(recentEpochTagsGm, slot) == recentServingEpoch;
#endif
    if (!present) MarkServingFault();
    return present ? slot : -1;
#else
    const int64_t slot = token % recentRingCapacity;
    return recentTagsGm.GetValue(slot) == token ? slot : -1;
#endif
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
Recent128QSFAVectorService<TEMPLATE_ARGS>::ReadRecentHotRows(LocalTensor<Q_T> kvNz, int64_t rows)
{
    if (!recentRouteActive || !recentHotMask || rows <= 0 || rows > QSFA_RECENT_LOAD_ROWS) {
        return;
    }
    // VECOUT allocation/reuse is ordered on V. Hand that ownership to MTE2
    // before its first write; do NOT assume disjoint rows remove this hazard.
    // Unlike overlay, this event precedes cold decode, so their independent
    // destinations can overlap in the pipeline without overwrite ordering.
    SetFlag<HardEvent::V_MTE2>(recentVToMte2);
    WaitFlag<HardEvent::V_MTE2>(recentVToMte2);
    DataCopyExtParams p;
    p.blockCount = 32;
    p.blockLen = 32;
    p.srcStride = 0;
    p.dstStride = QSFA_RECENT_LOAD_ROWS;
    DataCopyPadExtParams<Q_T> pad;
    pad.isPad = false;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = 0;
#if GLM_B_COALESCE_ROPE
    static_assert(QSFA_RECENT_LOAD_ROWS == 32 && sizeof(Q_T) == 2, "BF16 32-row tile");
    if (rows == 32 && recentHotMask == 0xffffffffu) {
        // Only use column DMA when the already validated physical slots
        // follow the original TopK order without wrapping or duplication.
        const int64_t first = recentTileSlots[0];
        bool contiguous = true;
        for (int64_t row = 0; row < 32; ++row) {
            const int64_t slot = recentTileSlots[row];
            contiguous = contiguous && slot == first + row;
            DataCopyPad(kvNz[row * 16], recentLatentGm[slot * 512], p, pad);
        }
        if (contiguous) {
            // Four 16-BF16 NZ columns, with 33 rows allocated per column.
            // GM skips the remaining 48 BF16 values of each RoPE row.
            DataCopyExtParams column{};
            column.blockCount = 32;
            column.blockLen = 32;
            column.srcStride = (64 - 16) * sizeof(Q_T);
            column.dstStride = 0;
            for (int64_t col = 0; col < 4; ++col) {
                DataCopyPad(kvNz[(512 + col * 16) * QSFA_RECENT_LOAD_NZ_ROWS],
                    recentRopeGm[first * 64 + col * 16], column, pad);
            }
        } else {
            p.blockCount = 4;
            for (int64_t row = 0; row < 32; ++row) {
                DataCopyPad(kvNz[512 * QSFA_RECENT_LOAD_NZ_ROWS + row * 16],
                    recentRopeGm[recentTileSlots[row] * 64], p, pad);
            }
        }
        return;
    }
#endif
#if GLM_B_SPARSE_ROWS
    for (uint32_t hit = 0; hit < recentHotCount; ++hit) {
        const int64_t row = recentHotRows[hit];
#else
    for (int64_t row = 0; row < rows; ++row) {
        if (!(recentHotMask & (uint32_t(1) << row))) {
            continue;
        }
#endif
        const int64_t slot = recentTileSlots[row];
#if !GLM_FP8_RECENT
        p.blockCount = 32;
        DataCopyPad(kvNz[row * 16], recentLatentGm[slot * 512], p, pad);
#endif
        p.blockCount = 4;
        DataCopyPad(kvNz[512 * QSFA_RECENT_LOAD_NZ_ROWS + row * 16], recentRopeGm[slot * 64], p, pad);
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
Recent128QSFAVectorService<TEMPLATE_ARGS>::WaitRecentHotRows()
{
    if (recentRouteActive && recentHotMask) {
        // VECOUT's normal V->MTE3 queue event does not cover MTE2 producers.
        SetFlag<HardEvent::MTE2_MTE3>(recentMte2ToMte3);
        WaitFlag<HardEvent::MTE2_MTE3>(recentMte2ToMte3);
    }
}
#endif

// fp8->fp32
static constexpr MicroAPI::CastTrait castTraitFp8_1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// fp32->fp16
static constexpr MicroAPI::CastTrait castTraitFp8_3 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// int8->half
static constexpr MicroAPI::CastTrait castTraitint8_1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                        MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// half->fp32
static constexpr MicroAPI::CastTrait castTraithalf_1 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                        MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename Q_T, typename KV_T, uint32_t SrcStride = 672, uint32_t NzStride = 17,
          bool Masked = false>
__simd_vf__ void AntiquantVFImplFp8D448(__ubuf__ int8_t* ubSrcAddr, __ubuf__ Q_T* ubDstAddr, // output first
    __ubuf__ float* ubScaleSrcAddr, uint32_t dealRowCount, uint32_t hotMask)
{
    constexpr uint32_t combineDim = SrcStride;
    MicroAPI::RegTensor<KV_T> vKvData0;
    MicroAPI::RegTensor<KV_T> vKvData1;
    MicroAPI::RegTensor<half> vKvDataHalf0;
    MicroAPI::RegTensor<half> vKvDataHalf1;
    MicroAPI::RegTensor<half> vCastHalfRes0;
    MicroAPI::RegTensor<half> vCastHalfRes1;
    MicroAPI::RegTensor<float> vCastFp32Res0;
    MicroAPI::RegTensor<float> vCastFp32Res1;
    MicroAPI::RegTensor<float> vMulRes0;
    MicroAPI::RegTensor<float> vMulRes1;
    MicroAPI::RegTensor<float> vScale0;
    MicroAPI::RegTensor<float> vScale1;
    MicroAPI::RegTensor<Q_T> vCastRes0;
    MicroAPI::RegTensor<Q_T> vCastRes1;
    MicroAPI::RegTensor<Q_T> vCastResPack0;
    MicroAPI::RegTensor<Q_T> vCastResPack1;

    MicroAPI::MaskReg kvTypeMaskAll = MicroAPI::CreateMask<KV_T, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg kvRopeTypeMaskAll = MicroAPI::CreateMask<Q_T, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg int8MaskAll = MicroAPI::CreateMask<half, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg fp32MaskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    constexpr uint32_t blockStride = NzStride;
    uint32_t repeatStride = 1;
    const uint32_t nopeDim = 512;  // 448->512 64
    const uint32_t kvNumPerLoop = 128;
    const uint32_t scaleNumPerLoop = 1;
    const uint32_t tileSize = 128;
    static constexpr bool isKvInt8 = (IsSameType<KV_T, int8_t>::value);
    // tilesize is 128, deal 128 b8 kv, deal 1 fp32 scale
    for (uint16_t j = 0; j < (nopeDim / kvNumPerLoop); j++) {
        __ubuf__ int8_t* ubSrcTemp = ubSrcAddr + j * kvNumPerLoop;
        __ubuf__ float* ubScaleSrcAddrTemp = ubScaleSrcAddr + j * scaleNumPerLoop;
        __ubuf__ Q_T* ubDstAddrTmp = ubDstAddr + j * kvNumPerLoop * blockStride;
        for (uint16_t i = 0; i < static_cast<uint16_t>(dealRowCount); i++) {
            if constexpr (Masked) {
                // A fragmented ring can hit every other row. Issue one VF
                // for this micro-tile. Skip cold rows before loading any bytes.
                if (!(hotMask & (uint32_t(1) << i))) continue;
                ubSrcTemp = ubSrcAddr + i * SrcStride + j * kvNumPerLoop;
                ubScaleSrcAddrTemp = ubScaleSrcAddr + i * (SrcStride / 4) + j;
                ubDstAddrTmp = ubDstAddr + i * 16 + j * kvNumPerLoop * NzStride;
            }
            MicroAPI::LoadAlign<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
                (MicroAPI::RegTensor<int8_t>&)vKvData0, ubSrcTemp, tileSize / 2);
            MicroAPI::LoadAlign<int8_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
                (MicroAPI::RegTensor<int8_t>&)vKvData1, ubSrcTemp, combineDim - tileSize / 2);

            MicroAPI::LoadAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_BRC_B32>(
                (MicroAPI::RegTensor<float>&)vScale0, ubScaleSrcAddrTemp, combineDim / 4);

            if constexpr (isKvInt8) {
                // int8 -> half
                MicroAPI::Cast<half, KV_T, castTraitint8_1>(vCastHalfRes0, vKvData0, int8MaskAll);
                MicroAPI::Cast<half, KV_T, castTraitint8_1>(vCastHalfRes1, vKvData1, int8MaskAll);
                // half -> float
                MicroAPI::Cast<float, half, castTraithalf_1>(vCastFp32Res0, vCastHalfRes0, fp32MaskAll);
                MicroAPI::Cast<float, half, castTraithalf_1>(vCastFp32Res1, vCastHalfRes1, fp32MaskAll);
            } else {
                MicroAPI::Cast<float, KV_T, castTraitFp8_1>(vCastFp32Res0, vKvData0, fp32MaskAll);
                MicroAPI::Cast<float, KV_T, castTraitFp8_1>(vCastFp32Res1, vKvData1, fp32MaskAll);
            }

            MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(vMulRes0, vCastFp32Res0, vScale0, fp32MaskAll);
            MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(vMulRes1, vCastFp32Res1, vScale0, fp32MaskAll);

            MicroAPI::Cast<Q_T, float, castTraitFp8_3>(vCastRes0, vMulRes0, fp32MaskAll);
            MicroAPI::Cast<Q_T, float, castTraitFp8_3>(vCastRes1, vMulRes1, fp32MaskAll);

            MicroAPI::DeInterleave(vCastResPack0, vCastResPack1, vCastRes0, vCastRes1);

            MicroAPI::StoreAlign<Q_T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY, MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                ubDstAddrTmp, vCastResPack0, blockStride, repeatStride, kvRopeTypeMaskAll);
        }
    }
}

static constexpr MicroAPI::CastTrait castTraitBIFp4 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                       MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr MicroAPI::CastTrait castTraitBIE8M0ToBf16 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr MicroAPI::CastTrait castTraitBIBf16ToQ = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                                           MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
 
template <typename Q_T>
__simd_callee__ inline void AntiquantBIMxfp4Tile(__ubuf__ uint8_t *fp4Src, __ubuf__ Q_T *dst,
                                                 MicroAPI::RegTensor<bfloat16_t> &vScaleCompact,
                                                 MicroAPI::RegTensor<int16_t> &vScaleIndex,
                                                 MicroAPI::MaskReg &maskAll)
{
    constexpr uint32_t blockStride = QSFA_RECENT_LOAD_NZ_ROWS;
    constexpr uint32_t repeatStride = 1;
 
    MicroAPI::RegTensor<fp4x2_e2m1_t> vFp4;
    MicroAPI::RegTensor<bfloat16_t> vBf16, vScale, vMul;
 
    MicroAPI::Gather(vScale, vScaleCompact, (MicroAPI::RegTensor<uint16_t> &)vScaleIndex);
    MicroAPI::LoadAlign<uint8_t, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
        (MicroAPI::RegTensor<uint8_t> &)vFp4, fp4Src);
    MicroAPI::Cast<bfloat16_t, fp4x2_e2m1_t, castTraitBIFp4>(vBf16, vFp4, maskAll);
    MicroAPI::Mul<bfloat16_t, MicroAPI::MaskMergeMode::ZEROING>(vMul, vBf16, vScale, maskAll);
    if constexpr (std::is_same<Q_T, bfloat16_t>::value) {
        MicroAPI::StoreAlign<Q_T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                             MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            dst, vMul, blockStride, repeatStride, maskAll);
    } else {
        MicroAPI::RegTensor<half> vFp16;
        MicroAPI::Cast<half, bfloat16_t, castTraitBIBf16ToQ>(vFp16, vMul, maskAll);
        MicroAPI::StoreAlign<Q_T, MicroAPI::DataCopyMode::DATA_BLOCK_COPY,
                             MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            dst, vFp16, blockStride, repeatStride, maskAll);
    }
}
 
template <typename Q_T>
__simd_vf__ void AntiquantVFImplBIMxfp4(__ubuf__ uint8_t *ubSrcAddr, __ubuf__ Q_T *ubDstAddr,
                                        uint32_t dealRowCount)
{
    constexpr uint32_t rowStrideBytes = kGlmRowBytes;
    constexpr uint32_t scaleOffsetBytes = 384;
    constexpr uint32_t dTile = 128;
    constexpr uint32_t packedTileBytes = dTile / 2;
    constexpr uint32_t blockStride = QSFA_RECENT_LOAD_NZ_ROWS;
 
    MicroAPI::RegTensor<fp8_e8m0_t> vScaleE8M0;
    MicroAPI::RegTensor<bfloat16_t> vScaleCompact;
    MicroAPI::RegTensor<int16_t> vScaleIndex0, vScaleIndex1, vScaleIndex2, vScaleIndex3;
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<Q_T, MicroAPI::MaskPattern::ALL>();
 
    MicroAPI::Arange(vScaleIndex0, 0);
    MicroAPI::ShiftRights(vScaleIndex0, vScaleIndex0, static_cast<int16_t>(5), maskAll);
    MicroAPI::Adds(vScaleIndex1, vScaleIndex0, static_cast<int16_t>(4), maskAll);
    MicroAPI::Adds(vScaleIndex2, vScaleIndex0, static_cast<int16_t>(8), maskAll);
    MicroAPI::Adds(vScaleIndex3, vScaleIndex0, static_cast<int16_t>(12), maskAll);
 
    for (uint32_t row = 0; row < dealRowCount; ++row) {
        __ubuf__ uint8_t *rowSrc = ubSrcAddr + row * rowStrideBytes;
        MicroAPI::LoadAlign<uint8_t, MicroAPI::LoadDist::DIST_UNPACK_B8>(
            (MicroAPI::RegTensor<uint8_t> &)vScaleE8M0, rowSrc + scaleOffsetBytes);
        MicroAPI::Cast<bfloat16_t, fp8_e8m0_t, castTraitBIE8M0ToBf16>(
            vScaleCompact, vScaleE8M0, maskAll);
 
        __ubuf__ Q_T *rowDst = ubDstAddr + row * 16;
        AntiquantBIMxfp4Tile<Q_T>(rowSrc, rowDst, vScaleCompact, vScaleIndex0, maskAll);
        AntiquantBIMxfp4Tile<Q_T>(rowSrc + packedTileBytes, rowDst + dTile * blockStride,
                                  vScaleCompact, vScaleIndex1, maskAll);
        AntiquantBIMxfp4Tile<Q_T>(rowSrc + 2 * packedTileBytes, rowDst + 2 * dTile * blockStride,
                                  vScaleCompact, vScaleIndex2, maskAll);
        AntiquantBIMxfp4Tile<Q_T>(rowSrc + 3 * packedTileBytes, rowDst + 3 * dTile * blockStride,
                                  vScaleCompact, vScaleIndex3, maskAll);
    }
}

#if QSFA_RECENT_ROUTE_HOT
template <typename Q_T>
__simd_vf__ void AntiquantVFImplBIMxfp4Routed(__ubuf__ uint8_t *ubSrcAddr, __ubuf__ Q_T *ubDstAddr,
                                        uint32_t dealRowCount, uint32_t hotRows)
{
    constexpr uint32_t rowStrideBytes = kGlmRowBytes;
    constexpr uint32_t scaleOffsetBytes = 384;
    constexpr uint32_t dTile = 128;
    constexpr uint32_t packedTileBytes = dTile / 2;
    constexpr uint32_t blockStride = QSFA_RECENT_LOAD_NZ_ROWS;
 
    MicroAPI::RegTensor<fp8_e8m0_t> vScaleE8M0;
    MicroAPI::RegTensor<bfloat16_t> vScaleCompact;
    MicroAPI::RegTensor<int16_t> vScaleIndex0, vScaleIndex1, vScaleIndex2, vScaleIndex3;
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<Q_T, MicroAPI::MaskPattern::ALL>();
 
    MicroAPI::Arange(vScaleIndex0, 0);
    MicroAPI::ShiftRights(vScaleIndex0, vScaleIndex0, static_cast<int16_t>(5), maskAll);
    MicroAPI::Adds(vScaleIndex1, vScaleIndex0, static_cast<int16_t>(4), maskAll);
    MicroAPI::Adds(vScaleIndex2, vScaleIndex0, static_cast<int16_t>(8), maskAll);
    MicroAPI::Adds(vScaleIndex3, vScaleIndex0, static_cast<int16_t>(12), maskAll);
 
    for (uint32_t row = 0; row < dealRowCount; ++row) {
        // Uniform row routing: do not load scales or packed bytes of hot rows.
        // Their uninitialised packed slots are intentionally never consumed.
        if (hotRows & (uint32_t(1) << row)) {
            continue;
        }
        __ubuf__ uint8_t *rowSrc = ubSrcAddr + row * rowStrideBytes;
        MicroAPI::LoadAlign<uint8_t, MicroAPI::LoadDist::DIST_UNPACK_B8>(
            (MicroAPI::RegTensor<uint8_t> &)vScaleE8M0, rowSrc + scaleOffsetBytes);
        MicroAPI::Cast<bfloat16_t, fp8_e8m0_t, castTraitBIE8M0ToBf16>(
            vScaleCompact, vScaleE8M0, maskAll);
 
        __ubuf__ Q_T *rowDst = ubDstAddr + row * 16;
        AntiquantBIMxfp4Tile<Q_T>(rowSrc, rowDst, vScaleCompact, vScaleIndex0, maskAll);
        AntiquantBIMxfp4Tile<Q_T>(rowSrc + packedTileBytes, rowDst + dTile * blockStride,
                                  vScaleCompact, vScaleIndex1, maskAll);
        AntiquantBIMxfp4Tile<Q_T>(rowSrc + 2 * packedTileBytes, rowDst + 2 * dTile * blockStride,
                                  vScaleCompact, vScaleIndex2, maskAll);
        AntiquantBIMxfp4Tile<Q_T>(rowSrc + 3 * packedTileBytes, rowDst + 3 * dTile * blockStride,
                                  vScaleCompact, vScaleIndex3, maskAll);
    }
}

#endif

template <typename Q_T, typename KV_T>
__aicore__ inline void AntiquantVFFp8D448(LocalTensor<Q_T>& outputUb,  LocalTensor<KV_T>& inputUb, uint32_t dealRowCount)
{
    __ubuf__ int8_t* ubSrcAddr = (__ubuf__ int8_t*)(inputUb.GetPhyAddr()); // nope改成在左，所以起始位置是0
    __ubuf__ Q_T* ubDstAddr = (__ubuf__ Q_T*)(outputUb.GetPhyAddr());
    __ubuf__ float* ubScaleAddr = (__ubuf__ float*)(inputUb[512 + 64 * 2].GetPhyAddr());

    AntiquantVFImplFp8D448<Q_T, KV_T>(ubSrcAddr, ubDstAddr, ubScaleAddr, dealRowCount, 0);
}

// 空行/部分行防护: 将s2块内未拷贝的陈旧score列置为minValue, 使max/sum只由真实拷贝的KV贡献
template <typename T>
__simd_vf__ void MaskSparseInvalidScoreVF(__ubuf__ T *scoreUb, const T minValue, const uint16_t m,
    const uint32_t validRowCnt)
{
    constexpr uint16_t floatRepSize = 64;
    constexpr uint16_t s2BaseSize = 128;
    AscendC::MicroAPI::RegTensor<float> vreg_min;
    AscendC::MicroAPI::RegTensor<float> vreg_input;
    AscendC::MicroAPI::RegTensor<float> vreg_input_unroll;
    AscendC::MicroAPI::MaskReg preg_all = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    uint32_t validCols0 = (validRowCnt > floatRepSize) ? floatRepSize : validRowCnt;
    uint32_t validCols1 = (validRowCnt > floatRepSize) ? (validRowCnt - floatRepSize) : 0;
    AscendC::MicroAPI::MaskReg preg_valid0 = AscendC::MicroAPI::UpdateMask<T>(validCols0);
    AscendC::MicroAPI::MaskReg preg_valid1 = AscendC::MicroAPI::UpdateMask<T>(validCols1);
    AscendC::MicroAPI::Duplicate(vreg_min, minValue);
    for (uint16_t i = 0; i < m; ++i) {
        AscendC::MicroAPI::LoadAlign(vreg_input, scoreUb + i * s2BaseSize);
        AscendC::MicroAPI::LoadAlign(vreg_input_unroll, scoreUb + floatRepSize + i * s2BaseSize);
        if (validRowCnt == 0) {
            // validRowCnt==0 时全列置 minValue: preg_all(全1 mask) Select 会全选 src 保持原值不 mask
            AscendC::MicroAPI::Duplicate(vreg_input, minValue);
            AscendC::MicroAPI::Duplicate(vreg_input_unroll, minValue);
        } else {
            AscendC::MicroAPI::Select(vreg_input, vreg_input, vreg_min, preg_valid0);
            AscendC::MicroAPI::Select(vreg_input_unroll, vreg_input_unroll, vreg_min, preg_valid1);
        }
        AscendC::MicroAPI::StoreAlign<T, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(
            scoreUb + i * s2BaseSize, vreg_input, preg_all);
        AscendC::MicroAPI::StoreAlign<T, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(
            scoreUb + floatRepSize + i * s2BaseSize, vreg_input_unroll, preg_all);
    }
}

template <typename T>
__aicore__ inline void MaskSparseInvalidScore(const LocalTensor<T> &scoreTensor, const T minValue,
    const uint16_t m, const uint32_t validRowCnt)
{
    __ubuf__ T *scoreUb = (__ubuf__ T *)scoreTensor.GetPhyAddr();
    MaskSparseInvalidScoreVF<T>(scoreUb, minValue, m, validRowCnt);
}

// 全无效行: max为minValue*scale的行写0, 保证Python侧lse = 0 + log(0) = -inf
template <typename T>
__simd_vf__ void ZeroInvalidLseVF(__ubuf__ T *maxUb, __ubuf__ T *sumUb, const T minValue, const uint16_t m)
{
    AscendC::MicroAPI::RegTensor<float> vreg_max;
    AscendC::MicroAPI::RegTensor<float> vreg_zero;
    AscendC::MicroAPI::RegTensor<float> vreg_neginf;
    AscendC::MicroAPI::RegTensor<float> vreg_data;
    AscendC::MicroAPI::RegTensor<float> vreg_sel;
    AscendC::MicroAPI::UnalignRegForStore ureg_max;
    AscendC::MicroAPI::UnalignRegForStore ureg_sum;
    AscendC::MicroAPI::MaskReg preg_all = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg preg_cmp;
    AscendC::MicroAPI::Duplicate(vreg_zero, 0.0f);
    uint32_t negInfBits = NEGATIVE_MIN_VALUE_FP32; // -inf 位模式
    float negInfFloat = *reinterpret_cast<float *>(&negInfBits);
    AscendC::MicroAPI::Duplicate(vreg_neginf, negInfFloat);
    __ubuf__ T *maxUbPtr = maxUb;
    __ubuf__ T *sumUbPtr = sumUb;
    for (uint16_t i = 0; i < m; ++i) {
        AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg_max, maxUb + i);
        AscendC::MicroAPI::Compares<T, AscendC::CMPMODE::EQ>(preg_cmp, vreg_max, minValue, preg_all);
        AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg_data, sumUb + i);
        AscendC::MicroAPI::Select(vreg_sel, vreg_zero, vreg_data, preg_cmp);
        AscendC::MicroAPI::StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T *&)sumUbPtr), vreg_sel, ureg_sum, 1);
        AscendC::MicroAPI::Select(vreg_sel, vreg_neginf, vreg_max, preg_cmp);
        AscendC::MicroAPI::StoreUnAlign<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            ((__ubuf__ T *&)maxUbPtr), vreg_sel, ureg_max, 1);
    }
    AscendC::MicroAPI::StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
        ((__ubuf__ T *&)maxUbPtr), ureg_max, 0);
    AscendC::MicroAPI::StoreUnAlignPost<float, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
        ((__ubuf__ T *&)sumUbPtr), ureg_sum, 0);
}

template <typename T>
__aicore__ inline void ZeroInvalidLse(const LocalTensor<T> &maxTensor, const LocalTensor<T> &sumTensor,
    const T minValue, const uint16_t m)
{
    __ubuf__ T *maxUb = (__ubuf__ T *)maxTensor.GetPhyAddr();
    __ubuf__ T *sumUb = (__ubuf__ T *)sumTensor.GetPhyAddr();
    ZeroInvalidLseVF<T>(maxUb, sumUb, minValue, m);
}

// 全无效行: attention_out写0 (对齐RowInvalidUpdateVF语义, minValue按scale后实际值传入)
// 注意: ZeroInvalidLseVF 可能已将 max 从 minValue 改为 -inf, 此处需同时检测两种情况。
// 使用 CMPMODE::LE (max <= minValue) 可同时覆盖 max==minValue 和 max==-inf。
template <typename T>
__simd_vf__ void ZeroInvalidAttnOutVF(__ubuf__ T *finalUb, __ubuf__ T *maxUb, const T minValue, const uint16_t m,
    const uint16_t d, const int64_t dSize)
{
    constexpr uint16_t floatRepSize = 64;
    const uint16_t dLoops = d / floatRepSize;
    constexpr uint32_t tmpZero = 0x00000000;
    const T zeroValue = *((T *)&tmpZero);
    AscendC::MicroAPI::RegTensor<T> vreg_zero;
    AscendC::MicroAPI::RegTensor<float> vreg_max;
    AscendC::MicroAPI::RegTensor<T> vreg_final;
    AscendC::MicroAPI::RegTensor<T> vreg_final_new;
    AscendC::MicroAPI::MaskReg preg_all = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg preg_cmp;
    AscendC::MicroAPI::Duplicate<T, T>(vreg_zero, zeroValue);
    for (uint16_t i = 0; i < m; ++i) {
        AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vreg_max, maxUb + i);
        // 使用 LE 比较: max <= minValue 同时覆盖 max==minValue 和 max==-inf
        // (ZeroInvalidLseVF 可能在 ProcessVec1 阶段已将 max 改为 -inf)
        AscendC::MicroAPI::Compares<T, AscendC::CMPMODE::LE>(preg_cmp, vreg_max, minValue, preg_all);
        for (uint16_t j = 0; j < dLoops; ++j) {
            AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg_final,
                finalUb + i * dSize + j * floatRepSize);
            AscendC::MicroAPI::Select<T>(vreg_final_new, vreg_zero, vreg_final, preg_cmp);
            AscendC::MicroAPI::StoreAlign<T, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(
                finalUb + i * dSize + j * floatRepSize, vreg_final_new, preg_all);
        }
    }
}

template <typename T>
__aicore__ inline void ZeroInvalidAttnOut(const LocalTensor<T> &finalTensor, const LocalTensor<T> &maxTensor,
    const T minValue, const uint16_t m, const uint16_t d, const int64_t dSize)
{
    __ubuf__ T *finalUb = (__ubuf__ T *)finalTensor.GetPhyAddr();
    __ubuf__ T *maxUb = (__ubuf__ T *)maxTensor.GetPhyAddr();
    ZeroInvalidAttnOutVF<T>(finalUb, maxUb, minValue, m, d, dSize);
}

// CleanNaN: replace any NaN in attention output with 0.
// When s2RealSize < s2BaseSize, BMM2 computes P@V over all s2BaseSize columns.
// P is ~0 for invalid columns, but V rows [s2RealSize..s2BaseSize-1] may contain
// stale data from a previous iteration (including NaN). 0*NaN=NaN propagates
// to the output even though softmax max/sum are valid.
// This pass catches those NaNs after LastDivNew and replaces them with 0.
template <typename T>
__simd_vf__ void CleanNaNAttnOutVF(__ubuf__ T *finalUb, const uint16_t m,
    const uint16_t d, const int64_t dSize)
{
    constexpr uint16_t floatRepSize = 64;
    const uint16_t dLoops = d / floatRepSize;
    constexpr uint32_t tmpZero = 0x00000000;
    const T zeroValue = *((T *)&tmpZero);
    AscendC::MicroAPI::RegTensor<T> vreg_zero;
    AscendC::MicroAPI::RegTensor<T> vreg_final;
    AscendC::MicroAPI::RegTensor<T> vreg_diff;
    AscendC::MicroAPI::RegTensor<T> vreg_final_new;
    AscendC::MicroAPI::MaskReg preg_all = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg preg_nan;
    AscendC::MicroAPI::Duplicate<T, T>(vreg_zero, zeroValue);
    for (uint16_t i = 0; i < m; ++i) {
        for (uint16_t j = 0; j < dLoops; ++j) {
            AscendC::MicroAPI::LoadAlign<T, AscendC::MicroAPI::LoadDist::DIST_NORM>(vreg_final,
                finalUb + i * dSize + j * floatRepSize);
            // NaN detection: x - x == 0 for normal values, NaN for NaN values.
            // Compares(x-x, 0, EQ) returns true for normal (keep), false for NaN (replace with 0).
            AscendC::MicroAPI::Sub<T, AscendC::MicroAPI::MaskMergeMode::ZEROING>(vreg_diff, vreg_final, vreg_final, preg_all);
            AscendC::MicroAPI::Compares<T, AscendC::CMPMODE::EQ>(preg_nan, vreg_diff, zeroValue, preg_all);
            AscendC::MicroAPI::Select<T>(vreg_final_new, vreg_final, vreg_zero, preg_nan);
            AscendC::MicroAPI::StoreAlign<T, AscendC::MicroAPI::StoreDist::DIST_NORM_B32>(
                finalUb + i * dSize + j * floatRepSize, vreg_final_new, preg_all);
        }
    }
}

template <typename T>
__aicore__ inline void CleanNaNAttnOut(const LocalTensor<T> &finalTensor,
    const uint16_t m, const uint16_t d, const int64_t dSize)
{
    __ubuf__ T *finalUb = (__ubuf__ T *)finalTensor.GetPhyAddr();
    CleanNaNAttnOutVF<T>(finalUb, m, d, dSize);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::DequantKv(LocalTensor<Q_T> antiKvTensorAsB16,
    LocalTensor<KV_T> srcTensor, int64_t dealRow, ConstInfo &constInfo)
{
    if (constInfo.dSizeVInput == 400) {
        __ubuf__ uint8_t *ubSrcAddr = (__ubuf__ uint8_t *)(srcTensor.GetPhyAddr());
        __ubuf__ Q_T *ubDstAddr = (__ubuf__ Q_T *)(antiKvTensorAsB16.GetPhyAddr());
        AntiquantVFImplBIMxfp4<Q_T>(ubSrcAddr, ubDstAddr, static_cast<uint32_t>(dealRow));
 
        LocalTensor<Q_T> kRopeUb = srcTensor[256].template ReinterpretCast<Q_T>();
        LocalTensor<Q_T> kRopeUbNz = antiKvTensorAsB16[constInfo.dSizeNope * QSFA_RECENT_LOAD_NZ_ROWS];
        Copy(kRopeUbNz, kRopeUb,
             constInfo.dSizeRope,
             static_cast<uint8_t>(dealRow),
             {
                 QSFA_RECENT_LOAD_NZ_ROWS,
                 1,
                 1,
                 kGlmRowBlocks
             });
        return;
    }
    // srcTensor是nope(512) + nope(64) + scale + pad, dstTensor是nope(512) + rope(64)
    AntiquantVFFp8D448<Q_T, KV_T>(antiKvTensorAsB16, srcTensor, dealRow);

    LocalTensor<Q_T> kRopeUb = srcTensor[constInfo.dSizeNope].template ReinterpretCast<Q_T>();
    LocalTensor<Q_T> kRopeUbNz = antiKvTensorAsB16[constInfo.dSizeNope * (16 + 1)]; // V0单次处理16行数据
    Copy(kRopeUbNz, kRopeUb,
        constInfo.dSizeRope, // mask 处理多少列数据
        static_cast<uint8_t>(dealRow), // repeatTime, 每次处理多少个block
        {
            17, // dst stride
            1, // src stride
            1, // dst repeat stride
            21 // src repeat stride, 640 / 32   // 640 -> 672 : 20 -> 21
        });
}

#if QSFA_RECENT_ROUTE_HOT
TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void
Recent128QSFAVectorService<TEMPLATE_ARGS>::DequantKvRouted(
    LocalTensor<Q_T> kvNz, LocalTensor<KV_T> packed, int64_t rows, ConstInfo &constInfo)
{
    if (!recentRouteActive || !recentHotMask) {
        DequantKv(kvNz, packed, rows, constInfo);
        return;
    }
#if GLM_FP8_RECENT
    // Mixed and all-hot tiles both need this step. DMA already put BF16
    // RoPE into NZ. The main kernel KV_T is int8_t for C4 transport only.
    // Instantiating this VF with int8_t would decode *signed integers*.
#if GLM_FP8_MASKED
    __ubuf__ int8_t *hotSrc = (__ubuf__ int8_t *)packed.GetPhyAddr();
    AntiquantVFImplFp8D448<Q_T, fp8_e4m3fn_t, kGlmRowBytes, QSFA_RECENT_LOAD_NZ_ROWS, true>(
        hotSrc, (__ubuf__ Q_T *)kvNz.GetPhyAddr(), (__ubuf__ float *)(hotSrc + 512),
        static_cast<uint32_t>(rows), recentHotMask);
#else
    for (int64_t row = 0; row < rows;) {
        if (!(recentHotMask & (uint32_t(1) << row))) {
            ++row;
            continue;
        }
        const int64_t first = row;
        do { ++row; } while (row < rows && (recentHotMask & (uint32_t(1) << row)));
        __ubuf__ int8_t *hot = (__ubuf__ int8_t *)packed.GetPhyAddr() + first * kGlmRowBytes;
        __ubuf__ Q_T *dst = (__ubuf__ Q_T *)kvNz.GetPhyAddr() + first * 16;
        AntiquantVFImplFp8D448<Q_T, fp8_e4m3fn_t, kGlmRowBytes, QSFA_RECENT_LOAD_NZ_ROWS>(
            hot, dst, (__ubuf__ float *)(hot + 512), static_cast<uint32_t>(row - first), 0);
    }
#endif
#endif
    // A full 32-row tile must not evaluate the undefined uint32_t(1) << 32.
    const uint32_t validMask = rows == 32 ? uint32_t(0xffffffffu) :
        (uint32_t(1) << static_cast<uint32_t>(rows)) - 1;
    if ((recentHotMask & validMask) == validMask) {
        return; // All hot: nothing to decode from C4.
    }
    __ubuf__ uint8_t *src = (__ubuf__ uint8_t *)(packed.GetPhyAddr());
    __ubuf__ Q_T *dst = (__ubuf__ Q_T *)(kvNz.GetPhyAddr());
    AntiquantVFImplBIMxfp4Routed<Q_T>(src, dst, static_cast<uint32_t>(rows), recentHotMask);
    LocalTensor<Q_T> ropeSrc = packed[256].template ReinterpretCast<Q_T>();
    LocalTensor<Q_T> ropeDst = kvNz[constInfo.dSizeNope * QSFA_RECENT_LOAD_NZ_ROWS];
    // Copy only contiguous cold runs. A single unmasked native Rope Copy
    // would overwrite BF16 hot rows with uninitialised packed payload.
    int64_t row = 0;
    while (row < rows) {
        if (recentHotMask & (uint32_t(1) << row)) {
            ++row;
            continue;
        }
        const int64_t first = row;
        while (row < rows && !(recentHotMask & (uint32_t(1) << row))) {
            ++row;
        }
        Copy(ropeDst[first * 16], ropeSrc[first * (kGlmRowBytes / sizeof(Q_T))], constInfo.dSizeRope,
            static_cast<uint8_t>(row - first), {QSFA_RECENT_LOAD_NZ_ROWS, 1, 1, kGlmRowBlocks});
    }
}
#endif

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::CopyOutKvUb2L1(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    LocalTensor<Q_T> antiKvTensorAsB16, int64_t dealRow, int64_t s2StartIdx,
    const RunInfo &runInfo, ConstInfo &constInfo)
{
    uint64_t blockElementNum = 16;
    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = (constInfo.dSizeNope + constInfo.dSizeRope) / blockElementNum;
    dataCopyParams.blockLen = dealRow;
    dataCopyParams.srcGap = QSFA_RECENT_LOAD_NZ_ROWS - dealRow;
    dataCopyParams.dstGap = Align16Func(runInfo.s2RealSize) - dealRow;

    LocalTensor<Q_T> dst = outputL1.GetTensor<Q_T>();
    DataCopy(dst[s2StartIdx * blockElementNum], antiKvTensorAsB16, dataCopyParams);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::CopyOutKvUb2Gm(
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm, LocalTensor<Q_T> antiKvTensorAsB16,
    int64_t dealRow, int64_t s2StartIdx, const RunInfo &runInfo, ConstInfo &constInfo)
{
    GlobalTensor<Q_T> v0ResGmTensor = v0ResGm.template GetTensor<Q_T>();
    uint64_t blockElementNum = 16;
    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = (constInfo.dSizeNope + constInfo.dSizeRope) / blockElementNum;
    dataCopyParams.blockLen = dealRow;
    dataCopyParams.srcGap = QSFA_RECENT_LOAD_NZ_ROWS - dealRow;
    dataCopyParams.dstGap = Align16Func(runInfo.s2RealSize) - dealRow;
    DataCopy(v0ResGmTensor[s2StartIdx * blockElementNum], antiKvTensorAsB16, dataCopyParams);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::CalSparseCalSize(const RunInfo &runInfo, ConstInfo &constInfo)
{
    if constexpr (IS_SPLIT_G) {
        uint32_t aicIdx = constInfo.aivIdx >> 1U;
        uint32_t v0S2SizeFirstCore = CeilDiv(runInfo.s2RealSize, 2);
        uint32_t v0S2SizeSecondCore = runInfo.s2RealSize - v0S2SizeFirstCore;
        if (aicIdx % 2U == 0) {
            if (GetSubBlockIdx() == 0) {
                qsfaSparseCalSize = CeilDiv(v0S2SizeFirstCore, 2); // 2: Vector split size for first core (first half)
                sparseS2Start = 0;
            } else {
                // 2: Vector split size for first core (second half)
                qsfaSparseCalSize = v0S2SizeFirstCore - CeilDiv(v0S2SizeFirstCore, 2);
                sparseS2Start = CeilDiv(v0S2SizeFirstCore, 2); // 2: Start offset for second half of first core
            }
        } else {
            if (GetSubBlockIdx() == 0) {
                qsfaSparseCalSize = CeilDiv(v0S2SizeSecondCore, 2); // 2: Same as above
                sparseS2Start = v0S2SizeFirstCore;
            } else {
                qsfaSparseCalSize = v0S2SizeSecondCore - CeilDiv(v0S2SizeSecondCore, 2); // 2: Same as above
                sparseS2Start = v0S2SizeFirstCore + CeilDiv(v0S2SizeSecondCore, 2); // 2: Same as above
            }
        }
        sparseS2End = sparseS2Start + qsfaSparseCalSize;
    } else {
        int64_t s2PerVecLoop = 2LL;
        int64_t vecNum = 2LL;
        int64_t s2Loops = CeilDiv(CeilDiv(runInfo.s2RealSize, vecNum), s2PerVecLoop);
        sparseS2Start = GetSubBlockIdx() == 0 ? 0 : s2Loops * s2PerVecLoop;
        sparseS2End = GetSubBlockIdx() == 0 ? s2Loops * s2PerVecLoop : runInfo.s2RealSize;
        qsfaSparseCalSize = sparseS2End - sparseS2Start;
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::ProcessVec0(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm,
    const RunInfo &runInfo, ConstInfo &constInfo)
{
    outputL1.WaitCrossCore(); // 核间同步
    blockSize = constInfo.blockSize;
    maxBlockNumPerBatch = constInfo.maxBlockNumPerBatch;

    CalSparseCalSize(runInfo, constInfo);
    ProcessSparseKv(outputL1, v0ResGm, runInfo, constInfo);

    if constexpr (IS_SPLIT_G) {
        CrossCoreSetFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15); // 15: 跨核同步标志位值
        CrossCoreWaitFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15); // 15: 跨核同步标志位值
    }

    outputL1.SetCrossCore(); // 核间同步
    if constexpr (IS_SPLIT_G) {
        v0ResGm.SetCrossCore();
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::ProcessSparseKv(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputL1,
    Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> &v0ResGm, const RunInfo &runInfo, ConstInfo &constInfo)
{
    if (qsfaSparseCalSize == 0) {
        return;
    }
    // Left-closed, right-open interval
    // 4x = 2x + 2x
    // 4x + 1 = (2x + 2) + (2x - 1)
    // 4x + 2 = (2x + 2) + (2x)
    // 4x + 3 = (2x + 2) + (2x + 1)
#if QSFA_RECENT_ROUTE_HOT
    PrepareRecentQuery(runInfo, constInfo);
#endif
    int64_t s2Start = sparseS2Start;
    int64_t s2 = sparseS2Start;
    bool meetEnd = false;
    int64_t token0Idx, token1Idx; // 拷贝进入的两个token的index
    // 处理一个s2的base块
    while ((s2 < sparseS2End) && !meetEnd) { // 拷贝到s2End或者遇到-1
        int64_t dealRow = 0;
#if QSFA_RECENT_ROUTE_HOT
        recentHotMask = 0;
#if GLM_B_SPARSE_ROWS
        recentHotCount = 0;
#endif
#endif
        // 1、copy kv in, gm ->ub
        LocalTensor<KV_T> kvInUb = stage0InQue.AllocTensor<KV_T>();
        while (dealRow < Min(QSFA_RECENT_LOAD_ROWS, qsfaSparseCalSize) && s2<sparseS2End) {
            GetRealCmpS2Idx(token0Idx, token1Idx, s2, runInfo, constInfo);
            s2 += 2; // 每次搬运2行
            if (token0Idx== -1 && token1Idx == -1) {
                meetEnd = true;
                break;
            }
            dealRow += CopyInKvSparse(kvInUb, dealRow, token0Idx, token1Idx, runInfo, constInfo);
            if (token1Idx == -1) {
                meetEnd = true;
                break;
            }
        }
        if (dealRow  == 0) {
            stage0InQue.FreeTensor(kvInUb);
            return;
        }
#if GLM_B_OVERLAP_HOT
        // Signal cold MTE2 -> V before BF16 transfers. This event covers
        // only packed C4 rows and cannot stall cold VF on the hot DMA.
        stage0InQue.EnQue(kvInUb);
#endif
#if QSFA_RECENT_EARLY_HOT
        LocalTensor<Q_T> kvDequantOutUb;
        const bool hasEarlyHot = recentRouteActive && recentHotMask != 0;
        if (hasEarlyHot) {
            kvDequantOutUb = stage0OutQue.AllocTensor<Q_T>();
            // Keep V->MTE2 for output-buffer reuse. Issue hot DMA BEFORE
            // the VECIN queue's MTE2->V join, alongside the cold transfers.
            ReadRecentHotRows(kvDequantOutUb, dealRow);
        }
#endif
#if !GLM_B_OVERLAP_HOT
        stage0InQue.EnQue(kvInUb);
#endif
        kvInUb = stage0InQue.DeQue<KV_T>();

        // 2、dequant by vf
#if QSFA_RECENT_EARLY_HOT
        if (!hasEarlyHot) {
            // Cold-only tiles retain the original allocation/queue order.
            kvDequantOutUb = stage0OutQue.AllocTensor<Q_T>();
        }
        DequantKvRouted(kvDequantOutUb, kvInUb, dealRow, constInfo);
#if GLM_B_OVERLAP_HOT
        // VF writes only cold NZ rows. MTE3 must wait on BOTH producers:
        // hot MTE2 via this event, cold V via the VECOUT queue below.
        WaitRecentHotRows();
#else
        // Both cold and hot MTE2 writes completed at input DeQue above.
        // The normal output V->MTE3 queue join below completes the transitive
        // MTE2->V->MTE3 dependency. No second MTE2->MTE3 event is needed.
#endif
#else
        LocalTensor<Q_T> kvDequantOutUb = stage0OutQue.AllocTensor<Q_T>();
#if QSFA_RECENT_ROUTE_HOT
        // Hot DMA writes only hot NZ rows; masked VF/Rope writes only cold
        // rows. Reuse ownership is handed off BEFORE cold decode, not after.
        ReadRecentHotRows(kvDequantOutUb, dealRow);
        DequantKvRouted(kvDequantOutUb, kvInUb, dealRow, constInfo);
        WaitRecentHotRows();
#else
        DequantKv(kvDequantOutUb, kvInUb, dealRow, constInfo);
        if (recentEnabled) {
            OverlayRecentHotRows(kvDequantOutUb, dealRow, runInfo, constInfo);
        }
#endif
#endif
        stage0InQue.FreeTensor(kvInUb);
        stage0OutQue.EnQue(kvDequantOutUb);
        kvDequantOutUb = stage0OutQue.DeQue<Q_T>();

        // 3、copy kv out, ub -> l1
        if constexpr (IS_SPLIT_G) {
            CopyOutKvUb2Gm(v0ResGm, kvDequantOutUb, dealRow, s2Start, runInfo, constInfo);
        } else {
            CopyOutKvUb2L1(outputL1, kvDequantOutUb, dealRow, s2Start, runInfo, constInfo);
        }
        s2Start += dealRow;
        stage0OutQue.FreeTensor(kvDequantOutUb);
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::ProcessVec1(
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf, RunInfo &runInfo,
    ConstInfo &constInfo)
{
    bmm1ResBuf.WaitCrossCore();

    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
    LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod2].template Get<float>();
    LocalTensor<float> qsfaExpUb = this->softmaxExpBuf[runInfo.taskIdMod2].template Get<T>();
    int64_t stage1Offset = runInfo.taskIdMod2;
    auto stage1CastTensor = this->stage1OutQue[stage1Offset].template AllocTensor<Q_T>();

    LocalTensor<T> apiTmpBuffer = this->commonTBuf.template Get<T>();
    LocalTensor<T> mmRes = bmm1ResBuf.template GetTensor<T>();

    ProcessVec1SoftmaxDispatchQSFA(stage1CastTensor, mmRes, sumUb, maxUb, apiTmpBuffer, runInfo, constInfo);

    bmm1ResBuf.SetCrossCore();
    // ===================DataCopy to L1 ====================
    this->stage1OutQue[stage1Offset].template EnQue(stage1CastTensor);
    this->stage1OutQue[stage1Offset].template DeQue<Q_T>();

    LocalTensor<Q_T> mm2AL1Tensor =
        outputBuf.GetTensor<Q_T>(s2BaseSize * constInfo.dSizeV);

    if (likely(runInfo.halfMRealSize != 0)) {
        DataCopy(mm2AL1Tensor[constInfo.subBlockIdx * (BLOCK_BYTE / sizeof(Q_T)) * (runInfo.mRealSize - runInfo.halfMRealSize)],
            stage1CastTensor, {s2BaseSize / 16, (uint16_t)runInfo.halfMRealSize,
            (uint16_t)(vec1Srcstride - runInfo.halfMRealSize),
            (uint16_t)(Align16Func(runInfo.mRealSize) - runInfo.halfMRealSize)});
    }

    this->stage1OutQue[stage1Offset].template FreeTensor(stage1CastTensor);

    outputBuf.SetCrossCore();
    if (runInfo.s2LoopCount != 0) {
        SFAUpdateExpSumAndExpMax<T>(sumUb, maxUb, qsfaExpUb, sumUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize);
    }
#if !QSFA_RECENT_KV_SPLIT
    if (constInfo.returnSoftmaxLse && runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        CopyFALseToGm(runInfo, constInfo);
    }
#endif
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::ProcessVec1SoftmaxDispatchQSFA(
    LocalTensor<Q_T> &stage1CastTensor, LocalTensor<T> &mmRes, LocalTensor<float> &sumUb,
    LocalTensor<float> &maxUb, LocalTensor<T> &apiTmpBuffer, RunInfo &runInfo,
    ConstInfo &constInfo)
{
    // 空行/部分行防护: 未拷贝的陈旧score列置minValue, 经scale后仍远小于有效score, 不参与max/sum
    // 当 s2RealSize < s2BaseSize (e.g. aslk=66, s2BaseSize=128), BMM1 仍对 128 列做 matmul,
    // 但 L1 中只有 s2RealSize 行有效 KV; 多出的列是陈旧数据, 必须屏蔽.
    int64_t sparseValidRows = CalcSparseValidRows(runInfo, constInfo);
    if (sparseValidRows < constInfo.s2BaseSize) {
        MaskSparseInvalidScore(mmRes, negativeFloatScalar, runInfo.halfMRealSize, sparseValidRows);
    }
    if (runInfo.s2LoopCount == 0) {
        if (likely(runInfo.s2RealSize == 128)) { // s2RealSize等于128分档, VF内常量化减少if判断
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::EQ_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize <= 64) { // s2RealSize小于等于64分档, VF内常量化减少if判断
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_0_AND_LTE_64_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize, runInfo.s2RealSize,
                static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize < 128) { // s2RealSize小于128分档, VF内常量化减少if判断
            ProcessVec1Vf<T, Q_T, false, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_64_AND_LTE_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize, static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        }
    } else {
        if (likely(runInfo.s2RealSize == 128)) { // s2RealSize等于128分档, VF内常量化减少if判断
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::EQ_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize, static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize <= 64) { // s2RealSize小于等于64分档, VF内常量化减少if判断
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_0_AND_LTE_64_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize, static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        } else if (runInfo.s2RealSize < 128) { // s2RealSize小于128分档, VF内常量化减少if判断
            ProcessVec1Vf<T, Q_T, true, s1BaseSize, s2BaseSize, FaVectorApi::OriginNRange::GT_64_AND_LTE_128_SFA>(
                stage1CastTensor, mmRes, sumUb, maxUb, maxUb, apiTmpBuffer, runInfo.halfMRealSize,
                runInfo.s2RealSize, static_cast<T>(constInfo.softmaxScale), negativeFloatScalar);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::ProcessVec2(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm2ResBuf, RunInfo &runInfo,
    ConstInfo &constInfo)
{
    bmm2ResBuf.WaitCrossCore();

    if (unlikely(runInfo.vec2MBaseSize == 0)) {
        bmm2ResBuf.SetCrossCore();
        return;
    }
    runInfo.vec2MRealSize = runInfo.vec2MBaseSize;
    runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
    int64_t qsfaVec2CalcSize = runInfo.vec2MRealSize * qsfaDTemplateAlign64;

    LocalTensor<T> vec2ResUb = this->stage2OutBuf.template Get<T>();
    LocalTensor<T> mmRes = bmm2ResBuf.template GetTensor<T>();

    WaitFlag<HardEvent::MTE3_V>(mte3ToVId[0]);
    if (unlikely(runInfo.s2LoopCount == 0)) {
        DataCopy(vec2ResUb, mmRes, qsfaVec2CalcSize);
    } else {
        LocalTensor<T> qsfaExpUb = softmaxExpBuf[runInfo.taskIdMod2].template Get<T>();
        if (runInfo.s2LoopCount < runInfo.s2LoopLimit) {
            FlashUpdateNew<T, Q_T, OUTPUT_T, qsfaDTemplateAlign64, false, false>(
                vec2ResUb, mmRes, vec2ResUb, qsfaExpUb, qsfaExpUb, runInfo.vec2MRealSize,
                qsfaDTemplateAlign64, 1.0, 1.0);
        } else {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
            FlashUpdateLastNew<T, Q_T, OUTPUT_T, qsfaDTemplateAlign64, false, false>(
                vec2ResUb, mmRes, vec2ResUb, qsfaExpUb, qsfaExpUb, sumUb, runInfo.vec2MRealSize,
                qsfaDTemplateAlign64, 1.0, 1.0);
        }
    }

    bmm2ResBuf.SetCrossCore();
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        if (unlikely(runInfo.s2LoopCount == 0)) {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
            LastDivNew<T, Q_T, OUTPUT_T, qsfaDTemplateAlign64, false>(
                vec2ResUb, vec2ResUb, sumUb, runInfo.vec2MRealSize, qsfaDTemplateAlign64, 1.0);
        }
        // 全无效行attention_out写0, 避免陈旧L1数据经BMM2污染输出
        LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod2].template Get<float>();
        ZeroInvalidAttnOut(vec2ResUb, maxUb, negativeFloatScalar * constInfo.softmaxScale,
            runInfo.vec2MRealSize, qsfaDTemplateAlign64, qsfaDTemplateAlign64);
        // Clean residual NaN from partial-valid rows: when s2RealSize < s2BaseSize,
        // BMM2's V input contains stale L1 data (possibly NaN) in rows
        // [s2RealSize..s2BaseSize-1]. P is ~0 for those columns but 0*NaN=NaN.
        CleanNaNAttnOut(vec2ResUb, runInfo.vec2MRealSize, qsfaDTemplateAlign64, qsfaDTemplateAlign64);

        this->CopyOutAttentionOut(runInfo, constInfo, vec2ResUb, 0, qsfaVec2CalcSize);
#if QSFA_RECENT_KV_SPLIT
        // CopyFALseToGm canonicalizes an empty max/sum IN PLACE. Keep the
        // original sentinel until ZeroInvalidAttnOut has zeroed any 0/0 or
        // stale-V contribution above. Only the independent reduction consumes
        // the canonicalized (max=0,sum=0) FP32 state after this kernel finishes.
        // Output DMA reads stage2OutBuf; stats DMA reads the separate lseBuf.
        this->CopyFALseToGm(runInfo, constInfo);
#endif
    }
    SetFlag<HardEvent::MTE3_V>(mte3ToVId[0]);
}

TEMPLATES_DEF_NO_DEFAULT
template <typename VEC2_RES_T>
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::Bmm2DataCopyOut (RunInfo &runInfo, ConstInfo &constInfo,
    LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, int64_t qsfaVec2CalcSize)
{
#if QSFA_RECENT_KV_SPLIT
    static_assert(std::is_same<VEC2_RES_T, float>::value,
        "KV-split partial output must remain FP32 before final reduction");
    const uint64_t row = static_cast<uint64_t>(kvSplitTaskId) * s1BaseSize +
        constInfo.subBlockIdx * (s1BaseSize / CV_RATIO);
    SetFlag<HardEvent::V_MTE3>(vToMte3Id[0]);
    WaitFlag<HardEvent::V_MTE3>(vToMte3Id[0]);
    DataCopyExtParams copy;
    copy.blockLen = constInfo.dSizeV * sizeof(float);
    copy.srcStride = (qsfaDTemplateAlign64 - constInfo.dSizeV) * sizeof(float) / BUFFER_SIZE_BYTE_32B;
    copy.dstStride = 0;
    copy.blockCount = runInfo.vec2MRealSize;
    DataCopyPad(kvSplitOutputGm[row * dVTemplateType], vec2ResUb, copy);
#else
    LocalTensor<OUTPUT_T> attenOut;
    int64_t dSizeAligned64 = (int64_t)qsfaDTemplateAlign64;

    attenOut.SetAddr(vec2ResUb.address_);
    Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, qsfaVec2CalcSize);
    SetFlag<HardEvent::V_MTE3>(vToMte3Id[0]);
    WaitFlag<HardEvent::V_MTE3>(vToMte3Id[0]);

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockLen = constInfo.dSizeV * sizeof(OUTPUT_T);
    dataCopyParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) >> 4; // 以32B为单位偏移，bf16类型即偏移16个数，右移4
    dataCopyParams.dstStride = constInfo.attentionOutStride;
    dataCopyParams.blockCount = runInfo.vec2MRealSize;

    DataCopyPad(this->attentionOutGm[runInfo.attentionOutOffset], attenOut, dataCopyParams);
#endif
}

TEMPLATES_DEF_NO_DEFAULT
template <typename VEC2_RES_T>
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::CopyOutAttentionOut(
    RunInfo &runInfo, ConstInfo &constInfo, LocalTensor<VEC2_RES_T> &vec2ResUb,
    int64_t vec2S1Idx, int64_t qsfaVec2CalcSize)
{
    this->Bmm2DataCopyOut(runInfo, constInfo, vec2ResUb, vec2S1Idx, qsfaVec2CalcSize);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::InitOutputSingleCore(ConstInfo &constInfo)
{
    uint32_t coreNum = GetBlockNum();
    uint64_t totalOutputSize = 0;

    // n2 = 1, n1 = gn2 = gSize
    if constexpr (LAYOUT_T == QSFA_LAYOUT::BSND) {
        totalOutputSize = constInfo.bSize * constInfo.gSize * constInfo.s1Size * constInfo.dSizeV;
    } else if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
        totalOutputSize = constInfo.s1Size * constInfo.gSize * constInfo.dSizeV;
    }

    if (coreNum != 0) {
        uint64_t singleCoreSize = (totalOutputSize + (CV_RATIO * coreNum) - 1) / (CV_RATIO * coreNum);
        uint64_t tailSize = totalOutputSize - constInfo.aivIdx * singleCoreSize;
        uint64_t singleInitOutputSize = tailSize < singleCoreSize ? tailSize : singleCoreSize;
        // PRINTF("totalOutputSize: %u  singleCoreSize: %u   tailSize: %u singleInitOutputSize: %u\n", totalOutputSize, singleCoreSize, tailSize, singleInitOutputSize);
        if (singleInitOutputSize > 0) {
            SetFlag<AscendC::HardEvent::MTE3_V>(0);
            WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            matmul::InitOutput<OUTPUT_T>(this->attentionOutGm[constInfo.aivIdx * singleCoreSize], singleInitOutputSize, 0);
            SetFlag<AscendC::HardEvent::MTE3_V>(0);
            WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }
    }

    if (constInfo.returnSoftmaxLse) {
        uint64_t totalReturnSoftmaxSize = 0;
        if constexpr (LAYOUT_T == QSFA_LAYOUT::BSND) {
            totalReturnSoftmaxSize = constInfo.bSize * constInfo.n2Size * constInfo.s1Size * constInfo.gSize;
        } else if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
            totalReturnSoftmaxSize = constInfo.n2Size * constInfo.s1Size * constInfo.gSize;
        }
        if (coreNum != 0 && totalReturnSoftmaxSize > 0) {
            uint64_t singleCoreSoftmaxSize = (totalReturnSoftmaxSize + (CV_RATIO * coreNum) - 1) / (CV_RATIO * coreNum);
            uint64_t tailSoftmaxSize = totalReturnSoftmaxSize - constInfo.aivIdx * singleCoreSoftmaxSize;
            uint64_t singleInitSoftmaxSize =
                tailSoftmaxSize < singleCoreSoftmaxSize ? tailSoftmaxSize : singleCoreSoftmaxSize;
            // PRINTF("totalReturnSoftmaxSize: %u  singleCoreSoftmaxSize: %u   tailSoftmaxSize: %u singleInitSoftmaxSize: %u\n", totalReturnSoftmaxSize, singleCoreSoftmaxSize, tailSoftmaxSize, singleInitSoftmaxSize);
            if (constInfo.aivIdx * singleCoreSoftmaxSize < totalReturnSoftmaxSize && singleInitSoftmaxSize > 0) {
                matmul::InitOutput<float>(this->softmaxMaxGm[constInfo.aivIdx * singleCoreSoftmaxSize],
                                          singleInitSoftmaxSize, static_cast<float>(-std::numeric_limits<float>::infinity()));
                SetFlag<AscendC::HardEvent::MTE3_V>(0);
                WaitFlag<AscendC::HardEvent::MTE3_V>(0);
                matmul::InitOutput<float>(this->softmaxSumGm[constInfo.aivIdx * singleCoreSoftmaxSize],
                                          singleInitSoftmaxSize, 0);
                SetFlag<AscendC::HardEvent::MTE3_V>(0);
                WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }
        }
    }
    SyncAll();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::CleanOutput(__gm__ uint8_t *attentionOut,
                                                                     __gm__ uint8_t *softmaxMax,
                                                                     __gm__ uint8_t *softmaxSum, ConstInfo &constInfo)
{
    if ASCEND_IS_AIV {
        this->attentionOutGm.SetGlobalBuffer((__gm__ OUTPUT_T *)attentionOut);
        this->softmaxSumGm.SetGlobalBuffer((__gm__ float *)(softmaxSum));
        this->softmaxMaxGm.SetGlobalBuffer((__gm__ float *)(softmaxMax));
        if (constInfo.needInit == 1) {
            InitOutputSingleCore(constInfo);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::InitGlobalBuffer(__gm__ uint8_t *key,
__gm__ uint8_t *value, __gm__ uint8_t *sparseIndices, __gm__ uint8_t *blockTable)
{
    keyGm.SetGlobalBuffer((__gm__ KV_T *)(key));
    SparseIndicesGm.SetGlobalBuffer((__gm__ int32_t *)sparseIndices);
    if constexpr (isPa) {
        blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::CopyFALseToGm(RunInfo &runInfo, ConstInfo &constInfo)
{
    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod2].template Get<float>();
    LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod2].template Get<float>();

    size_t alignedSize = (sizeof(float) * runInfo.halfMRealSize + 31) / 32 * 32 / sizeof(float);

#if QSFA_RECENT_KV_SPLIT
    const uint64_t lseOffset = static_cast<uint64_t>(kvSplitTaskId) * s1BaseSize +
        constInfo.subBlockIdx * (s1BaseSize / CV_RATIO);
#else
    int64_t lseOffset = runInfo.softmaxLseOffset;
#endif
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = 1;
    dataCopyParams.blockLen = sizeof(float) * runInfo.halfMRealSize;
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    WaitFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);
    // 全无效行(max为minValue*scale)写0, 下游lse = 0 + log(0) = -inf
    ZeroInvalidLse(maxUb, sumUb, negativeFloatScalar * constInfo.softmaxScale, runInfo.halfMRealSize);
    DataCopy(lseUb, maxUb, alignedSize);
    SetFlag<HardEvent::V_MTE3>(vToMte3LseOutId);
    WaitFlag<HardEvent::V_MTE3>(vToMte3LseOutId);
    DataCopyPad(this->softmaxMaxGm[lseOffset], lseUb, dataCopyParams);
    SetFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);

    WaitFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);
    DataCopy(lseUb, sumUb, alignedSize);
    SetFlag<HardEvent::V_MTE3>(vToMte3LseOutId);
    WaitFlag<HardEvent::V_MTE3>(vToMte3LseOutId);
    DataCopyPad(this->softmaxSumGm[lseOffset], lseUb, dataCopyParams);
    SetFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::SoftmaxInitBuffer()
{
    constexpr uint32_t softmaxBufSize = 256; // VF单次操作256Byte
    tPipe->InitBuffer(softmaxSumBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxSumBuf[1], softmaxBufSize);
    tPipe->InitBuffer(softmaxMaxBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxMaxBuf[1], softmaxBufSize);
    tPipe->InitBuffer(softmaxExpBuf[0], softmaxBufSize);
    tPipe->InitBuffer(softmaxExpBuf[1], softmaxBufSize);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo)
{
    // ub buffer
    SoftmaxInitBuffer();

    tPipe->InitBuffer(commonTBuf, 512); // commonTBuf内存申请512B
    tPipe->InitBuffer(lseBuf, 512); // lseBuf内存申请512B
    lseUb = this->lseBuf.template Get<float>();
    tPipe->InitBuffer(stage0InQue, QSFA_RECENT_INPUT_BUFFERS,
        dVTemplateTypeInput * QSFA_RECENT_LOAD_ROWS * sizeof(KV_T));
    // 576 BF16 feature values; NZ feature-block stride is load rows + 1.
    tPipe->InitBuffer(stage0OutQue, QSFA_RECENT_OUTPUT_BUFFERS,
        576 * QSFA_RECENT_LOAD_NZ_ROWS * sizeof(Q_T));

    tPipe->InitBuffer(stage1OutQue[0], 1, vec1Srcstride * s2BaseSize * sizeof(Q_T));
    tPipe->InitBuffer(stage1OutQue[1], 1, vec1Srcstride * s2BaseSize * sizeof(Q_T));
    tPipe->InitBuffer(stage2OutBuf, (s1BaseSize / CV_RATIO) * qsfaDTemplateAlign64 * sizeof(T));

    mte3ToVId[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    mte3ToVId[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();

    vToMte3Id[0] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    vToMte3Id[1] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    SetFlag<HardEvent::MTE3_V>(mte3ToVId[0]);
    SetFlag<HardEvent::MTE3_V>(mte3ToVId[1]);

    mte3ToVLseOutId = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    vToMte3LseOutId = GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>();
    SetFlag<HardEvent::MTE3_V>(mte3ToVLseOutId);
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::InitCubeVecSharedParams(
    CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx)
{
    auto &sparseAttnSharedkvBaseParams = this->tilingData->baseParams;
    sharedParams.bSize = sparseAttnSharedkvBaseParams.batchSize;
    sharedParams.n2Size = 1;
    sharedParams.s1Size = sparseAttnSharedkvBaseParams.qSeqSize;
    sharedParams.s2Size = sparseAttnSharedkvBaseParams.seqSize;
    sharedParams.gSize = sparseAttnSharedkvBaseParams.nNumOfQInOneGroup;

    sharedParams.sparseBlockCount = sparseAttnSharedkvBaseParams.sparseBlockCount;
    sharedParams.maskMode = sparseAttnSharedkvBaseParams.sparseMode;
    sharedParams.layoutType = sparseAttnSharedkvBaseParams.outputLayout;
    sharedParams.dSizeRope = 64; // 64: 编码维度
    sharedParams.softmaxScale = sparseAttnSharedkvBaseParams.scaleValue;
    sharedParams.dSize = 576; // 576: 模型特征维度(dSize)
    sharedParams.dSizeVInput = sparseAttnSharedkvBaseParams.dSizeVInput;
    sharedParams.usedCoreNum = this->tilingData->singleCoreParams.usedCoreNum;
    if constexpr (isPa) {
        sharedParams.blockSize = sparseAttnSharedkvBaseParams.blockSize;
        sharedParams.maxBlockNumPerBatch = sparseAttnSharedkvBaseParams.maxBlockNumPerBatch;
    }

    sharedParams.isActualSeqLengthsNull = sparseAttnSharedkvBaseParams.isActualLenDimsNull;
    sharedParams.isActualSeqLengthsKVNull = sparseAttnSharedkvBaseParams.isActualLenDimsKVNull;
    sharedParams.returnSoftmaxLse = sparseAttnSharedkvBaseParams.returnSoftmaxLse != 0;

    ComputeNeedInitQSFA(sharedParams);

    if ASCEND_IS_AIV {
        if (subBlockIdx == 0) {
            auto qsfaTempTilingSSbuf = reinterpret_cast<__ssbuf__ uint32_t*>(0); // 从ssbuf的0地址开始拷贝
            auto tempTiling = reinterpret_cast<uint32_t *>(&sharedParams);

            #pragma unroll
            for (int i = 0; i < sizeof(CVSharedParams) / sizeof(uint32_t); ++i, ++qsfaTempTilingSSbuf, ++tempTiling) {
                *qsfaTempTilingSSbuf = *tempTiling;
            }

            CrossCoreSetFlag<SYNC_MODE, PIPE_S>(15);
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::ComputeNeedInitQSFA(
    CVSharedParams &sharedParams) const
{
    sharedParams.needInit = 0;
    for (uint32_t bIdx = 0; bIdx < sharedParams.bSize; bIdx++) {
        int64_t s2Size;
        if constexpr (KV_LAYOUT_T == QSFA_LAYOUT::TND) {
            s2Size = (bIdx == 0) ? actualSeqLengthsKVGm.GetValue(bIdx) : \
                (actualSeqLengthsKVGm.GetValue(bIdx) - actualSeqLengthsKVGm.GetValue(bIdx - 1));
        } else {
            if (sharedParams.isActualSeqLengthsKVNull) {
                s2Size = sharedParams.s2Size;
            } else {
                s2Size = actualSeqLengthsKVGm.GetValue(bIdx);
            }
        }

        int64_t s1Size;
        if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
            s1Size = (bIdx == 0) ? cuSeqlensQGm.GetValue(bIdx) : \
                (cuSeqlensQGm.GetValue(bIdx) - cuSeqlensQGm.GetValue(bIdx - 1));
        } else {
            if (sharedParams.isActualSeqLengthsNull) {
                s1Size = sharedParams.s1Size;
            } else {
                s1Size = cuSeqlensQGm.GetValue(bIdx);
            }
        }
        if (s1Size > s2Size || (LAYOUT_T == QSFA_LAYOUT::BSND && s1Size < sharedParams.s1Size)) {
            sharedParams.needInit = 1;
            break;
        }
    }
    // TND 变长 batch: 总有效Q数(cuSeqlensQGm[bSize-1]) < padding后s1Size(qSeqSize) 时,
    // 输出含未计算的padding行, 必须初始化避免残留GM NaN污染
    if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
        if (sharedParams.needInit == 0 &&
            cuSeqlensQGm.GetValue(sharedParams.bSize - 1) < sharedParams.s1Size) {
            sharedParams.needInit = 1;
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT __aicore__ inline void Recent128QSFAVectorService<TEMPLATE_ARGS>::GetExtremeValue(
    T &negativeScalar)
{
    uint32_t tmp1 = NEGATIVE_MIN_VALUE_FP32;
    negativeScalar = *((float *)&tmp1);
}

TEMPLATES_DEF class Recent128QSFAVectorServiceDummy {
public:
    __aicore__ inline Recent128QSFAVectorServiceDummy() {};
    __aicore__ inline void InitRecentHot(__gm__ uint8_t *, __gm__ uint8_t *,
        __gm__ uint8_t *, __gm__ uint8_t *, int64_t, int64_t) {}
#if QSFA_RECENT_BATCHED
    __aicore__ inline void InitServingBatch(__gm__ uint8_t *, __gm__ uint8_t *,
        __gm__ uint8_t *, __gm__ uint8_t *, __gm__ uint8_t *, uint32_t, uint32_t) {}
#endif
#if QSFA_RECENT_KV_SPLIT
    __aicore__ inline void InitKvSplitWorkspace(__gm__ uint8_t *) {}
    __aicore__ inline void InitEmptyKvSplit(const ConstInfo &) {}
#if QSFA_RECENT_BATCHED
    __aicore__ inline void ValidateBatchedKvSplitQuery(uint32_t, bool) {}
#endif
#endif
    __aicore__ inline void CleanOutput(__gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
        __gm__ uint8_t *softmaxSum, ConstInfo &constInfo) {}
    __aicore__ inline void InitGlobalBuffer(__gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *sparseIndices,
        __gm__ uint8_t *blockTable) {}
    __aicore__ inline void InitVecBlock(TPipe *pipe, const KvQuantSparseFlashAttentionTilingDataMla *__restrict tiling,
        CVSharedParams &sharedParams, int32_t aicIdx, uint8_t subBlockIdx, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths) {};
    __aicore__ inline void InitLocalBuffer(TPipe *pipe, ConstInfo &constInfo) {}

    __aicore__ inline void ProcessVec1(Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &outputBuf,
        Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &bmm1ResBuf,
        RunInfo &runInfo,
        ConstInfo &constInfo) {}
    using mm2ResPos = Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>;
    __aicore__ inline void ProcessVec2(mm2ResPos &bmm2ResBuf, RunInfo &runInfo,
        ConstInfo &constInfo) {}
};
}
#endif // RECENT128_C4_SPARSE_FLASH_ATTENTION_SERVICE_VECTOR_MLA_H
