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
 * \file kv_quant_sparse_flash_attention_kernel_mla.h
 * \brief
 */

#ifndef RECENT128_C4_SPARSE_FLASH_ATTENTION_KERNEL_MLA_H
#define RECENT128_C4_SPARSE_FLASH_ATTENTION_KERNEL_MLA_H

// Experimental single-pass Recent128 candidate, derived from the matched C4 source
// exported at 42178380e76cbe3b10605e2c10cf17c0135b8a0e. Not SDK/device validated.
// The original C4 gather/dequant and shared attention pipeline are preserved.
// Hot BF16 rows replace decoded rows before QK/PV, not final attention outputs.
// Initial scope: B1, BF16 Q, packed int8 MXFP4 D512/R64, PA page128,
// sparseBlockSize1, original TopK order/valid-prefix contract, W128.
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#if defined(QSFA_RECENT_SEPARATE_QUERY) && QSFA_RECENT_SEPARATE_QUERY
#include "kv_quant_sparse_flash_attention_service_cube_separate_query_mla.h"
#else
#include "../../../native_c4_source/source/ascendc/kv_quant_sparse_flash_attention/arch35/kv_quant_sparse_flash_attention_service_cube_mla.h"
#endif
#include "kv_quant_sparse_flash_attention_service_vector_mla.h"
#if QSFA_RECENT_KV_SPLIT && QSFA_RECENT_BATCHED
#include "../batched_kv_split_task_map.h"
#endif
#include "../../../native_c4_source/source/ascendc/kv_quant_sparse_flash_attention/arch35/kv_quant_sparse_flash_attention_common_arch35.h"
#include "../../../native_c4_source/source/ascendc/kv_quant_sparse_flash_attention/arch35/kv_quant_sparse_flash_attention_kvcache.h"
#if __has_include("common/op_kernel/CopyInL1.h")
#include "common/op_kernel/CopyInL1.h"
#elif __has_include("common/CopyInL1.h")
#include "common/CopyInL1.h"
#else
#include "../../../native_c4_source/source/ascendc/common/op_kernel/CopyInL1.h"
#endif
#if __has_include("common/op_kernel/matmul.h")
#include "common/op_kernel/matmul.h"
#elif __has_include("common/matmul.h")
#include "common/matmul.h"
#else
#include "../../../native_c4_source/source/ascendc/common/op_kernel/matmul.h"
#endif
#if __has_include("common/op_kernel/FixpipeOut.h")
#include "common/op_kernel/FixpipeOut.h"
#elif __has_include("common/FixpipeOut.h")
#include "common/FixpipeOut.h"
#else
#include "../../../native_c4_source/source/ascendc/common/op_kernel/FixpipeOut.h"
#endif

using matmul::MatmulType;
using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;

namespace BaseApi {
template <typename CubeBlockType, typename VecBlockType> class Recent128KvQuantSparseFlashAttentionMla {
public:
    ARGS_TRAITS;

    __aicore__ inline Recent128KvQuantSparseFlashAttentionMla(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                __gm__ uint8_t *sparseIndices, __gm__ uint8_t* keyScale,
                                __gm__ uint8_t* valueScale, __gm__ uint8_t *blockTable,
                                __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths,
                                __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
                                __gm__ uint8_t *softmaxSum, __gm__ uint8_t *workspace,
                                const KvQuantSparseFlashAttentionTilingDataMla *__restrict tiling,
				                TPipe *tPipe);
    // Retain source Init argument order and consumed field semantics only.
    // Host/device use this prototype's standalone ABI1, NOT the installed ABI.
    // Only AIV uses hot inputs; Cube/shared online softmax remain native.
    __aicore__ inline void InitRecentHot(__gm__ uint8_t *hotLatent,
        __gm__ uint8_t *hotRope, __gm__ uint8_t *ringTags,
        __gm__ uint8_t *queryPositions, int64_t ringCapacity, int64_t window)
    {
        if ASCEND_IS_AIV {
            vecBlock.InitRecentHot(hotLatent, hotRope, ringTags,
                queryPositions, ringCapacity, window);
        }
    }
#if QSFA_RECENT_BATCHED
    #if defined(QSFA_RECENT_SEPARATE_QUERY) && QSFA_RECENT_SEPARATE_QUERY
    __aicore__ inline void InitSeparateQuery(__gm__ uint8_t *rope,
        uint64_t queryTokenStride, uint64_t queryHeadStride,
        uint64_t ropeTokenStride, uint64_t ropeHeadStride, uint32_t headBegin)
    {
        if ASCEND_IS_AIC {
            // InitCalcParamsEach has already mapped this task to a GLOBAL
            // TND row; runInfo.s1oIdx is request-local and cannot replace it.
            #if QSFA_RECENT_KV_SPLIT
            cubeBlock.InitSeparateQuery(rope, queryTokenStride, queryHeadStride,
                ropeTokenStride, ropeHeadStride, kvSplitGlobalRow, headBegin);
            #else
            // Native S1 scheduling can execute multiple GLOBAL query rows on
            // one core. Derive each row from the ordinary TND offset inside
            // the Q load; neither AIC index nor request-local s1oIdx suffices.
            cubeBlock.InitSeparateQuery(rope, queryTokenStride, queryHeadStride,
                ropeTokenStride, ropeHeadStride, 0, headBegin, true);
            #endif
        }
    }
    #endif
    __aicore__ inline void InitServingBatch(__gm__ uint8_t *requestBanks,
        __gm__ uint8_t *requestEpochs, __gm__ uint8_t *ringEpochs,
        __gm__ uint8_t *queryValid, __gm__ uint8_t *faults,
        uint32_t pools, uint32_t queries)
    {
        if ASCEND_IS_AIV {
            vecBlock.InitServingBatch(requestBanks, requestEpochs, ringEpochs,
                queryValid, faults, pools, queries);
        }
#if QSFA_RECENT_KV_SPLIT
        // InitCalcParamsEach mapped this task's GLOBAL TND row through qcum.
        // The input mask, like the native qcum input, is stable for this
        // launch. Both Cube and Vector must take the same no-work branch.
        const bool valid = kvSplitGlobalRow < queries &&
            reinterpret_cast<__gm__ uint8_t *>(queryValid)[kvSplitGlobalRow] != 0;
        if ASCEND_IS_AIV {
            vecBlock.ValidateBatchedKvSplitQuery(kvSplitGlobalRow, kvSplitBatchedMapped);
        }
        // Under the valid-prefix TopK contract, a -1 in this piece's first
        // column proves zero mass. Both core types take the same branch from
        // the existing immutable input metadata; no new SSBUF state is used.
        const bool selected = kvSplitBatchedMapped && valid &&
            recent128_single_pass::BatchedKvSplitHasSelectedPrefix(
                kvSplitSparseIndicesAddr,queries,kvSplitGlobalRow,kvSplitColumnBegin);
        kvSplitBatchedMapped = kvSplitBatchedMapped && valid && selected;
        if (!kvSplitBatchedMapped) {
            if ASCEND_IS_AIV {
                // Every unused task owns a real FP32 partial slice. Never
                // leave a previous graph replay's mass/output in that slice.
                vecBlock.InitEmptyKvSplit(constInfo);
            }
        }
#endif
    }
#endif
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessMainLoop();
    __aicore__ inline void InitGlobalBuffer(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
    __gm__ uint8_t *sparseIndices, __gm__ uint8_t *blockTable, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths,
    __gm__ uint8_t *workspace, const KvQuantSparseFlashAttentionTilingDataMla *__restrict tiling, TPipe *tPipe);
    __aicore__ inline void InitLocalBuffer();
    __aicore__ inline void ComputeConstexpr();
    __aicore__ inline void InitMMResBuf(__gm__ uint8_t *workspace);
    __aicore__ inline void SetRunInfo(RunInfo &runInfo, RunParamStr &runParam, int64_t taskId, int64_t s2LoopCount,
        int64_t s2LoopLimit, int64_t multiCoreInnerIdx);
    __aicore__ inline void ComputeBmm1Tail(RunInfo &runInfo, RunParamStr &runParam);
    __aicore__ inline void InitUniqueConstInfo();
    __aicore__ inline void InitUniqueRunInfo(const RunParamStr &runParam, RunInfo &runInfo);
    __aicore__ inline void ComputeAxisIdxByBnAndGs1(int64_t bnIndex, int64_t gS1Index, RunParamStr &runParam);
    __aicore__ inline void InitCalcParamsEach();
    __aicore__ inline uint64_t GetBalanceActualSeqLengths(GlobalTensor<int32_t> &actualSeqLengths, uint32_t bIdx);
    __aicore__ inline void GetAxisStartIdx(uint32_t bN2EndPrev, uint32_t s1GEndPrev, uint32_t s2EndPrev);

    TPipe *pipe;

    const KvQuantSparseFlashAttentionTilingDataMla *__restrict tilingData;
    static constexpr uint64_t SYNC_MODE = 4;
    static constexpr uint32_t PRELOAD_NUM = 2;
    /* 核间通道 */
    BufferManager<BufferType::UB> ubBufferManager;
    BuffersPolicyDB<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> bmm1Buffers;
    BuffersPolicySingleBuffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> bmm2Buffers;
    BufferManager<BufferType::GM> gmBufferManager;

    // mm2左矩阵P
    BufferManager<BufferType::L1> l1BufferManager;
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> l1RightBuffers;
    CVSharedParams sharedParams;
    /* GM信息 */
    __gm__ int32_t *actualSeqKvlenAddr = nullptr;
    __gm__ int32_t *actualSeqQlenAddr = nullptr;

    GlobalTensor<int32_t> actualSeqLengthsQGm;
    uint32_t usedCoreNum = 0U;
#if QSFA_RECENT_KV_SPLIT
    uint32_t kvSplitCount = 1;
    uint32_t kvSplitColumnBegin = 0;
    uint32_t kvSplitColumns = 0;
#if QSFA_RECENT_BATCHED
    uint32_t kvSplitGlobalRow = 0;
    bool kvSplitBatchedMapped = false;
    __gm__ int32_t *kvSplitSparseIndicesAddr = nullptr;
#endif
#endif

    /* workspace 空间 */
    BuffersPolicy3buff<BufferType::GM, SyncType::CROSS_CORE_SYNC_BACKWARD> v0ResGmBuffers;

    /* 核Index信息 */
    int32_t aicIdx;

    /* 切G时最大s2Loop */
    int64_t maxS2LoopCnt;

    /* 初始化后不变的信息 */
    ConstInfo constInfo;

    /* 模板库Block */
    CubeBlockType cubeBlock;
    VecBlockType vecBlock;

    uint32_t crossCoreSyncBufId = 0;
};

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::Init(
    __gm__ uint8_t *query,
    __gm__ uint8_t *key, __gm__ uint8_t *value,
    __gm__ uint8_t *sparseIndices, __gm__ uint8_t* keyScale,
    __gm__ uint8_t* valueScale, __gm__ uint8_t *blockTable, __gm__ uint8_t *actualSeqLengthsQ,
    __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxMax,
    __gm__ uint8_t *softmaxSum, __gm__ uint8_t *workspace,
    const KvQuantSparseFlashAttentionTilingDataMla *__restrict tiling,
    TPipe *tPipe)
{
    fa_base_matmul::idCounterNum = 0;
    constInfo.subBlockIdx = GetSubBlockIdx();
    if ASCEND_IS_AIC {
        this->aicIdx = GetBlockIdx();
        constInfo.aivIdx = 0;
    } else {
        constInfo.aivIdx = GetBlockIdx();
        this->aicIdx = constInfo.aivIdx >> 1;
        this->tilingData = tiling;
    }

    constInfo.s1BaseSize = 64;
    constInfo.s2BaseSize = 128;

    this->pipe = tPipe;
    vecBlock.InitVecBlock(tPipe, this->tilingData, this->sharedParams, this->aicIdx, constInfo.subBlockIdx, actualSeqLengthsQ, actualSeqLengths);
    if ASCEND_IS_AIV {
        constInfo.bSize = this->sharedParams.bSize;
        constInfo.gSize = this->sharedParams.gSize;
        constInfo.n2Size = this->sharedParams.n2Size;
        constInfo.s1Size = this->sharedParams.s1Size;
        constInfo.needInit = this->sharedParams.needInit;
        constInfo.dSizeV = 512;
        constInfo.returnSoftmaxLse = this->sharedParams.returnSoftmaxLse;
    }
    vecBlock.CleanOutput(attentionOut, softmaxMax, softmaxSum, constInfo);
#if QSFA_RECENT_KV_SPLIT
    if ASCEND_IS_AIV {
        // CleanOutput binds final outputs first; redirect only this candidate's
        // partial states to the independently described FP32 workspace.
        vecBlock.InitKvSplitWorkspace(workspace);
    }
#endif
    /* cube侧不依赖sharedParams的scalar前置 */
    InitMMResBuf(workspace);
    if ASCEND_IS_AIC {
        cubeBlock.InitCubeBlock(pipe, &l1BufferManager, query);
        /* wait kfc message */
        CrossCoreWaitFlag<SYNC_MODE, PIPE_S>(15);
        auto tempTilingSSbuf = reinterpret_cast<__ssbuf__ uint32_t*>(0); // 从ssbuf的0地址开始拷贝
        auto tempTiling = reinterpret_cast<uint32_t *>(&sharedParams);
        #pragma unroll
        for (int i = 0; i < sizeof(CVSharedParams) / sizeof(uint32_t); ++i, ++tempTilingSSbuf, ++tempTiling) {
            *tempTiling = *tempTilingSSbuf;
        }
    }
    this->ComputeConstexpr();
    this->InitGlobalBuffer(query, key, value, sparseIndices, blockTable, actualSeqLengthsQ, actualSeqLengths,
        workspace, tiling, tPipe); // gm设置
    this->InitCalcParamsEach();
    this->InitLocalBuffer();
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::InitCalcParamsEach()
{
#if QSFA_RECENT_KV_SPLIT
    // New host contract: exactly Q*S AIC tasks, ordered [query,split]. Cube
    // receives Q and usedCoreNum through the existing sharedParams exchange,
    // so it need not load a GM tiling pointer or extend the SSBUF protocol.
    maxS2LoopCnt = 0;
    kvSplitCount = usedCoreNum / constInfo.s1Size;
    kvSplitColumns = constInfo.sparseBlockCount / kvSplitCount;
    kvSplitColumnBegin = (aicIdx % kvSplitCount) * kvSplitColumns;
    if (aicIdx >= usedCoreNum) {
        return;
    }
    const uint32_t query = static_cast<uint32_t>(aicIdx) / kvSplitCount;
#if QSFA_RECENT_BATCHED
    // The partial layout stays [GLOBAL row,split,head,512]. Attention routing
    // instead needs the real batch and its LOCAL query index. Native TND
    // metadata is cumulative and can contain zero-length request rows.
    kvSplitGlobalRow = query;
    const auto mapped = recent128_single_pass::MapBatchedKvSplitQuery(
        actualSeqQlenAddr,constInfo.bSize,constInfo.s1Size,query);
    kvSplitBatchedMapped = mapped.valid;
    constInfo.bN2Start = kvSplitBatchedMapped ? static_cast<uint32_t>(mapped.batch) : 0;
    constInfo.bN2End = constInfo.bN2Start;
    constInfo.gS1Start = kvSplitBatchedMapped ? mapped.localQuery : 0;
    constInfo.gS1End = constInfo.gS1Start;
#else
    constInfo.bN2Start = 0;
    constInfo.bN2End = 0;
    constInfo.gS1Start = query;
    constInfo.gS1End = query;
#endif
    constInfo.s2Start = 0;
    constInfo.s2End = 0;
#else
    // 计算总的基本块
    maxS2LoopCnt = 0; // 所有核中最大累计s2Loop
    uint32_t qsfaTotalBaseNum = 0;
    uint32_t actBatchS2 = 1;
    uint32_t coreNum = GetBlockNum(); // G128时相邻两个cube核处理一个s1，coreNum减半
    uint32_t currCoreIdx = aicIdx;

    if constexpr (IS_SPLIT_G) {
        currCoreIdx = currCoreIdx >> 1;
        coreNum = coreNum >> 1;
    }

    uint32_t actBatchS1 = 1;
    for (uint32_t bIdx = 0; bIdx < constInfo.bSize; bIdx++) {
        uint32_t actBatchS1 = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx); //不切S2，只关注S1
        qsfaTotalBaseNum += actBatchS1 * actBatchS2;
    }

    uint32_t avgBaseNum = 1;
    if (qsfaTotalBaseNum > coreNum) {
        avgBaseNum = (qsfaTotalBaseNum + coreNum - 1) / coreNum;
        if constexpr (IS_SPLIT_G) {
            usedCoreNum = ((qsfaTotalBaseNum + avgBaseNum - 1) / avgBaseNum) << 1;
        }
    } else {
        if constexpr (IS_SPLIT_G) {
            usedCoreNum = qsfaTotalBaseNum << 1;
        } else {
            usedCoreNum = qsfaTotalBaseNum;
        }
    }

    if constexpr (IS_SPLIT_G) {
        maxS2LoopCnt = avgBaseNum * (Min(constInfo.sparseBlockCount, constInfo.s2Size) +
            constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
    }

    if (aicIdx >= usedCoreNum) {
        return;
    }
	// 计算当前核的基本块
    uint32_t qsfaAccumBaseNum = 0; // qsfa当前累积的基本块数
    uint32_t targetBaseNum = 0;
    uint32_t qsfaLastValidBIdx = 0;
    uint32_t lastValidactBatchS1 = 0;
    bool setStart = false;
    targetBaseNum = (currCoreIdx + 1) * avgBaseNum; // 计算当前的目标权重
    uint32_t targetStartBaseNum = targetBaseNum - avgBaseNum;
    for (uint32_t bN2Idx = 0; bN2Idx < constInfo.bSize * constInfo.n2Size; bN2Idx++) {
        uint32_t bIdx = bN2Idx / constInfo.n2Size;
        actBatchS1 = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx);
        for (uint32_t s1GIdx = 0; s1GIdx < actBatchS1; s1GIdx++) {
            qsfaAccumBaseNum += 1;
            if (!setStart && qsfaAccumBaseNum >= targetStartBaseNum) {
                constInfo.bN2Start = bN2Idx;
                constInfo.gS1Start = s1GIdx;
                setStart = true;
            }
            if (qsfaAccumBaseNum >= targetBaseNum) {
                // 更新当前核的End分核信息
                constInfo.s2End = 0;
                constInfo.bN2End = bN2Idx;
                constInfo.gS1End = s1GIdx;

                if (currCoreIdx != 0) {
                    GetAxisStartIdx(constInfo.bN2Start, constInfo.gS1Start, 0);
                }

                return;
            }
        }

	    if ((actBatchS1 > 0) && (actBatchS2 > 0)) {
            qsfaLastValidBIdx = bIdx;
            lastValidactBatchS1 = actBatchS1;
        }
    }
    if (!setStart) {
        constInfo.bN2Start = qsfaLastValidBIdx;
        constInfo.gS1Start = lastValidactBatchS1 - 1;
    }
    if (qsfaAccumBaseNum < targetBaseNum) {
		// 更新最后一个核的End分核信息
        constInfo.bN2End = qsfaLastValidBIdx;
        constInfo.gS1End = lastValidactBatchS1 - 1;
        constInfo.s2End = 0;
        if (currCoreIdx != 0) {
            GetAxisStartIdx(constInfo.bN2Start, constInfo.gS1Start, 0);
        }
        return;
    }
#endif
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline uint64_t Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::\
    GetBalanceActualSeqLengths(GlobalTensor<int32_t> &actualSeqLengths, uint32_t bIdx)
{
    if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
        if (bIdx == 0) {
            return actualSeqQlenAddr[0];
        } else if (bIdx > 0) {
            return actualSeqQlenAddr[bIdx] - actualSeqQlenAddr[bIdx - 1];
        } else {
            return 0;
        }
    } else {
        if (constInfo.isActualLenDimsNull == 0) {
            return actualSeqQlenAddr[bIdx];
        } else {
            return constInfo.s1Size;
        }
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::GetAxisStartIdx(uint32_t bN2EndPrev,
                                                                                uint32_t s1GEndPrev,
                                                                                uint32_t s2EndPrev)
{
    uint32_t qsfaBEndPrev = bN2EndPrev / constInfo.n2Size;
    uint32_t actualSeqQPrev = GetBalanceActualSeqLengths(actualSeqLengthsQGm, qsfaBEndPrev);
    uint32_t s1GPrevBaseNum = actualSeqQPrev;
    constInfo.bN2Start = bN2EndPrev;
    constInfo.gS1Start = s1GEndPrev;
    constInfo.s2Start = 0;
    if (s1GEndPrev >= s1GPrevBaseNum - 1) { // 上个核把S1G处理完了
        constInfo.bN2Start++;
        constInfo.gS1Start = 0;
    } else {
        constInfo.gS1Start++;
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::InitGlobalBuffer(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *sparseIndices,
    __gm__ uint8_t *blockTable, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengths,
    __gm__ uint8_t *workspace, const KvQuantSparseFlashAttentionTilingDataMla *__restrict tiling, TPipe *tPipe)
{
    if (actualSeqLengthsQ != nullptr) {
        actualSeqQlenAddr = (__gm__ int32_t *)actualSeqLengthsQ;
    }

    if (actualSeqLengths != nullptr) {
        actualSeqKvlenAddr = (__gm__ int32_t *)actualSeqLengths;
    }
#if QSFA_RECENT_KV_SPLIT && QSFA_RECENT_BATCHED
    kvSplitSparseIndicesAddr = reinterpret_cast<__gm__ int32_t *>(sparseIndices);
#endif

    vecBlock.InitGlobalBuffer(key, value, sparseIndices, blockTable);
    cubeBlock.InitCubeInput(actualSeqLengthsQ, constInfo);
}


template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::InitMMResBuf(
    __gm__ uint8_t *workspace)
{
    uint32_t mm1RightSize = constInfo.s2BaseSize * 576 * sizeof(Q_T);
    l1BufferManager.Init(pipe, 524288); // 512 * 1024
    l1RightBuffers.Init(l1BufferManager, mm1RightSize);
    l1RightBuffers.Get().SetCrossCoreID(crossCoreSyncBufId, INVALID_CROSS_CORE_EVENT_ID);
    crossCoreSyncBufId++;
    l1RightBuffers.Get().SetCrossCoreID(crossCoreSyncBufId, INVALID_CROSS_CORE_EVENT_ID);
    crossCoreSyncBufId++;
    l1RightBuffers.Get().SetCrossCoreID(crossCoreSyncBufId, INVALID_CROSS_CORE_EVENT_ID);
    crossCoreSyncBufId++;

    if ASCEND_IS_AIC {
        l1RightBuffers.Get().SetCrossCore();
        l1RightBuffers.Get().SetCrossCore();
        l1RightBuffers.Get().SetCrossCore();
    }
    uint32_t mm1ResultSize = constInfo.s1BaseSize / CV_RATIO * constInfo.s2BaseSize * sizeof(T);
    uint32_t mm2ResultSize = constInfo.s1BaseSize / CV_RATIO * 512 * sizeof(T);
    ubBufferManager.Init(pipe, mm1ResultSize * 2 + mm2ResultSize);

    bmm1Buffers.Init(ubBufferManager, mm1ResultSize);
    bmm1Buffers.Get().SetCrossCoreID(crossCoreSyncBufId, crossCoreSyncBufId);
    crossCoreSyncBufId++;
    bmm1Buffers.Get().SetCrossCoreID(crossCoreSyncBufId, crossCoreSyncBufId);
    crossCoreSyncBufId++;
    if ASCEND_IS_AIV {
        bmm1Buffers.Get().SetCrossCore();
        bmm1Buffers.Get().SetCrossCore();
    }

    bmm2Buffers.Init(ubBufferManager, mm2ResultSize);
    bmm2Buffers.Get().SetCrossCoreID(crossCoreSyncBufId, crossCoreSyncBufId);
    crossCoreSyncBufId++;

    if ASCEND_IS_AIV {
        bmm2Buffers.Get().SetCrossCore();
    }

    if constexpr (IS_SPLIT_G) {
        uint32_t v0ResSize = constInfo.s2BaseSize * 576U * sizeof(Q_T);
        int64_t totalOffset = v0ResSize * 3 * (aicIdx >> 1U);
        gmBufferManager.Init(workspace + totalOffset);
        v0ResGmBuffers.Init(gmBufferManager, v0ResSize);
        v0ResGmBuffers.Get().SetCrossCoreID(INVALID_CROSS_CORE_EVENT_ID, crossCoreSyncBufId);
        crossCoreSyncBufId++;
        v0ResGmBuffers.Get().SetCrossCoreID(INVALID_CROSS_CORE_EVENT_ID, crossCoreSyncBufId);
        crossCoreSyncBufId++;
        v0ResGmBuffers.Get().SetCrossCoreID(INVALID_CROSS_CORE_EVENT_ID, crossCoreSyncBufId);
        crossCoreSyncBufId++;
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::InitLocalBuffer()
{
    vecBlock.InitLocalBuffer(pipe, constInfo);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::ComputeConstexpr()
{
    // 计算轴的乘积
    usedCoreNum = sharedParams.usedCoreNum;

    if ASCEND_IS_AIC {
        constInfo.bSize = this->sharedParams.bSize;
        constInfo.gSize = this->sharedParams.gSize;
        constInfo.s1Size = this->sharedParams.s1Size;
        constInfo.needInit = this->sharedParams.needInit;
        constInfo.dSizeV = 512;
        constInfo.returnSoftmaxLse = this->sharedParams.returnSoftmaxLse;
    }
    constInfo.n2Size = sharedParams.n2Size;
    constInfo.s2Size = sharedParams.s2Size;
    constInfo.dSize = sharedParams.dSize;
    constInfo.dSizeVInput = sharedParams.dSizeVInput;
    constInfo.dSizeRope = sharedParams.dSizeRope;
    constInfo.dSizeNope = constInfo.dSize - constInfo.dSizeRope;
    constInfo.tileSize = sharedParams.tileSize;
    constInfo.sparseBlockCount = sharedParams.sparseBlockCount;
    constInfo.sparseBlockSize = 1;

    constInfo.sparseMode = sharedParams.maskMode;
    constInfo.n2G = constInfo.n2Size * constInfo.gSize;

    constInfo.s1Dv = constInfo.s1Size * constInfo.dSizeV;
    constInfo.s2Dv = constInfo.s2Size * constInfo.dSizeV;
    constInfo.n2Dv = constInfo.n2Size * constInfo.dSizeV;

    constInfo.gDv = constInfo.gSize * constInfo.dSizeV;
    constInfo.n2S2Dv = constInfo.n2Size * constInfo.s2Dv;
    constInfo.n2GDv = constInfo.n2Size * constInfo.gDv;
    constInfo.s2BaseN2Dv = constInfo.s2BaseSize * constInfo.n2Dv;
    constInfo.layoutType = sharedParams.layoutType;

    constInfo.isActualLenDimsNull = sharedParams.isActualSeqLengthsNull;
    constInfo.isActualLenDimsKVNull = sharedParams.isActualSeqLengthsKVNull;

    if constexpr (LAYOUT_T == QSFA_LAYOUT::TND) {
        // (BS)ND
        constInfo.s1BaseN2GDv = constInfo.s1BaseSize * constInfo.n2GDv;
        constInfo.mm1Ka = constInfo.n2Size * constInfo.dSize;
        if ASCEND_IS_AIV {
            constInfo.attentionOutStride = \
                (constInfo.n2G - constInfo.gSize) * constInfo.dSizeV * sizeof(OUTPUT_T);
        }
    } else if constexpr (LAYOUT_T == QSFA_LAYOUT::BSND) {
        // BSH/BSNGD
        constInfo.s1BaseN2GDv = constInfo.s1BaseSize * constInfo.n2GDv;
        constInfo.mm1Ka = constInfo.n2Size * constInfo.dSize;

        if ASCEND_IS_AIV {
            constInfo.attentionOutStride = \
                (constInfo.n2G - constInfo.gSize) * constInfo.dSizeV * sizeof(OUTPUT_T);
        }
    }

    if ASCEND_IS_AIV {
        constInfo.blockSize = sharedParams.blockSize;
        constInfo.softmaxScale = sharedParams.softmaxScale;
        constInfo.maxBlockNumPerBatch = sharedParams.maxBlockNumPerBatch;
    }

    InitUniqueConstInfo();
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::InitUniqueConstInfo()
{
    // bsize + 1-> bsize
    this->constInfo.actualSeqLenSize = this->sharedParams.bSize;
    this->constInfo.actualSeqLenKVSize = this->sharedParams.bSize;
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::Process()
{
    // SyncAll Cube和Vector都需要调用
    if (this->sharedParams.needInit) {
        SyncAll<false>();
    }

    ProcessMainLoop();
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::ProcessMainLoop()
{
#if QSFA_RECENT_KV_SPLIT && QSFA_RECENT_BATCHED
    if (!kvSplitBatchedMapped) return;
#endif
    bool hasLoad = aicIdx < usedCoreNum;
    if (!hasLoad) {
        if ASCEND_IS_AIV {
            if constexpr (IS_SPLIT_G) {
                for (int64_t loopCnt = 0; loopCnt < maxS2LoopCnt; loopCnt++) {
                    CrossCoreSetFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15);
                    CrossCoreWaitFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15);
                }
            }
        }
        return;
    }

    // 适配分核左闭右开
    uint32_t bIdx = constInfo.bN2End / constInfo.n2Size;
    uint32_t qsfaActS1Size = GetBalanceActualSeqLengths(actualSeqLengthsQGm, bIdx);
    uint32_t gS1max = qsfaActS1Size;
    if (constInfo.gS1End + 1 < gS1max) {
        /* constInfo.gS1End != gS1max时，gS1End需要往后加一格, bN2End不变 */
        constInfo.gS1End = constInfo.gS1End + 1;
    } else {
        /* constInfo.gS1End == gS1max，bN2End需要往后加一格，bN2End变为0，以代表末尾 */
        constInfo.bN2End = constInfo.bN2End + 1;
        constInfo.gS1End = 0;
    }

    // 分核信息
    uint32_t qsfaBN2StartIdx = constInfo.bN2Start;
    uint32_t bN2EndIdx = constInfo.bN2End;
    uint32_t gS1StartIdx = constInfo.gS1Start;
    uint32_t nextGs1Idx = constInfo.gS1End;
    uint32_t s2StartIdx = 0;
    uint32_t s2EndIdx = 0;

    uint32_t s2LoopLimit = 0;
    if (nextGs1Idx != 0) {
        bN2EndIdx++;
    }

    RunInfo runInfo[3];
    RunParamStr runParam;
    int64_t taskId = 0;
    bool notLast = true;
    int64_t multiCoreInnerIdx = 1;
    for (int64_t qsfaBnIdx = qsfaBN2StartIdx; qsfaBnIdx < bN2EndIdx; qsfaBnIdx++) {
        bool lastBN = (qsfaBnIdx == bN2EndIdx - 1);
        runParam.boIdx = qsfaBnIdx;
        runParam.n2oIdx = 0;
        ComputeParamBatch<TEMPLATE_INTF_ARGS>(runParam, this->constInfo,
            this->actualSeqQlenAddr, this->actualSeqKvlenAddr);
        ComputeS1LoopInfo<TEMPLATE_INTF_ARGS>(runParam, this->constInfo, lastBN, nextGs1Idx, gS1StartIdx);

        int64_t gS1LoopEnd = lastBN ? (runParam.gs1LoopEndIdx + PRELOAD_NUM) : runParam.gs1LoopEndIdx;
        for (int64_t gS1Index = runParam.gs1LoopStartIdx; gS1Index < gS1LoopEnd; gS1Index++) {
            bool notLastTwoLoop = true;
            if (lastBN) {
                int32_t qsfaExtraGS1 = gS1Index - runParam.gs1LoopEndIdx;
                switch (qsfaExtraGS1) {
                    case 0:
                        notLastTwoLoop = false;
                        break;
                    case 1:
                        notLastTwoLoop = false;
                        notLast = false;
                        break;
                    default:
                        break;
                }
            }

            if (notLastTwoLoop) {
                this->ComputeAxisIdxByBnAndGs1(qsfaBnIdx, gS1Index, runParam);
                bool s1NoNeedCalc = ComputeParamS1<TEMPLATE_INTF_ARGS>(
                    runParam, this->constInfo, gS1Index, this->actualSeqQlenAddr);
                bool s2NoNeedCalc =
                    ComputeS2LoopInfo<TEMPLATE_INTF_ARGS>(runParam, this->constInfo);
#if QSFA_RECENT_KV_SPLIT
                // BMM loop coordinates are local to the piece. Vector gather
                // separately adds kvSplitColumnBegin to the TopK COLUMN.
                const int64_t available = s2NoNeedCalc ? 0 :
                    runParam.s2LineEndIdx - kvSplitColumnBegin;
                const int64_t pieceLength = available > 0 ?
                    Min(available, static_cast<int64_t>(kvSplitColumns)) : 0;
                runParam.s2LineStartIdx = 0;
                runParam.s2LineEndIdx = pieceLength;
                runParam.kvLoopEndIdx = (pieceLength + constInfo.s2BaseSize - 1) / constInfo.s2BaseSize;
                runParam.s2LoopEndIdx = runParam.kvLoopEndIdx;
                s2NoNeedCalc = s2NoNeedCalc || pieceLength == 0;
#endif
                // s1和s2有任意一个不需要算, 则continue, 如果是当前核最后一次循环，则补充计算taskIdx+2的部分
                if (s1NoNeedCalc || s2NoNeedCalc) {
#if QSFA_RECENT_KV_SPLIT
                    if ASCEND_IS_AIV {
                        vecBlock.InitEmptyKvSplit(constInfo);
                    }
#endif
                    continue;
                }
                if constexpr (IS_SPLIT_G) {
                    maxS2LoopCnt -= runParam.s2LoopEndIdx;
                }
                s2LoopLimit = runParam.s2LoopEndIdx - 1;
            } else {
                s2LoopLimit = 0;
            }

            for (int64_t s2LoopCount = 0; s2LoopCount <= s2LoopLimit; ++s2LoopCount) {
                if (notLastTwoLoop) {
                    RunInfo &runInfo1 = runInfo[taskId % 3];
                    this->SetRunInfo(runInfo1, runParam, taskId, s2LoopCount, s2LoopLimit, multiCoreInnerIdx);
                    if ASCEND_IS_AIC {
                        this->cubeBlock.IterateBmm1(this->bmm1Buffers.Get(), this->l1RightBuffers.Get(),
                        this->v0ResGmBuffers.Get(), runInfo1, this->constInfo);
                    } else {
                        this->vecBlock.ProcessVec0(this->l1RightBuffers.Get(), this->v0ResGmBuffers.Get(),
                        runInfo1, this->constInfo);
                    }
                } else {
                    if ASCEND_IS_AIV {
                        if constexpr (IS_SPLIT_G) {
                            if (maxS2LoopCnt > 0) {
                                maxS2LoopCnt--;
                                CrossCoreSetFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15);
                                CrossCoreWaitFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15);
                            }
                        }
                    }
                }
                if (taskId > 0 && notLast) {
                    auto &runInfo2 = runInfo[(taskId + 2) % 3];
                    if ASCEND_IS_AIV {
                        this->vecBlock.ProcessVec1(this->l1RightBuffers.GetReused(), this->bmm1Buffers.Get(), runInfo2,
                            this->constInfo);
                    } else {
                        RunInfo &runInfo2 = runInfo[(taskId + 2) % 3];
                        this->cubeBlock.IterateBmm2(this->bmm2Buffers.Get(), this->l1RightBuffers, this->l1RightBuffers.GetReused(), runInfo2,
                            this->constInfo);
                    }
                }
                if (taskId > 1) {
                    if ASCEND_IS_AIV {
                        RunInfo &qsfaRunInfo3 = runInfo[(taskId + 1) % 3];
                        this->vecBlock.ProcessVec2(this->bmm2Buffers.Get(), qsfaRunInfo3, this->constInfo);
                    }
                }
                ++taskId;
            }
            ++multiCoreInnerIdx;
        }
        gS1StartIdx = 0;
    }

    if ASCEND_IS_AIV {
        if constexpr (IS_SPLIT_G) {
            for (int64_t qsfaLoopCnt = 0; qsfaLoopCnt < maxS2LoopCnt; qsfaLoopCnt++) {
                CrossCoreSetFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15);
                CrossCoreWaitFlag<QSFA_SYNC_MODE0, PIPE_MTE3>(15);
            }
        }
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::ComputeAxisIdxByBnAndGs1(
    int64_t bnIndex, int64_t gS1Index, RunParamStr &runParam)
{
    // GS1合轴, 不切G, 只切S1
    runParam.s1oIdx = gS1Index * runParam.qSNumInOneBlock;
    if constexpr (IS_SPLIT_G) {
        runParam.goIdx = (aicIdx % 2 == 0) ? 0 : 64; // N1=128场景，相邻cube核处理一个s1，第一个cube核承担0-63行g，第二个cube核承担后64行g
    } else {
        runParam.goIdx = 0;
    }
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::SetRunInfo(
    RunInfo &runInfo, RunParamStr &runParam, int64_t taskId, int64_t s2LoopCount, int64_t s2LoopLimit, int64_t multiCoreInnerIdx)
{
    if (s2LoopCount < runParam.kvLoopEndIdx) {
        runInfo.s2StartIdx = runParam.s2LineStartIdx;
        runInfo.s2EndIdx = runParam.s2LineEndIdx;
    }

    runInfo.s2LoopCount = s2LoopCount;

    if (runInfo.multiCoreInnerIdx != multiCoreInnerIdx) {
        runInfo.boIdx = runParam.boIdx;
        runInfo.s1oIdx = runParam.s1oIdx;
        runInfo.n2oIdx = runParam.n2oIdx;
        runInfo.goIdx = runParam.goIdx;

        runInfo.multiCoreInnerIdx = multiCoreInnerIdx;
        runInfo.multiCoreIdxMod2 = multiCoreInnerIdx & 1;
        runInfo.multiCoreIdxMod3 = multiCoreInnerIdx % 3;
    }

    runInfo.s2LoopLimit = s2LoopLimit;
    runInfo.taskId = taskId;
    runInfo.taskIdMod2 = taskId & 1;
    runInfo.taskIdMod3 = taskId % 3;

    runInfo.sOuterOffset = runParam.sOuterOffset;
    runInfo.actualS1Size = runParam.actualS1Size;
    runInfo.actualS2Size = runParam.actualS2Size;
    runInfo.attentionOutOffset = runParam.attentionOutOffset;
    this->ComputeBmm1Tail(runInfo, runParam);
    InitUniqueRunInfo(runParam, runInfo);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::InitUniqueRunInfo(
    const RunParamStr &runParam, RunInfo &runInfo)
{
    InitTaskParamByRun<TEMPLATE_INTF_ARGS>(runParam, runInfo);
}

template <typename CubeBlockType, typename VecBlockType>
__aicore__ inline void Recent128KvQuantSparseFlashAttentionMla<CubeBlockType, VecBlockType>::ComputeBmm1Tail(
    RunInfo &runInfo, RunParamStr &runParam)
{
    // ------------------------S1 Base Related---------------------------
    runInfo.s1RealSize = runParam.s1RealSize;
    runInfo.halfS1RealSize = runParam.halfS1RealSize;
    runInfo.firstHalfS1RealSize = runParam.firstHalfS1RealSize;

    runInfo.halfMRealSize = runParam.halfMRealSize;
    runInfo.firstHalfMRealSize = runParam.firstHalfMRealSize;
    runInfo.mRealSize = runParam.mRealSize;

    runInfo.vec2S1BaseSize = runInfo.halfS1RealSize;
    runInfo.vec2MBaseSize = runInfo.halfMRealSize;

    // ------------------------S2 Base Related----------------------------
    runInfo.s2RealSize = constInfo.s2BaseSize;
    runInfo.s2AlignedSize = runInfo.s2RealSize;

    if (runInfo.s2StartIdx + (runInfo.s2LoopCount + 1) * runInfo.s2RealSize > runInfo.s2EndIdx) {
        runInfo.s2RealSize = runInfo.s2EndIdx - runInfo.s2LoopCount * runInfo.s2RealSize - runInfo.s2StartIdx;
        runInfo.s2AlignedSize = Align(runInfo.s2RealSize);
    }
}
}
#endif // RECENT128_C4_SPARSE_FLASH_ATTENTION_KERNEL_MLA_H
