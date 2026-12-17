#pragma once

#include <deep_gemm/ascend.hpp>
#include <deep_gemm/comm/mega_moe.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/layout/w2_policy.hpp>
#include <deep_gemm/layout/w2_stages.hpp>
#include <deep_gemm/scheduler/mega_moe.hpp>
#include <deep_gemm/simd/mega_moe.hpp>
#include <deep_gemm/simd/w2_decode.hpp>
#include <deep_gemm/simd/six.hpp>
#include <deep_gemm/simd/w2_six.hpp>
#include <deep_gemm/simd/w2_native.hpp>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace deep_gemm::mega_moe {

using layout::BLOCK_M;
using layout::BLOCK_N;
using layout::kNumCompletionMBlocks;

// Fixed L1 blocks; choose the MAD shape from each task's actual rows.
constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t BLOCK_K = L0ASizeBytes / BLOCK_M;

template <uint32_t kMadM>
struct MMAConfig {
    static constexpr uint32_t MAD_M = kMadM;
    static constexpr uint32_t MAD_K = L0ASizeBytes / kNumL0Stages / MAD_M;
    static constexpr uint32_t MAD_N = (L0BSizeBytes / kNumL0Stages / MAD_K) < 128u ? (L0BSizeBytes / kNumL0Stages / MAD_K) : 128u;
    static_assert(MAD_M == 128 or MAD_M == BLOCK_M);
    static_assert(BLOCK_K % MAD_K == 0 and BLOCK_N % MAD_N == 0);
    static_assert(MAD_M * BLOCK_N * sizeof(float) <= L0CSizeBytes);
};

// L0B credits track the physical B slots selected by the GEMM pipeline.
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};

// AIC layout (KiB); shared and routed B occupy the same L1 region
// Memory  Region       Offset  Stages x size
// L1      A                 0      3 x 64
//         routed B        192      3 x 64
//         shared B        192      3 x 64
//         A SF            384      4 x 16, or 2 x 32 for EP8 M2 prefill
//         B SF            448      4 x 16, or 2 x 32 for EP8 M2 prefill
// L0A     A                 0      2 x 32
// L0B     B                 0      2 x 32, or 1 x 64 for small projected decode
// L0C     FP32 accum        0      2 x 64 (M128), 1 x 256 (M256)

// Shared B uses A's ready/free credits on the same pipes.
constexpr uint32_t kNumL1AStages = 3, kNumL1BStages = kNumL1AStages;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0};
// AIC/AIV0 L1B: MTE3 -> MTE1 full, MTE1 -> MTE3 empty, flags 0–2
constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};

// AIV0: FP4 0–3, full-tile NZ 0–1
constexpr uint32_t kNumFP4Stages = 4;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPackedFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPackedEmpty{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kFP4Full{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kFP4Empty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};

// AIV0 metadata: V -> S completion, then S -> AIC S flag 2 (reused by routed L1B)
constexpr uint32_t kCombinePushRetiredID = 13, kPayloadRetiredID = 14;
constexpr PipeEvent<PIPE_V, PIPE_S> kMetadataDone{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kOffsetsFull{0};
constexpr IntraBlockEvent<0> kMetadataFull{2};

// Only M2 W8 has AIV0 free after metadata. The choice must
// agree across ranks, even when one rank has no local tokens.
template <const auto& kWorkspace, bool kLowLatency>
constexpr bool kSplitM2Epilogue = not kLowLatency and kWorkspace.config.m2_projected and
    kWorkspace.config.routed_w8a8 and kWorkspace.config.num_ranks == 8 and kWorkspace.config.num_max_tokens_per_rank >= 4096;

// After metadata AIV0 can consume routed Linear1 directly. AIV1 keeps
// dispatch, shared Linear1, Linear2 completion and all return traffic.
// This is local to a rank and does not change the two-AIV combine protocol.
template <const auto& kWorkspace, bool kLowLatency, bool kBalanceDecodeRows>
constexpr bool kAssistM2Decode = kLowLatency and kWorkspace.config.m2_projected and
    kWorkspace.config.routed_w8a8 and kWorkspace.config.num_ranks == 8 and not kBalanceDecodeRows;

// Early and final reduction both consume complete BF16 rows on this path.
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, typename rmsnorm_type>
constexpr bool kPipelineM2Combine = kSplitM2Epilogue<kWorkspace, kLowLatency> and not kRMSNorm and
    std::is_same_v<rmsnorm_type, bfloat16_t>;

// AIC and both AIVs replay the same schedule. Throughput alternates
// Linear1 waves. Decode assigns three of four routed waves to AIV0.
template <bool kAssistDecode>
__aicore__ inline bool aiv0_owns_gemm(bool is_linear1, bool is_shared, const sched::LinearTaskState& schedule) {
    if constexpr (kAssistDecode) {
        const auto routed = static_cast<uint32_t>(sched::BlockPhase::kLinear1) - 1;
        const uint32_t wave = schedule.task_base[routed] / kNumAICoresPerDomain;
        return is_linear1 and not is_shared and (wave & 3u) < 3u;
    }
    constexpr auto routed = static_cast<uint32_t>(sched::BlockPhase::kLinear1) - 1;
    constexpr auto shared = static_cast<uint32_t>(sched::BlockPhase::kSharedLinear1) - 1;
    const uint32_t wave = (schedule.task_base[routed] + schedule.task_base[shared]) / kNumAICoresPerDomain;
    return is_linear1 and (wave & 1) == 0;
}

// Two 128-row epilogue buffers per Linear1 M-block on each participating AIV
constexpr uint32_t kNumEpilogueStages = 2;
constexpr uint32_t STORE_BLOCK_M = BLOCK_M / kNumEpilogueStages;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kTopkFull{1};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kTopkEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kQuantFull{0};
// Linear1 events 0-1 are local to each AIV. AIV0 uses them only without FP4 weight unpacking.
constexpr IntraBlockEvent<1> kLinear1Full{0}, kLinear1Empty{0};
constexpr IntraBlockEvent<0> kLinear1Full0{0}, kLinear1Empty0{0};
// AIC/AIV1 Linear2: FIX -> MTE3 full, MTE3 -> FIX empty
constexpr IntraBlockEvent<1> kLinear2Full{kNumEpilogueStages}, kLinear2Empty{kNumEpilogueStages};

// Dispatch: pull events 0–2; push is limited by UB capacity and 32 BufferIDs, or 3 with early reduction
constexpr uint32_t kNumPullStages = 3;
constexpr uint32_t kNumCommRowsPerStep = 2;
constexpr uint32_t kNumPushStages = 32, kNumPushStagesWithEarlyReduce = 3;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPullFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPullEmpty{0};
// Peer-offset loads consumed by Scalar
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kPeerOffsetsFull{0};

// AIV0/AIV1: reduce events 5–7, UB reuse, and output completion
constexpr uint32_t kNumReduceStages = 2, kMaxReduceStages = 3;
static_assert(kNumPullStages + kMaxReduceStages <= kNumPipeEvents);
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kReduceInputsEmpty{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kOutputRowEmpty{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kEarlyReduceReadsDone{4};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCommDone{3};
// Both AIVs notify AIC when their local workspace reads have retired
constexpr uint32_t kCleanupReadyID = 4;

// CANN 9.2 forwards mode 12 but does not name write-through-share in its C API enum
constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

template <const auto& kWorkspace>
struct CombineReduceState {
    static constexpr uint32_t kNumBitsPerWord = sizeof(uint32_t) * 8;

    // Resume at a channel boundary
    uint32_t token_idx, channel_idx = 0, stage_idx = 0;
    uint32_t num_remaining_tokens;

    bool shared_output_ready = false;
    uint32_t blocking_rank_idx = 0;
    uint64_t combine_ready_prefix[kWorkspace.config.num_ranks]{};

    // One bit per owned token, strided by the AIV count
    uint32_t reduced_token_mask[ceil_div(kWorkspace.config.num_max_tokens_per_rank, kNumAIVs * kNumBitsPerWord)]{};
};

// Use the remaining UB for reduce stages, rounded down to whole vectors
template <const auto& kWorkspace, bool kRMSNorm, typename rmsnorm_type, bool kFinalCombine = false>
__aicore__ constexpr auto make_reduce_buffer(uint32_t addr = 0, uint32_t end_addr = UBSizeBytes) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kNumInputs = kConfig.num_topk + kConfig.combine_shared;
    // Extra FP32 OFF output storage in BF16 row units
    constexpr uint32_t kNumOutputBF16Rows = not kRMSNorm and std::is_same_v<rmsnorm_type, float> ? sizeof(rmsnorm_type) / sizeof(bfloat16_t) : 0;
    constexpr uint32_t kNumBF16Rows = kNumInputs + kNumOutputBF16Rows;
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kReservedBytes = kRMSNorm ? (1 + kFinalCombine) * kConfig.hidden * sizeof(rmsnorm_type) + sizeof(vector_float) : 0;
    const uint32_t num_available_bytes = addr + kReservedBytes <= end_addr ? end_addr - addr - kReservedBytes : 0;
    const uint32_t num_channels = num_available_bytes / (kNumReduceStages * kNumBF16Rows * sizeof(bfloat16_t)) /
        kNumChannelsPerVector * kNumChannelsPerVector;
    return ub_ptr<bfloat16_t>(kNumBF16Rows, kConfig.hidden < num_channels ? kConfig.hidden : num_channels, addr);
}

template <const auto& kWorkspace, typename rmsnorm_type>
__aicore__ constexpr uint32_t final_reduce_stages() {
    constexpr uint32_t kEnd = UBSizeBytes - kDataBlockBytes;
    constexpr uint32_t kFit = kEnd / make_reduce_buffer<kWorkspace, false, rmsnorm_type, true>(0, kEnd).size_per_stage();
    return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
}

// True once all output chunks are issued; when kPreloadStages > 0, preloads ready routes across UB stages
template <const auto& kWorkspace, bool kRMSNorm, bool kFinalCombine = false, uint32_t kPreloadStages = 0,
          bool kBatchRoutes = false, bool kBatchPreload = false, typename rmsnorm_type = bfloat16_t, typename slot_t = void>
__aicore__ inline bool advance_combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                              uint32_t num_tokens, CombineReduceState<kWorkspace>& state,
                                              const ub_ptr<bfloat16_t>& ub_reduce_inputs, float rms_eps,
                                              __gm__ rmsnorm_type* rms_weight = nullptr, uint32_t num_steps = ~0u,
                                              slot_t* slots = nullptr) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = kConfig.combine_shared;
    constexpr uint32_t kNumInputs = kConfig.num_topk + kHasSharedExperts;

    constexpr ub_ptr<rmsnorm_type> ub_output_row(1, kConfig.hidden, UBSizeBytes - kConfig.hidden * sizeof(rmsnorm_type));
    // One FP32 square-sum partial per vector lane (64 lanes)
    constexpr ub_ptr<float> ub_square_sum(1, sizeof(vector_float) / sizeof(float), ub_output_row.addr - sizeof(vector_float));
    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);
    auto& stage_idx = state.stage_idx;
    const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
                                uint32_t num_inputs, uint32_t num_channels) __aicore__ {
        notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        // Accumulate in FP32; keep widening stores separate from unread inputs
        const auto ub_inputs = ub_reduce_inputs[reduce_stage_idx].ptr();
        __ubuf__ rmsnorm_type* ub_output;
        if constexpr (kRMSNorm)
            ub_output = ub_output_row.ptr() + channel_base;
        else if constexpr (std::is_same_v<rmsnorm_type, float>)
            ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs + kNumInputs * num_chunk_channels);
        else
            ub_output = reinterpret_cast<__ubuf__ rmsnorm_type*>(ub_inputs);
        wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        if constexpr (kRMSNorm) {
            if (channel_base == 0)
                wait<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
        }
        vf_combine_reduce<kRMSNorm>(ub_inputs, ub_output, num_inputs, num_channels, ub_square_sum.ptr(), channel_base == 0);
        const auto output_row = output + static_cast<uint64_t>(token_idx) * kConfig.hidden;
        if constexpr (kRMSNorm) {
            notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, reduce_stage_idx);
            if (channel_base + num_channels != kConfig.hidden)
                return;
            const uint32_t weight_addr = kFinalCombine ? ub_square_sum.addr - kConfig.hidden * sizeof(rmsnorm_type) : ub_reduce_inputs.addr;
            const ub_ptr<rmsnorm_type> ub_weight(1, kConfig.hidden, weight_addr);
            if constexpr (not kFinalCombine) {
                // Retire both input readers before their storage becomes the weight row.
                wait<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
                copy_gm_to_ub(ub_weight, rms_weight, kConfig.hidden * sizeof(rmsnorm_type));
                notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
            }
            vf_rms_norm<kConfig.hidden>(ub_output_row.ptr(), ub_weight.ptr(), rms_eps, ub_square_sum.ptr());
            if constexpr (not kFinalCombine)
                notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
        }
        notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        copy_ub_to_gm(output_row + (kRMSNorm ? 0 : channel_base),
                      kRMSNorm ? ub_output_row.ptr() : ub_output, 1,
                      kRMSNorm ? kConfig.hidden : num_channels,
                      (kRMSNorm ? kConfig.hidden : num_channels) * sizeof(rmsnorm_type), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
        if constexpr (kRMSNorm)
            notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
        else
            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, reduce_stage_idx);
    };
    // A prefix can advance between polls. Share one snapshot per peer across
    // the live UB slots for this turn only, and compare each route separately.
    uint32_t polled_peers = 0;
    const auto is_route_ready = [&](uint32_t dst_metadata) __aicore__ {
        const uint32_t dst_rank_idx = dst_metadata >> 24, dst_m_block_idx = dst_metadata & 0x00ffffffu;
        auto& ready_prefix = state.combine_ready_prefix[dst_rank_idx];
        if (dst_m_block_idx >= ready_prefix) {
            if constexpr (kBatchPreload) {
                const uint32_t bit = 1u << dst_rank_idx;
                if (polled_peers & bit)
                    return false;
                polled_peers |= bit;
            }
            ready_prefix = asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, dst_rank_idx));
        }
        if (dst_m_block_idx < ready_prefix)
            return true;
        state.blocking_rank_idx = dst_rank_idx;
        return false;
    };

    // Each top-k slot spans the registered capacity, even on a short decode.
    const auto load_twelve = [&](uint32_t stage, uint32_t token, asc_load_l2_cache_mode hint) __aicore__ {
        constexpr uint64_t kSlotBytes = uint64_t{kConfig.num_max_tokens_per_rank} * kConfig.hidden * sizeof(bfloat16_t);
        #pragma unroll
        for (uint32_t i = 0; i < 12; i += 6)
            copy_gm_to_ub(ub_reduce_inputs[stage].ptr() + i * kConfig.hidden,
                          combine_input + kConfig.get_combine_m_idx(i, token) * kConfig.hidden,
                          6, kConfig.hidden, kSlotBytes, hint);
    };

    // Check shared Linear2 completion before reducing tokens
    if (kHasSharedExperts and state.num_remaining_tokens > 0 and not state.shared_output_ready)
        state.shared_output_ready = comm::is_block_ready<kWorkspace>(buffer, layout::kLinear2Ready, 0,
            min(ceil_div(num_tokens, BLOCK_M) * kConfig.get_num_linear2_n_blocks(), kNumAICores));

    if constexpr (kPreloadStages > 0) {
        static_assert(kNumInputs < 32, "Preload bitmask requires fewer than 32 inputs");
        for (bool emitted = true; emitted and state.num_remaining_tokens > 0;) {
            emitted = false;
            #pragma unroll
            for (uint32_t s = 0; s < kPreloadStages; ++ s) {
                auto& slot = slots[s];
                if (slot.tok == ~0u and state.token_idx < num_tokens) {
                    wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    uint32_t valid = uint32_t{kHasSharedExperts} << kConfig.num_topk;
                    // Twelve 32-bit destinations per token keep every pair aligned to 8 bytes.
                    if (kBatchPreload or (kConfig.m2_projected and kConfig.num_ranks == 8 and kConfig.num_topk == 12 and
                        num_tokens >= 768 and num_tokens < 1024)) {
                        for (uint32_t i = 0; i < 12; i += 2) {
                            const uint64_t pair = asc_load_dev(kWorkspace.token_dst_metadata.template get_ptr<uint64_t>(
                                buffer, state.token_idx * kConfig.num_topk + i));
                            slot.meta[i] = static_cast<uint32_t>(pair);
                            slot.meta[i + 1] = static_cast<uint32_t>(pair >> 32);
                            valid |= (static_cast<uint32_t>(slot.meta[i] != ~0u) << i) |
                                     (static_cast<uint32_t>(slot.meta[i + 1] != ~0u) << (i + 1));
                        }
                    } else {
                        for (uint32_t i = 0; i < kConfig.num_topk; ++ i)
                            if ((slot.meta[i] = asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, state.token_idx * kConfig.num_topk + i))) != ~uint32_t{0})
                                valid |= 1u << i;
                    }
                    slot.tok = state.token_idx, slot.valid = valid, slot.pending = valid;
                    state.token_idx += kNumAIVs;
                }
                uint32_t ready = slot.pending;
                if constexpr (kBatchPreload) {
                    static_assert(kConfig.w2_lut != 0 and kConfig.num_ranks == 8 and not kHasSharedExperts and kNumInputs == 12);
                    for (uint32_t bits = slot.pending; bits; bits &= bits - 1) {
                        const uint32_t i = asc_ffz(~bits);
                        if (not is_route_ready(slot.meta[i]))
                            ready &= ~(1u << i);
                    }
                    // Only a fresh, unmasked token can use the two strided
                    // transfers. Previously staged rows must stay untouched.
                    if (ready == 0xfffu) {
                        load_twelve(s, slot.tok, asc_load_l2_cache_mode::NOTALLOC_DROP);
                        ready = slot.pending = 0;
                    }
                }
                for (uint32_t i = kNumInputs; ready and i -- > 0;) {
                    if ((ready & (1u << i)) and (kBatchPreload or
                            (i == kConfig.num_topk ? state.shared_output_ready : is_route_ready(slot.meta[i])))) {
                        copy_gm_to_ub(ub_reduce_inputs[s].ptr() + static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * kConfig.hidden,
                                      combine_input + kConfig.get_combine_m_idx(i, slot.tok) * kConfig.hidden,
                                      1, kConfig.hidden, kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
                        slot.pending &= ~(1u << i);
                        ready &= ~(1u << i);
                    }
                }
                if (slot.tok != ~0u and slot.pending == 0) {
                    emit_chunk(s, slot.tok, 0, static_cast<uint32_t>(asc_popc(slot.valid)), kConfig.hidden);
                    slot.tok = ~0u, -- state.num_remaining_tokens, emitted = true;
                }
            }
        }
        return state.num_remaining_tokens == 0;
    }

    if (kHasSharedExperts and state.num_remaining_tokens > 0 and not state.shared_output_ready)
        return false;

    while (state.num_remaining_tokens > 0) {
        const uint32_t token_idx = state.token_idx;
        const uint32_t next_token_idx = token_idx + kNumAIVs < num_tokens ? token_idx + kNumAIVs : token_idx % kNumAIVs;
        const uint32_t word_idx = token_idx / (kNumAIVs * state.kNumBitsPerWord);
        const uint32_t token_bit = 1u << (token_idx / kNumAIVs % state.kNumBitsPerWord);

        // Skip completed bits; a full uint32_t word has its first zero at bit 32
        const uint32_t completed_mask = state.reduced_token_mask[word_idx];
        if (completed_mask & token_bit) {
            const uint32_t next_bit_idx = asc_ffz(static_cast<uint64_t>(completed_mask | (token_bit - 1u)));
            const uint32_t next_pending_token_idx = (word_idx * state.kNumBitsPerWord + next_bit_idx) * kNumAIVs + token_idx % kNumAIVs;
            state.token_idx = next_pending_token_idx < num_tokens ? next_pending_token_idx : token_idx % kNumAIVs;
            continue;
        }

        // Reuse first-chunk validity checks when loading the inputs.
        bool all_routes_valid = state.channel_idx == 0;
        if (state.channel_idx == 0) {
            uint64_t metadata = 0;
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < kConfig.num_topk; ++ topk_slot_idx) {
                const uint32_t token_topk_idx = token_idx * kConfig.num_topk + topk_slot_idx;
                if (topk_slot_idx == 0 or token_topk_idx % 2 == 0)
                    metadata = asc_load_dev(kWorkspace.token_dst_metadata.template get_ptr<uint64_t>(buffer, token_topk_idx & ~1u));
                const uint32_t dst_metadata = static_cast<uint32_t>(metadata >> (32 * (token_topk_idx % 2)));
                if (dst_metadata == ~uint32_t{0}) {
                    all_routes_valid = false;
                } else if (not is_route_ready(dst_metadata)) {
                    state.token_idx = next_token_idx;
                    return false;
                }
            }
        }

        for (uint32_t channel_base = state.channel_idx; channel_base < kConfig.hidden; channel_base += num_chunk_channels) {
            const uint32_t num_channels = min(kConfig.hidden - channel_base, num_chunk_channels);
            if constexpr (kRMSNorm)
                wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, stage_idx);
            else
                wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);

            // Pack valid routed inputs, then shared output, preserving accumulation order.
            uint32_t num_inputs = 0;
            if constexpr (kBatchRoutes) {
                static_assert(not kHasSharedExperts and kNumInputs == 12);
                if (all_routes_valid and num_channels == kConfig.hidden) {
                    load_twelve(stage_idx, token_idx, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    num_inputs = kNumInputs;
                }
            }
            if (num_inputs == 0) {
                for (uint32_t topk_slot_idx = 0; topk_slot_idx < kNumInputs; ++ topk_slot_idx) {
                    if (not all_routes_valid and topk_slot_idx < kConfig.num_topk and asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(
                            buffer, token_idx * kConfig.num_topk + topk_slot_idx)) == ~uint32_t{0})
                        continue;
                    const auto src = combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base;
                    copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                                  src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    ++ num_inputs;
                }
            }
            emit_chunk(stage_idx, token_idx, channel_base, num_inputs, num_channels);
            stage_idx = (stage_idx + 1) % kNumReduceStages;

            // Save the resume position
            state.channel_idx = channel_base + num_channels;
            if (state.channel_idx == kConfig.hidden) {
                state.channel_idx = 0;
                state.token_idx = next_token_idx;
                state.reduced_token_mask[word_idx] |= token_bit;
                -- state.num_remaining_tokens;
            }

            if (-- num_steps == 0)
                return state.num_remaining_tokens == 0;
        }
    }
    return true;
}

template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, uint32_t kW2Variant = 0, typename rmsnorm_type,
          typename epilogue_fn_t = decltype([]() __aicore__ { return true; })>
__aicore__ __forceinline__ void combine_reduce(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                               uint32_t num_tokens, uint32_t rank_idx, uint32_t aiv_idx,
                                               CombineReduceState<kWorkspace>& reduce, __gm__ rmsnorm_type* rms_weight,
                                               float rms_eps, const epilogue_fn_t& poll_epilogue = {}) {
    constexpr auto& kConfig = kWorkspace.config;
    if constexpr (not kLowLatency or kRMSNorm) {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    }
    if constexpr (kRMSNorm) {
        notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
        wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
    }

    constexpr uint32_t kEnd = UBSizeBytes - (kLowLatency and not kRMSNorm ? kDataBlockBytes : 0);
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type, true>(0, kEnd);
    static_assert(ub_reduce_inputs.shape_n > 0, "Combine UB overflow");
    if constexpr (kRMSNorm) {
        constexpr uint32_t kWeightBytes = kConfig.hidden * sizeof(rmsnorm_type);
        constexpr ub_ptr<rmsnorm_type> ub_weight(1, kConfig.hidden, UBSizeBytes - 2 * kWeightBytes - sizeof(vector_float));
        copy_gm_to_ub(ub_weight, rms_weight, kWeightBytes);
        notify<PIPE_MTE2, PIPE_V>(kReduceFull);
        wait<PIPE_MTE2, PIPE_V>(kReduceFull);
    }
    constexpr bool kBatchRoutes = kPipelineM2Combine<kWorkspace, kLowLatency, kRMSNorm, rmsnorm_type>;
    constexpr bool kBatchPreload = kLowLatency and kConfig.w2_lut != 0 and W2Policy<kW2Variant>::batch_reduce;
    constexpr uint32_t kPreloadStages = not kLowLatency or kRMSNorm or
        kConfig.num_topk + kConfig.combine_shared >= 32 or ub_reduce_inputs.shape_n < kConfig.hidden ?
        0 : final_reduce_stages<kWorkspace, rmsnorm_type>();
    struct { uint32_t tok = ~0u, valid = 0, pending = 0, meta[kConfig.num_topk]{}; } slots[kPreloadStages ? kPreloadStages : 1]{};
    comm::wait_until([&]() __aicore__ {
        const uint32_t prev_rem = reduce.num_remaining_tokens;
        const bool reduce_done = advance_combine_reduce<kWorkspace, kRMSNorm, true, kPreloadStages, kBatchRoutes, kBatchPreload>(
            buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, rms_weight, ~0u, slots);
        if (poll_epilogue() and reduce_done)
            return true;
        if constexpr (kLowLatency) {
            if (reduce.num_remaining_tokens == prev_rem) {
                comm::backoff();
            }
        }
        return false;
    }, [&]() __aicore__ {
        if (kConfig.combine_shared and not reduce.shared_output_ready) {
            comm::print_local_timeout(rank_idx);
            return;
        }
        // This is the last observed blocker; token_idx already points to the next probe
        const uint32_t peer_idx = reduce.blocking_rank_idx;
        comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx,
            asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx)), false);
    });

    // Empty ranks also wait for peer writes before the next invocation reuses scratch
    for (uint32_t peer_idx = aiv_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAIVs) {
        const auto ready_prefix_ptr = kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx);
        comm::wait_until([&]() __aicore__ {
            if (asc_load_dev(ready_prefix_ptr) == ~uint64_t{0})
                return true;
            comm::backoff();
            return false;
        }, [&]() __aicore__ {
            comm::print_peer_timeout(rank_idx, aiv_idx, peer_idx, asc_load_dev(ready_prefix_ptr), true);
        });
    }
}

// AIV1 FIX uses intra flags 0..3. Keep flag 4 clear for cleanup.
constexpr IntraBlockEvent<1> kL1BFull1{5}, kL1BEmpty1{5};
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kSplitPackedFull{2};  // 2..4
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kSplitPackedEmpty{1}; // 1..3
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kSplitNZFull{2};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kSplitNZEmpty{2};

template <const auto& kWorkspace, bool kBalanceDecodeRows, uint32_t kFrontWaves>
__aicore__ inline void aiv0_w2_split_pipeline(__gm__ uint8_t* buffer, uint32_t num_tokens,
                                             uint32_t num_routed_m_blocks, const layout::Weights& weights,
                                             uint32_t core_idx) {
    constexpr auto& cfg = kWorkspace.config;
    constexpr uint32_t kTiles = cfg.hidden / BLOCK_K, kPackedBytes = BLOCK_N * BLOCK_K / 4;
    constexpr uint32_t kHalfNZ = BLOCK_N * BLOCK_K / 2;
    static_assert(kTiles == 6 && kNumL1BStages == 3 && kPackedBytes == 16384 && kFrontWaves == 2);
    constexpr ub_ptr<uint8_t> packed(1, kPackedBytes / 2);
    constexpr ub_ptr<uint8_t> nz(1, kHalfNZ, packed.offset(3));
    static_assert(nz.offset(2) <= UBSizeBytes);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    notify<PIPE_V, PIPE_MTE2, 3>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, 2>(kNZEmpty);

    // Skip shared tasks but retain num_tokens for the same phase offsets
    // and Linear1 lookahead as AIC/AIV1, including the M=64/65 boundary.
    sched::LinearTaskState schedule{{0, 0, ~0u, ~0u}};
    sched::ExpertCursor<kWorkspace, true, kBalanceDecodeRows> cursors[2]{};
    asc_load_l2_cache_mode hint = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    const auto next_stripe = [&]() __aicore__ -> __gm__ uint8_t* {
        sched::BlockPhase phase;
        const auto task = sched::take_linear_task<kWorkspace, true, false, kBalanceDecodeRows, false, kFrontWaves>(
            num_tokens, num_routed_m_blocks, schedule, core_idx, phase);
        if (phase == sched::BlockPhase::kDone)
            return nullptr;
        const bool first = phase == sched::BlockPhase::kLinear1;
        const uint32_t n_blocks = first ? cfg.get_num_linear1_n_blocks() : cfg.get_num_linear2_n_blocks();
        const uint32_t block = task / n_blocks;
        auto& cursor = cursors[first ? 0 : 1];
        cursor.advance_to(buffer, block);
        const uint64_t stripe = static_cast<uint64_t>(cursor.local_expert_idx) * n_blocks + task % n_blocks;
        auto src = const_cast<__gm__ uint8_t*>((first ? weights.l1.data : weights.l2.data) +
                                              stripe * kTiles * kPackedBytes);
        hint = block + 1 < cursor.pool_block_end ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM :
            (cursor.num_expert_m_blocks > 1 ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP);
        return src;
    };

    auto src = next_stripe();
    const bool active = src != nullptr;
    while (src != nullptr) {
        const auto prefetch = [&](uint32_t tile) __aicore__ {
            const uint32_t p = tile % 3;
            wait<PIPE_V, PIPE_MTE2>(kFP4Empty, p);
            copy_gm_to_ub(packed[p], src + tile * kPackedBytes, kPackedBytes / 2, hint);
            notify<PIPE_MTE2, PIPE_V>(kFP4Full, p);
        };
        for (uint32_t i = 0; i < 3; ++i)
            prefetch(i);
        for (uint32_t tile = 0; tile < kTiles; ++tile) {
            const uint32_t p = tile % 3, z = tile % 2;
            wait<PIPE_MTE2, PIPE_V>(kFP4Full, p);
            wait<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
            vf_unpack_mxfp2_fast2<kHalfNZ>(packed[p].ptr(), nz[z].ptr());
            notify<PIPE_V, PIPE_MTE2>(kFP4Empty, p);
            notify<PIPE_V, PIPE_MTE3>(kNZFull, z);
            if (tile + 3 < kTiles)
                prefetch(tile + 3);
            wait<PIPE_V, PIPE_MTE3>(kNZFull, z);
            wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, p);
            asc_copy_ub2l1(l1b[p].template ptr<uint8_t>(), nz[z].ptr(),
                           (BLOCK_K / 2) / get_frac_k<uint8_t>(), BLOCK_N, 0, 0);
            notify_intra_block<PIPE_MTE3, 0>(kL1BFull, p);
            notify<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
        }
        src = next_stripe();
    }
    wait<PIPE_MTE3, PIPE_V, 2>(kNZEmpty);
    wait<PIPE_V, PIPE_MTE2, 3>(kFP4Empty);
    // Empty events are only seeded when this core has a routed task.
    if (active)
        wait_intra_block<PIPE_MTE3, 0, kNumL1BStages>(kL1BEmpty);
}

// The two routed projections have identical K for M2. Regular GLM uses
// K5120 then K1536 with three slots for paired, mul4, twice4 or zip4.
// Variants 0/1 stream 3x16 KiB.
// Variants 2/3/4 stage a full 96 KiB stripe in three independently owned
// regions. All use double-buffered 64 KiB NZ tiles and the same L1B events.
// Only the paired AIC consumes L1B. Shared GEMMs fetch W8 directly and the
// AIV1 epilogue advances dispatch and return traffic independently.
template <const auto& kWorkspace, bool kBalanceDecodeRows, uint32_t kVariant = 0, uint32_t kFrontWaves = 0,
          uint32_t kPolicy = 0>
__aicore__ inline void aiv0_w2_decode_pipeline(__gm__ uint8_t* buffer, uint32_t num_tokens,
                                               uint32_t num_routed_m_blocks, const layout::Weights& weights,
                                               uint32_t core_idx) {
    using Policy = W2Policy<kPolicy>;
    static_assert(!Policy::zip_six or kVariant == 19);
    static_assert(kVariant <= 19);
    constexpr bool kGrouped = kVariant >= 2 and kVariant <= 4;
    constexpr bool kLookahead = kVariant >= 3 and kGrouped;
    constexpr bool kFIFO = kVariant >= 8 and kVariant <= 10;
    constexpr auto& cfg = kWorkspace.config;
    constexpr bool kRegular = not cfg.m2_projected;
    static_assert(kVariant < 18 or (kRegular and not kBalanceDecodeRows and kFrontWaves == 0));
    constexpr uint32_t kTiles = cfg.hidden / BLOCK_K, kPackedStages = kFIFO ? 4 : 3;
    constexpr uint32_t kSecondTiles = cfg.intermediate_hidden / BLOCK_K;
    // One extra expanded tile can absorb a late L1B credit. Only the
    // three-slot packed path uses this layout (48 + 192 KiB per AIV0).
    constexpr uint32_t kNZStages = kVariant == 14 ? 3 : 2;
    // A cold B tile occupies half an interleaved FP8 slot. Separate credits
    // let Vector fill both upper halves while MTE3 is waiting for L1 space.
    constexpr uint32_t kNZCredits = Policy::ahead ? 4 : kNZStages;
    constexpr uint32_t kPackedBytes = BLOCK_N * BLOCK_K / 4;
    static_assert(cfg.w2_lut != 0 and cfg.hidden % BLOCK_K == 0 and cfg.intermediate_hidden % BLOCK_K == 0);
    static_assert(kTiles % kNZStages == 0 and kSecondTiles % kNZStages == 0);
    static_assert(kRegular ? (kTiles == 20 and kSecondTiles == 6 and
                              (kVariant == 12 or kVariant == 16 or kVariant == 17 or kVariant == 18 or kVariant == 19) and
                              (cfg.w2_lut == layout::kMxFp2Lut or Policy::zip_lut) and kPackedStages == kNumL1BStages) :
                             (kTiles == 6 and kSecondTiles == kTiles and kTiles % kNumL1BStages == 0 and
                              (kFIFO or kTiles % kPackedStages == 0)));
    constexpr ub_ptr<uint8_t> packed(1, kPackedBytes);
    constexpr ub_ptr<uint8_t> nz(1, BLOCK_N * BLOCK_K, packed.offset(kGrouped ? kTiles : kPackedStages));
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
    static_assert(nz.offset(kNZStages) <= UBSizeBytes, "W2 decode staging exceeds UB");

    // Same compressed stripe for both paths. The shorter FP4 write keeps
    // the original tile cadence and interleaved buffer ownership intact.
    constexpr ub_ptr<uint8_t> w2_lut(1, six::kW2TableBytes, nz.offset(kNZStages));
    static_assert(!(Policy::zip_six || Policy::zip_lut) || w2_lut.offset(1) <= UBSizeBytes);
    if constexpr (Policy::zip_six || Policy::zip_lut) {
        six::init_w2_lut<cfg.w2_lut == layout::kInt2Lut, Policy::zip_lut, Policy::zip_bits>(w2_lut.ptr());
    }
    bool emit_fp4 = false;

    // OffsetsFull (MTE2->V, 0) retired before metadata completion. These
    // events are private to AIV0 and do not intersect the final reduce flags.
    constexpr PipeEvent<PIPE_MTE2, PIPE_V> packed_full{0};
    constexpr PipeEvent<PIPE_V, PIPE_MTE2> packed_empty{0};
    notify<PIPE_V, PIPE_MTE2, kPackedStages>(packed_empty);
    notify<PIPE_MTE3, PIPE_V, kNZCredits>(kNZEmpty);

    // Skip shared tasks but retain num_tokens for the same phase offsets
    // and Linear1 lookahead as AIC/AIV1, including the M=64/65 boundary.
    sched::LinearTaskState schedule{{0, 0, ~0u, ~0u}};
    sched::ExpertCursor<kWorkspace, true, kBalanceDecodeRows> cursors[2]{};
    asc_load_l2_cache_mode hint = asc_load_l2_cache_mode::NOTALLOC_KEEP;
    uint32_t stripe_tiles = kTiles;
    const auto next_stripe = [&]() __aicore__ -> __gm__ uint8_t* {
        sched::BlockPhase phase;
        const auto task = sched::take_linear_task<kWorkspace, true, false, kBalanceDecodeRows, false, kFrontWaves>(
            num_tokens, num_routed_m_blocks, schedule, core_idx, phase);
        if (phase == sched::BlockPhase::kDone)
            return nullptr;
        const bool first = phase == sched::BlockPhase::kLinear1;
        const uint32_t n_blocks = first ? cfg.get_num_linear1_n_blocks() : cfg.get_num_linear2_n_blocks();
        const uint32_t block = task / n_blocks;
        auto& cursor = cursors[first ? 0 : 1];
        const uint32_t rows = cursor.advance_to(buffer, block);
        emit_fp4 = Policy::use_six(rows);
        const uint64_t stripe = static_cast<uint64_t>(cursor.local_expert_idx) * n_blocks + task % n_blocks;
        if constexpr (kRegular)
            stripe_tiles = first ? kTiles : kSecondTiles;
        auto src = const_cast<__gm__ uint8_t*>((first ? weights.l1.data : weights.l2.data) +
                                              stripe * stripe_tiles * kPackedBytes);
        hint = block + 1 < cursor.pool_block_end ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM :
            (cursor.num_expert_m_blocks > 1 ? asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP);
        return src;
    };

    auto src = next_stripe();
    if constexpr (!kGrouped) {
        // AIC resets the L1B index only at the first routed task. Every
        // K5120 task advances it by two modulo three, including across layers.
        // The packed ring follows that index. Both lengths are even, so each
        // stripe starts in NZ slot zero.
        uint32_t fifo_slot = 0, stripe_slot = 0, nz_phase = 0;
        const auto load = [&](uint32_t slot, uint32_t tile) __aicore__ {
            wait<PIPE_V, PIPE_MTE2>(packed_empty, slot);
            copy_gm_to_ub(packed[slot], src + tile * kPackedBytes, kPackedBytes, hint);
            notify<PIPE_MTE2, PIPE_V>(packed_full, slot);
        };
        if constexpr (Policy::ahead) {
            static_assert(kPackedStages == 3 && kNZStages == 2 && kRegular && !kFIFO);
            if (src != nullptr)
                for (uint32_t tile = 0; tile < kPackedStages; ++tile)
                    load(tile, tile);
        }
        while (src != nullptr) {
            // next_stripe can cross projections and change the expert count.
            // Hold the current decode mode and length through all three tail tiles.
            const bool fp4 = emit_fp4;
            const uint32_t length = stripe_tiles;
            const auto prefetch = [&](uint32_t tile) __aicore__ {
                load(kFIFO ? fifo_slot : (stripe_slot + tile) % kPackedStages, tile);
            };
            if constexpr (!kFIFO && !Policy::ahead)
                for (uint32_t tile = 0; tile < kPackedStages; ++tile)
                    prefetch(tile);
            for (uint32_t tile = 0; tile < length; ++tile) {
                if constexpr (kFIFO)
                    prefetch(tile);
                const uint32_t p = kFIFO ? fifo_slot : (stripe_slot + tile) % kPackedStages;
                const uint32_t z = Policy::ahead && fp4 ? (nz_phase + tile) % 4 : tile % kNZStages;
                const uint32_t b = kRegular ? p : tile % kNumL1BStages;
                const uint32_t offset = Policy::ahead ? (z & 1) * 256 + (z >> 1) * 65536 : z * 256;
                wait<PIPE_MTE2, PIPE_V>(packed_full, p);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
                if constexpr (Policy::ahead)
                    if (!fp4)
                        wait<PIPE_MTE3, PIPE_V>(kNZEmpty, z + 2);
                if constexpr (kVariant == 19) {
                    // Alternate 256-byte vectors of two 64 KiB NZ tiles. Keep the
                    // full allocation above, and the same per-slot handshakes.
                    static_assert(kNZStages == 2 and BLOCK_N * BLOCK_K == 65536);
                    if constexpr (Policy::zip_native) {
                        if (fp4) {
                            if constexpr (Policy::zip_bits)
                                six::unpack_bits4<cfg.w2_lut == layout::kInt2Lut>(packed[p].ptr(), nz[0].ptr() + offset);
                            else
                                six::unpack_native4(packed[p].ptr(), nz[0].ptr() + offset, w2_lut.ptr());
                        } else
                            six::unpack_native8(packed[p].ptr(), nz[0].ptr() + offset, w2_lut.ptr());
                    } else if (fp4)
                        six::unpack_w2(packed[p].ptr(), nz[0].ptr() + offset, w2_lut.ptr());
                    else if constexpr (Policy::zip_lut)
                        six::unpack_w2_fp8(packed[p].ptr(), nz[0].ptr() + offset, w2_lut.ptr());
                    else
                        vf_unpack_mxfp2_zip4<BLOCK_N * BLOCK_K, true>(packed[p].ptr(), nz[0].ptr() + offset);
                } else if constexpr (kVariant == 18) {
                    vf_unpack_mxfp2_zip4<BLOCK_N * BLOCK_K>(packed[p].ptr(), nz[z].ptr());
                } else if constexpr (kVariant >= 16) {
                    static_assert(cfg.w2_lut == layout::kMxFp2Lut);
                    constexpr uint32_t kRegularMul4Unroll = 4;
                    constexpr uint32_t kUnroll = kRegular and kVariant == 16 ? kRegularMul4Unroll : 4;
                    vf_unpack_mxfp2_mul<BLOCK_N * BLOCK_K, kVariant == 17, kUnroll>(packed[p].ptr(), nz[z].ptr());
                } else if constexpr (kVariant == 5 or kVariant == 6 or kVariant == 9)
                    vf_unpack_w2_unroll<BLOCK_N * BLOCK_K, cfg.w2_lut, kVariant == 5 ? 2 : 4>(packed[p].ptr(), nz[z].ptr());
                else if constexpr ((kVariant == 13 or kVariant == 15) and cfg.w2_lut == layout::kMxFp2Lut)
                    vf_unpack_mxfp2_hybrid<BLOCK_N * BLOCK_K, kVariant == 15 ? 8 : 1>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (kVariant == 12 and cfg.w2_lut == layout::kMxFp2Lut)
                    vf_unpack_mxfp2_fast2<BLOCK_N * BLOCK_K>(packed[p].ptr(), nz[z].ptr());
                else if constexpr ((kVariant == 11 or kVariant == 14) and cfg.w2_lut == layout::kMxFp2Lut)
                    vf_unpack_mxfp2_mask<BLOCK_N * BLOCK_K>(packed[p].ptr(), nz[z].ptr());
                else if constexpr ((kVariant == 7 or kVariant == 10) and cfg.w2_lut == layout::kMxFp2Lut)
                    vf_unpack_w2_bits<BLOCK_N * BLOCK_K>(packed[p].ptr(), nz[z].ptr());
                else if constexpr (kVariant == 7 and cfg.w2_lut == layout::kInt2Lut)
                    vf_unpack_int2_bits<BLOCK_N * BLOCK_K>(packed[p].ptr(), nz[z].ptr());
                else
                    vf_unpack_w2_nz<BLOCK_N * BLOCK_K, cfg.w2_lut, kVariant == 1>(packed[p].ptr(), nz[z].ptr());
                notify<PIPE_V, PIPE_MTE2>(packed_empty, p);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, z);
                if constexpr (kFIFO)
                    fifo_slot = (fifo_slot + 1) % kPackedStages;
                else if (tile + kPackedStages < length)
                    prefetch(tile + kPackedStages);
                else if constexpr (Policy::ahead) {
                    // Each released packed slot becomes the corresponding
                    // head tile of the next stripe, even across FC1 -> FC2.
                    if (tile + kPackedStages == length)
                        src = next_stripe();
                    if (src != nullptr)
                        load(p, tile + kPackedStages - length);
                }
                wait<PIPE_V, PIPE_MTE3>(kNZFull, z);
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, b);
                if constexpr (kVariant == 19)
                    // 256 B per burst, 32 KiB for FP4 or 64 KiB for FP8.
                    asc_copy_ub2l1(l1b[b].template ptr<uint8_t>(), nz[0].ptr() + offset, fp4 ? 128 : 256, 8, 8, 0);
                else
                    asc_copy_ub2l1(l1b[b].template ptr<uint8_t>(), nz[z].ptr(), BLOCK_K / get_frac_k<uint8_t>(), BLOCK_N, 0, 0);
                notify_intra_block<PIPE_MTE3, 0>(kL1BFull, b);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
                if constexpr (Policy::ahead)
                    if (!fp4)
                        notify<PIPE_MTE3, PIPE_V>(kNZEmpty, z + 2);
            }
            if constexpr (kRegular)
                stripe_slot = (stripe_slot + length) % kNumL1BStages;
            if constexpr (Policy::ahead)
                nz_phase = fp4 ? (nz_phase + length) % 4 : 0;
            else
                src = next_stripe();
        }
    } else {
        // Pair: 2+2+2 tiles. Stripe: 1+2+3 tiles to expose the first tile
        // after only 16 KiB. The four-argument copy uses dst.shape_n for
        // the byte count, so the UB view must span the entire group.
        const auto begin = [](uint32_t g) __aicore__ {
            return kVariant == 4 ? (g * (g + 1) / 2) : (2 * g);
        };
        const auto prefetch = [&](uint32_t g) __aicore__ {
            const uint32_t bytes = (begin(g + 1) - begin(g)) * kPackedBytes;
            const uint32_t offset = begin(g) * kPackedBytes;
            wait<PIPE_V, PIPE_MTE2>(packed_empty, g);
            copy_gm_to_ub(ub_ptr<uint8_t>(1, bytes, offset), src + offset, bytes, hint);
            notify<PIPE_MTE2, PIPE_V>(packed_full, g);
        };
        if (src != nullptr)
            for (uint32_t g = 0; g < kPackedStages; ++g)
                prefetch(g);
        while (src != nullptr) {
            for (uint32_t g = 0; g < kPackedStages; ++g) {
                wait<PIPE_MTE2, PIPE_V>(packed_full, g);
                for (uint32_t tile = begin(g); tile < begin(g + 1); ++tile) {
                    const uint32_t z = tile % kNZStages, b = tile % kNumL1BStages;
                    wait<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
                    vf_unpack_w2_nz<BLOCK_N * BLOCK_K, cfg.w2_lut, true>(packed[tile].ptr(), nz[z].ptr());
                    notify<PIPE_V, PIPE_MTE3>(kNZFull, z);
                    wait<PIPE_V, PIPE_MTE3>(kNZFull, z);
                    wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, b);
                    asc_copy_ub2l1(l1b[b].template ptr<uint8_t>(), nz[z].ptr(),
                                   BLOCK_K / get_frac_k<uint8_t>(), BLOCK_N, 0, 0);
                    notify_intra_block<PIPE_MTE3, 0>(kL1BFull, b);
                    notify<PIPE_MTE3, PIPE_V>(kNZEmpty, z);
                }
                // Vector has consumed this entire region. MTE3 only touches
                // NZ. Refill the released region while the other two drain.
                notify<PIPE_V, PIPE_MTE2>(packed_empty, g);
                if constexpr (kLookahead) {
                    if (g == 0)
                        src = next_stripe();
                    if (src != nullptr)
                        prefetch(g);
                }
            }
            if constexpr (!kLookahead) {
                src = next_stripe();
                if (src != nullptr)
                    for (uint32_t g = 0; g < kPackedStages; ++g)
                        prefetch(g);
            }
        }
    }
    // Final Combine aliases UB. Retire even the last asynchronous NZ reads.
    wait<PIPE_MTE3, PIPE_V, kNZCredits>(kNZEmpty);
    wait<PIPE_V, PIPE_MTE2, kPackedStages>(packed_empty);
}

// AIV0: FP4 weights -> FP8 NZ -> L1B
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, bool kOverlapSharedDispatch, bool kShortRoutedK, bool kBalanceDecodeRows, typename rmsnorm_type>
__aicore__ inline void aiv0_weight_pipeline(__gm__ uint8_t* buffer, __gm__ rmsnorm_type* output,
                                            uint32_t num_tokens, CombineReduceState<kWorkspace>& reduce, uint32_t num_routed_m_blocks,
                                            const layout::Weights& weights, uint32_t core_idx, __gm__ rmsnorm_type* rms_weight, float rms_eps) {
    constexpr auto& kConfig = kWorkspace.config;

    constexpr uint32_t FRAC_K = get_frac_k<uint8_t>();
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);

    // Weight staging; final reduction reuses UB after MTE3 drains
    constexpr ub_ptr<uint8_t> ub_fp4(1, L0BSizeBytes / 2);
    constexpr ub_ptr<uint8_t> ub_nz(1, L0BSizeBytes, ub_fp4.offset(kNumFP4Stages));
    // Large-batch streaming mode (!kLowLatency) keeps 1 NZ slot to reserve UB for early combine reduction
    constexpr uint32_t kNumNZStages = kLowLatency ? 2 : 1;
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type>(ub_nz.offset(1));
    static_assert(ub_nz.offset(kNumNZStages) <= UBSizeBytes and ub_reduce_inputs.shape_n > 0, "AIV0 UB overflow");

    if constexpr (not kLowLatency and kRMSNorm)
        static_assert(ub_reduce_inputs.addr + kConfig.hidden * (2 * sizeof(rmsnorm_type)) + sizeof(vector_float) <= UBSizeBytes);

    // A native K512 tile and an expanded K256 tile both occupy a 64 KiB L1B stage.
    // Low-latency mixed tasks reuse the first 128 KiB by layer. Native FP4 uses
    // two K512 or four K256 slots. The dequantizer uses four packed K256 slots.
    constexpr bool kReusePackedUB = kLowLatency and kConfig.linear1_fp4 and not kConfig.linear2_fp4;
    constexpr uint32_t kDequantStages = kConfig.linear1_fp4 and not kReusePackedUB ? 2 : kNumFP4Stages;
    // The routed-only short-K path reuses the 128 KiB native staging region as four 32 KiB slots.
    constexpr uint32_t kNativeStages = kShortRoutedK ? 4 : (kConfig.linear2_fp4 or kReusePackedUB ? 2 : 1);
    constexpr uint32_t kNativeStageBytes = kShortRoutedK ? BLOCK_N * BLOCK_K / 2 : L0BSizeBytes;
    constexpr ub_ptr<uint8_t> ub_native(1, kNativeStageBytes, kConfig.linear2_fp4 or kReusePackedUB ? 0 : ub_fp4.offset(kDequantStages));
    constexpr bool kSharedNeedsDequant = kConfig.shared_l2_needs_dequant();
    if constexpr (kConfig.linear1_fp4)
        notify<PIPE_MTE3, PIPE_MTE2, kNativeStages>(kPackedEmpty);

    // Initialize UB reuse credits; AIC releases the initial L1B credits
    notify<PIPE_V, PIPE_MTE2, kDequantStages>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);

    sched::LinearTaskState schedule{{0, 0, ~0u, kSharedNeedsDequant ? 0u : ~0u}};
    sched::ExpertCursor<kWorkspace, kLowLatency, kBalanceDecodeRows> expert_cursors[2]{};
    bool previous_native = true;
    uint32_t fp4_stage_idx = 0, nz_stage_idx = 0, native_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace, kLowLatency, kOverlapSharedDispatch, kBalanceDecodeRows>(num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase);
        if (block_phase == sched::BlockPhase::kDone)
            break;

        // Select task weights
        const bool shared_l2 = kSharedNeedsDequant and block_phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;
        const uint32_t num_n_blocks = is_linear1 ? kConfig.get_num_linear1_n_blocks() : kConfig.get_num_linear2_n_blocks();
        const uint32_t num_k = is_linear1 ? kConfig.hidden : (shared_l2 ? kConfig.shared_intermediate_hidden : kConfig.intermediate_hidden);
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        if (not shared_l2)
            expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const auto weight_l2_hint = pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : (expert_cursors[layer_idx].num_expert_m_blocks > 1 ?
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP);
        const uint64_t weight_block_idx = shared_l2 ? n_block_idx :
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const auto weight_data = (is_linear1 ? weights.l1.data : (shared_l2 ? weights.shared_l2.data : weights.l2.data)) +
                                 weight_block_idx * BLOCK_N * (num_k / 2);

        const bool native_fp4 = is_linear1 ? kConfig.linear1_fp4 : kConfig.linear2_fp4;
        if constexpr (kReusePackedUB) {
            if (native_fp4 != previous_native) {
                // Retire every reader of the previous layout before MTE2
                // overwrites it, then restore its credits for the next visit.
                if (previous_native) {
                    wait<PIPE_MTE3, PIPE_MTE2, kNativeStages>(kPackedEmpty);
                    notify<PIPE_MTE3, PIPE_MTE2, kNativeStages>(kPackedEmpty);
                } else {
                    wait<PIPE_V, PIPE_MTE2, kDequantStages>(kFP4Empty);
                    notify<PIPE_V, PIPE_MTE2, kDequantStages>(kFP4Empty);
                }
                previous_native = native_fp4;
            }
        }
        const uint32_t tile_k = BLOCK_K * (native_fp4 and not kShortRoutedK ? 2 : 1);
        for (uint32_t k_idx = 0; k_idx < num_k; k_idx += tile_k) {
            // valid_k remains a multiple of MAD_K, including the final K block
            const uint32_t valid_k = min(tile_k, num_k - k_idx);

            if (native_fp4) {
                const auto packed = ub_native[native_stage_idx];
                wait<PIPE_MTE3, PIPE_MTE2>(kPackedEmpty, native_stage_idx);
                const uint32_t packed_bytes = valid_k * BLOCK_N / 2;
                copy_gm_to_ub(packed.ptr(), const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx) * BLOCK_N / 2),
                              1, packed_bytes, packed_bytes, weight_l2_hint);
                notify<PIPE_MTE2, PIPE_MTE3>(kPackedFull, native_stage_idx);
                wait<PIPE_MTE2, PIPE_MTE3>(kPackedFull, native_stage_idx);
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
                asc_copy_ub2l1(l1b[l1b_stage_idx].template ptr<uint8_t>(), packed.ptr(),
                               valid_k / 64, BLOCK_N, 0, 0);
                notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
                notify<PIPE_MTE3, PIPE_MTE2>(kPackedEmpty, native_stage_idx);
                native_stage_idx = (native_stage_idx + 1) % kNativeStages;
            } else {
                // Load packed FP4
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
                copy_gm_to_ub(ub_fp4[fp4_stage_idx],
                              const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx) * BLOCK_N / 2),
                              valid_k * BLOCK_N / 2, weight_l2_hint);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);

                // Expand FP4 to FP8 NZ at 1/64 scale; weight SFs compensate
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
                vf_cast_fp4_to_fp8_scaled<BLOCK_N * BLOCK_K>(ub_fp4[fp4_stage_idx].ptr(), ub_nz[nz_stage_idx].ptr());
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);

                // Publish L1B to AIC
                wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
                asc_copy_ub2l1(l1b[l1b_stage_idx].template ptr<uint8_t>(), ub_nz[nz_stage_idx].ptr(), BLOCK_K / FRAC_K, BLOCK_N, 0, 0);
                notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
                fp4_stage_idx = (fp4_stage_idx + 1) % kDequantStages;
                nz_stage_idx = (nz_stage_idx + 1) % kNumNZStages;
            }
            l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
            if (not kLowLatency and (not kOverlapSharedDispatch or k_idx + valid_k == num_k))
                advance_combine_reduce<kWorkspace, kRMSNorm>(buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, rms_weight, 1);
        }
    }
    if constexpr (kConfig.linear1_fp4)
        wait<PIPE_MTE3, PIPE_MTE2, kNativeStages>(kPackedEmpty);
}

// AIC: shared and routed GEMMs
template <const auto& kWorkspace, bool kLowLatency, bool kDirectRoutedFP4, bool kOverlapSharedDispatch, bool kShortRoutedK, bool kBalanceDecodeRows, uint32_t kW2Variant = 0>
__aicore__ inline void aic_gemm_pipeline(__gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx,
                                         const layout::Weights& weights, uint32_t core_idx) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kProgressShards = comm::kActiveProgressShards<kBalanceDecodeRows || W2Policy<kW2Variant>::sparse_regular>;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    using Policy = W2Policy<kW2Variant>;
    // In Decode, at most 48 rows of 256 bytes each feed the six-lane
    // pipeline. The smaller A slots free space for two more B tiles.
    constexpr uint32_t kStages = Policy::six_lane ? 5 : kNumL1AStages;
    constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kSFFull{kStages};
    constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kSFEmpty{kStages};
    constexpr uint32_t kARows = Policy::six_lane ? six::kFixRows : BLOCK_M;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(kARows, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, l1a.offset(kStages));
    constexpr uint32_t kNumSFStages = (Policy::six_lane or Policy::zip_decode or Policy::two_sf or kSplitM2Epilogue<kWorkspace, kLowLatency>) ? 2 : 4;
    static_assert(kStages + kNumSFStages <= 8);
    // Six lanes consume at most 48 A rows per FIX. Reducing the SFA stride
    // leaves room for all 80 K64 pairs in each of two scale buffers.
    // Compact W2 still needs three 64 KiB L1B slots at the producer's
    // original address. Only shrink the scale slots, sized for <=64 rows.
    constexpr uint32_t kSFRows = Policy::zip_decode ? six::kMaxRows : kARows;
    constexpr uint32_t kNumSFPairsPerChunk = (Policy::six_lane or Policy::zip_decode) ? 80 :
        (L1SizeBytes - l1b.offset(kStages)) / (kNumSFStages * (BLOCK_M + BLOCK_N) * sizeof(int16_t));
    constexpr l1_ptr<int16_t> l1_sfa(kSFRows, kNumSFPairsPerChunk, l1b.offset(kStages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kNumSFPairsPerChunk, l1_sfa.offset(kNumSFStages));
    // Small decode uses the full L0B for a single N256 x K256 FP8 tile.
    constexpr uint32_t kNumL0BStages = kBalanceDecodeRows and not Policy::double_b ? 1 : kNumL0Stages;
    static_assert(!Policy::compact or (32 * 1536 <= L0ASizeBytes and
                  kNumL1AStages == kNumL1BStages and (1536 / BLOCK_K) % kNumL1AStages == 0));
    // FIX destination at the same UB offset on either AIV, matching aiv_epilogue_comm
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    static_assert(kNumSFPairsPerChunk > 0 and kNumSFPairsPerChunk % (BLOCK_K / MX_SF_DIVISOR) == 0);
    static_assert(l1_sfb.offset(kNumSFStages) <= L1SizeBytes, "L1 overflow");

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;
    // The last layer on this buffer predicts shared-weight reuse across decode steps.
    // The tag selects an L2 hint only. All loads use the current weight pointers.
    const bool check_shared_reuse = (kBalanceDecodeRows and kConfig.track_shared_reuse(num_tokens)) or
                                    ((Policy::six_lane or Policy::zip_decode) and num_tokens > 0 and num_tokens <= six::kBatch);
    const uint64_t shared_weights_tag = check_shared_reuse ?
        reinterpret_cast<uintptr_t>(weights.shared_l1.data) ^ (reinterpret_cast<uintptr_t>(weights.shared_l2.data) >> 7) : 0;
    const bool reuse_shared_weights = num_shared_m_blocks > 1 or
        (check_shared_reuse and asc_load_dev(&kWorkspace.retired.get_ptr(buffer)->shared_weights_tag) == shared_weights_tag);
    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);

    // Initialize reuse credits
    asc_set_mmad_direction_n();
    notify<PIPE_M, PIPE_MTE1, kNumL0BStages>(kL0Empty);
    notify<PIPE_MTE1, PIPE_MTE2, kStages>(kL1AEmpty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);

    sched::LinearTaskState schedule;
    sched::ExpertCursor<kWorkspace, kLowLatency, kBalanceDecodeRows> expert_cursors[2]{};
    uint32_t l1_stage_idx = 0;
    uint32_t sf_stage_idx = 0;
    uint32_t num_issued_gemms = 0;
    bool routed_l1b_initialized = false;
    uint32_t l0a_stage_idx = 0, l0b_stage_idx = 0;
    bool wait_before_l0a_load = true;
    uint32_t num_routed_m_blocks = 0;  // Routed pool only; shared blocks are separate
    bool metadata_ready = false;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kWorkspace, kLowLatency, kOverlapSharedDispatch, kBalanceDecodeRows,
                                                  W2Policy<kW2Variant>::balance_tail, W2Policy<kW2Variant>::front_waves>(
            num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase, metadata_ready);
        if (block_phase == sched::BlockPhase::kDone)
            break;
        if (block_phase == sched::BlockPhase::kNone) {
            // Consume metadata before routed L1B reuses the same intra-block event
            wait_intra_block<PIPE_S, 0>(kMetadataFull);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
            metadata_ready = true;
            continue;
        }

        // Decode the GEMM task
        const bool is_shared = block_phase == sched::BlockPhase::kSharedLinear1 or block_phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1 or block_phase == sched::BlockPhase::kSharedLinear1;

        // Shared experts widen Linear1 N and Linear2 K
        const uint32_t intermediate_hidden = is_shared ? kConfig.shared_intermediate_hidden : kConfig.intermediate_hidden;
        const uint32_t num_linear1_n_blocks = intermediate_hidden / (BLOCK_N / 2);
        const uint32_t hidden = is_shared ? kConfig.shared_hidden : kConfig.hidden;
        const uint32_t num_n_blocks = is_linear1 ? num_linear1_n_blocks : hidden / BLOCK_N;
        const uint32_t num_k = is_linear1 ? hidden : intermediate_hidden;
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
            expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const uint32_t num_dispatch_owners = DispatchRows<kBalanceDecodeRows or Policy::sparse_dispatch>::owners(valid_m);
        const auto weight_sf_l2_hint = (is_shared ? reuse_shared_weights : pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end) ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);
        const uint64_t weight_block_idx = is_shared ? n_block_idx :
            static_cast<uint64_t>(expert_cursors[layer_idx].local_expert_idx) * num_n_blocks + n_block_idx;
        const uint64_t sf_offset = weight_block_idx * num_sf_pairs * BLOCK_N;
        const auto task_weights = is_linear1 ? (is_shared ? weights.shared_l1 : weights.l1) : (is_shared ? weights.shared_l2 : weights.l2);

        // Hand L1B to AIV0 only for weights supplied by its staging pipeline.
        // Six digit rows share one native NZ B tile. The two shared GEMMs
        // continue to use the ordinary MXFP8 input/weight path.
        const bool six_routed = !is_shared && (Policy::six_lane || Policy::use_six(valid_m));
        const bool direct_weights = Policy::six_lane or kConfig.routed_w8a8 or kDirectRoutedFP4 or (is_shared and (is_linear1 or not kConfig.shared_l2_needs_dequant()));
        if (not direct_weights and not routed_l1b_initialized) {
            l1_stage_idx = 0;
            notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);
            if constexpr (Policy::split)
                notify_intra_block<PIPE_MTE1, 1, kNumL1BStages>(kL1BEmpty1);
            routed_l1b_initialized = true;
        }

        // Select input data and scales
        const uint32_t input_block_idx = is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx);
        const auto input_layout = is_linear1 ?
            (is_shared ? kWorkspace.shared_l1_acts : kWorkspace.routed.l1_acts) :
            (is_shared ? kWorkspace.shared_l2_acts : kWorkspace.routed.l2_acts);
        const uint64_t input_m_idx = static_cast<uint64_t>(input_block_idx) * BLOCK_M;
        const bool native_fp4 = six_routed or ((is_linear1 ? kConfig.linear1_fp4 : kConfig.linear2_fp4) and not (is_shared and kConfig.shared_w8a8));
        const auto input_base = input_layout.data.get_ptr(buffer, input_m_idx * (num_k / (native_fp4 and !six_routed ? 2 : 1)));
        const auto scale_base = six_routed ? reinterpret_cast<__gm__ int16_t*>(input_base + six::kScaleStart * num_k)
                                           : input_layout.sf.get_ptr(buffer, input_m_idx * num_sf_pairs);

        constexpr bool kAssist = kAssistM2Decode<kWorkspace, kLowLatency, kBalanceDecodeRows>;
        const bool to_aiv0 = (kSplitM2Epilogue<kWorkspace, kLowLatency> or kAssist) and
            aiv0_owns_gemm<kAssist>(is_linear1, is_shared, schedule);
        // A whole short expert fits in one A slot: 16/32 rows x K1536.
        // Routed tasks use exactly six B tiles, starting/ending at slot 0.
        // Hold slot 0 until all six B tiles have been read; the next direct
        // shared task also waits on slot 0 before it can reuse the B region.
        const bool compact_a = Policy::compact_a(direct_weights, aligned_valid_m, num_k);
        const bool overlap_b = Policy::overlap and !direct_weights;
        const bool defer_l0b = overlap_b and kNumL0BStages == 1 and kNumL0Stages == 2;
        const uint32_t task_rows = valid_m;
        const auto compute = [&]<uint32_t MAD_M, bool kNativeFP4 = false, bool kFullN = false, bool kSix = false>
                              (uint32_t first_row = 0) __aicore__ {
            const uint32_t valid_m = kSix ? min(six::kBatch, task_rows - first_row) * six::kDigits : task_rows;
            const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);
            const auto input = input_base + first_row * six::kDigits * num_k / 2;
            const auto input_sf = scale_base + first_row * six::kDigits * (is_linear1 ? num_sf_pairs : 1u);
            using operand_t = std::conditional_t<kNativeFP4, float4_e2m1x2_t, float8_e4m3_t>;
            constexpr uint32_t pack = kNativeFP4 ? 2 : 1;
            constexpr uint32_t tile_k = (kShortRoutedK or Policy::zip_six) ? BLOCK_K : BLOCK_K * pack;
            static_assert(kNumSFPairsPerChunk % (tile_k / MX_SF_DIVISOR) == 0);
            constexpr uint32_t kFullNDepth = L0BSizeBytes / kNumL0BStages / BLOCK_N;
            constexpr uint32_t MAD_K = kNativeFP4 ? 256 : (kFullN ? kFullNDepth : MMAConfig<MAD_M>::MAD_K);
            constexpr uint32_t MAD_N = kFullN ? BLOCK_N : MMAConfig<MAD_M>::MAD_N;
            static_assert(MAD_N * MAD_K / pack <= L0BSizeBytes / kNumL0BStages);
            constexpr l0a_ptr<operand_t> l0a(MAD_M, MAD_K);
            constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);
            for (uint32_t k_idx = 0; k_idx < num_k; k_idx += tile_k) {
                // valid_k remains a multiple of MAD_K, including the final K block
                const uint32_t valid_k = min(tile_k, num_k - k_idx);
                const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
                const uint32_t num_chunk_pairs = min(kNumSFPairsPerChunk, num_sf_pairs - sf_pair_idx);
                // AIV0 publishes fixed-size L1 slots even when a packed tile uses only half a slot.
                const uint32_t a_slot = compact_a ? 0 : l1_stage_idx;
                const l1_ptr<operand_t, Major::K> a_stage(compact_a ? aligned_valid_m : kARows,
                                                         compact_a ? num_k : tile_k, l1a.offset(a_slot));
                const l1_ptr<operand_t, Major::K> b_stage(BLOCK_N, tile_k, l1b.offset(l1_stage_idx));

                // Prepacked NZ weights can be copied straight to the matching L1B stage.
                if (direct_weights) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                    const uint64_t weight_offset = weight_block_idx * BLOCK_N * (num_k / pack);
                    asc_set_gm2l1_loop_size(1, 1);
                    asc_copy_gm2l1_align(b_stage.template ptr<uint8_t>(),
                                         const_cast<__gm__ uint8_t*>(task_weights.data + weight_offset + k_idx * BLOCK_N / pack),
                                         1, BLOCK_N * valid_k / pack, 0, 0, false,
                                         weight_sf_l2_hint,
                                         BLOCK_N * BLOCK_K, BLOCK_N * BLOCK_K);
                }

                // Load weight scales once per SF chunk
                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    copy_gm_to_l1_mx(l1_sfb[sf_stage_idx],
                                     gm_ptr<int16_t, Major::MN>(BLOCK_N, reinterpret_cast<uintptr_t>(task_weights.sf + sf_offset + sf_pair_idx * BLOCK_N)),
                                     BLOCK_N, num_chunk_pairs, weight_sf_l2_hint);
                }

                // Prefetch independent weights before waiting for activations
                if (k_idx == 0 and first_row == 0 and (not is_shared or not is_linear1))
                    comm::wait_for_block<kWorkspace, kProgressShards>(buffer, rank_idx,
                                                     is_linear1 ? layout::kDispatched : layout::kLinear1Ready,
                                                     (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx,
                                                     is_linear1 ? num_dispatch_owners : num_linear1_n_blocks);

                // Load activations and scales
                if (!compact_a or k_idx == 0) {
                    if (!direct_weights)
                        wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, a_slot);
                    copy_gm_to_l1(a_stage,
                                  gm_ptr<operand_t, Major::K>(num_k / pack, reinterpret_cast<uintptr_t>(input + k_idx / pack)),
                                  valid_m, compact_a ? num_k : valid_k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, a_slot);
                }

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    if (is_linear1) {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::K>(num_sf_pairs, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    } else {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::MN>(kSix ? six::kScaleRows : BLOCK_M,
                                             reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx * (kSix ? six::kScaleRows : BLOCK_M))),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }

                    // One completion covers both scale loads on the same MTE2 queue
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                }

                // Wait for L1 inputs
                if (!compact_a or k_idx == 0)
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, a_slot);
                static_assert(!Policy::split || (!Policy::overlap && !Policy::double_b));
                if (!direct_weights and !overlap_b) {
                    wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);
                    if constexpr (Policy::split)
                        wait_intra_block<PIPE_MTE1, 1>(kL1BFull1, l1_stage_idx);
                }

                // Rotate A and B through their respective L0 slots across K.
                for (uint32_t k_mad_idx = 0; k_mad_idx < valid_k; k_mad_idx += MAD_K) {
                    const uint32_t sf_pair_idx_in_chunk = (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % kNumSFPairsPerChunk;
                    const auto l0a_mad = l0a.offset_bytes(l0a_stage_idx * (L0ASizeBytes / kNumL0Stages)).as_mad_aligned(aligned_valid_m, MAD_K);
                    // A reuse is covered by the preceding split-N B wait, or this B wait.
                    // With a single B slot the previous B wait has already
                    // retired the use of A[i-2]. Two B slots need the original guard.
                    if (wait_before_l0a_load and !defer_l0b)
                        wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                    copy_l1_to_l0a(l0a_mad, a_stage, 0, compact_a ? k_idx + k_mad_idx : k_mad_idx);
                    if (sf_pair_idx % kNumSFPairsPerChunk == 0 and k_mad_idx == 0)
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    copy_l1_to_l0a_mx(l0a_mad, l1_sfa[sf_stage_idx], 0, sf_pair_idx_in_chunk, MAD_K);
                    // A and its scales have no dependency on AIV0's B producer.
                    if (overlap_b and k_mad_idx == 0)
                        wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);
                    const bool is_last_k = k_idx + k_mad_idx + MAD_K == num_k;

                    for (uint32_t n_idx = 0; n_idx < BLOCK_N; n_idx += MAD_N) {
                        const auto l0c_mad = l0c[n_idx / MAD_N].as_mad_aligned(aligned_valid_m, MAD_N);
                        if (n_idx != 0 or not wait_before_l0a_load or defer_l0b)
                            wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        const auto l0b_stage = l0b_ptr<operand_t>(MAD_N, MAD_K, l0b_stage_idx * (L0BSizeBytes / kNumL0BStages));
                        copy_l1_to_l0b(l0b_stage, b_stage, n_idx, k_mad_idx);
                        // The remaining SF load uses a disjoint L1 region.
                        // Release B before FIX or communication can block this tile.
                        if (overlap_b and k_mad_idx + MAD_K == valid_k and n_idx + MAD_N == BLOCK_N)
                            notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1_stage_idx);
                        copy_l1_to_l0b_mx(l0b_stage, l1_sfb[sf_stage_idx], n_idx, sf_pair_idx_in_chunk, MAD_K);
                        // B readiness also covers the earlier A/scales loads on the same MTE1 queue
                        notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        mad(l0c_mad, l0a_mad, l0b_stage, aligned_valid_m, MAD_N, MAD_K,
                            is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                            k_idx + k_mad_idx == 0);
                        notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0BStages;
                        if (not is_last_k)
                            continue;

                        if (n_idx == 0 and block_phase == sched::BlockPhase::kLinear2 and pool_block_idx >= kConfig.get_num_ring_blocks()) {
                            const uint32_t block_end = ceil_div(pool_block_idx - kConfig.get_num_ring_blocks() + 1, kNumCompletionMBlocks) * kNumCompletionMBlocks;
                            comm::wait_for_block<kWorkspace, kProgressShards>(buffer, rank_idx, layout::kCombineSent,
                                                             num_shared_m_blocks + block_end - 1, kNumAICores);
                        }
                        if constexpr (kSix) {
                            // W2 keeps AIV0 on weights. AIV1 folds both
                            // projections using the same UB credits as FC1.
                            const uint32_t slot = (num_issued_gemms + first_row / six::kBatch) % kNumEpilogueStages;
                            static_assert(MAD_N == BLOCK_N && six::kFixRows * BLOCK_N * sizeof(float) <= ub_accum.size_per_stage());
                            if constexpr (Policy::zip_six)
                                wait_intra_block<PIPE_FIX, 1>(kLinear1Empty, slot);
                            else
                                wait_intra_block<PIPE_FIX, 0>(kLinear1Empty0, slot);
                            copy_l0c_to_ub(ub_ptr<float>(six::kFixRows, BLOCK_N, ub_accum[slot].addr),
                                           l0c_mad, valid_m, BLOCK_N, asc_dual_dst_mode::DUAL_DST_DISABLE, Policy::zip_six ? 1 : 0);
                            if constexpr (Policy::zip_six)
                                notify_intra_block<PIPE_FIX, 1>(kLinear1Full, slot);
                            else
                                notify_intra_block<PIPE_FIX, 0>(kLinear1Full0, slot);
                            continue;
                        }
                        // One epilogue credit covers BLOCK_N columns
                        const uint32_t fix_step_m = is_linear1 ? STORE_BLOCK_M : valid_m;
                        for (uint32_t m_idx_in_block = 0; m_idx_in_block < valid_m; m_idx_in_block += fix_step_m) {
                            static_assert(kNumEpilogueStages == 2);
                            const uint32_t fix_stage_idx = is_linear1 ?
                                linear1_fix_slot<Policy::rotate_fix, STORE_BLOCK_M>(valid_m, m_idx_in_block, num_issued_gemms) :
                                num_issued_gemms % kNumEpilogueStages;
                            if (n_idx == 0) {
                                if (to_aiv0)
                                    wait_intra_block<PIPE_FIX, 0>(kLinear1Empty0, fix_stage_idx);
                                else
                                    wait_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Empty : kLinear2Empty, fix_stage_idx);
                            }
                            if (is_linear1) {
                                copy_l0c_to_ub(ub_ptr<bfloat16_t>(STORE_BLOCK_M, BLOCK_N, ub_accum[fix_stage_idx].addr + n_idx * sizeof(bfloat16_t)), l0c_mad.offset_nz_m(m_idx_in_block),
                                               min(STORE_BLOCK_M, valid_m - m_idx_in_block), MAD_N, asc_dual_dst_mode::DUAL_DST_DISABLE, to_aiv0 ? 0 : 1);
                            } else {
                                // Store shared output to combine; routed output to the ring
                                const auto output_base = is_shared ?
                                    combine_input + kConfig.get_combine_m_idx(kConfig.num_topk, 0) * kConfig.hidden : routed_output;
                                const uint64_t output_m_idx = is_shared ?
                                    static_cast<uint64_t>(pool_block_idx) * BLOCK_M :
                                    kConfig.get_ring_m_idx(pool_block_idx);
                                copy_l0c_to_gm(output_base + output_m_idx * hidden + n_block_idx * BLOCK_N + n_idx, l0c_mad, valid_m, MAD_N, hidden, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                            }
                            if (n_idx + MAD_N == BLOCK_N) {
                                if (to_aiv0)
                                    notify_intra_block<PIPE_FIX, 0>(kLinear1Full0, fix_stage_idx);
                                else
                                    notify_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Full : kLinear2Full, fix_stage_idx);
                            }
                        }
                    }
                    wait_before_l0a_load = BLOCK_N == MAD_N;
                    l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
                }

                // Release L1 after the last L0 load
                if (!direct_weights and !overlap_b) {
                    notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1_stage_idx);
                    if constexpr (Policy::split)
                        notify_intra_block<PIPE_MTE1, 1>(kL1BEmpty1, l1_stage_idx);
                }
                if (!compact_a or k_idx + valid_k == num_k)
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, a_slot);
                l1_stage_idx = (l1_stage_idx + 1) % kStages;
                if ((sf_pair_idx + tile_k / MX_SF_DIVISOR) % kNumSFPairsPerChunk == 0 or k_idx + valid_k == num_k) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    sf_stage_idx = (sf_stage_idx + 1) % kNumSFStages;
                }
            }
        };
        if constexpr (Policy::zip_decode) {
            // A hot expert stays on one K sweep in FP8. Cold experts
            // share a decoded FP4 B tile across all six activation rows.
            if constexpr (Policy::zip_six) {
                if (six_routed)
                    compute.template operator()<128, true, true, true>();
                else
                    compute.template operator()<128>();
            } else {
                compute.template operator()<128>();
            }
        } else if constexpr (Policy::six_lane) {
            if (six_routed) {
                // M<=8 per rank, at most 64 rows for a hot EP8 expert. Publish
                // the first FIX before issuing more than two slots of data.
                assert(task_rows <= six::kMaxRows);
                for (uint32_t first = 0; first < task_rows; first += six::kBatch) {
                    compute.template operator()<128, true, true, true>(first);
                    if (first == 0)
                        asc_store_dev(num_issued_gemms_ptr, num_issued_gemms + 1);
                }
                ++num_issued_gemms;
                continue;
            }
            compute.template operator()<128>();
        } else if (kDirectRoutedFP4 and not is_shared) {
            if (valid_m <= 128)
                compute.template operator()<128, true, true>();
            else
                compute.template operator()<BLOCK_M, true, true>();
        } else if (native_fp4) {
            if (valid_m <= 128)
                compute.template operator()<128, true>();
            else
                compute.template operator()<BLOCK_M, true>();
        } else if ((kBalanceDecodeRows or (Policy::double_b and !direct_weights)) and valid_m <= 128) {
            compute.template operator()<128, false, true>();
        } else if (valid_m <= 128) {
            compute.template operator()<128>();
        } else {
            compute.template operator()<BLOCK_M>();
        }

        asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);
    }
    if constexpr (kHasSharedExperts)
        asc_sync_data_barrier(DSB_DDR);
    asc_sync_block_wait(PIPE_S, kCleanupReadyID);
    // Each AIC has observed both local readers; join before clearing shared controls.
    asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
    asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
    for (uint32_t stage_idx = 0; stage_idx < layout::kNumProgressStages; ++ stage_idx)
        for (uint32_t counter_idx = core_idx; counter_idx < (num_shared_m_blocks + num_routed_m_blocks) * layout::kNumProgressShards; counter_idx += kNumAICores)
            asc_store_dev(kWorkspace.progress.blocks.get_ptr(buffer, stage_idx * kWorkspace.num_max_progress_blocks * layout::kNumProgressShards + counter_idx), uint32_t{0});
    asc_store_dev(kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx), uint32_t{0});
    asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), uint8_t{0});
    for (uint32_t peer_idx = core_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAICores)
        asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx), uint64_t{0});
    if (core_idx == 0) {
        asc_store_dev(routed_m_block_count_ptr, uint32_t{0});
        const uint64_t epoch = asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer));
        const auto retired = kWorkspace.retired.get_ptr(buffer);
        // Publish the epoch after recording the preceding metadata extent.
        asc_store_dev(&retired->num_experts, uint64_t{kConfig.num_experts});
        asc_store_dev(&retired->metadata_end, kWorkspace.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t));
        asc_store_dev(&retired->shared_weights_tag, shared_weights_tag);
        asc_store_dev(&retired->epoch, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
}

// In split mode AIV0 pulls tokens, AIV1 returns results, and both process Linear1.
template <const auto& kWorkspace, bool kLowLatency, bool kRMSNorm, bool kOverlapSharedDispatch, bool kSiTUGLU,
          bool kBalanceDecodeRows, bool kPeerReturn, bool kAiv0 = false, bool kW2ReturnBurst = false, uint32_t kW2Variant = 0, typename rmsnorm_type>
__aicore__ inline void aiv_epilogue_comm(__gm__ uint8_t* buffer, const layout::Weights& weights, __gm__ rmsnorm_type* output,
                                          uint32_t num_tokens, uint32_t rank_idx,
                                          CombineReduceState<kWorkspace>& reduce,
                                          float activation_clamp, float gate_beta, float up_beta, uint32_t core_idx, const layout::SymBuffer& sym_buffer, __gm__ rmsnorm_type* rms_weight, float rms_eps) {
    constexpr auto& kConfig = kWorkspace.config;
    constexpr uint32_t kProgressShards = comm::kActiveProgressShards<kBalanceDecodeRows || W2Policy<kW2Variant>::sparse_regular>;
    constexpr bool kHasSharedExperts = kConfig.num_shared_experts > 0;
    constexpr uint32_t num_first_wave_blocks = ceil_div(kNumAICores, kConfig.get_num_linear1_n_blocks());

    constexpr uint32_t kNumOutputSFPairs = 2;
    constexpr uint32_t kNumUBAlignmentBytes = 32;

    // AIV1 UB with early reduction (bytes); H=hidden
    // Region        Buffers  Bytes/buffer
    // FIX accum           2  STORE_BLOCK_M * BLOCK_N * 2
    // Route weights       1  STORE_BLOCK_M * 4
    // Output SF           2  STORE_BLOCK_M * 4
    // Pull tokens         3  H
    // Pull SF             3  align(H/32, 32)
    // Peer offsets        1  num_ranks * 8
    // Progress delta      1  32: [1, 0, ..., 0] for atomic publication
    // Push tokens         3  H * 2
    // Early reduce        2  Remaining UB, rounded down to whole vectors
    // Split M2 uses a separate single-stage reduction row after the activation tables.
    // Without early reduction, push expands into available UB up to kNumPushStages
    // Peer offsets and push tokens start at 32-byte boundaries
    // Final reduce reuses UB from offset 0 after MTE3 stores complete
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    constexpr ub_ptr<float> ub_route_weights(1, STORE_BLOCK_M, ub_accum.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_output_sf(kNumOutputSFPairs, STORE_BLOCK_M, ub_route_weights.offset(1));

    constexpr uint32_t kInputRowBytes = kConfig.hidden / (kConfig.linear1_fp4 ? 2 : 1);
    constexpr ub_ptr<float8_e4m3_t> ub_pull_token(1, kInputRowBytes, ub_output_sf.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_pull_sf(1, aligned(kConfig.num_input_sf_pairs * sizeof(int16_t), kNumUBAlignmentBytes) / sizeof(int16_t),
                                         ub_pull_token.offset(kNumPullStages));

    // Only the throughput split moves pulls to AIV0 and reclaims AIV1 pull space for returns.
    constexpr bool kSplitEpilogue = kSplitM2Epilogue<kWorkspace, kLowLatency>;
    using Policy = W2Policy<kW2Variant>;
    constexpr bool kSix = Policy::six_lane;
    constexpr bool kSplitDigits = kSix || Policy::zip_six;
    constexpr bool kAssist = kSix or kAssistM2Decode<kWorkspace, kLowLatency, kBalanceDecodeRows>;
    constexpr bool kEarlyM2 = kPipelineM2Combine<kWorkspace, kLowLatency, kRMSNorm, rmsnorm_type>;
    constexpr uint32_t kOffsetsStart = kEarlyM2 and not kAiv0 ? ub_pull_token.addr : ub_pull_sf.offset(kNumPullStages);
    constexpr ub_ptr<int64_t> ub_offsets(1, kConfig.num_ranks, aligned(kOffsetsStart, kNumUBAlignmentBytes));

    // Progress stays separate; push and early reduction share only the optional stages
    constexpr ub_ptr<uint32_t> ub_progress_delta(1, kNumUBAlignmentBytes / sizeof(uint32_t), aligned(ub_offsets.offset(1), kNumUBAlignmentBytes));
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, kConfig.hidden, ub_progress_delta.offset(1));
    constexpr ub_ptr<uint64_t> ub_ready_sentinel(1, kDataBlockBytes / sizeof(uint64_t), UBSizeBytes - (kLowLatency ? kDataBlockBytes : 0));
    static_assert(ub_push_token.offset(kNumPushStagesWithEarlyReduce) <= ub_ready_sentinel.addr, "AIV1 push UB overflow");
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kWorkspace, kRMSNorm, rmsnorm_type>(ub_push_token.offset(kNumPushStagesWithEarlyReduce));
    if constexpr (not kLowLatency and kRMSNorm)
        static_assert(ub_reduce_inputs.addr + kConfig.hidden * (2 * sizeof(rmsnorm_type)) + sizeof(vector_float) <= UBSizeBytes);
    constexpr uint32_t num_push_stages_in_ub = (ub_ready_sentinel.addr - ub_push_token.addr) / ub_push_token.size_per_stage();
    constexpr bool kDecodeLookup = kLowLatency and kConfig.m2_projected and kSiTUGLU;
    constexpr bool kCanLookup = (kSplitEpilogue or W2Policy<kW2Variant>::activation_table) and kSiTUGLU;
    // Decode reserves 69 KiB for the two tables below the ready sentinel.
    // Early reduction also needs a 36 KiB Top-12 row, leaving seven return slots.
    constexpr uint32_t kDecodePushStages = kSplitDigits ? 4u : W2Policy<kW2Variant>::push8 ? 8u : kDecodeLookup ? 16u :
        (num_push_stages_in_ub < kNumPushStages ? num_push_stages_in_ub : kNumPushStages);
    constexpr uint32_t num_push_stages = kLowLatency ? kDecodePushStages :
        (kEarlyM2 ? 7u : (kSplitEpilogue ? 8u : kNumPushStagesWithEarlyReduce));
    // AIV0 never pushes rows, so its unused push area can hold the lookup table.
    constexpr uint32_t kTableStart = kEarlyM2 and kAiv0 ? ub_push_token.addr : ub_push_token.offset(num_push_stages);
    constexpr ub_ptr<uint8_t> six_lut(1, six::kTableBytes, aligned(kTableStart, 256));
    constexpr ub_ptr<uint8_t> six_pull(six::kDigits, kConfig.hidden / 2, six_lut.offset(1));
    static_assert(!kSplitDigits || six_pull.offset(kNumPullStages) <= ub_ready_sentinel.addr);
    constexpr PipeEvent<PIPE_MTE2, PIPE_V> six_input{2};
    constexpr PipeEvent<PIPE_V, PIPE_MTE3> six_ready{1};
    if constexpr (kSplitDigits) {
        six::init_lut<0, Policy::pair_digits>(six_lut.template ptr<uint64_t>());
        asc_sync_data_barrier(DSB_UB);
    }
    constexpr ub_ptr<float> ub_table(1, 2 * kActSize, aligned(kTableStart, 256));
    constexpr ub_ptr<bfloat16_t> ub_early(kConfig.num_topk, kConfig.hidden, ub_table.offset(1));
    static_assert(not kEarlyM2 or ub_early.offset(1) <= UBSizeBytes);
    static_assert(num_push_stages <= kNumPushStages and num_push_stages <= num_push_stages_in_ub);
    constexpr bool kAiv1Split = W2Policy<kW2Variant>::split and not kAiv0;
    static_assert(!kAiv1Split || (kLowLatency && !kCanLookup && !kEarlyM2 && !kSplitEpilogue && !kAssist &&
                                num_push_stages == 8 && !kRMSNorm && kNumL1BStages == 3));
    constexpr uint32_t kSplitNZBytes = BLOCK_N * BLOCK_K / 2;
    constexpr ub_ptr<uint8_t> split_packed(1, BLOCK_N * BLOCK_K / 8, aligned(kTableStart, 256));
    constexpr ub_ptr<uint8_t> split_nz(1, kSplitNZBytes, split_packed.offset(3));
    static_assert(!kAiv1Split || (split_nz.offset(2) - split_packed.addr == 88 * 1024 &&
                                 split_nz.offset(2) <= ub_ready_sentinel.addr));
    static_assert(not kCanLookup or ub_table.offset(1) <= ub_ready_sentinel.addr, "SiTUGLU tables overlap the ready sentinel");

    static_assert(kLowLatency or (ub_reduce_inputs.offset(kNumReduceStages) <= UBSizeBytes and ub_reduce_inputs.shape_n > 0), "AIV1 UB overflow");

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;

    static_assert(not kAiv0 or kSplitEpilogue or kAssist);
    const bool custom_betas = kSiTUGLU and (gate_beta != 10.0f or up_beta != 10.0f);
    if (kCanLookup and not custom_betas)
        vf_init_situglu(ub_table.ptr(), gate_beta, up_beta);
    if constexpr (kAiv0) {
        notify_intra_block<PIPE_MTE3, 0, kNumEpilogueStages>(kLinear1Empty0);
    } else {
        notify_intra_block<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);
        notify_intra_block<PIPE_S, 1, kNumEpilogueStages>(kLinear2Empty);
    }
    notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    if constexpr (kSplitEpilogue ? kAiv0 : not kAiv0)
        notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);

    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);

    uint32_t num_routed_m_blocks = 0;  // Routed pool only; shared blocks are separate
    bool metadata_ready = false;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    for (uint32_t i = 0; i < ub_progress_delta.shape_n; ++ i)
        ub_progress_delta.ptr()[i] = i == 0;
    if constexpr (kLowLatency and not kAiv0)
        ub_ready_sentinel.ptr()[0] = ~uint64_t{0};
    asc_sync_data_barrier(DSB_UB);
    if constexpr (not (kAssist and kAiv0)) {
        copy_gm_to_ub(ub_offsets.template ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(sym_buffer.offsets), 1, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t));
        notify<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
        wait<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
    }
    const auto publish_block_progress = [&](layout::ProgressStage stage, uint32_t slot_idx, bool folded = false) __aicore__ {
        const auto progress = kWorkspace.progress.blocks.get_ptr(buffer, kConfig.get_progress_idx(stage, slot_idx, core_idx % kProgressShards, kWorkspace.num_max_progress_blocks));
        // Only direct FIX output can use scalar publication. Folded
        // results must retire the AIV store before publishing.
        if (stage == layout::kLinear2Ready and !folded) {
            asc_atomic_add(progress, uint32_t{1});
            return;
        }
        asc_sync_data_barrier(DSB_DDR);
        // MTE3 orders payload stores before the progress atomic
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        copy_ub_to_gm(progress, ub_progress_delta.ptr(), 1, ub_progress_delta.shape_n, kNumUBAlignmentBytes, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
        asc_set_atomic_none();
    };

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);

    // Sparse dispatch can rotate input owners without changing return ownership.
    // Peer metadata is concatenated by source rank with unit stride. Skip
    // the stride fetch, modulo and wrap in this specialization only.
    constexpr bool kLinearPull = kPeerReturn and W2Policy<kW2Variant>::flow;
    using PullRows = DispatchRows<kBalanceDecodeRows or W2Policy<kW2Variant>::sparse_dispatch, kSplitEpilogue>;
    const auto first_comm_row = [&](uint32_t block) __aicore__ {
        return DispatchRows<kBalanceDecodeRows || W2Policy<kW2Variant>::sparse_regular, kSplitEpilogue>::first(core_idx, block);
    };

    struct DispatchPullState {
        __gm__ uint32_t* src_m_end = nullptr;
        uint32_t pool_block_idx = 0;
        uint32_t stage_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
        sched::ExpertCursor<kWorkspace, kLowLatency, kBalanceDecodeRows> expert;

        // Permute the concatenated source rows without changing their counts
        uint32_t src_m_stride = 1;
        uint32_t src_m_step = 0;
        uint32_t src_m_idx = 0;
        uint32_t src_rank_idx = 0;
    };
    DispatchPullState pull{.m_idx_in_block = core_idx};

    // For small balanced decode, pull and push still share owners. Record
    // sparse assignments to skip empty blocks and their ready polls.
    const bool track_rows = W2Policy<kW2Variant>::sparse_regular || (kBalanceDecodeRows and num_tokens <= 3);
    uint64_t pending_blocks = 0, multi_row_blocks = 0;

    // Burst the initial routed pull in low-latency mode
    const auto advance_dispatch_pull = [&]() __aicore__ {
        const uint32_t first_row = PullRows::first(core_idx, pull.pool_block_idx);
        if (pull.m_idx_in_block == first_row) {
            // Reuse input rows after all Linear1 N-blocks finish
            if (pull.pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready<kWorkspace, kProgressShards>(buffer, layout::kLinear1Ready,
                                                        num_shared_m_blocks + pull.pool_block_idx - kConfig.get_num_ring_blocks(),
                                                        kConfig.get_num_linear1_n_blocks()))
                return;

            uint32_t expert_m_begin;
            pull.valid_m = pull.expert.advance_to(buffer, pull.pool_block_idx, &expert_m_begin, not metadata_ready);
            if (pull.valid_m == 0)
                return;
            if (PullRows::publishes(first_row, pull.valid_m) or pull.expert.num_expert_m_blocks > 1) {
                if (expert_m_begin == 0) {
                    pull.src_m_end = kWorkspace.expert_src_m_end.get_ptr(buffer, pull.expert.local_expert_idx * kConfig.src_m_end_gm_stride);
                    // Invalidate only this ready prefix row.
                    for (uint32_t src_rank_idx = 0; src_rank_idx < kConfig.num_ranks; src_rank_idx += kDCacheLineBytes / sizeof(uint32_t))
                        __asc_aicore::asc_dcci_single(pull.src_m_end + src_rank_idx);
                    if constexpr (not kLinearPull) {
                        pull.src_m_stride = asc_load_dev(kWorkspace.expert_src_m_stride.get_ptr(buffer, pull.expert.local_expert_idx));
                        pull.src_m_step = kNumAICores * pull.src_m_stride % pull.expert.num_expert_tokens;
                    }
                }
                if constexpr (kLinearPull)
                    pull.src_m_idx = expert_m_begin + first_row;
                else
                    pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + first_row) * pull.src_m_stride % pull.expert.num_expert_tokens;
                if (pull.src_rank_idx != 0 and pull.src_m_idx < pull.src_m_end[pull.src_rank_idx - 1])
                    pull.src_rank_idx = 0;
            }
        }

        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? ceil_div(BLOCK_M, kNumAICores) : kNumCommRowsPerStep) and pull.m_idx_in_block < pull.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += kNumAICores;
            const uint32_t stage_idx = pull.stage_idx;
            pull.stage_idx = (pull.stage_idx + 1) % kNumPullStages;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);
            while (pull.src_m_idx >= pull.src_m_end[pull.src_rank_idx])
                ++ pull.src_rank_idx;
            const uint32_t src_rank_idx = pull.src_rank_idx;
            const uint32_t src_slot_idx = pull.src_m_idx - (src_rank_idx == 0 ? 0 : pull.src_m_end[src_rank_idx - 1]);

            if constexpr (kLinearPull) {
                pull.src_m_idx += kNumAICores;
            } else {
                pull.src_m_idx += pull.src_m_step;
                if (pull.src_m_idx >= pull.expert.num_expert_tokens) {
                    pull.src_m_idx -= pull.expert.num_expert_tokens;
                    pull.src_rank_idx = 0;
                }
            }
            const auto remote_base = layout::SymBuffer::map(buffer, src_rank_idx, ub_offsets.ptr());

            // Resolve the source token
            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            uint64_t token_metadata = 0;
            if constexpr (kLowLatency) {
                const auto metadata_ptr = kWorkspace.fast_src_metadata.get_ptr(buffer,
                    kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx, layout::kNumFastSrcSlotsPerExpert));
                comm::wait_until([&]() __aicore__ {
                    if (((token_metadata = asc_load_dev(metadata_ptr)) & layout::kRecordArrivalBit) != 0)
                        return true;
                    comm::backoff();
                    return false;
                }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
                asc_store_dev(metadata_ptr, uint64_t{0});
                token_metadata &= ~uint64_t{layout::kRecordArrivalBit};
            } else {
                token_metadata = asc_load_dev(kWorkspace.src_token_metadata.get_ptr(buffer,
                    kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx)));
            }
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;

            // Top-k routes reuse the same small decode input on multiple experts.
            constexpr bool kBypassInputCache = kLowLatency and not kBalanceDecodeRows;
            // Pull token data and scales
            copy_gm_to_ub(ub_pull_token[stage_idx], kWorkspace.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kInputRowBytes),
                          kInputRowBytes, kBypassInputCache ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(),
                          kWorkspace.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                          1, kConfig.num_input_sf_pairs, kConfig.num_input_sf_pairs * sizeof(int16_t),
                          kBypassInputCache ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            if (kSix || Policy::use_six(pull.valid_m)) {
                // Keep peer traffic at one MXFP8 row. Split exactly once per
                // received row, before the twelve FC1 column tiles fan out.
                assert(m_idx_in_block < six::kMaxRows);
                notify<PIPE_MTE2, PIPE_V>(six_input, stage_idx);
                wait<PIPE_MTE2, PIPE_V>(six_input, stage_idx);
                six::split<5120, Policy::pair_digits>(ub_pull_token[stage_idx].template ptr<uint8_t>(), six_pull[stage_idx].ptr(),
                                 six_lut.ptr(), 1);
                notify<PIPE_V, PIPE_MTE3>(six_ready, stage_idx);
                wait<PIPE_V, PIPE_MTE3>(six_ready, stage_idx);
                const auto block = kWorkspace.routed.l1_acts.data.template get_ptr<uint8_t>(
                    buffer, (ring_m_idx - m_idx_in_block) * kInputRowBytes);
                const uint32_t digit_row = m_idx_in_block * six::kDigits;
                auto sf = reinterpret_cast<__gm__ int16_t*>(block + six::kScaleStart * kInputRowBytes);
                copy_ub_to_gm(block + digit_row * (kInputRowBytes / 2), six_pull[stage_idx].ptr(),
                              1, 3 * kInputRowBytes, 3 * kInputRowBytes, kWriteThroughShare);
                constexpr uint32_t pairs = kConfig.num_input_sf_pairs;
                copy_ub_to_gm<six::kDigits>(sf + digit_row * pairs, ub_pull_sf[stage_idx],
                                            1, pairs, pairs * sizeof(int16_t), kWriteThroughShare,
                                            pairs * sizeof(int16_t), 0);
            } else {
                notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
                wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
                copy_ub_to_gm(kWorkspace.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kInputRowBytes),
                              ub_pull_token[stage_idx].ptr(), 1, kInputRowBytes,
                              kInputRowBytes, kWriteThroughShare);
                copy_ub_to_gm(kWorkspace.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                              ub_pull_sf[stage_idx].ptr(), 1, kConfig.num_input_sf_pairs,
                              kConfig.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            }
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);

            const uint64_t combine_m_idx = kConfig.get_combine_m_idx(token_topk_idx % kConfig.num_topk, src_token_idx);

            // Copy route weights as FP32 bits while DMA runs
            asc_store_dev(kWorkspace.routed.topk_weights.template get_ptr<uint32_t>(buffer, pool_m_idx), static_cast<uint32_t>(token_metadata >> 32));
            // Source metadata: rank [31:24], combine M [23:0]
            asc_store_dev(kWorkspace.routed.src_metadata.get_ptr(buffer, pool_m_idx), static_cast<uint32_t>(combine_m_idx) | (src_rank_idx << 24));
        }

        if (pull.m_idx_in_block >= pull.valid_m) {
            if (track_rows and pull.pool_block_idx < 64 and first_row < pull.valid_m) {
                const uint64_t bit = uint64_t{1} << pull.pool_block_idx;
                pending_blocks |= bit;
                if (first_row + kNumAICores < pull.valid_m)
                    multi_row_blocks |= bit;
            }
            // Only lanes owning rows contribute to the sparse block's ready count.
            if (PullRows::publishes(first_row, pull.valid_m))
                publish_block_progress(layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx);
            ++ pull.pool_block_idx;
            pull.m_idx_in_block = PullRows::first(core_idx, pull.pool_block_idx);
        }
    };

    struct EpilogueState {
        sched::LinearTaskState schedule;
        sched::ExpertCursor<kWorkspace, kLowLatency, kBalanceDecodeRows> expert;
        uint32_t task_idx;
        uint32_t valid_m;
        sched::BlockPhase phase = sched::BlockPhase::kNone;
        uint32_t m_idx_in_block = 0;
        uint32_t num_completed_gemms = 0;  // Advanced by epilogue, paired with num_issued_gemms
    };
    EpilogueState epi{};
    sched::ExpertCursor<kWorkspace, kLowLatency, kBalanceDecodeRows> six_fc2_cursor{};
    struct DirectState {
        sched::ExpertCursor<kWorkspace, kLowLatency, kBalanceDecodeRows> cursors[2]{};
        bool staged = false, active = false;
        uint32_t routed_completed = 0;
    } b_half{};
    if constexpr (kAiv1Split) {
        notify<PIPE_V, PIPE_MTE2, 3>(kSplitPackedEmpty);
        notify<PIPE_MTE3, PIPE_V, 2>(kSplitNZEmpty);
    }

    // Process Linear1 rows or wait for Linear2 stores
    const auto advance_epilogue = [&](bool routed_push_submitted) __aicore__ -> void {
        if (epi.phase == sched::BlockPhase::kNone)
            epi.task_idx = sched::take_linear_task<kWorkspace, kLowLatency, kOverlapSharedDispatch, kBalanceDecodeRows,
                                                  W2Policy<kW2Variant>::balance_tail, W2Policy<kW2Variant>::front_waves>(
                num_tokens, num_routed_m_blocks, epi.schedule, core_idx, epi.phase, metadata_ready);

        // Start pulling inputs as soon as metadata is complete when overlapping shared Linear1.
        if (not metadata_ready and (kLowLatency or kOverlapSharedDispatch or epi.phase != sched::BlockPhase::kSharedLinear1) and
            asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx)) == layout::kMetadataComplete) {
            asc_sync_data_barrier(DSB_DDR);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
            metadata_ready = true;
        }
        if (epi.phase == sched::BlockPhase::kNone or epi.phase == sched::BlockPhase::kDone)
            return;
        // Prioritize initial pull and routed pushes over shared epilogue in low-latency mode.
        if (kLowLatency and not kAiv0 and ((epi.phase == sched::BlockPhase::kSharedLinear1 and pull.pool_block_idx < (metadata_ready ? min(num_first_wave_blocks, num_routed_m_blocks) : num_first_wave_blocks)) or (epi.phase == sched::BlockPhase::kSharedLinear2 and not routed_push_submitted)))
            return;

        // Submit the current six half-tiles only after the previous FIX has retired.
        // Until all external inputs to this stripe are available, keep dispatch
        // and combine alive without putting an empty-slot wait on MTE3.
        if constexpr (kAiv1Split) {
            const bool first = epi.phase == sched::BlockPhase::kLinear1;
            if ((first or epi.phase == sched::BlockPhase::kLinear2) and !b_half.staged) {
                constexpr uint32_t kTiles = 6, kPackedBytes = BLOCK_N * BLOCK_K / 4;
                constexpr l1_ptr<float8_e4m3_t, Major::K> w2_l1b(BLOCK_N, BLOCK_K, kNumL1AStages * L0ASizeBytes);
                const uint32_t n = first ? kConfig.get_num_linear1_n_blocks() : kConfig.get_num_linear2_n_blocks();
                const uint32_t block = epi.task_idx / n;
                auto& cursor = b_half.cursors[first ? 0 : 1];
                const uint32_t valid = cursor.advance_to(buffer, block);
                const uint32_t need = first ? DispatchRows<kBalanceDecodeRows>::owners(valid) : kConfig.get_num_linear1_n_blocks();
                if (!comm::is_block_ready<kWorkspace, kProgressShards>(
                        buffer, first ? layout::kDispatched : layout::kLinear1Ready, num_shared_m_blocks + block, need))
                    return;
                if (block >= kConfig.get_num_ring_blocks()) {
                    const uint32_t prev = block - kConfig.get_num_ring_blocks();
                    const uint32_t last = ceil_div(prev + 1, kNumCompletionMBlocks) * kNumCompletionMBlocks - 1;
                    if (!comm::is_block_ready<kWorkspace, kProgressShards>(buffer,
                            first ? layout::kLinear2Ready : layout::kCombineSent, num_shared_m_blocks + (first ? prev : last),
                            first ? kConfig.get_num_linear2_n_blocks() : kNumAICores))
                        return;
                }
                const uint64_t stripe = static_cast<uint64_t>(cursor.local_expert_idx) * n + epi.task_idx % n;
                auto src = const_cast<__gm__ uint8_t*>((first ? weights.l1.data : weights.l2.data) +
                                                       stripe * kTiles * kPackedBytes + kPackedBytes / 2);
                const auto prefetch = [&](uint32_t tile) __aicore__ {
                    const uint32_t p = tile % 3;
                    wait<PIPE_V, PIPE_MTE2>(kSplitPackedEmpty, p);
                    copy_gm_to_ub(split_packed[p], src + tile * kPackedBytes, kPackedBytes / 2,
                                  asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    notify<PIPE_MTE2, PIPE_V>(kSplitPackedFull, p);
                };
                for (uint32_t t = 0; t < 3; ++t)
                    prefetch(t);
                for (uint32_t t = 0; t < kTiles; ++t) {
                    const uint32_t p = t % 3, z = t % 2;
                    wait<PIPE_MTE2, PIPE_V>(kSplitPackedFull, p);
                    wait<PIPE_MTE3, PIPE_V>(kSplitNZEmpty, z);
                    vf_unpack_mxfp2_fast2<kSplitNZBytes>(split_packed[p].ptr(), split_nz[z].ptr());
                    notify<PIPE_V, PIPE_MTE2>(kSplitPackedEmpty, p);
                    notify<PIPE_V, PIPE_MTE3>(kSplitNZFull, z);
                    if (t + 3 < kTiles)
                        prefetch(t + 3);
                    wait<PIPE_V, PIPE_MTE3>(kSplitNZFull, z);
                    wait_intra_block<PIPE_MTE3, 1>(kL1BEmpty1, p);
                    asc_copy_ub2l1(w2_l1b[p].template ptr<uint8_t>() + kSplitNZBytes, split_nz[z].ptr(),
                                   (BLOCK_K / 2) / get_frac_k<uint8_t>(), BLOCK_N, 0, 0);
                    notify_intra_block<PIPE_MTE3, 1>(kL1BFull1, p);
                    notify<PIPE_MTE3, PIPE_V>(kSplitNZEmpty, z);
                }
                b_half.staged = true;
                b_half.active = true;
            }
        }
        // Keep this check even on the decode helper. Dispatch writes the
        // route weights, which we prefetch before waiting for the FIX event.
        if (epi.m_idx_in_block == 0 and asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms)
            return;

        const bool is_shared = epi.phase == sched::BlockPhase::kSharedLinear1 or epi.phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = epi.phase == sched::BlockPhase::kLinear1 or epi.phase == sched::BlockPhase::kSharedLinear1;
        const uint32_t num_n_blocks = is_linear1 ? (is_shared ? kConfig.get_num_shared_linear1_n_blocks() : kConfig.get_num_linear1_n_blocks()) :
            (is_shared ? kConfig.get_num_shared_linear2_n_blocks() : kConfig.get_num_linear2_n_blocks());
        const uint32_t pool_block_idx = epi.task_idx / num_n_blocks;
        if constexpr (kSplitEpilogue or kAssist) {
            // Only the owner consumes FIX events and publishes block progress.
            if (kAiv0 != (kSix ? !is_shared : aiv0_owns_gemm<kAssist>(is_linear1, is_shared, epi.schedule))) {
                ++epi.num_completed_gemms;
                epi.phase = sched::BlockPhase::kNone;
                return;
            }
        }

        if constexpr ((kSix && kAiv0) || Policy::zip_six) {
            if (!is_shared && epi.m_idx_in_block == 0)
                epi.valid_m = is_linear1 ? epi.expert.advance_to(buffer, pool_block_idx)
                                         : six_fc2_cursor.advance_to(buffer, pool_block_idx);
        }
        const bool fold_digits = !is_shared && ((kSix && kAiv0) || Policy::use_six(epi.valid_m));
        if (fold_digits) {
            const uint32_t begin = epi.m_idx_in_block;
            const uint32_t rows = min(six::kBatch, epi.valid_m - begin);
            const uint32_t slot = (epi.num_completed_gemms + begin / six::kBatch) % kNumEpilogueStages;
            const uint32_t col = epi.task_idx % num_n_blocks;
            const uint64_t base = kConfig.get_ring_m_idx(pool_block_idx);
            if (is_linear1) {
                wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
                copy_gm_to_ub(ub_route_weights.ptr(), kWorkspace.routed.topk_weights.get_ptr(
                    buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M + begin),
                    1, rows, rows * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                notify<PIPE_MTE2, PIPE_V>(kTopkFull);
            }
            if constexpr (kAiv0)
                wait_intra_block<PIPE_V, 0>(kLinear1Full0, slot);
            else
                wait_intra_block<PIPE_V, 1>(kLinear1Full, slot);
            const uint32_t off = ub_accum[slot].addr;
            const ub_ptr<bfloat16_t> merged(six::kBatch, BLOCK_N, off + six::kReduced);
            six::fold<Policy::zip_bits && kConfig.w2_lut == layout::kMxFp2Lut>(ub_accum[slot].template ptr<float>(), merged.ptr(), rows);
            if (is_linear1) {
                wait<PIPE_MTE2, PIPE_V>(kTopkFull);
                // Reuse the consumed FIX rows for FP8, keeping the BF16
                // source and the six packed rows in separate slot regions.
                auto q = ub_accum[slot].template ptr<float8_e4m3_t>();
                vf_swiglu_quant<true, STORE_BLOCK_M>(
                    merged.ptr(), q, ub_output_sf[slot].ptr(), ub_route_weights.ptr(),
                    rows, activation_clamp, gate_beta, up_beta, nullptr);
                notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
                six::repeat_scales(ub_output_sf[slot].template ptr<uint16_t>());
                constexpr uint32_t cols = kConfig.intermediate_hidden;
                constexpr uint32_t stripe = BLOCK_N / 4;
                const ub_ptr<uint8_t> packed(six::kFixRows, stripe, off + six::kQuantized);
                six::split<128, Policy::pair_digits>(ub_accum[slot].template ptr<uint8_t>(), packed.ptr(), six_lut.ptr(), rows);
                notify<PIPE_V, PIPE_MTE3>(kQuantFull);
                wait<PIPE_V, PIPE_MTE3>(kQuantFull);
                auto block = kWorkspace.routed.l2_acts.data.template get_ptr<uint8_t>(buffer, base * cols);
                auto sf = reinterpret_cast<__gm__ int16_t*>(block + six::kScaleStart * cols);
                copy_ub_to_gm(block + begin * six::kDigits * (cols / 2) + col * stripe,
                              packed, rows * six::kDigits, stripe, cols / 2, kWriteThroughShare);
                copy_ub_to_gm(sf + col * kNumOutputSFPairs * six::kScaleRows + begin * six::kDigits,
                              ub_output_sf[slot], kNumOutputSFPairs, rows * six::kDigits,
                              six::kScaleRows * sizeof(int16_t), kWriteThroughShare);
            } else {
                notify<PIPE_V, PIPE_MTE3>(kQuantFull);
                wait<PIPE_V, PIPE_MTE3>(kQuantFull);
                copy_ub_to_gm(routed_output + (base + begin) * kConfig.hidden + col * BLOCK_N,
                              merged, rows, BLOCK_N, kConfig.hidden * sizeof(bfloat16_t), kWriteThroughShare);
            }
            if constexpr (kAiv0)
                notify_intra_block<PIPE_MTE3, 0>(kLinear1Empty0, slot);
            else
                notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty, slot);
            epi.m_idx_in_block += rows;
            if (epi.m_idx_in_block < epi.valid_m)
                return;
            epi.m_idx_in_block = 0;
        } else if (not is_linear1) {
            // Wait for Linear2 stores and return FIX credit
            wait_intra_block<PIPE_S, 1>(kLinear2Full, epi.num_completed_gemms % kNumEpilogueStages);
            notify_intra_block<PIPE_S, 1>(kLinear2Empty, epi.num_completed_gemms % kNumEpilogueStages);
        } else {
            // Reuse Linear2 inputs after all output N-blocks finish
            if (not is_shared and epi.m_idx_in_block == 0 and pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready<kWorkspace, kProgressShards>(buffer, layout::kLinear2Ready,
                                                        num_shared_m_blocks + pool_block_idx - kConfig.get_num_ring_blocks(),
                                                        kConfig.get_num_linear2_n_blocks()))
                return;

            if (epi.m_idx_in_block == 0 && (!Policy::zip_six || is_shared))
                epi.valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
                    epi.expert.advance_to(buffer, pool_block_idx);
            const uint32_t stage_m_begin = epi.m_idx_in_block;
            const uint32_t stage_idx = linear1_fix_slot<W2Policy<kW2Variant>::rotate_fix, STORE_BLOCK_M>(
                epi.valid_m, stage_m_begin, epi.num_completed_gemms);
            const uint32_t stage_valid_m = min(STORE_BLOCK_M, epi.valid_m - stage_m_begin);
            // Load route weights and wait for FIX
            if (not is_shared) {
                const auto route_weights = kWorkspace.routed.topk_weights.get_ptr(
                    buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M + stage_m_begin);
                wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
                copy_gm_to_ub(ub_route_weights.ptr(), route_weights, 1, stage_valid_m,
                              stage_valid_m * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                notify<PIPE_MTE2, PIPE_V>(kTopkFull);
            }
            if constexpr (kAiv0)
                wait_intra_block<PIPE_V, 0>(kLinear1Full0, stage_idx);
            else
                wait_intra_block<PIPE_V, 1>(kLinear1Full, stage_idx);
            if (not is_shared)
                wait<PIPE_MTE2, PIPE_V>(kTopkFull);

            // Apply the gated activation and quantize one epilogue stage in place
            const auto ub_input = ub_accum[stage_idx].ptr();
            const auto ub_output = reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_input);
            const auto ub_output_sf_ptr = ub_output_sf[stage_idx].ptr();
            const auto activate = [&]<bool kShared>() __aicore__ {
                constexpr bool kFP4 = kShared ? kConfig.shared_l2_fp4() : kConfig.linear2_fp4;
                auto route = kShared ? nullptr : ub_route_weights.ptr();
                if constexpr (kSiTUGLU) {
                    if (custom_betas) {
                        vf_swiglu_quant<not kShared, STORE_BLOCK_M, kFP4, kSiTUGLU, false, true>(
                            ub_input, ub_output, ub_output_sf_ptr, route, stage_valid_m, activation_clamp,
                            gate_beta, up_beta, nullptr);
                        return;
                    }
                }
                vf_swiglu_quant<not kShared, STORE_BLOCK_M, kFP4, kSiTUGLU, kCanLookup>(
                    ub_input, ub_output, ub_output_sf_ptr, route, stage_valid_m, activation_clamp,
                    gate_beta, up_beta, kCanLookup ? ub_table.ptr() : nullptr);
            };
            if (is_shared)
                activate.template operator()<true>();
            else
                activate.template operator()<false>();
            epi.m_idx_in_block += stage_valid_m;

            // Finish GM stores before FIX reuses this UB stage
            if (not is_shared)
                notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
            notify<PIPE_V, PIPE_MTE3>(kQuantFull);
            wait<PIPE_V, PIPE_MTE3>(kQuantFull);

            const uint32_t n_block_idx = epi.task_idx % num_n_blocks;
            const uint64_t output_m_idx = static_cast<uint64_t>(
                is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx)) * BLOCK_M;
            const auto dst_layout = is_shared ? kWorkspace.shared_l2_acts : kWorkspace.routed.l2_acts;
            const uint32_t num_cols = num_n_blocks * (BLOCK_N / 2);
            const uint32_t num_sf_pairs = num_cols / MX_SF_DIVISOR;
            const uint32_t tile_bytes = BLOCK_N / ((is_shared ? kConfig.shared_l2_fp4() : kConfig.linear2_fp4) ? 4 : 2);
            const uint32_t row_bytes = num_n_blocks * tile_bytes;
            const auto dst = dst_layout.data.get_ptr(buffer,
                (output_m_idx + stage_m_begin) * row_bytes + n_block_idx * tile_bytes);
            const auto dst_sf = dst_layout.sf.get_ptr(buffer,
                output_m_idx * num_sf_pairs + n_block_idx * kNumOutputSFPairs * BLOCK_M + stage_m_begin);

            copy_ub_to_gm(dst, ub_ptr<float8_e4m3_t>(STORE_BLOCK_M, tile_bytes, ub_accum[stage_idx].addr),
                          stage_valid_m, tile_bytes, row_bytes, kWriteThroughShare);
            copy_ub_to_gm(dst_sf, ub_output_sf[stage_idx],
                          kNumOutputSFPairs, stage_valid_m, BLOCK_M * sizeof(int16_t), kWriteThroughShare);
            if constexpr (kAiv0)
                notify_intra_block<PIPE_MTE3, 0>(kLinear1Empty0, stage_idx);
            else
                notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty, stage_idx);

            if (epi.m_idx_in_block != epi.valid_m)
                return;
            epi.m_idx_in_block = 0;
        }

        if constexpr (kAiv1Split)
            if (not is_shared) {
                b_half.staged = false;
                ++b_half.routed_completed;
            }
        ++ epi.num_completed_gemms;

        // Shared Linear2 counts each active core once in slot 0
        if (is_linear1) {
            publish_block_progress(layout::kLinear1Ready, (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx);
        } else if (not is_shared) {
            publish_block_progress(layout::kLinear2Ready, num_shared_m_blocks + pool_block_idx, fold_digits);
        } else {
            const uint32_t local_n = num_n_blocks / kNumLocalityDomains;
            const uint32_t local_task_idx = pool_block_idx * local_n + (epi.task_idx % num_n_blocks) % local_n;
            if (local_task_idx + kNumAICoresPerDomain >= num_shared_m_blocks * local_n)
                publish_block_progress(layout::kLinear2Ready, 0);
        }
        epi.phase = sched::BlockPhase::kNone;
    };

    // In the last quarter of communication, probe at most one pending row
    // after a turn without pull/push or epilogue progress. Never spin on a missing route.
    // Reserve only stage 0 here. Its MTE3 -> MTE2 credit protects the next row.
    // The final reducer drains MTE3 and resumes from the same completed-token mask.
    const auto try_one_row = [&]() __aicore__ {
        if constexpr (kEarlyM2) {
            static_assert(ub_early.shape_n == kConfig.hidden and kNumReduceStages == 2);
            advance_combine_reduce<kWorkspace, false, false, 0, true>(
                buffer, output, num_tokens, reduce, ub_early, rms_eps, rms_weight, 1);
            reduce.stage_idx = 0;
        }
    };

    if constexpr (kAiv0) {
        // Metadata is complete on this AIV.
        num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
        metadata_ready = true;
        if constexpr (kAssist) {
            // All routed tiles precede shared Linear2, which is retired by
            // AIV1 during combine. Do not delay the barrier for that phase.
            comm::wait_until([&]() __aicore__ {
                advance_epilogue(true);
                return epi.phase == sched::BlockPhase::kDone or epi.phase == sched::BlockPhase::kSharedLinear2;
            }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
            return;
        }
        comm::wait_until([&]() __aicore__ {
            const uint32_t prev_block = pull.pool_block_idx, prev_row = pull.m_idx_in_block;
            const uint32_t prev_epilogue = epi.num_completed_gemms;
            advance_epilogue(true);
            if (pull.pool_block_idx != num_routed_m_blocks)
                advance_dispatch_pull();
            if (pull.pool_block_idx == num_routed_m_blocks and epi.phase == sched::BlockPhase::kDone)
                return true;
            if (pull.pool_block_idx == prev_block and pull.m_idx_in_block == prev_row and
                pull.pool_block_idx + (num_routed_m_blocks >> 2) >= num_routed_m_blocks and
                epi.m_idx_in_block == 0 and epi.num_completed_gemms == prev_epilogue)
                try_one_row();
            return false;
        }, [&]() __aicore__ { comm::print_local_timeout(rank_idx); });
        wait<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
        return;
    }

    struct CombinePushState {
        sched::ExpertCursor<kWorkspace, kLowLatency, kBalanceDecodeRows> expert;
        uint32_t stage_idx = 0;
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
        uint32_t assigned_block = ~0u;
        bool output_ready = false;
    };
    CombinePushState push{.m_idx_in_block = core_idx};

    // A late rank can expose one prefix while it is still sending the tail.
    // The marker and final sentinel use distinct storage on the SAME MTE3
    // queue. The final inter-AIV barrier retires the earlier store first.
    constexpr bool kEarlyPrefix = W2Policy<kW2Variant>::early_prefix;
    using Early = EarlyReturn<kNumCompletionMBlocks>;
    constexpr ub_ptr<uint64_t> ub_early_marker(1, kDataBlockBytes / sizeof(uint64_t),
                                               ub_ready_sentinel.addr - kDataBlockBytes);
    static_assert(!kEarlyPrefix || (kLowLatency && !kAiv0 && !kRMSNorm && !kCanLookup &&
                  kConfig.num_ranks == 8 && ub_push_token.offset(num_push_stages) <= ub_early_marker.addr));
    uint32_t marker_end = 0, marker_value = 0;

    // Send BF16 rows
    const auto advance_combine_push = [&]() __aicore__ {
        if (push.pool_block_idx == num_routed_m_blocks)
            return;
        // A wrapped ring requires a completion from every lane at each batch boundary.
        // Only skip blocks already visited by this lane's dispatch cursor.
        const bool sparse_return = track_rows and num_routed_m_blocks <= 64 and
                                   num_routed_m_blocks <= kConfig.get_num_ring_blocks();
        if (sparse_return and push.m_idx_in_block == first_comm_row(push.pool_block_idx)) {
            push.pool_block_idx = pending_blocks ? asc_ffz(~pending_blocks) : pull.pool_block_idx;
            push.m_idx_in_block = first_comm_row(push.pool_block_idx);
            if (pending_blocks == 0)
                return;
        }
        const uint32_t pool_block_idx = push.pool_block_idx;
        if constexpr (kPeerReturn) {
            // Each communication lane serves one destination and a disjoint set of experts.
            // With source stride 1, that destination's rows form a single interval per expert.
            static_assert(kNumAICores % kConfig.num_ranks == 0);
            const uint32_t dst = core_idx % kConfig.num_ranks;
            const uint32_t lane = core_idx / kConfig.num_ranks;
            if (push.assigned_block != pool_block_idx) {
                uint32_t block_begin;
                const uint32_t rows = push.expert.advance_to(buffer, pool_block_idx, &block_begin);
                const uint32_t expert = push.expert.local_expert_idx;
                push.m_idx_in_block = push.valid_m = 0;
                if (expert % (kNumAICores / kConfig.num_ranks) == lane) {
                    const auto ends = kWorkspace.expert_src_m_end.get_ptr(buffer, expert * kConfig.src_m_end_gm_stride);
                    const uint32_t begin = max(block_begin, dst == 0 ? 0u : asc_load_dev(ends + dst - 1));
                    const uint32_t end = min(block_begin + rows, asc_load_dev(ends + dst));
                    if (begin < end) {
                        push.m_idx_in_block = begin - block_begin;
                        push.valid_m = end - block_begin;
                    }
                }
                push.assigned_block = pool_block_idx;
                push.output_ready = false;
            }
            if (push.m_idx_in_block < push.valid_m and not push.output_ready) {
                if (not comm::is_block_ready<kWorkspace, kProgressShards>(buffer, layout::kLinear2Ready,
                        num_shared_m_blocks + pool_block_idx, kConfig.get_num_linear2_n_blocks()))
                    return;
                push.output_ready = true;
            }
        } else if (push.m_idx_in_block == first_comm_row(pool_block_idx)) {
            // An empty row owner can advance while the owning AIVs wait for Linear2.
            const bool skip_unowned = kBalanceDecodeRows and num_tokens >= 4;
            if (skip_unowned)
                push.valid_m = push.expert.advance_to(buffer, pool_block_idx);
            if ((not skip_unowned or push.m_idx_in_block < push.valid_m) and
                not comm::is_block_ready<kWorkspace, kProgressShards>(buffer, layout::kLinear2Ready,
                    num_shared_m_blocks + pool_block_idx, kConfig.get_num_linear2_n_blocks()))
                return;
            if (sparse_return) {
                // A hot expert can assign more than one row to this lane.
                push.valid_m = ((multi_row_blocks >> pool_block_idx) & 1u) ?
                    push.expert.advance_to(buffer, pool_block_idx) : push.m_idx_in_block + 1;
                pending_blocks &= pending_blocks - 1;
            } else if (not skip_unowned) {
                push.valid_m = push.expert.advance_to(buffer, pool_block_idx);
            }
        }
        const auto src_metadata_base = kWorkspace.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
        const auto src_block = routed_output + kConfig.get_ring_m_idx(pool_block_idx) * kConfig.hidden;

        // A peer lane owns a contiguous source interval. A single BufferID
        // protects the rows until their independent remote stores retire.
        constexpr bool kBatchSend = kConfig.w2_lut != 0 and kPeerReturn and W2Policy<kW2Variant>::batch_send;
        constexpr uint32_t kRowsPerSlot = kBatchSend ? W2Policy<kW2Variant>::send_rows : 1u;
        static_assert(num_push_stages % kRowsPerSlot == 0);
        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? 1u : kNumCommRowsPerStep) and push.m_idx_in_block < push.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            const uint32_t rows = min(kRowsPerSlot, push.valid_m - m_idx_in_block);
            push.m_idx_in_block += kPeerReturn ? rows : kNumAICores;
            const uint32_t stage_idx = push.stage_idx;
            if (++ push.stage_idx == num_push_stages / kRowsPerSlot)
                push.stage_idx = 0;
            const auto destination = [&](uint32_t meta) __aicore__ {
                const uint64_t row = meta & 0x00ffffffu;
                return layout::SymBuffer::map(kWorkspace.combine_input.get_ptr(buffer, row * kConfig.hidden),
                                              meta >> 24, ub_offsets.ptr());
            };
            const auto first = asc_load_dev(src_metadata_base + m_idx_in_block);
            const auto src = src_block + m_idx_in_block * kConfig.hidden;
            const ub_ptr<bfloat16_t> staged(1, rows * kConfig.hidden, ub_push_token.offset(stage_idx * kRowsPerSlot));

            asc_lock(PIPE_MTE2, stage_idx);
            copy_gm_to_ub(staged, src, rows * kConfig.hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
            asc_unlock(PIPE_MTE2, stage_idx);

            // Destination top-k slots need not be adjacent, even for one peer.
            const auto dst = destination(first);
            const auto dst_next = rows >= 2 ? destination(asc_load_dev(src_metadata_base + m_idx_in_block + 1)) : dst;
            asc_lock(PIPE_MTE3, stage_idx);
            copy_ub_to_gm(dst, staged.ptr(), 1, kConfig.hidden,
                          kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            if (rows >= 2)
                copy_ub_to_gm(dst_next, staged.ptr() + kConfig.hidden, 1, kConfig.hidden,
                              kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            if constexpr (kRowsPerSlot > 2) {
                for (uint32_t j = 2; j < rows; ++j) {
                    const auto target = destination(asc_load_dev(src_metadata_base + m_idx_in_block + j));
                    copy_ub_to_gm(target, staged.ptr() + j * kConfig.hidden, 1, kConfig.hidden,
                                  kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                }
            }
            asc_unlock(PIPE_MTE3, stage_idx);
        }

        if (push.m_idx_in_block >= push.valid_m) {
            ++ push.pool_block_idx;
            push.m_idx_in_block = first_comm_row(push.pool_block_idx);

            // Count each lane exactly once, including empty owners. Reuse
            // the ring's progress atomic when the early cut is also a wrap fence.
            bool publish = (not kLowLatency or num_routed_m_blocks > kConfig.get_num_ring_blocks()) and
                (push.pool_block_idx % kNumCompletionMBlocks == 0 or (not kLowLatency and push.pool_block_idx == num_routed_m_blocks));
            if constexpr (kEarlyPrefix) {
                if (push.pool_block_idx == Early::cut(num_routed_m_blocks, sparse_return)) {
                    publish = true;
                    if (core_idx < kConfig.num_ranks) {
                        marker_end = push.pool_block_idx;
                        marker_value = Early::prefix(marker_end, push.expert.local_expert_idx, push.expert.pool_block_end);
                    }
                }
            }
            if (publish)
                publish_block_progress(layout::kCombineSent, num_shared_m_blocks + push.pool_block_idx - 1);
        }
    };

    // All ones marks final routed combine completion; cores without peers start finished
    uint64_t published_prefix = core_idx >= kConfig.num_ranks ? ~uint64_t{0} : 0;
    const auto advance_combine_completion = [&]() __aicore__ {
        if (published_prefix == ~uint64_t{0})
            return;
        const uint32_t pool_block_end = min(static_cast<uint32_t>(published_prefix) + kNumCompletionMBlocks, num_routed_m_blocks);
        if (push.pool_block_idx < pool_block_end)
            return;
        if (pool_block_end != 0 and not comm::is_block_ready<kWorkspace, kProgressShards>(
                buffer, layout::kCombineSent, num_shared_m_blocks + pool_block_end - 1, kNumAICores))
            return;

        published_prefix = pool_block_end == num_routed_m_blocks ? ~uint64_t{0} : pool_block_end;
        asc_sync_data_barrier(DSB_DDR);
        for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores)
            asc_store_dev(layout::SymBuffer::map(kWorkspace.combine_ready_prefix.get_ptr(buffer, rank_idx), (rank_idx + step_idx) % kConfig.num_ranks, ub_offsets.ptr()), published_prefix);
    };

    // When AIV0 expands shared Linear2 weights, retire its FIX credits before
    // the push barrier, so AIV0 can finish supplying L1B and reach the barrier.
    constexpr bool kDeferSharedLinear2 = kLowLatency and not kConfig.shared_l2_needs_dequant();
    comm::wait_until([&]() __aicore__ {
        const uint32_t prev_pull_blk = pull.pool_block_idx, prev_pull_m = pull.m_idx_in_block;
        const uint32_t prev_epi_done = epi.num_completed_gemms, prev_epi_m = epi.m_idx_in_block;
        const uint32_t prev_push_blk = push.pool_block_idx, prev_push_m = push.m_idx_in_block;
        if (not kLowLatency and metadata_ready)
            advance_combine_completion();

        const bool staged = b_half.staged;
        advance_epilogue(not kDeferSharedLinear2);

        const bool pull_finished = metadata_ready and (kSplitEpilogue or pull.pool_block_idx == num_routed_m_blocks);
        if (pull_finished and (epi.phase == sched::BlockPhase::kDone or
                               (kDeferSharedLinear2 and epi.phase == sched::BlockPhase::kSharedLinear2)) and
            (kLowLatency or published_prefix == ~uint64_t{0}) and push.pool_block_idx == num_routed_m_blocks)
            return true;

        // Advance pull and push independently of epilogue readiness
        // Prefix-ready experts can fill the first compute wave before metadata fully retires.
        if (not kSplitEpilogue and not pull_finished and (metadata_ready or (kLowLatency and pull.pool_block_idx < num_first_wave_blocks)))
            advance_dispatch_pull();
        if (metadata_ready)
            advance_combine_push();
        if constexpr (kEarlyPrefix) {
            // Never block or require this optional notification for progress.
            // A peer that missed it can always use the all-ones completion.
            if (marker_value != 0 and comm::is_block_ready<kWorkspace, kProgressShards>(
                    buffer, layout::kCombineSent, num_shared_m_blocks + marker_end - 1, kNumAICores)) {
                asc_sync_data_barrier(DSB_DDR);
                ub_early_marker.ptr()[0] = marker_value;
                asc_sync_data_barrier(DSB_UB);
                copy_ub_to_gm(layout::SymBuffer::map(kWorkspace.combine_ready_prefix.template get_ptr<uint32_t>(buffer, rank_idx),
                                                     (rank_idx + core_idx) % kConfig.num_ranks, ub_offsets.ptr()),
                              ub_early_marker.template ptr<uint32_t>(), 1, 8, kDataBlockBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
                marker_value = 0;
            }
        }
        if constexpr (kW2ReturnBurst) {
            // AIV0 is busy unpacking. Spend at most one extra AIV1 turn on
            // ready returns after pulls finish and FIX made no progress.
            // Reuse the normal cursor, per-block readiness, locks and retire
            // protocol. Never poll a stalled cursor twice in the same turn.
            if (pull_finished and epi.num_completed_gemms == prev_epi_done and epi.m_idx_in_block == prev_epi_m and
                (push.pool_block_idx != prev_push_blk or push.m_idx_in_block != prev_push_m))
                advance_combine_push();
        }
        if constexpr (kEarlyM2) {
            if (metadata_ready and push.pool_block_idx + (num_routed_m_blocks >> 2) >= num_routed_m_blocks and
                prev_push_blk == push.pool_block_idx and prev_push_m == push.m_idx_in_block and
                epi.m_idx_in_block == 0 and epi.num_completed_gemms == prev_epi_done)
                try_one_row();
        }
        // Return epilogue credits and submit sends before spending the remaining turn on reduction
        if (not kSplitEpilogue and not kLowLatency and pull_finished and epi.m_idx_in_block == 0)
            advance_combine_reduce<kWorkspace, kRMSNorm>(buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, rms_weight, kOverlapSharedDispatch ? 1 : 2);
        if constexpr (kLowLatency) {
            const bool progressed = staged != b_half.staged or (pull.pool_block_idx != prev_pull_blk) or (pull.m_idx_in_block != prev_pull_m) or
                (epi.num_completed_gemms != prev_epi_done) or (epi.m_idx_in_block != prev_epi_m) or
                (push.pool_block_idx != prev_push_blk) or (push.m_idx_in_block != prev_push_m);
            if (not progressed) {
                comm::backoff();
            }
        }
        return false;
    }, [&]() __aicore__ {
        if constexpr (kAiv1Split)
            __asc_aicore::printf("d8 rank=%u core=%u meta=%u staged=%u phase=%u done=%u iss=%u routed=%u pull=%u/%u push=%u\n",
                rank_idx, core_idx, uint32_t(metadata_ready), uint32_t(b_half.staged),
                uint32_t(epi.phase), epi.num_completed_gemms, asc_load_dev(num_issued_gemms_ptr),
                b_half.routed_completed, pull.pool_block_idx, num_routed_m_blocks, push.pool_block_idx);
        comm::print_local_timeout(rank_idx);
    });
    // Final reduction aliases this UB. Consume every initial/returned
    // event, including the idle-core path with no routed tasks at all.
    if constexpr (kAiv1Split) {
        wait<PIPE_MTE3, PIPE_V, 2>(kSplitNZEmpty);
        wait<PIPE_V, PIPE_MTE2, 3>(kSplitPackedEmpty);
        if (b_half.active)
            wait_intra_block<PIPE_MTE3, 1, kNumL1BStages>(kL1BEmpty1);
    }
    if constexpr (kLowLatency) {
        if constexpr (not kRMSNorm)
            notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<kWorkspace, rmsnorm_type>()>(kReduceEmpty);
        asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        asc_sync_inter_wait(PIPE_MTE3, kCombinePushRetiredID);
        for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores)
            copy_ub_to_gm(layout::SymBuffer::map(kWorkspace.combine_ready_prefix.template get_ptr<uint32_t>(buffer, rank_idx),
                                                 (rank_idx + step_idx) % kConfig.num_ranks, ub_offsets.ptr()),
                          ub_ready_sentinel.template ptr<uint32_t>(), 1, 8, kDataBlockBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
    }
    combine_reduce<kWorkspace, kLowLatency, kRMSNorm, kW2Variant>(buffer, output, num_tokens, rank_idx, 2 * core_idx + 1, reduce, rms_weight, rms_eps, [&]() __aicore__ {
        if (epi.phase != sched::BlockPhase::kDone)
            advance_epilogue(true);
        return epi.phase == sched::BlockPhase::kDone;
    });
}

// kLowLatency trades early combine reduction for faster small-batch dispatch, scheduling, and tail preload
template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumSharedExperts,
          uint32_t kNumMaxTokensPerRank, uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          bool kLowLatency, uint32_t kNumMaxProgressBlocks = 0, typename rmsnorm_type = bfloat16_t, bool kRMSNorm = false,
          bool kLinear1FP4 = false, bool kLinear2FP4 = false, bool kSharedW8A8 = false, bool kDirectRoutedFP4 = false,
          bool kOverlapSharedDispatch = false, bool kShortRoutedK = false, bool kRoutedW8A8 = false, bool kSiTUGLU = false, bool kM2Projected = false,
          bool kBalanceDecodeRows = false, bool kPeerReturn = false, uint32_t kW2Lut = 0, bool kW2ReturnBurst = false, uint32_t kW2Variant = 0,
          uint32_t kModelHidden = 3072>
__global__ __mix__(1, 2) void mega_moe_impl(__gm__ rmsnorm_type* output, __gm__ int32_t* cumulative_local_expert_recv_stats,
                                            const layout::Weights weights, uint32_t num_tokens, float activation_clamp, float gate_beta, float up_beta,
                                            layout::SymBuffer sym_buffer,
                                            __gm__ rmsnorm_type* rms_weight, float rms_eps) {
    static constexpr layout::Workspace kWorkspace{
        {kNumRanks, kNumExperts, kNumSharedExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden, kLinear1FP4, kLinear2FP4, kSharedW8A8, kRoutedW8A8, kM2Projected, kW2Lut, kModelHidden}, kNumMaxProgressBlocks};
    static_assert(kModelHidden == 3072 or (kM2Projected and kModelHidden == 5120));
    constexpr auto& kConfig = kWorkspace.config;
    constexpr bool kRoutedW2A8 = kW2Lut != 0;
    static_assert(!kRoutedW2A8 or kW2Lut == layout::kMxFp2Lut or kW2Lut == layout::kInt2Lut);
    static_assert(not kW2ReturnBurst or kRoutedW2A8);
    constexpr bool kSix = W2Policy<kW2Variant>::six_lane;
    static_assert(kW2Variant == 0 or (kRoutedW2A8 and (kW2Variant <= 43 or W2Policy<kW2Variant>::zip_decode)) or kSix);
    static_assert(!kSix || (kLowLatency && (kNumRanks == 1 || kNumRanks == 8) && kNumExperts == kNumRanks * 20 &&
        kNumSharedExperts == 1 && kNumTopk == 8 && kHidden == 5120 && kIntermediateHidden == 1536 &&
        !kSiTUGLU && !kM2Projected && !kW2Lut && !kLinear1FP4 && !kLinear2FP4 && !kRoutedW8A8 && !kSharedW8A8 &&
        !kShortRoutedK && !kDirectRoutedFP4 && !kBalanceDecodeRows && !kPeerReturn && !kRMSNorm));
    constexpr bool kRegularW2 = not kM2Projected and kHidden == 5120 and kNumTopk == 8 and
        (kNumRanks == 1 or kNumRanks == 8) and kNumExperts == kNumRanks * 20 and
        not kSiTUGLU and (kW2Lut == layout::kMxFp2Lut or W2Policy<kW2Variant>::zip_lut) and
        (kW2Variant == 27 or kW2Variant == 32 or kW2Variant == 33 or kW2Variant >= 41) and
        not kW2ReturnBurst and not kPeerReturn;
    static_assert(kW2Variant < 41 or kRegularW2 or kSix);
    constexpr bool kProjectedW2 = kM2Projected and kNumRanks == 8 and kHidden == 1536 and kNumExperts == 512 and kNumTopk == 12;
    static_assert(not kRoutedW2A8 or ((kProjectedW2 or kRegularW2) and kLowLatency and
                  kNumSharedExperts == 1 and kIntermediateHidden == 1536 and
                  not kRMSNorm and not kRoutedW8A8 and not kLinear1FP4 and not kLinear2FP4 and not kSharedW8A8));
    static_assert(not kBalanceDecodeRows or (kM2Projected and kLowLatency));
    static_assert(kWorkspace.num_max_progress_blocks >= kConfig.get_num_max_progress_blocks());

    static_assert(kConfig.get_num_max_m_blocks() < 0x00ffffffu);
    static_assert(kConfig.get_num_ring_blocks() >= kNumCompletionMBlocks or
                  kConfig.get_num_ring_blocks() == kConfig.get_num_max_m_blocks());

    // Block readiness reads the low byte of each completion counter
    static_assert(kConfig.hidden / BLOCK_N <= UINT8_MAX and
                  kConfig.intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX and
                  kConfig.shared_intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX);
    static_assert((kConfig.hidden / BLOCK_N) % kNumLocalityDomains == 0 and
                  (kConfig.intermediate_hidden / (BLOCK_N / 2)) % kNumLocalityDomains == 0);

    static_assert(kNumExperts <= layout::kNumMaxExperts and kNumExperts / kNumRanks <= layout::kNumMaxLocalExperts);
    static_assert(not kDirectRoutedFP4 or (kLinear1FP4 and kLinear2FP4 and kNumSharedExperts > 0));
    static_assert(not kShortRoutedK or (kLowLatency and kNumSharedExperts == 0 and kLinear1FP4));
    static_assert(not kOverlapSharedDispatch or (not kLowLatency and not kDirectRoutedFP4 and
                  kLinear1FP4 and kLinear2FP4 and kSharedW8A8 and kNumSharedExperts == 1));
    asc_init();
    const uint32_t core_idx = static_cast<uint32_t>(block_idx);

    const auto buffer = __builtin_bit_cast(__gm__ uint8_t*, static_cast<uint64_t>(sym_buffer.base));
    const uint32_t rank_idx = sym_buffer.rank_idx;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    // AIC clears controls while AIV finishes vector computation and output stores.
    if ASCEND_IS_AIC {
        aic_gemm_pipeline<kWorkspace, kLowLatency, kDirectRoutedFP4, kOverlapSharedDispatch, kShortRoutedK, kBalanceDecodeRows, kW2Variant>(buffer, num_tokens, rank_idx, weights, core_idx);
        return;
    }

    // Partition tokens across AIVs
    const uint32_t subblock_idx = static_cast<uint32_t>(asc_get_sub_block_id());
    const uint32_t aiv_idx = 2 * core_idx + subblock_idx;

    // Launch metadata before initializing the later reduction state.
    alignas(32) __ubuf__ int64_t ub_offsets[kNumRanks];
    if (subblock_idx == 0) {
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets), reinterpret_cast<__gm__ uint8_t*>(sym_buffer.offsets), 1, sizeof(ub_offsets), sizeof(ub_offsets));
        notify<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        wait<PIPE_MTE2, PIPE_V>(kOffsetsFull);
        asc_vf_call<comm::build_metadata<kWorkspace, kLowLatency, kPeerReturn, W2Policy<kW2Variant>::early_prefix>>(
            dim3(layout::kNumDispatchThreads, 1, 1), buffer, num_tokens, rank_idx,
            core_idx, ub_offsets, cumulative_local_expert_recv_stats);
    }

    // Both AIVs own round-robin tokens and reduce as their producers finish
    const uint32_t num_reduce_tokens = num_tokens > aiv_idx ? ceil_div(num_tokens - aiv_idx, kNumAIVs) : 0;
    CombineReduceState<kWorkspace> reduce{.token_idx = aiv_idx, .num_remaining_tokens = num_reduce_tokens};
    if constexpr (kRMSNorm) {
        notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
        notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
    } else if constexpr (not kLowLatency) {
        notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
    }

    // AIV0: metadata, then the routed six-lane epilogue, M2 Linear1
    // (also dispatch in throughput mode), or routed weight unpacking.
    if (subblock_idx == 0) {
        notify<PIPE_V, PIPE_S>(kMetadataDone);
        wait<PIPE_V, PIPE_S>(kMetadataDone);
        const uint32_t num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;

        // Publish this core's metadata completion to AIV1 via GM and AIC via event
        asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), layout::kMetadataComplete);
        notify_intra_block<PIPE_S, 0>(kMetadataFull);

        if constexpr (kSplitM2Epilogue<kWorkspace, kLowLatency> or
                      kAssistM2Decode<kWorkspace, kLowLatency, kBalanceDecodeRows>)
            aiv_epilogue_comm<kWorkspace, kLowLatency, kRMSNorm, kOverlapSharedDispatch, kSiTUGLU, kBalanceDecodeRows, kPeerReturn, true>(
                buffer, weights, output, num_tokens, rank_idx, reduce, activation_clamp, gate_beta, up_beta, core_idx, sym_buffer, rms_weight, rms_eps);
        if constexpr (kSix) {
            aiv_epilogue_comm<kWorkspace, kLowLatency, kRMSNorm, kOverlapSharedDispatch, kSiTUGLU, kBalanceDecodeRows,
                              kPeerReturn, true, false, kW2Variant>(
                buffer, weights, output, num_tokens, rank_idx, reduce, activation_clamp, gate_beta, up_beta, core_idx, sym_buffer, rms_weight, rms_eps);
        } else if constexpr (W2Policy<kW2Variant>::split) {
            static_assert(kRoutedW2A8 && kLowLatency && kBalanceDecodeRows && kModelHidden == 5120 &&
                          kW2Lut == layout::kMxFp2Lut && !kOverlapSharedDispatch && !kLinear1FP4);
            aiv0_w2_split_pipeline<kWorkspace, kBalanceDecodeRows, W2Policy<kW2Variant>::front_waves>(
                buffer, num_tokens, num_routed_m_blocks, weights, core_idx);
        } else if constexpr (kRoutedW2A8)
            aiv0_w2_decode_pipeline<kWorkspace, kBalanceDecodeRows, W2Policy<kW2Variant>::producer,
                                    W2Policy<kW2Variant>::front_waves, kW2Variant>(buffer, num_tokens, num_routed_m_blocks, weights, core_idx);
        else if constexpr (not kDirectRoutedFP4 and not kRoutedW8A8)
            aiv0_weight_pipeline<kWorkspace, kLowLatency, kRMSNorm, kOverlapSharedDispatch, kShortRoutedK, kBalanceDecodeRows>(buffer, output, num_tokens, reduce, num_routed_m_blocks, weights, core_idx, rms_weight, rms_eps);
        if constexpr (kLowLatency) {
            if constexpr (not kRMSNorm)
                notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages<kWorkspace, rmsnorm_type>()>(kReduceEmpty);
            asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        }
        combine_reduce<kWorkspace, kLowLatency, kRMSNorm, kW2Variant>(buffer, output, num_tokens, rank_idx, aiv_idx, reduce, rms_weight, rms_eps);
        if constexpr (kLowLatency)
            asc_sync_inter_wait(PIPE_V, kCombinePushRetiredID);
    } else {
        // AIV1: epilogue, communication, and early reduction
        aiv_epilogue_comm<kWorkspace, kLowLatency, kRMSNorm, kOverlapSharedDispatch, kSiTUGLU, kBalanceDecodeRows, kPeerReturn, false, kW2ReturnBurst, kW2Variant>(
            buffer, weights, output, num_tokens, rank_idx, reduce, activation_clamp, gate_beta, up_beta, core_idx, sym_buffer, rms_weight, rms_eps);
    }
    // Handoff read retirement without waiting for the final output stores.
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);

    // Drain this AIV's output stores independently of AIC cleanup.
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
}

} // namespace deep_gemm::mega_moe
