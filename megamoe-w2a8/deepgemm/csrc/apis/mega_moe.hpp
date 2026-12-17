#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/torch.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../backends/hccl.hpp"
#include "../backends/ep8_ipc.hpp"
#include "../jit/jit.hpp"
#include "../jit_kernels/mega_moe.hpp"

namespace deep_gemm::mega_moe {

namespace py = pybind11;

// Stable ID in the existing w2_variant launch field. This specialization
// keeps the W4A8 workspace and uses native FP4 only inside the routed GEMMs.
constexpr uint32_t kSixLaneW4Variant = 44;
constexpr uint32_t kZipNativeW2Variant = 51;
constexpr uint32_t kFirstZipBitsW2Variant = 52;  // zipbits, zipahead, zipa8
constexpr uint32_t kLastZipBitsW2Variant = 54;

static layout::Workspace get_workspace(uint32_t num_ranks, uint32_t num_experts,
                                       uint32_t num_max_tokens_per_rank, uint32_t num_topk,
                                       uint32_t hidden, uint32_t intermediate_hidden, uint32_t num_shared_experts,
                                       const std::string& mma_type, bool shared_w8a8, bool m2_projected = false,
                                       uint32_t model_hidden = 3072) {
    DJ_HOST_ASSERT(model_hidden == 3072 or (m2_projected and model_hidden == 5120),
                   "model_hidden=5120 requires M2 projection");
    DJ_HOST_ASSERT(num_ranks > 0 and num_ranks < 256);
    DJ_HOST_ASSERT(num_experts > 0 and num_experts % num_ranks == 0);
    DJ_HOST_ASSERT(num_experts <= layout::kNumMaxExperts and num_experts / num_ranks <= layout::kNumMaxLocalExperts);
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0);
    DJ_HOST_ASSERT(num_topk > 0 and num_topk <= 32);
    DJ_HOST_ASSERT(num_shared_experts <= 2);
    DJ_HOST_ASSERT(hidden > 0 and hidden % (layout::BLOCK_N * kNumLocalityDomains) == 0);
    DJ_HOST_ASSERT(intermediate_hidden >= 512 and
                   intermediate_hidden % layout::BLOCK_N == 0);
    DJ_HOST_ASSERT(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk <
                   layout::kCountArrivalBit);
    const bool linear2_fp4 = mma_type == "fp4xfp4+fp4xfp4";
    const bool linear1_fp4 = linear2_fp4 or mma_type == "fp4xfp4+fp8xfp4";
    const bool routed_w8a8 = mma_type == "fp8xfp8+fp8xfp8";
    // W4A8 keeps both activations and the shared expert in FP8. The six-lane
    // specialization keeps this same workspace and bypasses weight expansion.
    const bool routed_w4a8 = mma_type == "fp8xfp4" or mma_type == "fp8xfp4+fp8xfp4";
    // Both formats have the same storage. The caller selects the codebook
    // explicitly, and the specialization carries it through to the AIV.
    const uint32_t w2_lut = mma_type == "fp8xmxfp2+fp8xmxfp2" ? layout::kMxFp2Lut :
                            mma_type == "fp8xint2+fp8xint2" ? layout::kInt2Lut : 0u;
    const bool routed_w2a8 = w2_lut != 0;
    if (routed_w2a8) {
        // The regular EP8 path shares MXFP8 inputs and includes the shared
        // expert in Combine. model_hidden only controls projected M2.
        const bool regular = not shared_w8a8 and not m2_projected and
            num_experts == num_ranks * 20 and num_topk == 8 and num_shared_experts == 1 and
            hidden == 5120 and intermediate_hidden == 1536;
        DJ_HOST_ASSERT((num_ranks == 8 and (m2_projected or regular)) or (num_ranks == 1 and regular),
                       "W2A8 requires projected M2 EP8 or regular W2 EP8/EP1 with 20 local experts");
    }
    DJ_HOST_ASSERT(linear1_fp4 or routed_w8a8 or routed_w2a8 or routed_w4a8,
                   "Unsupported MegaMoE mma_type: {}", mma_type);
    if (m2_projected)
        DJ_HOST_ASSERT((routed_w8a8 or routed_w2a8 or (routed_w4a8 and num_ranks == 8)) and
                       not shared_w8a8 and num_shared_experts == 1 and hidden == 1536 and
                       intermediate_hidden == 1536 and num_topk == 12 and num_experts == 512);
    return layout::Workspace{{num_ranks, num_experts, num_shared_experts, num_max_tokens_per_rank,
                              num_topk, hidden, intermediate_hidden, linear1_fp4, linear2_fp4, shared_w8a8 and linear1_fp4 and num_shared_experts > 0, routed_w8a8, m2_projected, w2_lut, model_hidden}};
}

// The root tensor retains the communication window and peer offsets; data views borrow its memory
struct SymmBuffer {
    torch::Tensor buffer;
    torch::Tensor buffer_offsets;
    std::vector<int64_t> buffer_ptrs;

    // Single-rank measurement uses the real dispatch, expert and return
    // paths with one local address. It has no remote peers or HCCL lease.
    explicit SymmBuffer(int64_t num_bytes) {
        DJ_HOST_ASSERT(num_bytes > 0);
        int32_t device_idx;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        const auto opts = torch::TensorOptions().device(device);
        buffer = torch::zeros({num_bytes}, opts.dtype(torch::kInt8));
        buffer_offsets = torch::zeros({4}, opts.dtype(torch::kInt64));
        buffer_ptrs = {reinterpret_cast<int64_t>(buffer.data_ptr())};
    }

    SymmBuffer(uint32_t rank_idx, uint32_t num_ranks, const std::string& hccl_group_name, int64_t num_bytes) {
        DJ_HOST_ASSERT(num_bytes > 0 and num_ranks > 0 and rank_idx < num_ranks);
        bind(HCCLSymmetricBuffer::acquire(hccl_group_name, rank_idx, num_ranks, num_bytes), rank_idx, num_bytes);
    }

    explicit SymmBuffer(const std::shared_ptr<Ep8IpcWindow>& window) {
        DJ_HOST_ASSERT(window and !window->in_use and
                       std::all_of(window->peer_ptrs.begin(), window->peer_ptrs.end(), [](auto ptr) { return ptr != 0; }));
        bind(window, window->rank, window->bytes);
        window->in_use = true;
    }

    template <typename Window>
    void bind(const std::shared_ptr<Window>& allocation, uint32_t rank_idx, int64_t num_bytes) {
        int32_t device_idx;
        DJ_ACL_CHECK(aclrtGetDevice(&device_idx));
        const c10::Device device(c10::DeviceType::PrivateUse1, device_idx);
        buffer_ptrs.assign(allocation->peer_ptrs.begin(), allocation->peer_ptrs.end());
        buffer_offsets = torch::tensor(buffer_ptrs, torch::TensorOptions().dtype(torch::kInt64)).sub_(buffer_ptrs[rank_idx]).to(device);
        buffer = torch::from_blob(allocation->buffer, {num_bytes}, [allocation, device, offsets = buffer_offsets](void*) {
            // Wait for device work before the last owner returns the lease to the pool
            const c10::DeviceGuard guard(device);
            DJ_ACL_CHECK(aclrtSynchronizeDevice());
            if constexpr (std::is_same_v<Window, Ep8IpcWindow>)
                allocation->in_use = false;
        }, torch::TensorOptions().dtype(torch::kInt8).device(device));
    }

    layout::Workspace get_workspace(layout::Config config) {
        const layout::Workspace workspace{config, num_max_progress_blocks};
        DJ_HOST_ASSERT(workspace.num_max_progress_blocks >= config.get_num_max_progress_blocks(),
                       "The view requires more progress blocks than its base reserves");
        DJ_HOST_ASSERT(buffer.nbytes() >= workspace.num_aligned_bytes);
        num_max_progress_blocks = workspace.num_max_progress_blocks;
        return workspace;
    }

private:
    uint32_t num_max_progress_blocks = 0;
};

static torch::Tensor slice_buffer(const torch::Tensor& buffer, uint64_t offset,
                                  torch::IntArrayRef shape, torch::ScalarType dtype) {
    const auto num_bytes = c10::multiply_integers(shape) * c10::elementSize(dtype);
    DJ_HOST_ASSERT(offset <= buffer.nbytes() and num_bytes <= buffer.nbytes() - offset);
    return torch::from_blob(static_cast<uint8_t*>(buffer.data_ptr()) + offset, shape, buffer.options().dtype(dtype));
}

static auto get_symm_buffer_size_for_mega_moe(
    uint32_t num_ranks, uint32_t num_experts, uint32_t num_max_tokens_per_rank, uint32_t num_topk,
    uint32_t hidden, uint32_t intermediate_hidden, const std::string& mma_type,
    const std::string& activation, uint32_t num_shared_experts = 0, bool shared_w8a8 = false, bool m2_projected = false,
    uint32_t model_hidden = 3072) {
    DJ_HOST_ASSERT(activation == "swiglu" or activation == "situglu");
    const auto workspace = get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                         hidden, intermediate_hidden, num_shared_experts, mma_type, shared_w8a8, m2_projected, model_hidden);
    auto slice_input_buffers = [config = workspace.config](SymmBuffer& handle) {
        const auto workspace = handle.get_workspace(config);
        const auto& buffer = handle.buffer;
        DJ_HOST_ASSERT(buffer.dim() == 1 and buffer.scalar_type() == torch::kInt8 and buffer.is_contiguous());
        const int64_t num_tokens = config.num_max_tokens_per_rank;
        const int64_t hidden = config.hidden, intermediate_hidden = config.intermediate_hidden;
        const int64_t num_ring_tokens = config.num_ring_rows;
        const int64_t shared_intermediate_hidden = config.shared_intermediate_hidden;
        auto slice_acts = [&](uint64_t offset, int64_t rows, int64_t cols, bool packed) {
            return slice_buffer(buffer, offset, {rows, cols / (packed ? 2 : 1)},
                                packed ? torch::kInt8 : torch::kFloat8_e4m3fn);
        };
        auto x = slice_acts(workspace.input.acts.data.offset, num_tokens, hidden, config.linear1_fp4);
        auto x_sf = slice_buffer(buffer, workspace.input.acts.sf.offset, {num_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto topk_idx = slice_buffer(buffer, workspace.input.topk_idx.offset, {num_tokens, config.num_topk}, torch::kInt64);
        auto topk_weights = slice_buffer(buffer, workspace.input.topk_weights.offset, {num_tokens, config.num_topk}, torch::kFloat32);

        const bool separate_input = config.shared_w8a8 or config.m2_projected;
        auto shared_x = separate_input ? slice_acts(workspace.shared_l1_acts.data.offset, num_tokens, config.shared_hidden, false) : x;
        auto shared_l1_acts_sf = separate_input ?
            slice_buffer(buffer, workspace.shared_l1_acts.sf.offset, {num_tokens, config.shared_hidden / MX_SF_DIVISOR}, torch::kInt16) :
            (config.num_shared_experts > 0 ? x_sf : torch::Tensor());
        auto shared_l2_acts = config.num_shared_experts > 0 ? slice_acts(
            workspace.shared_l2_acts.data.offset, num_tokens, shared_intermediate_hidden, config.shared_l2_fp4()) : torch::Tensor();
        // Linear2 SFs are physical storage: [M-block, K-pair, M] with fixed BLOCK_M
        auto shared_l2_acts_sf = config.num_shared_experts > 0 ? slice_buffer(buffer, workspace.shared_l2_acts.sf.offset,
            {config.num_padded_shared_rows * (shared_intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16) : torch::Tensor();
        auto l1_acts = slice_acts(workspace.routed.l1_acts.data.offset, num_ring_tokens, hidden, config.linear1_fp4);
        auto l1_acts_sf = slice_buffer(buffer, workspace.routed.l1_acts.sf.offset, {num_ring_tokens, config.num_input_sf_pairs}, torch::kInt16);
        auto l2_acts = slice_acts(workspace.routed.l2_acts.data.offset, num_ring_tokens, intermediate_hidden, config.linear2_fp4);
        auto l2_acts_sf = slice_buffer(buffer, workspace.routed.l2_acts.sf.offset,
            {num_ring_tokens * (intermediate_hidden / MX_SF_DIVISOR)}, torch::kInt16);
        auto expert_recv_count = slice_buffer(buffer, workspace.expert_recv_stats.offset,
            {config.num_ranks, config.num_experts / config.num_ranks}, torch::kInt32);
        return std::make_tuple(x, x_sf, topk_idx, topk_weights,
                               shared_x, shared_l1_acts_sf, shared_l2_acts, shared_l2_acts_sf,
                               l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, expert_recv_count);
    };
    return std::make_tuple(workspace.num_aligned_bytes, std::function(slice_input_buffers));
}

static layout::LinearWeights check_weights(const std::tuple<torch::Tensor, torch::Tensor>& weights_tuple, uint32_t num_n_blocks,
                                           uint32_t num_k, uint32_t num_experts_per_rank, bool packed_fp4, bool packed_w2 = false,
                                           uint32_t tile_variant = 0) {
    const auto& [weights, weights_sf] = weights_tuple;
    const bool is_shared = num_experts_per_rank == 0;
    const auto dtype = packed_w2 ? torch::kUInt8 : (packed_fp4 ? torch::kInt8 : torch::kFloat8_e4m3fn);
    DJ_HOST_ASSERT(weights.scalar_type() == dtype and weights.is_contiguous());
    DJ_HOST_ASSERT(weights_sf.scalar_type() == torch::kInt16 and weights_sf.is_contiguous());
    DJ_HOST_ASSERT(weights.device().type() == c10::DeviceType::PrivateUse1 and
                   weights_sf.device().type() == c10::DeviceType::PrivateUse1);
    // Shared weights omit the expert dimension.
    const int64_t weight_shape[]{num_experts_per_rank, num_n_blocks, layout::BLOCK_N, num_k / (packed_w2 ? 4 : (packed_fp4 ? 2 : 1))};
    const int64_t sf_shape[]{num_experts_per_rank, num_n_blocks, num_k / MX_SF_DIVISOR, layout::BLOCK_N};
    if (tile_variant == kSixLaneW4Variant) {
        DJ_HOST_ASSERT(packed_fp4 and not packed_w2 and not is_shared and num_k % 64 == 0);
        const int64_t native_shape[]{num_experts_per_rank, num_n_blocks, num_k / 64, layout::BLOCK_N, 32};
        DJ_HOST_ASSERT(weights.sizes() == torch::IntArrayRef(native_shape, 5),
                       "Native W4 requires both routed weights packed with w2_variant='six'");
    } else if (tile_variant != 0) {
        DJ_HOST_ASSERT(packed_w2 and !is_shared and num_k % 256 == 0);
        // Keep distinct layout tags for the four 16 KiB tile encodings.
        const bool zip_bits = tile_variant >= kFirstZipBitsW2Variant and tile_variant <= kLastZipBitsW2Variant;
        const int64_t rows = zip_bits ? 512 :
                             tile_variant == kZipNativeW2Variant ? 256 : tile_variant >= 41 ? 128 : 64;
        const int64_t tile_shape[]{num_experts_per_rank, num_n_blocks, num_k / 256, rows, 16384 / rows};
        DJ_HOST_ASSERT(weights.sizes() == torch::IntArrayRef(tile_shape, 5));
    } else {
        DJ_HOST_ASSERT(weights.sizes() == torch::IntArrayRef(weight_shape + is_shared, 4 - is_shared));
    }
    DJ_HOST_ASSERT(weights_sf.sizes() == torch::IntArrayRef(sf_shape + is_shared, 4 - is_shared));
    return {static_cast<const uint8_t*>(weights.data_ptr()), static_cast<const int16_t*>(weights_sf.data_ptr())};
}

static std::optional<torch::Tensor> fp8_fp4_mega_moe(
    const torch::Tensor& y,
    const std::tuple<torch::Tensor, torch::Tensor>& l1_weights_tuple,
    const std::tuple<torch::Tensor, torch::Tensor>& l2_weights_tuple,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l1_weights_tuple_opt,
    const std::optional<std::tuple<torch::Tensor, torch::Tensor>>& shared_l2_weights_tuple_opt,
    const std::optional<torch::Tensor>& cumulative_local_expert_recv_stats,
    SymmBuffer& handle,
    const std::vector<int64_t>& sym_buffer_ptrs, const int& rank_idx,
    const int& num_max_tokens_per_rank,
    const int& num_experts, const int& num_topk,
    const int& hidden, const int& intermediate_hidden, const int& num_shared_experts,
    const std::tuple<int, int, int>& recipe,
    const std::string& activation,
    const std::optional<float>& activation_clamp_opt,
    const bool& fast_math,
    const std::optional<torch::Tensor>& rms_weight,
    const std::optional<float>& rms_eps,
    const std::optional<bool>& low_latency,
    const std::string& mma_type, bool shared_w8a8, float gate_beta, float up_beta, bool m2_projected, bool w2_return_burst, uint32_t w2_variant,
    uint32_t model_hidden
) {
    // Config checks
    const auto [rm, rn, rk] = recipe;
    DJ_HOST_ASSERT(rm == 1 and rn == 1 and rk == 32);
    const bool situglu = activation == "situglu";
    DJ_HOST_ASSERT((activation == "swiglu" or situglu) and fast_math);
    if (situglu) {
        DJ_HOST_ASSERT(std::isfinite(gate_beta) and gate_beta > 0 and std::isfinite(up_beta) and up_beta > 0);
        DJ_HOST_ASSERT(not activation_clamp_opt.has_value(), "SiTUGLU uses its two beta parameters");
    }
    DJ_HOST_ASSERT(num_max_tokens_per_rank > 0 and num_experts > 0 and num_topk > 0);
    DJ_HOST_ASSERT(hidden > 0 and intermediate_hidden > 0 and num_shared_experts >= 0);
    const auto num_ranks = static_cast<uint32_t>(sym_buffer_ptrs.size());
    // Use the registered layout dimensions, then validate tensors against them
    const auto workspace = handle.get_workspace(get_workspace(num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
                                                              hidden, intermediate_hidden, num_shared_experts, mma_type, shared_w8a8, m2_projected, model_hidden).config);
    const auto& sym_buffer = handle.buffer;
    DJ_HOST_ASSERT(y.dim() == 2 and y.size(0) <= num_max_tokens_per_rank and y.size(1) == hidden);
    DJ_HOST_ASSERT(shared_l1_weights_tuple_opt.has_value() == (num_shared_experts > 0) and
                   shared_l2_weights_tuple_opt.has_value() == (num_shared_experts > 0));
    const auto num_tokens = static_cast<uint32_t>(y.size(0));
    DJ_HOST_ASSERT(runtime->get_num_sms() == kNumAICores);

    // Registered allocations must remain valid until completion
    DJ_HOST_ASSERT(rank_idx >= 0 and rank_idx < num_ranks);
    DJ_HOST_ASSERT(sym_buffer.dim() == 1 and sym_buffer.scalar_type() == torch::kInt8 and sym_buffer.is_contiguous());
    DJ_HOST_ASSERT(sym_buffer.nbytes() >= workspace.num_aligned_bytes);
    DJ_HOST_ASSERT(sym_buffer.device() == y.device());
    DJ_HOST_ASSERT(sym_buffer_ptrs == handle.buffer_ptrs and
                   sym_buffer_ptrs[rank_idx] == reinterpret_cast<int64_t>(sym_buffer.data_ptr()));
    DJ_HOST_ASSERT((y.scalar_type() == torch::kBFloat16 or y.scalar_type() == torch::kFloat32) and y.is_contiguous());
    DJ_HOST_ASSERT(y.device().type() == c10::DeviceType::PrivateUse1);

    if (rms_weight.has_value()) {
        DJ_HOST_ASSERT(rms_weight->dim() == 1 and rms_weight->size(0) == hidden);
        DJ_HOST_ASSERT(rms_weight->scalar_type() == y.scalar_type() and rms_weight->is_contiguous());
        DJ_HOST_ASSERT(rms_weight->device() == y.device());
        DJ_HOST_ASSERT(rms_eps.has_value() and std::isfinite(rms_eps.value()) and rms_eps.value() > 0);
    }

    // Check stats counter
    const uint32_t num_experts_per_rank = num_experts / num_ranks;
    if (cumulative_local_expert_recv_stats.has_value()) {
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->scalar_type() == torch::kInt32);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->numel() == num_experts_per_rank);
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->is_contiguous());
        DJ_HOST_ASSERT(cumulative_local_expert_recv_stats->device() == y.device());
    }

    const bool w2 = workspace.config.w2_lut != 0;
    const bool m2_w4 = m2_projected and not (workspace.config.routed_w8a8 or w2);
    const bool six = w2_variant == kSixLaneW4Variant;
    if (six) {
        DJ_HOST_ASSERT((mma_type == "fp8xfp4" or mma_type == "fp8xfp4+fp8xfp4") and
                       not m2_projected and not shared_w8a8 and not situglu and
                       (num_ranks == 1 or num_ranks == 8) and num_experts_per_rank == 20 and
                       num_shared_experts == 1 and hidden == 5120 and intermediate_hidden == 1536 and
                       num_topk == 8 and num_tokens <= 8,
                       "six requires regular W4A8 EP1/EP8 SwiGLU, H=5120, I=1536, Top-8 and M<=8 on every rank");
    }
    // IDs 45..50 share zip4 weights. IDs 51..54 interleave K32 halves
    // with two distinct bit encodings. Unique active Top-8 IDs bound each
    // expert to 64 rows across the rank group. Only the LUT decoders
    // can also use signed INT2 with the regular workspace.
    const bool zip_lut = w2_variant >= 49 and w2_variant <= kLastZipBitsW2Variant;
    const bool zip_decode = (w2_variant >= 45 and w2_variant <= 48) or zip_lut;
    if (zip_decode) {
        DJ_HOST_ASSERT(not m2_projected and
                       ((num_ranks == 1 and num_tokens <= 64) or (num_ranks == 8 and num_tokens <= 8)),
                       "W2 zip decode requires regular EP1 M<=64 or EP8 M<=8 on every rank");
    }
    DJ_HOST_ASSERT(not w2_return_burst or w2);
    DJ_HOST_ASSERT(w2_variant == 0 or six or (w2 and (w2_variant <= 43 or zip_decode) and !w2_return_burst));
    DJ_HOST_ASSERT(six or zip_lut or w2_variant < 28 or workspace.config.w2_lut == layout::kMxFp2Lut,
                   "hybrid, hybrid8, mask3, balance, mul and front variants require MXFP2 weights");
    DJ_HOST_ASSERT(w2_variant < 41 or !m2_projected, "zip decoding requires a regular workspace");
    const bool regular_mul = w2 and not m2_projected and (w2_variant == 32 or w2_variant == 33 or w2_variant >= 41);
    DJ_HOST_ASSERT(w2_variant < 32 or w2_variant > 35 or regular_mul or (model_hidden == 5120 and num_tokens <= 64),
                   "Projected mul decoding requires H=5120 and M<=64");
    DJ_HOST_ASSERT(w2_variant < 34 or w2_variant > 35 or (num_tokens >= 5 and num_tokens <= 8),
                   "balanced mul decoding requires M=5..8");
    DJ_HOST_ASSERT(w2_variant < 36 or w2_variant > 40 or (model_hidden == 5120 and num_tokens <= 8),
                   "front scheduling requires H=5120 and M<=8");
    DJ_HOST_ASSERT((w2_variant != 38 and w2_variant != 39) or num_tokens <= 2, "push8 and direct8 require M<=2");
    DJ_HOST_ASSERT(w2_variant != 31 or (model_hidden == 5120 and num_tokens <= 8),
                   "balance requires H=5120 and M<=8");
    if (w2 and not m2_projected) {
        DJ_HOST_ASSERT((w2_variant == 27 or regular_mul) and not situglu,
                       "Regular W2 requires paired, mul4, twice4 or zip decoding and SwiGLU");
        DJ_HOST_ASSERT(workspace.config.w2_lut != layout::kInt2Lut or zip_lut,
                       "Regular INT2 requires ziplut, ziplut6, zipnative, zipbits, zipahead or zipa8");
    }
    if (w2 or m2_w4 or six) {
        DJ_HOST_ASSERT(low_latency.value_or(false) and num_tokens <= layout::kNumFastSrcSlotsPerExpert,
                       "Packed decode variants require explicit low_latency=True on every rank");
        DJ_HOST_ASSERT(y.scalar_type() == torch::kBFloat16 and not rms_weight.has_value());
        const auto same_device = [&](const auto& pair) {
            return std::get<0>(pair).device() == y.device() and std::get<1>(pair).device() == y.device();
        };
        DJ_HOST_ASSERT(same_device(l1_weights_tuple) and same_device(l2_weights_tuple) and
                       same_device(*shared_l1_weights_tuple_opt) and same_device(*shared_l2_weights_tuple_opt));
    }
    // Check transformed weights and scales
    const uint32_t tile_variant = ((w2_variant >= 32 and w2_variant <= 35) or w2_variant >= 41) ? w2_variant : 0;
    const auto l1 = check_weights(l1_weights_tuple, intermediate_hidden / (layout::BLOCK_N / 2), hidden, num_experts_per_rank, not (workspace.config.routed_w8a8 or w2), w2, tile_variant);
    const auto l2 = check_weights(l2_weights_tuple, hidden / layout::BLOCK_N, intermediate_hidden, num_experts_per_rank, not (workspace.config.routed_w8a8 or w2), w2, tile_variant);
    layout::LinearWeights shared_l1{}, shared_l2{};
    if (num_shared_experts > 0) {
        shared_l1 = check_weights(shared_l1_weights_tuple_opt.value(),
                                  workspace.config.shared_intermediate_hidden / (layout::BLOCK_N / 2), workspace.config.shared_hidden, 0, workspace.config.shared_l1_fp4());
        shared_l2 = check_weights(shared_l2_weights_tuple_opt.value(),
                                  workspace.config.get_num_shared_linear2_n_blocks(), workspace.config.shared_intermediate_hidden, 0, workspace.config.shared_l1_fp4());
    }
    // NOTES: All weights/SFs must be on the current device, like y and sym_buffer
    const auto activation_clamp = activation_clamp_opt.value_or(std::numeric_limits<float>::infinity());
    DJ_HOST_ASSERT(activation_clamp >= 0);
    launch_mega_moe({
        .workspace = workspace,
        .sym_buffer = {sym_buffer_ptrs[rank_idx], static_cast<uint32_t>(rank_idx), handle.buffer_offsets.data_ptr<int64_t>()},
        .y = y,
        .cumulative_local_expert_recv_stats = cumulative_local_expert_recv_stats.has_value() ?
            cumulative_local_expert_recv_stats->data_ptr<int32_t>() : nullptr,
        .weights = {l1, l2, shared_l1, shared_l2},
        .num_tokens = num_tokens,
        .activation_clamp = static_cast<float>(c10::BFloat16(activation_clamp)),
        .situglu = situglu, .gate_beta = gate_beta, .up_beta = up_beta,
        .rms_weight = rms_weight.has_value() ? rms_weight->data_ptr() : nullptr,
        .rms_eps = rms_eps.value_or(0.0f),
        .low_latency = low_latency,
        .w2_return_burst = w2_return_burst,
        .w2_variant = w2_variant,
    });
    if (m2_projected) {
        const auto shared_offset = workspace.combine_input.offset +
            workspace.config.get_combine_m_idx(num_topk, 0) * hidden * sizeof(uint16_t);
        // Keep the symmetric allocation alive while the caller consumes this view.
        return sym_buffer.narrow(0, shared_offset, static_cast<int64_t>(num_tokens) * workspace.config.shared_hidden * sizeof(uint16_t))
            .view(torch::kBFloat16).reshape({num_tokens, workspace.config.shared_hidden});
    }
    return std::nullopt;
}

// The projected tensor is fresh storage owned by this invocation.
static void m2_shared_sum_(const torch::Tensor& projected, const torch::Tensor& shared, const torch::Tensor& gate) {
    DJ_HOST_ASSERT(projected.device().type() == c10::DeviceType::PrivateUse1 and shared.device() == projected.device() and
                   gate.device() == projected.device());
    DJ_HOST_ASSERT(projected.dim() == 2 and (projected.size(1) == 3072 or projected.size(1) == 5120) and
                   projected.scalar_type() == at::kBFloat16 and
                   shared.sizes() == projected.sizes() and shared.scalar_type() == at::kBFloat16 and
                   projected.is_contiguous() and shared.is_contiguous());
    DJ_HOST_ASSERT(gate.dim() == 1 and gate.size(0) == projected.size(0) and
                   (gate.scalar_type() == at::kFloat or gate.scalar_type() == at::kBFloat16));
    const uint32_t width = projected.size(1);
    DJ_HOST_ASSERT(projected.size(0) <= UINT32_MAX / width);
    const uint32_t rows = projected.size(0);
    if (rows == 0)
        return;
    const c10::DeviceGuard guard(projected.device());
    const auto code = std::format(R"(
#include <deep_gemm/m2_shared_sum.hpp>
namespace deep_gemm::mega_moe {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&m2_shared_sum<{}, {}>);
}}
}}
)", gate.scalar_type() == at::kFloat ? "float" : "bfloat16_t", width);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("m2_shared_sum", code);
        return;
    }
    const auto kernel = jit->compile("m2_shared_sum", code);
    const uint32_t cores = std::min(rows * (width / 256), 2 * static_cast<uint32_t>(runtime->get_num_sms()));
    jit->launch(kernel, {.num_blocks = static_cast<int>(cores)}, projected.data_ptr(), shared.data_ptr(),
                gate.data_ptr(), static_cast<uint64_t>(gate.stride(0)), rows, cores);
}

static bool has_plain_storage(const torch::Tensor& tensor) {
    try {
        const auto format = at_npu::native::get_npu_format(tensor);
        return format == ACL_FORMAT_ND or format == ACL_FORMAT_NCHW;
    } catch (const c10::Error&) {
        // External storage such as from_blob can lack torch_npu format metadata.
        return false;
    }
}

// Return an empty optional for weights or devices that need the framework matmul.
static std::optional<torch::Tensor> m2_project_and_add_shared(const torch::Tensor& routed, const torch::Tensor& weight,
                                                             const torch::Tensor& shared, const torch::Tensor& gate, bool short_up) {
    const auto rows = routed.size(0);
    const bool prefill = rows >= 4096 and rows <= 32768;
    DJ_HOST_ASSERT(weight.dim() == 2 and (weight.size(0) == 3072 or weight.size(0) == 5120) and weight.size(1) == 1536);
    const uint32_t width = weight.size(0);
    DJ_HOST_ASSERT(routed.dim() == 2 and routed.size(1) == 1536 and rows > 0 and
                   (rows <= 64 or (rows > 128 and rows <= 1024) or prefill or (width == 5120 and rows < 4096)));
    DJ_HOST_ASSERT(shared.dim() == 2 and shared.size(0) == rows and shared.size(1) == width);
    DJ_HOST_ASSERT(gate.dim() == 1 and gate.size(0) == rows and
                   (gate.scalar_type() == at::kFloat or gate.scalar_type() == at::kBFloat16));
    DJ_HOST_ASSERT(routed.scalar_type() == at::kBFloat16 and weight.scalar_type() == at::kBFloat16 and shared.scalar_type() == at::kBFloat16);
    DJ_HOST_ASSERT(routed.device().type() == c10::DeviceType::PrivateUse1 and weight.device() == routed.device() and
                   shared.device() == routed.device() and gate.device() == routed.device());
    const c10::DeviceGuard guard(routed.device());
    if (runtime->get_num_sms() != 32 or not routed.is_contiguous() or not weight.is_contiguous() or not shared.is_contiguous())
        return std::nullopt;
    // The main kernel writes routed and shared in ND order. Its symmetric
    // shared view is backed by from_blob and has no torch_npu format metadata.
    if (not has_plain_storage(weight) or not has_plain_storage(gate))
        return std::nullopt;

    const auto result = torch::empty_like(shared);
    if (rows > 64) {
        // Use full N tiles so the shared epilogue never reads a partial strip.
        const auto tile = prefill ? "256, 256, 256, 128, 128, 128" :
                          width == 3072 and rows >= 768 ? "128, 384, 256, 128, 128, 128" : "128, 256, 256, 128, 128, 128";
        const auto code = std::format(R"(
#include <deep_gemm/m2_prefill_output.hpp>
namespace deep_gemm {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&bf16_gemm_impl<Major::K, Major::K, 0, {}, 1536,
        {}, 2, 2, 2, 32,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, false, GemmType::Normal, bfloat16_t,
        mega_moe::{}{}, 16>);
}}
}}
)", width, tile, gate.scalar_type() == at::kFloat ? "SharedGateFP32" : "SharedGateBF16", width == 5120 ? "_5120" : "");
        if (runtime->get_dry_run()) {
            jit->compile_without_load("m2_prefill_output", code);
            return result;
        }
        const auto kernel = jit->compile("m2_prefill_output", code);
        const auto ptr = [](const torch::Tensor& x) { return reinterpret_cast<uintptr_t>(x.data_ptr()); };
        // Use the existing epilogue ABI for the per-row gate and the shared matrix.
        epilogue::Args args{};
        args.sfd = ptr(gate);
        args.sfd_stride = gate.stride(0);
        args.bias = ptr(shared);
        jit->launch(kernel, {.num_blocks = 32}, gm_ptr<uint8_t>{1536, ptr(routed)}, gm_ptr<uint8_t>{1536, ptr(weight)},
                    gm_ptr<uint8_t>{width, ptr(result)}, static_cast<uint32_t>(rows), width, 1536u,
                    static_cast<int32_t*>(nullptr), 1u, args);
        return result;
    }
    const auto code = std::format(R"(
#include <deep_gemm/m2_project_output.hpp>
namespace deep_gemm::mega_moe {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&m2_project_output<{}, {}, {}>);
}}
}}
)", gate.scalar_type() == at::kFloat ? "float" : "bfloat16_t", width, width == 5120 and (rows == 2 or (short_up and rows >= 3 and rows <= 8)));
    if (runtime->get_dry_run()) {
        jit->compile_without_load("m2_project_output", code);
        return result;
    }
    auto kernel = jit->compile("m2_project_output", code);
    jit->launch(kernel, {.num_blocks = 32}, routed.data_ptr(), weight.data_ptr(), shared.data_ptr(), gate.data_ptr(),
                result.data_ptr(), static_cast<uint64_t>(gate.stride(0)), static_cast<uint32_t>(rows));
    return result;
}

static void regular_prepare_into(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& gates,
                                 const torch::Tensor& dst_x, const torch::Tensor& dst_sf,
                                 const torch::Tensor& dst_ids, const torch::Tensor& dst_gates, bool hadamard64) {
    constexpr uint32_t width = 5120, topk = 8;
    DJ_HOST_ASSERT(x.dim() == 2 and x.size(0) >= 1 and x.size(0) <= 64 and
                   x.device().type() == c10::DeviceType::PrivateUse1);
    const uint32_t rows = x.size(0);
    const c10::DeviceGuard guard(x.device());
    const auto ptr = [](const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()); };
    const auto check = [&](const torch::Tensor& t, at::ScalarType dtype, int64_t cols) {
        DJ_HOST_ASSERT(t.device() == x.device() and t.scalar_type() == dtype and t.is_contiguous() and
                       t.dim() == 2 and t.size(0) == rows and t.size(1) == cols);
    };
    check(x, at::kBFloat16, width);
    check(ids, at::kLong, topk);
    check(gates, at::kFloat, topk);
    check(dst_x, at::kFloat8_e4m3fn, width);
    check(dst_sf, at::kShort, width / 64);
    check(dst_ids, at::kLong, topk);
    check(dst_gates, at::kFloat, topk);
    DJ_HOST_ASSERT(has_plain_storage(x) and has_plain_storage(ids) and has_plain_storage(gates));
    DJ_HOST_ASSERT((ptr(x) | ptr(dst_x) | ptr(dst_sf) | ptr(dst_ids) | ptr(dst_gates)) % 32 == 0);
    // The four destinations are disjoint views of one symmetric allocation.
    // Test actual byte ranges so sharing that storage remains valid.
    const std::array<const torch::Tensor*, 7> tensors{&x, &ids, &gates, &dst_x, &dst_sf, &dst_ids, &dst_gates};
    for (size_t i = 3; i < tensors.size(); ++i) {
        const auto& dst = *tensors[i];
        for (size_t j = 0; j < i; ++j) {
            const auto& other = *tensors[j];
            DJ_HOST_ASSERT(ptr(dst) + dst.nbytes() <= ptr(other) or ptr(other) + other.nbytes() <= ptr(dst));
        }
    }
    const auto code = std::format(R"(
#include <deep_gemm/regular_prepare.hpp>
namespace deep_gemm::mega_moe {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&regular_prepare<{}, {}, {}>);
}}
}}
)", width, topk, hadamard64);
    const deep_jit::Ascend::CompilerOptions options{.extra_bisheng_flags = {"-mllvm", "-cce-vf-stack-size=1024"}};
    if (runtime->get_dry_run()) {
        jit->compile_without_load("regular_prepare", code, options);
        return;
    }
    const auto kernel = jit->compile("regular_prepare", code, options);
    const int aivs = std::min(64, static_cast<int>((rows * (width / 1024) + 1) / 2 + 1));
    jit->launch(kernel, {.num_blocks = aivs}, gm_ptr<uint8_t>{width, ptr(x)}, ids.data_ptr(), gates.data_ptr(),
                ptr(dst_x), ptr(dst_sf), dst_ids.data_ptr(), dst_gates.data_ptr(), rows);
}

static void m2_prepare_inputs(const torch::Tensor& x, const torch::Tensor& down, const torch::Tensor& routed,
                              const torch::Tensor& routed_sf, const torch::Tensor& shared, const torch::Tensor& shared_sf,
                              const std::optional<torch::Tensor>& scratch,
                              const std::optional<std::array<torch::Tensor, 4>>& routes, bool decode) {
    DJ_HOST_ASSERT(x.dim() == 2 and (x.size(1) == 3072 or x.size(1) == 5120) and
                   x.device().type() == c10::DeviceType::PrivateUse1);
    const uint32_t width = x.size(1);
    const auto rows = x.size(0);
    const auto check = [&](const torch::Tensor& t, at::ScalarType dtype, int64_t m, int64_t n) {
        DJ_HOST_ASSERT(t.device() == x.device() and t.scalar_type() == dtype and t.is_contiguous() and
                       t.dim() == 2 and t.size(0) == m and t.size(1) == n);
    };
    check(x, at::kBFloat16, rows, width);
    check(down, at::kBFloat16, width, 1536);
    check(routed, at::kFloat8_e4m3fn, rows, 1536);
    check(routed_sf, at::kShort, rows, 24);
    check(shared, at::kFloat8_e4m3fn, rows, width);
    check(shared_sf, at::kShort, rows, width / 64);
    if (scratch) check(*scratch, at::kBFloat16, rows, 1536);
    if (rows == 0) return;
    const c10::DeviceGuard guard(x.device());
    const auto projected = scratch ? *scratch : torch::empty({rows, 1536}, x.options());
    const auto cores = runtime->get_num_sms();
    const auto ptr = [](const torch::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()); };
    std::array<uintptr_t, 6> route_args{};
    std::string route_task;
    if (routes) {
        const auto& [ids, gates, dst_ids, dst_weights] = *routes;
        check(dst_ids, at::kLong, rows, 12);
        check(dst_weights, at::kFloat, rows, 12);
        DJ_HOST_ASSERT(ids.device() == x.device() and ids.sizes() == dst_ids.sizes() and
                       (ids.scalar_type() == at::kInt or ids.scalar_type() == at::kLong));
        DJ_HOST_ASSERT(gates.device() == x.device() and gates.dim() == 2 and gates.size(0) == rows and
                       gates.size(1) == 13 and (gates.scalar_type() == at::kBFloat16 or gates.scalar_type() == at::kFloat));
        const bool grouped = decode and cores == 32 and rows > 16 and rows <= 1024;
        if ((rows * 4 <= 2 * cores or grouped) and ids.stride(1) == 1 and gates.stride(1) == 1 and
            has_plain_storage(ids) and has_plain_storage(gates)) {
            route_task = std::format("m2_prepare::CopyRoutes<{}, {}{}>, ",
                                     ids.scalar_type() == at::kInt ? "int32_t" : "int64_t",
                                     gates.scalar_type() == at::kFloat ? "float" : "uint16_t",
                                     grouped ? ", true" : "");
            route_args = {ptr(ids), ptr(gates), ptr(dst_ids), ptr(dst_weights),
                          static_cast<uintptr_t>(ids.stride(0)), static_cast<uintptr_t>(gates.stride(0))};
        } else {
            dst_ids.copy_(ids);
            dst_weights.copy_(gates.narrow(1, 0, 12));
        }
    }
    const bool prefill = rows >= 4096;
    const bool medium = decode and rows >= 384 and (rows < 1024 or (rows == 1024 and not route_task.empty()));
    // For 897-1024 rows, four N tiles give each of the 32 Cube cores one down-projection tile.
    const auto tile = prefill ? "256, 256, 256, 128, 128, 128" :
                      medium and rows >= 768 ? "128, 384, 256, 128, 128, 128" :
                      medium ? "128, 256, 256, 128, 128, 128" : "128, 64, 512, 128, 64, 128";
    const auto prepare = (prefill or medium) ?
        std::format("PrepareGroupedInputs<{}, {}>", prefill ? 48 * 1024 : 12288, width) :
        std::format("PrepareInputs<{}, {}>", rows >= 32, width);
    const auto code = std::format(R"(
#include <deep_gemm/{}>
{}namespace deep_gemm {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&bf16_gemm_impl<Major::K, Major::MN, 0, 1536, {},
        {}, 2, 2, 2, {},
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
        false, GemmType::Normal, bfloat16_t, epilogue::operators::Identity, 16,
        true, false, false, {}m2_prepare::{}>);
}}
}}
)", (prefill or medium) ? "m2_prepare_prefill.hpp" : "m2_prepare.hpp",
        route_task.empty() ? "" : "#include <deep_gemm/m2_routes.hpp>\n",
        width, tile, cores, route_task, prepare);
    // Allow the vector quantizer's scalar spills without changing other JIT kernels.
    const deep_jit::Ascend::CompilerOptions options{.extra_bisheng_flags = {"-mllvm", "-cce-vf-stack-size=1024"}};
    if (runtime->get_dry_run()) {
        jit->compile_without_load("m2_prepare", code, options);
        return;
    }
    const std::array<uintptr_t, 4> outputs{ptr(shared), ptr(shared_sf), ptr(routed), ptr(routed_sf)};
    auto kernel = jit->compile("m2_prepare", code, options);
    const auto launch = [&](const auto&... tasks) {
        jit->launch(kernel, {.num_blocks = cores}, gm_ptr<uint8_t>{width, ptr(x)}, gm_ptr<uint8_t>{1536, ptr(down)},
                    gm_ptr<uint8_t>{1536, ptr(projected)}, static_cast<uint32_t>(rows), 1536u, width,
                    static_cast<int32_t*>(nullptr), 1u, epilogue::Args{}, tasks..., outputs);
    };
    if (route_task.empty())
        launch();
    else
        launch(route_args);
}

// Internal single-rank AIV0 benchmark. No expert routing or HCCL resources.
static void w2_aiv_probe(const torch::Tensor& input, const torch::Tensor& output,
                         uint32_t decoder, uint32_t stage) {
    constexpr uint32_t cores = 32, tile = 65536;
    DJ_HOST_ASSERT(decoder <= 19 and stage <= 24 and !(stage == 8 and decoder == 0));
    DJ_HOST_ASSERT(decoder < 12 or stage == 1 or stage == 4 or stage == 6);
    DJ_HOST_ASSERT(decoder != 11 or stage == 1 or stage == 4 or stage == 6 or stage == 10 or stage == 11);
    DJ_HOST_ASSERT(stage < 15 or (stage <= 18 ? (decoder > 0 and decoder < 8) : decoder == 0 or decoder == 9));
    const uint32_t packed = decoder == 0 ? tile / 2 : tile / 4;
    DJ_HOST_ASSERT(input.device().type() == c10::DeviceType::PrivateUse1 and input.device() == output.device());
    DJ_HOST_ASSERT(input.scalar_type() == torch::kUInt8 and output.scalar_type() == torch::kUInt8 and
                   input.is_contiguous() and output.is_contiguous() and not input.is_alias_of(output));
    DJ_HOST_ASSERT(input.dim() == 3 and input.size(0) == cores and input.size(2) == packed and
                   input.size(1) >= 6 and input.size(1) <= 1024 and input.size(1) % 6 == 0);
    DJ_HOST_ASSERT(output.dim() == 2 and output.size(0) == cores * (stage >= 12 and stage <= 14 ? 2 : 1) and output.size(1) == tile);
    DJ_HOST_ASSERT((reinterpret_cast<uintptr_t>(input.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr())) % 32 == 0);
    const c10::DeviceGuard guard(input.device());
    DJ_HOST_ASSERT(runtime->get_num_sms() == cores);
    const auto code = std::format(R"(
#include <deep_gemm/w2_aiv_probe.hpp>
namespace deep_gemm::mega_moe {{
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&w2_aiv_probe_impl<{}, {}>);
}}
}}
)", decoder, stage);
    const auto kernel = jit->compile("w2_aiv_probe", code);
    jit->launch(kernel, {.num_blocks = cores}, input.data_ptr(), output.data_ptr(), static_cast<uint32_t>(input.size(1)));
}

static void register_apis(py::module_& m) {
    m.def("_w2_aiv_probe", &w2_aiv_probe);
    m.def("_regular_prepare_into", &regular_prepare_into, py::arg("x"), py::arg("ids"), py::arg("gates"),
          py::arg("dst_x"), py::arg("dst_sf"), py::arg("dst_ids"), py::arg("dst_gates"),
          py::arg("hadamard64") = false);
    m.def("_m2_prepare_inputs", &m2_prepare_inputs, py::arg("x"), py::arg("down"), py::arg("routed"),
          py::arg("routed_sf"), py::arg("shared"), py::arg("shared_sf"), py::arg("scratch") = py::none(),
          py::arg("routes") = py::none(), py::arg("decode") = false);
    m.def("_m2_shared_sum_", &m2_shared_sum_);
    m.def("_m2_project_and_add_shared", &m2_project_and_add_shared, py::arg("routed"), py::arg("weight"),
          py::arg("shared"), py::arg("gate"), py::arg("short_up") = false);
    m.attr("_mega_moe_block_n") = layout::BLOCK_N;
    m.def("_probe_aiv_channels", &HCCLSymmetricBuffer::probe_channels,
          py::arg("group_name"), py::arg("rank"), py::arg("size"));
    py::class_<Ep8IpcWindow, std::shared_ptr<Ep8IpcWindow>>(m, "_Ep8IpcWindow")
        .def(py::init<uint32_t, int64_t, std::vector<int32_t>>())
        .def_static("pid", &Ep8IpcWindow::pid)
        .def("key", &Ep8IpcWindow::key)
        .def("map_peers", &Ep8IpcWindow::map_peers)
        .def("close_peers", &Ep8IpcWindow::close_peers)
        .def("close_local", &Ep8IpcWindow::close_local);
    py::class_<SymmBuffer>(m, "SymmBuffer")
        .def(py::init<const std::shared_ptr<Ep8IpcWindow>&>())
        .def(py::init<uint32_t, uint32_t, const std::string&, int64_t>(),
             py::arg("rank_idx"), py::arg("num_ranks"), py::arg("hccl_group_name"), py::arg("num_bytes"))
        .def_readonly("buffer", &SymmBuffer::buffer)
        .def_readonly("buffer_ptrs", &SymmBuffer::buffer_ptrs);
    m.def("_local_moe_buffer", [](int64_t bytes) { return std::make_unique<SymmBuffer>(bytes); });
    m.def("get_symm_buffer_size_for_mega_moe", &get_symm_buffer_size_for_mega_moe,
          py::arg("num_ranks"), py::arg("num_experts"), py::arg("num_max_tokens_per_rank"), py::arg("num_topk"),
          py::arg("hidden"), py::arg("intermediate_hidden"), py::arg("mma_type"), py::arg("activation"),
          py::arg("num_shared_experts") = 0, py::arg("shared_w8a8") = false, py::arg("m2_projected") = false,
          py::arg("model_hidden") = 3072);
    m.def("fp8_fp4_mega_moe", &fp8_fp4_mega_moe,
          py::arg("y"), py::arg("l1_weights_tuple"), py::arg("l2_weights_tuple"),
          py::arg("shared_l1_weights_tuple_opt"), py::arg("shared_l2_weights_tuple_opt"),
          py::arg("cumulative_local_expert_recv_stats"), py::arg("sym_buffer"),
          py::arg("sym_buffer_ptrs"), py::arg("rank_idx"), py::arg("num_max_tokens_per_rank"),
          py::arg("num_experts"), py::arg("num_topk"), py::arg("hidden"),
          py::arg("intermediate_hidden"), py::arg("num_shared_experts"), py::arg("recipe"),
          py::arg("activation"), py::arg("activation_clamp_opt"), py::arg("fast_math"),
          py::arg("rms_weight") = py::none(), py::arg("rms_eps") = py::none(), py::arg("low_latency") = py::none(),
          py::arg("mma_type") = "fp8xfp4", py::arg("shared_w8a8") = false,
          py::arg("gate_beta") = 10.0f, py::arg("up_beta") = 10.0f, py::arg("m2_projected") = false,
          py::arg("w2_return_burst") = false, py::arg("w2_variant") = 0, py::arg("model_hidden") = 3072);
}

} // namespace deep_gemm::mega_moe
