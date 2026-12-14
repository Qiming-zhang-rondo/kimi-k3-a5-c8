#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>

#include <deep_gemm/common.hpp>
#include <deep_jit/backend/ascend/driver.hpp>
#include "urma.hpp"

#define DG_HCCL_CHECK(cmd) \
do { \
    const auto result = (cmd); \
    DJ_HOST_ASSERT(result == HCCL_SUCCESS, "{} failed: {} ({})", \
                   #cmd, static_cast<int>(result), HcclGetErrorString(result)); \
} while (0)

namespace deep_gemm {

// Leases one process-lifetime HCCL-registered segment and resolves every peer's UBMEM VA
class HCCLSymmetricBuffer {
public:
    void* buffer = nullptr;
    std::vector<uint64_t> peer_ptrs;
    std::unique_ptr<UrmaChannels> urma;

private:
    std::string group_name;
    HcclComm comm = nullptr;
    HcclMemHandle memory_handle = nullptr;
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint64_t num_bytes;
    bool leased = false;
    std::string memory_tag;

    struct Pool {
        std::mutex mutex;
        std::vector<HCCLSymmetricBuffer*> buffers;
    };

public:
    void init_urma(uint32_t num_jetties) {
        if (urma == nullptr)
            urma = std::make_unique<UrmaChannels>(comm, buffer, num_bytes, rank_idx, num_ranks, num_jetties, memory_tag);
    }

    static std::shared_ptr<HCCLSymmetricBuffer> acquire(
        const std::string& group_name,
        uint32_t rank_idx,
        uint32_t num_ranks,
        uint64_t num_bytes) {
        DJ_HOST_ASSERT(num_bytes > 0);
        DJ_HOST_ASSERT(num_ranks > 0 and rank_idx < num_ranks);

        HcclComm comm = lookup_comm(group_name, rank_idx, num_ranks);
        auto& pool = get_pool();
        std::lock_guard lock(pool.mutex);
        HCCLSymmetricBuffer* selected = nullptr;
        for (auto candidate : pool.buffers) {
            if (candidate->leased or candidate->group_name != group_name or candidate->comm != comm or
                candidate->rank_idx != rank_idx or candidate->num_ranks != num_ranks or
                candidate->num_bytes < num_bytes)
                continue;
            if (selected == nullptr or candidate->num_bytes < selected->num_bytes)
                selected = candidate;
        }
        if (selected == nullptr) {
            selected = new HCCLSymmetricBuffer(group_name, comm, rank_idx, num_ranks, num_bytes);
            pool.buffers.push_back(selected);
        } else {
            DJ_ACL_CHECK(aclrtMemset(selected->buffer, num_bytes, 0, num_bytes));
        }
        selected->leased = true;
        return std::shared_ptr<HCCLSymmetricBuffer>(selected, [](HCCLSymmetricBuffer* symmetric_buffer) {
            auto& pool = HCCLSymmetricBuffer::get_pool();
            std::lock_guard lock(pool.mutex);
            DJ_HOST_ASSERT(symmetric_buffer->leased);
            // Release URMA queues with the lease; keep HCCL registrations and peer mappings
            symmetric_buffer->urma.reset();
            symmetric_buffer->leased = false;
        });
    }

    // Diagnostic only. Run in a separate group/process from registered-buffer tests.
    static uint32_t probe_channels(const std::string& name, uint32_t rank, uint32_t size) {
        DJ_HOST_ASSERT(size > 1 and rank < size);
        auto comm = lookup_comm(name, rank, size);
        return acquire_channels(comm, rank, size, nullptr, "bare", 0).size();
    }

    HCCLSymmetricBuffer(const HCCLSymmetricBuffer&) = delete;
    HCCLSymmetricBuffer& operator=(const HCCLSymmetricBuffer&) = delete;

private:
    HCCLSymmetricBuffer(
        const std::string& group_name,
        HcclComm comm,
        uint32_t rank_idx,
        uint32_t num_ranks,
        uint64_t num_bytes):
        peer_ptrs(num_ranks, 0),
        group_name(group_name),
        comm(comm),
        rank_idx(rank_idx),
        num_ranks(num_ranks),
        num_bytes(num_bytes) {
        DJ_ACL_CHECK(aclrtMalloc(&buffer, num_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemset(buffer, num_bytes, 0, num_bytes));

        CommMem memory{};
        memory.type = COMM_MEM_TYPE_DEVICE;
        memory.addr = buffer;
        memory.size = num_bytes;

        // NOTES: Ranks must match process-wide registration order, including subgroup allocations
        static std::atomic<uint32_t> next_tag_idx = 0;
        memory_tag = "deep_gemm_mega_moe_" + std::to_string(next_tag_idx.fetch_add(1));
        if (trace())
            std::fprintf(stderr, "DG_HCCL rank=%u stage=register tag=%s bytes=%llu\n",
                         rank_idx, memory_tag.c_str(), static_cast<unsigned long long>(num_bytes));
        DG_HCCL_CHECK(HcclCommMemReg(comm, memory_tag.c_str(), &memory, &memory_handle));

        peer_ptrs[rank_idx] = reinterpret_cast<uint64_t>(buffer);
        if (num_ranks == 1)
            return;

        const auto channels = acquire_channels(comm, rank_idx, num_ranks, &memory_handle, memory_tag, num_bytes);
        for (uint32_t idx = 0; idx < channels.size(); ++idx) {
            const uint32_t peer = idx < rank_idx ? idx : idx + 1;
            uint32_t num_remote_memories = 0;
            CommMem* remote_memories = nullptr;
            char** memory_tags = nullptr;
            DG_HCCL_CHECK(HcclChannelGetRemoteMems(
                comm,
                channels[idx],
                &num_remote_memories,
                &remote_memories,
                &memory_tags));
            DJ_HOST_ASSERT(num_remote_memories > 0 and remote_memories != nullptr and memory_tags != nullptr);
            bool found = false;
            for (uint32_t memory_idx = 0; memory_idx < num_remote_memories; ++memory_idx) {
                if (memory_tags[memory_idx] == nullptr or memory_tag != memory_tags[memory_idx])
                    continue;
                DJ_HOST_ASSERT(remote_memories[memory_idx].size == num_bytes and
                               remote_memories[memory_idx].addr != nullptr,
                               "Invalid UBMEM region rank={} peer={} tag={} bytes={}",
                               rank_idx, peer, memory_tag, num_bytes);
                peer_ptrs[peer] =
                    reinterpret_cast<uint64_t>(remote_memories[memory_idx].addr);
                found = true;
                break;
            }
            DJ_HOST_ASSERT(found, "Missing UBMEM mapping rank={} peer={} tag={} count={}",
                           rank_idx, peer, memory_tag, num_remote_memories);
        }
        if (trace())
            std::fprintf(stderr, "DG_HCCL rank=%u stage=mapped tag=%s peers=%u\n",
                         rank_idx, memory_tag.c_str(), num_ranks - 1);
    }

    // HcclCommMemReg has no matching HCCL unregister API. Keep registered allocations alive
    // for the process lifetime and reuse them; freeing one leaves stale remote mappings
    static Pool& get_pool() {
        static auto* pool = new Pool;
        return *pool;
    }

    static bool trace() {
        const char* value = std::getenv("DG_HCCL_TRACE");
        return value and std::string_view(value) == "1";
    }

    static HcclComm lookup_comm(const std::string& name, uint32_t rank, uint32_t size) {
        HcclComm comm = nullptr;
        DG_HCCL_CHECK(HcclCommGetHandleWithName(name.c_str(), &comm));
        DJ_HOST_ASSERT(comm != nullptr);
        uint32_t actual_rank = 0, actual_size = 0;
        DG_HCCL_CHECK(HcclGetRankId(comm, &actual_rank));
        DG_HCCL_CHECK(HcclGetRankSize(comm, &actual_size));
        DJ_HOST_ASSERT(actual_rank == rank and actual_size == size,
                       "HCCL rank/size mismatch {}/{} expected {}/{}", actual_rank, actual_size, rank, size);
        return comm;
    }

    static std::vector<ChannelHandle> acquire_channels(
        HcclComm comm, uint32_t rank, uint32_t size, HcclMemHandle* memory,
        const std::string& tag, uint64_t bytes) {
        const char* value = std::getenv("DG_HCCL_DESC");
        const std::string_view mode = value ? value : "full";
        DJ_HOST_ASSERT(mode == "full" or mode == "legacy" or mode == "minimal",
                       "DG_HCCL_DESC must be full, legacy or minimal");
        // Layer IDs are topology-dependent. A local peer can belong to
        // several domains. Try its innermost domain first, as in CANN MoE.
        std::vector<std::vector<uint32_t>> candidates(size);
        if (mode != "minimal") {
            uint32_t* layers = nullptr;
            uint32_t count = 0;
            DG_HCCL_CHECK(HcclRankGraphGetLayers(comm, &layers, &count));
            DJ_HOST_ASSERT(layers and count > 0, "No UBMEM network layers");
            if (mode == "legacy" or count == 1) {
                const uint32_t index = mode == "legacy" ? 1 : 0;
                DJ_HOST_ASSERT(index < count, "Legacy mode requires network layer 1");
                for (auto& list : candidates)
                    list.push_back(layers[index]);
            } else {
                for (uint32_t i = 0; i < count; ++i) {
                    uint32_t* ranks = nullptr;
                    uint32_t n = 0;
                    DG_HCCL_CHECK(HcclRankGraphGetRanksByLayer(comm, layers[i], &ranks, &n));
                    DJ_HOST_ASSERT(ranks or !n);
                    for (uint32_t j = 0; j < n; ++j) {
                        DJ_HOST_ASSERT(ranks[j] < size);
                        candidates[ranks[j]].push_back(layers[i]);
                    }
                }
            }
        }

        // Compact peer order must match HcclChannelGetRemoteMems above.
        const uint32_t count = size - 1;
        std::vector<HcclChannelDesc> descriptors(count);
        DG_HCCL_CHECK(HcclChannelDescInit(descriptors.data(), count));
        for (uint32_t idx = 0; idx < count; ++idx) {
            const uint32_t peer = idx < rank ? idx : idx + 1;
            auto& desc = descriptors[idx];
            desc.remoteRank = peer;
            desc.channelProtocol = COMM_PROTOCOL_UB_MEM;
            desc.memHandles = memory;
            desc.memHandleNum = memory ? 1U : 0U;
            // In minimal mode HCCL resolves both endpoints from the peer and protocol.
            if (mode == "minimal")
                continue;

            const CommLink* selected = nullptr;
            for (uint32_t layer : candidates[peer]) {
                CommLink* links = nullptr;
                uint32_t num_links = 0;
                const auto rc = HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &num_links);
                for (uint32_t i = 0; rc == HCCL_SUCCESS and links and i < num_links; ++i) {
                    if (links[i].linkAttr.linkProtocol == COMM_PROTOCOL_UB_MEM) {
                        selected = &links[i];
                        break;
                    }
                }
                if (trace())
                    std::fprintf(stderr, "DG_HCCL rank=%u stage=link peer=%u layer=%u links=%u selected=%d rc=%d\n",
                                 rank, peer, layer, num_links, selected != nullptr, static_cast<int>(rc));
                if (selected)
                    break;
                DJ_HOST_ASSERT(rc == HCCL_SUCCESS or layer != candidates[peer].back(),
                               "HcclRankGraphGetLinks() failed: {} rank={} peer={} layer={}",
                               static_cast<int>(rc), rank, peer, layer);
            }
            DJ_HOST_ASSERT(selected, "No UBMEM link rank={} peer={} candidate layers={}",
                           rank, peer, candidates[peer].size());
            const auto& link = *selected;
            if (mode == "legacy") {
                desc.localEndpoint.protocol = link.srcEndpointDesc.protocol;
                desc.localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
                desc.localEndpoint.loc = link.srcEndpointDesc.loc;
                desc.remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
                desc.remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
                desc.remoteEndpoint.loc = link.dstEndpointDesc.loc;
                desc.notifyNum = 3;
            } else {
                // Dispatch/combine use workspace flags, so keep the SDK's zero notify count.
                desc.localEndpoint = link.srcEndpointDesc;
                desc.remoteEndpoint = link.dstEndpointDesc;
            }
        }

        std::vector<ChannelHandle> channels(count, 0);
        if (trace())
            std::fprintf(stderr, "DG_HCCL rank=%u stage=acquire mode=%s tag=%s peers=%u notify=%u handles=%u\n",
                         rank, mode.data(), tag.c_str(), count, descriptors[0].notifyNum, descriptors[0].memHandleNum);
        const auto rc = HcclChannelAcquire(comm, COMM_ENGINE_AIV, descriptors.data(), count, channels.data());
        if (trace())
            std::fprintf(stderr, "DG_HCCL rank=%u stage=acquire_done tag=%s rc=%d\n",
                         rank, tag.c_str(), static_cast<int>(rc));
        // A failing collective may have succeeded on some ranks. Never retry in this communicator.
        DJ_HOST_ASSERT(rc == HCCL_SUCCESS,
                       "HcclChannelAcquire(AIV, UBMEM) failed: {} ({}) rank={} peers={} mode={} tag={} bytes={}",
                       static_cast<int>(rc), HcclGetErrorString(rc), rank, count, mode, tag, bytes);
        return channels;
    }
};

} // namespace deep_gemm
