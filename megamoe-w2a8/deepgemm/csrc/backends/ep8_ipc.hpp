#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include <acl/acl.h>
#include <deep_jit/backend/ascend/driver.hpp>

namespace deep_gemm {

// Single-node option for the EP8 harness. The collective group only exchanges
// metadata. Local and imported VAs feed the same AIV pointer-offset table.
class Ep8IpcWindow {
    using Key = std::array<char, 65>;
    Key local{};
    std::array<Key, 8> remote{};
    bool exported = false;

    // Keep runtime messages (which may contain an IPC key) out of exceptions.
    static void check(aclError rc, const char* op, uint32_t rank, uint32_t peer) {
        DJ_HOST_ASSERT(rc == ACL_SUCCESS, "{}() failed: {} rank={} peer={}",
                       op, static_cast<int>(rc), rank, peer);
    }

public:
    const uint32_t rank;
    const int64_t bytes;
    void* buffer = nullptr;
    std::array<uint64_t, 8> peer_ptrs{};
    bool in_use = false;

    static int32_t pid() {
        int32_t pid = 0;
        DJ_ACL_CHECK(aclrtDeviceGetBareTgid(&pid));
        DJ_HOST_ASSERT(pid > 0);
        return pid;
    }

    Ep8IpcWindow(uint32_t rank, int64_t bytes, std::vector<int32_t> pids): rank(rank), bytes(bytes) {
        const auto my_pid = pid();
        DJ_HOST_ASSERT(rank < 8 and bytes > 0 and pids.size() == 8 and pids[rank] == my_pid);
        std::sort(pids.begin(), pids.end());
        DJ_HOST_ASSERT(pids.front() > 0 and std::adjacent_find(pids.begin(), pids.end()) == pids.end());
        pids.erase(std::find(pids.begin(), pids.end(), my_pid));
        DJ_ACL_CHECK(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        try {
            DJ_ACL_CHECK(aclrtMemset(buffer, bytes, 0, bytes));
            check(aclrtIpcMemGetExportKey(buffer, bytes, local.data(), local.size(),
                                         ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT), "aclrtIpcMemGetExportKey", rank, rank);
            exported = true;
            check(aclrtIpcMemSetImportPid(local.data(), pids.data(), pids.size()),
                  "aclrtIpcMemSetImportPid", rank, rank);
            peer_ptrs[rank] = reinterpret_cast<uint64_t>(buffer);
        } catch (...) {
            // No other rank has received this key yet.
            if (!exported or aclrtIpcMemClose(local.data()) == ACL_SUCCESS)
                aclrtFree(buffer);
            throw;
        }
    }

    Ep8IpcWindow(const Ep8IpcWindow&) = delete;
    Ep8IpcWindow& operator=(const Ep8IpcWindow&) = delete;

    std::vector<uint8_t> key() const {
        DJ_HOST_ASSERT(exported);
        return {local.begin(), local.end()};
    }

    void map_peers(const std::vector<std::vector<uint8_t>>& keys) {
        DJ_HOST_ASSERT(exported and !in_use and keys.size() == 8 and keys[rank] == key());
        for (uint32_t peer = 0; peer < 8; ++peer) {
            if (peer == rank)
                continue;
            const auto& src = keys[peer];
            DJ_HOST_ASSERT(!peer_ptrs[peer] and src.size() == local.size() and src.front() and !src.back());
            DJ_HOST_ASSERT(std::count(keys.begin(), keys.end(), src) == 1, "Duplicate IPC key");
            std::copy(src.begin(), src.end(), remote[peer].begin());
            void* ptr = nullptr;
            check(aclrtIpcMemImportByKey(&ptr, remote[peer].data(), ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS),
                  "aclrtIpcMemImportByKey", rank, peer);
            DJ_HOST_ASSERT(ptr != nullptr);
            peer_ptrs[peer] = reinterpret_cast<uint64_t>(ptr);
        }
    }

    // Ordered, explicit collective teardown. Never close an export unilaterally
    // in a GC callback. On an aborted job the runtime reclaims it at process exit.
    void close_peers() {
        DJ_HOST_ASSERT(!in_use, "Release all IPC buffer views before closing the owner");
        for (uint32_t peer = 0; peer < 8; ++peer) {
            if (peer == rank or !peer_ptrs[peer])
                continue;
            check(aclrtIpcMemClose(remote[peer].data()), "aclrtIpcMemClose", rank, peer);
            peer_ptrs[peer] = 0;
        }
    }

    void close_local() {
        DJ_HOST_ASSERT(!in_use and exported and
                       std::count(peer_ptrs.begin(), peer_ptrs.end(), uint64_t{0}) == 7);
        check(aclrtIpcMemClose(local.data()), "aclrtIpcMemClose", rank, rank);
        exported = false;
        DJ_ACL_CHECK(aclrtFree(buffer));
        buffer = nullptr;
        peer_ptrs[rank] = 0;
    }
};

} // namespace deep_gemm
