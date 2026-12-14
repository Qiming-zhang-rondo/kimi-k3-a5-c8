// CPU model for one EP8 IPC owner. No ACL runtime or device access.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

using aclError = int;
enum { ACL_SUCCESS, ACL_MEM_MALLOC_HUGE_FIRST, ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT,
       ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS };
#define DJ_HOST_ASSERT(cond, ...) do { if (!(cond)) throw std::runtime_error(#cond); } while (0)
#define DJ_ACL_CHECK(cmd) DJ_HOST_ASSERT((cmd) == ACL_SUCCESS)

static char regions[8][4096];
static constexpr int rank = 3, bytes = sizeof(regions[0]);
static constexpr int peers[] = {0, 1, 2, 4, 5, 6, 7};
static const std::vector<int32_t> pids = {88, 11, 22, 44, 33, 55, 77, 66};
static bool allocated, opened[8], allowed, deny;
static int fail_at = -1, imports, allocations;

int aclrtDeviceGetBareTgid(int32_t* pid) { *pid = 44; return 0; }
int aclrtMalloc(void** p, int64_t n, int) {
    assert(!allocated && n == bytes);
    *p = regions[rank]; allocated = true; ++allocations;
    return 0;
}
int aclrtMemset(void* p, int64_t, int v, int64_t n) { std::memset(p, v, n); return 0; }
int aclrtIpcMemGetExportKey(void* p, int64_t n, char* key, size_t len, int flags) {
    assert(allocated && p == regions[rank] && n == bytes && len == 65);
    assert(flags == ACL_RT_IPC_MEM_EXPORT_FLAG_DEFAULT);
    key[0] = 'A' + rank; opened[rank] = true;
    return 0;
}
int aclrtIpcMemSetImportPid(const char* key, const int32_t* ids, size_t n) {
    assert(opened[rank] && key[0] == 'A' + rank && n == 7);
    assert(std::vector<int32_t>(ids, ids + n) == (std::vector<int32_t>{11, 22, 33, 55, 66, 77, 88}));
    allowed = !deny;
    return deny ? 1 : 0;
}
int aclrtIpcMemImportByKey(void** p, const char* key, int flags) {
    assert(allowed && flags == ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS && imports < 7);
    int peer = key[0] - 'A';
    assert(peer == peers[imports] && !opened[peer]);
    ++imports;
    if (peer == fail_at) return 1;
    *p = regions[peer]; opened[peer] = true;
    return 0;
}
int aclrtIpcMemClose(const char* key) {
    int peer = key[0] - 'A';
    assert(peer >= 0 && peer < 8 && opened[peer] && opened[rank]);
    opened[peer] = false;
    return 0;
}
int aclrtFree(void* p) {
    assert(p == regions[rank] && allocated && !std::count(opened, opened + 8, true));
    allocated = allowed = false;
    return 0;
}

#include "backend.hpp"
static void rejects(auto call) {
    try { call(); } catch (const std::runtime_error&) { return; }
    assert(false && "expected error");
}

int main() {
    using Window = deep_gemm::Ep8IpcWindow;
    for (int i : {0, 1, rank, 8}) {
        auto bad = pids;
        if (i == 8) bad.pop_back();
        else if (i == rank) std::swap(bad[0], bad[rank]);
        else bad[i] = i == 0 ? 0 : pids[0];
        rejects([&] { Window w(rank, bytes, bad); });
    }
    assert(allocations == 0);
    deny = true;
    rejects([&] { Window w(rank, bytes, pids); });
    assert(!allocated);
    deny = false;
    for (int failure : {-1, 5}) {
        imports = 0; fail_at = failure;
        Window w(rank, bytes, pids);
        assert(allowed && w.key().size() == 65);
        std::vector<std::vector<uint8_t>> keys(8, w.key());
        rejects([&] { w.map_peers(keys); });  // Duplicate keys.
        for (int i = 0; i < 8; ++i) keys[i][0] = 'A' + i;
        keys[0].back() = 1;
        rejects([&] { w.map_peers(keys); });  // Missing terminator.
        keys[0].back() = 0;
        assert(imports == 0);
        if (failure < 0) {
            w.map_peers(keys);
            assert(imports == 7);
            for (int i = 0; i < 8; ++i)
                assert(w.peer_ptrs[i] == reinterpret_cast<uint64_t>(regions[i]));
        } else {
            rejects([&] { w.map_peers(keys); });
            assert(imports == 5 && !opened[5] && !opened[6] && !opened[7]);
        }
        rejects([&] { w.close_local(); });
        w.in_use = true;
        rejects([&] { w.close_peers(); });
        w.in_use = false;
        w.close_peers();
        w.close_peers();  // Idempotent after both partial and complete imports.
        assert(opened[rank] && std::count(opened, opened + 8, true) == 1);
        w.close_local();
        assert(!allocated && !w.buffer && std::count(w.peer_ptrs.begin(), w.peer_ptrs.end(), 0u) == 8);
        rejects([&] { w.key(); });
    }
}
