// Rank 3 in a mock EP8 communicator. Each process tests one fresh registration.
#include <cassert>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string_view>

using HcclComm = void*;
using HcclMemHandle = void*;
using ChannelHandle = unsigned;
enum { HCCL_SUCCESS, COMM_ENGINE_AIV, COMM_PROTOCOL_UB_MEM, COMM_MEM_TYPE_DEVICE, ACL_MEM_MALLOC_HUGE_FIRST };
struct UrmaChannels { template<class... T> UrmaChannels(T...) {} };
struct CommMem { int type; void* addr; uint64_t size; };
struct Endpoint {
    unsigned protocol, commAddr, loc, extra;
    bool operator==(const Endpoint&) const = default;
};
struct CommLink {
    struct { int linkProtocol; } linkAttr;
    Endpoint srcEndpointDesc, dstEndpointDesc;
};
struct HcclChannelDesc {
    unsigned remoteRank, channelProtocol, notifyNum, memHandleNum;
    HcclMemHandle* memHandles;
    Endpoint localEndpoint, remoteEndpoint;
};

static std::string_view mode, scenario;
static unsigned layers, links, registrations, acquisitions, mappings;
static char regions[8][4096], tag[] = "deep_gemm_mega_moe_0";
static constexpr unsigned peers[] = {0, 1, 2, 4, 5, 6, 7};
static constexpr auto bytes = sizeof(regions[0]);
#define DJ_HOST_ASSERT(cond, ...) do { if (!(cond)) throw std::runtime_error(#cond); } while (0)
#define DJ_ACL_CHECK(cmd) assert((cmd) == 0)
int aclrtMalloc(void** p, uint64_t n, int) { assert(n == bytes); *p = regions[3]; return 0; }
int aclrtMemset(void* p, uint64_t, int v, uint64_t n) { std::memset(p, v, n); return 0; }
int HcclCommGetHandleWithName(const char*, HcclComm* c) { *c = regions; return 0; }
int HcclGetRankId(HcclComm, unsigned* r) { *r = 3; return 0; }
int HcclGetRankSize(HcclComm, unsigned* n) { *n = 8; return 0; }
int HcclCommMemReg(HcclComm, const char* name, CommMem* m, HcclMemHandle* h) {
    assert(!std::strcmp(name, tag) && m->size == bytes && m->addr == regions[3] && m->type == COMM_MEM_TYPE_DEVICE);
    *h = m->addr;
    ++registrations;
    return 0;
}
int HcclRankGraphGetLayers(HcclComm, unsigned** data, unsigned* n) {
    static unsigned values[] = {5, 23};
    *data = values; *n = scenario == "one_layer" ? 1 : 2; ++layers;
    return 0;
}
int HcclRankGraphGetRanksByLayer(HcclComm, unsigned layer, unsigned** data, unsigned* n) {
    assert(mode != "legacy" && mode != "minimal" && scenario != "one_layer");
    static unsigned ranks[] = {0, 1, 2, 3, 4, 5, 6, 7};
    *data = ranks; *n = layer == 5 ? 4 : 8;
    return 0;
}
int HcclRankGraphGetLinks(HcclComm, unsigned layer, unsigned rank, unsigned peer, CommLink** data, unsigned* n) {
    assert(rank == 3 && links < 7 && peer == peers[links]);
    if (scenario != "one_layer" && layer == 5 && peer == 2) {
        *n = 0; *data = nullptr; return 0; // Fall through to the outer domain.
    }
    const bool inner = mode != "legacy" && (peer < 2 || scenario == "one_layer");
    assert(layer == (inner ? 5u : 23u));
    static CommLink choices[2]{};
    choices[1] = {{COMM_PROTOCOL_UB_MEM}, {1, 2, 3, 4}, {5, 6, peer, 8}};
    *data = choices; *n = 2; ++links;
    return 0;
}
int HcclChannelDescInit(HcclChannelDesc* d, unsigned n) {
    for (unsigned i = 0; i < n; ++i) d[i] = {};
    return 0;
}
int HcclChannelAcquire(HcclComm, int engine, HcclChannelDesc* d, unsigned n, ChannelHandle* handles) {
    assert(++acquisitions == 1 && n == 7 && engine == COMM_ENGINE_AIV);
    bool minimal = mode == "minimal", legacy = mode == "legacy", bare = scenario == "bare";
    assert(layers == !minimal && links == (minimal ? 0 : 7) && registrations == !bare);
    for (unsigned i = 0; i < n; ++i) {
        assert(d[i].remoteRank == peers[i] && d[i].channelProtocol == COMM_PROTOCOL_UB_MEM);
        assert(d[i].notifyNum == (legacy ? 3 : 0) && d[i].memHandleNum == !bare);
        assert(bare ? !d[i].memHandles : d[i].memHandles && *d[i].memHandles == regions[3]);
        Endpoint src = minimal ? Endpoint{} : Endpoint{1, 2, 3, legacy ? 0u : 4u};
        Endpoint dst = minimal ? Endpoint{} : Endpoint{5, 6, peers[i], legacy ? 0u : 8u};
        assert(d[i].localEndpoint == src && d[i].remoteEndpoint == dst);
        handles[i] = 100 + peers[i];
    }
    return scenario == "acquire_error" ? 4 : 0;
}
int HcclChannelGetRemoteMems(HcclComm, ChannelHandle h, unsigned* n, CommMem** data, char*** tags) {
    assert(mappings < 7 && h == 100 + peers[mappings]);
    static CommMem entries[3]{};
    static char other[] = "default", *names[] = {nullptr, other, tag};
    unsigned peer = peers[mappings++];
    entries[2] = {COMM_MEM_TYPE_DEVICE, regions[peer], bytes};
    if (peer == 4) {
        if (scenario == "bad_tag") names[2] = other;
        if (scenario == "bad_size") --entries[2].size;
        if (scenario == "null_addr") entries[2].addr = nullptr;
    }
    *n = 3; *data = entries; *tags = names;
    return 0;
}

#include "backend.hpp"
int main(int argc, char** argv) {
    assert(argc == 3);
    mode = argv[1]; scenario = argv[2];
    using Buffer = deep_gemm::HCCLSymmetricBuffer;
    try {
        if (scenario == "bare") {
            assert(Buffer::probe_channels("ep", 3, 8) == 7 && mappings == 0);
        } else {
            auto b = Buffer::acquire("ep", 3, 8, bytes);
            assert((scenario == "mapped" || scenario == "one_layer") && mappings == 7 && b->peer_ptrs.size() == 8);
            for (unsigned i = 0; i < 8; ++i)
                assert(b->peer_ptrs[i] == reinterpret_cast<uint64_t>(regions[i]));
        }
    } catch (const std::runtime_error&) {
        assert(scenario != "mapped" && scenario != "bare" && scenario != "one_layer");
        assert(mappings == (scenario == "acquire_error" ? 0 : 4));
    }
    assert(acquisitions == 1);
}
