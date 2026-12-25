#pragma once
// Synchronous byte-copy subset used by the actual shared prefill Run function.
// Bounds and fence pairing are checked. No device scheduling is simulated.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#define __aicore__
#define __gm__
#define __global__
#define KERNEL_TASK_TYPE_DEFAULT(...)
using GM_ADDR = uint8_t*;
namespace AscendC {
using bfloat16_t = uint16_t;
inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
enum class HardEvent { MTE2_S, S_MTE2, MTE2_MTE3, S_MTE3, MTE3_S, MTE3_MTE2 };
enum class TPosition { VECCALC };
constexpr int EVENT_ID0 = 0;
inline uint32_t block_index, block_count;
inline uint32_t GetBlockIdx() { return block_index; }
inline uint32_t GetBlockNum() { return block_count; }
inline bool flags[6];
template<HardEvent e> inline void SetFlag(int n) {
    auto& x = flags[static_cast<int>(e)];
    require(!x && n == 0, "unpaired SetFlag");
    x = true;
}
template<HardEvent e> inline void WaitFlag(int n) {
    auto& x = flags[static_cast<int>(e)];
    require(x && n == 0, "unpaired WaitFlag");
    x = false;
}

struct Region { GM_ADDR begin; size_t bytes; bool write; };
inline std::vector<Region> regions;
template<class T>
GM_ADDR expose(T* p, size_t n, bool writable = true) {
    auto addr = reinterpret_cast<GM_ADDR>(p);
    regions.push_back({addr, n*sizeof(T), writable});
    return addr;
}

template<class V, bool Global> struct View {
    V* data = nullptr;
    size_t count = 0;
    bool writable = true;
    void SetGlobalBuffer(V* p) {
        for (auto r : regions) {
            if (r.begin == reinterpret_cast<GM_ADDR>(p)) {
                data = p;
                count = r.bytes/sizeof(V);
                writable = r.write;
                return;
            }
        }
        throw std::runtime_error("Unregistered GM pointer");
    }
    View operator[](size_t n) const {
        require(n <= count, "tensor offset out of bounds");
        return {data+n, count-n, writable};
    }
    V GetValue(size_t i) const {
        require(i < count, "scalar read out of bounds");
        return data[i];
    }
    void SetValue(size_t i, V x) {
        require(writable && i < count, "scalar write out of bounds");
        data[i] = x;
    }
};
template<class T> using GlobalTensor=View<T,true>;
template<class T> using LocalTensor=View<T,false>;
template<TPosition> struct TBuf {
    std::unique_ptr<unsigned char[]> storage;
    size_t bytes = 0;
    template<class V> LocalTensor<V> Get() {
        return {reinterpret_cast<V*>(storage.get()), bytes/sizeof(V), true};
    }
};
struct TPipe {
    size_t total = 0;
    template<TPosition P> void InitBuffer(TBuf<P>& buf, size_t bytes) {
        total += bytes;
        require(total <= 221184, "declared buffer sizes exceed UB budget");
        buf.storage.reset(new unsigned char[bytes]);
        std::memset(buf.storage.get(), 0xa3, bytes);
        buf.bytes = bytes;
    }
};

struct DataCopyExtParams {
    uint16_t blockCount;
    uint32_t blockLen, srcStride, dstStride, rsv;
};
template<class V> struct DataCopyPadExtParams {
    bool isPad;
    uint8_t left, right;
    V value;
};
template<class V, bool D> void DataCopy(View<V,D> dst, View<V,!D> src, size_t n) {
    require(n && n*sizeof(V)%32 == 0, "unaligned DataCopy length");
    require(dst.writable && n <= src.count && n <= dst.count, "DataCopy outside registered region");
    std::memcpy(dst.data, src.data, n*sizeof(V));
}

template<class V, bool D> void copy_spans(View<V,D> dst, View<V,!D> src, DataCopyExtParams p) {
    // DataCopyPad: blockLen and GM gaps are bytes. UB gaps count 32-byte blocks.
    // All spans in this kernel have an aligned length, so no hidden UB padding.
    require(p.blockCount && p.blockLen && p.blockLen%32==0, "unaligned DataCopyPad length");
    const size_t sourceStep=p.blockLen+size_t(p.srcStride)*(D?32:1);
    const size_t targetStep=p.blockLen+size_t(p.dstStride)*(D?1:32);
    require(dst.writable && (p.blockCount-1)*sourceStep+p.blockLen<=src.count*sizeof(V) &&
            (p.blockCount-1)*targetStep+p.blockLen<=dst.count*sizeof(V), "DataCopyPad outside registered region");
    for (size_t i=0; i<p.blockCount; ++i)
        std::memcpy(reinterpret_cast<uint8_t*>(dst.data)+i*targetStep,
                    reinterpret_cast<const uint8_t*>(src.data)+i*sourceStep, p.blockLen);
}
template<class V> void DataCopyPad(LocalTensor<V> dst,GlobalTensor<V> src,
                                  DataCopyExtParams p,DataCopyPadExtParams<V> pad) {
    require(!pad.isPad && !pad.left && !pad.right, "unexpected explicit padding");
    copy_spans(dst,src,p);
}
template<class V> void DataCopyPad(GlobalTensor<V> dst,LocalTensor<V> src,DataCopyExtParams p) {
    copy_spans(dst,src,p);
}
} // namespace AscendC
