#pragma once
#include <stdint.h>
#include <limits>
#include <stdexcept>

// Host-only guards for the deliberately narrow first NoPack candidate.
// These eligibility bounds are not a claim about broader SDK capabilities.
namespace recent128_single_pass {
inline bool NoPackIsPlainQueryFormat(int64_t actual,int64_t nd,int64_t nchw)
{
    // TorchNPU v2.10 FormatHelper marks both as unpadded base formats.
    // NCHW rank3 merely adds a leading singleton storage dimension; base
    // format casting changes descriptor tags only, not the linear payload.
    // Private formats (NZ/NC1HWC0/etc.) remain excluded despite logical
    // Tensor contiguity. SDK enum values are supplied by the real bridge.
    return actual==nd || actual==nchw;
}
struct NoPackQuerySpan {
    uint64_t tokenStride;
    uint64_t headStride;
    uint64_t bytes;
};
inline uint64_t NoPackCheckedAdd(uint64_t left,uint64_t right)
{
    if (right>std::numeric_limits<uint64_t>::max()-left)
        throw std::invalid_argument("NoPack query address span overflow");
    return left+right;
}
inline uint64_t NoPackCheckedMul(uint64_t left,uint64_t right)
{
    if (left && right>std::numeric_limits<uint64_t>::max()/left)
        throw std::invalid_argument("NoPack query address span overflow");
    return left*right;
}
inline void ValidateNoPackHeadGroup(int64_t begin,int64_t heads)
{
    if (heads<64 || heads>INT32_MAX || begin<0 ||
        begin%64 || begin>heads-64)
        throw std::invalid_argument("NoPack requires a full aligned64-head group");
}
inline NoPackQuerySpan MakeNoPackQuerySpan(int64_t tokens,int64_t heads,int64_t width,
    int64_t tokenStride,int64_t headStride,int64_t featureStride,uintptr_t address)
{
    if (tokens<=0 || heads<64 || (width!=512 && width!=64) || tokenStride<=0 ||
        headStride<width || static_cast<uint64_t>(headStride)>UINT32_MAX ||
        featureStride!=1 || tokenStride%16 || headStride%16 || address%32)
        throw std::invalid_argument("NoPack query layout is outside the aligned full-head candidate contract");
    const auto t=static_cast<uint64_t>(tokenStride);
    const auto h=static_cast<uint64_t>(headStride);
    uint64_t last=NoPackCheckedMul(static_cast<uint64_t>(tokens-1),t);
    last=NoPackCheckedAdd(last,NoPackCheckedMul(static_cast<uint64_t>(heads-1),h));
    last=NoPackCheckedAdd(last,static_cast<uint64_t>(width-1));
    const auto bytes=NoPackCheckedMul(NoPackCheckedAdd(last,1),2);
    if (bytes>std::numeric_limits<uintptr_t>::max()-address)
        throw std::invalid_argument("NoPack query pointer span overflow");
    return {t,h,bytes};
}
inline bool NoPackRangesOverlap(uintptr_t left,uint64_t leftBytes,uintptr_t right,uint64_t rightBytes)
{
    if (leftBytes>std::numeric_limits<uintptr_t>::max()-left ||
        rightBytes>std::numeric_limits<uintptr_t>::max()-right)
        throw std::invalid_argument("NoPack tensor address interval overflow");
    return left<right+rightBytes && right<left+leftBytes;
}
}
