"""Actual ABI/offset helper and independent NZ-image checks, without ASC/NPU.

The ND2NZ image is a host reference for the existing documented copy contract;
it does not establish compiler/device correctness or Graph replay performance.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SINGLE = Path(__file__).resolve().parents[2] / "experimental" / "single_pass"
PROGRAM = r'''
#include "batched_separate_query_api.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
using namespace recent128_single_pass;
int abi() {
    static_assert(sizeof(BatchedServingBuffers)==160);
    static_assert(sizeof(BatchedSeparateQueryBuffers)==208);
    static_assert(sizeof(SplitTiling)==112);
    static_assert(offsetof(BatchedSeparateQueryBuffers,serving)==0);
    static_assert(offsetof(BatchedSeparateQueryBuffers,queryRope)==160);
    static_assert(offsetof(BatchedSeparateQueryBuffers,queryTokenStride)==168);
    static_assert(offsetof(BatchedSeparateQueryBuffers,queryHeadStride)==176);
    static_assert(offsetof(BatchedSeparateQueryBuffers,ropeTokenStride)==184);
    static_assert(offsetof(BatchedSeparateQueryBuffers,ropeHeadStride)==192);
    static_assert(offsetof(BatchedSeparateQueryBuffers,headBegin)==200);
    static_assert(offsetof(BatchedSeparateQueryBuffers,headCount)==204);
    std::cout<<"ABI3/208B exact pointer/element-stride/group offsets; prior160B unchanged\n";
    return 0;
}
int eligibility() {
    std::vector<uint16_t> query(8*128*512+16),rope(8*128*64+16);
    // Align the host addresses within overallocated storage. This mode calls
    // only the actual integer-layout guard and never launches a device read.
    auto align=[](uintptr_t p){return (p+31)&~uintptr_t(31);};
    BatchedSeparateQueryBuffers b{};
    b.serving.base.query=reinterpret_cast<uint8_t*>(align(reinterpret_cast<uintptr_t>(query.data())));
    b.queryRope=reinterpret_cast<uint8_t*>(align(reinterpret_cast<uintptr_t>(rope.data())));
    b.queryTokenStride=128*512;b.queryHeadStride=512;
    b.ropeTokenStride=128*64;b.ropeHeadStride=64;
    b.headBegin=64;b.headCount=128;
    if(!SeparateQuerySourceLayoutValid(b,8) || SeparateQuerySourceLayoutValid(b,0) ||
       SeparateQuerySourceLayoutValid(b,9))return 20;
    auto rejected=[&](auto mutate){auto candidate=b;mutate(candidate);
        return !SeparateQuerySourceLayoutValid(candidate,8);};
    if(!rejected([](auto &v){v.headBegin=65;}) ||
       !rejected([](auto &v){v.headCount=127;}) ||
       !rejected([](auto &v){v.queryTokenStride=0;}) ||
       !rejected([](auto &v){v.queryTokenStride=17;}) ||
       !rejected([](auto &v){v.queryHeadStride=511;}) ||
       !rejected([](auto &v){v.ropeHeadStride=63;}) ||
       !rejected([](auto &v){v.ropeHeadStride=uint64_t(UINT32_MAX)+1;}) ||
       !rejected([](auto &v){v.queryTokenStride=uint64_t(INT64_MAX)&~uint64_t(15);}) ||
       !rejected([](auto &v){++v.queryRope;}) ||
       !rejected([](auto &v){v.serving.base.query=nullptr;}) ||
       !rejected([](auto &v){v.queryRope=reinterpret_cast<uint8_t*>(UINTPTR_MAX&~uintptr_t(31));}))return 21;
    std::cout<<"full64/32B/aligned-element-strides/T<=8; invalid and overflowing spans rejected\n";
    return 0;
}
uint64_t value(uint32_t token,uint32_t head,uint32_t column,bool rope) {
    return (uint64_t(rope+1)<<60) | (uint64_t(token)<<48) |
           (uint64_t(head)<<32) | column;
}
uint32_t nz(uint32_t row,uint32_t column) {
    return (column/16)*64*16 + row*16 + column%16;
}
int images(bool change) {
    constexpr uint32_t T=8,H=192,SIZE=64*576;
    constexpr uint64_t GUARD=0xdeadbeef12345678ULL;
    // Dense, padded and token/head-transposed inputs: BF16 element strides,
    // regardless of the uint64 tags used by this host-only reference image.
    for(uint32_t variant:{0U,1U,2U}) {
        const bool padded=variant==1,transposed=variant==2;
        const uint64_t qh=transposed?T*512:padded?544:512;
        const uint64_t rh=transposed?T*64:padded?96:64;
        const uint64_t qt=transposed?512:H*qh+(padded?128:0);
        const uint64_t rt=transposed?64:H*rh+(padded?32:0);
        std::vector<uint64_t> q((T-1)*qt+(H-1)*qh+512,GUARD);
        std::vector<uint64_t> r((T-1)*rt+(H-1)*rh+64,GUARD);
        for(uint32_t t=0;t<T;++t)for(uint32_t h=0;h<H;++h) {
            for(uint32_t d=0;d<512;++d)q[t*qt+h*qh+d]=value(t,h,d,false);
            for(uint32_t d=0;d<64;++d)r[t*rt+h*rh+d]=value(t,h,d,true);
        }
        const auto *qAddress=q.data(),*rAddress=r.data();
        for(uint32_t t:{0U,1U,3U,7U})for(uint32_t begin:{0U,64U,128U}) {
            const auto offsets=MakeSeparateQueryOffsets(t,begin,qt,qh,rt,rh,64);
            if(offsets.queryOffset!=t*qt+begin*qh || offsets.ropeOffset!=t*rt+begin*rh ||
               offsets.ropeL1OffsetElements!=32768) return 10;
            const uint64_t delta=change?0x0100000000000000ULL:0;
            if(change) {
                // Reuse the same source allocations/strides but change the
                // current producer values. No prepared image may be cached.
                for(uint32_t h=begin;h<begin+64;++h) {
                    for(uint32_t d=0;d<512;++d)q[t*qt+h*qh+d]=value(t,h,d,false)^delta;
                    for(uint32_t d=0;d<64;++d)r[t*rt+h*rh+d]=value(t,h,d,true)^delta;
                }
            }
            std::vector<uint64_t> image(SIZE+2,GUARD);
            auto *l1=image.data()+1;
            for(uint32_t h=0;h<64;++h) {
                for(uint32_t d=0;d<512;++d)
                    l1[nz(h,d)]=q[offsets.queryOffset+h*qh+d];
                for(uint32_t d=0;d<64;++d)
                    l1[offsets.ropeL1OffsetElements+nz(h,d)]=r[offsets.ropeOffset+h*rh+d];
            }
            for(uint32_t h=0;h<64;++h)for(uint32_t d=0;d<576;++d) {
                // Reference is concatenate(Q512,R64), then a single ND2NZ;
                // this is independent of the two destination-copy offsets.
                const bool rope=d>=512;
                const auto expected=value(t,begin+h,rope?d-512:d,rope)^delta;
                if(l1[nz(h,d)]!=expected) return 11;
            }
            if(image.front()!=GUARD || image.back()!=GUARD) return 12;
            if(q.data()!=qAddress || r.data()!=rAddress) return 13;
        }
    }
    std::cout<<(change?"fixed source storage fresh contents":"strided sources")
             <<"; globalT0/1/3/7 headgroups0/64/128; exact whole NZ image and canaries\n";
    return 0;
}
int main(int argc,char **argv) {
    if(argc!=2)return 100;
    if(!std::strcmp(argv[1],"abi"))return abi();
    if(!std::strcmp(argv[1],"eligibility"))return eligibility();
    if(!std::strcmp(argv[1],"image"))return images(false);
    if(!std::strcmp(argv[1],"mutation"))return images(true);
    return 101;
}
'''


class BatchedSeparateQueryLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if compiler is None:
            raise unittest.SkipTest("Host C++ compiler is unavailable")
        cls.directory = tempfile.TemporaryDirectory(prefix="qsfa-direct-query-layout-")
        cls.binary = Path(cls.directory.name) / "layout"
        result = subprocess.run([compiler,"-std=c++17","-I",str(SINGLE),"-x","c++","-",
                                 "-o",str(cls.binary)], input=PROGRAM,text=True,capture_output=True)
        if result.returncode:
            cls.directory.cleanup()
            raise RuntimeError("Actual direct-Q headers did not compile: "+result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_layout(self, mode, expected):
        result = subprocess.run([str(self.binary),mode],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        self.assertIn(expected,result.stdout)

    def test_additive_abi_has_exact_pointer_and_element_stride_offsets(self):
        self.run_layout("abi","ABI3/208B")

    def test_actual_launch_guard_rejects_partial_heads_unaligned_and_overflowing_spans(self):
        self.run_layout("eligibility","invalid and overflowing spans rejected")

    def test_separate_strided_loads_equal_concat_then_whole_l1_nd2nz_image(self):
        self.run_layout("image","exact whole NZ image and canaries")

    def test_same_storage_is_read_afresh_after_producer_values_change(self):
        self.run_layout("mutation","fixed source storage fresh contents")


if __name__ == "__main__":
    unittest.main()
