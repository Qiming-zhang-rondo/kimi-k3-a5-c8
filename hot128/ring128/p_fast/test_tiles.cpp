// Host-only tests of the same helpers used on both AIC and AIV.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <random>
#include <vector>
#define __gm__
#define __aicore__
#include "prefill_tiles.h"

struct Table {
    const int32_t *p;
    uint32_t n;
    unsigned loads = 0;
    int32_t GetValue(uint64_t i) {
        assert(i<n);
        ++loads;
        return p[i];
    }
};

int main() {
    using namespace hot128_prefill;
    std::array<uint8_t,5> valid = {1,0,1,1,1};
    std::vector<int32_t> ids(WIDTH*valid.size(),-1);
    std::mt19937 rng(852);
    // Poisoned invalid rows must not even dereference indices.
    assert(!End(nullptr,valid.data(),5,1,WIDTH));
    assert(!End(nullptr,valid.data(),5,5,WIDTH));
    assert(!End(nullptr,valid.data(),5,UINT64_MAX,WIDTH));
    assert(!End(nullptr,valid.data(),5,2,0));
    auto *p = ids.data()+3*WIDTH;
    uint64_t cases=0;
    for (uint32_t n=0;n<=WIDTH;n++) {
        if (n) p[n-1]=int32_t(rng()%32768);
        for (uint32_t k=0;k<=WIDTH;k++) {
            const uint32_t effective=std::min(n,k);
            const uint32_t limit=End(ids.data(),valid.data(),5,3,k);
            assert(limit==std::min(k,((effective+127u)/128u)*128u));
            if (limit) {
                const uint32_t start=(limit-1)/TILE*TILE;
                Table x{p,limit};
                assert(Valid(x,start,limit-start)==effective-start);
                assert(x.loads<=8);
            }
            ++cases;
        }
    }
    std::array<int32_t,512> table;
    for (int32_t &v:table) v=rng()%2000000;
    table[260]=-1;
    Table map{table.data(),512};
    std::vector<int64_t> special={-1,0,1,126,127,128,129,512,2047,32767};
    for (int j=0;j<100000;++j) {
        int64_t a=j<100?special[j/10]:rng()%32768;
        int64_t b=j<100?special[j%10]:rng()%32768;
        int64_t x=0,y=0;
        map.loads=0;
        Pair(map,256,a,b,x,y);
        auto expected=[&](int64_t t) -> int64_t {
            return t<0?-1:(int64_t(table[256+t/128])*128+t%128)*400;
        };
        assert(x==expected(a) && y==expected(b));
        if (a>=0 && b>=0 && a/128==b/128) assert(map.loads==1);
    }
    std::cout<<"PASS "<<cases<<" prefix/length pairs; 100000 page pairs\n";
}
