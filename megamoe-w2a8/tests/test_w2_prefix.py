"""CPU checks of the W2 expert prefix, ring fences and per-lane counts.

This executes the kernel's cut/publication logic and ExpertCursor. Local copies
model completion order only. They cannot establish remote DMA visibility.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


CHECK = r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <vector>
#include <deep_gemm/layout/w2_stages.hpp>
#include <deep_gemm/layout/w2_policy.hpp>
#include <deep_gemm/layout/mega_moe.hpp>
using std::min;
using deep_gemm::mega_moe::layout::ceil_div;
template<typename T> T asc_load_dev(T* p) { return *p; }
constexpr unsigned DSB_DDR=0;
void asc_sync_data_barrier(unsigned) {}
#include <deep_gemm/scheduler/mega_moe.hpp>

namespace deep_gemm::mega_moe {
namespace comm {
// READ_COUNTERS
}
using layout::BLOCK_M;
using layout::kNumCompletionMBlocks;
using Early=EarlyReturn<kNumCompletionMBlocks>;
constexpr layout::Workspace kWorkspace{{8,512,1,4096,12,1536,1536,false,false,false,false,true,layout::kMxFp2Lut}};
constexpr auto& kConfig=kWorkspace.config;
constexpr unsigned kNumExpertsPerRank=kConfig.num_experts/kConfig.num_ranks;
static_assert(kConfig.get_num_ring_blocks()==48 && kNumCompletionMBlocks==16);
using Rows=std::array<unsigned,kNumExpertsPerRank>;
std::vector<uint8_t> memory(kWorkspace.expert_src_m_stride.offset);
auto buffer=memory.data();

template<bool kExpertPrefix> unsigned metadata(unsigned expert_idx) {
    return /* METADATA */;
}
template<bool kBalanceDecodeRows, unsigned kW2Variant=0> void check(unsigned num_tokens, const Rows& rows) {
    constexpr bool kLowLatency=true, kEarlyPrefix=true;
    constexpr unsigned shards=(kBalanceDecodeRows || kW2Variant==43) ? 1 : layout::kNumProgressShards;
    const unsigned num_shared_m_blocks=ceil_div(num_tokens,BLOCK_M);
    unsigned num_routed_m_blocks=0;
    Rows ends{};
    for (unsigned e=0;e<rows.size();++e) {
        *kWorkspace.expert_src_m_end.get_ptr(buffer,e*kConfig.src_m_end_gm_stride+7)=rows[e];
        num_routed_m_blocks+=ceil_div(rows[e],BLOCK_M);
        ends[e]=num_routed_m_blocks;
    }
    // SPARSE
    assert(sparse_return==((kW2Variant==43 || (kBalanceDecodeRows && num_tokens<=3)) && num_routed_m_blocks<=48));
    const unsigned cut=Early::cut(num_routed_m_blocks,sparse_return);
    std::vector<std::array<unsigned,shards>> counts(num_routed_m_blocks+1);
    for (unsigned core_idx=0;core_idx<kNumAICores;++core_idx) {
        struct { sched::ExpertCursor<kWorkspace,true,kBalanceDecodeRows> expert; unsigned pool_block_idx; } push{};
        unsigned marker_end=0, marker_value=0;
        const auto publish_block_progress=[&](layout::ProgressStage stage,unsigned slot) {
            assert(stage==layout::kCombineSent && slot<kWorkspace.num_max_progress_blocks);
            assert(slot+1==num_shared_m_blocks+push.pool_block_idx);
            auto& count=counts.at(push.pool_block_idx)[core_idx%shards];
            assert(++count<=kNumAICores/shards);
            const auto idx=kConfig.get_progress_idx(stage,slot,core_idx%shards,kWorkspace.num_max_progress_blocks);
            auto p=kWorkspace.progress.blocks.get_ptr(buffer,idx);
            assert(++*p==count);
            // Iterate in lane order. A rank may expose the marker only after
            // lane 31, even with four separately updated counter shards.
            bool ready=comm::is_block_ready<kWorkspace,shards>(buffer,stage,slot,kNumAICores);
            assert(ready==(core_idx+1==kNumAICores));
        };
        // Even lanes with no rows must contribute to a ring fence. A sparse
        // non-wrapping lane may skip arbitrary blocks and never announces a cut.
        for (unsigned b=0;b<num_routed_m_blocks;++b) {
            if (sparse_return && (b+core_idx)%3) continue;
            assert(push.expert.advance_to(buffer,b)>0);
            push.pool_block_idx=b+1;
            // PUBLISH
        }
        if (core_idx>=8 || !cut) {
            assert(!marker_end && !marker_value);
            continue;
        }
        assert(marker_end==cut && marker_value<=64);
        // Independently enumerate complete experts. A cut through a hot
        // expert must not make even its first block readable.
        for (unsigned e=0;e<rows.size();++e) if (rows[e]) {
            const unsigned route=metadata<true>(core_idx*64+e);
            assert((route>>24)==core_idx && (route&0xffffffu)==e);
            assert(((route&0xffffffu)<marker_value)==(ends[e]<=cut));
        }
    }
    for (unsigned end=1;end<=num_routed_m_blocks;++end) {
        bool ring_fence=num_routed_m_blocks>48 && end%16==0;
        for (unsigned value:counts[end])
            assert(value==((ring_fence || end==cut) ? 32u/shards : 0u));
    }
    for (unsigned b=48;b<num_routed_m_blocks;++b) {
        unsigned fence=ceil_div(b-48+1,16u)*16;
        assert(fence<=b && kConfig.get_ring_block_idx(b)==b%48);
        for (unsigned value:counts.at(fence)) assert(value==32u/shards);
    }
    // The same registered workspace is reused across changing M and shard counts.
    for (unsigned slot=0;slot<num_shared_m_blocks+num_routed_m_blocks;++slot)
        for (unsigned shard=0;shard<layout::kNumProgressShards;++shard) {
            auto i=kConfig.get_progress_idx(layout::kCombineSent,slot,shard,kWorkspace.num_max_progress_blocks);
            *kWorkspace.progress.blocks.get_ptr(buffer,i)=0;
        }
}

void run() {
    assert(metadata<true>(~0u)==~0u && metadata<false>(~0u)==~0u);
    for (unsigned e=0;e<512;++e) assert(metadata<false>(e)==((e/64)<<24|0xffffffu));
    for (unsigned n=0;n<=kConfig.get_num_max_m_blocks();++n) {
        assert(!Early::cut(n,true));
        unsigned end=Early::cut(n,false);
        assert(end%16==0 && 8*end<=7*n && 8*(end+16)>7*n);
    }
    for (unsigned blocks:{0,1,15,16,18,19,31,32,36,37,47,48,49,54,55,63,64}) {
        Rows rows{};
        std::fill_n(rows.begin(),blocks,1u);
        // An empty local input may still have work from other ranks.
        for (unsigned m:{0,1,2,3,4,64}) check<true>(m,rows);
        for (unsigned m:{0,2,4,8,65,256}) { check<false,42>(m,rows); check<false,43>(m,rows); }
        for (unsigned m:{65,128,129,256,257,4096}) check<false>(m,rows);
    }
    Rows hot{};
    hot[0]=4096*8;
    check<false>(4096,hot); // no completed expert at this cut
    hot={}; hot[0]=15*256; hot[31]=3*256; hot[63]=1;
    check<false>(1024,hot); // cut inside expert 31
    hot[0]=16*256; hot[31]=2*256;
    check<false>(1024,hot); // cut exactly at the end of expert 0
    hot={}; hot[63]=4096*7;
    check<true>(0,hot); // 48-slot wrap, trailing hot expert and empty local input
    hot.fill(24*256);
    check<false>(4096,hot); // 1536 blocks, 32 complete turns of the ring
}
} // namespace deep_gemm::mega_moe
int main() { deep_gemm::mega_moe::run(); }
'''


class TestW2Prefix(unittest.TestCase):
    def test_prefix_and_ring(self):
        include = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include'
        kernel = (include / 'deep_gemm/mega_moe.hpp').read_text()
        comm = (include / 'deep_gemm/comm/mega_moe.hpp').read_text()
        assignment = comm.split('*kWorkspace.token_dst_metadata.get_ptr(buffer, token_topk_idx) =', 1)[1]
        source = CHECK.replace('/* METADATA */', assignment.split(';', 1)[0])
        start = comm.rindex('template <', 0, comm.index('bool is_block_ready('))
        source = source.replace('// READ_COUNTERS', comm[start:comm.index('\n}', start) + 2])

        def declaration(name):
            start = kernel.index('const bool ' + name + ' =')
            return kernel[start:kernel.index(';', start) + 1]
        source = source.replace('// SPARSE', declaration('track_rows') + declaration('sparse_return'))
        start = kernel.index('bool publish =', kernel.index('const auto advance_combine_push'))
        end = kernel.index(';', kernel.index('publish_block_progress(layout::kCombineSent', start)) + 1
        source = source.replace('// PUBLISH', kernel[start:end])
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            (tmp / 'deep_gemm').mkdir()
            (tmp / 'deep_gemm/ascend.hpp').touch()
            exe = tmp / 'prefix'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-I', tmp, '-I', include,
                            '-x', 'c++', '-', '-o', exe], input=source, text=True, check=True)
            subprocess.run([exe], check=True, timeout=10)


if __name__ == '__main__':
    unittest.main()
