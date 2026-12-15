// Replay both direct8 producers against the same consumer schedule. This
// checks byte order and dependencies, not asynchronous device timing.
#include <deep_gemm/layout/w2_stages.hpp>
#include "simd.inc"  // Shared CPU models and namespace from host_pipeline.cpp
using layout::kNumCompletionMBlocks;
constexpr PipeEvent<PIPE_MTE2,PIPE_V> kFP4Full{0};
constexpr PipeEvent<PIPE_V,PIPE_MTE2> kFP4Empty{0};
template<int Sub> struct IntraBlockEvent { unsigned base; };
constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};
unsigned lane, loads, writes, signals_sent, drained;
bool acquired;
std::vector<const uint8_t*> expected;
void check_vf_read(uint8_t*, int) {}
void check_vf_write(uint8_t*, int) {}

template<Pipe P,int Sub,int Count=1>
void wait_intra_block(IntraBlockEvent<Sub> ev, unsigned slot=0) {
    assert(P==PIPE_MTE3 && Sub==lane && ev.base==(Sub ? 5 : 0) && !acquired);
    if constexpr (Count==3) {
        assert(writes && writes==expected.size() && !drained);
        ++drained;
    } else {
        assert(Count==1 && !drained && slot==writes%3);
        acquired=true;
    }
}
template<Pipe P,int Sub>
void notify_intra_block(IntraBlockEvent<Sub> ev, unsigned slot) {
    assert(P==PIPE_MTE3 && Sub==lane && ev.base==(Sub ? 5 : 0) && acquired);
    assert(slot==signals_sent%3 && writes==signals_sent+1);
    ++signals_sent;
    acquired=false;
}
void copy_gm_to_ub(ub_ptr<uint8_t> dst, uint8_t* src, uint64_t stride, asc_load_l2_cache_mode) {
    assert(dst.rows*dst.cols==8192 && stride==8192 && src==expected.at(loads)+lane*8192);
    ++loads;
    memcpy(dst.ptr(),src,8192);
}
void asc_copy_ub2l1(uint8_t* dst, uint8_t* src, int k, int n, int ds, int ss) {
    assert(acquired && k==4 && n==256 && !ds && !ss);
    assert(dst==l1+(3+writes%3)*65536+lane*32768);
    const auto packed=expected.at(writes++)+lane*8192;
    constexpr uint8_t lut[]{0x30,0x40,0xb0,0xc0};
    for (unsigned i=0;i<8192;++i)
        for (unsigned c=0;c<4;++c)
            assert(src[(i/256)*1024+c*256+i%256]==lut[packed[i]>>(2*c)&3]);
}
#include "aiv0.inc"

namespace comm {
struct Gate { layout::ProgressStage stage; unsigned block, need; };
Gate gates[2];
unsigned turn, polls;
template<const auto&,unsigned Shards>
bool is_block_ready(uint8_t*, layout::ProgressStage stage, unsigned block, unsigned need) {
    assert(Shards==1 && polls<2);
    const auto gate=gates[polls++];
    assert(stage==gate.stage && block==gate.block && need==gate.need);
    return polls<=turn;
}
}

constexpr layout::Workspace ws{{8,512,1,4096,12,1536,1536,false,false,false,false,true,layout::kMxFp2Lut,5120}};
using Phase=sched::BlockPhase;
struct Task { Phase phase; unsigned task_idx; };
template<const auto& kWorkspace=ws>
void second(uint8_t* buffer,unsigned num_tokens,const layout::Weights& weights,const std::vector<Task>& tasks) {
    constexpr auto& kConfig=kWorkspace.config;
    static_assert(kConfig.get_num_ring_blocks()==48 && kNumCompletionMBlocks==16);
    constexpr bool kLowLatency=true,kBalanceDecodeRows=true,kAiv0=false,kCanLookup=false;
    constexpr bool kEarlyM2=false,kSplitEpilogue=false,kAssist=false,kRMSNorm=false;
    constexpr unsigned kW2Variant=39,kProgressShards=1,num_push_stages=8;
    // FIX, route weights, two SF stages, three pulls, offsets, delta, eight pushes.
    constexpr unsigned kTableStart=2*128*256*2+128*4+2*2*128*2+3*(1536+64)+64+32+8*3072;
    constexpr ub_ptr<uint8_t> ub_ready_sentinel(1,32,UBSizeBytes-32);
    const unsigned num_shared_m_blocks=num_tokens!=0;
    #include "ub.inc"
    #include "init.inc"
    for (const auto& epi:tasks) {
        const bool first=epi.phase==Phase::kLinear1;
        const unsigned block=epi.task_idx/(first ? 12 : 6);
        const unsigned rows=1+block%3;
        comm::gates[0]={first ? layout::kDispatched : layout::kLinear1Ready,
                        num_shared_m_blocks+block,first ? rows : 12u};
        if (block>=48)
            comm::gates[1]={first ? layout::kLinear2Ready : layout::kCombineSent,
                            num_shared_m_blocks+(first ? block-48 : 15),first ? 6u : 32u};
        const auto stage=[&](){
            #include "stage.inc"
        };
        const unsigned start=loads, required=block>=48 ? 2 : 1;
        for (comm::turn=0;comm::turn<=required;++comm::turn) {
            comm::polls=0;
            stage();
            assert(comm::polls==min(comm::turn+1,required));
            assert(b_half.staged==(comm::turn==required));
            assert(loads==start+(b_half.staged ? 6 : 0));
        }
        stage();  // A late scalar issue must not duplicate any B writes.
        assert(writes==start+6 && loads==writes);
        const bool is_shared=false;
        #include "retire.inc"
    }
    assert(!b_half.staged && b_half.routed_completed==tasks.size());
    #include "drain.inc"
}
void check() {
    std::vector<uint8_t> packed(64*18*6*16384);
    uint32_t seed=127;
    for (auto& x:packed) x=(seed=seed*1664525u+1013904223u)>>24;
    const layout::Weights weights{{packed.data(),nullptr},{packed.data()+64*12*6*16384,nullptr}};
    std::vector<uint8_t> meta(ws.expert_src_m_end.offset+64*ws.config.src_m_end_gm_stride*4);
    for (unsigned m:{0,1,2}) for (unsigned blocks:{0,1,3,4,5,48,49,64}) {
        for (unsigned e=0;e<64;++e)
            *ws.expert_src_m_end.get_ptr(meta.data(),e*ws.config.src_m_end_gm_stride+7)=
                e<64-blocks ? 0 : 1+(e+blocks-64)%3;
        unsigned total=0;
        for (unsigned core=0;core<32;++core) {
            expected.clear();
            std::vector<Task> tasks;
            sched::LinearTaskState state{};
            while (true) {
                Phase phase;
                const auto id=sched::take_linear_task<ws,true,false,true,false,2>(m,blocks,state,core,phase);
                if (phase==Phase::kDone) break;
                if (phase!=Phase::kLinear1 && phase!=Phase::kLinear2) continue;
                tasks.push_back({phase,id});
                const bool first=phase==Phase::kLinear1;
                const auto base=(first ? weights.l1.data : weights.l2.data)+
                    ((64-blocks)*(first ? 12 : 6)+id)*6*16384;
                for (unsigned i=0;i<6;++i) expected.push_back(base+i*16384);
            }
            for (lane=0;lane<2;++lane) {
                loads=writes=signals_sent=drained=0;
                if (lane) second(meta.data(),m,weights,tasks);
                else aiv0_w2_split_pipeline<ws,true,2>(meta.data(),m,blocks,weights,core);
                assert(loads==expected.size() && writes==loads && signals_sent==writes);
                assert(!acquired && drained==(!tasks.empty()));
                for (auto& a:credits) for (auto& b:a) for (bool c:b) assert(!c);
            }
            total+=writes;
        }
        assert(total==blocks*18*6);
    }
}
} // namespace deep_gemm::mega_moe

int main() { deep_gemm::mega_moe::check(); }
