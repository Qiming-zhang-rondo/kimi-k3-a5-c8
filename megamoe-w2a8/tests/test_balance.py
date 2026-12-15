"""Host-only replay of the H5120 shared and routed assignments in the real scheduler.

The comparison covers metadata timing, task ownership and the order of the
AIC/AIV hand-offs. Device visibility, timing and progress still need EP8 tests.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ROOT.resolve() / 'deepgemm/deep_gemm/include'
CHECK = r'''
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>
#include <deep_gemm/layout/mega_moe.hpp>
#include <deep_gemm/layout/w2_policy.hpp>

using std::min;
using deep_gemm::mega_moe::layout::ceil_div;
constexpr int DSB_DDR = 0;
void asc_sync_data_barrier(int) {}
template<class T> T asc_load_dev(const T* p) { return *p; }
#include <deep_gemm/scheduler/mega_moe.hpp>

using namespace deep_gemm::mega_moe;
using Phase = sched::BlockPhase;
using Trace = std::vector<std::pair<Phase, unsigned>>;
using Control = W2Policy<27>;
using Candidate = W2Policy<31>;
static_assert(Candidate::balance_tail && !Control::balance_tail);
static_assert(Candidate::producer == Control::producer && Candidate::producer == 12);
static_assert(Candidate::rotate_fix == Control::rotate_fix && Candidate::overlap == Control::overlap &&
              Candidate::double_b == Control::double_b && Candidate::two_sf == Control::two_sf &&
              Candidate::compact == Control::compact && Candidate::flow == Control::flow &&
              Candidate::sparse_dispatch == Control::sparse_dispatch &&
              Candidate::batch_send == Control::batch_send && Candidate::batch_reduce == Control::batch_reduce &&
              Candidate::extend_peer == Control::extend_peer && Candidate::early_prefix == Control::early_prefix);
constexpr layout::Workspace ws{{8,512,1,4096,12,1536,1536,false,false,false,false,true,layout::kMxFp2Lut,5120}};
static_assert(deep_gemm::kNumAICores == 32 && deep_gemm::kNumAICoresPerDomain == 16);
static_assert(!ws.config.combine_shared && !ws.config.shared_l2_needs_dequant());
static_assert(ws.config.get_num_ring_blocks() == 48);
constexpr layout::Workspace narrow{{8,512,1,4096,12,1536,1536,false,false,false,false,true,layout::kMxFp2Lut,3072}};
constexpr layout::Workspace int2{{8,512,1,4096,12,1536,1536,false,false,false,false,true,layout::kInt2Lut,5120}};

constexpr layout::Config w4{8,512,1,4096,12,1536,1536,true,true,true,false,true,0,5120};
constexpr layout::Config w8{8,512,1,4096,12,1536,1536,false,false,false,true,true,0,5120};
constexpr layout::Config ep4{4,512,1,4096,12,1536,1536,false,false,false,false,true,0,5120};
constexpr bool check_shared_hints() {
    for (unsigned rows=0; rows<=65; ++rows) {
        const bool track = rows >= 1 && rows <= 8;
        if (ws.config.track_shared_reuse(rows) != track || w4.track_shared_reuse(rows) != track ||
            w8.track_shared_reuse(rows) != track || narrow.config.track_shared_reuse(rows) != (rows == 1) ||
            ep4.track_shared_reuse(rows) != (rows == 1))
            return false;
    }
    return true;
}
static_assert(check_shared_hints());

template<unsigned V> constexpr bool check_policy() {
    using P = W2Policy<V>;
    static_assert(P::front_waves == (V == 36 || V >= 38 ? 2 : V == 37 ? 3 : 0));
    static_assert(P::balance_tail == (V == 31 || V == 34 || V == 35));
    if constexpr (V >= 32 && V <= 35) static_assert(P::producer == 16 + V%2);
    if constexpr (V >= 36) static_assert(P::producer == Control::producer);
    if constexpr (V > 0) return check_policy<V-1>();
    return true;
}
static_assert(check_policy<40>());
static_assert(W2Policy<40>::overlap && !W2Policy<36>::overlap);
static_assert(!W2Policy<40>::push8 && !W2Policy<40>::split && !W2Policy<40>::double_b);
static_assert(W2Policy<40>::front_waves == W2Policy<36>::front_waves);
static_assert(W2Policy<38>::push8 && W2Policy<39>::push8 && !W2Policy<36>::push8);
static_assert(!W2Policy<38>::split && W2Policy<39>::split);

// AIC fetches routed counts after draining its shared Linear1 work. AIV1 can
// see that metadata earlier. AIV0 starts with both shared phases skipped.
template<bool DecodeRows, bool Tail, bool Producer=false, unsigned Front=0, const auto& Workspace=ws>
Trace replay(unsigned m, unsigned blocks, unsigned core, unsigned ready_after) {
    sched::LinearTaskState state{};
    if constexpr (Producer) state.task_base[2] = state.task_base[3] = ~0u;
    Trace trace;
    bool ready = Producer;
    for (unsigned polls=0; polls<64; ++polls) {
        ready = ready || trace.size() >= ready_after;
        const unsigned available = ready ? blocks : 0;
        Phase phase;
        unsigned task;
        if constexpr (Tail)
            task = sched::take_linear_task<Workspace,true,false,DecodeRows,Candidate::balance_tail>(
                m,available,state,core,phase,ready);
        else if constexpr (Front)
            task = sched::take_linear_task<Workspace,true,false,DecodeRows,false,Front>(
                m,available,state,core,phase,ready);
        else  // Exercise the unchanged four-argument default template too.
            task = sched::take_linear_task<Workspace,true,false,DecodeRows>(
                m,available,state,core,phase,ready);
        if (phase == Phase::kNone) {
            assert(!ready && task == ~0u);
            ready = true;
            continue;
        }
        if (phase == Phase::kDone) {
            assert(ready && task == ~0u);
            return trace;
        }
        assert(ready || phase == Phase::kSharedLinear1);
        if (phase == Phase::kLinear2) {
            // Strip the skipped slots from the scheduled prefix before
            // checking the last required expert for this Linear2 task.
            const bool active = DecodeRows && m>=2 && m<=8 && blocks>=2*Front &&
                Workspace.config.model_hidden==5120 && Workspace.config.w2_lut==layout::kMxFp2Lut;
            assert(state.task_base[0] >= (task/6+1)*6 + (active ? 4*Front : 0));
        }
        trace.emplace_back(phase,task);
    }
    assert(false && "scheduler did not drain");
    return {};
}

template<bool DecodeRows>
void check(unsigned m, unsigned blocks) {
    const bool enabled = DecodeRows && m >= 1 && m <= 8;
    const unsigned s = m ? 1 : 0;
    const unsigned sizes[]{12*blocks,6*blocks,40*s,20*s};
    const unsigned local_n[]{6,3,20,10};
    const unsigned offset[]{20*s,20*s+6*blocks,0,enabled ? 6 : 20*s+9*blocks};
    std::array<std::vector<bool>,4> seen;
    for (unsigned i=0; i<4; ++i) seen[i].resize(sizes[i]);
    std::array<unsigned,32> before{};
    unsigned max_old=0, max_new=0;
    for (unsigned core=0; core<32; ++core) {
        auto old = replay<DecodeRows,false>(m,blocks,core,3);
        const auto aic = replay<DecodeRows,true>(m,blocks,core,3);
        for (unsigned delay : {0,1,2}) {
            const auto aiv1 = replay<DecodeRows,true>(m,blocks,core,delay);
            assert(aic == aiv1); // Includes the local FIX sequence and slot parity.
        }
        if (!enabled) assert(aic == old);
        const bool had_tail = !old.empty() && old.back().first == Phase::kSharedLinear2;
        if (had_tail) old.pop_back();
        Trace routed;
        bool tail=false;
        for (unsigned i=0; i<aic.size(); ++i) {
            const auto [phase,id] = aic[i];
            const unsigned p = unsigned(phase)-1;
            assert(p < 4 && id < sizes[p] && !seen[p][id]);
            seen[p][id] = true;

            // Invert the physical N stripe to recover the domain and local task.
            const unsigned n = local_n[p];
            assert((id/n)%2 == core/16);
            const unsigned local = (id/(2*n))*n + id%n;
            assert((local + offset[p])%16 == core%16);

            if (phase == Phase::kSharedLinear2) {
                // Only this final FIX can be deferred until after the push barrier.
                assert(!tail && i+1 == aic.size());
                tail = true;
                if (enabled) {
                    assert(core%16 >= 6 && 2*core+1 >= m);
                    assert(id == (core/16)*10 + core%16-6);
                }
            } else {
                // All pre-barrier work, including 48-slot ring reuse, is unchanged.
                assert(i < old.size() && aic[i] == old[i]);
                if (phase == Phase::kSharedLinear1) {
                    assert(routed.empty());
                    before[core] += 20;
                } else {
                    routed.push_back(aic[i]);
                    before[core] += 6;
                }
            }
        }
        assert(aic.size() == old.size()+tail);
        if (enabled) assert(tail == (core%16 >= 6));
        // AIV0 uses the default selector and never has to supply shared B.
        const auto aiv0 = replay<DecodeRows,false,true>(m,blocks,core,0);
        assert(aiv0 == routed);
        max_old = std::max(max_old, before[core] + 20*had_tail);
        max_new = std::max(max_new, before[core] + 20*tail);
    }
    for (const auto& phase : seen)
        assert(std::all_of(phase.begin(),phase.end(),[](bool b){return b;}));
    assert(max_new <= max_old);
    if (enabled) {
        // Ten distinct S2 owners per domain. The tenth-lightest core bounds
        // the best achievable peak with S1 and both routed assignments fixed.
        for (unsigned start : {0,16}) {
            std::sort(before.begin()+start, before.begin()+start+16);
            assert(max_new == std::max(before[start+15],before[start+9]+20));
        }
    }
}

template<unsigned V> void check_front(unsigned m, unsigned blocks) {
    constexpr unsigned waves = W2Policy<V>::front_waves;
    const bool active = m >= 2 && m <= 8 && blocks >= 2*waves;
    const unsigned padding = active ? 4*waves : 0;
    const unsigned shared = m ? 20 : 0;
    const unsigned sizes[]{12*blocks,6*blocks,2*shared,shared};
    const unsigned local_n[]{6,3,20,10};
    const unsigned offset[]{shared,shared+6*blocks+padding,0,shared+9*blocks+padding};
    std::array<std::vector<bool>,4> seen;
    for (unsigned p=0;p<4;++p) seen[p].resize(sizes[p]);
    for (unsigned core=0;core<32;++core) {
        const auto aic = replay<true,false,false,waves>(m,blocks,core,3);
        for (unsigned delay : {0,1,2})
            assert((aic == replay<true,false,false,waves>(m,blocks,core,delay)));
        if (!active) assert((aic == replay<true,false>(m,blocks,core,3)));
        if (m == 2) {
            // The front assignment must not leak to other widths or formats.
            assert((replay<true,false,false,waves,narrow>(m,blocks,core,3) ==
                    replay<true,false,false,0,narrow>(m,blocks,core,3)));
            assert((replay<true,false,false,waves,int2>(m,blocks,core,3) ==
                    replay<true,false,false,0,int2>(m,blocks,core,3)));
            assert((replay<false,false,false,waves>(m,blocks,core,3) ==
                    replay<false,false>(m,blocks,core,3)));
        }
        Trace routed;
        for (auto [phase,id] : aic) {
            const unsigned p=unsigned(phase)-1;
            assert(p<4 && id<sizes[p] && !seen[p][id]);
            seen[p][id]=true;
            const unsigned n=local_n[p];
            assert((id/n)%2 == core/16);
            const unsigned local=id/(2*n)*n + id%n;
            // Independent inverse: two complete routed blocks per 12-core
            // wave, then the original cyclic order with a shifted origin.
            if (active && p==0 && local<12*waves)
                assert(core%16 == 4 + local%12);
            else
                assert(core%16 == (offset[p]+local+(p==0 ? padding : 0))%16);
            if (p<2) routed.emplace_back(phase,id);
        }
        assert((routed == replay<true,false,true,waves>(m,blocks,core,0)));
    }
    for (const auto& phase : seen)
        assert(std::all_of(phase.begin(),phase.end(),[](bool b){return b;}));
}

int main() {
    // Any combination of these rank-local schedules can occur in mixed EP8.
    // E=0 covers idle destinations. At M=0 even E=64 is a valid receiver.
    for (unsigned blocks=0; blocks<=64; ++blocks) {
        for (unsigned m=0; m<=9; ++m) check<true>(m,blocks);
        for (unsigned m : {16,32,64}) check<true>(m,blocks);
        check<false>(0,blocks); // auto selects wide on an empty source.
        for (unsigned m : {0,1,2,3,4,5,6,7,8,9,64}) {
            check_front<36>(m,blocks);
            check_front<37>(m,blocks);
            check_front<40>(m,blocks);
            if (m <= 2) {
                check_front<38>(m,blocks);
                check_front<39>(m,blocks);
            }
        }
    }
}
'''


class TestBalance(unittest.TestCase):
    def test_fix_participants(self):
        # Mismatched selection leaves one side waiting for an absent FIX event.
        kernel = (INCLUDE / 'deep_gemm/mega_moe.hpp').read_text()
        for function in ('aic_gemm_pipeline', 'aiv_epilogue_comm'):
            with self.subTest(function=function):
                body = kernel.split('void ' + function + '(', 1)[1]
                args = body.split('sched::take_linear_task<', 1)[1].split('>(', 1)[0]
                self.assertEqual(''.join(args.split()),
                                 'kWorkspace,kLowLatency,kOverlapSharedDispatch,kBalanceDecodeRows,'
                                 'W2Policy<kW2Variant>::balance_tail,W2Policy<kW2Variant>::front_waves')

    def test_shared_tail(self):
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            (tmp / 'deep_gemm').mkdir()
            (tmp / 'deep_gemm/ascend.hpp').touch()
            exe = tmp / 'check'
            subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-I', tmp,
                            '-I', INCLUDE, '-x', 'c++', '-', '-o', exe],
                           input=CHECK, text=True, check=True)
            subprocess.run([exe], check=True, timeout=30)


if __name__ == '__main__':
    unittest.main()
