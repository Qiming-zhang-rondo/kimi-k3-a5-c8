"""CPU checks for the copied scheduler. No CANN or torch imports."""
import json
import os
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory
import unittest

import regular_schedule_trial as trial


# Compile the real scheduler. The CPU model can check dependency cycles
# between tasks, but cannot test device progress, memory ordering or timing.
MODEL = r'''
#include <algorithm>
#include <array>
#include <cassert>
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
using P = sched::BlockPhase;
using Tasks = std::vector<std::pair<P, unsigned>>;
constexpr layout::Workspace w2{{8,160,1,4096,8,5120,1536,false,false,false,false,false,layout::kMxFp2Lut}};
constexpr layout::Workspace w4{{8,160,1,4096,8,5120,1536}};
constexpr layout::Workspace w8{{8,160,1,4096,8,5120,1536,false,false,false,true}};
static_assert(W2Policy<33>::producer == 17 && W2Policy<33>::front_waves == 0);

template<const auto& ws, bool trial>
Tasks replay(unsigned m, unsigned blocks, unsigned core, bool ready, bool producer=false) {
    sched::LinearTaskState state{};
    if (producer) state = {{0,0,~0u,~0u}};
    Tasks tasks;
    for (;;) {
        P phase;
        unsigned id = sched::take_linear_task<ws,true,false,false,false,0,trial>(
            m, ready ? blocks : 0, state, core, phase, ready);
        if (phase == P::kNone) {
            assert(!ready);
            ready = true;
            continue;
        }
        if (phase == P::kDone) return tasks;
        tasks.emplace_back(phase, id);
        assert(tasks.size() < 160);
    }
}

// Construct the desired owner sequence independently from the scheduler.
std::vector<unsigned> owners(unsigned n, unsigned shared, bool active) {
    std::vector<unsigned> order;
    for (unsigned i=0; i<n; ++i) order.push_back((i+6*shared)%16);
    if (active && STABLE) {
        std::stable_partition(order.begin(), order.begin()+min(n,32u), [](unsigned c){return c>=6;});
    } else if (active) {
        for (unsigned i=0; i<n; ++i) order[i] = i<20 ? 6+i%10 : (i-20)%16;
    }
    return order;
}

void verify(unsigned m, unsigned blocks) {
    const bool active = m>=1 && m<=8 && blocks<=20;
    const unsigned shared = (m+255)/256;
    const auto owner = owners(6*blocks, shared, active);
    const unsigned limit[] = {0,12*blocks,20*blocks,12*shared,20*shared};
    unsigned seen[5][20*65]{};
    std::array<Tasks,32> schedule;
    for (unsigned c=0; c<32; ++c) {
        auto& tasks = schedule[c];
        tasks = replay<w2,true>(m,blocks,c,false);
        assert((tasks == replay<w2,true>(m,blocks,c,true)));
        const auto base = replay<w2,false>(m,blocks,c,true);
        assert((base == replay<w4,true>(m,blocks,c,true)));
        assert((base == replay<w8,true>(m,blocks,c,true)));
        if (!active) assert(tasks == base);
        if (STABLE) assert(tasks.size() == base.size());
        Tasks routed, unchanged, expected;
        int last[5] = {-1,-1,-1,-1,-1};
        for (auto [phase,id] : tasks) {
            unsigned p = static_cast<unsigned>(phase), width = p%2 ? 12 : 20;
            assert(id<limit[p] && (id%width)/(width/2) == c/16);
            assert(++seen[p][id] == 1 && int(id)>last[p]);
            last[p] = id;
            if (p<=2) routed.emplace_back(phase,id);
            if (phase==P::kLinear1)
                assert(owner[(id/12)*6+id%6] == c%16);
            else
                unchanged.emplace_back(phase,id);
        }
        for (auto task : base) if (task.first != P::kLinear1) expected.push_back(task);
        assert(unchanged == expected);
        assert((routed == replay<w2,true>(m,blocks,c,true,true)));
    }
    for (unsigned p=1; p<=4; ++p)
        for (unsigned j=0; j<limit[p]; ++j) assert(seen[p][j]==1);
    // The trial fits in a single activation ring. Block each FC2 task
    // until all twelve matching FC1 tasks across both domains retire.
    if (!active) return;
    unsigned pc[32]{}, done[21]{};
    for (;;) {
        unsigned pending=0, advanced=0;
        for (unsigned c=0; c<32; ++c) if (pc[c]<schedule[c].size()) {
            auto [phase,id] = schedule[c][pc[c]];
            ++pending;
            if (phase==P::kLinear2 && done[id/20]!=12) continue;
            if (phase==P::kSharedLinear2 && done[20]!=12) continue;
            if (phase==P::kLinear1) ++done[id/12];
            if (phase==P::kSharedLinear1) ++done[20];
            ++pc[c];
            ++advanced;
        }
        if (!pending) break;
        assert(advanced);
    }
}

int main() {
    for (unsigned m : {0,1,2,3,4,5,6,7,8,9,64,257})
        for (unsigned b=0; b<=65; ++b) verify(m,b);
}
'''


class TestRegularScheduleTrial(unittest.TestCase):
    def test_reject_invalid_target_and_mode(self):
        with TemporaryDirectory() as work:
            fresh = Path(work) / 'new'
            for folder, mode in ((Path(work), 'front2'), (trial.ROOT / '.run' / 'child', 'stable2'),
                                 (fresh, 'unsupported')):
                with self.assertRaises(ValueError):
                    trial.generate(folder, mode)
            self.assertFalse(fresh.exists())

    def test_copied_schedulers(self):
        marker = trial.ROOT / trial.MARKER
        if (trial.ROOT / 'regular_trace.json').exists():
            self.skipTest('Separate diagnostic build')
        # A trial tree can also run its own CPU checks without nesting copies.
        modes = [json.loads(marker.read_text())['mode']] if marker.exists() else trial.MODES
        original = {p: (trial.ROOT/p).read_bytes() for p in (trial.KERNEL, trial.SCHED, trial.HOST, trial.REPORT)}
        for mode in modes:
            with self.subTest(mode=mode), TemporaryDirectory() as work:
                temp = Path(work)
                root = trial.ROOT if marker.exists() else temp / mode
                if root != trial.ROOT:
                    trial.generate(root, mode)
                    self.assertFalse((root / '.run').exists())
                    self.assertFalse(list((root / 'deepgemm').rglob('*.so')))
                self.assertEqual(json.loads((root / trial.MARKER).read_text()),
                                 dict(mode=mode, w2_variant='twice4'))
                self.assertTrue((root / 'run.sh').is_file())
                kernel = (root / trial.KERNEL).read_text()
                self.assertEqual(kernel.count('::front_waves, kW2Variant == 33>('), 2)
                self.assertEqual(kernel.count('false, kFrontWaves, kVariant == 17>('), 1)
                self.assertIn('false,FrontWaves,Variant==17>(', (root / trial.HOST).read_text())
                report = runpy.run_path(str(root / trial.REPORT))
                for variant in ('paired', 'mul4', 'twice4'):
                    out = temp / 'out.json'
                    args = report['parse_args'](['--w2-variant', variant, '--output', str(out)])
                    report['write_results'](args, [], root / trial.KERNEL)
                    meta = json.loads(out.read_text())['meta']
                    self.assertEqual(meta.get('schedule_trial'), mode if variant == 'twice4' else None)
                (temp / 'deep_gemm').mkdir()
                (temp / 'deep_gemm/ascend.hpp').touch()
                exe = temp / 'scheduler'
                subprocess.run([os.getenv('CXX', 'c++'), '-std=c++20', '-O2', '-x', 'c++',
                                '-I', str(temp), '-I', str(root / trial.INCLUDE.parent),
                                f'-DSTABLE={int(mode == "stable2")}', '-o', str(exe), '-'],
                               input=MODEL, text=True, check=True, timeout=90)
                subprocess.run([str(exe)], cwd=temp, check=True, timeout=15)
        for path, before in original.items():
            self.assertEqual(before, (trial.ROOT / path).read_bytes())


if __name__ == '__main__':
    unittest.main()
