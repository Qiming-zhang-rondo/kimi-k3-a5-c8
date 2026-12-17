"""Host-only validation of paired single-replay diagnostic capture."""
from contextlib import nullcontext, redirect_stderr
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import regular_cycles as cycles
import regular_report as report
import regular_trace_build as build


def trace(mode=0):
    row = [0] * 32
    row[6], row[7], row[20] = 2, 3, 58
    row[30], row[31] = mode, cycles.MAGIC
    return [[row.copy() for _ in range(32)] for _ in range(8)]


class TestRegularCycles(unittest.TestCase):
    def test_instrument_actual_source(self):
        path = Path(__file__).resolve().parents[1] / 'deepgemm/deep_gemm/include/deep_gemm/mega_moe.hpp'
        source = path.read_text()
        self.assertNotIn('probe_time()', source)
        for mode in build.MODES:
            with self.subTest(mode=mode):
                device = build.instrument(source, mode)
                self.assertIn('probe_store<kWorkspace>', device)
                probes = {'window': 0, 'edges': 4, 'fc2': 4}.get(mode, 3)
                self.assertEqual(device.count('const bool measure = '), probes)
                if mode in ('edges', 'fc2'):
                    # Measure both paths, preserving the original mutually exclusive guards.
                    late = device.split('// Rotate A and B', 1)[1].split('for (uint32_t n_idx', 1)[0]
                    self.assertIn('probe_fence<PIPE_MTE1>();', late)
                    self.assertIn('wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);', late)
                for flag in ('(kL1BFull,', '(kL1BEmpty,', '(kNZFull,', '(kNZEmpty,'):
                    self.assertEqual(source.count(flag), device.count(flag))
                if mode in ('edges', 'fc2'):
                    self.assertIn('probe_fence<PIPE_MTE1>();', device)
                    self.assertIn('wait<PIPE_MTE1, PIPE_MTE2>(ack);', device)

    def test_trace_sample_ownership_and_control(self):
        for mode in ('edges', 'fc2'):
            cores = trace(build.MODES.index(mode))
            for block in cores:
                for i, row in enumerate(block):
                    target = (40 + 7 + (i // 2) % 6 if mode == 'fc2'
                              else 6 + ((i // 2) * 7 + i // 16) % 15)
                    if (i % 2 == 0) == (mode == 'edges'):
                        row[8:11] = [target, 158, 5]
                    else:
                        row[22:25] = [target, 3, 4]
            runs = [dict(variant=k, turn=0, cores=cores) for k in ('w2', 'w4')]
            stats = report.diagnostics([dict(runs=runs)], 1, mode)
            self.assertEqual(stats['w2_AIC_ticks'], dict(n=128, median=153))
            self.assertEqual(stats['w4_AIV0_ticks'], dict(n=128, median=-1))
            with self.assertRaises(ValueError):
                report.diagnostics([dict(runs=runs)], 2, mode)
            cores[7][31][8] += 1
            with self.assertRaises(ValueError):
                cycles.validate(cores, 'w2')

    def test_latency_report_uses_paired_ratios(self):
        def row(w2, w4):
            return dict(graph={k: dict(ep_max_us=[v] * 3, p50_us=v, p95_us=v,
                                      checks_by_order=[[dict(exact=True, max_row_error=0)]*2]*6)
                               for k, v in zip(('w2','w4','w8'), (w2, w4, 200))})
        rows = [row(11, 10), row(90, 100)]
        result = report.performance(rows, 3)
        self.assertEqual(result['P50_wins'], 1)
        self.assertEqual(result['P50_reduction_vs_W4_pct'], 0)
        for i, r in enumerate(rows):
            r.update(seed=123, size=i+2, pattern='uniform', capture_start=i,
                     precision={k: dict(exact=True, max_row_error=0) for k in ('w2','w4','w8')},
                     separate_graph=row(13 if not i else 92, 10 if not i else 100)['graph'],
                     prepare_order=['graph', 'separate_graph'][::-1 if i else 1])
        args = dict(task='perf', sizes=[2,3], seeds=[123], patterns=['uniform'], samples=3, prepare='compare')
        data = dict(meta=dict(args=args, variants=dict(w2='twice4'), input_prepare='fused'), records=rows)
        stats = report.report(data, None)['overall']
        self.assertEqual(stats['fused_vs_separate']['w2']['P50']['saved_us'], 2)
        self.assertEqual(stats['fused_vs_separate']['w4']['P50']['wins'], 0)
        self.assertEqual(stats['separate']['W2_P50_us'], 52.5)
        args['seeds'].append(456)
        rows.extend([dict(r, seed=456, capture_start=r['capture_start'] + 1,
                          prepare_order=r['prepare_order'][::-1]) for r in rows])
        self.assertEqual(report.report(data, None)['overall']['cases'], 4)
        rows[1]['prepare_order'].reverse()
        with self.assertRaises(ValueError):
            report.report(data, None)
        rows[0]['graph']['w2']['p50_us'] += 1
        with self.assertRaises(ValueError):
            report.performance(rows, 3)

    def test_variant_matches_weights_operator_and_report(self):
        self.assertEqual(cycles.parse_args([]).w2_variant, 'paired')
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cycles.parse_args(['--w2-variant', 'mul4_balance'])
        for name in ('paired', 'mul4', 'twice4', 'zip4'):
            args = cycles.parse_args(['--w2-variant', name, '--sizes', '2'])
            torch, dg, weights = MagicMock(), MagicMock(), MagicMock()
            torch.distributed.get_world_size.return_value = 8
            torch.distributed.get_rank.return_value = 1
            dg.get_num_sms.return_value = 32
            dg._C.get_dry_run.return_value = False
            weights.make_weights.return_value = ('routed', 'shared')
            modules = {'torch': torch, 'torch.distributed': torch.distributed, 'torch_npu': MagicMock(),
                       'deep_gemm': dg, 'regular_weights': weights, 'ep8_comm': MagicMock(),
                       'ep8_decode': MagicMock()}
            buffers = {k: MagicMock() for k in cycles.MMA}
            with patch.dict(sys.modules, modules), patch.dict('os.environ', LOCAL_RANK='1'), \
                    patch.object(cycles, 'trace_spec'), patch.object(cycles, 'make_buffers', return_value=buffers), \
                    patch.object(cycles, 'inputs', return_value=('x', 'ids', 'gates', 'counts')), \
                    patch.object(cycles, 'make_op') as make_op, patch.object(cycles, 'profile', return_value=({}, [])):
                cycles.run(args)
            weights.make_weights.assert_called_once_with(1, w2_variant=name)
            for k, buf in buffers.items():
                make_op.assert_any_call(dg, k, buf, 'routed', 'shared', 'x', 'ids', 'gates', w2_variant=name)
            with patch.object(Path, 'read_bytes', return_value=b'ext'), patch.object(Path, 'mkdir'), \
                    patch.object(Path, 'write_text') as write:
                cycles.save(args, dict(mode='window', slots=[''] * 32), [], 'ext.so')
            meta = json.loads(write.call_args.args[0])['meta']
            self.assertEqual(meta['variants'], dict(w2=name, w4='base', w8='base'))
            self.assertEqual(meta['args']['w2_variant'], name)
        self.assertEqual(cycles.VARIANT['w2'], 'paired')

    def test_all_ranks_and_cores_checked(self):
        cycles.validate(trace(), 'w2')
        cycles.validate(trace()[:1], 'zipi', ranks=1)
        with self.assertRaises(ValueError):
            cycles.validate(trace(), 'zipi', ranks=1)
        with self.assertRaises(ValueError):
            cycles.validate(trace()[:1], 'zipi')
        for index, bad in ((31, 0), (20, 57), (6, 0), (7, 0)):
            data = trace()
            data[-1][-1][index] = bad
            with self.assertRaises(ValueError):
                cycles.validate(data, 'w4')
        with self.assertRaises(ValueError):
            cycles.validate(trace()[:-1], 'w2')

    def test_only_replay_timed(self):
        events = []
        start, end, torch, dist, buffer = (MagicMock() for _ in range(5))
        buffer.buffer.__getitem__.return_value.zero_.side_effect = lambda: events.append('clear')
        dist.all_reduce.side_effect = lambda tensor, op: events.append('max')
        torch.npu.Event.side_effect = (start, end)
        start.record.side_effect = lambda: events.append('start')
        end.record.side_effect = lambda: events.append('end')
        end.synchronize.side_effect = lambda: events.append('sync')
        start.elapsed_time.return_value = .1
        torch.tensor.return_value.tolist.return_value = [110., 0.]
        helpers = NS(align=lambda: events.append('align'))
        with patch.dict(sys.modules, {'ep8_decode': helpers}), \
                patch.object(cycles, 'collect', side_effect=lambda *a: events.append('collect')):
            result = cycles.measure(torch, dist, NS(replay=lambda: events.append('replay')), buffer, 'w2', 0)
        self.assertEqual(events, ['clear', 'align', 'start', 'replay', 'end', 'sync', 'max', 'collect'])
        buffer.buffer.__getitem__.assert_called_once_with(slice(None, 8192))
        torch.tensor.assert_called_once_with([100., 0.], device='npu')
        dist.all_reduce.assert_called_once_with(torch.tensor.return_value, op=dist.ReduceOp.MAX)
        self.assertEqual(result['ep_max_us'], 110.)

    def test_profile_order_and_checks(self):
        torch, dist, x, counts = (MagicMock() for _ in range(4))
        dist.get_rank.return_value = 0
        torch.npu.graph.side_effect = lambda graph: nullcontext()
        ops = {k: MagicMock() for k in cycles.MMA}
        buffers = {k: object() for k in ops}
        helpers = NS(align=MagicMock(), check=MagicMock(), clear_routes=MagicMock())
        with patch.dict(sys.modules, {'ep8_decode': helpers}), patch.object(cycles, 'collect'), \
                patch.object(cycles, 'measure', side_effect=lambda *a: a[-2:]):
            _, runs = cycles.profile(torch, dist, ops, buffers, x, counts, 9, 1)
        self.assertEqual(runs, [(k, t) for t in range(9)
                                for k in (('w4', 'w2') if t % 2 == 0 else ('w2', 'w4'))])
        self.assertEqual(helpers.check.call_count, 3 + 2 + 18)
        for op in ops.values():
            self.assertEqual(op.call_args_list[0].args, (torch.zeros_like.return_value,))

    def test_sanitized_output_and_mode(self):
        args = cycles.parse_args(['--output', '/private/raw.json'])
        spec = dict(mode='edges', slots=['name'] * 32)
        records = [dict(runs=[dict(cores=trace(1))])]
        with patch.object(Path, 'read_bytes', return_value=b'extension'), \
                patch.object(Path, 'write_text') as write, patch.object(Path, 'mkdir'):
            cycles.save(args, spec, records, '/private/ext.so')
            text = write.call_args.args[0]
            self.assertNotIn('/private', text)
            self.assertEqual(json.loads(text)['meta']['mode'], 'edges')
            records[0]['runs'][0]['cores'][7][31][30] = 0
            with self.assertRaises(ValueError):
                cycles.save(args, spec, records, '/private/ext.so')


if __name__ == '__main__':
    unittest.main()
