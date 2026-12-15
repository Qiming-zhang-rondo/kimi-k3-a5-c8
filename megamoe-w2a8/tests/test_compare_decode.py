"""Synthetic ep8_decode.py records, no runtime or device dependencies."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

SCRIPT = Path(__file__).with_name('compare_decode.py')
spec = importlib.util.spec_from_file_location('compare_decode', SCRIPT)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class TestCaptureOrders(unittest.TestCase):
    def test_positions(self):
        orders = tool.capture_orders(['auto', 'frontpipe256'], 120)
        self.assertEqual(len({tuple(order) for order in orders}), 6)
        for col in ('w4_fused', 'w2_auto_fused', 'w2_frontpipe256_fused'):
            self.assertEqual(sorted(row.index(col) for row in orders), [1, 1, 2, 2, 3, 3])
        for variants, n in [(['auto'], 120), (['auto', 'auto'], 120),
                            (['front2', 'front3'], 120), (['auto', 'frontpipe256'], 18)]:
            with self.assertRaises(ValueError):
                tool.capture_orders(variants, n)


def fixture(compare_w4=False):
    args = dict(task='perf', weight_format='mxfp2', transport='hccl', modes=['serial', 'fused'], max_error=0.,
                capacity=4096, samples=3, repeats=8, sizes=[1, 64], seeds=[127], patterns=['uniform'],
                variants=['stripe', 'pair'], compare_burst=True, output='/private/raw')
    meta = dict(args=args, ep=8, low_latency=True, a8='MXFP8', weight_format='mxfp2',
                device='192.0.2.12', extension='/private/extension', revision='secret')
    if compare_w4:
        args.update(compare_w4=True)
        meta.update(w4_mma_type='fp8xfp4+fp8xfp4', w4_e2m1_codes=[1, 4, 9, 12])
    records = []
    for size in args['sizes']:
        w8 = [15, 45, 24] if size == 1 else [6, 5, 15]
        samples = dict(w8=w8, w2=[10, 20, 30], w2_stripe=[12, 10, 30], w2_pair=[10, 30, 20], w2_burst=[15, 20, 24])
        if compare_w4:
            samples['w4'] = [20, 60, 24] if size == 1 else [10, 12, 20]
        graph = {k + '_' + mode: dict(ep_max_us=values[:]) for k, values in samples.items() for mode in args['modes']}
        precision = {k: dict(exact=True, max_row_error=0.) for k in graph}
        records.append(dict(size=size, seed=127, pattern='uniform', precision=precision, graph=graph))
    return dict(meta=meta, records=records)


def rotated_fixture():
    data = fixture(compare_w4=True)
    meta = data['meta']
    meta['dimensions'] = tool.decode_dimensions(5120)
    args = meta['args']
    args.update(hidden_size=5120, modes=['fused'], samples=12, sizes=[2, 3, 4, 5, 6, 7, 8],
                seeds=[127, 542], variants=['auto', 'frontpipe256'], compare_burst=False,
                rotate_captures=True)
    middle = ['w4_fused', 'w2_auto_fused', 'w2_frontpipe256_fused']
    orders = args['crossover_orders'] = [
        ['w8_fused', *(middle[i] for i in indices), 'w2_fused']
        for indices in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))]
    scale = dict(w8_fused=6, w4_fused=5, w2_fused=7, w2_auto_fused=4.5, w2_frontpipe256_fused=4)
    exact = dict(exact=True, max_row_error=0.)
    records = data['records'] = []
    for seed_idx, seed in enumerate(args['seeds']):
        for size_idx, size in enumerate(args['sizes']):
            start = (seed_idx + size_idx) % 6
            graph = {}
            for label, factor in scale.items():
                # Each capture contributes one forward and one reverse sample.
                # Assign a fixed cost to each graph position and replay direction.
                times = [factor * (20 + order.index(label) + reverse)
                         for order in orders[start:] + orders[:start] for reverse in (0, 1)]
                ordered = sorted(times)
                graph[label] = dict(ep_max_us=times, p50_us=(ordered[5] + ordered[6]) / 2,
                                    p95_us=ordered[-1], replay=exact.copy(), timed=exact.copy(),
                                    checks_by_order=[[exact.copy(), exact.copy()] for _ in orders])
            records.append(dict(size=size, seed=seed, pattern='uniform', capture_start=start,
                                precision={k: exact.copy() for k in graph}, graph=graph))
    return data


class TestRotatedCompare(unittest.TestCase):
    def test_two_seeds_full_rotation(self):
        data = rotated_fixture()
        self.assertEqual([r['capture_start'] for r in data['records']],
                         [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1])
        result = tool.compare(json.loads(json.dumps(data)))
        self.assertEqual(len(result['cases']), 14)
        self.assertEqual(result['crossover_orders'], data['meta']['args']['crossover_orders'])
        self.assertEqual(result['samples_per_order'], 2)
        self.assertEqual([r['capture_start'] for r in result['cases']], [r['capture_start'] for r in data['records']])
        for graph, n in [(result['overall'], 168)] + [(case['graph'], 12) for case in result['cases']]:
            candidate = graph['w2_frontpipe256_fused']
            self.assertEqual((candidate['p50_us'], candidate['p95_us']), (90, 96))
            for base, ratio in [('w4_fused', 1.25), ('w2_auto_fused', 1.125)]:
                stats = candidate['vs_' + base]
                self.assertEqual((stats['pairs'], stats['wins']), (n, n))
                self.assertEqual(stats['p50_speedup'], ratio)

    def test_reject_wrong_rotation(self):
        for name, change in (
                ('absent', lambda a: a.pop('crossover_orders')),
                ('duplicate', lambda a: a['crossover_orders'].__setitem__(2, a['crossover_orders'][1])),
                ('reordered', lambda a: a['crossover_orders'].reverse()),
                ('missing W4', lambda a: a.update(compare_w4=False)),
                ('wrong mode', lambda a: a.update(modes=['serial'])),
                ('odd samples per order', lambda a: a.update(samples=18))):
            with self.subTest(name=name):
                data = rotated_fixture()
                change(data['meta']['args'])
                with self.assertRaisesRegex(ValueError, 'capture'):
                    tool.compare(data)
        for name, change in (('missing', lambda r: r.pop('capture_start')),
                             ('wrong start for second seed', lambda r: r.update(capture_start=0))):
            with self.subTest(name=name):
                data = rotated_fixture()
                change(data['records'][7])
                with self.assertRaisesRegex(ValueError, 'starting order'):
                    tool.compare(data)

    def test_reject_incomplete_or_inexact_rotated_checks(self):
        for name, change in (
                ('missing checks', lambda g: g['w8_fused'].pop('checks_by_order')),
                ('missing order', lambda g: g['w2_fused']['checks_by_order'].pop()),
                ('missing timed check', lambda g: g['w2_auto_fused']['checks_by_order'][3].pop()),
                ('inexact replay', lambda g: g['w4_fused']['checks_by_order'][0][0].update(exact=False)),
                ('timed error', lambda g: g['w2_frontpipe256_fused']['checks_by_order'][4][1].update(max_row_error=1e-9))):
            with self.subTest(name=name):
                data = rotated_fixture()
                change(data['records'][-1]['graph'])
                with self.assertRaisesRegex(ValueError, 'rotated replay'):
                    tool.compare(data)
        data = rotated_fixture()
        data['records'][-1]['graph']['w2_auto_fused']['ep_max_us'].pop()
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            tool.compare(data)


class TestCompare(unittest.TestCase):
    def test_decode_controls_same_mode(self):
        data = fixture(True)
        args = data['meta']['args']
        args.update(hidden_size=5120, patterns=['zero'])
        data['meta']['dimensions'] = tool.decode_dimensions(5120)
        timings = {'auto': [12, 18, 24], 'mul4': [6, 9, 12], 'twice4': [8, 12, 16]}
        args['variants'].extend(timings)
        for row in data['records']:
            row['pattern'] = 'zero'
            for mode in args['modes']:
                for variant, samples in timings.items():
                    label = f'w2_{variant}_{mode}'
                    row['graph'][label] = dict(ep_max_us=samples)
                    row['precision'][label] = dict(exact=True, max_row_error=0.)
        result = tool.compare(data)
        for graph in (result['overall'], result['cases'][0]['graph']):
            mul = graph['w2_mul4_fused']
            twice = graph['w2_twice4_fused']
            self.assertEqual(mul['vs_w2_auto_fused']['median_speedup'], 2.)
            self.assertEqual(twice['vs_w2_auto_fused']['p50_speedup'], 1.5)
            self.assertEqual(twice['vs_w2_mul4_fused']['median_speedup'], .75)
            self.assertIn('vs_w4_fused', twice)
            self.assertNotIn('vs_w2_auto_serial', mul)
        # A standalone trial is valid even when neither other control ran.
        trial = tool.metrics({'w8_serial': [4], 'w2_serial': [3], 'w2_twice4_serial': [2]})
        self.assertNotIn('vs_w2_auto_serial', trial['w2_twice4_serial'])

    def test_frontpipe_single_row(self):
        tool.validate_decode_variants(['auto', 'frontpipe256'], 'mxfp2', 5120, [1, 2, 8])
        for variants, sizes in [(['frontpipe256'], [0]), (['front2', 'frontpipe256'], [1])]:
            with self.assertRaises(ValueError):
                tool.validate_decode_variants(variants, 'mxfp2', 5120, sizes)

    def test_front_vs_original_paired(self):
        t = tool.metrics({'w8_fused': [10], 'w2_fused': [12], 'w2_auto_fused': [8],
                          'w2_paired_fused': [9], 'w2_front3_fused': [8.5]})
        self.assertEqual(t['w2_auto_fused']['vs_w2_paired_fused']['p50_speedup'], 9 / 8)
        self.assertEqual(t['w2_front3_fused']['vs_w2_auto_fused']['p50_speedup'], 8 / 8.5)
        for variant in ('front2', 'front3', 'push8', 'direct8', 'frontpipe256'):
            tool.validate_decode_variants([variant], 'mxfp2', 5120, [2])
            if variant in ('front2', 'front3', 'frontpipe256'):
                tool.validate_decode_variants([variant], 'mxfp2', 5120, list(range(2, 9)))
            else:
                with self.assertRaisesRegex(ValueError, 'push8'):
                    tool.validate_decode_variants(['front2', variant], 'mxfp2', 5120, [2, 3])
            for fmt, h, sizes in [('int2', 5120, [2]), ('mxfp2', 5120, [2, 9]), ('mxfp2', 3072, [2])]:
                with self.assertRaisesRegex(ValueError, 'front2'):
                    tool.validate_decode_variants([variant], fmt, h, sizes)

    def test_direct_controls(self):
        for mode in ('fused', 'stream', 'serial'):
            labels = {'w8': 12, 'w4': 10, 'w2': 11, 'w2_auto': 9, 'w2_front2': 9, 'w2_push8': 8.5, 'w2_direct8': 8, 'w2_frontpipe256': 7.5}
            stats = tool.metrics({f'{k}_{mode}': [v] for k, v in labels.items()})
            pipe = stats[f'w2_frontpipe256_{mode}']
            for name in ('w2_auto', 'w2_front2', 'w4'):
                self.assertAlmostEqual(pipe[f'vs_{name}_{mode}']['p50_speedup'], labels[name] / 7.5)
            trial = stats[f'w2_direct8_{mode}']
            for name in ('w2_auto', 'w2_front2', 'w2_push8', 'w4'):
                self.assertEqual(trial[f'vs_{name}_{mode}']['p50_speedup'], labels[name] / 8)
            self.assertEqual(trial[f'vs_w4_{mode}']['gap_us'], 0)
            self.assertNotIn(f'vs_w2_direct8_{mode}', stats[f'w2_push8_{mode}'])

    def test_reject_bad_mul_configuration(self):
        for variant in ('mul4', 'twice4'):
            for fmt, hidden, sizes in (('int2', 5120, [1]), ('mxfp2', 3072, [1]), ('mxfp2', 5120, [1, 65])):
                with self.subTest(variant=variant, fmt=fmt, hidden=hidden, sizes=sizes):
                    meta = fixture()['meta']
                    meta['weight_format'] = fmt
                    meta['args'].update(variants=[variant], weight_format=fmt, hidden_size=hidden, sizes=sizes)
                    with self.assertRaisesRegex(ValueError, 'mul4'):
                        tool.manifest(meta)

    def test_distinct_model_and_routed_widths(self):
        data = fixture(True)
        data['meta']['args']['hidden_size'] = 5120
        dims = data['meta']['dimensions'] = tool.decode_dimensions(5120)
        self.assertEqual(dims['shared_hidden'], 5120)
        self.assertEqual(dims['routed_hidden'], 1536)
        tool.compare(data)
        for key in ('model_hidden', 'shared_hidden', 'routed_hidden', 'shared_intermediate_hidden'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'dimensions'):
                data['meta']['dimensions'] = dict(dims, **{key: 3072})
                tool.compare(data)

    def test_paired_ratios_and_thresholds(self):
        result = tool.compare(fixture())
        graph = result['cases'][0]['graph']
        self.assertEqual(graph['w8_fused'], dict(p50_us=24, p95_us=45))
        stripe = graph['w2_stripe_fused']
        self.assertEqual(stripe['vs_w8_fused']['median_speedup'], 1.25)  # P50 ratio is 2
        self.assertEqual(stripe['vs_w2_fused']['wins'], 1)  # A tie is not a win
        pair = graph['w2_pair_serial']['vs_w8_serial']
        self.assertEqual((pair['median_speedup'], pair['ge_1p2x'], pair['ge_1p5x']), (1.5, 3, 2))
        overall = result['overall']['w2_stripe_fused']['vs_w8_fused']
        self.assertEqual((overall['pairs'], overall['win_rate'], overall['median_speedup']), (6, 2/6, .65))
        self.assertEqual((overall['cases_ge_1p2x'], overall['cases_ge_1p5x']), (1, 0))
        self.assertEqual(overall['regressions'], [dict(size=64, seed=127, pattern='uniform', speedup=.5)])

    def test_legacy_burst_without_variants(self):
        data = fixture()
        del data['meta']['args']['variants']
        for record in data['records']:
            for field in ('graph', 'precision'):
                record[field] = {k: v for k, v in record[field].items() if not k.startswith(('w2_stripe_', 'w2_pair_'))}
        self.assertIn('vs_w2_serial', tool.compare(data)['overall']['w2_burst_serial'])

    def test_w4_p50_target_distinct_from_paired_ratios(self):
        result = tool.compare(fixture(True))
        graph = result['cases'][0]['graph']
        self.assertEqual(graph['w4_fused'], dict(p50_us=24, p95_us=60))
        self.assertIn('vs_w4_serial', graph['w2_serial'])
        stripe = graph['w2_stripe_fused']['vs_w4_fused']
        self.assertEqual(stripe['p50_speedup'], 2)
        self.assertEqual(stripe['median_speedup'], 20 / 12)
        self.assertEqual(stripe['ge_2x'], 1)
        overall = result['overall']['w2_stripe_fused']['vs_w4_fused']
        self.assertEqual((overall['cases_p50_ge_2x'], overall['cases_ge_2x']), (1, 0))
        self.assertEqual(overall['min_case_p50_speedup'], 1)

    def test_w4_rejects_mixed_or_nonexact_comparisons(self):
        for change in (lambda d: d['meta']['args'].update(compare_w4=False),
                       lambda d: d['meta'].pop('w4_mma_type'),
                       lambda d: d['meta'].update(w4_mma_type='fp4xfp4+fp4xfp4'),
                       lambda d: d['meta']['w4_e2m1_codes'].reverse(),
                       lambda d: d['records'][0]['graph'].pop('w4_serial'),
                       lambda d: d['records'][1]['precision']['w4_fused'].update(exact=False)):
            data = fixture(True)
            change(data)
            with self.assertRaises(ValueError):
                tool.compare(data)

    def test_w4_twenty_percent_latency_target(self):
        data = fixture(True)
        for record, w4, w2 in zip(data['records'], ([120, 120, 150], [250, 250, 300]),
                                  ([100, 100, 180], [190, 200, 210])):
            record['graph']['w4_fused']['ep_max_us'] = w4
            record['graph']['w2_fused']['ep_max_us'] = w2
        result = tool.compare(data)
        first, second = (c['graph']['w2_fused']['vs_w4_fused'] for c in result['cases'])
        self.assertEqual((first['p50_speedup'], first['gap_us']), (1.2, 4))
        self.assertEqual((second['p50_speedup'], second['gap_us']), (1.25, 0))
        self.assertAlmostEqual(first['p50_reduction_pct'], 100 / 6)
        self.assertEqual(second['p50_reduction_pct'], 20)
        self.assertEqual((first['p95_reduction_pct'], second['p95_reduction_pct']), (-20, 30))
        overall = result['overall']['w2_fused']['vs_w4_fused']
        self.assertEqual((overall['cases_ge_1p2x'], overall['cases_p50_reduction_ge_20pct']), (2, 1))
        self.assertAlmostEqual(overall['median_case_p50_reduction_pct'], (100 / 6 + 20) / 2)
        self.assertEqual(overall['median_case_p95_reduction_pct'], 5)
        self.assertNotEqual(overall['median_case_p50_reduction_pct'], overall['p50_reduction_pct'])
        self.assertEqual(result['overall']['w2_serial']['vs_w4_serial']['cases_p50_reduction_ge_20pct'], 0)
        self.assertLess(result['cases'][0]['graph']['w2_stripe_fused']['vs_w4_fused']['gap_us'], 0)
        self.assertNotIn('gap_us', result['overall']['w2_fused']['vs_w8_fused'])

    def test_w4_ten_percent_latency_target(self):
        data = fixture(True)
        for record, w2 in zip(data['records'], (90, 91)):
            record['graph']['w4_fused']['ep_max_us'] = [100] * 3
            record['graph']['w2_fused']['ep_max_us'] = [w2] * 3
        result = tool.compare(data)
        overall = result['overall']['w2_fused']['vs_w4_fused']
        self.assertEqual(overall['cases_p50_reduction_ge_10pct'], 1)
        self.assertEqual(overall['cases_p50_reduction_ge_20pct'], 0)
        self.assertEqual(overall['median_case_gap_10pct_us'], .5)
        self.assertIn('>=10% in 1/2 cases', tool.w4_summary(overall, 2))
        self.assertNotIn('gap_10pct_us', result['overall']['w2_fused']['vs_w8_fused'])

    def test_w4_cli_summary(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / 'raw.json'
            src.write_text(json.dumps(fixture(True)))
            proc = subprocess.run([sys.executable, '-B', '-I', '-S', str(SCRIPT), str(src)],
                                  capture_output=True, text=True, check=True)
            self.assertIn('w2_stripe_fused vs w4_fused P50 latency down >=20% in 1/2 cases, '
                          'median case reduction P50 +25.00%, P95 +0.00%', proc.stdout)

    def test_replay_and_timed_checks(self):
        data = fixture()
        result = data['records'][0]['graph']['w2_fused']
        result['replay'] = dict(exact=True, max_row_error=0.)
        with self.assertRaises(ValueError):
            tool.compare(data)
        result['timed'] = result['replay'].copy()
        tool.compare(data)
        result['timed']['exact'] = False
        with self.assertRaises(ValueError):
            tool.compare(data)

    def test_w2_parent_controls(self):
        parents = dict(fix='combo', dispatch='combo', reduce='combo', send='peer', early='combo', comm='peer')
        names = ['w8', 'w2', 'w2_combo', 'w2_peer'] + ['w2_' + key for key in parents]
        graph = tool.metrics({name + '_stream': [1, 2, 3] for name in names})
        for name, parent in parents.items():
            self.assertIn(f'vs_w2_{parent}_stream', graph[f'w2_{name}_stream'])

    def test_incomplete_or_inexact(self):
        data = fixture()
        data['meta']['args']['max_error'] = 1e-6
        with self.assertRaises(ValueError):
            tool.compare(data)
        for change in (lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                       lambda rows: rows[0]['graph'].pop('w2_fused'),
                       lambda rows: rows[1]['precision'].pop('w2_stripe_serial'),
                       lambda rows: rows[0]['graph']['w8_fused']['ep_max_us'].pop(),
                       lambda rows: rows[0]['precision']['w2_fused'].update(exact=False),
                       lambda rows: rows[1]['precision']['w2_pair_serial'].update(max_row_error=1e-10),
                       lambda rows: rows[1]['graph']['w2_serial'].update(p50_us=1)):
            data = fixture()
            change(data['records'])
            with self.assertRaises(ValueError):
                tool.compare(data)
        for invalid in (0, -1, True, None, float('nan'), float('inf')):
            data = fixture()
            data['records'][0]['graph']['w8_serial']['ep_max_us'][2] = invalid
            with self.assertRaises(ValueError):
                tool.compare(data)

    def test_cli_redaction_and_failure(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / 'raw.json'
            src.write_text(json.dumps(fixture()))
            cmd = [sys.executable, '-B', '-I', '-S', str(SCRIPT), str(src)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            output = src.with_suffix('.summary.json')
            for secret in ('secret', '/private/', '192.0.2.12'):
                self.assertNotIn(secret, output.read_text() + proc.stdout + proc.stderr)
            output.unlink()
            src.write_text('{"performance_summary": {}}')
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
