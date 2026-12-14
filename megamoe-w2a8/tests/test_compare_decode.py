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


def fixture():
    args = dict(task='perf', weight_format='mxfp2', transport='hccl', modes=['serial', 'fused'], max_error=0.,
                capacity=4096, samples=3, repeats=8, sizes=[1, 64], seeds=[127], patterns=['uniform'],
                variants=['stripe', 'pair'], compare_burst=True, output='/private/raw')
    meta = dict(args=args, ep=8, low_latency=True, a8='MXFP8', weight_format='mxfp2',
                device='192.0.2.12', extension='/private/extension', revision='secret')
    records = []
    for size in args['sizes']:
        w8 = [15, 45, 24] if size == 1 else [6, 5, 15]
        samples = dict(w8=w8, w2=[10, 20, 30], w2_stripe=[12, 10, 30], w2_pair=[10, 30, 20], w2_burst=[15, 20, 24])
        graph = {k + '_' + mode: dict(ep_max_us=values[:]) for k, values in samples.items() for mode in args['modes']}
        precision = {k: dict(exact=True, max_row_error=0.) for k in graph}
        records.append(dict(size=size, seed=127, pattern='uniform', precision=precision, graph=graph))
    return dict(meta=meta, records=records)


class TestCompare(unittest.TestCase):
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
