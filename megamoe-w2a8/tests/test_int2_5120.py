"""Exercise the H5120 job plan and handoff without a device."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import int2_5120 as job


def fixture(args):
    fmt = args['weight_format']
    mma, values, fp4 = job.FORMATS[fmt]
    meta = dict(args=dict(args, compare_burst=False), revision='a' * 40, extension_sha256='b' * 64,
                source_id='c' * 64, a8='MXFP8', ep=8, low_latency=True,
                dimensions=job.decode_dimensions(5120), weight_format=fmt, mma_type=mma,
                codebook=dict(zip(('00', '01', '10', '11'), values)),
                w4_mma_type='fp8xfp4+fp8xfp4', w4_e2m1_codes=fp4)
    labels = [prefix + '_' + mode for mode in args['modes']
              for prefix in ['w8', 'w4', 'w2'] + ['w2_' + v for v in args['variants']]]
    exact = dict(exact=True, max_row_error=0.)
    latency = dict(p50_us=10., p95_us=10.)
    times = [10.] * args['samples']
    rows = []
    for m, seed, pattern in job.product(args['sizes'], args['seeds'], args['patterns']):
        row = dict(size=m, seed=seed, pattern=pattern, counts=[m * 8] * 12 + [0] * 500,
                   max_expert_rows=m * 8, idle_experts=500, precision=dict.fromkeys(labels, exact))
        if 'auto' in args['variants']:
            row['auto_by_rank'] = ['balance' if 5 <= m <= 8 else 'paired' if 2 <= m <= 4 else 'mask' if m <= 64 else 'table' if m < 512 else 'wide'] * 8
        if args['task'] == 'precision':
            row['projection'] = dict.fromkeys(('torch.float32', 'torch.bfloat16'), exact)
        elif args['measure_core']:
            ep = dict.fromkeys(('prepare', 'core', 'output', 'total'), dict(us=times, **latency))
            row['phases'] = dict(precision=row['precision'], timings=dict.fromkeys(labels, dict(ep_max=ep)),
                                 operator=dict.fromkeys(labels, dict(timed=exact, ep_max_us=times, **latency)))
        else:
            row['graph'] = dict.fromkeys(labels, dict(timed=exact, replay=exact, ep_max_us=times, **latency))
        rows.append(row)
    return dict(meta=meta, records=rows)


class TestInt2Task(unittest.TestCase):
    def test_plan_and_numeric_bundle(self):
        jobs = dict(job.plan())
        self.assertEqual(len(jobs), 6)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'raw.json').write_text('local only')
            for name, args in jobs.items():
                cmd = job.command(name, args, folder)
                self.assertEqual(cmd[cmd.index('--hidden-size')+1], '5120')
                self.assertIn('--compare-w4', cmd)
                self.assertEqual('--measure-core' in cmd, name.endswith('-phases'))
                self.assertEqual('auto' in cmd, name.startswith('mxfp2-'))
                self.assertIn('bits', cmd)
                with gzip.open(folder / (name + '.share.json.gz'), 'wt') as out:
                    json.dump(fixture(args), out)
            with zipfile.ZipFile(job.pack(folder)) as archive:
                self.assertEqual(set(archive.namelist()), {'summary.json'} | {n+'.share.json.gz' for n in jobs})
                reports = json.loads(archive.read('summary.json'))['reports']
                self.assertEqual(reports['int2-phases']['scope'], 'operator')
                first = reports['int2-phases']['timings'][0]['graph']['w2_bits_fused']
                self.assertEqual(first['vs_w4_fused']['p50_speedup'], 1.)

    def test_reject_incomplete_or_wrong_job(self):
        args = dict(job.plan())['int2-phases']
        for change in (lambda d: d['meta']['args'].update(hidden_size=3072),
                       lambda d: d['meta'].update(weight_format='mxfp2'),
                       lambda d: d['records'].pop(),
                       lambda d: d['records'][0]['phases']['operator'].pop('w4_fused'),
                       lambda d: d['records'][0]['phases']['operator']['w2_bits_fused']['ep_max_us'].pop(),
                       lambda d: d['records'][0]['phases']['timings']['w8_fused']['ep_max']['core'].update(p50_us=2.)):
            data = fixture(args)
            change(data)
            with self.assertRaises(ValueError):
                job.validate(data, args, {})


if __name__ == '__main__':
    unittest.main()
