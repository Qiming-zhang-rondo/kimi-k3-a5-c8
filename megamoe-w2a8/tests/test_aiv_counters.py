"""CPU-only checks for per-block AIV selection and numeric exports."""
import csv
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import aiv_counters as counters


class TestAivCounters(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name)
        self.export = self.parent / 'OPPROF_private_name'
        self.export.mkdir()
        self.write('OpBasicInfo.csv', [
            ['Op Name', 'Task Duration(us)', 'Block Dim', 'Mix Block Dim', 'Pid'],
            ['private_w2_aiv_probe_impl', '95.956345', 32, 64, 123456789],
        ])
        tables = {
            'PipeUtilization.csv': ['aiv_vec_ratio', 'aiv_scalar_ratio', 'aiv_mte2_ratio', 'aiv_mte3_ratio'],
            'Memory.csv': ['read_main_memory_datas(KB)', 'aiv_mte3_instructions'],
            'MemoryUB.csv': ['aiv_ub_read_bw_vector(GB/s)', 'aiv_ub_write_bw_vector(GB/s)'],
        }
        for name, fields in tables.items():
            data = []
            for block in range(32):
                data.append([block, 'cube0', 'NA', *['NA'] * len(fields)])
                # Alternate which slot does work. No dependency on the string "vector0".
                for slot in range(2):
                    active = block % 2 == slot
                    values = {
                        'PipeUtilization.csv': [.95, .09, .93, .96],
                        'Memory.csv': [3456.25, 219],
                        'MemoryUB.csv': [34 + block, 137],
                    }[name]
                    data.append([block, f'private_vector_{slot}', 50 + block if active else .25,
                                 *(values if active else [0] * len(fields))])
            if name == 'Memory.csv':
                data.reverse()
            self.write(name, [['block_id', 'sub_block_id', 'aiv_time(us)', *fields], *data])

    def write(self, name, rows):
        with (self.export / name).open('w', encoding='utf-8-sig', newline='') as out:
            csv.writer(out).writerows([*row, ''] for row in rows)

    def test_count_both_producers(self):
        report = counters.summarize(self.export, dual=True)
        self.assertEqual(report['active_aivs'], 64)
        self.assertEqual(report['aiv_time_us']['min'], .25)
        self.assertEqual(report['gm_read_total_kib'], 110600)
        self.assertEqual(report['mte3_instructions']['median'], 109.5)

    def test_numeric_summary_and_cli(self):
        report = counters.summarize(self.export)
        self.assertEqual(report['active_aivs'], 32)
        self.assertEqual(report['task_duration_us'], 95.956345)
        self.assertEqual(report['aiv_time_us'], dict(median=65.5, min=50, max=81))
        self.assertEqual(report['gm_read_total_kib'], 110600)
        self.assertEqual(report['mte3_instructions'], dict(median=219, min=219, max=219))
        self.assertEqual(report['ub_read_vector_gb_s'], dict(median=49.5, min=34, max=65))
        for metric, value in [('vec_ratio', .95), ('scalar_ratio', .09), ('mte2_ratio', .93),
                              ('mte3_ratio', .96), ('ub_write_vector_gb_s', 137)]:
            self.assertEqual(report[metric], dict(median=value, min=value, max=value))

        out = self.parent / 'reports' / 'counters.json'
        with redirect_stdout(StringIO()) as stdout:
            counters.main([str(self.parent), '--output', str(out)])
        self.assertEqual(json.loads(out.read_text()), report)
        self.assertIn('110600 KiB', stdout.getvalue())
        for secret in ('private', '123456789', str(self.parent)):
            self.assertNotIn(secret, out.read_text() + stdout.getvalue())

    def test_consumer_metrics(self):
        path = self.export / 'Memory.csv'
        with path.open(encoding='utf-8-sig', newline='') as src:
            header, *rows = list(csv.reader(src))
        header = header[:-1] + ['aic_mte1_instructions', 'aic_mte1_ratio', 'aic_l1_read_bw(GB/s)']
        rows = [row[:-1] + ([92, .25, 151.5] if row[2] == 'NA' else ['NA'] * 3) for row in rows]
        self.write(path.name, [header, *rows])
        result = counters.summarize(self.export)
        self.assertEqual(result['aic_mte1_instructions']['median'], 92)
        self.assertEqual(result['aic_l1_read_gb_s']['min'], 151.5)
        self.assertEqual(result['aic_mte1_ratio']['max'], .25)
        self.write(path.name, [header, *rows, next(row for row in rows if row[2] == 'NA')])
        with self.assertRaisesRegex(ValueError, 'one AIC'):
            counters.summarize(self.export)

    def test_reject_ambiguous_parent(self):
        (self.parent / 'OPPROF_another').mkdir()
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            counters.summarize(self.parent)

    def test_wrong_kernel(self):
        path = self.export / 'OpBasicInfo.csv'
        path.write_text(path.read_text().replace('w2_aiv_probe_impl', 'unrelated'))
        with self.assertRaisesRegex(ValueError, 'different kernel'):
            counters.summarize(self.export)

    def test_incomplete_or_inconsistent_rows(self):
        path = self.export / 'MemoryUB.csv'
        with path.open(encoding='utf-8-sig', newline='') as src:
            rows = list(csv.reader(src))
        for reason, change in [
            ('missing', lambda r: r.pop()),
            ('duplicate', lambda r: r.append(r[2])),
            ('tie', lambda r: r[2].__setitem__(2, '.25')),
            ('wrong active key', lambda r: r[3].__setitem__(2, '99')),
            ('invalid bandwidth', lambda r: r[2].__setitem__(3, 'NaN')),
            ('missing bandwidth', lambda r: r[2].__setitem__(3, 'NA')),
        ]:
            with self.subTest(reason=reason):
                mutated = [row[:-1] for row in rows]
                change(mutated)
                self.write(path.name, mutated)
                with self.assertRaises(ValueError):
                    counters.summarize(self.export)


if __name__ == '__main__':
    unittest.main()
