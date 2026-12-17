import unittest

from regular_trace_build import SLOTS
from zip_report import compact, summary, trace_summary


class TestZipReport(unittest.TestCase):
    def test_paired_ratio_and_signed_trace(self):
        rows = [dict(graph={k: dict(p50_us=t, p95_us=t, max_row_error=0)
                            for k, t in zip(('a', 'b'), vals)}) for vals in ((10, 20), (100, 100))]
        self.assertEqual(summary(rows, 'a', 'b')['p50_reduction_pct'], 25)
        core = [0] * 32
        for name, value in zip(('consumer_index', 'consumer_wait', 'consumer_control'), (8, 23, 27)):
            core[SLOTS.index(name)] = value
        data = dict(meta=dict(trace=dict(slots=SLOTS, mode='edges')),
                    records=[dict(size=4, pattern='hot', runs=[dict(variant='zipa8', cores=[core])])])
        result, = trace_summary(data)
        self.assertEqual(result['side'], 'consumer')
        self.assertEqual(result['corrected_cycles_p50'], -4)

    def test_precision_and_samples(self):
        args = dict(sizes=[2], seeds=[1], patterns=['hot'], variants=['zipahead'],
                    samples=2, repeats=1, prepare='fused', max_row_error=1e-5)
        meta = dict(ep=1, transport='local', dimensions={}, source_id=None, weight_format='zip_bits',
                    scope='test', reference='w8', comparison='test', sample='local_us', group_size=32, args=args)
        check = dict(variant='zipahead', counts_exact=True, exact=False, max_abs=1, max_row_error=1e-7)
        row = dict(size=2, pattern='hot', seed=1, counts=[2]*8, checks=[check],
                   graph=dict(zipahead=dict(samples_us=[2, 4], p50_us=3, p95_us=4)))
        data = dict(meta=meta, records=[row])
        self.assertFalse(compact(data)['records'][0]['graph']['zipahead']['exact'])
        check['counts_exact'] = False
        with self.assertRaises(ValueError):
            compact(data)
        check['counts_exact'] = True
        row['graph']['zipahead']['samples_us'].pop()
        with self.assertRaises(ValueError):
            compact(data)
