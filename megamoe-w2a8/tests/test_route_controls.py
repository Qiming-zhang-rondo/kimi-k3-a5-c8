import unittest
from collections import Counter

from route_controls import ROUTE_CONTROLS, controlled_routes


class TestRouteControls(unittest.TestCase):
    def test_same_histogram_and_distinct_topk(self):
        for seed in (0, 1069, 3781, 9013):
            hist = {}
            for pattern in ROUTE_CONTROLS:
                count = Counter()
                for rank in range(8):
                    rows = controlled_routes(rank, seed, pattern)
                    self.assertEqual(len(rows), 2)
                    self.assertTrue(all(len(row) == len(set(row)) == 12 for row in rows))
                    dest = Counter(e // 64 for row in rows for e in row)
                    self.assertEqual(dest, dict(local={rank: 24}, ring={(rank + 1) % 8: 24},
                                                spread={i: 3 for i in range(8)})[pattern[:-2]])
                    for row in rows:
                        count.update(row)
                n = int(pattern[-2:])
                self.assertEqual(len(count), 8 * n)
                self.assertEqual(set(count.values()), {24 // n})
                self.assertEqual(hist.setdefault(n, count), count)

    def test_invalid_input(self):
        for rank, name in [(8, 'ring24'), (-1, 'local12'), (0, 'spread8')]:
            with self.assertRaises(ValueError):
                controlled_routes(rank, 1, name)
