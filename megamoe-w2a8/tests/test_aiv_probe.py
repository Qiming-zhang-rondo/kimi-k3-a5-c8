from contextlib import redirect_stderr
from io import StringIO
import unittest

import torch

from aiv_probe import CORES, TILE, parse_args, reference, summary


class TestAivProbe(unittest.TestCase):
    def test_w2_striped_lanes(self):
        x = torch.full((2, CORES, 6, TILE // 4), 0xe4, dtype=torch.uint8)
        x[-1, 3, -1] = 0x1b
        self.assertEqual(reference(x, 'paired', 'decode')[3, :1024:256].tolist(), [48, 64, 176, 192])
        self.assertEqual(reference(x, 'mask', 'credits')[3, :1024:256].tolist(), [192, 176, 64, 48])
        self.assertTrue(torch.equal(reference(x, 'mask', 'read'), x[-1, :, -1]))
        self.assertTrue(torch.equal(reference(x, 'mask', 'write'), x[0, :, :4].reshape(CORES, -1)))

    def test_credits(self):
        self.assertEqual(parse_args([]).stages[-1], 'credits')
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parse_args(['--stages', 'credits3', '--decoders', 'w4'])
        stages = ['credits1', 'credits', 'credits3']
        self.assertEqual(parse_args(['--decoders', 'hybrid', '--stages', *stages]).stages, stages)
        x = torch.full((CORES, 6, TILE // 4), 0xe4, dtype=torch.uint8)
        x[:, -1].fill_(0x1b)
        for stage in stages:
            self.assertEqual(reference(x, 'hybrid', stage)[0, :1024:256].tolist(), [192, 176, 64, 48])

    def test_resident_preserves_slot_rotation(self):
        for d, width, slots in [('paired', TILE // 4, 3), ('w4', TILE // 2, 4)]:
            for n in (6, 12, 18):
                src = torch.arange(n, dtype=torch.uint8).view(-1, 1, 6, 1).expand(-1, CORES, 6, width)
                gold = torch.full_like(src, (n - 1) % slots)
                for stage in ('credits_resident', 'l0_resident'):
                    self.assertTrue(torch.equal(reference(src, d, stage), reference(gold, d, 'decode')))
                self.assertTrue(torch.equal(reference(src, d, 'l0'), reference(src, d, 'credits')))

    def test_w4_low_first(self):
        x = torch.full((CORES, 6, TILE // 2), 0xc1, dtype=torch.uint8)
        self.assertEqual(reference(x, 'w4', 'pipe')[0, :4].tolist(), [4, 144, 4, 144])

    def test_paired_slopes(self):
        row = summary([12, 40, 50], [17, 49, 51], 10)
        self.assertEqual(row['ns_per_tile'], {'p50': 500., 'p95': 900.})
        with self.assertRaises(ValueError):
            summary([], [], 1)
