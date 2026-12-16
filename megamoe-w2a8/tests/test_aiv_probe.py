from contextlib import redirect_stderr
from io import StringIO
import unittest

import torch

from aiv_probe import CORES, DECODERS, STAGES, SWEEP, TILE, parse_args, reference, summary


class TestAivProbe(unittest.TestCase):
    def test_resident_sweep(self):
        self.assertEqual(STAGES[19:], SWEEP)
        parse_args(['--decoders', 'twice4', 'w4', '--stages', *SWEEP])
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parse_args(['--decoders', 'paired', '--stages', 'vector25'])
        for d in ('w4', 'twice4'):
            width = TILE // (2 if d == 'w4' else 4)
            src = torch.zeros((2, CORES, 6, width), dtype=torch.uint8)
            src[0, :, 0].fill_(123)
            gold = reference(src, d, 'decode_write')
            self.assertFalse(torch.equal(gold, reference(src, d, 'l0')))
            for stage in SWEEP:
                self.assertTrue(torch.equal(reference(src, d, stage), gold))

    def test_w2_striped_lanes(self):
        x = torch.full((2, CORES, 6, TILE // 4), 0xe4, dtype=torch.uint8)
        x[-1, 3, -1] = 0x1b
        self.assertEqual(reference(x, 'paired', 'decode')[3, :1024:256].tolist(), [48, 64, 176, 192])
        self.assertEqual(reference(x, 'mask', 'credits')[3, :1024:256].tolist(), [192, 176, 64, 48])
        self.assertTrue(torch.equal(reference(x, 'mask', 'read'), x[-1, :, -1]))
        self.assertTrue(torch.equal(reference(x, 'mask', 'write'), x[0, :, :4].reshape(CORES, -1)))

    def test_mul_decoder_bytes(self):
        names = ('mul4', 'twice4')
        self.assertEqual(DECODERS[8:10], names)
        self.assertEqual(parse_args(['--decoders', *names]).decoders, list(names))
        # Check the independent reference against both hardware products for
        # all 256 possible input bytes, including the split between halves.
        x = torch.arange(256, dtype=torch.int32)
        halves = []
        for factor in (0x0c04, 0x0901):
            pair = ((x * 257 * factor) & 0x9090) + 0x3030
            halves.append(torch.stack((pair & 255, pair >> 8), dim=1).to(torch.uint8))
        gold = torch.stack(halves)
        copies = TILE // 4 // 256
        src = x.to(torch.uint8).repeat(copies).expand(2, CORES, 6, -1).clone()
        src[0, :, 2] = src[0, :, 0].roll(1, -1)
        src[-1, :, -1] = src[0, :, 0].flip(-1)
        self.assertEqual(DECODERS[10], 'zip4')
        for d in (*names, 'zip4'):
            for stage, expected in [('decode', gold), ('credits_resident', gold.roll(1, 1)),
                                    ('l0', gold.flip(1))]:
                expected = expected.repeat(1, copies, 1)
                if d == 'zip4':
                    expected = expected.reshape(2, -1, 128, 2).transpose(0, 1)
                expected = expected.reshape(TILE)
                self.assertTrue(torch.equal(reference(src, d, stage), expected.expand(CORES, -1)), (d, stage))

    def test_zipi_stage_selection_and_samples(self):
        stages = ['decode', 'decode_write', 'credits', 'l0', 'l0_resident']
        self.assertEqual(DECODERS[11], 'zipi')
        self.assertEqual([STAGES.index(s) for s in stages], [1, 4, 6, 10, 11])
        self.assertEqual(parse_args(['--decoders', 'zipi']).stages, stages)
        parse_args(['--decoders', 'zip4', 'zipi', 'twice4', 'w4', '--stages', *stages])
        for stage in set(STAGES) - set(stages):
            with self.subTest(stage=stage), self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                parse_args(['--decoders', 'zipi', '--stages', 'l0', stage])

        # A different sequence per core and tile catches lane, stripe and
        # resident-slot mistakes. Every 16 KiB tile contains all byte values.
        lanes = torch.arange(2 * CORES * 6).byte().reshape(2, CORES, 6, 1)
        src = lanes + torch.arange(TILE // 4).byte()
        for stage, tile in zip(stages, [src[0, :, 0], src[0, :, 0], src[-1, :, 5], src[-1, :, 5], src[0, :, 2]]):
            x = tile.int().reshape(CORES, -1, 128) * 257
            pairs = []
            for factor in (0x0c04, 0x0901):
                v = ((x * factor) & 0x9090) + 0x3030
                pairs.append(torch.stack((v & 255, v >> 8), -1).byte())
            expected = torch.stack(pairs, 2).reshape(CORES, TILE)
            self.assertTrue(torch.equal(reference(src, 'zipi', stage), expected), stage)

    def test_dual_owners_and_last_ub_samples(self):
        for n in (6, 12, 90):
            credits = {(b % 2, b) for b in range(3)}
            for i in range(n):
                credits.remove((i % 2, i % 3))
                credits.add(((i + 3) % 2, i % 3))
            self.assertEqual(credits, {(0, 0), (1, 1), (0, 2)})
        for d in ('paired', 'twice4', 'w4'):
            width = TILE // (2 if d == 'w4' else 4)
            x = torch.arange(2 * CORES * 6, dtype=torch.int32).to(torch.uint8)
            x = x.view(2, CORES, 6, 1).expand(-1, -1, -1, width)
            for stage in ('dual_l0', 'dual_credits', 'dual_small'):
                y = reference(x, d, stage).view(CORES, 2, TILE)
                for sub in range(2):
                    expected = reference(x[-1:].roll(1 - sub, dims=2), d, 'l0')
                    self.assertTrue(torch.equal(y[:, sub], expected))

    def test_half_tile_order_and_capacity(self):
        for decoder in ('w4', 'mul4', 'twice4', 'zip4'):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                parse_args(['--decoders', decoder, '--stages', 'half72'])
        args = parse_args(['--decoders', 'paired', '--stages', 'half72', 'half80', 'half88', 'half88_credits'])
        x = torch.zeros((2, CORES, 6, TILE // 4), dtype=torch.uint8)
        x[-1, :, -1, :TILE // 8].fill_(0x55)
        x[-1, :, -1, TILE // 8:].fill_(0xaa)
        for stage in args.stages:
            y = reference(x, 'paired', stage)
            self.assertTrue((y[:, :TILE // 2] == 0x40).all())
            self.assertTrue((y[:, TILE // 2:] == 0xb0).all())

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
