"""Paired EP1/EP8 regular Prefill MoE with matched W2/W4 weights and an exact W8 oracle.

Graph timing includes BF16 quantization, external Top-8 route copy, the two
routed GEMMs, shared expert and Combine. The router and attention are excluded.
"""
import argparse
from pathlib import Path

import six_decode as six


VARIANTS = ('w4', 'zipflow', 'zipi', 'zip4')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ep8', action='store_true')
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--capacity', type=int, default=4096)
    p.add_argument('--sizes', type=int, nargs='+', default=[128, 256, 512, 1024, 2048, 4096])
    p.add_argument('--seeds', type=int, nargs='+', default=[3053, 7879])
    p.add_argument('--patterns', nargs='+', choices=('uniform', 'skew'), default=['uniform', 'skew'])
    p.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS),
                   help='W2 candidates share zip4 weights. W8 is always checked separately.')
    p.add_argument('--samples', type=int, default=24)
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--eager-only', action='store_true')
    p.add_argument('--output', type=Path)
    p.set_defaults(max_row_error=0., prepare='separate',
                   routing='external_top8_without_replacement_skew_first2_experts_per_rank_x2_first2_ep8_ranks_x1.25')
    args = p.parse_args(argv)
    if not 128 <= min(args.sizes) <= max(args.sizes) <= args.capacity <= 4096:
        p.error('Require 128 <= M <= capacity <= 4096')
    if args.device < 0 or (args.ep8 and args.device):
        p.error('Only EP1 accepts a nonzero device')
    if min(args.samples, args.repeats) < 1:
        p.error('Use positive samples and repeats')
    if any(len(set(v)) != len(v) for v in (args.variants, args.sizes, args.seeds, args.patterns)):
        p.error('Duplicate variant, size, seed or pattern')
    if args.output is None:
        args.output = Path('results/prefill-ep8.json' if args.ep8 else 'results/prefill-local.json')
    return args


def skew_ids(torch, rank, size, seed, ranks):
    # Weighted sampling without replacement via independent exponential clocks.
    # Spread hot experts across ranks, with a smaller bias towards two destinations.
    rates = torch.ones(ranks, 20)
    rates[:, :2] *= 2.
    if ranks > 1:
        rates[:2] *= 1.25
    gen = torch.Generator().manual_seed(7_000_001 + 983 * rank + 31 * seed + size)
    times = -torch.log1p(-torch.rand(size, ranks * 20, generator=gen)) / rates.flatten()
    return times.topk(8, largest=False).indices.contiguous()


def skew_inputs(torch, rank, seed, size, ep8):
    # Keep the exact same activations and gates as the uniform control.
    if ep8:
        x, _, gates, _ = six.regular.inputs(rank, size, seed, 'uniform')
    else:
        x, _, gates = six.local.inputs(torch, size, seed, 'uniform')
        x, gates = x.npu(), gates.npu()
    ranks = 8 if ep8 else 1
    ids = skew_ids(torch, rank, size, seed, ranks)
    counts = torch.bincount(ids.flatten(), minlength=20 * ranks).int()
    if ep8:
        counts = counts.npu()
        torch.distributed.all_reduce(counts)
    return x, ids.npu(), gates, counts.cpu()


def measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start):
    source = skew_inputs(torch, rank, seed, size, args.ep8) if pattern == 'skew' else None
    row = six.measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start,
                      source=source, variants=args.variants, allow_rounding=())
    counts = row['counts']
    ranks = 8 if args.ep8 else 1
    if (len(counts) != ranks * 20 or sum(counts) != ranks * size * 8 or
            min(counts) < 0 or max(counts) > ranks * size):
        raise AssertionError('Invalid global Top-8 histogram')
    dest = [sum(counts[i:i + 20]) for i in range(0, len(counts), 20)]
    row.update(rows_per_rank=dest, rank_max_over_mean=max(dest) / (size * 8), max_expert_rows=max(counts))
    return row


if __name__ == '__main__':
    six.run(parse_args(), measure_case=measure, weight_variant='zip4',
            weight_format='mxfp2_zip4_and_equivalent_w4', comparison='regular_prefill_w2_vs_w4')
