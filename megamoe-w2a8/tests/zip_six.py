"""Paired graph checks of per-expert MXFP2 dispatch against zipflow and equivalent W4/W8."""
from statistics import median

import six_decode as six


THRESHOLDS = {'zip6': 8, 'zipauto': 2, 'zipwide': 4, 'zipnative': 8, 'zipbits': 8, 'zipahead': 8, 'zipa8': 8}


def parse_args(argv=None):
    return six.parse_args(argv, candidates=(*THRESHOLDS, 'zipd'), description=__doc__)


def mixed_ids(torch, rank, size, ranks):
    # Six always-hot experts plus pairs receiving 1, 2, 4, 8, 16, 32, 1
    # rows (truncated to the total number of tokens). Stripe across EP ranks.
    rows = torch.arange(rank * size, (rank + 1) * size)
    group = torch.bucketize(rows, torch.tensor([1, 3, 7, 15, 31, 63]), right=True)
    ids = torch.arange(8).repeat(size, 1)
    ids[:, 6:] += 2 * group[:, None]
    return ((ids % ranks) * 20 + ids // ranks).contiguous()


def mixed_inputs(torch, rank, seed, size, ep8):
    ranks = 8 if ep8 else 1
    x, _, gates = six.local.inputs(torch, size, seed + 983 * rank, 'uniform')
    ids = mixed_ids(torch, rank, size, ranks)
    counts = torch.bincount(ids.flatten(), minlength=ranks * 20).int()
    if ep8:
        counts = counts.npu()
        torch.distributed.all_reduce(counts)
        counts = counts.cpu()
    return x.npu(), ids.npu(), gates.npu(), counts


def measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start):
    source = mixed_inputs(torch, rank, seed, size, args.ep8) if pattern == 'mixed' else None
    row = six.measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start,
                      source=source, variants=args.variants, allow_rounding=(*THRESHOLDS, 'six'))
    # Predict the path from the count histogram, without instrumenting the timed kernel.
    row['expected_six_experts'] = {
        key: sum(0 < count <= THRESHOLDS[key] for count in row['counts'])
        for key in args.variants if key in THRESHOLDS}
    row['max_row_error'] = {
        key: max(c['max_row_error'] for c in row['checks'] if c['variant'] == key)
        for key in args.variants}
    for name, graph in row.get('graph', {}).items():
        if name == 'zipflow':
            continue
        base = row['graph']['zipflow']
        ratios = [b / t for t, b in zip(graph['samples_us'], base['samples_us'])]
        graph['vs_zipflow'] = dict(wins=sum(r > 1 for r in ratios),
                                   paired_median_speedup=median(ratios),
                                   p50_reduction_pct=100 * (1 - graph['p50_us'] / base['p50_us']),
                                   p95_reduction_pct=100 * (1 - graph['p95_us'] / base['p95_us']))
    return row


if __name__ == '__main__':
    args = parse_args()
    layouts = tuple(v for v in ('zipnative', 'six') if v in args.variants)
    if set(args.variants).intersection(('zipbits', 'zipahead', 'zipa8')):
        layouts += ('zipbits',)
    six.run(args, measure_case=measure, weight_variant=layouts or 'zipflow',
            weight_format='_'.join(('mxfp2_zip4', *layouts)), comparison='adaptive_six_vs_zipflow_and_w4')
