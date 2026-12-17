"""EP1 paired MXFP2/INT2 timings with identical packed weights, routes and shared expert."""
import argparse
from pathlib import Path
from statistics import median

import torch
import regular_weights as rw
import six_decode as six
from zip_six import mixed_inputs


BOOKS = dict(mxfp2=[.5, 2., -.5, -2.], int2=[0., 1., -2., -1.])
NATIVE_VARIANTS = ('mxfp2_zipflow', 'mxfp2_zipnative', 'int2_zipnative')
BITS_VARIANTS = (*NATIVE_VARIANTS, 'mxfp2_zipbits', 'int2_zipbits')
BITS_LAYOUT = ('zipbits', 'zipahead', 'zipa8')
OVERLAP_VARIANTS = ('mxfp2_zipflow', *(book + '_' + key for book in BOOKS for key in BITS_LAYOUT))
VARIANTS = ('mxfp2_zipflow', 'int2_ziplut', 'mxfp2_ziplut', 'int2_ziplut6', 'mxfp2_ziplut6')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    p.add_argument('--seeds', type=int, nargs='+', default=[9013])
    p.add_argument('--patterns', nargs='+', choices=['uniform', 'hot', 'mixed'], default=['uniform', 'hot', 'mixed'])
    p.add_argument('--samples', type=int, default=20)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--capacity', type=int, default=256)
    p.add_argument('--prepare', choices=['fused', 'separate'], default='fused')
    p.add_argument('--max-row-error', type=float, default=1e-5, help='Only applies to six-lane variants')
    p.add_argument('--eager-only', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--overlap', action='store_true', help='Compare zipbits, zipahead and zipa8 for both codebooks')
    mode.add_argument('--bits', action='store_true', help='Also compare zip_bits with zip_native and MXFP2 zipflow')
    mode.add_argument('--native', action='store_true', help='Compare both zip_native codebooks with MXFP2 zipflow')
    p.add_argument('--output', type=Path)
    p.set_defaults(ep8=False, codebooks=BOOKS, variants=VARIANTS)
    a = p.parse_args(argv)
    if a.overlap:
        suffix, a.variants = 'overlap', OVERLAP_VARIANTS
    elif a.bits:
        suffix, a.variants = 'bits', BITS_VARIANTS
    elif a.native:
        suffix, a.variants = 'native', NATIVE_VARIANTS
    else:
        suffix = 'codes'
    if a.output is None:
        a.output = Path(f'results/zip-{suffix}.json')
    if a.device < 0 or not 1 <= min(a.sizes) <= max(a.sizes) <= min(64, a.capacity) or a.capacity > 4096:
        p.error('Requires a non-negative device, 1 <= M <= 64 and M <= capacity <= 4096')
    if min(a.samples, a.repeats) <= 0 or not 0 <= a.max_row_error < 1:
        p.error('Use positive samples and repeats, and 0 <= max-row-error < 1')
    if any(len(set(seq)) != len(seq) for seq in (a.sizes, a.seeds, a.patterns)):
        p.error('Duplicate size, seed or pattern')
    return a


def paired_expert(dg, gen, shapes, native=False, bits=False, overlap=False):
    # Generate one row-major W2 checkpoint. Both decoders read the very
    # same transformed bytes. Compute each W8 reference from raw bit fields.
    raw = [(torch.randint(256, (1, n, k // 4), generator=gen, dtype=torch.uint8), rw._scales(gen, (1, n, k)))
           for n, k in shapes]
    packed = dict(w2=dg.transform_w2a8_weights(*raw, weight_format='int2', layout='zip_lut'))
    if native or bits:
        # Both native codebooks share one allocation. Only the zipflow
        # control retains the original zip4 byte order.
        packed['native'] = dg.transform_w2a8_weights(*raw, weight_format='int2', layout='zip_native')
    if bits or overlap:
        packed['bits'] = dg.transform_w2a8_weights(*raw, weight_format='int2', layout='zip_bits')
    codes = (torch.arange(256)[:, None] >> torch.arange(0, 8, 2)) & 3
    for book, values in BOOKS.items():
        table = torch.tensor(values)[codes].to(torch.float8_e4m3fn).view(torch.uint8)
        expanded = [(table[q.int()].flatten(-2).view(torch.float8_e4m3fn), sf) for q, sf in raw]
        packed[book] = dg.transform_weights_for_mega_moe(*expanded, mma_type=rw.W8)
    return packed


def prepare_weights(dg, buffers, rank, args):
    base = buffers['w2']
    buffers['int2'] = dg.SymmBuffer(base.group, base=base, num_max_tokens_per_rank=args.capacity,
                                     mma_type='fp8xint2+fp8xint2', **six.local.LOCAL)
    shapes = ((2 * rw.INTERMEDIATE, rw.HIDDEN), (rw.HIDDEN, rw.INTERMEDIATE))
    routed, gen = {}, torch.Generator().manual_seed(1729 + rank)
    for i in range(rw.LOCAL_EXPERTS):
        for key, layers in paired_expert(dg, gen, shapes, args.native, args.bits, args.overlap).items():
            if i == 0:
                routed[key] = tuple(tuple(torch.empty((rw.LOCAL_EXPERTS, *src.shape[1:]),
                                                      dtype=src.dtype, device='npu') for src in pair)
                                    for pair in layers)
            for pair, targets in zip(layers, routed[key]):
                for src, dst in zip(pair, targets):
                    dst[i:i + 1].view(torch.uint8).copy_(src.view(torch.uint8))

    gen = torch.Generator().manual_seed(2293)
    shared = [(torch.randn(n, k, generator=gen).to(torch.float8_e4m3fn), rw._scales(gen, (n, k)))
              for n, k in shapes]
    shared = dg.transform_weights_for_mega_moe(*shared, mma_type=rw.W8)
    return routed, tuple(tuple(t.view(torch.uint8).npu().view(t.dtype) for t in pair) for pair in shared)


def bind_ops(dg, buffers, weights, x, ids, gates, args):
    routed, shared = weights
    bufs, ops, reference = {}, {}, {}
    for book in BOOKS:
        key = book + '_w8'
        reference[key] = key
        bufs[key] = buffers['w8']
        ops[key] = six.regular.make_op(dg, 'w8', bufs[key], {'w8': routed[book]}, shared, x, ids, gates)
    for key in args.variants:
        book, variant = key.split('_')
        reference[key] = book + '_w8'
        bufs[key] = buffers['int2' if book == 'int2' else 'w2']
        layout = 'bits' if variant in BITS_LAYOUT else 'native' if variant == 'zipnative' else 'w2'
        checkpoint = {'w2': routed[layout]}
        ops[key] = six.regular.make_op(dg, 'w2', bufs[key], checkpoint, shared, x, ids, gates,
                                       w2_variant=variant, fused=args.prepare == 'fused')
    return bufs, ops, reference


def measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start):
    source = mixed_inputs(torch, rank, seed, size, False) if pattern == 'mixed' else None
    six_lanes = ('ziplut6', 'zipnative', *BITS_LAYOUT)
    row = six.measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start,
                      source=source, variants=args.variants, bind_ops=bind_ops,
                      allow_rounding=tuple(key for key in args.variants if key.endswith(six_lanes)))
    row['max_row_error'] = {
        key: max(c['max_row_error'] for c in row['checks'] if c['variant'] == key)
        for key in args.variants}
    if 'graph' in row:
        # Positive reduction means the named candidate beats its paired baseline.
        if args.overlap:
            pairs = [('int2_' + name, 'mxfp2_' + name) for name in BITS_LAYOUT]
            for book in BOOKS:
                baselines = ['mxfp2_zipflow']
                for key in BITS_LAYOUT:
                    candidate = book + '_' + key
                    pairs.extend((candidate, baseline) for baseline in baselines)
                    baselines.append(candidate)
        elif args.native or args.bits:
            pairs = [('int2_zipnative', 'mxfp2_zipnative'), ('mxfp2_zipnative', 'mxfp2_zipflow'),
                     ('int2_zipnative', 'mxfp2_zipflow')]
            if args.bits:
                pairs.append(('int2_zipbits', 'mxfp2_zipbits'))
                for book in BOOKS:
                    pairs.extend([(book + '_zipbits', book + '_zipnative'), (book + '_zipbits', 'mxfp2_zipflow')])
        else:
            pairs = [('int2_ziplut', 'mxfp2_ziplut'), ('int2_ziplut6', 'mxfp2_ziplut6'),
                     ('int2_ziplut6', 'int2_ziplut'), ('mxfp2_ziplut6', 'mxfp2_ziplut'),
                     ('mxfp2_ziplut', 'mxfp2_zipflow'), ('mxfp2_ziplut6', 'mxfp2_zipflow')]
        for candidate, baseline in pairs:
            graph, base = (row['graph'][key] for key in (candidate, baseline))
            ratios = [b / t for t, b in zip(graph['samples_us'], base['samples_us'])]
            graph['vs_' + baseline] = dict(wins=sum(r > 1 for r in ratios), paired_median_speedup=median(ratios),
                                           p50_reduction_pct=100 * (1 - graph['p50_us'] / base['p50_us']),
                                           p95_reduction_pct=100 * (1 - graph['p95_us'] / base['p95_us']))
    return row


if __name__ == '__main__':
    args = parse_args()
    six.run(args, measure_case=measure, weight_variant='zipcodes',
            weight_format=('shared_zip_bits_and_zip4_control' if args.overlap else
                           'shared_zip_bits_and_zip_native_and_zip4_control' if args.bits else
                           'shared_zip_native_and_zip4_control' if args.native else 'shared_zip_lut'),
            comparison='paired_int2_mxfp2_same_indices_and_scales', prepare_weights=prepare_weights)
