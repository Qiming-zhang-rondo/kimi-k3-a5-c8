"""Measure fused, normalized H64 before MXFP8 quantization in six-lane Decode.

Both sides use the same synthetic packed weights. The rotated side treats them
as already in the rotated basis. This measures online cost, not checkpoint
conversion, model quality, or equivalence between the two input domains.
"""
import argparse
from pathlib import Path
from statistics import median

import torch

from hadamard_ref import hadamard64
import six_decode as six
from zip_six import mixed_inputs


VARIANTS = ('zipahead', 'zipahead_h64', 'six', 'six_h64')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ep8', action='store_true')
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--sizes', type=int, nargs='+', default=[2, 4, 8])
    p.add_argument('--seeds', type=int, nargs='+', default=[9013, 1423])
    p.add_argument('--patterns', nargs='+', choices=['uniform', 'mixed', 'hot'], default=['uniform'])
    p.add_argument('--capacity', type=int, default=256)
    p.add_argument('--samples', type=int, default=24)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--max-row-error', type=float, default=1e-5)
    p.add_argument('--eager-only', action='store_true')
    p.add_argument('--output', type=Path)
    p.set_defaults(prepare='fused', variants=VARIANTS, hadamard=dict(
        block=64, normalization=0.125, placement='before_input_mx_quant_shared_and_routed',
        reference='cpu_h64_bf16_then_separate_mx_quant_and_w8',
        weights='fixed_matched_synthetic_in_each_input_basis', model_accuracy=False))
    args = p.parse_args(argv)
    if args.device < 0 or (args.ep8 and args.device):
        p.error('Only EP1 accepts a nonzero device')
    if not 1 <= min(args.sizes) <= max(args.sizes) <= min(8, args.capacity) or args.capacity > 4096:
        p.error('Require 1 <= M <= 8 and M <= capacity <= 4096')
    if min(args.samples, args.repeats) < 1 or not 0 <= args.max_row_error < 1:
        p.error('Use positive samples and repeats, and 0 <= max-row-error < 1')
    if any(len(set(seq)) != len(seq) for seq in (args.sizes, args.seeds, args.patterns)):
        p.error('Duplicate size, seed or pattern')
    if args.output is None:
        args.output = Path('results/had-ep8.json' if args.ep8 else 'results/had-local.json')
    return args


def checked_rotation(native, x, ids, gates, ep8):
    """Check every prepare output before any rank enters the next collective MoE."""
    failure = None
    try:
        rotated = hadamard64(x.cpu()).to(device=x.device, dtype=torch.bfloat16).contiguous()
        q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        sf = torch.empty((x.size(0), x.size(1) // 64), dtype=torch.int16, device=x.device)
        native._dynamic_mx_quant_into(rotated, q, sf, 1)
        expected = (q, sf, ids, gates)
        actual = tuple(torch.empty_like(t) for t in expected)
        for t in actual:
            t.view(torch.uint8).fill_(0xa5)
        native._regular_prepare_into(x, ids, gates, *actual, hadamard64=True)
        errors = [int((a.view(torch.uint8).cpu() != b.view(torch.uint8).cpu()).sum())
                  for a, b in zip(actual, expected)] + [0]
    except Exception as exc:
        failure = exc
        errors = [0, 0, 0, 0, 1]
    if ep8:
        flags = torch.tensor(errors, dtype=torch.int32, device=x.device)
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
        errors = flags.tolist()
    if any(errors):
        raise AssertionError(f'H64 prepare mismatch [FP8, scale, IDs, gates, exception] = {errors}') from failure
    return rotated


def bind_ops(dg, buffers, weights, x, ids, gates, args):
    routed, shared = weights
    make = six.regular.make_op

    def rotated_w8(stats):
        # Eager only. six.measure updates x and routes in place before rechecking.
        rotated = checked_rotation(dg._C, x, ids, gates, args.ep8)
        return make(dg, 'w8', buffers['w8'], routed, shared, rotated, ids, gates)(stats)

    bufs = dict(w8=buffers['w8'], w8_h64=buffers['w8'])
    ops = dict(w8=make(dg, 'w8', buffers['w8'], routed, shared, x, ids, gates), w8_h64=rotated_w8)
    reference = dict(w8='w8', w8_h64='w8_h64')
    for key in VARIANTS:
        rotate = key.endswith('_h64')
        w2 = key.startswith('zipahead')
        buf = bufs[key] = buffers['w2' if w2 else 'w4']
        layers = {'w2': routed['zipbits']} if w2 else routed
        opts = dict(w2_variant='zipahead') if w2 else {}
        ops[key] = make(dg, 'w2' if w2 else 'six', buf, layers, shared, x, ids, gates,
                        fused=True, hadamard=rotate, **opts)
        reference[key] = 'w8_h64' if rotate else 'w8'
    return bufs, ops, reference


def measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start):
    source = mixed_inputs(torch, rank, seed, size, args.ep8) if pattern == 'mixed' else None
    row = six.measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start,
                      source=source, variants=VARIANTS, bind_ops=bind_ops, allow_rounding=VARIANTS)
    row['h64_prepare_bytes_exact'] = True
    if 'graph' in row:
        row['h64_overhead'] = {}
        for name in ('zipahead', 'six'):
            base, had = row['graph'][name], row['graph'][name + '_h64']
            row['h64_overhead'][name] = dict(
                p50_delta_us=had['p50_us'] - base['p50_us'],
                p95_delta_us=had['p95_us'] - base['p95_us'],
                p50_increase_pct=100 * (had['p50_us'] / base['p50_us'] - 1),
                p95_increase_pct=100 * (had['p95_us'] / base['p95_us'] - 1),
                paired_median_delta_us=median(h - b for h, b in zip(had['samples_us'], base['samples_us'])))
    return row


if __name__ == '__main__':
    six.run(parse_args(), measure_case=measure, weight_variant=('six', 'zipbits'),
            weight_format='mxfp2_zip_bits_equivalent_w4_six',
            comparison='synthetic_six_lane_fused_input_h64_vs_unrotated_performance_only')
