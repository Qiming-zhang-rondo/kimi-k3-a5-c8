"""EP8 GLM-4.5 shape, synthetic BF16 inputs and externally supplied top-8 routes."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import statistics


MMA = dict(w8='fp8xfp8+fp8xfp8', w4='fp8xfp4+fp8xfp4', w2='fp8xmxfp2+fp8xmxfp2')
VARIANT = dict(w8='base', w4='base', w2='paired')
ORDERS = list(itertools.permutations(MMA))
SHAPE = dict(hidden=5120, intermediate_hidden=1536, num_experts=160, num_topk=8,
             num_shared_experts=1, shared_w8a8=False, m2_projected=False, activation='swiglu')


def make_buffers(dg, group, capacity):
    buffers = {}
    for name, mma in MMA.items():
        buf = dg.SymmBuffer(group, num_max_tokens_per_rank=capacity, mma_type=mma,
                            base=buffers.get('w8'), **SHAPE)
        # With FP8 activations the regular shared expert reads the same input.
        if (buf.shared_l1_acts.data_ptr() != buf.x.data_ptr() or
                buf.shared_l1_acts_sf.data_ptr() != buf.x_sf.data_ptr()):
            raise RuntimeError('Expected shared FP8 activations and scales to alias the routed input')
        buffers[name] = buf
    return buffers


def inputs(rank, size, seed, pattern):
    import torch
    import torch.distributed as dist

    m = 0 if pattern == 'zero' and rank == 0 else size
    gen = torch.Generator().manual_seed(983 * rank + 31 * seed + m)
    x = torch.randn(m, 5120, generator=gen, dtype=torch.bfloat16)
    ids = torch.rand(m, 160, generator=gen).topk(8).indices
    gates = torch.randn(m, 8, generator=gen).softmax(-1)
    if pattern == 'hot':
        ids[:] = torch.arange(8)
    elif pattern == 'sparse':
        ids[::3] = -1
        ids[1::3, ::2] = -1
    counts = torch.bincount(ids[ids >= 0], minlength=160).int().npu()
    dist.all_reduce(counts)
    return x.npu(), ids.npu(), gates.npu(), counts


def make_op(dg, name, buf, routed, shared, x, ids, gates, w2_variant=VARIANT['w2'], fused=False, *,
            hadamard=False):
    if hadamard and not fused:
        raise ValueError('Hadamard requires fused input preparation')
    m = x.size(0)
    # 'six' uses the ordinary W4A8 buffer and a distinct native E2M1 packing.
    variant = 'six' if name == 'six' else (w2_variant if name == 'w2' else VARIANT[name])

    def op(stats=None):
        if m and fused:
            dst = (buf.x[:m], buf.x_sf[:m], buf.topk_idx[:m], buf.topk_weights[:m])
            if hadamard:
                dg._C._regular_prepare_into(x, ids, gates, *dst, hadamard64=True)
            else:
                dg._C._regular_prepare_into(x, ids, gates, *dst)
        elif m:
            dg._C._dynamic_mx_quant_into(x, buf.x[:m], buf.x_sf[:m], 1)
            buf.topk_idx[:m].copy_(ids)
            buf.topk_weights[:m].copy_(gates)
        # The non-projected kernel combines the shared result directly into y.
        y = x.new_empty(x.shape)
        separate = dg.fp8_fp4_mega_moe(
            y, *routed[name], buf, *shared, cumulative_local_expert_recv_stats=stats,
            activation='swiglu', low_latency=True, w2_variant=variant)
        if separate is not None:
            raise RuntimeError('Unexpected separate shared output from regular MegaMoE')
        return y

    return op


def summarize(samples, checks):
    if set(samples) != set(MMA) or len({len(v) for v in samples.values()}) != 1:
        raise ValueError('Unpaired graph samples')
    graph = {}
    for name, times in samples.items():
        if not times or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError('Invalid graph time')
        graph[name] = dict(ep_max_us=times, p50_us=statistics.median(times),
                           p95_us=sorted(times)[math.ceil(0.95 * len(times)) - 1],
                           checks_by_order=checks[name])
    for ref in ('w4', 'w8'):
        a, b = samples['w2'], samples[ref]
        graph['w2']['vs_' + ref] = dict(
            wins=sum(t < r for t, r in zip(a, b)),
            median_speedup=statistics.median(r / t for t, r in zip(a, b)),
            p50_speedup=graph[ref]['p50_us'] / graph['w2']['p50_us'],
            p50_reduction_pct=100 * (1 - graph['w2']['p50_us'] / graph[ref]['p50_us']),
            p95_reduction_pct=100 * (1 - graph['w2']['p95_us'] / graph[ref]['p95_us']))
    return graph


def benchmark(ops, buffers, x, ids, gates, gold, args, start, reference=None):
    import torch
    import torch.distributed as dist
    from ep8_decode import align, check, clear_routes

    samples = {k: [] for k in MMA}
    checks = {k: [] for k in MMA}
    for order in ORDERS[start:] + ORDERS[:start]:
        graphs, outputs = {}, {}
        for k in order:
            ops[k]()
            align()
            graphs[k] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[k]):
                outputs[k] = ops[k]()
            align()
        # Change values at the captured addresses, including route weights.
        if x.size(0):
            x.mul_(-2.)
            ids.copy_(ids.flip(1))
            gates.mul_(0.5)
        changed = (reference if reference is not None else ops['w8'])()
        align()
        for k in order:
            clear_routes(buffers[k], x.size(0))
            if x.size(0):
                buffers[k].x_sf[:x.size(0)].zero_()
            graphs[k].replay()
            align()
            checks[k].append([check(outputs[k], changed, 'replay ' + k, 0.)])
        if x.size(0):
            x.mul_(-0.5)
            ids.copy_(ids.flip(1))
            gates.mul_(2.)
        for k in order:
            graphs[k].replay()
        for i in range(args.samples // len(ORDERS)):
            for k in (order if i % 2 == 0 else reversed(order)):
                align()
                begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                begin.record()
                for _ in range(args.repeats):
                    graphs[k].replay()
                end.record()
                end.synchronize()
                us = begin.elapsed_time(end) * 1000 / args.repeats
                metric = torch.tensor([us, float(not math.isfinite(us) or us <= 0)], device='npu')
                dist.all_reduce(metric, op=dist.ReduceOp.MAX)
                elapsed, invalid = metric.tolist()
                if invalid:
                    raise RuntimeError('Invalid NPU event duration')
                samples[k].append(elapsed)
        align()
        for k in order:
            checks[k][-1].append(check(outputs[k], gold, 'timed ' + k, 0.))
            graphs[k].reset()
    return summarize(samples, checks)


def write_results(args, records, extension):
    def identifier(key):
        value = os.environ.get(key, '')
        return value if re.fullmatch(r'archive|[0-9a-f]{7,64}', value) else None

    meta = dict(args={k: v for k, v in vars(args).items() if k != 'output'},
                revision=identifier('W2_REVISION'), source_id=identifier('W2_SOURCE_ID'),
                extension_sha256=hashlib.sha256(Path(extension).read_bytes()).hexdigest(),
                dimensions=SHAPE, ep=8, transport='hccl', low_latency=True,
                mma_types=MMA, variants=dict(VARIANT, w2=args.w2_variant), shared_mma_type=MMA['w8'], a8='MXFP8',
                weight_format='mxfp2', codebook=[0.5, 2., -0.5, -2.], group_size=32,
                reference='equivalent_w8', routing='synthetic_external_topk',
                input_prepare='separate' if args.prepare == 'separate' else 'fused',
                scope='bf16_mx_quant+route_copy+regular_moe_with_shared',
                crossover_orders=ORDERS, samples_per_order=args.samples // len(ORDERS))
    report = dict(meta=meta, records=records)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    if args.share:
        with gzip.open(path.with_suffix('.share.json.gz'), 'wt', encoding='utf-8') as f:
            json.dump(report, f, separators=(',', ':'), allow_nan=False)


def run(args):
    import torch
    import torch.distributed as dist
    import torch_npu  # Register the NPU backend.
    import deep_gemm as dg
    from ep8_comm import warmup
    from ep8_decode import align, check, clear_routes
    from regular_weights import make_weights

    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl')
    if dist.get_world_size() != 8 or dg.get_num_sms() != 32 or dg._C.get_dry_run():
        raise RuntimeError('Regular EP8 requires eight live ranks with 32 AICs each')
    rank = dist.get_rank()
    warmup(torch, dist, rank)
    buffers = make_buffers(dg, dist.group.WORLD, args.capacity)
    routed, shared = make_weights(rank, w2_variant=args.w2_variant)
    records = []
    with torch.no_grad():
        cases = itertools.product(args.seeds, args.sizes, args.patterns)
        for seed, size, pattern in cases:
            if rank == 0:
                print(f'REGULAR EP8 M={size} {seed=} {pattern=}', flush=True)
            x, ids, gates, counts = inputs(rank, size, seed, pattern)
            expected = counts.chunk(8)[rank]

            def operations(fused):
                return {k: make_op(dg, k, buf, routed, shared, x, ids, gates,
                                   w2_variant=args.w2_variant, fused=fused) for k, buf in buffers.items()}

            original = operations(False)
            ops = original if args.prepare == 'separate' else operations(True)
            row = dict(seed=seed, size=size, pattern=pattern, counts=counts.tolist(), precision={})
            if args.prepare != 'separate':
                # Keep an independent oracle. A shared bug in input preparation
                # must not pass just because W8, W4 and W2 use the same code.
                gold = original['w8']().clone()
                align()
            for k in MMA:
                clear_routes(buffers[k], x.size(0))
                stats = torch.zeros_like(expected)
                y = ops[k](stats)
                align()
                if k == 'w8' and args.prepare == 'separate':
                    gold = y.clone()
                row['precision'][k] = check(y, gold, k, 0., stats, expected, expected_shape=x.shape)
            if args.task == 'perf':
                start = (args.seeds.index(seed) + args.sizes.index(size) + args.patterns.index(pattern)) % 6
                row['capture_start'] = start
                trials = [('graph', ops)]
                if args.prepare == 'compare':
                    trials.append(('separate_graph', original))
                    # Rotate for each seed even when the number of sizes is even.
                    # Each rank computes the same capture start, including empty ranks.
                    if start % 2:
                        trials.reverse()
                    row['prepare_order'] = [name for name, _ in trials]
                for name, trial in trials:
                    row[name] = benchmark(trial, buffers, x, ids, gates, gold, args, start,
                                          reference=original['w8'])
                if rank == 0:
                    print('REGULAR P50/P95 us', {k: (round(g['p50_us'], 2), round(g['p95_us'], 2))
                                                for k, g in row['graph'].items()}, flush=True)
            if rank == 0:
                records.append(row)
    align()
    for buf in reversed(buffers.values()):
        buf.destroy()
    dist.destroy_process_group()
    if rank == 0:
        write_results(args, records, dg._C.__file__)
        print(f'REGULAR exact, {len(records)} cases', flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('precision', 'perf'), default='precision')
    parser.add_argument('--w2-variant', choices=('paired', 'mul4', 'twice4', 'zip4', 'zipi', 'zipflow'), default=VARIANT['w2'])
    parser.add_argument('--prepare', choices=('separate', 'fused', 'compare'), default='separate',
                        help='Apply the same input path to W8/W4/W2. Compare times both paths on each input.')
    parser.add_argument('--sizes', type=int, nargs='+', default=[2, 8])
    parser.add_argument('--patterns', nargs='+', choices=('uniform', 'hot', 'sparse', 'zero'), default=['uniform'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[127])
    parser.add_argument('--capacity', type=int, default=4096)
    parser.add_argument('--samples', type=int, default=24, help='Total samples per graph across six capture orders')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', default='regular.json')
    parser.add_argument('--share', action='store_true')
    args = parser.parse_args(argv)
    if args.prepare != 'separate' and max(args.sizes) > 8:
        parser.error('Fused regular input preparation supports M=1..8')
    if args.prepare == 'compare' and args.task != 'perf':
        parser.error('Use --task perf with --prepare compare')
    if not 1 <= min(args.sizes) <= max(args.sizes) <= args.capacity <= 4096:
        parser.error('Require 1 <= sizes <= capacity <= 4096')
    if min(args.repeats, args.samples) < 1 or (args.task == 'perf' and args.samples % len(ORDERS)):
        parser.error('Use positive repeats and samples, with perf samples divisible by six')
    if any(len(set(v)) != len(v) for v in (args.sizes, args.seeds, args.patterns)):
        parser.error('Duplicate size, seed or pattern')
    return args


if __name__ == '__main__':
    run(parse_args())
