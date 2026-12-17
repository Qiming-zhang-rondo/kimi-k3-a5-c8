"""Single-device and EP8 checks for regular W4A8 Decode with six FP4 activation lanes."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import re

import ep8_regular as regular
import regular_local as local


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ep8', action='store_true')
    p.add_argument('--device', type=int, default=0, help='Logical device for EP1')
    p.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--seeds', type=int, nargs='+', default=[9013])
    p.add_argument('--patterns', nargs='+', choices=['uniform', 'hot', 'sparse', 'zero'], default=['uniform'])
    p.add_argument('--capacity', type=int, default=256)
    p.add_argument('--prepare', choices=['fused', 'separate'], default='fused')
    p.add_argument('--samples', type=int, default=24)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--eager-only', action='store_true', help='Check outputs and expert counts without graph timing')
    p.add_argument('--max-row-error', type=float, default=0.,
                   help='Six only. Maximum sum((actual-ref)^2)/sum(actual^2+ref^2) per row. Default requires exact BF16.')
    p.add_argument('--output', type=Path)
    a = p.parse_args(argv)
    if not 1 <= min(a.sizes) <= max(a.sizes) <= min(8, a.capacity) or a.capacity > 4096:
        p.error('Require 1 <= M <= 8 and M <= capacity <= 4096')
    if a.device < 0 or (a.ep8 and a.device) or ('zero' in a.patterns and not a.ep8):
        p.error('Only EP1 uses --device. The zero pattern needs EP8.')
    if min(a.samples, a.repeats) <= 0 or not 0 <= a.max_row_error < 1:
        p.error('Use positive samples and repeats, and 0 <= max-row-error < 1')
    if any(len(set(seq)) != len(seq) for seq in (a.sizes, a.seeds, a.patterns)):
        p.error('Duplicate size, seed or pattern')
    if a.output is None:
        a.output = Path('results/six-ep8.json' if a.ep8 else 'results/six-local.json')
    return a


def errors(torch, actual, ref):
    if actual.shape != ref.shape or actual.dtype != ref.dtype or actual.dtype != torch.bfloat16:
        return [1., 0., 0., 0.]
    a, b = actual.float(), ref.float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return [1., 0., 0., 0.]
    if not a.numel():
        return [0.] * 4
    delta = a.double() - b.double()
    row = delta.square().sum(1) / (a.double().square() + b.double().square()).sum(1).clamp_min(1e-30)
    return [0., float(not torch.equal(a, b)), row.max().item(), delta.abs().max().item()]


def measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, start):
    npu, dist = torch.npu, torch.distributed

    def sync():
        npu.synchronize()
        if args.ep8:
            dist.barrier()
            npu.synchronize()

    def maximum(metrics):
        if not args.ep8:
            return metrics
        t = torch.tensor(metrics, dtype=torch.float32, device='npu')
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.tolist()

    if args.ep8:
        x, ids, gates, counts = regular.inputs(rank, size, seed, pattern)
        counts = counts.cpu()
    else:
        src = local.inputs(torch, size, seed, 'uniform' if pattern == 'sparse' else pattern)
        if pattern == 'sparse':
            src[1][::3] = -1
            src[1][1::3, ::2] = -1
        counts = torch.bincount(src[1][src[1] >= 0], minlength=20).int()
        x, ids, gates = (t.npu() for t in src)
    m = x.size(0)
    row = dict(size=size, seed=seed, pattern=pattern, counts=counts.tolist(), precision={}, checks=[])
    routed, shared = weights
    bufs = dict(w8=buffers['w8'], w4=buffers['w4'], six=buffers['w4'])
    ops = {key: regular.make_op(dg, key, buf, routed, shared, x, ids, gates,
                                fused=key != 'w8' and args.prepare == 'fused')
           for key, buf in bufs.items()}

    def clear(key):
        buf = bufs[key]
        if m:
            buf.x[:m].view(torch.uint8).zero_()
            buf.x_sf[:m].zero_()
            buf.topk_idx[:m].fill_(-1)
            buf.topk_weights[:m].zero_()
        buf._expert_recv_count.fill_(-1)

    def check(key, y, ref, expected, stage, stats=None, replay_ref=None):
        actual = y.cpu()
        # The workspace records [source rank, local expert]. The reference
        # histogram and cumulative stats already sum over all source ranks.
        received = bufs[key]._expert_recv_count.cpu()
        wrong = (received.shape != (8 if args.ep8 else 1, expected.numel())
                 or bool((received < 0).any())
                 or not torch.equal(received.sum(0), expected)
                 or (stats is not None and not torch.equal(stats.cpu(), expected)))
        mismatch = replay_ref is not None and not torch.equal(actual, replay_ref)
        metrics = errors(torch, actual, ref)
        bad, differs, worst, max_abs, wrong, mismatch = maximum(
            metrics + [float(wrong), float(mismatch or actual.shape != x.shape)])
        result = dict(exact=not differs, counts_exact=not wrong, max_row_error=worst, max_abs=max_abs)
        limit = args.max_row_error if key == 'six' else 0.
        if bad or wrong or mismatch or worst > limit or (not limit and differs):
            raise AssertionError(f'{stage} {key} vs W8: {result}, invalid={bad}, replay_mismatch={mismatch}')
        row['checks'].append(dict(stage=stage, variant=key, **result))
        if stage == 'eager':
            row['precision'][key] = result
        return actual

    def eager(hist, stage):
        expected = hist.chunk(8)[rank] if args.ep8 else hist
        refs = {}
        for key, fn in ops.items():
            clear(key)
            stats = torch.zeros(20, dtype=torch.int32, device='npu')
            sync()
            y = fn(stats)
            sync()
            ref = y.cpu() if key == 'w8' else refs['w8']
            refs[key] = check(key, y, ref, expected, stage, stats)
        return refs, expected

    refs, expect = eager(counts, 'eager')
    if args.eager_only:
        return row
    original = (x.clone(), ids.clone(), gates.clone())
    # Rotate valid global expert IDs, retaining masked routes and zero-input ranks.
    routes = ids.cpu().flip(1)
    valid = routes >= 0
    routes[valid] = (routes[valid] + 1) % len(counts)
    changed = (-2 * x, routes.npu(), .5 * gates)

    def bind(values):
        for dst, src in zip((x, ids, gates), values):
            dst.copy_(src)

    bind(changed)
    changed_refs, changed_expect = eager(counts.roll(1), 'changed_eager')
    bind(original)
    samples = {'w4': [], 'six': []}
    orders = list(local.schedule(list(samples), args.samples, start))
    begin, end = (npu.Event(enable_timing=True) for _ in range(2))
    for order, turns in orders:
        graphs, out = {}, {}
        for key in order:
            ops[key]()  # Prime the no-stats invocation outside capture.
            sync()
            graphs[key] = npu.NPUGraph()
            with npu.graph(graphs[key], stream=npu.current_stream(), pool=npu.graph_pool_handle()):
                out[key] = ops[key]()
            sync()
        # Separate pools must not alias one another, even after recapture.
        spans = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in out.values())
        if maximum([float(spans[0][1] > spans[1][0])])[0]:
            raise AssertionError('Six and W4 captured outputs overlap')
        for stage, values, gold, hist in [('updated', changed, changed_refs, changed_expect),
                                          ('restored', original, refs, expect)]:
            bind(values)
            for key in order:
                clear(key)
                if m:
                    out[key].view(torch.int16).fill_(-1)
                sync()
                graphs[key].replay()
                sync()
                check(key, out[key], gold['w8'], hist, stage, replay_ref=gold[key])
        for i, turn in enumerate(turns):
            for key in turn:
                last = i == len(turns) - 1
                if last:
                    if m:
                        out[key].view(torch.int16).fill_(-1)
                    bufs[key]._expert_recv_count.fill_(-1)
                sync()
                begin.record()
                for _ in range(args.repeats):
                    graphs[key].replay()
                end.record()
                end.synchronize()
                us = begin.elapsed_time(end) * 1000 / args.repeats
                elapsed, invalid = maximum([us, float(not math.isfinite(us) or us <= 0)])
                if invalid:
                    raise RuntimeError('Invalid NPU event duration')
                samples[key].append(elapsed)
                if last:
                    check(key, out[key], refs['w8'], expect, 'timed', replay_ref=refs[key])
        for graph in graphs.values():
            graph.reset()
    row.update(orders=orders, graph=local.summarize(samples))
    return row


def run(args):
    import torch
    import torch.distributed as dist
    import torch_npu
    from regular_weights import make_weights

    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']) if args.ep8 else args.device)
    import deep_gemm as dg
    if dg._C.get_dry_run() or dg.get_num_sms() != 32:
        raise RuntimeError('Requires a live 32-AIC device')
    if args.ep8:
        from ep8_comm import warmup
        dist.init_process_group('hccl')
        if dist.get_world_size() != 8:
            raise RuntimeError('Expected EP8')
        rank = dist.get_rank()
        warmup(torch, dist, rank)
        buffers = regular.make_buffers(dg, dist.group.WORLD, args.capacity)
    else:
        rank = 0
        buffers = local.make_buffers(dg, args.capacity)
    torch.npu.synchronize()
    records = []
    with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
        weights = make_weights(rank, w2_variant='six')
        for i, (seed, size, pattern) in enumerate(itertools.product(args.seeds, args.sizes, args.patterns)):
            if rank == 0:
                print('six Decode', size, seed, pattern, flush=True)
            row = measure(torch, dg, buffers, weights, args, rank, seed, size, pattern, i)
            if rank == 0:
                records.append(row)
                print('precision', row['precision'], flush=True)
                if 'graph' in row:
                    print('P50/P95 us', {k: (round(g['p50_us'], 2), round(g['p95_us'], 2))
                                        for k, g in row['graph'].items()}, flush=True)
        torch.npu.synchronize()
    for buf in reversed(buffers.values()):
        buf.destroy()
    if args.ep8:
        dist.destroy_process_group()
    if rank == 0:
        def identifier(key):
            value = os.environ.get(key, '')
            return value if re.fullmatch(r'archive|[0-9a-f]{7,64}', value) else None

        meta = dict(ep=8 if args.ep8 else 1, transport='hccl' if args.ep8 else 'local',
                    source_id=identifier('W2_SOURCE_ID'), revision=identifier('W2_REVISION'),
                    dimensions=regular.SHAPE if args.ep8 else local.LOCAL, low_latency=True,
                    scope='bf16_quant+route_copy+regular_moe_with_shared',
                    reference='separate_equivalent_w8', weight_format='all_e2m1_codes', group_size=32,
                    comparison='native_six_vs_base_w4', sample='ep_max_us' if args.ep8 else 'local_us',
                    args={k: v for k, v in vars(args).items() if k != 'output'})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(meta=meta, records=records), indent=2, allow_nan=False))
        print('results:', args.output, flush=True)


if __name__ == '__main__':
    run(parse_args())
