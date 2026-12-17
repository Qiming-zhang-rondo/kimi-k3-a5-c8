"""Single-NPU regular GLM layer with 20 local experts. EP1 timings exclude peer traffic."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from types import SimpleNamespace

from ep8_regular import MMA, SHAPE, make_op


LOCAL = dict(SHAPE, num_experts=20)
ACTIVE = {f'active{n}': n for n in (8, 12, 16, 20)}


TRACE_BITS = ('zipbits', 'zipahead', 'zipa8')
TRACE_NATIVE = (*TRACE_BITS, 'zipnative')


def make_buffers(dg, capacity):
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    config = dict(num_max_tokens_per_rank=capacity, **LOCAL)
    nbytes = max(dg._C.get_symm_buffer_size_for_mega_moe(num_ranks=1, mma_type=mma, **config)[0]
                 for mma in MMA.values())
    handle = dg._C._local_moe_buffer(nbytes)
    base = SimpleNamespace(group=group, handle=handle, buffer=handle.buffer)
    return {name: dg.SymmBuffer(group, base=base, mma_type=mma, **config) for name, mma in MMA.items()}


def inputs(torch, size, seed, pattern):
    gen = torch.Generator().manual_seed(31 * seed + size)
    x = torch.randn(size, 5120, generator=gen, dtype=torch.bfloat16)
    gates = torch.randn(size, 8, generator=gen).softmax(-1)
    if pattern == 'uniform':
        ids = torch.rand(size, 20, generator=gen).topk(8).indices
    elif pattern == 'hot':
        ids = torch.arange(8).repeat(size, 1)
    else:
        n = ACTIVE[pattern]
        if size * 8 < n:
            raise ValueError('Requested more active experts than routes')
        pool = torch.randperm(20, generator=gen)[:n]
        ids = pool[torch.arange(size * 8) % n].reshape(size, 8)
    return x, ids.contiguous(), gates


def rotate(names, i):
    i %= len(names)
    return names[i:] + names[:i]


def schedule(names, samples, start):
    """Rotate both capture slots and replay positions. Every turn times each graph once."""
    q, r = divmod(samples, len(names))
    for i in range(min(len(names), samples)):
        order = rotate(names, i + start)
        yield order, [rotate(order if j % 2 == 0 else order[::-1], j // 2)
                      for j in range(q + (i < r))]


def summarize(samples):
    if not samples or len({len(v) for v in samples.values()}) != 1:
        raise ValueError('Unpaired samples')
    out = {}
    for name, values in samples.items():
        if not values or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Invalid graph time')
        out[name] = dict(samples_us=values, p50_us=median(values),
                         p95_us=sorted(values)[math.ceil(.95 * len(values)) - 1])
    for name, graph in out.items():
        for ref in ('w4', 'zip4', 'w8'):
            if ref == name or ref not in out:
                continue
            paired = list(zip(samples[name], samples[ref]))
            graph['vs_' + ref] = dict(wins=sum(t < b for t, b in paired),
                                      paired_median_speedup=median(b / t for t, b in paired),
                                      p50_reduction_pct=100 * (1 - graph['p50_us'] / out[ref]['p50_us']),
                                      p95_reduction_pct=100 * (1 - graph['p95_us'] / out[ref]['p95_us']))
    return out


def trace_replays(torch, ops, buffers, check, gold, expected, args, start):
    """Capture a single replay per sample. Never report latency on an instrumented build."""
    from regular_cycles import TRACE_BYTES, MODES, validate

    npu = torch.npu
    runs = []
    graphs, outputs = {}, {}
    for name in rotate(args.variants, start):
        graph = graphs[name] = npu.NPUGraph()
        with npu.graph(graph, stream=npu.current_stream(), pool=npu.graph_pool_handle()):
            outputs[name] = ops[name]()
        npu.synchronize()
        graph.replay()
        check(name, outputs[name], gold, expected, 'trace warmup')
    for turn in range(args.samples):
        for name in rotate(args.variants, start + turn):
            buf = buffers['w4' if name == 'w4' else 'w2']
            raw = buf.buffer[:TRACE_BYTES]
            raw.zero_()
            outputs[name].view(torch.int16).fill_(-1)
            graphs[name].replay()
            check(name, outputs[name], gold, expected, 'trace')
            cores = raw.cpu().view(torch.int64).reshape(32, 32).tolist()
            validate([cores], name, ranks=1)
            if any(c[30] != MODES.index(args.trace_mode) for c in cores):
                raise ValueError('Trace mode differs from build marker')
            runs.append(dict(variant=name, turn=turn, cores=cores))
    for graph in graphs.values():
        graph.reset()
    return dict(runs=runs)


def measure(torch, dg, buffers, weights, args, size, seed, pattern, start):
    npu = torch.npu
    routed, shared = weights
    source = inputs(torch, size, seed, pattern)
    x, ids, gates = source
    changed = (-x * 2, (ids.flip(1) + 1) % 20, gates * .5)
    bound = tuple(t.npu() for t in source)

    def bind(values):
        for dest, src in zip(bound, values):
            dest.copy_(src)

    def counts(values):
        return torch.bincount(values[1].flatten(), minlength=20).int()

    def fmt(name):
        return name if name in ('w4', 'w8') else 'w2'

    def op(name, fused):
        layout = 'zipbits' if name in TRACE_BITS else name
        layers = {'w2': routed[layout]} if name in TRACE_NATIVE else routed
        return make_op(dg, fmt(name), buffers[fmt(name)], layers, shared, *bound, w2_variant=name, fused=fused)

    def clear(name='w8'):
        # A missed write must not reuse a previous variant's inputs or receive counts.
        buf = buffers[fmt(name)]
        buf.x[:size].view(torch.uint8).zero_()
        buf.x_sf[:size].zero_()
        buf.topk_idx[:size].fill_(-1)
        buf.topk_weights[:size].zero_()
        buf._expert_recv_count.fill_(-1)

    precision, trace_refs = {}, {}

    def check(name, y, gold, expected, stage, stats=None, recv=None):
        label = f'{stage} {name}'
        actual = y.cpu()
        if getattr(args, 'trace_mode', None) and name in TRACE_NATIVE:
            from six_decode import errors
            invalid, differs, worst, max_abs = errors(torch, actual, gold)
            if invalid or worst > 1e-5:
                raise AssertionError(f'{label} invalid result or row error {worst}')
            if stage == 'eager':
                trace_refs[name] = actual.clone()
                precision[name] = dict(exact=not differs, max_row_error=worst, max_abs=max_abs, counts_exact=True)
            elif not torch.equal(actual, trace_refs[name]):
                raise AssertionError(f'{label} trace replay differs from eager')
        elif (actual.dtype != torch.bfloat16 or actual.shape != source[0].shape or
              not torch.isfinite(actual.float()).all() or not torch.equal(actual, gold)):
            raise AssertionError(f'{label} output differs from separate W8')
        elif stage == 'eager':
            precision[name] = dict(exact=True, counts_exact=True)
        if recv is None:
            recv = buffers[fmt(name)]._expert_recv_count
        if not torch.equal(recv.cpu().flatten(), expected) or (stats is not None and not torch.equal(stats.cpu(), expected)):
            raise AssertionError(f'{label} route counts differ')

    reference = op('w8', False)
    ops = {name: op(name, args.prepare == 'fused') for name in args.variants}
    expected, updated = counts(source), counts(changed)
    if torch.equal(expected, updated):
        # Rotating a perfectly balanced route histogram leaves it unchanged.
        used = set(changed[1][0].tolist())
        changed[1][0, 0] = next(i for i in range(20) if i not in used)
        updated = counts(changed)
    clear()
    gold = reference().cpu().clone()
    for name, fn in ops.items():
        clear(name)
        stats = torch.zeros(20, dtype=torch.int32, device='npu')
        check(name, fn(stats), gold, expected, 'eager', stats)
        fn()  # Warm the no-stats launch before capture.
    if getattr(args, 'trace_mode', None):
        return dict(size=size, seed=seed, pattern=pattern, counts=expected.tolist(),
                    active_experts=int((expected > 0).sum()),
                    precision=precision, **trace_replays(torch, ops, buffers, check, gold, expected, args, start))
    bind(changed)
    clear()
    new_gold = reference().cpu().clone()
    bind(source)
    npu.synchronize()
    samples = {name: [] for name in ops}
    orders = list(schedule(args.variants, args.samples, start))
    begin, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
    timed_recv = {name: torch.empty_like(buffers[fmt(name)]._expert_recv_count) for name in ops}
    for order, turns in orders:
        graphs, outputs = {}, {}
        for name in order:
            graph = graphs[name] = npu.NPUGraph()
            with npu.graph(graph, stream=npu.current_stream(), pool=npu.graph_pool_handle()):
                outputs[name] = ops[name]()
            npu.synchronize()
        spans = sorted((y.data_ptr(), y.data_ptr() + y.nbytes) for y in outputs.values())
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise AssertionError('Graph outputs overlap')
        for stage, values, ref, routes in (('updated', changed, new_gold, updated),
                                           ('restored', source, gold, expected)):
            bind(values)
            for name in order:
                clear(name)
                outputs[name].view(torch.int16).fill_(-1)  # BF16 NaN sentinel.
                graphs[name].replay()
                check(name, outputs[name], ref, routes, stage)
        for name in order:
            graphs[name].replay()
        for y in outputs.values():
            y.view(torch.int16).fill_(-1)
        npu.synchronize()
        for i, turn in enumerate(turns):
            for name in turn:
                graph = graphs[name]
                begin.record()
                for _ in range(args.repeats):
                    graph.replay()
                end.record()
                end.synchronize()
                samples[name].append(begin.elapsed_time(end) * 1000 / args.repeats)
                if i == len(turns) - 1:
                    # The next graph overwrites this shared slot. Snapshot it outside the events.
                    timed_recv[name].copy_(buffers[fmt(name)]._expert_recv_count)
        for name in order:
            check(name, outputs[name], gold, expected, 'timed', recv=timed_recv[name])
            graphs[name].reset()
    return dict(size=size, seed=seed, pattern=pattern, counts=expected.tolist(),
                active_experts=int((expected > 0).sum()), updated_counts=updated.tolist(),
                orders=orders, precision={k: dict(exact=True, counts_exact=True,
                    updated_checks=len(orders), restored_checks=len(orders), timed_checks=len(orders)) for k in ops},
                graph=summarize(samples))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cycles', action='store_true', help='Single-replay diagnostics in a trace build')
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--variants', nargs='+', default=['w4', 'zip4', 'w8'],
                   help='w4, w8 or W2 variants sharing the zip4 layout')
    p.add_argument('--sizes', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--patterns', nargs='+', choices=('uniform', 'hot', *ACTIVE), default=['uniform', 'hot'])
    p.add_argument('--seeds', type=int, nargs='+', default=[127])
    p.add_argument('--samples', type=int, default=24)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--prepare', choices=('separate', 'fused'), default='fused')
    p.add_argument('--capacity', type=int, default=256)
    p.add_argument('--output', type=Path, default=Path('results/regular-local.json'))
    args = p.parse_args(argv)
    if args.device < 0 or min(args.samples, args.repeats) < 1:
        p.error('Use a nonnegative device and positive samples and repeats')
    if not 1 <= min(args.sizes) <= max(args.sizes) <= args.capacity <= 4096:
        p.error('Require 1 <= sizes <= capacity <= 4096')
    if args.prepare == 'fused' and max(args.sizes) > 8:
        p.error('Fused preparation supports sizes 1..8')
    if any(len(v) != len(set(v)) for v in (args.variants, args.sizes, args.seeds, args.patterns)):
        p.error('Duplicate variant, size, seed or pattern')
    if any(not re.fullmatch(r'w[48]|zip[a-z0-9_]+', name) for name in args.variants):
        p.error('Use w4, w8 and explicit zip4-compatible W2 variants')
    if min(ACTIVE.get(k, 8) for k in args.patterns) > max(args.sizes) * 8:
        p.error('No requested active count is reachable with these sizes')
    if not args.cycles and set(TRACE_NATIVE).intersection(args.variants):
        p.error('Use ziplocal to time six-lane W2 variants')
    if set(TRACE_NATIVE).intersection(args.variants) and max(args.sizes) > 64:
        p.error('Native W2 trace requires M<=64')
    if args.cycles and ('w8' in args.variants or args.repeats != 1):
        p.error('Tracing needs --repeats 1 and explicit variants excluding w8')
    return args


def main():
    args = parse_args()
    if (Path(__file__).resolve().parents[1] / 'regular_trace.json').exists() != args.cycles:
        raise RuntimeError('Run localcycles only on a diagnostic tree and localmoe only on a clean build')
    if args.cycles:
        from regular_cycles import trace_spec
        spec = trace_spec()
        args.trace_mode = spec['mode']
    import torch
    import torch_npu  # Register the NPU backend.
    torch.set_num_threads(1)
    torch.npu.set_device(args.device)
    import deep_gemm as dg
    from deep_gemm.mega.inference import _W2_VARIANTS
    from regular_weights import make_weights
    for name in args.variants:
        if name.startswith('zip') and name not in _W2_VARIANTS:
            raise ValueError(f'This build does not support {name}')
    if dg._C.get_dry_run() or dg.get_num_sms() != 32:
        raise RuntimeError('Requires a live 32-AIC device')
    records, skipped = [], []
    stream = torch.npu.Stream()
    with torch.no_grad(), torch.npu.stream(stream):
        buffers = make_buffers(dg, args.capacity)
        layouts = tuple(dict.fromkeys('zipbits' if v in TRACE_BITS else v
                                      for v in args.variants if v in TRACE_NATIVE))
        weights = make_weights(0, w2_variant=layouts or 'zip4')
        for seed, size, pattern in itertools.product(args.seeds, args.sizes, args.patterns):
            if ACTIVE.get(pattern, 8) > 8 * size:
                skipped.append(dict(size=size, seed=seed, pattern=pattern, reason='insufficient_routes'))
                continue
            print(f'REGULAR EP1 M={size} {seed=} {pattern=}', flush=True)
            start = args.seeds.index(seed) + args.sizes.index(size) + args.patterns.index(pattern)
            row = measure(torch, dg, buffers, weights, args, size, seed, pattern, start)
            records.append(row)
            if args.cycles:
                print('checked trace', args.trace_mode, len(row['runs']), flush=True)
                continue
            print('exact P50/P95 us', {k: (round(v['p50_us'], 2), round(v['p95_us'], 2))
                                       for k, v in row['graph'].items()}, flush=True)
        torch.npu.synchronize()
        for buf in buffers.values():
            buf.destroy()
    source_id = os.environ.get('W2_SOURCE_ID', '')
    meta = dict(ep=1, transport='local', dimensions=LOCAL, low_latency=True, weight_layout='+'.join(('zip4', *layouts)),
                reference='separate_equivalent_w8', scope='bf16_quant+route_copy+regular_moe_with_shared',
                source_id=source_id if re.fullmatch('[0-9a-f]{64}', source_id) else None,
                args={k: v for k, v in vars(args).items() if k != 'output'})
    if args.cycles:
        meta.update(scope='instrumented_local_replay', trace=spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(meta=meta, records=records, skipped=skipped), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
