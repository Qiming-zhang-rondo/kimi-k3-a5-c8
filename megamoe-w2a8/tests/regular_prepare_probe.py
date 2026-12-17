"""One-NPU regular GLM preparation only. No HCCL group, router or expert weights."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


MODES = ('serial', 'fused')
H64_MODES = ('fused', 'fused_h64')
FIELDS = ('x', 'sf', 'ids', 'gates')


def cases(torch, m, seed):
    gen = torch.Generator().manual_seed(seed + m)
    random = torch.randn(m, 5120, generator=gen, dtype=torch.bfloat16)
    ids = torch.rand(m, 160, generator=gen).topk(8).indices.contiguous()
    gates = torch.randn(m, 8, generator=gen).softmax(-1)
    # Repeated groups exercise both sides of each strip and each K32 scale.
    finite = torch.tensor([0., -0., 2.**-133, -2.**-126, 1., -1., 1.0625, 1.1875,
                           1.9375, 2., 3.875, 7.75, 127., 128., 240., 256.,
                           447., 448., 450., 480., -448., -450., 512., 1024.,
                           2.**-12, 2.**-9, 2.**-8, -2.**-7, 2.**-6, -0.5, 0.5, 0.25],
                          dtype=torch.bfloat16).repeat(m, 160)
    for i, value in enumerate((2.**-133, 2.**-126, 1., 448., torch.finfo(torch.bfloat16).max)):
        finite.view(m, 160, 32)[:, i::8, :] = value
    special = finite.clone()
    for i, value in enumerate((math.inf, -math.inf, math.nan)):
        special.view(m, 160, 32)[:, i::4, -1] = value
    masked = ids.flip(1)
    masked[:, ::2] = -1
    return dict(random=(random, ids, gates), zero=(torch.zeros_like(random), masked, torch.zeros_like(gates)),
                finite=(finite, masked, gates.flip(1)), nonfinite=(special, ids, -gates),
                updated=(-random * 16, ids.flip(1), gates * .5))


def prepare(native, mode, src, dst):
    x, ids, gates = src
    if mode == 'fused':
        native._regular_prepare_into(x, ids, gates, *dst)
    elif mode == 'fused_h64':
        native._regular_prepare_into(x, ids, gates, *dst, hadamard64=True)
    else:
        native._dynamic_mx_quant_into(x, dst[0], dst[1], 1)
        dst[2].copy_(ids)
        dst[3].copy_(gates)


def schedule(i, modes=MODES):
    # Each capture order runs once in each replay order per four paired samples.
    return i % 2, modes if i % 4 in (0, 3) else modes[::-1]


def summarize(samples, modes=MODES):
    a, b = (samples[k] for k in modes)
    if not a or len(a) != len(b) or any(not math.isfinite(t) or t <= 0 for t in a + b):
        raise ValueError('Invalid paired device times')
    times = {k: dict(samples_us=q, p50_us=median(q), p95_us=sorted(q)[math.ceil(.95 * len(q)) - 1])
             for k, q in samples.items()}
    times[f'{modes[1]}_vs_{modes[0]}'] = dict(
        wins=sum(y < x for x, y in zip(a, b)),
        paired_median_speedup=median(x / y for x, y in zip(a, b)),
        p50_saved_us=median(a) - median(b),
        p50_reduction_pct=100 * (1 - median(b) / median(a)))
    if modes == H64_MODES:
        times['h64_delta_us'] = median(b) - median(a)
    return times


def measure(torch, native, m, args):
    npu = torch.npu
    modes = H64_MODES if args.hadamard else MODES
    inputs = cases(torch, m, args.seed)
    if args.hadamard:
        # Test ordinary finite values, isolated basis vectors and consecutive
        # input updates. Extreme BF16 inputs can overflow inside an FP32 FWHT.
        inputs = {k: inputs[k] for k in ('random', 'zero', 'updated')}
        basis = torch.eye(64, dtype=torch.bfloat16).repeat((m * 80 + 63) // 64, 1)
        inputs['basis'] = (basis[:m * 80].reshape(m, 5120), *inputs['random'][1:])
    values = {k: tuple(t.contiguous().npu() for t in v) for k, v in inputs.items()}

    def allocate():
        return tuple(torch.empty((m, n), dtype=dtype, device='npu') for n, dtype in
                     ((5120, torch.float8_e4m3fn), (80, torch.int16), (8, torch.int64), (8, torch.float32)))

    # Graphs bind addresses. Recapture on disjoint storage, then update each
    # captured input in place. Keep both address sets live until graph reset.
    sources = [tuple(t.clone() for t in values['random']) for _ in range(2)]
    if any(a.data_ptr() == b.data_ptr() for a, b in zip(*sources)):
        raise RuntimeError('Expected distinct capture inputs')
    reference = allocate()
    targets = [{k: allocate() for k in order} for order in (modes, modes[::-1])]
    graphs = [{}, {}]
    checks, failures = [], []

    def compare(stage, name, mode, out, gold):
        mismatches = {}
        for field, actual, expected in zip(FIELDS, out, gold):
            a, b = (v.view(torch.uint8).cpu().flatten() for v in (actual, expected))
            bad = (a != b).nonzero().flatten()
            if len(bad):
                i = int(bad[0])
                mismatches[field] = dict(count=len(bad), byte=i, actual=int(a[i]), expected=int(b[i]))
        label = f'{stage}/{name}/{mode}'
        checks.append(label)
        if mismatches:
            failures.append(dict(check=label, mismatches=mismatches))

    def poison(out):
        for t in out:
            t.view(torch.uint8).fill_(0xA5)

    def gold(src, mode):
        if mode == 'fused_h64':
            from hadamard_ref import hadamard64
            src = (hadamard64(src[0].cpu()).npu(), *src[1:])
        prepare(native, 'serial', src, reference)
        # IDs and weights must also match the original external routes.
        return reference[:2] + src[1:]

    stream = npu.Stream()
    stream.wait_stream(npu.current_stream())
    with npu.stream(stream):
        for idx, order in enumerate((modes, modes[::-1])):
            for mode in order:
                dst = targets[idx][mode]
                for _ in range(3):
                    prepare(native, mode, sources[idx], dst)
                npu.synchronize()
                graph = graphs[idx][mode] = npu.NPUGraph()
                with npu.graph(graph, stream=stream, pool=npu.graph_pool_handle()):
                    # Repetition inside the graph separates device throughput
                    # from host launch gaps between very short graph replays.
                    for _ in range(args.inner):
                        prepare(native, mode, sources[idx], dst)
                npu.synchronize()

        for name, src in values.items():
            for mode in modes:
                ref = gold(src, mode)
                out = targets[0][mode]
                poison(out)
                prepare(native, mode, src, out)
                compare('eager', name, mode, out, ref)
                for idx, bound in enumerate(sources):
                    for dst, fresh in zip(bound, src):
                        dst.copy_(fresh)
                    out = targets[idx][mode]
                    poison(out)
                    graphs[idx][mode].replay()
                    compare(f'graph{idx}', name, mode, out, ref)

        # Time the same random data for both captures, outside all validation.
        for bound in sources:
            for dst, fresh in zip(bound, values['random']):
                dst.copy_(fresh)
        samples = {k: [] for k in modes}
        start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
        for i in range(args.samples + 4):
            idx, order = schedule(i, modes)
            for mode in order:
                graph = graphs[idx][mode]
                start.record()
                for _ in range(args.repeats):
                    graph.replay()
                end.record()
                end.synchronize()
                if i >= 4:
                    samples[mode].append(start.elapsed_time(end) * 1000 / (args.repeats * args.inner))
        for idx, pair in enumerate(graphs):
            for mode, graph in pair.items():
                ref = gold(values['random'], mode)
                compare(f'timed{idx}', 'random', mode, targets[idx][mode], ref)
                graph.reset()
    return dict(exact=not failures, checks=checks, failures=failures, **summarize(samples, modes))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--sizes', nargs='+', type=int, default=list(range(1, 9)))
    parser.add_argument('--seed', type=int, default=9013)
    parser.add_argument('--samples', type=int, default=40)
    parser.add_argument('--repeats', type=int, default=32)
    parser.add_argument('--inner', type=int, default=1, help='Preparation calls captured per graph replay')
    parser.add_argument('--hadamard', action='store_true', help='Compare fused preparation without and with H64')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = Path('results/regular-h64.json' if args.hadamard else 'results/regular-prepare.json')
    if (not 1 <= min(args.sizes) <= max(args.sizes) <= 64 or len(set(args.sizes)) != len(args.sizes)
            or not 1 <= args.inner <= 64 or min(args.samples, args.repeats) < 1 or args.device < 0):
        parser.error('Use unique sizes 1..64, inner 1..64, positive samples and repeats, and a nonnegative device')
    return args


def main():
    args = parse_args()
    import torch
    import torch_npu  # Register NPU support.
    torch.npu.set_device(args.device)
    import deep_gemm as dg
    if dg._C.get_dry_run():
        raise RuntimeError('Requires real NPU launches')
    rows = {}
    modes = H64_MODES if args.hadamard else MODES
    with torch.no_grad():
        for m in args.sizes:
            row = rows[m] = measure(torch, dg._C, m, args)
            print('REGULAR_PREPARE', m, 'exact', row['exact'], 'P50 us',
                  {k: round(row[k]['p50_us'], 3) for k in modes}, flush=True)
    exact = all(row['exact'] for row in rows.values())
    report = dict(scope='regular_prepare_only', devices=1, hidden=5120, topk=8, seed=args.seed,
                  sizes=args.sizes, samples=args.samples, repeats=args.repeats, inner=args.inner, exact=exact,
                  capture_orders=[modes, modes[::-1]], schedule_period=[schedule(i, modes) for i in range(4)],
                  fields=FIELDS, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False) + '\n')
    if not exact:
        raise SystemExit('Byte mismatch. Inspect failures in the saved report before using timings.')


if __name__ == '__main__':
    main()
