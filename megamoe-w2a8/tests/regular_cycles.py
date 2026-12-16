"""Single-replay diagnostics for an instrumented GLM-4.5 EP8 build only."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re

from ep8_regular import MMA, SHAPE, VARIANT, inputs, make_buffers, make_op
from regular_trace_build import MODES, SLOTS


TRACE_BYTES = 32 * 32 * 8
MAGIC = 0x52454731


def trace_spec():
    path = Path(__file__).resolve().parents[1] / 'regular_trace.json'
    if not path.is_file():
        raise RuntimeError('Requires an instrumented build with regular_trace.json')
    spec = json.loads(path.read_text())
    slots, mode = spec['slots'], spec['mode']
    if mode not in MODES or slots != SLOTS:
        raise ValueError('Invalid trace schema')
    return dict(slots=slots, mode=mode)


def validate(cores, variant, *, ranks=8):
    if ranks not in (1, 8) or len(cores) != ranks or any(len(rank) != 32 for rank in cores):
        raise ValueError(f'Expected {ranks} ranks with 32 cores each')
    for rank, block in enumerate(cores):
        for core, row in enumerate(block):
            if len(row) != 32 or row[31] != MAGIC:
                raise ValueError(f'{variant} invalid trace marker on {rank=} {core=}')
            if min(row[6], row[7]) < 0 or row[20] != 20 * row[6] + 6 * row[7]:
                raise ValueError(f'{variant} tile mismatch on {rank=} {core=}, '
                                 f'FC1={row[6]} FC2={row[7]} tiles={row[20]}')
            if not 0 <= row[30] < len(MODES):
                raise ValueError(f'{variant} invalid trace mode')
            mode = MODES[row[30]]
            # FC2 reverses the cohorts and targets a layer-local K index.
            # The recorded index counts *all* prior routed tiles, including
            # any FC1 tasks interleaved before the second FC2 task.
            consumer, producer = row[8], row[22]
            active, inactive = (consumer, producer) if (core % 2) == (mode == 'fc2') else (producer, consumer)
            if inactive or not 0 <= active <= row[20]:
                raise ValueError(f'{variant} unexpected sample side or tile on {rank=} {core=}')
            if mode == 'fc2':
                prior = active - 1 - (core // 2) % 6 - 6
                if (row[7] >= 2) != bool(active) or (active and (prior % 20 or not 0 <= prior <= row[6]*20)):
                    raise ValueError(f'{variant} wrong FC2 tile on {rank=} {core=}')
            else:
                target = 6 + ((core // 2) * 7 + core // 16) % 15
                wanted = target if mode != 'window' and row[20] >= target else 0
                if active != wanted:
                    raise ValueError(f'{variant} expected sample {wanted} on {rank=} {core=}')


def collect(torch, dist, buf, variant):
    # Move raw bytes without converting cycle counts through floating point.
    # Validate the same gathered data on every rank before the next collective.
    raw = buf.buffer[:TRACE_BYTES].clone()
    gathered = [torch.empty_like(raw) for _ in range(8)]
    dist.all_gather(gathered, raw)
    cores = torch.stack([t.cpu() for t in gathered]).view(torch.int64).reshape(8, 32, 32).tolist()
    validate(cores, variant)
    return cores


def measure(torch, dist, graph, buf, variant, turn):
    from ep8_decode import align

    # Only clear after confirming that the instrumented kernel owns this prefix.
    buf.buffer[:TRACE_BYTES].zero_()
    align()
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    us = start.elapsed_time(end) * 1000
    result = torch.tensor([us, float(not math.isfinite(us) or us <= 0)], device='npu')
    dist.all_reduce(result, op=dist.ReduceOp.MAX)
    elapsed, invalid = result.tolist()
    if invalid:
        raise RuntimeError('Invalid NPU event duration')
    return dict(variant=variant, turn=turn, ep_max_us=elapsed,
                cores=collect(torch, dist, buf, variant))


def profile(torch, dist, ops, buffers, x, counts, samples, start):
    from ep8_decode import align, check, clear_routes

    rank = dist.get_rank()
    expected = counts.chunk(8)[rank]
    precision, graphs, outputs, runs = {}, {}, {}, []
    order = ('w2', 'w4') if start % 2 == 0 else ('w4', 'w2')
    for k in ('w8', *order):
        clear_routes(buffers[k], x.size(0))
        stats = torch.zeros_like(expected)
        out = ops[k](stats)
        align()
        if k == 'w8':
            gold = out.clone()
        precision[k] = check(out, gold, k, 0., stats, expected, expected_shape=x.shape)
        if k != 'w8':
            collect(torch, dist, buffers[k], k)

    for k in order:
        graphs[k] = torch.npu.NPUGraph()
        with torch.npu.graph(graphs[k]):
            outputs[k] = ops[k]()
        align()
        graphs[k].replay()
        align()
        check(outputs[k], gold, 'warmup ' + k, 0.)
    for turn in range(samples):
        for k in (order if turn % 2 == 0 else order[::-1]):
            record = measure(torch, dist, graphs[k], buffers[k], k, turn)
            check(outputs[k], gold, f'{k} turn={turn}', 0.)
            if rank == 0:
                runs.append(record)
    align()
    for graph in graphs.values():
        graph.reset()
    return precision, runs


def save(args, spec, records, extension):
    meta = dict(args={k: v for k, v in vars(args).items() if k != 'output'}, **spec,
                ep=8, dimensions=SHAPE, mma_types=MMA, variants=dict(VARIANT, w2=args.w2_variant), transport='hccl',
                low_latency=True, repeats=1, reference='equivalent_w8', exact_each_replay=True,
                scope='instrumented_bf16_mx_quant+route_copy+regular_moe_with_shared',
                extension_sha256=hashlib.sha256(Path(extension).read_bytes()).hexdigest())
    for key in ('revision', 'source_id'):
        value = os.getenv('W2_' + key.upper(), '')
        if re.fullmatch(r'archive|[0-9a-f]{7,64}', value):
            meta[key] = value
    mode = MODES.index(spec['mode'])
    if any(core[30] != mode for row in records for run in row['runs']
           for rank in run['cores'] for core in rank):
        raise ValueError('Probe mode does not match regular_trace.json')
    data = json.dumps(dict(meta=meta, records=records), separators=(',', ':'), allow_nan=False)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)
    if args.share:
        with gzip.open(path.with_suffix('.share.json.gz'), 'wt', encoding='utf-8') as f:
            f.write(data)


def run(args):
    spec = trace_spec()
    import torch
    import torch.distributed as dist
    import torch_npu  # Register NPU support.
    import deep_gemm as dg
    from ep8_comm import warmup
    from ep8_decode import align
    from regular_weights import make_weights

    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl')
    if dist.get_world_size() != 8 or dg.get_num_sms() != 32 or dg._C.get_dry_run():
        raise RuntimeError('Requires EP8 with 32 AICs per rank and real launches')
    rank = dist.get_rank()
    warmup(torch, dist, rank)
    buffers = make_buffers(dg, dist.group.WORLD, args.capacity)
    routed, shared = make_weights(rank, w2_variant=args.w2_variant)
    records = []
    with torch.no_grad():
        for seed, size, pattern in itertools.product(args.seeds, args.sizes, args.patterns):
            if rank == 0:
                print(f'REGULAR cycles M={size} {seed=} {pattern=}', flush=True)
            x, ids, gates, counts = inputs(rank, size, seed, pattern)
            ops = {k: make_op(dg, k, buf, routed, shared, x, ids, gates, w2_variant=args.w2_variant)
                   for k, buf in buffers.items()}
            start = args.seeds.index(seed) + args.sizes.index(size) + args.patterns.index(pattern)
            precision, runs = profile(torch, dist, ops, buffers, x, counts, args.samples, start)
            if rank == 0:
                records.append(dict(size=size, seed=seed, pattern=pattern, counts=counts.tolist(),
                                    precision=precision, runs=runs))
    align()
    for buf in reversed(buffers.values()):
        buf.destroy()
    dist.destroy_process_group()
    if rank == 0:
        save(args, spec, records, dg._C.__file__)
        print(f'REGULAR cycles exact, {len(records)} cases', flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--w2-variant', choices=('paired', 'mul4', 'twice4', 'zip4', 'zipi', 'zipflow'), default=VARIANT['w2'])
    parser.add_argument('--sizes', type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument('--patterns', nargs='+', choices=('uniform', 'hot', 'sparse', 'zero'), default=['uniform'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[127])
    parser.add_argument('--capacity', type=int, default=4096)
    parser.add_argument('--samples', type=int, default=9, help='Paired turns, one replay per variant per turn')
    parser.add_argument('--output', default='regular-cycles.json')
    parser.add_argument('--share', action='store_true')
    args = parser.parse_args(argv)
    if not 1 <= min(args.sizes) <= max(args.sizes) <= args.capacity <= 4096 or args.samples < 1:
        parser.error('Use positive samples and sizes within capacity, at most 4096')
    if any(len(set(v)) != len(v) for v in (args.sizes, args.seeds, args.patterns)):
        parser.error('Duplicate size, seed or pattern')
    return args


if __name__ == '__main__':
    run(parse_args())
