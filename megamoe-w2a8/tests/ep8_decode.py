"""M2 EP8 decode with identical routed weights in W2, W8 and optional packed W4."""
import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
import deep_gemm as dg
from ep8_comm import make_buffer, warmup
from decode_phases import profile_phases
from route_controls import ROUTE_CONTROLS, controlled_routes
from compare_decode import (FRONT_VARIANTS, MUL_VARIANTS, add_w4_reductions, capture_orders, decode_dimensions,
                            decode_controls, validate_decode_variants)

W8 = 'fp8xfp8+fp8xfp8'
W4 = 'fp8xfp4+fp8xfp4'
W2 = {'mxfp2': 'fp8xmxfp2+fp8xmxfp2', 'int2': 'fp8xint2+fp8xint2'}
# Independent reference in code order 00, 01, 10, 11. Neither weight packing
# nor device conversion provides the values used to construct the W8 baseline.
CODEBOOK = {'mxfp2': (0.5, 2., -0.5, -2.), 'int2': (0, 1, -2, -1)}
E2M1 = {'mxfp2': (1, 4, 9, 12), 'int2': (0, 2, 12, 10)}


def pack_w4(codes, weight_format):
    """Encode the exact same four numbers as FP4, even K in the low nibble."""
    table = torch.tensor(E2M1[weight_format], dtype=torch.uint8)
    pairs = (table[:, None] << 4) | table[None, :]
    indices = (codes[..., 0::2] & 3) | ((codes[..., 1::2] & 3) << 2)
    return pairs.flatten()[indices.int()].view(torch.int8)


def routed_weights(rank, weight_format, compare_w4=False, include_mul=False):
    # Stage four experts at a time. CPU reference conversion is independent of
    # the kernel unpacker. Nonuniform per-K32 exponents expose misplaced scales.
    gen = torch.Generator().manual_seed(1729 + rank)
    codebook = torch.tensor(CODEBOOK[weight_format], dtype=torch.float32)
    out = {}
    for start in range(0, 64, 4):
        raw, expanded, fp4 = [], [], []
        # The routed gate/up pair spans 2 x 1536 channels at either model width.
        for n, exp in ((2 * 1536, 122), (1536, 121)):
            if weight_format == 'mxfp2':
                codes = torch.randint(0, 4, (4, n, 1536), generator=gen, dtype=torch.uint8)
                values = codebook[codes.int()].to(torch.float8_e4m3fn)
                q = dg.pack_mxfp2(codes)
            else:
                q = torch.randint(-2, 2, (4, n, 1536), generator=gen, dtype=torch.int8)
                codes = q
                values = q.to(torch.float8_e4m3fn)
            sf = torch.randint(exp - 1, exp + 2, (4, n, 48), generator=gen, dtype=torch.uint8).view(torch.int16)
            raw.append((q, sf))
            expanded.append((values, sf))
            if compare_w4:
                # The FP4 transform compensates the AIV's /64 internally.
                fp4.append((pack_w4(codes, weight_format), sf))
        weights = dict(w8=dg.transform_weights_for_mega_moe(*expanded, mma_type=W8, activation='situglu'),
                       w2=dg.transform_w2a8_weights(*raw, weight_format=weight_format))
        if include_mul:
            # Same source codes and K32 scales, one shared five-dimensional
            # layout for both mul variants, prepared before graph capture.
            weights['mul'] = dg.transform_w2a8_weights(*raw, weight_format=weight_format, layout='mul')
        if compare_w4:
            weights['w4'] = dg.transform_weights_for_mega_moe(*fp4, mma_type=W4, activation='situglu')
        for name, layers in weights.items():
            if start == 0:
                out[name] = [tuple(torch.empty((64, *t.shape[1:]), dtype=t.dtype, device='npu')
                                   for t in pair) for pair in layers]
            for pair, targets in zip(layers, out[name]):
                for src, dst in zip(pair, targets):
                    dst[start:start + 4].view(torch.uint8).copy_(src.view(torch.uint8))
    return out


def shared_weights(hidden_size=3072):
    gen = torch.Generator(device='npu').manual_seed(2293)

    def matrix(n, k):
        return torch.randn(n, k, generator=gen, dtype=torch.bfloat16, device='npu') * 0.02

    def quant(n):
        w, sf = torch_npu.npu_dynamic_mx_quant(matrix(n, hidden_size), dst_type=torch.float8_e4m3fn, scale_alg=1)
        return w, sf.reshape(n, -1).view(torch.int16)

    shared = dg.transform_weights_for_mega_moe(quant(2 * hidden_size), quant(hidden_size),
                                               mma_type=W8, activation='situglu')
    # Down uses matmul order and up uses output-channel order.
    return matrix(hidden_size, 1536), matrix(hidden_size, 1536), shared


def local_rows(rank, size, pattern):
    # Even an empty source rank may own experts receiving remote tokens.
    if pattern == 'mixed':
        return min(size, (0, 1, 64, 65, 128, 512, 1024, size)[rank])
    return 0 if rank == 0 and pattern in ('zero', 'zero_hot') else size


def inputs(rank, size, seed, pattern, hidden_size=3072):
    m = local_rows(rank, size, pattern)
    gen = torch.Generator().manual_seed(983 * rank + 31 * seed + m)
    x = torch.randn(m, hidden_size, generator=gen, dtype=torch.bfloat16)
    ids = torch.rand(m, 512, generator=gen).topk(12).indices
    gates = torch.randn(m, 13, generator=gen).softmax(-1)
    if pattern in ROUTE_CONTROLS:
        if m != 2:
            raise ValueError('Placement controls require M=2')
        ids = torch.tensor(controlled_routes(rank, seed, pattern), dtype=ids.dtype)
    if pattern in ('hot', 'zero_hot'):
        ids[:] = torch.arange(12)  # one hot destination, seven idle destinations
    if pattern == 'sparse':
        ids[::3] = -1
        ids[1::3, ::2] = -1
    counts = torch.bincount(ids[ids >= 0], minlength=512).int().npu()
    dist.all_reduce(counts)
    return x.npu(), ids.npu(), gates.npu(), counts


def align():
    torch.npu.synchronize()
    dist.barrier()
    torch.npu.synchronize()


def check(actual, ref, label, limit, stats=None, expected=None, expected_shape=None):
    # Decide failure collectively, including ranks with zero output rows.
    a, b = actual.float().cpu(), ref.float().cpu()
    finite = torch.isfinite(a).all() and torch.isfinite(b).all()
    bad_output = (actual.dtype != torch.bfloat16 or a.shape != b.shape or
                  (expected_shape is not None and a.shape != expected_shape))
    worst = 0.
    if not bad_output and finite and len(a):
        err = (a - b).square().sum(1) / (a.square() + b.square()).sum(1).clamp_min(1e-30)
        worst = err.max().item()
    metrics = torch.tensor([float(not finite), float(stats is not None and not torch.equal(stats, expected)),
                            worst, float(not torch.equal(a, b)), float(bad_output)],
                           device='npu')
    dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
    nonfinite, wrong_counts, worst, differs, bad_output = metrics.tolist()
    if nonfinite or wrong_counts or bad_output or worst > limit or (limit == 0 and differs):
        raise AssertionError(f'{label}: {nonfinite=} {wrong_counts=} {worst=} {differs=} {bad_output=}')
    return dict(exact=not differs, max_row_error=worst)


def check_projection(x, down, up, gates):
    # Check the output strips against a BF16 matmul and separate FP32
    # weighting, then compare the short K implementation with that reference.
    routed = x @ down
    projected = torch.nn.functional.linear(routed, up)
    checks = {}
    for dtype in (torch.float32, torch.bfloat16):
        gate = gates.to(dtype)[:, 12]
        actual = dg._C._m2_project_and_add_shared(routed, up, x, gate)
        if actual is None:
            raise AssertionError('Expected a native projection for contiguous EP8 inputs')
        ref = (projected.float() + x.float() * gate[:, None].float()).bfloat16()
        checks[str(dtype)] = check(actual, ref, 'projection ' + str(dtype), 0., expected_shape=x.shape)
        if x.size(0) > 8:
            continue
        other = dg._C._m2_project_and_add_shared(routed, up, x, gate, True)
        checks[f'up_{dtype}'] = check(other, actual, 'short K projection', 0., expected_shape=x.shape)
        if x.size(0) == 8:
            for n in (1, 3, 5, 6, 7):
                baseline = dg._C._m2_project_and_add_shared(routed[:n], up, x[:n], gate[:n])
                alt = dg._C._m2_project_and_add_shared(routed[:n], up, x[:n], gate[:n], True)
                checks[f'up_{n}_{dtype}'] = check(alt, baseline, 'short K projection', 0., expected_shape=x[:n].shape)
    return checks


def clear_routes(buf, m):
    # Do not let a missed copy pass by reading a previous variant's routes.
    # This runs only on idle buffers and outside the timed interval.
    if m:
        buf.topk_idx[:m].fill_(-1)
        buf.topk_weights[:m].zero_()


def benchmark(ops, x, ids, gates, args, buffers, start=0):
    if not args.rotate_captures:
        return capture_and_time(ops, x, ids, gates, args, buffers)
    # All six permutations use the same input. Restore and verify that input
    # on every pass. Keep the unmodified samples for each graph in pass order.
    per = copy.copy(args)
    per.samples = args.samples // len(args.crossover_orders)
    samples = {k: [] for k in ops}
    checks = {k: [] for k in ops}
    # Rotate the starting order across seeds and sizes to spread warm-up effects.
    for order in args.crossover_orders[start:] + args.crossover_orders[:start]:
        result = capture_and_time({k: ops[k] for k in order}, x, ids, gates, per, buffers)
        for k in ops:
            samples[k].extend(result[k]['ep_max_us'])
            checks[k].append([result[k]['replay'], result[k]['timed']])
    replay = {k: checks[k][-1][0] for k in ops}
    final = {k: checks[k][-1][1] for k in ops}
    result = summarize(samples, replay, final)
    for k in ops:
        result[k]['checks_by_order'] = checks[k]
    return result


def capture_and_time(ops, x, ids, gates, args, buffers):
    # Retain graph outputs and the auxiliary stream through replay. No stats,
    # host transfers, barriers or reductions inside the timed interval.
    graphs = {}
    outputs = {}
    for label, op in ops.items():
        op()
        align()
        graphs[label] = torch.npu.NPUGraph()
        with torch.npu.graph(graphs[label]):
            outputs[label] = op()
        align()
    replay = {}
    saved_gate = gates[:, 12].clone()
    x.neg_()
    ids.copy_(ids.flip(1))
    gates[:, 12].fill_(0.375)
    for label, graph in graphs.items():
        gold = ops['w8_' + label.rsplit('_', 1)[1]]()
        align()
        clear_routes(buffers[label.split('_')[0]], x.size(0))
        for _ in range(4):
            graph.replay()
        align()
        replay[label] = check(outputs[label], gold, 'replay ' + label, args.max_error)

    # Restore exactly the inputs checked in eager mode before collecting times.
    gates[:, 12].copy_(saved_gate)
    ids.copy_(ids.flip(1))
    x.neg_()
    for graph in graphs.values():
        graph.replay()
    samples = {key: [] for key in ops}
    labels = list(ops)
    for i in range(args.samples):
        for label in (labels if i % 2 == 0 else reversed(labels)):
            align()
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(args.repeats):
                graphs[label].replay()
            end.record()
            end.synchronize()
            us = torch.tensor(start.elapsed_time(end) * 1000 / args.repeats, device='npu')
            dist.all_reduce(us, op=dist.ReduceOp.MAX)
            samples[label].append(us.item())
    align()
    # Compare the last timed outputs with an independent eager W8 invocation
    # on the restored input. Keep the check outside the event interval.
    final = {}
    for mode in args.modes:
        gold = ops['w8_' + mode]()
        align()
        for label in labels:
            if label.endswith('_' + mode):
                final[label] = check(outputs[label], gold, 'timed ' + label, args.max_error)
    for graph in graphs.values():
        graph.reset()
    return summarize(samples, replay, final)


def summarize(samples, replay, final):
    results = {}
    for key, times in samples.items():
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f'Invalid NPU elapsed time for {key}: {times}')
        row = dict(ep_max_us=times, replay=replay[key], timed=final[key], p50_us=statistics.median(times),
                   p95_us=sorted(times)[math.ceil(0.95 * len(times)) - 1])
        if key.startswith('w2_'):
            mode = key.rsplit('_', 1)[1]
            bases = ['w8_' + mode, 'w4_' + mode, 'w2_serial']
            if key != 'w2_' + mode and mode != 'serial':
                bases.append('w2_' + mode)
            bases.extend(decode_controls(key, mode))
            for base in bases:
                if base in samples and base != key:
                    pairs = list(zip(times, samples[base]))
                    row['vs_' + base] = dict(wins=sum(a < b for a, b in pairs),
                                             p50_speedup=statistics.median(samples[base]) / row['p50_us'],
                                             median_speedup=statistics.median(b / a for a, b in pairs))
        results[key] = row
    add_w4_reductions(results)
    return results


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    torch.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl')
    if dist.get_world_size() != 8:
        raise ValueError('Use torchrun --standalone --nproc-per-node=8')
    if dg._C.get_dry_run():
        raise RuntimeError('EP8 comparisons require actual NPU launches')
    rank = dist.get_rank()
    if dg.get_num_sms() != 32:
        raise RuntimeError("M2 EP8 decode requires 32 AICs per device")
    side = torch.npu.Stream() if 'stream' in args.modes else None
    warmup(torch, dist, rank)
    # All three projected layouts have the same scratch requirements. Operations
    # run sequentially, refill all inputs and produce independent BF16 outputs.
    options = dict(transport=args.transport, model_hidden=args.hidden_size)
    w8 = make_buffer(dg, dist.group.WORLD, args.capacity, W8, **options)
    buffers = {'w8': w8}
    if args.compare_w4:
        buffers['w4'] = make_buffer(dg, dist.group.WORLD, args.capacity, W4, base=w8, **options)
    buffers['w2'] = make_buffer(dg, dist.group.WORLD, args.capacity, W2[args.weight_format], base=w8, **options)
    routed = routed_weights(rank, args.weight_format, args.compare_w4,
                            include_mul=any(v in MUL_VARIANTS for v in args.variants))
    down, up, shared = shared_weights(args.hidden_size)
    records = []
    for seed in args.seeds:
        for size in args.sizes:
            for pattern in args.patterns:
                if rank == 0:
                    print(f'M2_W2A8 begin H={args.hidden_size} {args.weight_format=} {size=} {seed=} {pattern=}', flush=True)
                x, ids, gates, counts = inputs(rank, size, seed, pattern, args.hidden_size)
                expected = counts.chunk(8)[rank]
                row = dict(size=size, seed=seed, pattern=pattern, counts=counts.tolist(),
                           max_expert_rows=counts.max().item(), idle_experts=(counts == 0).sum().item(),
                           precision={})
                if args.task == 'precision' and args.hidden_size == 5120 and pattern == 'uniform':
                    row['projection'] = check_projection(x, down, up, gates)
                if 'auto' in args.variants:
                    from deep_gemm.mega.inference import _select_w2_variant
                    row['auto_by_rank'] = [
                        _select_w2_variant(W2[args.weight_format], local_rows(i, size, pattern), 'auto', False, args.hidden_size)
                        for i in range(8)]
                ops = {}
                reference = None
                for mode in args.modes:
                    variants = [(kind, 'base') for kind in buffers]
                    variants.extend(('w2', v) for v in args.variants)
                    if args.compare_burst:
                        variants.append(('w2', 'burst'))
                    for name, variant in variants:
                        # Keep every nonempty source on auto and change only
                        # the rank that returns remote expert results.
                        plan = variant
                        if variant in ('empty_mask', 'empty_table'):
                            plan = variant.removeprefix('empty_') if not x.size(0) else 'auto'

                        def op(stats=None, kind=name, prep=mode, candidate=plan, phase=None):
                            weights = routed['mul'] if candidate in MUL_VARIANTS else routed[kind]
                            return dg.m2_mega_moe(
                                x, ids, gates, down, up, *weights, *shared, buffers[kind],
                                low_latency=True, fused_input_prepare=prep == 'fused',
                                shared_input_stream=side if prep == 'stream' else None,
                                situglu_betas=(10., 10.), cumulative_local_expert_recv_stats=stats,
                                w2_return_burst=candidate == 'burst',
                                w2_variant='base' if candidate == 'burst' else candidate, _phase=phase)

                        label = f'{name}_{mode}' if variant == 'base' else f'w2_{variant}_{mode}'
                        ops[label] = op
                        stats = torch.zeros_like(expected)
                        clear_routes(buffers[name], x.size(0))
                        if rank == 0 and args.hidden_size == 5120:
                            print(f'M2_EP8 eager {label} M={size} seed={seed} pattern={pattern}', flush=True)
                        out = op(stats)
                        align()
                        if name == 'w8':
                            gold = out.clone()
                            if reference is None:
                                reference = gold
                        row['precision'][label] = check(out, reference if name == 'w8' else gold,
                                                        label, args.max_error, stats, expected, expected_shape=x.shape)
                if args.task == 'perf':
                    start = 0
                    if args.rotate_captures:
                        start = (args.seeds.index(seed) + args.sizes.index(size)) % len(args.crossover_orders)
                        row['capture_start'] = start
                    row['graph'] = benchmark(ops, x, ids, gates, args, buffers, start)
                elif args.task == 'phases':
                    row['phases'] = profile_phases(ops, args, align, check)
                if rank == 0:
                    records.append(row)
                    if args.task == 'phases':
                        for label, data in row['phases'].get('operator', {}).items():
                            print('M2_CORE_US', label, 'P50', round(data['p50_us'], 2),
                                  'P95', round(data['p95_us'], 2), flush=True)
                        for label, data in row['phases']['timings'].items():
                            print('M2_PHASE_US', label, {k: round(v['p50_us'], 2) for k, v in data['ep_max'].items()},
                                  flush=True)
                    else:
                        print('M2_W2A8', json.dumps({k: v for k, v in row.items() if k != 'counts'}), flush=True)
    align()
    for buffer in reversed(buffers.values()):
        buffer.destroy()
    dist.destroy_process_group()
    if rank == 0:
        so = Path(dg._C.__file__).resolve()
        meta = dict(args=vars(args), torch=torch.__version__, torch_npu=getattr(torch_npu, '__version__', None),
                    extension=str(so), extension_sha256=hashlib.sha256(so.read_bytes()).hexdigest(),
                    revision=os.environ.get('W2_REVISION'), source_id=os.environ.get('W2_SOURCE_ID'),
                    device=torch.npu.get_device_name(0), jit_cache=os.environ.get('DG_JIT_CACHE_DIR'),
                    hccl_desc=os.environ.get('DG_HCCL_DESC', 'full'), shared_buffer=True,
                    low_latency=True, a8='MXFP8', ep=8, weight_format=args.weight_format,
                    dimensions=decode_dimensions(args.hidden_size),
                    mma_type=W2[args.weight_format],
                    w2=('custom_mxfp2_ue8m0_k32' if args.weight_format == 'mxfp2'
                        else 'int2_twos_complement_ue8m0_k32'),
                    codebook={f'{i:02b}': value for i, value in enumerate(CODEBOOK[args.weight_format])})
        if args.compare_w4:
            meta.update(w4_mma_type=W4, w4_e2m1_codes=list(E2M1[args.weight_format]))
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(meta=meta, records=records), indent=2, allow_nan=False))
        print(f'Wrote {path.resolve()}', flush=True)
        if args.share or (args.compare_w4 and args.task == 'perf' and args.max_error == 0):
            # Keep full numeric samples but omit machine, path and JIT location.
            public = {k: meta[k] for k in ('revision', 'source_id', 'extension_sha256', 'low_latency',
                                           'a8', 'ep', 'weight_format', 'mma_type', 'dimensions')}
            if args.compare_w4:
                public.update({k: meta[k] for k in ('codebook', 'w4_mma_type', 'w4_e2m1_codes')})
            public['args'] = {k: v for k, v in vars(args).items() if k != 'output'}
            report = dict(meta=public, records=records)
            if args.share:
                bundle = path.with_suffix('.share.json.gz')
                with gzip.open(bundle, 'wt', encoding='utf-8') as f:
                    json.dump(report, f, separators=(',', ':'), allow_nan=False)
                print(f'Numeric results {bundle}', flush=True)
            if args.task == 'perf' and args.max_error == 0:
                from compare_decode import compare, w4_summary
                result = compare(report)
                path.with_suffix('.summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
                for label, metrics in result['overall'].items():
                    mode = label.rsplit('_', 1)[1]
                    ref = metrics.get('vs_w8_' + mode)
                    if ref is not None:
                        print(label, 'vs W8', round(ref['median_speedup'], 3), 'x, >=1.2x cases',
                              ref['cases_ge_1p2x'], '/', len(records), flush=True)
                    ref = metrics.get('vs_w4_' + mode)
                    if ref is not None:
                        print(label, 'vs w4_' + mode, w4_summary(ref, len(records)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['precision', 'perf', 'phases'], default='precision')
    parser.add_argument('--measure-edges', action='store_true',
                        help='Separately replay input preparation and output projection, excluding other stages')
    parser.add_argument('--measure-core', action='store_true',
                        help='Additionally time repeated MegaMoE-only graph replay in a phases run')
    parser.add_argument('--hidden-size', type=int, choices=(3072, 5120), default=3072,
                        help='BF16 input/output and shared expert width. Routed experts use 1536 channels.')
    parser.add_argument('--weight-format', choices=['mxfp2', 'int2'], default='mxfp2',
                        help='Routed weights: custom MXFP2 (+0.5, +2, -0.5, -2) or signed INT2')
    parser.add_argument('--sizes', nargs='+', type=int, default=[1, 64])
    parser.add_argument('--seeds', nargs='+', type=int, default=[127])
    parser.add_argument('--patterns', nargs='+', choices=['uniform', 'hot', 'sparse', 'zero', 'mixed', 'zero_hot', *ROUTE_CONTROLS], default=['uniform'])
    parser.add_argument('--modes', nargs='+', choices=['serial', 'stream', 'fused'], default=['serial', 'stream', 'fused'])
    parser.add_argument('--variants', nargs='+', default=[],
                        choices=['lut', 'pair', 'ahead', 'stripe', 'overlap', 'double', 'compact', 'scales',
                                 'combo', 'peer', 'fix', 'dispatch', 'reduce', 'send', 'early', 'comm', 'unroll2', 'unroll4', 'bits', 'fifo', 'pipe', 'arith', 'mask', 'flow', 'table', 'wide', 'paired', 'hybrid', 'mask3', 'hybrid8', 'balance', 'auto', *MUL_VARIANTS, *FRONT_VARIANTS, 'empty_mask', 'empty_table'],
                        help='Also measure these W2 variants alongside the unmodified controls')
    parser.add_argument('--compare-w4', action='store_true',
                        help='Also run packed E2M1 W4A8 on the same inputs, routed values and K32 scales')
    parser.add_argument('--compare-burst', action='store_true', help='Add the second ready-return attempt for W2')
    parser.add_argument('--transport', choices=['hccl', 'ipc'], default='hccl',
                        help='Use AIV HCCL channels or single-node ACL IPC for the workspace')
    parser.add_argument('--capacity', type=int, default=4096)
    parser.add_argument('--max-error', type=float, default=0., help='Worst normalized row error, 0 requires exact equality')
    parser.add_argument('--samples', type=int, default=31)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--share', action='store_true', help='Also emit a path-free compressed numeric report')
    parser.add_argument('--output', default='w2-decode.json')
    parser.add_argument('--rotate-captures', action='store_true',
                        help='Cycle W4, auto and one candidate over six graph orders. Samples are the total per variant.')
    args = parser.parse_args()
    if args.rotate_captures:
        if (args.task != 'perf' or args.modes != ['fused'] or not args.compare_w4 or
                args.compare_burst or args.max_error != 0):
            parser.error('Capture rotation requires exact fused perf with --compare-w4 and no burst')
        try:
            args.crossover_orders = capture_orders(args.variants, args.samples)
        except ValueError as exc:
            parser.error(str(exc))
    if set(args.patterns).intersection(ROUTE_CONTROLS) and args.sizes != [2]:
        parser.error('Placement controls require --sizes 2')
    try:
        validate_decode_variants(args.variants, args.weight_format, args.hidden_size, args.sizes)
    except ValueError as exc:
        parser.error(str(exc))
    if 'balance' in args.variants and (
            args.weight_format != 'mxfp2' or args.hidden_size != 5120 or max(args.sizes) > 8):
        parser.error('balance requires MXFP2, H=5120 and M<=8')
    if (args.measure_core or args.measure_edges) and args.task != 'phases':
        parser.error('--measure-core and --measure-edges need --task phases')
    if not (1 <= min(args.sizes) <= max(args.sizes) <= min(4096, args.capacity)):
        parser.error('sizes must be between 1 and min(4096, capacity)')
    if min(args.samples, args.repeats) < 1 or len(set(args.modes)) != len(args.modes):
        parser.error('samples/repeats must be positive and modes must be unique')
    if len(set(args.variants)) != len(args.variants):
        parser.error('Specify each variant once')
    if 'mixed' in args.patterns and args.task != 'precision':
        parser.error('mixed is a precision test with unequal row counts')
    if 'zero_hot' in args.patterns and args.task != 'precision':
        parser.error('zero_hot is a receive-only rank precision stress test')
    if any(v.startswith('empty_') for v in args.variants) and (
            args.weight_format != 'mxfp2' or set(args.patterns) - {'zero', 'mixed', 'zero_hot'}):
        parser.error('Use empty_* controls with MXFP2 and only zero, mixed or zero_hot')
    if args.task == 'phases' and 'zero' in args.patterns:
        parser.error('zero is only supported for precision and perf')
    if not math.isfinite(args.max_error) or args.max_error < 0:
        parser.error('--max-error must be finite and nonnegative')
    run(args)
