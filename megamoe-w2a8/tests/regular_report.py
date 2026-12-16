"""Summarize regular EP8 captures. Keep SYS_CNT samples separate from timing runs."""
import argparse
from collections import defaultdict
import gzip
import itertools
import json
import math
from pathlib import Path
from statistics import median

from regular_cycles import validate
from regular_trace_build import MODES, SLOTS


def check_exact(check):
    if check['exact'] is not True or check['max_row_error'] != 0:
        raise ValueError('Failed output check')


def latency(row, samples, graph_key='graph'):
    result = []
    for name in ('w2', 'w4', 'w8'):
        graph = row[graph_key][name]
        checks = graph['checks_by_order']
        if len(checks) != 6 or any(len(pair) != 2 for pair in checks):
            raise ValueError('Missing capture-order checks')
        for pair in checks:
            for check in pair:
                check_exact(check)
        times = sorted(graph['ep_max_us'])
        if len(times) != samples or not all(math.isfinite(v) and v > 0 for v in times):
            raise ValueError('Invalid or missing EP-max sample')
        p50, p95 = median(times), times[math.ceil(.95 * samples) - 1]
        if (p50, p95) != (graph['p50_us'], graph['p95_us']):
            raise ValueError('Reported percentiles differ from samples')
        result.extend((p50, p95))
    return result


def performance(rows, samples):
    values = [latency(row, samples) for row in rows]
    result = {'cases': len(values)}
    for i, key in enumerate(('W2_P50_us', 'W2_P95_us', 'W4_P50_us', 'W4_P95_us', 'W8_P50_us', 'W8_P95_us')):
        result[key] = round(median(v[i] for v in values), 3)
    for i, key in enumerate(('P50', 'P95')):
        gain = [100 * (1 - v[i] / v[i+2]) for v in values]
        result[key + '_reduction_vs_W4_pct'] = round(median(gain), 3)
        result[key + '_wins'] = sum(g > 0 for g in gain)
    return result


def prepare_comparison(rows, samples):
    """Pair before aggregating. Quantization and route copy are common to all formats."""
    fused = [latency(row, samples) for row in rows]
    serial = [latency(row, samples, 'separate_graph') for row in rows]
    out = {}
    for i, fmt in enumerate(('w2', 'w4', 'w8')):
        stats = {}
        for j, pct in enumerate(('P50', 'P95')):
            k = i*2 + j
            diff = [a[k] - b[k] for a, b in zip(serial, fused)]
            gain = [100 * (1 - b[k] / a[k]) for a, b in zip(serial, fused)]
            stats[pct] = dict(saved_us=round(median(diff), 3), reduction_pct=round(median(gain), 3),
                              wins=sum(d > 0 for d in diff), cases=len(rows))
        out[fmt] = stats
    return out


def diagnostics(rows, samples, mode):
    expected = set(itertools.product(('w2', 'w4'), range(samples)))
    stats = defaultdict(list)
    for row in rows:
        runs = row['runs']
        if len(runs) != len(expected) or {(r['variant'], r['turn']) for r in runs} != expected:
            raise ValueError('Missing or duplicate replay')
        for r in runs:
            name = r['variant']
            validate(r['cores'], name)
            cores = [c for rank in r['cores'] for c in rank]
            if any(c[30] != MODES.index(mode) for c in cores):
                raise ValueError('Probe mode mismatch')
            if mode == 'window':
                # Weight every replay equally, including ties for most routed tiles.
                peak = max(c[20] for c in cores)
                if peak <= 1:
                    continue
                heavy = [c for c in cores if c[20] == peak]
                stats[name+'_tiles'].append(peak)
                stats[name+'_issue_ticks_per_tile'].append(median((c[19]-c[18])/(peak-1) for c in heavy))
                stats[name+'_route_ticks_per_tile'].append(median((c[14]-c[13])/peak for c in heavy))
            else:
                for c in cores:
                    for side, slot in enumerate((8, 22)):
                        if not c[slot]:
                            continue
                        # Subtract a same-queue control per sample. Keep negative jitter.
                        field = 'AIV0' if side else 'AIC'
                        stats[f'{name}_{field}_ticks'].append(c[slot+1] - c[slot+2])
    return {k: dict(n=len(v), median=round(median(v), 2)) for k, v in sorted(stats.items())}


def report(data, sizes):
    meta, records = data['meta'], data['records']
    args = meta['args']
    mode = meta.get('mode')
    if mode is not None and (mode not in MODES or meta['slots'] != SLOTS):
        raise ValueError('Unknown trace schema')
    if mode is None and args.get('task') != 'perf':
        raise ValueError('Expected a performance or cycle capture')
    pending = set(itertools.product(args['sizes'], args['seeds'], args['patterns']))
    by_size = defaultdict(list)
    compare = args.get('prepare') == 'compare'
    for r in records:
        pending.remove((r['size'], r['seed'], r['pattern']))
        if compare:
            expected = ['graph', 'separate_graph']
            turn = (args['seeds'].index(r['seed']) + args['sizes'].index(r['size'])
                    + args['patterns'].index(r['pattern']))
            if r.get('capture_start') != turn % 6 or r.get('prepare_order') != (expected[::-1] if turn % 2 else expected):
                raise ValueError('Unbalanced prepare order')
        for name in ('w2', 'w4', 'w8'):
            check_exact(r['precision'][name])
        if not sizes or r['size'] in sizes:
            by_size[r['size']].append(r)
    if pending or not by_size or (sizes and set(sizes) != set(by_size)):
        raise ValueError('Missing cases or requested sizes')
    def summarize(rows):
        if mode is None:
            out = performance(rows, args['samples'])
            if compare:
                out['fused_vs_separate'] = prepare_comparison(rows, args['samples'])
                out['separate'] = performance([dict(r, graph=r['separate_graph']) for r in rows], args['samples'])
            return out
        return diagnostics(rows, args['samples'], mode)
    return dict(w2=meta['variants']['w2'], mode=mode or 'perf',
                input_prepare=meta.get('input_prepare', 'separate'),
                schedule=meta.get('schedule_trial', 'default'),
                by_size={m: summarize(by_size[m]) for m in sorted(by_size)},
                overall=summarize(list(itertools.chain.from_iterable(by_size.values()))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    p.add_argument('--sizes', nargs='+', type=int)
    args = p.parse_args()
    with (gzip.open if args.file.suffix == '.gz' else open)(args.file, 'rt') as f:
        print(json.dumps(report(json.load(f), args.sizes), indent=2))


if __name__ == '__main__':
    main()
