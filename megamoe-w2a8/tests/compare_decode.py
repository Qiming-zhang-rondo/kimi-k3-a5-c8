"""Compare one exact EP8 decode run. Match samples by case and alternating-order round.

P50/P95 cover EP-max microseconds per replay, averaged over --repeats.
median_speedup is the median paired ratio. p50_speedup divides the two
latency medians. Compare W2 P50 to 90% and 80% of W4 P50 in the same mode.
Positive reduction percentages mean lower latency. A positive gap_us is the
remaining time to save. Median case reductions weight each case equally.
"""
import argparse
import gzip
import itertools
import json
import math
from pathlib import Path
import re
from statistics import median

FRONT_VARIANTS = ('front2', 'front3', 'push8', 'direct8', 'frontpipe256')
MUL_VARIANTS = ('mul4', 'twice4')
# The redacted-result CLI runs standalone with python -I -S.
ROUTE_CONTROLS = tuple(f'{p}{n}' for n in (24, 12) for p in ('local', 'spread', 'ring'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def decode_dimensions(hidden_size):
    require(type(hidden_size) is int and hidden_size in (3072, 5120), 'Invalid model hidden size')
    return dict(model_hidden=hidden_size, shared_hidden=hidden_size, shared_intermediate_hidden=hidden_size,
                routed_hidden=1536, routed_intermediate_hidden=1536, num_experts=512, num_shared_experts=1,
                num_topk=12)


def validate_decode_variants(variants, weight_format, hidden_size, sizes):
    front = set(variants).intersection(FRONT_VARIANTS)
    if front:
        minimum = 1 if front == {'frontpipe256'} else 2
        require(weight_format == 'mxfp2' and hidden_size == 5120 and sizes and
                all(minimum <= m <= 8 for m in sizes),
                f'front2, front3, frontpipe256, push8 and direct8 require MXFP2, H=5120 and sizes {minimum}..8')
        if set(variants).intersection(('push8', 'direct8')):
            require(sizes == [2], 'push8 and direct8 require --sizes 2')
    # Sizes are the requested nonempty batch sizes. An individual rank can
    # still be empty in a zero, zero_hot or mixed routing case.
    if any(v in MUL_VARIANTS for v in variants):
        require(weight_format == 'mxfp2' and hidden_size == 5120 and 1 <= min(sizes) <= max(sizes) <= 64,
                'mul4 and twice4 require MXFP2, H=5120 and sizes 1..64')


def capture_orders(variants, samples):
    """Balance the three measured graphs over positions two through four."""
    require(len(variants) == 2 and len(set(variants)) == 2 and 'auto' in variants,
            'Capture rotation requires auto and one explicit candidate')
    require(samples > 0 and samples % 12 == 0, 'Use a multiple of 12 samples for six alternating captures')
    middle = ['w4_fused'] + [f'w2_{v}_fused' for v in variants]
    return [['w8_fused', *order, 'w2_fused'] for order in itertools.permutations(middle)]


def decode_controls(label, mode):
    if label == f'w2_direct8_{mode}':
        return [f'w2_push8_{mode}', f'w2_front2_{mode}', f'w2_auto_{mode}']
    if label in (f'w2_push8_{mode}', f'w2_frontpipe256_{mode}'):
        return [f'w2_front2_{mode}', f'w2_auto_{mode}']
    if label in (f'w2_front2_{mode}', f'w2_front3_{mode}'):
        return [f'w2_auto_{mode}', f'w2_paired_{mode}']
    if label == f'w2_auto_{mode}':
        return [f'w2_paired_{mode}']
    if label == f'w2_twice4_{mode}':
        return [f'w2_auto_{mode}', f'w2_mul4_{mode}']
    if label == f'w2_mul4_{mode}':
        return [f'w2_auto_{mode}']
    return []


def manifest(meta):
    a = meta['args']
    # The original EP8 reports predate the width switch and always used H=3072.
    dimensions = decode_dimensions(a.get('hidden_size', 3072))
    require(meta.get('dimensions', dimensions) == dimensions, 'Inconsistent EP8 dimensions')
    require(a['task'] == 'perf' and meta['ep'] == 8 and meta['low_latency'] is True and meta['a8'] == 'MXFP8',
            'Expected ep8_decode.py low-latency MXFP8 perf data')
    require(meta['weight_format'] == a['weight_format'] in ('mxfp2', 'int2') and a['transport'] in ('hccl', 'ipc'),
            'Inconsistent format or transport')
    # Older reports raise on a replay mismatch without storing a metric.
    require(a.get('max_error', 0) == 0, 'Graph replay must have been checked with zero tolerance')
    for key in ('capacity', 'samples', 'repeats'):
        require(type(a[key]) is int and a[key] > 0, 'Invalid ' + key)
    for key in ('sizes', 'seeds', 'patterns', 'modes'):
        values = a[key]
        require(isinstance(values, list) and values and len(set(values)) == len(values), 'Empty or duplicate ' + key)
    require(all(type(m) is int and 1 <= m <= min(a['capacity'], 4096) for m in a['sizes']) and
            all(type(seed) is int for seed in a['seeds']), 'Invalid sizes or seeds')
    require(not set(a['patterns']).intersection(ROUTE_CONTROLS) or a['sizes'] == [2],
            'Placement controls require M=2')
    require(set(a['patterns']) <= {'uniform', 'hot', 'zero', 'sparse', *ROUTE_CONTROLS} and
            set(a['modes']) <= {'stream', 'serial', 'fused'}, 'Unexpected pattern or mode')
    variants = a.get('variants', [])
    require(isinstance(variants, list) and type(a['compare_burst']) is bool, 'Invalid variant selection')
    variants = variants + (['burst'] if a['compare_burst'] else [])
    require(len(variants) == len(set(variants)) and
            all(re.fullmatch('[a-z][a-z0-9_]{0,23}', v) for v in variants), 'Invalid or duplicate variant')
    validate_decode_variants(variants, a['weight_format'], dimensions['model_hidden'], a['sizes'])
    compare_w4 = a.get('compare_w4', False)
    require(type(compare_w4) is bool, 'Invalid W4 selection')
    if compare_w4:
        require(meta.get('w4_mma_type') == 'fp8xfp4+fp8xfp4' and
                meta.get('w4_e2m1_codes') == ([1, 4, 9, 12] if a['weight_format'] == 'mxfp2' else [0, 2, 12, 10]),
                'Expected packed W4 with the same routed values')
    if a.get('rotate_captures', False):
        require(compare_w4 and a['modes'] == ['fused'] and not a['compare_burst'] and
                a.get('crossover_orders') == capture_orders(variants, a['samples']),
                'Missing or invalid capture orders')
    prefixes = ['w8'] + (['w4'] if compare_w4 else []) + ['w2'] + ['w2_' + v for v in variants]
    labels = [p + '_' + mode for mode in a['modes'] for p in prefixes]
    cases = set(itertools.product(a['sizes'], a['seeds'], a['patterns']))
    return labels, cases


def add_w4_reductions(graph):
    """Enrich both the original benchmark records and recomputed summaries."""
    for label, row in graph.items():
        if not label.startswith('w2_'):
            continue
        base = 'w4_' + label.rsplit('_', 1)[1]
        stats = row.get('vs_' + base)
        if stats is None:
            continue
        w4 = graph[base]
        for field in ('p50', 'p95'):
            us = w4[field + '_us']
            stats[field + '_reduction_pct'] = 100 * (us - row[field + '_us']) / us
        stats['gap_10pct_us'] = row['p50_us'] - 0.9 * w4['p50_us']
        stats['gap_us'] = row['p50_us'] - 0.8 * w4['p50_us']


def w4_summary(stats, n):
    return (f'P50 latency down >=20% in {stats["cases_p50_reduction_ge_20pct"]}/{n} cases, '
            f'median case reduction P50 {stats["median_case_p50_reduction_pct"]:+.2f}%, '
            f'P95 {stats["median_case_p95_reduction_pct"]:+.2f}%, '
            f'paired {stats["median_speedup"]:.3f}x, wins {stats["win_rate"]:.1%}, '
            f'P50 latency down >=10% in {stats["cases_p50_reduction_ge_10pct"]}/{n} cases, '
            f'median gap to 10% {stats["median_case_gap_10pct_us"]:+.2f} us')


def metrics(times):
    graph = {}
    for label, values in times.items():
        row = dict(p50_us=median(values), p95_us=sorted(values)[math.ceil(len(values) * .95) - 1])
        graph[label] = row
        if not label.startswith('w2_'):
            continue
        mode = label.rsplit('_', 1)[1]
        controls = ['w8_' + mode, 'w2_' + mode]
        if 'w4_' + mode in times:
            controls.append('w4_' + mode)
        # Isolate the changed step when the preceding implementation was timed.
        parent = {'pair': 'lut', 'ahead': 'pair', 'stripe': 'ahead', 'overlap': 'ahead',
                  'double': 'overlap', 'compact': 'overlap', 'scales': 'overlap',
                  'combo': 'overlap', 'peer': 'combo', 'fix': 'combo', 'dispatch': 'combo',
                  'reduce': 'combo', 'send': 'peer', 'early': 'combo', 'comm': 'peer',
                  'pipe': 'unroll4', 'arith': 'bits', 'mask': 'bits', 'flow': 'mask', 'table': 'flow', 'wide': 'table', 'paired': 'mask', 'hybrid': 'paired', 'mask3': 'mask', 'hybrid8': 'hybrid', 'balance': 'paired'}.get(label.rsplit('_', 1)[0][3:])
        if parent and f'w2_{parent}_{mode}' in times:
            controls.append(f'w2_{parent}_{mode}')
        controls.extend(base for base in decode_controls(label, mode) if base in times)
        for base in controls:
            if base == label:
                continue
            ratios = [b / v for b, v in zip(times[base], values)]
            require(all(map(positive, ratios)), 'Invalid paired ratio')
            wins = sum(x > 1 for x in ratios)
            row['vs_' + base] = dict(pairs=len(ratios), median_speedup=median(ratios), wins=wins,
                                     p50_speedup=median(times[base]) / row['p50_us'],
                                     win_rate=wins / len(ratios), ge_1p2x=sum(x >= 1.2 for x in ratios),
                                     ge_1p5x=sum(x >= 1.5 for x in ratios), ge_2x=sum(x >= 2 for x in ratios))
    add_w4_reductions(graph)
    return graph


def compare(data):
    a = data['meta']['args']
    labels, expected = manifest(data['meta'])
    pooled = {k: [] for k in labels}
    cases = []
    for record in data['records']:
        size, seed, pattern = key = record['size'], record['seed'], record['pattern']
        require(type(size) is int and type(seed) is int and key in expected, 'Unexpected or duplicate case')
        expected.remove(key)
        if a.get('rotate_captures', False):
            start = (a['seeds'].index(seed) + a['sizes'].index(size)) % len(a['crossover_orders'])
            require(record.get('capture_start') == start, 'Wrong starting order')
        graph, accuracy = record['graph'], record['precision']
        require(graph.keys() == accuracy.keys() == pooled.keys(), 'Missing or mixed candidates')
        times = {}
        for label in labels:
            check = accuracy[label]
            err = check['max_row_error']
            require(check['exact'] is True and type(err) in (float, int) and err == 0, 'Non-exact output for ' + label)
            if 'replay' in graph[label] or 'timed' in graph[label]:
                for name in ('replay', 'timed'):
                    result = graph[label].get(name, {})
                    require(result.get('exact') is True and result.get('max_row_error') == 0,
                            'Missing or non-exact ' + name + ' output for ' + label)
            if a.get('rotate_captures', False):
                checks = graph[label].get('checks_by_order', [])
                require(isinstance(checks, list) and len(checks) == 6 and
                        checks[-1] == [graph[label].get('replay'), graph[label].get('timed')] and
                        all(isinstance(pair, list) and len(pair) == 2 and all(
                            isinstance(value, dict) and value.get('exact') is True and
                            value.get('max_row_error') == 0 for value in pair)
                            for pair in checks), 'Missing or inexact rotated replay for ' + label)
            values = graph[label]['ep_max_us']
            require(isinstance(values, list) and len(values) == a['samples'] and all(map(positive, values)),
                    'Missing, unpaired or invalid samples for ' + label)
            pooled[label].extend(values)
            times[label] = values
        checked = metrics(times)
        for label in labels:
            for field in ('p50_us', 'p95_us'):
                if field in graph[label]:
                    value = graph[label][field]
                    require(positive(value) and math.isclose(value, checked[label][field]), 'Inconsistent latency summary')
        case = dict(size=size, seed=seed, pattern=pattern, graph=checked)
        if a.get('rotate_captures', False):
            case['capture_start'] = start
        cases.append(case)
    require(not expected, 'Missing declared cases')
    overall = metrics(pooled)
    for label, row in overall.items():
        for ref, stats in row.items():
            if not ref.startswith('vs_'):
                continue
            comparisons = [c['graph'][label][ref] for c in cases]
            if ref.startswith('vs_w4_'):
                stats.update(cases_p50_reduction_ge_10pct=sum(c['gap_10pct_us'] <= 0 for c in comparisons),
                             median_case_gap_10pct_us=median(c['gap_10pct_us'] for c in comparisons),
                             cases_p50_reduction_ge_20pct=sum(c['gap_us'] <= 0 for c in comparisons),
                             median_case_p50_reduction_pct=median(c['p50_reduction_pct'] for c in comparisons),
                             median_case_p95_reduction_pct=median(c['p95_reduction_pct'] for c in comparisons))
            cells = [c['median_speedup'] for c in comparisons]
            p50_ratios = [c['p50_speedup'] for c in comparisons]
            stats.update(cases_ge_1p2x=sum(x >= 1.2 for x in cells), cases_ge_1p5x=sum(x >= 1.5 for x in cells),
                         cases_ge_2x=sum(x >= 2 for x in cells), cases_p50_ge_2x=sum(x >= 2 for x in p50_ratios),
                         min_case_p50_speedup=min(p50_ratios),
                         regressions=[dict(size=c['size'], seed=c['seed'], pattern=c['pattern'], speedup=x)
                                      for c, x in zip(cases, cells) if x < 1])
    hidden_size = a.get('hidden_size', 3072)
    capture = {}
    if a.get('rotate_captures', False):
        capture = dict(rotate_captures=True, crossover_orders=a['crossover_orders'], samples_per_order=a['samples'] // 6)
    return dict(ep=8, hidden_size=hidden_size, dimensions=decode_dimensions(hidden_size), **capture,
                exact=True, overall=overall, cases=cases, compare_w4=a.get('compare_w4', False),
                **{k: a[k] for k in ('capacity', 'weight_format', 'transport', 'samples', 'repeats')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    out = args.output or args.input.with_suffix('.summary.json')
    try:
        require(args.input.resolve() != out.resolve(), 'Choose an output distinct from the input')
        reader = gzip.open if args.input.suffix == '.gz' else open
        with reader(args.input, 'rt', encoding='utf-8') as f:
            result = compare(json.load(f))
        payload = json.dumps(result, indent=2, allow_nan=False)
        out.write_text(payload + '\n')
    except OSError:
        parser.error('Could not read the input or write the summary')
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        parser.error(str(exc) if type(exc) is ValueError else 'Malformed or incomplete perf JSON')
    n = len(result['cases'])
    print(f'H={result["hidden_size"]} / {n} exact cases / {result["samples"]} rounds / {result["repeats"]} replays per round')
    for label, row in result['overall'].items():
        for ref, stats in row.items():
            if ref.startswith('vs_w4_'):
                print(f'{label} vs {ref[3:]} {w4_summary(stats, n)}')
            elif ref.startswith('vs_'):
                print(f'{label} ({row["p50_us"]:.2f}/{row["p95_us"]:.2f} us P50/P95) vs {ref[3:]}: '
                      f'paired {stats["median_speedup"]:.3f}x, wins {stats["win_rate"]:.1%}, '
                      f'>=1.2x {stats["cases_ge_1p2x"]}/{n}, >=1.5x {stats["cases_ge_1p5x"]}/{n}, '
                      f'P50 ratio >=2x {stats["cases_p50_ge_2x"]}/{n} (min {stats["min_case_p50_speedup"]:.3f}x), '
                      f'regressions {len(stats["regressions"])}/{n}')


if __name__ == '__main__':
    main()
