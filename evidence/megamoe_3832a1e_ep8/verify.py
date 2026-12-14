"""Recheck EP8 reports using the Python standard library only."""
import gzip
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'megamoe-w2a8/tests'))
from compare_decode import compare, require

CODE = '3832a1e7866f9826c08d7e16a49471b5e2c56866'
RECEIVE_CODE = '5239cc6e06fce9ed0c635137be6b55f3c4885ec8'


def read(name):
    receive = name in ('receive', 'peer')
    with gzip.open(HERE / (name + '.share.json.gz'), 'rt') as f:
        data = json.load(f)
    meta = data['meta']
    a = meta['args']
    require(a['max_error'] == 0 and a['compare_w4'] and a['weight_format'] == 'mxfp2', 'wrong controls')
    require(meta['ep'] == 8 and a['capacity'] == 4096 and a['transport'] == 'hccl', 'wrong layout')
    if name == 'same':
        require(meta.get('w4_control') == 'same_m2_projection_dispatch_activation_combine', 'missing W4 control')
    else:
        require(meta['revision'] == (RECEIVE_CODE if receive else CODE) and 'w4_control' not in meta, 'wrong code revision or W4 control')
    expected = set(product(a['sizes'], a['seeds'], a['patterns']))
    labels = {x + '_' + y for x in ['w8', 'w4', 'w2'] + ['w2_' + v for v in a['variants']] for y in a['modes']}
    for row in data['records']:
        m, pattern = row['size'], row['pattern']
        expected.remove((m, row['seed'], pattern))
        counts = row['counts']
        require(len(counts) == 512 and min(counts) >= 0 and row['max_expert_rows'] == max(counts) and
                row['idle_experts'] == counts.count(0), 'bad expert counts')
        sizes = [m] * 8
        if pattern == 'mixed':
            sizes = [min(k, m) for k in (0, 1, 64, 65, 128, 512, 1024, m)]
        if pattern in ('zero', 'zero_hot'):
            sizes[0] = 0
        count = sum(sizes) * 12
        if pattern == 'sparse':
            count = 8 * (18 * (m // 3) + 6 * (m % 3 == 2))
        require(sum(counts) == count, 'wrong number of valid routes')
        if pattern in ('hot', 'zero_hot'):
            require(counts == [sum(sizes)] * 12 + [0] * 500, 'wrong hot expert counts')
        if 'auto' in a['variants']:
            plans = ['mask' if n <= 64 else 'table' if n < 512 else 'wide' if n <= 1024 else 'base' for n in sizes]
            if receive:
                plans = ['wide' if not n else plan for n, plan in zip(sizes, plans)]
            require(row['auto_by_rank'] == plans, 'unexpected auto policy')
        require(row['precision'].keys() == labels, 'missing control')
        for key, metrics in row['precision'].items():
            checks = [metrics]
            if a['task'] == 'perf':
                checks += [row['graph'][key][stage] for stage in ('replay', 'timed')]
            elif a['task'] == 'phases':
                checks.append(row['phases']['precision'][key])
            for check in checks:
                require(check['exact'] is True and check['max_row_error'] == 0, 'output mismatch')
    require(not expected, 'missing cases')
    if a['task'] == 'perf':
        compare(data)
    print(name, len(data['records']), 'cases OK')
    return data


def latency(data, m, key, metric='p50_us'):
    return median(r['graph'][key][metric] for r in data['records'] if r['size'] == m)


def summarize(data):
    a = data['meta']['args']
    for mode in a['modes']:
        print(mode, 'M   W8   W4   W2_base   W2_auto   W2_auto_P95   W4/W2_auto')
        for m in a['sizes']:
            B, C, D, E = [latency(data, m, k + '_' + mode) for k in ('w8', 'w4', 'w2', 'w2_auto')]
            p95 = latency(data, m, 'w2_auto_' + mode, 'p95_us')
            print(m, *(f'{n:.2f}' for n in (B, C, D, E, p95)), f'{C/E:.3f}x')


if __name__ == '__main__':
    runs = {k: read(k) for k in ('strict', 'final', 'same', 'ablation', 'split', 'skew')}
    receive = read('receive')
    peer = read('peer')
    for field in ('extension_sha256', 'source_id'):
        require(receive['meta'][field] == peer['meta'][field], 'mixed receive-only builds')
        require(len({x['meta'][field] for k, x in runs.items() if k != 'same'}) == 1, 'mixed builds')
    require(runs['same']['meta']['args'] == runs['final']['meta']['args'], 'different comparison settings')
    for k in ('final', 'same'):
        print(k)
        summarize(runs[k])
