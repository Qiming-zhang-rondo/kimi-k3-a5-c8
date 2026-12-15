"""Serial H=5120 EP8 study. The plan and numeric report checks need only Python."""
import argparse
import gzip
from itertools import product
import json
import math
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import tempfile
import zipfile

from compare_decode import compare, decode_dimensions, metrics, positive, require


ROOT = Path(__file__).resolve().parents[1]
FORMATS = {
    'int2': ('fp8xint2+fp8xint2', [0, 1, -2, -1], [0, 2, 12, 10]),
    'mxfp2': ('fp8xmxfp2+fp8xmxfp2', [0.5, 2, -0.5, -2], [1, 4, 9, 12]),
}
SIZES = [1, 8, 32, 64, 65, 128, 129, 256, 512]
SEEDS = [127, 542]


def plan():
    # Every invocation also measures W8, W4 and base W2. INT2 auto is base.
    for fmt in FORMATS:
        variants = ['lut', 'unroll2', 'unroll4', 'bits'] if fmt == 'int2' else ['lut', 'bits', 'auto']
        for task in ('precision', 'phases', 'perf'):
            split = task == 'phases'
            precision = task == 'precision'
            yield f'{fmt}-{task}', dict(
                weight_format=fmt, task=task, hidden_size=5120, capacity=4096,
                variants=variants, compare_w4=True, measure_core=split, transport='hccl',
                sizes=[1, 64, 65, 129, 512] if precision else SIZES,
                patterns=['uniform', 'hot', 'sparse', 'zero', 'zero_hot', 'mixed'] if precision else ['uniform'],
                modes=['fused'] if split else ['fused', 'stream'],
                seeds=[127] if precision else SEEDS, samples=15 if split else 31, repeats=8, max_error=0.)


def command(name, args, folder):
    cmd = ['bash', 'run.sh', args['task'], '--share', '--output', str(folder / (name + '.json'))]
    for key, value in args.items():
        if key == 'task' or value is False:
            continue
        cmd.append('--' + key.replace('_', '-'))
        if value is not True:
            cmd.extend(map(str, value if isinstance(value, list) else [value]))
    return cmd


def exact(result):
    require(result['exact'] is True and result['max_row_error'] == 0, 'Non-exact result')


def checked_times(row, samples, key='ep_max_us'):
    values = row[key]
    require(len(values) == samples and all(map(positive, values)), 'Incomplete timing series')
    require(math.isclose(row['p50_us'], median(values)) and
            math.isclose(row['p95_us'], sorted(values)[math.ceil(.95 * samples) - 1]), 'Wrong percentiles')
    return values


def validate(data, expected, counts):
    meta, rows = data['meta'], data['records']
    args = meta['args']
    require(all(args[k] == v for k, v in expected.items()) and not args['compare_burst'],
            'Wrong task arguments')
    fmt = expected['weight_format']
    mma, values, w4 = FORMATS[fmt]
    require(meta['ep'] == 8 and meta['dimensions'] == decode_dimensions(5120)
            and meta['weight_format'] == fmt and meta['mma_type'] == mma
            and meta['low_latency'] is True and meta['a8'] == 'MXFP8'
            and meta['codebook'] == {f'{i:02b}': v for i, v in enumerate(values)}
            and meta['w4_mma_type'] == 'fp8xfp4+fp8xfp4' and meta['w4_e2m1_codes'] == w4,
            'Wrong dimensions or codebook')
    require(all(re.fullmatch('[a-f0-9]{64}', meta[k]) for k in ('extension_sha256', 'source_id')),
            'Missing build identity')
    labels = {f'{prefix}_{mode}' for mode in args['modes']
              for prefix in ['w8', 'w4', 'w2'] + ['w2_' + v for v in args['variants']]}
    cases = set(product(args['sizes'], args['seeds'], args['patterns']))
    summary = []
    for row in rows:
        m, seed, pattern = key = row['size'], row['seed'], row['pattern']
        require(key in cases, 'Unexpected or duplicate case')
        cases.remove(key)
        n = row['counts']
        require(len(n) == 512 and min(n) >= 0 and n == counts.setdefault(key, n)
                and row['max_expert_rows'] == max(n) and row['idle_experts'] == n.count(0),
                'Inconsistent routing')
        require(pattern != 'uniform' or sum(n) == 8 * m * 12, 'Missing top-12 routes')
        require(row['precision'].keys() == labels, 'Missing controls')
        for result in row['precision'].values():
            exact(result)
        if 'auto' in args['variants']:
            require(len(row['auto_by_rank']) == 8, 'Missing automatic policy')
        if args['task'] == 'precision':
            if pattern == 'uniform':
                for gate in ('torch.float32', 'torch.bfloat16'):
                    exact(row['projection'][gate])
            continue
        if args['measure_core']:
            phases = row['phases']
            graph = phases['operator']
            require(phases['timings'].keys() == phases['precision'].keys() == labels,
                    'Missing split-graph data')
            for label in labels:
                exact(phases['precision'][label])
                timing = phases['timings'][label]
                for stage in ('prepare', 'core', 'output', 'total'):
                    checked_times(timing['ep_max'][stage], args['samples'], 'us')
        else:
            graph = row['graph']
        require(graph.keys() == labels, 'Missing timing controls')
        times = {}
        for label, entry in graph.items():
            exact(entry['timed'])
            if not args['measure_core']:
                exact(entry['replay'])
            times[label] = checked_times(entry, args['samples'])
        summary.append(dict(size=m, seed=seed, graph=metrics(times)))
    require(not cases, 'Missing cases')
    if args['task'] == 'perf':
        compare(data)
    return summary


def pack(folder):
    # Allow-list only numeric exports. Raw JSON, compiler logs and paths stay local.
    files, counts, summary = [], {}, {}
    build = None
    for name, args in plan():
        file = folder / (name + '.share.json.gz')
        with gzip.open(file, 'rt', encoding='utf-8') as f:
            data = json.load(f)
        meta = data['meta']
        identity = {k: meta[k] for k in ('revision', 'source_id', 'extension_sha256')}
        require(build is None or identity == build, 'Mixed builds')
        build = identity
        rows = validate(data, args, counts)
        scope = 'operator' if args['measure_core'] else args['task']
        summary[name] = dict(scope=scope, exact_cases=len(data['records']), timings=rows)
        files.append(file)
    bundle = folder / 'int2-5120.share.zip'
    with zipfile.ZipFile(bundle, 'w') as out:
        for file in files:
            out.write(file, arcname=file.name)
        out.writestr('summary.json', json.dumps(dict(build=build, hidden_size=5120, reports=summary),
                                               allow_nan=False, indent=2), compress_type=zipfile.ZIP_DEFLATED)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true', help='Show the exact commands without starting any workers')
    args = parser.parse_args()
    if args.plan:
        for name, options in plan():
            print(shlex.join(command(name, options, Path('results/RUN'))))
        return
    (ROOT / 'results').mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='int2-5120-', dir=ROOT / 'results'))
    for name, options in plan():
        cmd = command(name, options, folder)
        print(shlex.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    print('EP8 complete. Return this numeric bundle:', pack(folder), flush=True)


if __name__ == '__main__':
    main()
