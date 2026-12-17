"""Produce compact per-case evidence and paired summaries from ziplocal / zipcodes / zipep8."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def compact(data):
    meta = data['meta']
    args = meta['args']
    out = {'meta': {k: meta[k] for k in ('ep', 'transport', 'dimensions', 'source_id', 'weight_format',
                                         'scope', 'reference', 'comparison', 'sample', 'group_size')},
           'records': []}
    out['meta']['args'] = {k: args[k] for k in ('sizes', 'seeds', 'patterns', 'variants',
                                               'samples', 'repeats', 'prepare', 'max_row_error')}
    keys = set()
    for row in data['records']:
        key = row['size'], row['seed'], row['pattern']
        if key in keys or set(row['graph']) != set(args['variants']):
            raise ValueError(f'Invalid variant set or duplicate case {key}')
        keys.add(key)
        item = {k: row[k] for k in ('size', 'seed', 'pattern', 'counts')}
        item['graph'] = {}
        for name, g in row['graph'].items():
            checks = [c for c in row['checks'] if c['variant'] == name]
            if not checks or not all(c['counts_exact'] for c in checks):
                raise ValueError(f'Missing checks or incorrect counts for {name}')
            times = g['samples_us']
            if len(times) != args['samples'] or not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError(f'Invalid timings for {name}')
            p50, p95 = median(times), sorted(times)[math.ceil(len(times)*.95)-1]
            if p50 != g['p50_us'] or p95 != g['p95_us']:
                raise ValueError(f'Quantile mismatch for {name}')
            item['graph'][name] = dict(p50_us=p50, p95_us=p95, samples_us=times,
                                       checks=len(checks), exact=all(c['exact'] for c in checks),
                                       counts_exact=True, max_abs=max(c['max_abs'] for c in checks),
                                       max_row_error=max(c['max_row_error'] for c in checks))
        out['records'].append(item)
    if len(keys) != len(args['sizes']) * len(args['seeds']) * len(args['patterns']):
        raise ValueError('Incomplete case matrix')
    return out


def summary(rows, candidate, base):
    def reductions(q):
        return [100 * (1 - r['graph'][candidate][q] / r['graph'][base][q]) for r in rows]
    changes = reductions('p50_us')
    return dict(cases=len(rows), p50_wins=sum(x > 0 for x in changes),
                p50_reduction_pct=median(changes), p95_reduction_pct=median(reductions('p95_us')),
                worst_row_error=max(r['graph'][candidate]['max_row_error'] for r in rows))


def trace_summary(data):
    # Each sample probes one side of the dependency. Keep the observed
    # cycles signed after subtracting the empty-fence control.
    trace = data['meta']['trace']
    slots = trace['slots']
    rows = {}
    for r in data['records']:
        for run in r['runs']:
            for core in run['cores']:
                if len(core) != len(slots):
                    raise ValueError('Unexpected trace layout')
                record = dict(zip(slots, core))
                for side in ('consumer', 'producer'):
                    if not record[side + '_index']:
                        continue
                    key = (r['size'], r['pattern'], run['variant'], side)
                    rows.setdefault(key, []).append(record[side + '_wait'] - record[side + '_control'])
    if not rows:
        raise ValueError('No sampled edges in this trace')
    return [dict(size=m, pattern=p, variant=v, side=side, mode=trace['mode'], count=len(vals),
                 corrected_cycles_p50=median(vals),
                 corrected_cycles_p95=sorted(vals)[math.ceil(.95 * len(vals)) - 1])
            for (m, p, v, side), vals in sorted(rows.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('--output', type=Path, help='Save compact evidence for the complete run')
    p.add_argument('--base', help='Baseline graph key, defaults to MXFP2 zipflow')
    p.add_argument('--max-m', type=int, default=8, help='Upper M for the printed summary')
    p.add_argument('--pattern')
    args = p.parse_args()
    data = json.loads(args.path.read_text())
    if data['meta']['scope'] == 'instrumented_local_replay':
        print(json.dumps(trace_summary(data), indent=2, allow_nan=False))
        return
    if data['records'] and 'checks' in data['records'][0]:
        data = compact(data)
    rows = [r for r in data['records'] if r['size'] <= args.max_m and
            (not args.pattern or r['pattern'] == args.pattern)]
    if not rows:
        p.error('No matching graph measurements')
    names = list(rows[0]['graph'])
    base = args.base or ('zipflow' if 'zipflow' in names else 'mxfp2_zipflow')
    if base not in names:
        p.error(f'Expected --base in {names}')
    print(json.dumps({k: summary(rows, k, base) for k in names if k != base}, indent=2, allow_nan=False))
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
