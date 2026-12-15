"""Summarize one CANN 9.2.1 msprof op export for the 32-block weight probe.

Only numeric aggregates leave the parser. Ratios are fractions and may overlap.
The Memory.csv KB counter measures 1024-byte units and includes argument reads.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


BLOCKS = 32
TABLES = {
    'PipeUtilization.csv': {
        'aiv_time_us': 'aiv_time(us)',
        'vec_ratio': 'aiv_vec_ratio',
        'mte2_ratio': 'aiv_mte2_ratio',
        'mte3_ratio': 'aiv_mte3_ratio',
        'scalar_ratio': 'aiv_scalar_ratio',
    },
    'Memory.csv': {
        'gm_read_kib': 'read_main_memory_datas(KB)',
        'mte3_instructions': 'aiv_mte3_instructions',
    },
    'MemoryUB.csv': {
        'ub_read_vector_gb_s': 'aiv_ub_read_bw_vector(GB/s)',
        'ub_write_vector_gb_s': 'aiv_ub_write_bw_vector(GB/s)',
    },
}


def _rows(folder, name, fields):
    with (folder / name).open(encoding='utf-8-sig', newline='') as src:
        reader = csv.DictReader(src, strict=True)
        if any((reader.fieldnames or []).count(field) != 1 for field in fields):
            raise ValueError(f'Missing or duplicate column in {name}')
        return list(reader)


def _number(value, field):
    try:
        n = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'Missing or invalid {field}') from None
    if not math.isfinite(n) or n < 0:
        raise ValueError(f'Invalid {field}')
    return n


def _active(folder, name, fields, dual=False):
    pairs = {block: {} for block in range(BLOCKS)}
    for row in _rows(folder, name, {'block_id', 'sub_block_id', 'aiv_time(us)', *fields}):
        if row['aiv_time(us)'] == 'NA':  # Cube row
            continue
        block = _number(row['block_id'], 'block_id')
        sub = row['sub_block_id']
        if block not in pairs or not sub or sub in pairs[block]:
            raise ValueError(f'Invalid or duplicate AIV key in {name}')
        pairs[block][sub] = (_number(row['aiv_time(us)'], 'aiv_time(us)'), row)

    active = {}
    for block, pair in pairs.items():
        if len(pair) != 2:
            raise ValueError(f'Expected two AIVs per block in {name}')
        if dual:
            for sub, (_, row) in pair.items():
                active[block, sub] = row
            continue
        a, b = pair
        if pair[a][0] == pair[b][0]:
            raise ValueError(f'Ambiguous active AIV in {name}')
        sub = a if pair[a][0] > pair[b][0] else b
        active[block, sub] = pair[sub][1]
    return active


def _consumer(folder):
    """Compare credit-only and L0B consumers on CANN exports with AIC metrics."""
    fields = {'aic_mte1_instructions': 'aic_mte1_instructions',
              'aic_l1_read_gb_s': 'aic_l1_read_bw(GB/s)',
              'aic_mte1_ratio': 'aic_mte1_ratio'}
    rows = _rows(folder, 'Memory.csv', ('block_id', 'aiv_time(us)'))
    if not rows or not any(name in rows[0] for name in fields.values()):
        return {}
    consumers = [row for row in rows if row['aiv_time(us)'] == 'NA']
    if len(consumers) != BLOCKS or {_number(r['block_id'], 'block_id') for r in consumers} != set(range(BLOCKS)):
        raise ValueError('Expected one AIC per block in Memory.csv')
    result = {}
    for key, field in fields.items():
        values = [_number(r.get(field), field) for r in consumers]
        if key == 'aic_mte1_instructions' and not all(x.is_integer() for x in values):
            raise ValueError('Non-integer AIC MTE1 instruction count')
        result[key] = dict(median=median(values), min=min(values), max=max(values))
    return result


def summarize(path, dual=False):
    """Read one OPPROF directory, or its parent if there is exactly one export."""
    folder = Path(path)
    if not (folder / 'OpBasicInfo.csv').is_file():
        exports = [p for p in folder.glob('OPPROF_*') if p.is_dir()]
        if len(exports) != 1:
            raise ValueError('Select one OPPROF_* directory or a parent containing exactly one')
        folder = exports[0]
    info = _rows(folder, 'OpBasicInfo.csv', ('Op Name', 'Task Duration(us)', 'Block Dim', 'Mix Block Dim'))
    if len(info) != 1 or info[0]['Block Dim'] != str(BLOCKS) or info[0]['Mix Block Dim'] != str(2 * BLOCKS):
        raise ValueError('Expected one mixed task with 32 blocks and 64 AIVs')
    if 'w2_aiv_probe_impl' not in info[0]['Op Name']:
        raise ValueError('Profiler selected a different kernel')
    duration = _number(info[0]['Task Duration(us)'], 'Task Duration(us)')
    if duration == 0:
        raise ValueError('Expected a positive task duration')
    result = dict(active_aivs=BLOCKS * (2 if dual else 1), task_duration_us=duration)
    keys = None
    tables = dict(TABLES)
    if (folder / 'L2Cache.csv').is_file():
        tables['L2Cache.csv'] = {'aiv_l2_read_hit_percent': 'aiv_read_hit_rate(%)'}
    if (folder / 'ResourceConflictRatio.csv').is_file():
        tables['ResourceConflictRatio.csv'] = {'vec_store_conflict_ratio': 'aiv_vec_stu_cflt_ratio',
                                                'vec_load_conflict_ratio': 'aiv_vec_ldu_cflt_ratio'}
    for name, columns in tables.items():
        active = _active(folder, name, columns.values(), dual)
        if keys is not None and active.keys() != keys:
            raise ValueError('Active AIV keys disagree across profiler tables')
        keys = set(active)
        for metric, field in columns.items():
            values = [_number(row[field], field) for row in active.values()]
            if metric == 'gm_read_kib':
                result['gm_read_total_kib'] = math.fsum(values)
            if metric == 'mte3_instructions':
                if not all(x.is_integer() for x in values):
                    raise ValueError('Non-integer MTE3 instruction count')
                values = list(map(int, values))
            result[metric] = dict(median=median(values), min=min(values), max=max(values))
    result.update(_consumer(folder))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--output', type=Path, help='Write numeric aggregates as JSON')
    parser.add_argument('--dual', action='store_true', help='Include both AIVs for the dual-producer stages')
    args = parser.parse_args(argv)
    try:
        data = summarize(args.profile, args.dual)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except (OSError, csv.Error, UnicodeError):
        parser.error('Cannot read profiler CSVs or write the summary')
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Active AIVs {data['active_aivs']}   task {data['task_duration_us']:.3f} us   "
          f"GM read {data['gm_read_total_kib']:g} KiB")
    print(f"{'Per active AIV or AIC':24} {'median':>12} {'min':>12} {'max':>12}")
    for key, stats in data.items():
        if isinstance(stats, dict):
            print(f"{key:24} {stats['median']:12.6g} {stats['min']:12.6g} {stats['max']:12.6g}")


if __name__ == '__main__':
    main()
