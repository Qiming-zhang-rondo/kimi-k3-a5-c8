"""Offline check of the paired measurements and the profiled P attention kernels."""
import csv
import json
import math
from pathlib import Path
from statistics import median

root=Path(__file__).resolve().parent
records=list(map(json.loads,(root/'paired.jsonl').read_text().splitlines()))
fixed='qsfa_recent128_chunk_nopack'
fast='qsfa_recent128_chunk_prefill_nopack'
expected={f'b{b}_q{q}_{mode}' for b,q in [(1,16),(1,128),(4,124),(32,124),(4,1000)] for mode in ('full','partial')}
assert len(records)==len(expected) and {r['case'] for r in records}==expected
report=[]
for row in records:
    name=row['case']
    assert row['history_exact'] and row['output_exact']
    assert row['entries']==[fixed,fast]
    assert row['scratch_bytes']==[row['T']*272*1024,row['T']*64*1024]
    if row['T']==16:
        assert row['fp64']['passed']
    samples=row['paired_event_us']
    assert len(samples)==10 and all(math.isfinite(t) and t>0 for pair in samples for t in pair)
    ratios=[f/b for b,f in samples]
    assert math.isclose(median(ratios),row['paired_ratio'])
    assert sum(r<1 for r in ratios)==row['wins']
    with (root/'trace.csv').open() as f:
        trace=[item for item in csv.DictReader(f) if item['case']==name]
    launch=[op for op in trace if op['Name'] in (fixed,fast,'hot128_commit_history')]
    assert [op['Name'] for op in launch]==[fixed,'hot128_commit_history',fast,'hot128_commit_history']
    assert all(int(op['Device_id'])==0 and float(op['Duration(us)'])>0 for op in launch)
    r=dict(case=name,T=row['T'],valid=row['prefix_work']['valid_queries'],
           old_us=round(row['base_us'],2),new_us=round(row['fast_us'],2),
           paired_latency_drop_pct=round((1-median(ratios))*100,2),wins=row['wins'],
           min_ratio=round(min(ratios),5),max_ratio=round(max(ratios),5),
           device_single_trace_old_us=launch[0]['Duration(us)'],device_single_trace_new_us=launch[2]['Duration(us)'],
           AIC=launch[2]['Block Num'],AIV=launch[2]['Mix Block Num'])
    print(*(r[k] for k in r))
    report.append(r)
with (root/'operator.csv').open() as f:
    expected_rows = list(csv.DictReader(f))
assert expected_rows == [{k:str(v) for k,v in row.items()} for row in report]
print('PASS all paired ratios, both device entries and both commits in every case')
