"""Independent audit of the initial three requests in a fresh fixed-history run.
Keeps the original marker-based verdict. Never changes any target file.
"""
import argparse
import collections
import json
from pathlib import Path
import re

def audit(folder):
    b=folder/'shared-p-bench/boundary'
    initial=json.loads((b/'summary.json').read_text())
    phases=initial['stages']
    if [s['stage'] for s in phases]!=['seed','miss','hit']:
        raise ValueError('Expected seed / miss / hit as first isolated requests')
    by_pid=collections.defaultdict(list)
    restores={}
    layout=collections.Counter()
    pattern=re.compile(r"HOT128_CHUNK_STATS pid=(\d+) (\{[^{}]*\})")
    with (folder/'P/server_P.log').open(errors='replace') as f:
        for line in f:
            for pid,body in pattern.findall(line):
                if len(by_pid[pid])>=3:continue
                values={key:int(val) for key,val in re.findall(r"'(chunk_\w+)': (\d+)",body)}
                by_pid[pid].append(values)
            if 'HOT128_SHARED_P_APC_RESTORE' in line:
                for pid,end in re.findall(r'MainThread (\d+) HOT128_SHARED_P_APC_RESTORE enqueued end=(\d+)',line):
                    if pid in restores:raise ValueError('Repeated first-restore marker')
                    restores[pid]=int(end)
    for f in (folder/'P/diag').glob('serving-*.json'):
        v=json.loads(f.read_text())
        layout[tuple(v.get(k) for k in ('history_capacity','ring_capacity','bf16_workspace_rows','request_pool_size'))]+=1
    pids=set(by_pid)
    snapshots={pid:[r['chunk_apc'] for r in items] for pid,items in by_pid.items()}
    progress=[s['audit']['progress'] for s in phases]
    deltas=[[p['restores'] for p in step.values()] for step in progress]
    checks={
      'layout_8x79':layout=={(128,128,0,32):632},
      'same_8_workers':len(pids)==8 and all(pids==set(x) for x in progress) and set(restores)==pids,
      'no_fallback':all(r['chunk_history']==128 and r['chunk_work']==0 and
            all(r[k]==0 for k in ('chunk_fallback_small','chunk_fallback_apc','chunk_fallback_other','chunk_aborted'))
            for items in by_pid.values() for r in items),
      'per_request_read_match':all(len(items)==3 and all(r['chunk_reads']==progress[i][pid]['reads']
            for i,r in enumerate(items)) for pid,items in by_pid.items()),
      'second_captured_one_extra':all(len(c)==3 and c[1]-c[0]==c[0]+1 and c[0]>=1 for c in snapshots.values()),
      'restore_384_all':len(restores)==8 and set(restores.values())=={384} and deltas==[[0]*8,[0]*8,[1]*8],
      'native_hits': [s['counts']['P']['hits'] for s in phases]==[0,0,384],
      'same_length':len(set(s['isl'] for s in phases))==1 and 1024<phases[0]['isl']<2048,
      'transfers':all(s['audit']['passed'] for s in phases),
      'completion':all(s['counts'][r]['failed']==0 and s['counts'][r]['complete']==1 for s in phases for r in 'PD'),
    }
    return dict(original_checks=initial['checks'],independent_checks=checks,independent_pass=all(checks.values()),
        cumulative_apc_captures=snapshots,restore_end=restores,
        scope='Host receipts plus exact restore boundary. The counts alone do not label individual capture positions.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    v=audit(p.parse_args().run)
    print(json.dumps(v,indent=2))
    raise SystemExit(0 if v['independent_pass'] else 2)
