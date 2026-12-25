"""Check eight P device traces. Does not query or contact the service."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import median

csv.field_size_limit(64<<20)
FAST='qsfa_recent128_chunk_prefill_nopack'
FIXED='qsfa_recent128_chunk_nopack'
C4='KvQuantSparseFlashAttention'
STATS=('aic_mac','aic_scalar','aic_mte2','aiv_vec','aiv_scalar','aiv_mte2','aiv_mte3')


def parse(rows,rank,start,stop):
    streams=defaultdict(list)
    for row in rows:
        ts=float(row['Task Start Time(us)'])
        if not start<=ts<=stop or row['Stream ID']=='N/A':
            continue
        if int(row['Device_id'])!=rank:
            raise ValueError('Trace belongs to a different device')
        name=row['Op Name']
        duration=float(row['Task Duration(us)'])
        stats={}
        if name in (FAST,FIXED,C4):
            if not math.isfinite(duration) or duration<0:
                raise ValueError('Invalid task timing')
            for kind in STATS:
                try:
                    v=float(row[kind+'_time(us)'])
                except (KeyError,TypeError,ValueError):
                    continue
                if v>=0 and math.isfinite(v):
                    stats[kind]=v
        shape=row.get('Output Shapes','').strip('"').rstrip(';').replace(' ','')
        streams[row['Stream ID']].append((ts,name,row.get('OP Type',row.get('Op Type')),shape,duration,stats))
    for seq in streams.values():
        seq.sort(key=lambda x:x[0])
        for i,(_,name,_,shape,us,stats) in enumerate(seq):
            if name not in (FAST,FIXED,C4) and not name.startswith('qsfa_recent128_chunk'):
                continue
            prev=seq[i-1] if i else None
            nxt=seq[i+1] if i+1<len(seq) else None
            if name in (FAST,FIXED) and prev and prev[2]=='ZerosLike':
                # The new reader returns its own output. No following SelectV2
                # is required or assumed when matching its T bucket.
                if not re.fullmatch(r'\d+,64,512',shape):
                    shape=prev[3]
                if shape==prev[3]:
                    stats['pre_zero']=prev[4]
            if nxt and nxt[2]=='SelectV2' and shape and shape==nxt[3]:
                stats['adjacent_output_select']=nxt[4]
            m=re.fullmatch(r'(\d+),64,512',shape)
            t=int(m.group(1)) if m else None
            if m and i>=2 and seq[i-2][2]=='SelectV2' and seq[i-2][3]==f'{t},1,2048':
                stats['adjacent_topk_select']=seq[i-2][4]
            yield name,t,dict(reader=us,**stats)


def audit(root):
    events=[x for x in map(json.loads,(root/'trace_service/events.jsonl').read_text().splitlines()) if 'batch' in x]
    if [(e['batch'],e['isl'],e['ok']) for e in events]!=[(1,2056,1),(32,1152,32)]:
        raise ValueError('Expected both successful profile phases')
    start,stop=(float(e['ts'])*1e6 for e in events)
    if start>=stop:
        raise ValueError('Invalid profile interval')
    groups=defaultdict(list)
    counts=[]
    for rank in range(8):
        counter=Counter()
        with (root/f'P/parse/device{rank}.csv').open(encoding='utf-8-sig',newline='') as stream:
            for name,t,metrics in parse(csv.DictReader(stream),rank,start,stop):
                counter[name]+=1
                groups[(name,t)].append((rank,metrics))
        counts.append(dict(counter))
    result={}
    for (name,t),group in groups.items():
        stats=defaultdict(list)
        for _,metrics in group:
            for k,v in metrics.items():
                stats[k].append(v)
        result[f'{name}@{t if t is not None else "unknown"}']=dict(
            ranks=sorted({r for r,_ in group}),tasks=len(group),
            durations={k:dict(samples=len(x),median_us=median(x)) for k,x in stats.items()})
    return dict(scope='P 32x1152 only. Same-stream neighbors are diagnostic. Times overlap.',
                rank_counts=counts,fast_on_all_P=all(c.get(FAST,0) for c in counts),
                s1_fallbacks=sum(c.get(FIXED,0)+c.get('qsfa_recent128_chunk',0)+c.get(C4,0) for c in counts),
                groups=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('trial',type=Path)
    ap.add_argument('--expect-fast',action='store_true')
    a=ap.parse_args()
    evidence=audit(a.trial)
    print(json.dumps(evidence,indent=2,allow_nan=False))
    if a.expect_fast and (not evidence['fast_on_all_P'] or evidence['s1_fallbacks']):
        raise SystemExit('P S1 missing or mixed. Inspect rank_counts before comparing performance.')
