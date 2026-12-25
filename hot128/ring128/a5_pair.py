#!/usr/bin/env python3
"""Single-device A/B for GLM P after BF16 gather. Never starts a serving process."""
from pathlib import Path
from types import SimpleNamespace as NS
import argparse
import json
import os
import statistics
import sys


def build_inputs(batch, q, heads, with_ref):
    import numpy as np
    from run_batched_smoke import make_data
    data,reference,scale=make_data(batch,q,0,heads=heads,compute_reference=with_ref)
    n=batch*q
    prev=[np.zeros((batch,128,d),np.float32) for d in (512,64)]
    prev.extend(np.full((batch,128),-1,np.int64) for _ in range(2))
    payload=np.zeros((n,576),np.float32)
    banks=np.full(n,-1,np.int32)
    epochs=np.full(n,-1,np.int64)
    start=0
    for i,stop in enumerate(data['qcum'].tolist()):
        b=int(data['banks'][i])
        end=int(data['positions'][start])
        pos=data['positions'][start:stop]
        before=np.arange(end-127,end,dtype=np.int64)
        cap=data['tags'].shape[1]
        for dst,k in zip(prev,('hot','hot_rope','tags','epoch_tags')):
            dst[b,before%128]=data[k][b,before%cap]
        payload[start:stop,:512]=data['hot'][b,pos%cap]
        payload[start:stop,512:]=data['hot_rope'][b,pos%cap]
        banks[start:stop]=b
        epochs[start:stop]=data['epochs'][i]
        assert (prev[2][b,before%128]==before).all()
        assert (data['tags'][b,pos%cap]==pos).all()
        start=stop
    assert (data['valid']==(banks>=0)).all()
    return data,reference,scale,prev,payload,banks,epochs


def run(a,batch,q,heads,with_ref):
    import numpy as np
    import torch
    from sfa_recent128.shared_prefill import SharedPrefill, allocate, fields
    from sfa_recent128.serving_reader import ServingReader, ServingExecutionLane
    from sfa_recent128.prolog_provider import RingBinding
    from run_batched_smoke import metric
    data,reference,scale,prev,raw,banks,epochs=build_inputs(batch,q,heads,with_ref)
    device=torch.device(a.device)
    n=batch*q
    def tensor(v):
        dtype=torch.bfloat16 if v.dtype==np.float32 else None
        return torch.as_tensor(v.view(np.int8) if v.dtype==np.uint8 else v,dtype=dtype,device=device).contiguous()
    v={k:tensor(value) for k,value in data.items() if k not in ('hot','hot_rope','tags','epoch_tags')}
    raw=tensor(raw)
    x,y=raw[:,:512],raw[:,512:]
    seed=tuple(tensor(z) for z in prev)
    box=NS(request_pool_size=batch,max_tokens=n,max_query_per_request=1024,
           device=device,torch=torch,layers={},_bindings={},prefix_cache_slots=16)
    owner=SharedPrefill(NS(**vars(box),capacity=1152),NS(model_config=NS(enforce_eager=True)))
    assert owner.chunk is not None and not hasattr(owner,'work')
    import importlib.util
    spec=importlib.util.spec_from_file_location("sfa_recent128.old_p",
        a.control/"framework_integration/sfa_recent128/shared_prefill.py")
    legacy=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    old=legacy.SharedPrefill(NS(**vars(box),capacity=1152),NS(model_config=NS(enforce_eager=True)))
    histories=[allocate(torch,device,batch,c) for c in (288,128)]
    rings=[RingBinding(*fields(r),tensor(banks),v['positions'],tensor(epochs),v['valid'],1024)
           for r in (old.work,histories[1])]
    lane=NS(step=NS(token_count=n,request_ids=tuple(range(batch)),leases=[NS(bank=i) for i in range(batch)]),
            _rows=torch.arange(n,device=device,dtype=torch.long),_compact_main=True)
    cfg=NS(window=128,execution='serving',single_pass_kernel='batched_kv_split4',
           source_root=str(a.root),library_dir=str(a.lib))
    impl=NS(kv_lora_rank=512,qk_rope_head_dim=64,num_kv_heads=1,local_num_heads=heads,scale=scale)
    readers=[ServingReader(cfg,impl,execution_lane=ServingExecutionLane()) for _ in range(2)]
    import copy
    lanes=[copy.copy(lane),copy.copy(lane)]
    for reader,ring in zip(readers,rings):
        reader.prepare(device=device,cold_pages=len(v['cold']),token_capacity=n,request_capacity=batch,
                   ring_binding=ring,table_columns=v['table'].shape[1])
    args=(v['query'][:,:,:512],v['query'][:,:,512:],v['cold'],v['indices'],
          v['table'],v['qcum'],v['kvlen'])
    def transfer(dst,src):
        for bank in range(batch):
            live=src[2][bank]>=0
            tags=src[2][bank,live]
            for d,vv in zip(dst,src):
                d[bank].index_copy_(0,tags%d.shape[1],vv[bank,live])
    transfer(fields(histories[0]),seed)
    bases=[tuple(z.clone() for z in fields(histories[0])),seed]
    def restore(i):
        for dst,src in zip(fields(histories[i]),bases[i]):
            dst.copy_(src)
    def call(i):
        lane,ring,reader,ctrl=lanes[i],rings[i],readers[i],(old,owner)[i]
        if i:
            owner.begin(lane,'layer',ring,x,y,histories[i],local_rows=n)
        else:
            old.begin(lane,'layer',ring,x,y,histories[i])
        ok=False
        try:
            ctrl.before_read(lane,'layer')
            out=reader.read(*args,ring,v['banks'],v['epochs'],chunk=owner.chunk if i else None)
            ok=True
            return out
        finally:
            if i: owner.finish('layer',success=ok)
            else: old.finish('layer')
    def clean():
        torch.npu.synchronize()
        if any(bool(t.cpu().any()) for reader in readers for t in reader.fault_buffers()):
            raise RuntimeError("sticky fault on A5")
    results=[]
    for i in (0,1):
        restore(i)
        out=call(i).clone()
        clean()
        results.append((out.float().cpu().numpy(),readers[i].last_call_metadata.copy()))
    orig,new=(z[0] for z in results)
    name=results[1][1]['kernel_entry']
    if not name.startswith('qsfa_recent128_chunk'):
        raise RuntimeError('Candidate did not run the direct reader')
    if heads==64 and not name.endswith('_nopack'):
        raise RuntimeError('NoPack did not run, inspect the Q format and base ABI')
    if not np.isfinite(new).all() or not np.array_equal(new,orig):
        raise RuntimeError(f"Nonfinite or changed output {metric(new,orig)}")
    old_cpu,new_cpu=[tuple(z.cpu() for z in fields(h)) for h in histories]
    for b in range(batch):
        pos=new_cpu[2][b]
        assert (pos>=0).sum()==128 and (pos%128==torch.arange(128)).all()
        if not all(torch.equal(before[b,pos%288],after[b]) for before,after in zip(old_cpu,new_cpu)):
            raise RuntimeError('Post-attention history or tags differ')
    maths=metric(new,reference) if with_ref else None
    if maths is not None and not maths['passed']:
        raise RuntimeError(f'Independent attention reference failed {maths}')
    for _ in range(a.warmup):
        for i in (0,1):
            restore(i)
            call(i)
    clean()
    start=torch.npu.Event(enable_timing=True)
    end=torch.npu.Event(enable_timing=True)
    rounds=[]
    for j in range(a.rounds):
        pair=[0.,0.]
        for i in ((0,1) if j%2==0 else (1,0)):
            restore(i)
            start.record()
            call(i)
            end.record()
            end.synchronize()
            pair[i]=1000*start.elapsed_time(end)
        rounds.append(pair)
    clean()
    if a.profile:
        import torch_npu
        p=torch_npu.profiler
        path=a.out/f'trace_b{batch}_q{q}_h{heads}'
        with p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],
                       on_trace_ready=p.tensorboard_trace_handler(str(path))) as prof:
            restore(1)
            call(1)
            torch.npu.synchronize()
            prof.step()
        clean()
        csvs=[f for f in path.rglob('*.csv') if 'kernel_details' in f.name.lower() or 'op_summary' in f.name.lower()]
        evidence='\n'.join(p.read_text(errors='replace') for p in csvs)
        import re
        if not re.search(r'\b'+name+r'(?!_nopack)',evidence) or 'hot128_commit_history' not in evidence:
            raise RuntimeError(f'Device kernel evidence missing. Inspect {path}')
        if 'hot128_shared_prefill_writer' in evidence:
            raise RuntimeError('Unexpected staging writer on direct path')
    med=statistics.median
    return dict(shape=[batch,q,heads],entry=name,history_exact=True,output_exact=True,fp64=maths,
        counts=owner.chunk.report(),profile_checked=a.profile,
        scope='P eager post-DSACP producer + read + commit, map reused, restore excluded',
        paired_event_us=rounds,shared_us=med(p[0] for p in rounds),direct_us=med(p[1] for p in rounds),
        median_paired_ratio=med(p[1]/p[0] for p in rounds))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,help='Staged bundle53fixed')
    parser.add_argument('--control',type=Path,default=Path('/control'))
    parser.add_argument('--out',type=Path,required=True,help='New results folder')
    parser.add_argument('--device',default='npu:0')
    parser.add_argument('--rounds',type=int,default=20)
    parser.add_argument('--warmup',type=int,default=5)
    parser.add_argument('--profile',action='store_true')
    parser.add_argument('--inputs-only',action='store_true')
    a=parser.parse_args()
    a.root=a.root.resolve()
    a.lib=a.root/'reader/candidate'
    sys.path[:0]=[str(a.root/'framework_integration'),str(a.root/'experimental/single_pass')]
    cases=[(1,1,8,True),(1,4,64,True),(2,4,8,True),(1,16,8,True),(2,16,64,True),(1,128,64,False),(1,1024,8,False)]
    if a.inputs_only:
        for case in cases:
            build_inputs(*case)
        print('PASS synthetic A5 fixture construction only')
        return
    if a.rounds<2 or a.warmup<1:
        parser.error('At least two paired rounds and one warmup are needed')
    a.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(SFA_HOT128_DIRECT_CHUNK='1',SFA_SHARED_P='1',REQUEST_PD_ROLE='prefill',
        SFA_SHARED_P_LIBDIR=str(a.lib),SFA_RECENT128_DIRECT_QUERY='1',
        SFA_COMPACT_EXCHANGE='0',SFA_RECENT128_FUSED_QUERY_PACK='0')
    import torch
    import torch_npu
    torch.npu.set_device(a.device)
    with torch.inference_mode():
        for case in cases:
            record=run(a,*case)
            print(json.dumps(record),flush=True)
            with (a.out/'results.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')


if __name__=='__main__':
    main()
