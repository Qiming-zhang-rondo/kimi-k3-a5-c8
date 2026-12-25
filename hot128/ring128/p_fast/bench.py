"""Compare the installed fixed S1 and the P-specific S1. No model or network."""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from types import SimpleNamespace as NS

import numpy as np

ENTRIES = ('qsfa_recent128_chunk_nopack','qsfa_recent128_chunk_prefill_nopack')
CASES = ((1,16),(1,128),(4,124),(32,124),(4,1000))
# The T=16 arm covers partial-tile boundaries and poisoned invalid padding.
EDGES = (1,2,127,128,129,255,256,257,511,512,1023,1024,1920,2047,2048)


def synth(batch, q, shape):
    from a5_pair import build_inputs
    data, _, scale, prev, raw, banks, epochs = build_inputs(batch,q,64,False)
    ids = data['indices'][:,0]
    valid = data['valid']
    if shape == 'partial':
        counts = np.resize(np.array(EDGES),len(ids))
        if batch*q > 16:
            counts = (np.arange(len(ids))%q)+1
            counts[:len(EDGES)] = EDGES
        ids[np.arange(2048)[None,:] >= counts[:,None]] = -1
    # Poison padding and keep the original array to check input immutability.
    ids[~valid] = 3
    sizes = (ids>=0).sum(axis=1)
    assert np.all((ids>=0)==(np.arange(2048)[None,:]<sizes[:,None]))
    assert np.all(ids[valid]<=data['positions'][valid,None])
    assert sizes[valid].min()>0
    work = dict(bound_tiles=int(valid.sum())*16,
                valid_tiles=int(((sizes[valid]+127)//128).sum()),
                valid_queries=int(valid.sum()))
    return data, scale, prev, raw, banks, epochs, work


def reference(d, scale):
    """FP64 reference for the actual mutated prefixes, incl. permuted pages."""
    from host_contract import decode_c4_rows
    ref = np.zeros((len(d['valid']),64,512),np.float64)
    for row in np.flatnonzero(d['valid']):
        r = np.searchsorted(d['qcum'],row,side='right')
        bank = d['banks'][r]
        ids = d['indices'][row,0]
        ids = ids[ids>=0]
        if ids.size == 0:
            continue
        page = d['table'][r,ids//128]
        lat, rope = decode_c4_rows(d['cold'][page,ids%128,0])
        pos = d['positions'][row]
        hot = (ids<=pos)&(ids>pos-128)
        slot = ids[hot]%d['hot'].shape[1]
        lat[hot],rope[hot] = d['hot'][bank,slot],d['hot_rope'][bank,slot]
        k = np.concatenate([lat,rope],axis=1).astype('float64')
        logits = d['query'][row].astype('float64') @ k.T * scale
        p = np.exp(logits-logits.max(axis=1,keepdims=True))
        ref[row] = (p/p.sum(axis=1,keepdims=True)) @ lat.astype('float64')
    if not np.isfinite(ref).all():
        raise RuntimeError("Nonfinite independent reference")
    return ref


def test_fixture():
    from a5_pair import build_inputs
    _,expected,*_ = build_inputs(1,16,64,True)
    for mode in ('full','partial'):
        data,scale,*_,counts = synth(1,16,mode)
        ref = reference(data,scale)
        if mode=='full':
            np.testing.assert_allclose(ref,expected,rtol=1e-12,atol=1e-12)
            assert counts['valid_tiles']==counts['bound_tiles']
        else:
            assert counts['valid_tiles']<counts['bound_tiles']
            assert np.all(ref[-1]==0)
            assert np.any(ref[0]!=0)
    for mode in ('full','partial'):
        d,scale,*_ = synth(2,9,mode)
        assert np.isfinite(reference(d,scale)).all()
    print('PASS input generation + independent FP64 check. No NPU calls.')


def profile(a, label, invoke, restore):
    import torch
    from torch_npu import profiler as p
    dst = a.out/label
    with p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],
                   on_trace_ready=p.tensorboard_trace_handler(str(dst))) as prof:
        for i in (0,1):
            restore(i)
            invoke(i)
            torch.npu.synchronize()
        prof.step()
    csvs = [f for f in dst.rglob('*.csv') if 'kernel_details' in f.name.lower() or
            'op_summary' in f.name.lower()]
    evidence = '\n'.join(f.read_text(errors='replace') for f in csvs)
    names = Counter(re.findall(r'qsfa_recent128_chunk(?:_prefill)?_nopack|hot128_commit_history',evidence))
    if (not all(names[name] for name in ENTRIES) or names['hot128_commit_history']<2
            or 'hot128_shared_prefill_writer' in evidence):
        raise RuntimeError('Missing device entries, old writer or missing commits. Inspect '+str(dst))
    return dict(names)


def run(a, batch, q, mode):
    import torch
    from sfa_recent128.shared_prefill import SharedPrefill,allocate,fields
    from sfa_recent128.serving_reader import ServingReader,ServingExecutionLane
    from sfa_recent128.prolog_provider import RingBinding
    from sfa_recent128.prefill_workspace import account_reader
    from run_batched_smoke import metric
    n = batch*q
    d, scale, prev, raw, banks, epochs, work = synth(batch,q,mode)
    ref = reference(d,scale) if n <= 16 else None
    device = torch.device(a.device)

    def upload(array):
        arr = array.view(np.int8) if array.dtype==np.uint8 else array
        dtype = torch.bfloat16 if arr.dtype==np.float32 else None
        return torch.as_tensor(arr,device=device,dtype=dtype).contiguous()

    v = {k:upload(value) for k,value in d.items() if k not in ('hot','hot_rope','tags','epoch_tags')}
    raw = upload(raw)
    x, y = raw[:,:512],raw[:,512:]
    seed = tuple(map(upload,prev))
    args = (v['query'][:,:,:512],v['query'][:,:,512:],v['cold'],v['indices'],v['table'],v['qcum'],v['kvlen'])
    cfg = NS(window=128,execution='serving',single_pass_kernel='batched_kv_split4',
             source_root=str(a.root),library_dir=str(a.root/'reader/candidate'))
    impl = NS(kv_lora_rank=512,qk_rope_head_dim=64,num_kv_heads=1,local_num_heads=64,scale=scale)
    arms = []
    for i in (0,1):
        # The flag is frozen at prepare time. Plan keys distinguish both arms.
        os.environ['SFA_HOT128_PREFILL_FAST'] = str(i)
        state = NS(request_pool_size=batch,max_tokens=n,max_query_per_request=1024,
                   device=device,torch=torch,layers={},_bindings={},prefix_cache_slots=16,capacity=1152)
        ctrl = SharedPrefill(state,NS(model_config=NS(enforce_eager=True)))
        history = allocate(torch,device,batch,128)
        ring = RingBinding(*fields(history),upload(banks),v['positions'],upload(epochs),v['valid'],1024)
        lane = NS(step=NS(token_count=n,request_ids=tuple(range(batch)),
                          leases=[NS(bank=j) for j in range(batch)]),
                  _rows=torch.arange(n,device=device,dtype=torch.long),_compact_main=True)
        reader = ServingReader(cfg,impl,execution_lane=ServingExecutionLane(),direct_query=True)
        reader.prepare(device=device,cold_pages=len(v['cold']),token_capacity=n,
                       request_capacity=batch,ring_binding=ring,table_columns=v['table'].shape[1])
        account_reader(state,reader)
        if state._hot_reader_bytes != n*(272,64)[i]*1024:
            raise RuntimeError('Unexpected workspace plan')
        arms.append(NS(history=history,reader=reader,ring=ring,lane=lane,ctrl=ctrl,
                       workspace_bytes=state._hot_reader_bytes))

    def restore(i):
        for target,source in zip(fields(arms[i].history),seed):
            target.copy_(source)

    def invoke(i):
        u=arms[i]
        u.ctrl.begin(u.lane,'layer',u.ring,x,y,u.history,local_rows=n)
        ok=False
        try:
            u.ctrl.before_read(u.lane,'layer')
            layout=u.reader.prepare_p_read(*args[:5],u.ring)
            out=u.reader.read(*args,u.ring,v['banks'],v['epochs'],chunk=u.ctrl.chunk,p_layout=layout)
            ok=True
            return out
        finally:
            u.ctrl.finish('layer',success=ok)

    def check():
        torch.npu.synchronize()
        for i,u in enumerate(arms):
            if u.reader.last_call_metadata['kernel_entry']!=ENTRIES[i]:
                raise RuntimeError('Unexpected path '+str(u.reader.last_call_metadata))
            if any(bool(buf.cpu().any()) for buf in u.reader.fault_buffers()):
                raise RuntimeError('Sticky Hot128 fault')
        if not np.array_equal(v['indices'].cpu().numpy(),d['indices']):
            raise RuntimeError('TopK mutated')
        for left,right in zip(fields(arms[0].history),fields(arms[1].history)):
            if not torch.equal(left.cpu(),right.cpu()):
                raise RuntimeError('Committed history or tags differ')
        for req,bank in enumerate(d['banks']):
            rows=np.flatnonzero(d['valid'] & (banks==bank))
            end=int(d['positions'][rows[-1]])+1
            pos=np.arange(end-128,end)
            for z,k in zip(fields(arms[1].history),('hot','hot_rope','tags','epoch_tags')):
                expected=d[k][bank,pos%d[k].shape[1]]
                if not torch.equal(z[bank].cpu()[pos%128],torch.from_numpy(expected)):
                    raise RuntimeError('Incorrect ring contents for '+k)

    outputs=[]
    for i in (0,1):
        restore(i)
        outputs.append(invoke(i).cpu())
    check()
    if not torch.equal(*outputs) or not torch.isfinite(outputs[1]).all() or outputs[1][-1].any():
        raise RuntimeError('Output mismatch, nonfinite output or invalid padding')
    fp64=metric(outputs[1].float().numpy(),ref) if ref is not None else None
    if fp64 is not None and not fp64['passed']:
        raise RuntimeError('Independent reference failed '+str(fp64))
    del outputs
    for _ in range(a.warmup):
        for i in (0,1):
            restore(i)
            invoke(i)
    check()
    begin=torch.npu.Event(enable_timing=True)
    end_event=torch.npu.Event(enable_timing=True)
    samples=[]
    for j in range(a.rounds):
        pair=[None,None]
        for i in ((0,1) if j%2==0 else (1,0)):
            restore(i)
            begin.record()
            invoke(i)
            end_event.record()
            end_event.synchronize()
            pair[i]=1000*begin.elapsed_time(end_event)
        if not all(np.isfinite(x) and x>0 for x in pair):
            raise RuntimeError('Invalid timing')
        samples.append(pair)
    check()
    label=f'b{batch}_q{q}_{mode}'
    trace=profile(a,label,invoke,restore) if a.profile else None
    check()
    ratios=[fast/base for base,fast in samples]
    return dict(case=label,T=n,heads=64,topk=2048,prefix_work=work,
        entries=ENTRIES,device_trace=trace,fp64=fp64,
        output_exact=True,history_exact=True,scratch_bytes=[u.workspace_bytes for u in arms],
        scope='eager fixed128 P, producer + read + commit after DSACP; steady map, restore excluded',
        paired_event_us=samples,base_us=median(x[0] for x in samples),fast_us=median(x[1] for x in samples),
        paired_ratio=median(ratios),min_ratio=min(ratios),max_ratio=max(ratios),wins=sum(x<1 for x in ratios))


def main():
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('root',type=Path,help='staged P bundle')
    p.add_argument('--out',type=Path)
    p.add_argument('--inputs-only',action='store_true')
    p.add_argument('--device',default='npu:0')
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--rounds',type=int,default=10)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    a.root=a.root.resolve()
    sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(a.root/'framework_integration'),
                  str(a.root/'experimental/single_pass')]
    if a.inputs_only:
        test_fixture()
        return
    if not a.out or a.rounds<2 or a.rounds%2 or a.warmup<1:
        p.error('Provide new --out, positive warmup and even number of paired rounds')
    proof=json.loads((a.root/'shared_build.json').read_text())
    if proof.get('prefill_entry')!=ENTRIES[1]:
        raise RuntimeError('Expected staged P prefill candidate')
    a.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(SFA_HOT128_DIRECT_CHUNK='1',SFA_SHARED_P='1',REQUEST_PD_ROLE='prefill',
        SFA_SHARED_P_LIBDIR=str(a.root/'reader/candidate'),SFA_RECENT128_DIRECT_QUERY='1',
        SFA_COMPACT_EXCHANGE='0',SFA_RECENT128_FUSED_QUERY_PACK='0',SFA_HOT128_PA='0')
    import torch
    import torch_npu
    torch.npu.set_device(a.device)
    from sfa_recent128.serving_reader import _PLANS
    with torch.inference_mode(),(a.out/'paired.jsonl').open('x') as f:
        for b,q in CASES[:1] if a.smoke else CASES:
            for mode in ('full','partial'):
                record=run(a,b,q,mode)
                print(record['case'],record['base_us'],record['fast_us'],record['paired_ratio'],flush=True)
                f.write(json.dumps(record,allow_nan=False)+'\n')
                f.flush()
                # Dedicated single-device process. Never evict a live serving plan.
                torch.npu.synchronize()
                _PLANS.clear()
                gc.collect()
                torch.npu.empty_cache()
    print('PASS paired output, reference and history checks. See paired.jsonl for speed.')

if __name__=='__main__':
    main()
