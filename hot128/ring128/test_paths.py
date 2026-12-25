"""On A5: real capture/commit queue and P/D history, no vLLM service. CPU: also verify the NZ source reads."""
from pathlib import Path
import os,sys,ctypes as c,json
from types import SimpleNamespace as NS
import torch as t
root=Path(sys.argv[1]).resolve()
cpu='--cpu' in sys.argv
os.environ.update(SFA_SHARED_P='1',REQUEST_PD_ROLE='prefill',SFA_HOT128_DIRECT_CHUNK='1',
                  SFA_SHARED_P_LIBDIR=str(root/'reader/candidate'))
sys.path.insert(0,str(root/'framework_integration'))
from sfa_recent128.serving_state import ServingState
from sfa_recent128.shared_prefill import SharedPrefill,fields
from sfa_recent128.prefix_catalog import Capture,PrefixKey
from sfa_recent128.pd_worker import validate_tail,export_tail
from sfa_recent128 import native_writer
if cpu:
    native_writer._input_metadata=lambda x,d,_:(x.shape,x.stride(),str(x.dtype),'cpu',x.shape[0],x.stride(0),x.stride(1))
    dev=t.device('cpu')
    dll=c.CDLL(str(root/'libcpu.so'))
    check=dll.CheckChunk
    check.argtypes=[c.POINTER(c.c_void_p)]+[c.c_uint32]*4+[c.c_void_p]*3+[c.c_int]
    check.restype=c.c_int
else:
    import torch_npu
    dev=t.device('npu:0')
    t.npu.set_device(dev)
    dll=None

def rows(s,bank,epoch,q):
    x,y,route,h,n,ls,rs,_=s.chunk.pending
    ptr=(c.c_void_p*7)(*(v.data_ptr() for v in (x,y,route,*fields(h))))
    keys=t.arange(max(0,q-127),q+1)
    probes=t.tensor([(bank,epoch,q,int(k)) for k in keys]+[(bank,epoch+1,q,q),(bank,epoch,q,q+1),(bank,epoch,q,q-128)],dtype=t.long)
    out=t.zeros((len(probes),576),dtype=t.bfloat16)
    slots=t.empty(len(probes),dtype=t.long)
    assert not check(ptr,h.latent.size(0),n,ls,rs,probes.data_ptr(),slots.data_ptr(),out.data_ptr(),len(probes))
    assert (slots[:-3]>=0).all() and (slots[-3:]==-1).all(),(q,slots)
    return out[:-3]

def make(b=1):
    st=ServingState(request_pool_size=b,max_tokens=32000,max_query_per_request=1024,
                    device=dev,torch_module=t,prefix_cache_slots=3,fused_routes=False)
    cfg=NS(model_config=NS(enforce_eager=True),speculative_config=NS(num_speculative_tokens=3))
    s=st.shared_prefill=SharedPrefill(st,cfg,dll=dll)
    if cpu:s.stream=lambda:NS(npu_stream=1,stream_id=1)
    for k in ('base','draft'): st.register_layer(k)
    assert st.capacity==128 and not hasattr(s,'work')
    return st,s

def execute(st,s,rids,starts,counts,refs,keys=None,pad=0,draft=False):
    lane=st.routing_lane(('draft' if draft else 'target'))
    lane._fixed_draft=draft
    lengths=t.tensor(counts)
    pos=t.cat([t.arange(p,p+n) for p,n in zip(starts,counts)]+[t.full((pad,),-1)])
    ends=t.cat([t.tensor([0]),lengths.cumsum(0)]).int()
    bound=lane.bind_step(rids,positions=pos.to(dev),valid=(pos>=0).to(dev),
        query_start_loc=ends.to(dev),num_actual_tokens=sum(counts),token_count=len(pos),
        request_starts=dict(zip(rids,starts)))
    for layer in keys or st.layers:
        source=t.randn(len(pos),576,dtype=t.bfloat16)
        x=source.to(dev)
        s.begin(lane,layer,lane.binding(layer),x[:,:512],x[:,512:],st.layers[layer],local_rows=len(pos))
        for j,(rid,p,n,lease) in enumerate(zip(rids,starts,counts,bound.leases)):
            ref=refs.get((rid,layer),source[:0])
            assert len(ref)==p
            ref=refs[rid,layer]=t.cat((ref,source[ends[j]:ends[j+1]]))
            if cpu:
                for q in {p,p+n-1,min(p+n-1,p+127),min(p+n-1,p+128)}:
                    assert t.equal(rows(s,lease.bank,lease.epoch,q),ref[max(0,q-127):q+1])
        s.finish(layer)
        h=st.layers[layer]
        for rid,lease in zip(rids,bound.leases):
            ref=refs[rid,layer]
            end=len(ref)
            idx=t.arange(max(0,end-128),end)
            slots=(idx%128).to(dev)
            got=[v[lease.bank].index_select(0,slots).cpu() for v in fields(h)]
            assert t.equal(t.cat(got[:2],1),ref[idx]) and t.equal(got[2],idx) and (got[3]==lease.epoch).all()
    return bound

def validate(st, rid, end, refs):
    snap=export_tail(st,rid,committed_end=end,completion=NS(wait=lambda:None,synchronize=lambda:None))
    validate_tail(st,snap)
    for k,v in snap.layers.items():
        assert t.equal(t.cat((v.latent,v.rope),1).cpu(),refs[rid,k][max(0,end-128):end])
    return snap

def scenarios():
    t.manual_seed(236)
    for acc in range(4):
        st,s=make()
        refs={}
        execute(st,s,['r'],[0],[1023],refs)
        st.begin_speculation('r',committed_end=1023,draft_count=3)
        execute(st,s,['r'],[1023],[3],refs)
        st.resolve_speculation('r',accepted_tokens=acc)
        for k in st.layers:refs['r',k]=refs['r',k][:1023+acc]
        validate(st,'r',1023+acc,refs)
        execute(st,s,['r'],[1023+acc],[1],refs)
        validate(st,'r',1024+acc,refs)
        assert not s.undo
    # The first prefix straddles the old/current seam. The second lives
    # entirely inside the chunk, and its earliest rows are gone at commit.
    st,s=make()
    refs={}
    execute(st,s,['r'],[0],[995],refs)
    s.begin_schedule(NS(scheduled_new_reqs=[NS(req_id='r',num_computed_tokens=995)],
                        num_scheduled_tokens={'r':1024}))
    ops=[Capture('r',PrefixKey('test',str(end).encode(),end),i,1,2019) for i,end in enumerate((1024,1536,1920))]
    for op in ops: s.reserve(op)
    execute(st,s,['r'],[995],[1024],refs)
    for op in ops:
        assert s.take(op,st.requests['r'])
        for layer,slot in st.prefix_layers.items():
            p=op.key.end
            a,b,idx,epochs=[v[op.slot].cpu() for v in fields(slot)]
            assert t.equal(idx,t.arange(p-128,p)) and (epochs==st.requests['r'].epoch).all()
            assert t.equal(t.cat((a,b),1),refs['r',layer][p-128:p])
    # Emulate the actual P producer lifecycle without begin_speculation.
    for delta in range(3):
        execute(st,s,['r'],[2019+delta],[1],refs,['draft'],draft=True)
    assert len(s.undo['r'])==1
    snap=validate(st,'r',2019,refs)
    assert not s.undo
    d=ServingState(request_pool_size=1,max_tokens=4,max_query_per_request=1024,
            device=dev,torch_module=t,fused_routes=False)
    for key in st.layers:d.register_layer(key)
    d.acquire_request('recv',initial_position=2019)
    d.import_tail('recv',snap,source='pd',completion=NS(wait=lambda:None))
    validate(d,'recv',2019,{('recv',k):refs['r',k] for k in st.layers})
    # Full pools and bit 31 plus lane padding and reordering.
    st,s=make(32)
    refs={}
    ids=list(map(str,range(32)))
    execute(st,s,ids,[0]*32,[1024]*31+[256],refs)
    execute(st,s,ids[::-1],[256]+[1024]*31,[1]*32,refs,pad=5)
    if not cpu:t.npu.synchronize()
    print(json.dumps(dict(result='PASS',device=str(dev),history=st.capacity,work_rows=0,
                    accept=[0,1,2,3],apc=[1024,1536,1920],pd=True,rows=32000,banks=32)))
if __name__=='__main__':
    t.set_num_threads(2)
    with t.inference_mode():scenarios()
