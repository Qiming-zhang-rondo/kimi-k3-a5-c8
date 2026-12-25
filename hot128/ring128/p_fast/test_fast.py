"""Exercise the staged P reader and cleanup without an NPU."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
import unittest

import torch as t

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from ring128.p_fast import device


class Plan:
    def __init__(self,ref,direct,limit):
        self.n=len(ref)
        self.direct=direct
        self.fast=ref.dim()==1
        self.limit=limit
        self.out=t.empty(self.n,64,512,dtype=t.bfloat16)
        self.fault=t.zeros(self.n,dtype=t.int32)
    def configuration(self):
        splits=sr.serving_split_count(self.n)
        name='kv_split' if splits>1 else 'batched_v4'
        return dict(split_count=splits,selected_path=name+('_nopack' if self.direct else ''),
                    aic_count=min(self.n,self.limit) if splits==1 else self.n*splits,
                    native_max_aic=self.limit,reduction_launches=int(splits>1),
                    prefill_valid_prefix_v1=self.fast,native_output_zero_init=splits==1)
    def run_chunk(self,*params):
        q=params[0]
        q=q[:,:,:512]
        self.ids=params[3 if self.direct else 2]
        self.out.copy_(q)
        if self.fast:
            self.out[~params[-4]]=0
        return self.out
    def output(self):return self.out
    def faults(self):return self.fault
    def reset_faults(self):self.fault.zero_()

class Bridge:
    BatchedKvSplitPlan = Plan
    def configuration(self):return dict(large_t_direct_query=True)
    def prepare_batched(self,ref,*unused):
        return Plan(ref,False,16)
    def prepare_direct(self,ref,*params):
        return Plan(ref,True,params[-1] if len(params)>7 else 16)

class FastTests(unittest.TestCase):
    def setUp(self):
        sr._PLANS.clear()
        for p in (patch.dict(os.environ,dict(REQUEST_PD_ROLE='prefill',
                SFA_SHARED_P='1',SFA_HOT128_DIRECT_CHUNK='1',SFA_HOT128_PREFILL_FAST='1',
                SFA_EAGER_P_WORKSPACE_MIB='1024',SFA_RECENT128_FUSED_QUERY_PACK='0')),
                patch.object(sr,'load_bridge',return_value=Bridge()),
                patch.object(t,'npu',NS(synchronize=Mock(),is_current_stream_capturing=lambda:False),create=True)):
            p.start()
            self.addCleanup(p.stop)
        self.lane=sr.ServingExecutionLane()
    def setup_case(self,n=17,heads=64):
        cfg=NS(window=128,execution='serving',single_pass_kernel='batched_kv_split4',
               source_root='cpu',library_dir='cpu')
        impl=NS(kv_lora_rank=512,qk_rope_head_dim=64,num_kv_heads=1,local_num_heads=heads,scale=0.125)
        reader=sr.ServingReader(cfg,impl,execution_lane=self.lane,direct_query=True)
        reader._direct_format_probe=lambda _:2
        data=t.randn(n,heads,576,dtype=t.bfloat16)
        valid=t.ones(n,dtype=t.bool)
        valid[-1]=False
        ids=t.arange(2048).int().view(1,1,2048).repeat(n,1,1)
        ids[-1]=3
        h=NS(recent_latent=t.empty(1,128,512),recent_rope=t.empty(1,128,64),
             recent_position_tags=t.empty(1,128),recent_epoch_tags=t.empty(1,128),
             token_positions=t.arange(n),token_valid=valid,max_query_per_request=1024)
        reader.prepare(device=data.device,cold_pages=16,token_capacity=n,request_capacity=1,
                       ring_binding=h,table_columns=16)
        scratch=next(iter(reader.prepared.values()))
        chunk=object.__new__(dp.ChunkSource)
        chunk.local=n
        chunk.pending=(None,None,None,None,n)
        chunk.reads=0
        chunk.seen=set()
        chunk.read_inputs=lambda _: (None,)*7
        args=[data[:,:,:512],data[:,:,512:],t.zeros((16,128,1,400),dtype=t.int8),
              ids,t.arange(16).int().view(1,16),t.tensor([n-1]).int(),t.tensor([2048]).int(),
              h,t.tensor([0]).int(),t.tensor([9])]
        return reader,scratch,args,chunk
    def prepared_read(self,r,args,chunk):
        layout=r.prepare_p_read(*args[:5],args[7])
        with patch.object(t,'empty',side_effect=AssertionError('No allocation during read')):
            return r.read(*args,chunk=chunk,p_layout=layout)
    def test_layout_identity(self):
        r,s,args,chunk=self.setup_case()
        layout=r.prepare_p_read(*args[:5],args[7])
        args[3]=args[3].clone()
        with self.assertRaisesRegex(RuntimeError,'belong to this read'):
            r.read(*args,chunk=chunk,p_layout=layout)
        self.assertEqual(chunk.reads,0)
    def test_lean_and_lazy(self):
        r,s,args,chunk=self.setup_case()
        self.assertIsNone(s["query"])
        self.assertEqual(len(s["plans"]),0)
        self.assertIs(s["output"],s["direct_plans"][0].output())
        other,s2,_,_=self.setup_case()
        self.assertIs(s,s2)
        state=NS()
        for reader in (r,other): ws.account_reader(state,reader)
        self.assertEqual(state._hot_reader_bytes,17*64*1024)
        self.assertIsNone(s['indices'])
        self.assertEqual(len(state._p_fallback_bytes),1)
        expected=args[0].clone()
        expected[-1]=0
        with patch.object(t,'where',side_effect=AssertionError('Unexpected mask')):
            out=self.prepared_read(r,args,chunk)
        self.assertEqual(chunk.seen,{device.SYMBOL})
        self.assertTrue(t.equal(out,expected))
        self.assertIs(s['direct_plans'][0].ids,args[3])
        self.assertIsNone(s['indices'])
        args[3]=t.repeat_interleave(args[3],2,dim=-1)[:,:,::2]
        t.npu.is_current_stream_capturing=lambda:True
        with self.assertRaisesRegex(RuntimeError,'capture'):self.prepared_read(r,args,chunk)
        self.assertIsNone(s['indices'])
        t.npu.is_current_stream_capturing=lambda:False
        out=self.prepared_read(r,args,chunk)
        self.assertTrue(t.equal(out,expected))
        self.assertTrue(t.all(s['indices'][-1]==-1))
        self.assertEqual(s['fallback_bytes'][0],17*8*1024)
        self.assertTrue(t.all(args[3][-1]==3))
        r._direct_format_probe=lambda _:29
        t.npu.is_current_stream_capturing=lambda:True
        with self.assertRaisesRegex(RuntimeError,'capture'):self.prepared_read(r,args,chunk)
        t.npu.is_current_stream_capturing=lambda:False
        out=self.prepared_read(r,args,chunk)
        self.assertEqual(r.last_call_metadata['new_plans_created'],1)
        self.assertTrue(t.equal(out,expected))
        self.assertEqual(s['fallback_bytes'][0],17*144*1024)
        other._direct_format_probe=lambda _:29
        out=self.prepared_read(other,args,chunk)
        self.assertEqual(other.last_call_metadata['new_plans_created'],0)
        self.assertEqual(len(r.fault_buffers()),2)
        self.assertTrue(t.equal(out,expected))
        self.assertEqual(chunk.reads,4)
        state.runtime_readers=[r,other]
        state.runtime_layers=[]
        state.device='cpu'
        state._hot_reader_bytes=1024**3-1
        step=NS(total_num_scheduled_tokens=2000)
        runner=NS(vllm_config=NS(model_config=NS(enforce_eager=True)))
        with t.inference_mode():s["plans"][0].fault[0]=1
        with self.assertRaisesRegex(RuntimeError,'sticky'):ws.before_step(state,runner,step)
        self.assertTrue(r.prepared)
        r.reset_faults()
        ws.before_step(state,runner,step)
        self.assertFalse(r.prepared or other.prepared or state._p_fallback_bytes)
    def test_fused_fallback_reuses_preparation(self):
        from sfa_recent128 import serving_query_pack
        class MockPacker:
            def __init__(self,*,torch_module,output,heads,layout):
                self.dst=output[0]
                self.last_implementation='test_copy'
            def pack(self,query,rope):
                self.dst[:,:,:512].copy_(query)
                self.dst[:,:,512:].copy_(rope)
        with patch.dict(os.environ,SFA_RECENT128_FUSED_QUERY_PACK='1'), \
                patch.object(serving_query_pack,'PreparedQueryPack',MockPacker):
            r,s,args,chunk=self.setup_case()
            self.assertFalse(r._query_packers)
            self.prepared_read(r,args,chunk)
            self.assertFalse(r._query_packers)
            r._direct_format_probe=lambda _:29
            out=self.prepared_read(r,args,chunk)
            self.assertTrue(t.equal(out[:-1],args[0][:-1]))
            self.assertFalse(t.any(out[-1]))
            self.assertTrue(r.last_call_metadata['fused_query_pack'])
            self.assertEqual(len(r._query_packers),1)
            self.prepared_read(r,args,chunk)
            self.assertEqual(r.last_call_metadata['new_plans_created'],0)
            self.assertEqual(s['fallback_bytes'][0],17*144*1024)
    def test_full_prefill_budget(self):
        # Only tensor metadata is needed for accounting. The real CP budget
        # is separate and can still trigger a fault-checked cleanup.
        state = NS()
        slots = [dict(lean_p=True, output=t.empty(4000,64,512,dtype=t.bfloat16,device="meta"),
                      plans=(), direct_plans=(),fallback_bytes=[0]) for _ in range(4)]
        reader=NS(prepared=dict(enumerate(slots)),_query_packers={})
        for _ in range(78):
            ws.account_reader(state, reader)
        self.assertEqual(state._hot_reader_bytes,1000*1024**2)
        state.device='cpu'
        state.runtime_readers=[reader]
        state.runtime_layers=[]
        step=NS(total_num_scheduled_tokens=32000)
        runner=NS(vllm_config=NS(model_config=NS(enforce_eager=True)))
        ws.before_step(state,runner,step)
        t.npu.synchronize.assert_not_called()
        state._hot_cp_bytes=25*1024**2
        ws.before_step(state,runner,step)
        t.npu.synchronize.assert_called_once_with('cpu')
        self.assertEqual(state._hot_reader_bytes,0)
    def test_unchanged_paths(self):
        for n in (1,4,5,8):
            _,s,_,_=self.setup_case(n)
            self.assertFalse(s['lean_p'])
        _,s,_,_=self.setup_case(16,8)
        self.assertFalse(s['lean_p'])
        with patch.dict(os.environ,REQUEST_PD_ROLE='decode'):
            _,s,_,_=self.setup_case()
            self.assertFalse(s['lean_p'])
        with patch.dict(os.environ,SFA_HOT128_PREFILL_FAST='0'):
            r,s,args,chunk=self.setup_case()
            self.assertFalse(s['lean_p'])
            self.assertEqual(len(s['plans']),1)
            out=self.prepared_read(r,args,chunk)
            self.assertFalse(t.any(out[-1]))
            self.assertEqual(chunk.seen,{'qsfa_recent128_chunk_nopack'})
    def test_profile_without_output_select(self):
        from ring128.p_fast import trace_check as trace
        def row(name,kind,shape,ts):
            return {"Op Name":name,"OP Type":kind,"Output Shapes":shape,
                    "Task Start Time(us)":ts,"Task Duration(us)":10,"Stream ID":"1","Device_id":"0"}
        rows=[row(trace.FIXED,"x","",20),row("zero","ZerosLike","3968,64,512",22),
              row(trace.FAST,"x","",23),row("commit","x","",24),
              row(trace.C4,"x","4000,64,512",28)]
        ev=list(trace.parse(rows,0,21,27))
        self.assertEqual(ev,[(trace.FAST,3968,{"reader":10,"pre_zero":10})])
        with self.assertRaisesRegex(ValueError,'different device'):list(trace.parse(rows,1,21,27))
if __name__=='__main__':
    path=Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0,str(path/'framework_integration'))
    from sfa_recent128 import serving_reader as sr, prefill_workspace as ws, direct_prefill as dp
    t.set_num_threads(2)
    unittest.main(verbosity=2)
