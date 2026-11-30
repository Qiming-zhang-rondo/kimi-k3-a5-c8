"""Execute/admission/chunk metadata integration with host-only tensor fakes.

These calls exercise the real Python execute and builder wrappers. They do not
run asynchronous NPU kernels or prove BF16 writes/history valid on a device.
"""
from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from sfa_recent128 import serving_runner
from sfa_recent128.serving_state import ServingState
from test_serving_state_lifecycle import HostTorch,Tensor


class ChunkExecuteTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.t=HostTorch()
        self.state=ServingState(request_pool_size=2,max_tokens=8,max_query_per_request=4,
            device="npu:0",torch_module=self.t)
        self.state.slot_valid=self.t.empty((8,),dtype=self.t.bool,device="npu:0")
        self.state.register_layer("layer")
        self.vc=SimpleNamespace(additional_config={"sfa_recent128":dict(window=128,
            execution="serving",reader="single_pass",single_pass_kernel="batched_v4",
            max_query_chunk=4,library_dir="/local/library",source_root="/local/source",
            diagnostics_path=self.temp.name)},model_config=SimpleNamespace(model="host-model"),
            scheduler_config=SimpleNamespace(max_num_seqs=2,max_num_batched_tokens=8))
        t,vc,state=self.t,self.vc,self.state
        self.entered=[]
        entered=self.entered

        class Builder:
            def __init__(builder):builder.vllm_config=vc;builder.device="npu:0"
            def _build(builder,common_attn_metadata,draft_index=None):
                return SimpleNamespace(num_input_tokens=common_attn_metadata.num_input_tokens,
                    num_actual_tokens=common_attn_metadata.num_actual_tokens,
                    slot_mapping=common_attn_metadata.slot_mapping)

        class Runner:
            def __init__(runner):
                runner.vllm_config=vc;runner.device="npu:0";runner.builder=Builder()
                runner.input_batch=SimpleNamespace(req_ids=["request"],
                    req_id_to_index={"request":0},num_computed_tokens_cpu=[0])
                runner.positions=[0,1,2,3];runner.cpu_start=0;runner.skip_metadata=False
            def _build_attention_metadata(runner,num_tokens,num_reqs,max_query_len,
                                          for_cudagraph_capture=False):
                return runner.builder._build(runner.common),None
            def execute_model(runner,scheduler_output,*args,**kwargs):
                entered.append(dict(known_before_original="request" in state.requests))
                # Admission must use scheduler data before any later CPU
                # metadata bookkeeping/optimistic start is observed.
                runner.input_batch.num_computed_tokens_cpu=[runner.cpu_start]
                if runner.skip_metadata:return "metadata-not-built"
                count=len(runner.positions)
                runner.common=SimpleNamespace(positions=t.tensor(runner.positions),
                    query_start_loc=t.tensor([0,count]),slot_mapping=t.tensor(list(range(count))),
                    num_input_tokens=count,num_actual_tokens=count,max_query_len=4)
                return runner._build_attention_metadata(count,1,4)[0]

        self.runner=Runner()
        serving_runner._LAST.clear()
        def new_empty(value,shape):return t.empty(shape,dtype=value.dtype,device=value.device)
        for context in (patch.object(Tensor,"new_empty",new=new_empty,create=True),
                        patch.object(serving_runner,"get_state",return_value=state)):
            context.start();self.addCleanup(context.stop)
        serving_runner.install_runner_hooks(Runner,Builder)

    def step(self,*,new=None,cached=None,resumed=False,finished=False):
        new_reqs=[] if new is None else [SimpleNamespace(req_id="request",num_computed_tokens=new,
            prompt_token_ids=list(range(20)),block_ids=([],))]
        ids=[] if cached is None else ["request"]
        return SimpleNamespace(scheduled_new_reqs=new_reqs,
            scheduled_cached_reqs=SimpleNamespace(req_ids=ids,
                num_computed_tokens=[] if cached is None else [cached],
                resumed_req_ids={"request"} if resumed else set(),new_token_ids=[],
                new_block_ids=[None]*len(ids),all_token_ids={},num_output_tokens=[0]*len(ids)),
            num_scheduled_tokens={"request":4},total_num_scheduled_tokens=4,
            scheduled_spec_decode_tokens={},finished_req_ids={"request"} if finished else set())

    def test_new_zero_admitted_before_original_even_if_later_cpu_start_is_4096(self):
        self.runner.cpu_start=4096
        metadata=self.runner.execute_model(self.step(new=0))
        self.assertTrue(self.entered[0]["known_before_original"])
        self.assertEqual(metadata.recent128_token_positions.data.tolist(),[0,1,2,3])
        self.assertIn("request",self.state.requests)

    def test_four_execute_chunks_keep_one_bank_and_epoch_with_correct_device_positions(self):
        identity=None
        for index in range(4):
            start=index*4
            self.runner.positions=list(range(start,start+4));self.runner.cpu_start=start
            scheduler=self.step(new=0) if index==0 else self.step(cached=start)
            metadata=self.runner.execute_model(scheduler)
            lease=self.state.requests["request"]
            if identity is None:identity=(lease.bank,lease.epoch)
            self.assertEqual((lease.bank,lease.epoch),identity)
            self.assertEqual(metadata.recent128_token_positions.data.tolist(),list(range(start,start+4)))
            self.assertIs(metadata.recent128_state.requests,self.state.requests)
        self.assertEqual(len(self.entered),4)

    def test_new_apc_nonzero_without_import_is_still_rejected(self):
        self.runner.cpu_start=4096;self.runner.positions=[4096,4097,4098,4099]
        with self.assertRaises(RuntimeError):self.runner.execute_model(self.step(new=4096))
        self.assertNotIn("request",self.state.requests)
        reports=list(Path(self.temp.name).glob("request-lifecycle-failure-*.json"))
        self.assertEqual(len(reports),1)
        report=json.loads(reports[0].read_text())
        row=report["requests"]["requests"][0]
        self.assertEqual(row["birth_kind"],"official_new_nonzero_restore_required")
        self.assertEqual(row["official_new_start"],4096)
        self.assertFalse(row["current_has_lease"])
        self.assertTrue(report["requests"]["same_owner_as_scheduler_step"])
        self.assertNotIn('"request"',reports[0].read_text())

    def test_unknown_cached_or_resumed_history_cannot_be_admitted_as_zero(self):
        self.runner.cpu_start=4096;self.runner.positions=[4096,4097,4098,4099]
        for resumed in (False,True):
            for start in (0,4096):
                with self.subTest(resumed=resumed,start=start):
                    self.runner.cpu_start=start
                    with self.assertRaisesRegex(RuntimeError,"lost its persistent BF16 lease"):
                        self.runner.execute_model(self.step(cached=start,resumed=resumed))
                    self.assertNotIn("request",self.state.requests)

    def test_official_nonzero_new_cannot_bypass_import_with_mutable_cpu_zero(self):
        self.runner.cpu_start=0;self.runner.positions=[4096,4097,4098,4099]
        with self.assertRaisesRegex(RuntimeError,"Official nonzero new request requires"):
            self.runner.execute_model(self.step(new=4096))
        self.assertNotIn("request",self.state.requests)

    def test_finished_and_new_same_id_changes_epoch_before_original_execute(self):
        self.runner.execute_model(self.step(new=0))
        old=self.state.requests["request"]
        self.runner.execute_model(self.step(new=0,finished=True))
        current=self.state.requests["request"]
        self.assertIsNot(current,old)
        self.assertEqual(current.bank,old.bank)
        self.assertGreater(current.epoch,old.epoch)
        self.assertTrue(self.entered[-1]["known_before_original"])

    def test_capture_dummy_does_not_create_request_ownership(self):
        self.runner.common=SimpleNamespace(positions=self.t.tensor([0,0,0,0]),
            query_start_loc=self.t.tensor([0,4]),slot_mapping=self.t.tensor([0,0,0,0]),
            num_input_tokens=4,num_actual_tokens=4,max_query_len=4)
        metadata,_=self.runner._build_attention_metadata(4,1,4,for_cudagraph_capture=True)
        self.assertEqual(self.state.requests,{})
        self.assertFalse(metadata.recent128_token_valid.data.any())

    def test_first_chunk_without_metadata_keeps_admission_for_next_chunk_not_a_bf16_write_proof(self):
        self.runner.skip_metadata=True
        self.assertEqual(self.runner.execute_model(self.step(new=0)),"metadata-not-built")
        first=self.state.requests["request"]
        self.runner.skip_metadata=False;self.runner.cpu_start=4;self.runner.positions=[4,5,6,7]
        metadata=self.runner.execute_model(self.step(cached=4))
        self.assertIs(self.state.requests["request"],first)
        self.assertEqual(metadata.recent128_token_positions.data.tolist(),[4,5,6,7])


if __name__=="__main__":unittest.main()
