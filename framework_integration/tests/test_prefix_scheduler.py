"""Pinned V1 lookup/schedule interfaces with host-only C4 block views."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128 import prefix_scheduler as ps
from sfa_recent128.pd_connector import LEGACY_MODULE
from sfa_recent128.prefix_catalog import Capture, Restore, Receipt, PrefixCatalogError
from sfa_recent128.prefix_context import current_controller


class AttentionSpec:
    prefix_cacheable = True


class Pool:
    hash_block_size = 128
    def __init__(self):self.removed=[];self.reset_calls=0
    def _remove_cached_block_hashes(self, block):
        self.removed.append(block)
        return block.hashes
    def reset_prefix_cache(self):
        self.reset_calls+=1
        return True


class Manager:
    def __init__(self):
        self.block_pool=Pool()
        self.kv_cache_config=SimpleNamespace(has_mamba_layers=False,
            kv_cache_groups=(SimpleNamespace(kv_cache_spec=AttentionSpec()),))
        self.coordinator=SimpleNamespace(single_type_managers=(SimpleNamespace(block_size=128),))
        self.empty_kv_cache_blocks=SimpleNamespace(blocks=((),))
        self.truncations=[]
    def get_computed_blocks(self, request):
        end=request.native_h
        return SimpleNamespace(blocks=(list(range(end//128)),)),end,0
    def get_computed_blocks_for_connector(self, request):
        blocks,end,shared=self.get_computed_blocks(request)
        return blocks,end,shared,False
    def truncate_computed_blocks(self, blocks, end):
        self.truncations.append(end)
        return SimpleNamespace(blocks=(blocks.blocks[0][:end//128],))


def config(slots=4, tp=1, pp=1, pcp=1):
    return SimpleNamespace(additional_config={"sfa_recent128":dict(window=128,
        execution="serving", reader="single_pass", single_pass_kernel="batched_v4",
        max_query_chunk=1024, library_dir="/test/lib",source_root="/test/src",
        diagnostics_path="/test/diag",prefix_cache_slots=slots)},
        model_config=SimpleNamespace(model="glm",dtype="bf16",quantization="w4a8",revision="fixed"),
        cache_config=SimpleNamespace(cache_dtype="mxfp4"),
        scheduler_config=SimpleNamespace(max_num_seqs=8),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp,pipeline_parallel_size=pp,
            prefill_context_parallel_size=pcp,decode_context_parallel_size=2),
        kv_transfer_config=SimpleNamespace(engine_id="engine"),speculative_config=None)


def request(rid="request", prompt=512):
    return SimpleNamespace(request_id=rid,prompt_token_ids=[0]*prompt,num_prompt_tokens=prompt,
        block_hashes=[("prefix-"+str(end)).encode() for end in range(128,prompt+1,128)],
        num_computed_tokens=0,native_h=0)


def fixture(vc=None):
    legacy_cls=type("MooncakeConnector",(),{"__module__":LEGACY_MODULE})
    legacy=legacy_cls();legacy.connector_scheduler=SimpleNamespace()
    store=SimpleNamespace(connector_scheduler=SimpleNamespace())
    scheduler=SimpleNamespace(vllm_config=vc or config(),kv_cache_manager=Manager(),
        connector=SimpleNamespace(_connectors=[store,legacy]),requests={})
    return scheduler,legacy


def output(rid="request", start=0, count=256, *, cached=False):
    native=SimpleNamespace(native="unchanged")
    store=SimpleNamespace(store="unchanged")
    return SimpleNamespace(scheduled_new_reqs=[] if cached else [SimpleNamespace(req_id=rid,num_computed_tokens=start)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[rid] if cached else [],
            num_computed_tokens=[start] if cached else [],resumed_req_ids=set()),
        num_scheduled_tokens={rid:count},finished_req_ids=set(),
        kv_connector_metadata=SimpleNamespace(metadata=(store,native)))


class PrefixSchedulerTests(unittest.TestCase):
    def controller(self, vc=None):
        scheduler,legacy=fixture(vc)
        controller=ps.PrefixController(scheduler,hash_extractor=lambda value:value[:-4])
        return controller,scheduler,legacy

    def ready(self, controller, req, end):
        key=controller.key_for(req,end)
        capture=controller.catalog.reserve_capture(key,"warm",end)
        for worker in controller.catalog.required_workers:
            controller.accept_receipts(Receipt(worker,readykeys=(capture,)))
        return key

    def test_logical_workers_tp_pp_pcp_no_extra_dcp_or_dp_multiplier(self):
        ids=ps.required_worker_ids(config(tp=2,pp=2,pcp=2))
        self.assertEqual(len(ids),8)
        self.assertIn("pp1:pcp1:tp1",ids)

    def test_no_pair_is_joint_miss_and_shorter_pair_uses_native_view_truncation(self):
        controller,scheduler,_=self.controller()
        req=request();blocks=SimpleNamespace(blocks=([10,11,12],))
        miss=controller.choose_local(req,blocks,384,512,False)
        self.assertIs(miss[0],scheduler.kv_cache_manager.empty_kv_cache_blocks)
        self.assertEqual(miss[1:],(0,0,False))
        self.ready(controller,req,128);self.ready(controller,req,256)
        hit=controller.choose_local(req,blocks,384,512,False)
        self.assertEqual(hit[0].blocks,([10,11],))
        self.assertEqual(hit[1:],(256,0,False))
        self.assertEqual(blocks.blocks,([10,11,12],))
        self.assertEqual(scheduler.kv_cache_manager.truncations,[256])

    def test_exact_pair_preserves_native_blocks_and_shared_boundary(self):
        controller,_,legacy=self.controller();req=request();self.ready(controller,req,256)
        blocks=SimpleNamespace(blocks=([10,11],))
        hit=controller.choose_local(req,blocks,256,384,False)
        self.assertIs(hit[0],blocks);self.assertEqual(hit[1:],(256,384,False))
        self.assertIs(legacy.connector_scheduler._recent128_prefix_controller,controller)

    def test_external_pair_upgrades_undispatched_local_reservation_atomically(self):
        controller,_,_=self.controller();req=request(prompt=8192)
        local=self.ready(controller,req,128);external=self.ready(controller,req,2048)
        controller.choose_local(req,SimpleNamespace(blocks=([1],)),128,0)
        before=controller.catalog.restore_for(req.request_id)
        self.assertEqual(controller.choose_external(req,128,4096,2048),2048)
        after=controller.catalog.restore_for(req.request_id)
        self.assertEqual((before.key,after.key),(local,external))
        self.assertNotEqual(before.reservation,after.reservation)

    def test_external_unpaired_or_shorter_hit_keeps_original_local_pin(self):
        controller,_,_=self.controller();req=request(prompt=8192)
        self.ready(controller,req,128)
        controller.choose_local(req,SimpleNamespace(blocks=([1],)),128,0)
        old=controller.catalog.restore_for(req.request_id)
        self.assertEqual(controller.choose_external(req,128,4096,2048),0)
        self.assertEqual(controller.catalog.restore_for(req.request_id),old)
        self.assertEqual(controller.choose_external(req,128,0,2048),0)
        self.assertEqual(controller.catalog.restore_for(req.request_id),old)

    def test_capture_uses_official_before_step_start_not_mutated_scheduler_counter(self):
        controller,scheduler,_=self.controller();req=request();scheduler.requests[req.request_id]=req
        req.num_computed_tokens=9999
        result=output(start=0,count=256)
        ops=controller.after_schedule(result)
        captures=[op for op in ops if isinstance(op,Capture)]
        self.assertEqual([(op.key.end,op.frontier) for op in captures],[(256,256)])
        self.assertFalse(hasattr(result,"recent128_prefix_ops"))
        self.assertEqual(result.kv_connector_metadata.metadata[0].store,"unchanged")
        self.assertEqual(result.kv_connector_metadata.metadata[1].native,"unchanged")
        self.assertEqual(result.kv_connector_metadata.metadata[1].recent128_prefix_ops,ops)

    def test_full_prompt_reuses_last_aligned_prefix_before_logits_token(self):
        controller,scheduler,_=self.controller();req=request(prompt=512);scheduler.requests[req.request_id]=req
        ops=controller.after_schedule(output(start=0,count=512))
        self.assertEqual([op.key.end for op in ops if isinstance(op,Capture)],[384])

    def test_raw_missed_boundary_survives_chunks_until_materialized_and_retained(self):
        controller,scheduler,_=self.controller();req=request(prompt=512);scheduler.requests[req.request_id]=req
        controller.choose_local(req,SimpleNamespace(blocks=([1,2,3],)),384,0)
        first=controller.after_schedule(output(start=0,count=256))
        self.assertNotIn(384,[op.key.end for op in first if isinstance(op,Capture)])
        second=controller.after_schedule(output(start=256,count=256,cached=True))
        self.assertIn(384,[op.key.end for op in second if isinstance(op,Capture)])

    def test_restore_is_dispatched_once_and_async_waiter_stays_pinned_until_real_admission(self):
        controller,scheduler,_=self.controller();req=request();scheduler.requests[req.request_id]=req
        self.ready(controller,req,256)
        controller.choose_local(req,SimpleNamespace(blocks=([1,2],)),256,0)
        first=controller.after_schedule(output(start=256,count=128))
        self.assertEqual(len([op for op in first if isinstance(op,Restore)]),1)
        next_step=controller.after_schedule(output(start=384,count=128,cached=True))
        self.assertFalse(any(isinstance(op,Restore) for op in next_step))
        waiting=request("waiting");self.ready(controller,waiting,128)
        controller.choose_local(waiting,SimpleNamespace(blocks=([1],)),128,0)
        reserved=controller.catalog.restore_for("waiting")
        empty=output(count=0)
        controller.after_schedule(empty)
        self.assertEqual(controller.catalog.restore_for("waiting"),reserved)
        # Native async C4 completion later admits the request at the same h;
        # there need not be a second prefix lookup in between these frames.
        scheduler.requests["waiting"]=waiting
        admitted=controller.after_schedule(output(rid="waiting",start=128,count=128))
        self.assertIn(reserved,admitted)

    def test_unused_multi_child_reservation_cancels_only_before_dispatch_on_different_actual_start(self):
        controller,scheduler,_=self.controller();req=request();scheduler.requests[req.request_id]=req
        self.ready(controller,req,256)
        controller.choose_local(req,SimpleNamespace(blocks=([1,2],)),256,0)
        result=controller.after_schedule(output(start=0,count=128))
        self.assertFalse(any(isinstance(plan,Restore) for plan in result))
        self.assertIsNone(controller.catalog.restore_for(req.request_id))
        self.assertTrue(controller.catalog.ready_keys())

    def test_proven_finished_unissued_waiter_releases_bf16_pin(self):
        controller,_,_=self.controller();req=request();self.ready(controller,req,128)
        controller.choose_local(req,SimpleNamespace(blocks=([1],)),128,0)
        result=output(count=0);result.finished_req_ids={req.request_id}
        controller.after_schedule(result)
        self.assertIsNone(controller.catalog.restore_for(req.request_id))

    def test_real_pd_receive_keeps_native_local_hit_but_owns_bf16_import(self):
        controller,scheduler,_=self.controller();req=request();scheduler.requests[req.request_id]=req
        self.ready(controller,req,256)
        blocks=SimpleNamespace(blocks=([1,2],))
        self.assertIs(controller.choose_local(req,blocks,256,0)[0],blocks)
        result=output(count=0);result.scheduled_new_reqs=[]
        # An empty native C4 block list is still a real sidecar receive when
        # the C4 prefix already covers the full remote prompt.
        result.kv_connector_metadata.metadata[1].requests={req.request_id:SimpleNamespace(
            recent128_end=512,do_virtual=False,local_block_ids=tuple(),num_external_tokens=256)}
        ops=controller.after_schedule(result)
        self.assertFalse(any(isinstance(op,Restore) for op in ops))
        self.assertIsNone(controller.catalog.restore_for(req.request_id))
        self.assertTrue(controller.catalog.ready_keys())
        self.assertEqual(scheduler.kv_cache_manager.truncations,[])

    def test_zero_external_pd_same_frame_keeps_exact_prefix_restore_and_marks_tail_satisfied(self):
        controller,scheduler,_=self.controller();req=request();scheduler.requests[req.request_id]=req
        self.ready(controller,req,256)
        controller.choose_local(req,SimpleNamespace(blocks=([1,2],)),256,0)
        plan=controller.catalog.restore_for(req.request_id)
        result=output(start=256,count=1)
        result.kv_connector_metadata.metadata[1].requests={req.request_id:SimpleNamespace(
            recent128_end=257,do_virtual=False,local_block_ids=tuple(),num_external_tokens=0)}
        ops=controller.after_schedule(result)
        self.assertIn(plan,ops)
        self.assertEqual(result.kv_connector_metadata.metadata[1].recent128_prefix_satisfied_pd,
            {req.request_id:plan})
        self.assertEqual(controller.catalog.restore_for(req.request_id),plan)

    def test_async_pd_receive_cancels_unissued_prefix_pin_without_new_admission(self):
        controller,_,_=self.controller();req=request();self.ready(controller,req,256)
        controller.choose_local(req,SimpleNamespace(blocks=([1,2],)),256,0)
        result=output(count=0);result.scheduled_new_reqs=[]
        result.kv_connector_metadata.metadata[1].requests={req.request_id:SimpleNamespace(
            recent128_end=512,do_virtual=False)}
        self.assertFalse(any(isinstance(op,Restore) for op in controller.after_schedule(result)))
        self.assertIsNone(controller.catalog.restore_for(req.request_id))

    def test_virtual_pd_and_store_load_preserve_local_bf16_restore(self):
        for mode in ("virtual", "store", "local"):
            with self.subTest(mode=mode):
                controller,scheduler,_=self.controller();req=request();scheduler.requests[req.request_id]=req
                self.ready(controller,req,256)
                controller.choose_local(req,SimpleNamespace(blocks=([1,2],)),256,0)
                result=output(start=256,count=128)
                if mode=="virtual":
                    result.kv_connector_metadata.metadata[1].requests={req.request_id:SimpleNamespace(
                        do_virtual=True,recent128_end=512)}
                elif mode=="store":
                    result.kv_connector_metadata.metadata[0].requests={req.request_id:SimpleNamespace(
                        do_virtual=False,recent128_end=512)}
                ops=controller.after_schedule(result)
                self.assertEqual(len([op for op in ops if isinstance(op,Restore)]),1)

    def test_invalid_pd_boundary_or_late_competing_import_fails_before_dispatch(self):
        controller,scheduler,_=self.controller();req=request();scheduler.requests[req.request_id]=req
        self.ready(controller,req,256)
        controller.choose_local(req,SimpleNamespace(blocks=([1,2],)),256,0)
        result=output(start=256,count=128)
        result.kv_connector_metadata.metadata[1].requests={req.request_id:SimpleNamespace(do_virtual=False)}
        with self.assertRaisesRegex(PrefixCatalogError,"committed recent128_end"):
            controller.after_schedule(result)
        self.assertIsNotNone(controller.catalog.restore_for(req.request_id))
        controller.after_schedule(output(start=256,count=128))
        result.kv_connector_metadata.metadata[1].requests[req.request_id].recent128_end=512
        with self.assertRaisesRegex(PrefixCatalogError,"already-dispatched"):
            controller.after_schedule(result)

    def test_native_hash_removal_and_reset_preserve_return_values(self):
        controller,scheduler,_=self.controller();req=request();key=self.ready(controller,req,128)
        native=[key.native_hash+b"\0\0\0\0"]
        self.assertIs(scheduler.kv_cache_manager.block_pool._remove_cached_block_hashes(SimpleNamespace(hashes=native)),native)
        self.assertNotIn(key,controller.catalog.ready_keys())
        self.assertTrue(scheduler.kv_cache_manager.block_pool.reset_prefix_cache())
        self.assertEqual(scheduler.kv_cache_manager.block_pool.reset_calls,1)

    def test_unknown_hash_and_hybrid_contract_fail_clearly(self):
        controller,_,_=self.controller();req=request();req.block_hashes[0]=123
        with self.assertRaisesRegex(PrefixCatalogError,"hash representation"):
            controller.key_for(req,128)
        scheduler,_=fixture();scheduler.kv_cache_manager.kv_cache_config.has_mamba_layers=True
        with self.assertRaisesRegex(PrefixCatalogError,"Hybrid"):
            ps.PrefixController(scheduler)

    def test_schedule_wrapper_scopes_store_and_preserves_off_path(self):
        outer=self
        class Scheduler:
            def __init__(self,vc):
                base,_=fixture(vc);self.__dict__.update(base.__dict__)
                self.req=request();self.requests[self.req.request_id]=self.req
            def _get_local_prefix_cache_hit(self,request):
                return SimpleNamespace(blocks=([1,2],)),256,0,False
            def schedule(self):
                self.context=current_controller()
                self.hit=self._get_local_prefix_cache_hit(self.req)
                self.req.num_computed_tokens=256
                return output(start=self.hit[1],count=128)
        ps.install(Scheduler)
        live=Scheduler(config())
        result=live.schedule()
        self.assertIs(live.context,live._recent128_prefix_controller)
        self.assertIsNone(current_controller())
        self.assertEqual(live.hit[1],0)
        self.assertTrue(result.kv_connector_metadata.metadata[1].recent128_prefix_ops)
        off=Scheduler(config(slots=0));off_result=off.schedule()
        self.assertIsNone(off.context)
        self.assertEqual(off.hit[1],256)
        self.assertFalse(hasattr(off_result.kv_connector_metadata.metadata[1],"recent128_prefix_ops"))


if __name__=="__main__":unittest.main()
