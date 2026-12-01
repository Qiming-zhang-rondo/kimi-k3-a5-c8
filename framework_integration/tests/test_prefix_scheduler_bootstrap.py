"""Actual-class/factory/constructor ordering without importing an NPU stack."""
from functools import wraps
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sfa_recent128 import prefix_scheduler as ps
from sfa_recent128.prefix_catalog import Capture, Restore, Receipt
from test_prefix_scheduler import config, fixture, output, request


def result(rid="request",start=0,count=128):
    value=output(rid=rid,start=start,count=count)
    value.kv_connector_metadata=value.kv_connector_metadata.metadata[1]
    return value


def populate(scheduler,vc,role):
    base,legacy=fixture(vc)
    scheduler.__dict__.update(base.__dict__)
    scheduler.connector=legacy
    child_class=type("MooncakeConnectorScheduler",(),{"__module__":ps.__name__.replace(
        "sfa_recent128.prefix_scheduler","vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector")})
    legacy.connector_scheduler=child_class()
    legacy.connector_scheduler.kv_role=role
    scheduler.req=request();scheduler.req.native_h=384
    scheduler.requests[scheduler.req.request_id]=scheduler.req


def classes():
    class Scheduler:
        def __init__(self,vc,role="kv_producer"):
            populate(self,vc,role)
        def _get_local_prefix_cache_hit(self,request):
            return self.kv_cache_manager.get_computed_blocks_for_connector(request)
        def schedule(self):
            self.hit=self._get_local_prefix_cache_hit(self.req)
            return result(rid=self.req.request_id,start=self.hit[1])
    class SchedulerConfig:
        def __init__(self,selected=Scheduler):self.selected=selected
        def get_scheduler_cls(self):return self.selected
    return Scheduler,SchedulerConfig


def ready(controller,req,end=256):
    key=controller.key_for(req,end)
    plan=controller.catalog.reserve_capture(key,"warm",end)
    for worker in controller.catalog.required_workers:controller.accept_receipts(Receipt(worker,readykeys=(plan,)))
    return key


class PrefixSchedulerBootstrapTests(unittest.TestCase):
    def bootstrap(self,base,factory):
        return ps.install_scheduler_bootstrap(config_class=factory,scheduler_class=base)

    def test_factory_selected_store_free_producer_and_consumer_are_attached_before_first_step(self):
        for role in ("kv_producer","kv_consumer"):
            with self.subTest(role=role):
                base,factory=classes();self.bootstrap(base,factory)
                cls=factory().get_scheduler_cls();scheduler=cls(config(),role)
                controller=scheduler._recent128_prefix_controller
                self.assertIs(scheduler.connector.connector_scheduler._recent128_prefix_controller,controller)
                proof=scheduler._recent128_prefix_startup_proof
                self.assertTrue(proof["controller_attached"] and proof["legacy_controller_attached"])
                self.assertTrue(proof["schedule_hook"] and all(proof["manager_lookup_hooks"].values()))
                first=scheduler.schedule()
                self.assertEqual(scheduler.hit[1],0)
                self.assertTrue(any(isinstance(op,Capture) for op in first.kv_connector_metadata.recent128_prefix_ops))
                # Producer-side captures are legitimate too. A real receipt
                # must reach this same attached child controller, then a new
                # request sharing that prefix can dispatch a paired Restore.
                capture=next(op for op in first.kv_connector_metadata.recent128_prefix_ops if isinstance(op,Capture))
                for worker in controller.catalog.required_workers:
                    controller.accept_receipts(Receipt(worker,readykeys=(capture,)))
                self.assertIn(capture.key,controller.catalog.ready_keys())
                scheduler.req=request("repeat");scheduler.req.native_h=384
                scheduler.requests[scheduler.req.request_id]=scheduler.req
                reused=scheduler.schedule()
                self.assertTrue(any(isinstance(op,Restore) for op in reused.kv_connector_metadata.recent128_prefix_ops))

    def test_factory_covers_subclass_override_and_only_finishes_outer_constructor(self):
        base,factory=classes();self.bootstrap(base,factory)
        class Recompute(base):
            def __init__(self,vc):
                super().__init__(vc)
                self.assert_no_early_controller=not hasattr(self,"_recent128_prefix_controller")
                self.derived_ready=True
            def schedule(self):
                # An actual custom scheduler can bypass the helper entirely.
                self.hit=self.kv_cache_manager.get_computed_blocks(self.req)
                return result(start=self.hit[1])
        selected=factory(Recompute).get_scheduler_cls()
        scheduler=selected(config())
        self.assertTrue(scheduler.assert_no_early_controller and scheduler.derived_ready)
        self.assertTrue(scheduler._recent128_prefix_controller.startup_proof["actual_scheduler"].endswith("Recompute"))
        scheduler.schedule();self.assertEqual(scheduler.hit[1],0)

    def test_nested_base_schedule_and_later_copied_marker_override_emit_ops_once(self):
        base,factory=classes();self.bootstrap(base,factory)
        class Async(base):
            def schedule(self):return super().schedule()
        selected=factory(Async).get_scheduler_cls();scheduler=selected(config())
        controller=scheduler._recent128_prefix_controller
        calls=[];after=controller.after_schedule
        controller.after_schedule=lambda value:(calls.append(value),after(value))[1]
        scheduler.schedule();self.assertEqual(len(calls),1)
        previous=selected.schedule
        @wraps(previous)
        def vendor_override(self):return previous(self)
        selected.schedule=vendor_override
        self.assertFalse(ps._method_owned(selected.schedule))
        factory(selected).get_scheduler_cls()
        scheduler.schedule();self.assertEqual(len(calls),2)
        self.assertTrue(ps._method_owned(selected.schedule))

    def test_direct_manager_three_four_and_helper_lookups_clip_exactly_once(self):
        base,factory=classes();self.bootstrap(base,factory)
        scheduler=factory().get_scheduler_cls()(config());controller=scheduler._recent128_prefix_controller
        ready(controller,scheduler.req)
        choose=controller.choose_local;calls=[]
        controller.choose_local=lambda *args,**kwargs:(calls.append(args),choose(*args,**kwargs))[1]
        for lookup,fields in ((scheduler.kv_cache_manager.get_computed_blocks,3),
                              (scheduler.kv_cache_manager.get_computed_blocks_for_connector,4),
                              (scheduler._get_local_prefix_cache_hit,4)):
            before=len(calls);hit=lookup(scheduler.req)
            self.assertEqual(len(hit),fields);self.assertEqual(hit[1],256)
            self.assertEqual(len(calls),before+1)
        actual=scheduler.schedule()
        self.assertEqual(len([op for op in actual.kv_connector_metadata.recent128_prefix_ops if isinstance(op,Restore)]),1)

    def test_actual_custom_class_without_native_lookup_helper_still_gates_manager_hits(self):
        base,factory=classes();self.bootstrap(base,factory)
        class DirectScheduler:
            def __init__(self,vc):populate(self,vc,"kv_producer")
            def schedule(self):
                self.hit=self.kv_cache_manager.get_computed_blocks_for_connector(self.req)
                return result(start=self.hit[1])
        scheduler=factory(DirectScheduler).get_scheduler_cls()(config())
        self.assertFalse(hasattr(scheduler,"_get_local_prefix_cache_hit"))
        actual=scheduler.schedule()
        self.assertEqual(scheduler.hit[1],0)
        self.assertTrue(actual.kv_connector_metadata.recent128_prefix_ops)

    def test_install_inside_already_entered_constructor_is_repaired_before_first_lookup(self):
        class AlreadyEntered:
            def __init__(self,vc):
                populate(self,vc,"kv_producer")
                ps.install(AlreadyEntered)
                self.ctor_complete=True
            def _get_local_prefix_cache_hit(self,request):
                return self.kv_cache_manager.get_computed_blocks_for_connector(request)
            def schedule(self):
                self.hit=self._get_local_prefix_cache_hit(self.req)
                return result(start=self.hit[1])
        scheduler=AlreadyEntered(config())
        self.assertFalse(hasattr(scheduler,"_recent128_prefix_controller"))
        actual=scheduler.schedule()
        self.assertTrue(scheduler.ctor_complete)
        self.assertIsNotNone(scheduler.connector.connector_scheduler._recent128_prefix_controller)
        self.assertTrue(actual.kv_connector_metadata.recent128_prefix_ops)

    def test_off_instances_keep_original_manager_result_and_no_controller(self):
        base,factory=classes();self.bootstrap(base,factory)
        vc=config();vc.additional_config["sfa_recent128"]["window"]=0
        scheduler=factory().get_scheduler_cls()(vc)
        self.assertFalse(hasattr(scheduler,"_recent128_prefix_controller"))
        self.assertEqual(scheduler.kv_cache_manager.get_computed_blocks(scheduler.req)[1],384)
        actual=scheduler.schedule()
        self.assertFalse(hasattr(actual.kv_connector_metadata,"recent128_prefix_ops"))

    def test_platform_bridge_bootstraps_before_any_ascend_config_factory_call(self):
        base,factory=classes()
        modules={}
        config_module=ModuleType("vllm.config.scheduler");config_module.SchedulerConfig=factory
        scheduler_module=ModuleType("vllm.v1.core.sched.scheduler");scheduler_module.Scheduler=base
        ascend_module=ModuleType("vllm_ascend.ascend_config");calls=[]
        ascend_module.init_ascend_config=lambda *args,**kwargs:calls.append(args)
        modules.update({config_module.__name__:config_module,scheduler_module.__name__:scheduler_module,
                        ascend_module.__name__:ascend_module})
        path=Path(__file__).resolve().parents[1]/"sfa_recent128/config_bridge.py"
        spec=importlib.util.spec_from_file_location("sfa_recent128.bootstrap_config_bridge_test",path)
        bridge=importlib.util.module_from_spec(spec);spec.loader.exec_module(bridge)
        with patch.dict(sys.modules,modules):
            report=bridge.install()
            self.assertEqual(report["scheduler_bootstrap"]["status"],"INSTALLED")
            self.assertEqual(calls,[])
            scheduler=factory().get_scheduler_cls()(config())
            self.assertIsNotNone(scheduler.connector.connector_scheduler._recent128_prefix_controller)
            self.assertEqual(calls,[])


if __name__=="__main__":unittest.main()
