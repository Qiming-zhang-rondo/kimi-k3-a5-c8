"""Actual-facade-shaped host protocol tests; no NPU execution claim."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.pd_connector import LEGACY_MODULE
from sfa_recent128.prefix_catalog import Capture, PrefixKey, Receipt
from sfa_recent128.prefix_transport import (PrefixWorkerMetadata, begin_prefix_step,
    install_prefix_hooks, prefix_source_release_event)


@dataclass
class NativeMeta:
    count: int

    def aggregate(self, other):
        return NativeMeta(self.count + other.count)


class Event:
    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1

    def query(self):
        return False


class FakePrefixWorker:
    def __init__(self, state, slots, worker_id):
        self.state, self.slots, self.worker_id = state, slots, worker_id
        self.calls, self.receipts, self.events = [], [], {}

    def begin_step(self, ops):
        self.calls.append(("begin",ops))

    def abort_step(self):
        self.calls.append("abort")

    def capture_after_producers(self):
        self.calls.append("capture")

    def poll(self):
        self.calls.append("poll")
        return self.receipts.pop(0) if self.receipts else Receipt(self.worker_id)

    def source_release_event(self, rid):
        return self.events.get(rid)


def fixture(*, slots=2, install_inside=False):
    devices = []
    def device(value):
        devices.append(value)
        return nullcontext()
    state = NS(layers={"layer":object()},prefix_layers={"layer":object()},prefix_cache_slots=slots,
               runtime_layers=[],device="npu:3",torch=NS(npu=NS(device=device)))
    vc = NS(additional_config={"sfa_recent128":dict(window=128,execution="serving",
        reader="single_pass",single_pass_kernel="batched_v4",library_dir="/tmp/lib",
        source_root="/tmp/src",diagnostics_path="/tmp/report",prefix_cache_slots=slots)})
    impl_type = type("AscendSFAImpl",(),{"__module__":"vllm_ascend.attention.sfa_v1"})
    impl = impl_type()
    impl._recent128_config = NS(enabled=True,execution="serving",prefix_cache_slots=slots)
    runtime = NS(impl=impl,state=state,layer_key="layer")
    impl._recent128_runtime = runtime
    state.runtime_layers.append(runtime)
    vc.compilation_config = NS(static_forward_context={"layer":NS(impl=impl)})
    worker = NS(vllm_config=vc,tp_rank=2,pcp_rank=1,
                _recent128_tail_bridge=NS(state=lambda:state,device=state.device))
    class MooncakeConnector:
        def __init__(self, worker=None, native=None, scheduler=None):
            self._connector_metadata = None
            if install_inside:
                install_prefix_hooks(module,worker_class=FakePrefixWorker)
            self.connector_worker, self.connector_scheduler = worker,scheduler
            self.native, self.native_seen, self.waits = native,[],[]
            self.fail_update = False

        def wait_for_save(self):
            self.waits.append("native-first")
            if hasattr(self,"_recent128_prefix_worker"):
                self._recent128_prefix_worker.calls.append("native-first")
            return "native-wait-return"

        def build_connector_worker_meta(self):
            native,self.native = self.native,None
            return native

        def update_connector_output(self, output):
            self.native_seen.append(output.kv_connector_worker_meta)
            if self.fail_update:
                raise ValueError("native update failed")
            return "native-update-return"
    MooncakeConnector.__module__ = LEGACY_MODULE
    module = NS(MooncakeConnector=MooncakeConnector,get_pp_group=lambda:NS(rank_in_group=4))
    if not install_inside:
        install_prefix_hooks(module,worker_class=FakePrefixWorker)
    connector = MooncakeConnector(worker,NativeMeta(2))
    return module,connector,worker,devices


def start(connector, ops=()):
    meta = NS(recent128_prefix_ops=ops)
    begin_prefix_step(connector,meta)
    connector._connector_metadata = meta
    return meta


class PrefixTransportTests(unittest.TestCase):
    def test_current_constructor_setattr_and_exact_rank_device_identity(self):
        for inside in (False,True):
            with self.subTest(install_inside=inside):
                module,connector,worker,devices = fixture(install_inside=inside)
                prefix = connector._recent128_prefix_worker
                self.assertEqual(prefix.worker_id,"pp4:pcp1:tp2")
                self.assertIs(worker._recent128_tail_bridge.prefix_worker,prefix)
                self.assertEqual(devices,["npu:3"])
                install_prefix_hooks(module,worker_class=FakePrefixWorker)
                connector.connector_worker = worker
                self.assertIs(connector._recent128_prefix_worker,prefix)
                self.assertEqual(devices,["npu:3"])

    def test_deferred_mtp_fills_same_placeholder_after_native_wait(self):
        _,connector,_,_ = fixture()
        plan = Capture("r",PrefixKey("ns",b"actual-hash",128),0,1,128)
        start(connector,(plan,))
        frame = connector.build_connector_worker_meta()
        self.assertEqual(frame.native,NativeMeta(2))
        self.assertEqual(frame.receipts_by_worker,{})
        worker = connector._recent128_prefix_worker
        worker.receipts.append(Receipt(worker.worker_id,(plan,)))
        self.assertEqual(connector.wait_for_save(),"native-wait-return")
        self.assertEqual(worker.calls,[('begin',(plan,)),"poll","native-first","capture","poll"])
        self.assertIs(connector.build_connector_worker_meta(),frame)
        self.assertEqual(frame.native,NativeMeta(2))
        self.assertEqual(frame.receipts_by_worker[worker.worker_id].readykeys,(plan,))
        self.assertEqual(pickle.loads(pickle.dumps(frame)),frame)
        self.assertEqual(replace(frame),frame)

    def test_steps_do_not_reuse_placeholder_and_old_bound_step_rejected(self):
        _,connector,_,_ = fixture()
        start(connector)
        first = connector.build_connector_worker_meta()
        connector.wait_for_save()
        second_meta = NS(recent128_prefix_ops=())
        begin_prefix_step(connector,second_meta)
        with self.assertRaisesRegex(RuntimeError,"stale native metadata"):
            connector.wait_for_save()
        connector._connector_metadata = second_meta
        second = connector.build_connector_worker_meta()
        self.assertIsNot(first,second)
        self.assertEqual(second.receipts_by_worker,{})
        self.assertEqual(first.receipts_by_worker,{})

    def test_no_forward_builder_polls_prior_work_without_launching_capture(self):
        _,connector,_,_ = fixture()
        start(connector,("current-unlaunched-capture",))
        worker = connector._recent128_prefix_worker
        old = Capture("old",PrefixKey("ns",b"old",128),0,1,128)
        worker.receipts.append(Receipt(worker.worker_id,(old,)))
        frame = connector.build_connector_worker_meta()
        self.assertEqual(worker.calls,[('begin',('current-unlaunched-capture',)),"poll"])
        self.assertEqual(frame.receipts_by_worker[worker.worker_id].readykeys,(old,))
        current = Capture("new",PrefixKey("ns",b"new",256),0,2,256)
        worker.receipts.append(Receipt(worker.worker_id,(current,)))
        connector.wait_for_save()
        self.assertEqual(frame.receipts_by_worker[worker.worker_id].readykeys,(old,current))

    def test_lifecycle_enters_inference_mode_outside_original_execute_decorator(self):
        _,connector,_,_ = fixture()
        worker = connector._recent128_prefix_worker
        mode = {"enabled":False,"entries":0}
        @contextmanager
        def inference():
            before = mode["enabled"]
            mode["enabled"],mode["entries"] = True,mode["entries"]+1
            try:
                yield
            finally:
                mode["enabled"] = before
        worker.state.torch.inference_mode = inference
        worker.state.torch.is_inference_mode_enabled = lambda:mode["enabled"]
        original = worker.begin_step
        def begin(ops):
            self.assertTrue(mode["enabled"])
            return original(ops)
        worker.begin_step = begin
        start(connector)
        connector.build_connector_worker_meta()
        connector.wait_for_save()
        self.assertEqual(mode,{"enabled":False,"entries":3})

    def test_aggregate_keeps_native_and_worker_generation_receipts(self):
        key = PrefixKey("ns",b"native",128)
        old,new = Capture("a",key,0,1,128),Capture("b",key,0,2,128)
        a = PrefixWorkerMetadata(NativeMeta(2),{"w":Receipt("w",(old,))})
        b = PrefixWorkerMetadata(NativeMeta(3),{"w":Receipt("w",(new,)),"other":Receipt("other")})
        merged = a.aggregate(b)
        self.assertEqual(merged.native,NativeMeta(5))
        self.assertEqual(merged.receipts_by_worker["w"].readykeys,(old,new))
        self.assertEqual(a.receipts_by_worker["w"].readykeys,(old,))
        self.assertEqual(PrefixWorkerMetadata().aggregate(a).native,NativeMeta(2))
        self.assertEqual(pickle.loads(pickle.dumps(merged)),merged)

    def test_scheduler_unwrap_restores_even_on_original_exception(self):
        module,_,_,_ = fixture()
        accepted = []
        controller = NS(accept_receipts=lambda value:accepted.append(value))
        scheduler = module.MooncakeConnector(scheduler=NS(_recent128_prefix_controller=controller))
        frame = PrefixWorkerMetadata(NativeMeta(7),{"w":Receipt("w")})
        output = NS(kv_connector_worker_meta=frame,finished_sending={"native-r"})
        self.assertEqual(scheduler.update_connector_output(output),"native-update-return")
        self.assertEqual(scheduler.native_seen,[NativeMeta(7)])
        self.assertIs(output.kv_connector_worker_meta,frame)
        self.assertEqual(accepted,[(Receipt("w"),)])
        scheduler.fail_update = True
        with self.assertRaisesRegex(ValueError,"native update failed"):
            scheduler.update_connector_output(output)
        self.assertIs(output.kv_connector_worker_meta,frame)
        self.assertEqual(len(accepted),1)
        self.assertEqual(output.finished_sending,{"native-r"})

    def test_multi_child_pairing_and_source_event_never_host_waits(self):
        _,connector,_,_ = fixture()
        event = Event()
        connector._recent128_prefix_worker.events["r"] = event
        group = NS(_connectors=[object(),connector])
        own = NS(recent128_prefix_ops=("own",))
        begin_prefix_step(group,NS(metadata=(NS(recent128_prefix_ops=("not-own",)),own)))
        self.assertEqual(connector._recent128_prefix_worker.calls,[('begin',('own',))])
        self.assertIs(prefix_source_release_event(group,"r"),event)
        self.assertEqual(event.waits,0)
        prefix_source_release_event(group,"r").wait()
        self.assertEqual(event.waits,1)

    def test_disabled_slots_delegate_without_creation_or_metadata_wrapper(self):
        _,connector,_,devices = fixture(slots=0)
        self.assertFalse(hasattr(connector,"_recent128_prefix_worker"))
        start(connector)
        self.assertEqual(connector.build_connector_worker_meta(),NativeMeta(2))
        self.assertEqual(connector.wait_for_save(),"native-wait-return")
        self.assertEqual(devices,[])
        self.assertIsNone(prefix_source_release_event(connector,"r"))


if __name__ == "__main__":
    unittest.main()
