"""Exercise the exact reviewed native call using host stubs, never an NPU."""
import builtins
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
import importlib.util
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

PATH=Path(__file__).resolve().parents[1]/"live_aclgraph_probe.py"
SPEC=importlib.util.spec_from_file_location("live_aclgraph_probe",PATH)
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)


class Mode(Enum):
    NONE=0
    PIECEWISE=1
    FULL=2


@dataclass(frozen=True)
class Bucket:
    num_tokens:int
    uniform:bool=True


class NativeFixture:
    def __init__(self):
        self.context=NS(batch_descriptor=Bucket(4),cudagraph_runtime_mode=Mode.NONE,capturing=False)
        self.replays=self.syncs=self.captures=0
        fixture=self
        class Graph:
            def replay(self):fixture.replays+=1
        npu=NS(graph=lambda *args,**kwargs:nullcontext(),
               current_stream=lambda:NS(synchronize=lambda:setattr(fixture,"syncs",fixture.syncs+1)))
        self.globals=dict(__name__=M._NATIVE_MODULE,get_forward_context=lambda:self.context,CUDAGraphMode=Mode,
            ACLGraphEntry=lambda **kwargs:NS(**kwargs,aclgraph=None,output=None,input_addresses=None),
            torch=NS(Tensor=type("Tensor",(),{}),npu=npu),UpdatableGraph=Graph,
            ExitStack=__import__("contextlib").ExitStack,patch=patch,
            logger=NS(debug=lambda *args:None,info_once=lambda *args:None),
            validate_cudagraph_capturing_enabled=lambda:None,
            super_kernel_scope=lambda *args:nullcontext(),weak_ref_tensors=lambda value:value,
            weak_ref_workspaces=lambda value:None,_graph_params=None,_draft_graph_params=None,
            _draft_graph_prefill_params=None,compilation_counter=NS(num_cudagraph_captured=0),
            _EXTRA_CTX=NS(is_draft_model=False),use_updatable_graph=lambda value:False,
            _is_old_hdk_capture_error=lambda error:False,_is_stream_resource_capture_error=lambda error:False)
        exec(compile(M._REVIEWED_CLASS_SOURCE,"<host-native-fixture>","exec",dont_inherit=True),self.globals)
        self.cls=self.globals["ACLGraphWrapper"]
        self.original=self.cls.__call__
        self.imports={}
        parts=("vllm","vllm.model_executor","vllm.model_executor.offloader","vllm.model_executor.offloader.base")
        for name in parts:
            module=ModuleType(name);module.__path__=[];self.imports[name]=module
        self.imports[parts[-1]].get_offloader=lambda:NS(sync_prev_onload=lambda:None,join_after_forward=lambda:None)

    def wrapper(self,mode=Mode.FULL,runnable=None):
        value=self.cls()
        value.runnable=runnable or (lambda *args,**kwargs:"native-output")
        value.runtime_mode=mode;value.concrete_aclgraph_entries={}
        value.aclgraph_options=NS(debug_log_enable=False,gc_disable=False,weak_ref_output=False)
        value.graph_pool=object();value.enable_super_kernel=False;value.is_debugging_mode=False
        value.enable_enpu=True;value.use_eagle=False;value.attn_backend=None
        return value

    def worker(self,target=None,draft=None):
        return NS(model_runner=NS(model=target or self.wrapper(),
            drafter=None if draft is None else NS(_runnable=draft,model=NS())))


class LiveACLGraphProbeTests(unittest.TestCase):
    def test_module_imports_no_framework_and_fingerprint_ignores_paths_lines(self):
        original=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.startswith(("torch","vllm","cloud_ops","triton")):
                raise AssertionError("Probe import must not initialize a framework")
            return original(name,*args,**kwargs)
        spec=importlib.util.spec_from_file_location("another_live_probe",PATH)
        module=importlib.util.module_from_spec(spec)
        with patch("builtins.__import__",guarded):spec.loader.exec_module(module)
        fixture=NativeFixture()
        self.assertEqual(M.code_digest(fixture.original.__code__),M.reviewed_call_digest())
        namespace=dict(__name__=M._NATIVE_MODULE)
        exec(compile("\n"*20+M._REVIEWED_CLASS_SOURCE,"elsewhere.py","exec",dont_inherit=True),namespace)
        self.assertEqual(M.code_digest(namespace["ACLGraphWrapper"].__call__.__code__),M.reviewed_call_digest())

    def test_exact_eager_capture_replay_and_automatic_restore_after_bound(self):
        fixture=NativeFixture();worker=fixture.worker();target=worker.model_runner.model
        result=M.install_live_aclgraph_probe(worker,max_calls=3)
        self.assertEqual(result["status"],"INSTALLED")
        self.assertEqual(result["selected"][0]["loaded_bytecode_sha256"],result["reviewed_bytecode_sha256"])
        self.assertEqual(target(),"native-output")
        fixture.context.cudagraph_runtime_mode=Mode.FULL
        with patch.dict(sys.modules,fixture.imports):self.assertEqual(target(),"native-output")
        self.assertEqual(target(),"native-output")
        self.assertIs(fixture.cls.__call__,fixture.original)
        target()  # After the bound there is no probe hook to execute.
        result=M.collect_stop_live_aclgraph_probe(worker)
        self.assertEqual(result["roles"]["target"],dict(successful_calls=3,eager=1,full_capture=1,full_replay=1))
        self.assertEqual(result["completed_calls"],3)
        self.assertEqual(result["stop_reason"],"max_calls")
        self.assertTrue(result["classification_only"])
        self.assertFalse(result["performance_timing"] or result["reader_kernel_membership_proven"])
        self.assertEqual(fixture.replays,2)

    def test_piecewise_replay_is_not_claimed_as_full_and_no_extra_native_sync(self):
        fixture=NativeFixture();target=fixture.wrapper(Mode.PIECEWISE);worker=fixture.worker(target)
        fixture.context.cudagraph_runtime_mode=Mode.PIECEWISE
        target.concrete_aclgraph_entries[Bucket(4)]=NS(aclgraph=NS(replay=lambda:None),output="piece")
        M.install_live_aclgraph_probe(worker,max_calls=2)
        self.assertEqual(target(),"piece")
        report=M.collect_stop_live_aclgraph_probe(worker)
        self.assertEqual(report["roles"]["target"].get("piecewise_replay"),1)
        self.assertNotIn("full_replay",report["roles"]["target"])
        self.assertEqual(fixture.syncs,0)
        # The native FULL implementation itself has a synchronization branch.
        # The observer must not add another synchronization to that behavior.
        target=fixture.wrapper();target.enable_enpu=False;worker=fixture.worker(target)
        fixture.context.cudagraph_runtime_mode=Mode.FULL
        target.concrete_aclgraph_entries[Bucket(4)]=NS(aclgraph=NS(replay=lambda:None),output="full")
        M.install_live_aclgraph_probe(worker,max_calls=1);self.assertEqual(target(),"full")
        self.assertEqual(fixture.syncs,1)

    def test_context_mode_mismatch_follows_native_eager_branch(self):
        fixture=NativeFixture();worker=fixture.worker()
        fixture.context.cudagraph_runtime_mode=Mode.PIECEWISE
        M.install_live_aclgraph_probe(worker,max_calls=1)
        self.assertEqual(worker.model_runner.model(),"native-output")
        report=M.collect_stop_live_aclgraph_probe(worker)
        self.assertEqual(report["roles"]["target"],dict(successful_calls=1,eager=1))
        self.assertEqual(report["routes"][0]["context_mode"],"PIECEWISE")
        self.assertEqual(report["routes"][0]["wrapper_mode"],"FULL")

    def test_unselected_objects_pass_through_and_shared_class_roles_stay_separate(self):
        fixture=NativeFixture();target,draft,other=(fixture.wrapper() for _ in range(3))
        worker=fixture.worker(target,draft)
        M.install_live_aclgraph_probe(worker,max_calls=2)
        other();other()
        self.assertEqual(M.collect_live_aclgraph_probe(worker,stop=False)["reserved_calls"],0)
        self.assertEqual(target(),"native-output");self.assertEqual(draft(),"native-output")
        result=M.collect_stop_live_aclgraph_probe(worker)
        self.assertEqual(result["roles"]["target"].get("eager"),1)
        self.assertEqual(result["roles"]["draft"].get("eager"),1)
        self.assertIs(fixture.cls.__call__,fixture.original)

    def test_native_exception_identity_is_preserved_and_errors_are_bounded(self):
        fixture=NativeFixture();error=RuntimeError("native sentinel")
        def fail():raise error
        worker=fixture.worker(fixture.wrapper(runnable=fail))
        M.install_live_aclgraph_probe(worker,max_calls=1)
        with self.assertRaises(RuntimeError) as raised:worker.model_runner.model()
        self.assertIs(raised.exception,error)
        report=M.collect_stop_live_aclgraph_probe(worker)
        self.assertEqual(report["completed_calls"],1)
        self.assertEqual(report["roles"]["target"],{"errors":1,"error_type:RuntimeError":1})
        self.assertIs(fixture.cls.__call__,fixture.original)

    def test_unknown_bytecode_breakable_alias_and_existing_hook_are_refused(self):
        fixture=NativeFixture();worker=fixture.worker()
        @__import__("functools").wraps(fixture.original)
        def foreign(instance,*args,**kwargs):return fixture.original(instance,*args,**kwargs)
        fixture.cls.__call__=foreign
        self.assertEqual(M.install_live_aclgraph_probe(worker)["status"],"UNSUPPORTED")
        self.assertIs(fixture.cls.__call__,foreign)
        fixture.cls.__call__=lambda instance,*args,**kwargs:None
        self.assertIn("bytecode",M.install_live_aclgraph_probe(worker)["reason"])
        fixture.cls.__call__=fixture.original
        same=fixture.wrapper();worker=fixture.worker(same,same)
        self.assertEqual(M.install_live_aclgraph_probe(worker)["status"],"UNSUPPORTED")
        breakable=type("BreakableACLGraphWrapper",(),{})()
        worker=fixture.worker(draft=breakable)
        self.assertEqual(M.install_live_aclgraph_probe(worker)["status"],"UNSUPPORTED")
        worker=fixture.worker(draft=fixture.wrapper())
        worker.model_runner.drafter.model=worker.model_runner.drafter._runnable
        worker.model_runner.drafter._runnable=NS()
        self.assertEqual(M.install_live_aclgraph_probe(worker)["status"],"UNSUPPORTED")
        self.assertIs(fixture.cls.__call__,fixture.original)

    def test_stop_never_overwrites_a_new_third_party_hook(self):
        fixture=NativeFixture();worker=fixture.worker()
        M.install_live_aclgraph_probe(worker,max_calls=2)
        foreign=lambda instance,*args,**kwargs:"foreign"
        fixture.cls.__call__=foreign
        report=M.collect_stop_live_aclgraph_probe(worker)
        self.assertIs(fixture.cls.__call__,foreign)
        self.assertEqual(len(report["restoration_conflicts"]),1)
        self.assertEqual(report["status"],"STOPPED")

    def test_invalid_bound_and_reinstallation_collision_do_not_replace_hooks(self):
        fixture=NativeFixture();worker=fixture.worker()
        for invalid in (0,65,True,1.0):
            with self.assertRaises(ValueError):M.install_live_aclgraph_probe(worker,max_calls=invalid)
        self.assertIs(fixture.cls.__call__,fixture.original)
        M.install_live_aclgraph_probe(worker,max_calls=2);hook=fixture.cls.__call__
        self.assertEqual(M.install_live_aclgraph_probe(worker)["status"],"REFUSED_ACTIVE")
        self.assertIs(fixture.cls.__call__,hook)
        other_worker=fixture.worker()
        self.assertEqual(M.install_live_aclgraph_probe(other_worker)["status"],"UNSUPPORTED")
        self.assertIs(fixture.cls.__call__,hook)
        M.collect_stop_live_aclgraph_probe(worker)

    def test_explicit_stop_during_inflight_call_never_waits_and_reports_partial_counts(self):
        fixture=NativeFixture();entered,release=threading.Event(),threading.Event();results=[]
        def runnable():
            entered.set()
            if not release.wait(2):raise AssertionError("Test coordination timed out")
            return "done"
        worker=fixture.worker(fixture.wrapper(runnable=runnable))
        M.install_live_aclgraph_probe(worker,max_calls=1)
        thread=threading.Thread(target=lambda:results.append(worker.model_runner.model()))
        thread.start()
        try:
            self.assertTrue(entered.wait(2))
            report=M.collect_stop_live_aclgraph_probe(worker)
            self.assertEqual(report["in_flight"],1)
            self.assertFalse(report["counts_final"])
            self.assertIs(fixture.cls.__call__,fixture.original)
        finally:release.set();thread.join(2)
        self.assertFalse(thread.is_alive());self.assertEqual(results,["done"])
        self.assertEqual(M.collect_stop_live_aclgraph_probe(worker)["completed_calls"],1)


if __name__=="__main__":unittest.main()
