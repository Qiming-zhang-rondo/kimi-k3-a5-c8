# SPDX-License-Identifier: Apache-2.0
"""Bounded host-only c09 ACLGraph branch probe for an existing worker RPC.

Stage this module on the service's existing Python source path, then pass
``install_live_aclgraph_probe`` and ``collect_stop_live_aclgraph_probe`` to
the existing real-worker collective RPC. No engine/service is constructed.

Only exact selected native ACLGraphWrapper instances are observed. The native
call is unchanged, including its own synchronization/exception behavior. This
probe adds no Tensor operation, device query, synchronization, timing or log.
FULL wrapper replay is host dispatch evidence, not proof of an individual
reader kernel's membership in the device graph. PIECEWISE is never FULL.

Embedded __call__ source: vllm-project/vllm-ascend c09d3e20b9c45c80b34ae3781440d90904a44023,
vllm_ascend/compilation/acl_graph.py; original copyright vLLM contributors,
Apache-2.0. It is compiled but NEVER executed to verify runtime bytecode.
"""
from collections import Counter
from dataclasses import fields, is_dataclass
from functools import lru_cache, wraps
import hashlib
import json
from threading import RLock
from types import CodeType, FunctionType
import sys
import weakref

_NATIVE_MODULE="vllm_ascend.compilation.acl_graph"
_PROTOCOL="recent128-live-aclgraph-c09-v1"
_WORKER_ATTRIBUTE="_recent128_live_aclgraph_probe"
_HOOK_ATTRIBUTE="_recent128_live_aclgraph_probe_hook"
_INSTALL_LOCK=RLock()
_RPC_LOCK=RLock()

# Replaced below with the exact public source; no framework import is needed.
_REVIEWED_CLASS_SOURCE = 'class ACLGraphWrapper:\n    def __call__(self, *args, **kwargs):\n        forward_context = get_forward_context()\n        batch_descriptor = forward_context.batch_descriptor\n        aclgraph_runtime_mode = forward_context.cudagraph_runtime_mode\n\n        if aclgraph_runtime_mode == CUDAGraphMode.NONE or aclgraph_runtime_mode != self.runtime_mode:\n            # CUDAGraphMode.NONE could mean the profile run, a warmup run, or\n            # running without aclgraphs.\n            # We do not trigger capture/replay if the runtime mode is not\n            # matches. This enables properly dispatching to the correct\n            # CUDAGraphWrapper when nesting multiple instances with different\n            # runtime modes.\n            return self.runnable(*args, **kwargs)\n\n        if batch_descriptor not in self.concrete_aclgraph_entries:\n            # create a new entry for this batch descriptor\n            self.concrete_aclgraph_entries[batch_descriptor] = ACLGraphEntry(batch_descriptor=batch_descriptor)\n\n        entry = self.concrete_aclgraph_entries[batch_descriptor]\n\n        if entry.aclgraph is None:\n            if self.aclgraph_options.debug_log_enable:\n                # Since we capture aclgraph for many different shapes and\n                # capturing is fast, we don\'t need to log it for every\n                # shape. E.g. we only log it for the first subgraph in\n                # piecewise mode.\n                logger.debug("Capturing ACL graph (%s, %s)", self.runtime_mode.name, entry.batch_descriptor)\n            # validate that aclgraph capturing is legal at this point.\n            validate_cudagraph_capturing_enabled()\n\n            input_addresses = [x.data_ptr() for x in args if isinstance(x, torch.Tensor)]\n            entry.input_addresses = input_addresses\n            aclgraph = UpdatableGraph()\n\n            with ExitStack() as stack:\n                if self.aclgraph_options.gc_disable:\n                    # during every model forward for piecewise aclgraph\n                    # mode, we will capture many pieces of aclgraphs\n                    # (roughly one per layer). running gc again and again\n                    # across layers will make the aclgraph capture very slow.\n                    # therefore, we only run gc for the first graph,\n                    # and disable gc for the rest of the graphs.\n                    stack.enter_context(patch("gc.collect", lambda: None))\n                    stack.enter_context(patch("torch.npu.empty_cache", lambda: None))\n\n                # mind-exploding: carefully manage the reference and memory.\n\n                # Sync offloader\'s copy stream before capture.\n                # Ensure any pre-capture prefetches from offloader are complete.\n                from vllm.model_executor.offloader.base import get_offloader\n\n                get_offloader().sync_prev_onload()\n                forward_context.capturing = True\n                try:\n                    with torch.npu.graph(aclgraph, pool=self.graph_pool):\n                        # `output` is managed by pytorch\'s aclgraph pool\n                        with super_kernel_scope("full_model", self.enable_super_kernel):\n                            output = self.runnable(*args, **kwargs)\n                        # Join offloader\'s copy stream after forward to avoid\n                        # unjoined stream error. The last layer\'s start_prefetch\n                        # forks copy_stream, but wait_prefetch only happens in\n                        # the next forward pass.\n                        get_offloader().join_after_forward()\n                        if self.aclgraph_options.weak_ref_output:\n                            # by converting it to weak ref,\n                            # the original `output` will immediately be released\n                            # to save memory. It is only safe to do this for\n                            # the last graph in piecewise aclgraph mode, because\n                            # the output of the last graph will not be used by\n                            # any other acl graph.\n                            output = weak_ref_tensors(output)\n                except RuntimeError as exc:\n                    if _is_old_hdk_capture_error(exc):\n                        raise RuntimeError(\n                            "ACL graph capture failed with an old Ascend HDK/CANN stack "\n                            "signature (`Alloc sq cq fail`). Please upgrade Ascend HDK to "\n                            "25.5.1 or later and use the matching CANN stack.\\n"\n                            f"Original error:\\n{exc}"\n                        ) from exc\n                    elif _is_stream_resource_capture_error(exc):\n                        raise RuntimeError(\n                            "ACL graph capture failed with a known stream-resource exhaustion "\n                            "signature. Consider reducing cudagraph_capture_sizes, lowering "\n                            "max_cudagraph_capture_size, preferring FULL or FULL_DECODE_ONLY for "\n                            "mostly uniform decode workloads, or temporarily disabling graph mode "\n                            "to confirm the failure is capture-related.\\n"\n                            f"Original error:\\n{exc}"\n                        ) from exc\n                    raise\n\n            if self.enable_super_kernel:\n                aclgraph.super_kernel_optimize(\n                    optimize_options={\n                        "dcci_after_kernel_end": [".*"],\n                    },\n                )\n                logger.info_once("Super kernel optimization is enabled for ACL graph capture.")\n\n            # here we always use weak ref for the workspaces\n            # to save memory\n            global _graph_params\n            global _draft_graph_params\n            global _draft_graph_prefill_params\n            weak_ref_workspaces(_graph_params)\n            weak_ref_workspaces(_draft_graph_params)\n            weak_ref_workspaces(_draft_graph_prefill_params)\n\n            # here we always use weak ref for the output\n            # to save memory\n            entry.output = weak_ref_tensors(output)\n            entry.aclgraph = aclgraph\n\n            compilation_counter.num_cudagraph_captured += 1\n\n            # important: we need to return the output, rather than\n            # the weak ref of the output, so that pytorch can correctly\n            # manage the memory during acl graph capture\n            return output\n\n        if self.is_debugging_mode:\n            # check if the input addresses are the same\n            new_input_addresses = [x.data_ptr() for x in args if isinstance(x, torch.Tensor)]\n            assert new_input_addresses == entry.input_addresses, (\n                f"Input addresses for aclgraphs are different "\n                f"during replay. Expected {entry.input_addresses}, "\n                f"got {new_input_addresses}"\n            )\n\n        # In async scheduling or multi-threaded (MT) scenarios, it is possible that\n        # the CPU\'s record event (from update_attn_params) for the iteration i completes\n        # before the grph replay of iteration i-1.\n        # To ensure proper ordering, we must call synchronize here before replaying,\n        # so that update_attn_params only executes after the previous graph replay has fully completed.\n        # If we do not in main model and in full-graph mode when using merge-eagle-graph,\n        # we do not need to synchronize.\n        # When enable_enpu is on, model_runner orders update vs replay; skip here.\n        # When FULL + EAGLE draft (merge path), replay does not need this barrier.\n        is_draft_eagle = _EXTRA_CTX.is_draft_model and self.use_eagle\n        need_sync = self.runtime_mode == CUDAGraphMode.FULL and not is_draft_eagle\n        if not self.enable_enpu and need_sync:\n            torch.npu.current_stream().synchronize()\n        if self.runtime_mode == CUDAGraphMode.FULL and use_updatable_graph(self.attn_backend):\n            self._updatable_graph_replay(forward_context, entry.aclgraph)\n        else:\n            entry.aclgraph.replay()\n        logger.info_once("ACL graph replay is active (logged once).")\n        return entry.output\n'


def _constant(value):
    if isinstance(value,CodeType):return _code_identity(value)
    if isinstance(value,tuple):return ["tuple",[_constant(item) for item in value]]
    if isinstance(value,frozenset):return ["frozenset",sorted((_constant(item) for item in value),key=repr)]
    if isinstance(value,bytes):return ["bytes",value.hex()]
    if value is None or type(value) in (str,int,float,bool):return value
    return [type(value).__name__,repr(value)]


def _code_identity(code):
    # Exclude paths/line tables/qualnames; preserve actual operations,
    # exception regions, argument layout, closures and nested comprehensions.
    return dict(code=code.co_code.hex(),exception_table=getattr(code,"co_exceptiontable",b"").hex(),
        args=(code.co_argcount,code.co_posonlyargcount,code.co_kwonlyargcount),
        flags=code.co_flags,names=code.co_names,varnames=code.co_varnames,
        freevars=code.co_freevars,cellvars=code.co_cellvars,
        constants=[_constant(item) for item in code.co_consts])


def code_digest(code):
    if not isinstance(code,CodeType):raise TypeError("A real Python code object is required")
    return hashlib.sha256(json.dumps(_code_identity(code),sort_keys=True,
        separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def reviewed_call_digest():
    module=compile(_REVIEWED_CLASS_SOURCE,"<reviewed-c09-aclgraph>","exec",
        dont_inherit=True,optimize=sys.flags.optimize)
    cls=next(item for item in module.co_consts if isinstance(item,CodeType) and item.co_name=="ACLGraphWrapper")
    call=next(item for item in cls.co_consts if isinstance(item,CodeType) and item.co_name=="__call__")
    return code_digest(call)


def _type_name(value):return type(value).__module__+"."+type(value).__qualname__


def _scalar(value):
    if value is None or type(value) in (str,int,float,bool):return value
    name=getattr(value,"name",None)
    return name if type(name) is str else {"type":_type_name(value)}


def _bucket(value):
    if is_dataclass(value):
        return {item.name:_scalar(getattr(value,item.name)) for item in fields(value)[:16]}
    return _scalar(value)


def _native_class(value):
    cls=type(value)
    return cls if cls.__module__==_NATIVE_MODULE and cls.__name__=="ACLGraphWrapper" else None


def _selected_wrappers(worker):
    runner=getattr(worker,"model_runner",None)
    if runner is None:return [],[{"role":"target","reason":"No actual model_runner"}]
    selected=[];unsupported=[]
    target=getattr(runner,"model",None)
    if _native_class(target) is None:
        unsupported.append(dict(role="target",type=_type_name(target),reason="Not the exact native c09 ACLGraphWrapper"))
    else:selected.append(("target",target,["model_runner.model"]))
    draft=getattr(runner,"drafter",None)
    if draft is not None:
        candidates=[(name,getattr(draft,name,None)) for name in ("_runnable","model")]
        native=[(name,value) for name,value in candidates if value is not None and _native_class(value) is not None]
        # Do not infer execution through an unknown outer runnable (including
        # Breakable) by falling back to a different model attribute.
        outer=candidates[0][1]
        if outer is not None and _native_class(outer) is None:
            native=[]
        unique={id(value):value for _,value in native}
        if len(unique)!=1:
            unsupported.append(dict(role="draft",reason="Missing/ambiguous native draft wrapper; Breakable is unsupported",
                candidates=[dict(path=name,type=_type_name(value)) for name,value in candidates if value is not None]))
        else:
            value=next(iter(unique.values()))
            selected.append(("draft",value,["model_runner.drafter."+name for name,item in native if item is value]))
    if len({id(value) for _,value,_ in selected})!=len(selected):
        unsupported.append(dict(role="target/draft",reason="Aliased wrapper cannot distinguish roles"))
    return selected,unsupported


class _Probe:
    protocol=_PROTOCOL
    def __init__(self,selected,max_calls):
        self.lock=RLock();self.max_calls=max_calls
        self.reserved=self.completed=self.in_flight=0
        self.active=True;self.stop_reason=None
        self.originals={};self.hooks={};self.targets={};self.counts={};self.routes={}
        self.restoration_conflicts=[];self.internal_errors=[]
        for role,value,paths in selected:
            cls=type(value);original=vars(cls).get("__call__")
            if not isinstance(original,FunctionType) or hasattr(original,"__wrapped__") or getattr(original,_HOOK_ATTRIBUTE,False):
                raise ValueError("Native __call__ already has an unknown/decorated hook")
            if code_digest(original.__code__)!=reviewed_call_digest():
                raise ValueError("Native __call__ bytecode differs from reviewed c09")
            namespace=vars(value)
            mode=namespace.get("runtime_mode")
            enum=original.__globals__.get("CUDAGraphMode")
            get_context=original.__globals__.get("get_forward_context")
            if (not callable(get_context) or enum is None or not hasattr(enum,"NONE")
                    or _scalar(mode) not in ("FULL","PIECEWISE")
                    or type(namespace.get("concrete_aclgraph_entries")) is not dict):
                raise ValueError("Unknown native wrapper/context metadata contract")
            self.originals[cls]=original
            self.targets[id(value)]=dict(reference=weakref.ref(value),role=role,paths=paths,
                get_context=get_context,enum=enum,mode=mode,type=_type_name(value),
                loaded_bytecode_sha256=code_digest(original.__code__))
            self.counts[role]=Counter()

    def install(self):
        with self.lock,_INSTALL_LOCK:
            for cls,original in self.originals.items():
                if vars(cls).get("__call__") is not original:
                    raise ValueError("Native __call__ changed during probe installation")
            for cls,original in self.originals.items():
                self.hooks[cls]=self._make_hook(original)
                cls.__call__=self.hooks[cls]

    def _make_hook(self,original):
        probe=self
        @wraps(original)
        def observed(instance,*args,**kwargs):
            target=probe.targets.get(id(instance))
            if target is None or target["reference"]() is not instance:
                return original(instance,*args,**kwargs)
            with probe.lock:
                if not probe.active or probe.reserved>=probe.max_calls:
                    token=None
                else:
                    probe.reserved+=1;probe.in_flight+=1;token=probe.reserved
            if token is None:return original(instance,*args,**kwargs)
            try:
                branch,bucket,context_mode=probe._classify(instance,target)
            except Exception as error:
                branch,bucket,context_mode="unclassified",None,"UNKNOWN"
                with probe.lock:probe.internal_errors.append(type(error).__name__)
            try:
                result=original(instance,*args,**kwargs)
            except BaseException as error:
                probe._finish_safely(target,branch,bucket,context_mode,type(error).__name__)
                raise
            probe._finish_safely(target,branch,bucket,context_mode,None)
            return result
        setattr(observed,_HOOK_ATTRIBUTE,True)
        return observed

    @staticmethod
    def _classify(instance,target):
        context=target["get_context"]()
        mode=context.cudagraph_runtime_mode
        bucket=_bucket(context.batch_descriptor)
        if mode==target["enum"].NONE or mode!=target["mode"]:
            return "eager",bucket,_scalar(mode)
        entries=vars(instance)["concrete_aclgraph_entries"]
        entry=entries.get(context.batch_descriptor)
        branch="capture" if entry is None or entry.aclgraph is None else "replay"
        return branch,bucket,_scalar(mode)

    def _finish_safely(self,target,branch,bucket,context_mode,error):
        # Diagnostic failures must never replace native results/exceptions.
        try:
            with self.lock:
                self.completed+=1;self.in_flight-=1
                counter=self.counts[target["role"]]
                if error is not None:
                    counter["errors"]+=1;counter["error_type:"+error]+=1
                else:
                    counter["successful_calls"]+=1
                    wrapper_mode=_scalar(target["mode"])
                    key=branch if branch=="eager" else str(wrapper_mode).lower()+"_"+branch
                    counter[key]+=1
                    route=json.dumps(dict(role=target["role"],wrapper_mode=wrapper_mode,
                        context_mode=context_mode,branch=branch,bucket=bucket),sort_keys=True,separators=(",",":"))
                    self.routes[route]=self.routes.get(route,0)+1
                if self.reserved>=self.max_calls and self.in_flight==0:self._stop_locked("max_calls")
        except Exception as diagnostic_error:
            self.internal_errors.append(type(diagnostic_error).__name__)

    def _stop_locked(self,reason):
        self.active=False;self.stop_reason=self.stop_reason or reason
        with _INSTALL_LOCK:
            for cls,hook in self.hooks.items():
                current=vars(cls).get("__call__")
                if current is hook:cls.__call__=self.originals[cls]
                elif current is not self.originals[cls]:
                    name=cls.__module__+"."+cls.__qualname__
                    if name not in self.restoration_conflicts:self.restoration_conflicts.append(name)

    def collect(self,stop=True):
        with self.lock:
            if stop:self._stop_locked("explicit_stop")
            return dict(status="ACTIVE" if self.active else "STOPPED",protocol=self.protocol,
                classification_only=True,performance_timing=False,reader_kernel_membership_proven=False,
                max_calls=self.max_calls,reserved_calls=self.reserved,completed_calls=self.completed,
                in_flight=self.in_flight,counts_final=not self.in_flight,stop_reason=self.stop_reason,
                reviewed_bytecode_sha256=reviewed_call_digest(),
                roles={role:dict(counter) for role,counter in self.counts.items()},
                selected=[dict(role=item["role"],type=item["type"],paths=item["paths"],
                    wrapper_mode=_scalar(item["mode"]),loaded_bytecode_sha256=item["loaded_bytecode_sha256"])
                    for item in self.targets.values()],
                routes=[json.loads(route)|dict(calls=count) for route,count in self.routes.items()],
                restoration_conflicts=list(self.restoration_conflicts),internal_errors=list(self.internal_errors),
                interpretation="FULL replay classifies the native wrapper branch; PIECEWISE is partial, and individual kernel membership needs device evidence")


def _install(worker,max_calls):
    if type(max_calls) is not int or not 1<=max_calls<=64:
        raise ValueError("max_calls must be an integer between 1 and 64")
    previous=getattr(worker,_WORKER_ATTRIBUTE,None)
    if previous is not None:
        if getattr(previous,"protocol",None)!=_PROTOCOL:
            return dict(status="UNSUPPORTED",classification_only=True,reason="Worker probe attribute belongs to another owner")
        snapshot=previous.collect(stop=False)
        if snapshot["status"]=="ACTIVE" or snapshot["in_flight"]:
            return snapshot|dict(status="REFUSED_ACTIVE")
    selected,unsupported=_selected_wrappers(worker)
    if unsupported:
        return dict(status="UNSUPPORTED",classification_only=True,unsupported=unsupported)
    probe=None
    try:
        probe=_Probe(selected,max_calls)
        # Publish before class mutation; a worker without attribute storage
        # cannot own/stop a temporary hook safely.
        setattr(worker,_WORKER_ATTRIBUTE,probe)
        probe.install()
    except (ValueError,TypeError,AttributeError) as error:
        if probe is not None:
            probe.collect(stop=True)
            if getattr(worker,_WORKER_ATTRIBUTE,None) is probe:
                if previous is None:delattr(worker,_WORKER_ATTRIBUTE)
                else:setattr(worker,_WORKER_ATTRIBUTE,previous)
        return dict(status="UNSUPPORTED",classification_only=True,reason=str(error))
    return probe.collect(stop=False)|dict(status="INSTALLED")


def install_live_aclgraph_probe(worker,max_calls=32):
    """Existing worker-RPC callback; install only on verified loaded objects."""
    with _RPC_LOCK:
        return _install(worker,max_calls)


def collect_live_aclgraph_probe(worker,stop=True):
    """Read counters and optionally restore hooks, without waiting for GPU work."""
    probe=getattr(worker,_WORKER_ATTRIBUTE,None)
    if probe is None or getattr(probe,"protocol",None)!=_PROTOCOL:
        return dict(status="NOT_INSTALLED",classification_only=True,performance_timing=False)
    return probe.collect(stop=stop)


def collect_stop_live_aclgraph_probe(worker):
    return collect_live_aclgraph_probe(worker,stop=True)
