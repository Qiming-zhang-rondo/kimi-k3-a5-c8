"""Read-only callback for the project's existing real-worker collective RPC.

No Torch/vendor imports, device operations, host synchronization or hooks.
Captured graph buckets are configuration evidence, NOT recent replay evidence.
A fresh standalone interpreter cannot inspect a running HTTP server's workers.
"""
from collections import Counter
from dataclasses import is_dataclass, fields
import dis
import hashlib
from inspect import getattr_static
import os
from pathlib import Path
import sys
from types import FunctionType


_MX_FILES = {
    "ascend_vllm": "ascend_vllm/__init__.py",
    "ascend_vllm.patch.platform": "ascend_vllm/patch/platform/__init__.py",
    "ascend_vllm.patch.worker": "ascend_vllm/patch/worker/__init__.py",
    "ascend_vllm.patch.worker.patch_sfa_v1_mxfp4": "ascend_vllm/patch/worker/patch_sfa_v1_mxfp4.py",
    "sfa_recent128": "sfa_recent128/__init__.py",
    "sfa_recent128.config_bridge": "sfa_recent128/config_bridge.py",
    "sfa_recent128.hooks": "sfa_recent128/hooks.py",
    "sfa_recent128.serving_runner": "sfa_recent128/serving_runner.py",
    "sfa_recent128.serving_runtime": "sfa_recent128/serving_runtime.py",
}


def _namespace(name):
    # Do not trigger module __getattr__ or import a missing plugin from the RPC.
    try:
        return object.__getattribute__(sys.modules.get(name), "__dict__")
    except AttributeError:
        return {}


def _origin(value):
    if type(value) is str and os.path.isabs(value):
        try:
            return str(Path(value).resolve())
        except (OSError, RuntimeError, ValueError):
            pass
    return None


def _owned_by(fn, module):
    # functools.wraps can disguise the wrapper's __module__ and __name__.
    return type(fn) is FunctionType and fn.__globals__ is _namespace(module)


def _tap_loaded():
    name = "ascend_vllm.patch.worker.patch_sfa_v1_mxfp4"
    fn = _namespace(name).get("_mxfp4_custom_kv_rmsnorm_rope")
    if not _owned_by(fn, name) or "sfa_recent128.hooks" not in fn.__code__.co_names:
        return False
    # Inspect the loaded helper, never the file on disk. A mere import does
    # not count as the tap call inserted by install_overlay.patch_source.
    loads = []
    for op in dis.get_instructions(fn):
        if op.argval == "npu_dynamic_mx_quant":
            return False
        if op.opname.startswith("LOAD_FAST"):
            # Some CPython versions combine two local loads.
            loads.extend(op.argval if isinstance(op.argval, tuple) else (op.argval,))
        elif op.opname in ("PUSH_NULL", "PRECALL"):
            continue
        elif op.opname in ("CALL", "CALL_FUNCTION") and op.arg == 3 and loads == [
                "capture_native_kv", "impl", "k_nope", "k_rope"]:
            return True
        else:
            loads.clear()
    return False


def _mxllm_hooks(runner):
    requested = os.environ.get("SFA_RECENT128_EXPECT_MX_ROOT")
    root = _origin(requested)
    paths = {name: _origin(_namespace(name).get("__file__")) for name in _MX_FILES}
    valid_root = bool(root and Path(root).parent != Path(root))
    wrong = [name for name, rel in _MX_FILES.items()
             if not valid_root or paths[name] != str(Path(root) / rel)]
    factory = _namespace("vllm_ascend.ascend_config").get("init_ascend_config")
    bridge = (_owned_by(factory, "sfa_recent128.config_bridge")
              and getattr_static(factory, "_sfa_recent128_config_bridge", None) is True)
    impl = _namespace("vllm_ascend.attention.sfa_v1").get("AscendSFAImpl")
    sfa = getattr_static(impl, "_recent128_installed", None) is True
    read = getattr_static(impl, "_execute_sparse_flash_attention_process", None)
    cls = type(runner)
    marker = getattr_static(cls, "_recent128_serving_runner", None) is True
    # A subclass may inherit the marker while replacing the actual methods.
    methods = {name: _owned_by(getattr_static(runner, name, None), "sfa_recent128.serving_runner")
               for name in ("execute_model", "_build_attention_metadata")}
    tap = _tap_loaded()
    reader = _owned_by(read, "sfa_recent128.hooks")
    verified = not wrong and bridge and tap and sfa and reader and marker and all(methods.values())
    status = ("UNKNOWN_EXPECTED_ROOT" if not requested else "INVALID_EXPECTED_ROOT" if not valid_root
              else "VERIFIED" if verified else "MISMATCH")
    return dict(status=status, verified=verified, expected_root=root, loaded_paths=paths,
                paths_match=not wrong, mismatched_modules=wrong, config_bridge=bridge, raw_kv_tap=tap,
                ascend_sfa_installed=sfa, reader_hook=reader, runner_hook=marker, runner_methods=methods,
                runner_class=cls.__module__+"."+cls.__qualname__ if runner is not None else None,
                recent_replay_proven=False)


def _scalar(value):
    if value is None or type(value) in (str,int,float,bool):return value
    name=getattr(value,"name",None)
    return name if type(name) is str else type(value).__module__+"."+type(value).__qualname__


def _bucket(key):
    if is_dataclass(key):
        return {field.name:_scalar(getattr(key,field.name)) for field in fields(key)}
    if type(key) in (str,int,float,bool):return key
    return {"type":type(key).__module__+"."+type(key).__qualname__}


def _wrapper(value):
    if value is None:return {"status":"ABSENT"}
    result={"type":type(value).__module__+"."+type(value).__qualname__,
            "runtime_mode":_scalar(getattr(value,"runtime_mode",None)),
            "recent_replay_proven":False}
    for attribute,proof in (("concrete_aclgraph_entries","aclgraph"),("entries","capture")):
        entries=getattr(value,attribute,None)
        if type(entries) is not dict:continue
        result[attribute]=[{"bucket":_bucket(key),"captured":getattr(entry,proof,None) is not None}
                           for key,entry in entries.items()]
    return result


def collect_live_decode_state(worker):
    """Pass to the already-supported worker RPC; never create a new engine."""
    runner=getattr(worker,"model_runner",None)
    hooks=_mxllm_hooks(runner)
    if runner is None:
        return {"status":"UNKNOWN_NO_MODEL_RUNNER","recent_replay_proven":False,"mxllm_hooks":hooks}
    vc=getattr(runner,"vllm_config",None)
    drafter=getattr(runner,"drafter",None)
    result=dict(status="LIVE_METADATA_ONLY",recent_replay_proven=False,mxllm_hooks=hooks,
        target=_wrapper(getattr(runner,"model",None)),
        draft_runnable=_wrapper(getattr(drafter,"_runnable",None)),
        draft_model=_wrapper(getattr(drafter,"model",None)),
        observability_cudagraph_metrics=_scalar(getattr(getattr(vc,"observability_config",None),"cudagraph_metrics",None)),
        configured_cudagraph_mode=_scalar(getattr(getattr(vc,"compilation_config",None),"cudagraph_mode",None)),
        configured_speculative_tokens=_scalar(getattr(getattr(vc,"speculative_config",None),"num_speculative_tokens",None)),
        draft_type=type(drafter).__module__+"."+type(drafter).__qualname__ if drafter is not None else None,
        draft_use_cuda_graph=_scalar(getattr(drafter,"use_cuda_graph",None)),
        glm_draft_graph_supported=_scalar(getattr(drafter,"_glm_draft_graph_supported",None)),
        configured_draft_enforce_eager=_scalar(getattr(getattr(vc,"speculative_config",None),"enforce_eager",None)),
        states=[],errors=[])
    module=sys.modules.get("sfa_recent128.serving_runtime")
    if module is None:
        result["overlay_module_status"]="NOT_LOADED"
        return result
    result["overlay_module_status"]="LOADED"
    source=getattr(module,"__file__",None)
    if type(source) is str:
        result["module_path"]=source
        try:result["disk_source_sha256"]=hashlib.sha256(Path(source).read_bytes()).hexdigest()
        except OSError as error:result["errors"].append(type(error).__name__)
    result["disk_hash_proves_loaded_code_identity"]=False
    states=getattr(module,"_STATES",None)
    if type(states) is not dict:
        result["errors"].append("Loaded overlay has no reviewed _STATES registry")
        return result
    seen=set()
    for state in states.values():
        owner=getattr(state,"pool_owner",state)
        if id(owner) in seen:continue
        seen.add(id(owner))
        runtimes=getattr(owner,"runtime_layers",())
        producers=Counter();controllers=[];libraries={};geometries=Counter()
        direct_libraries={}
        prepared_buckets=Counter();python_calls=Counter();prepared_paths=Counter()
        for runtime in runtimes:
            producers[_scalar(getattr(runtime,"producer_kind",None))]+=1
            controller=getattr(runtime,"native_controller",None)
            # Reviewed configuration() only summarizes host plans and CP sizes.
            describe=getattr(controller,"configuration",None)
            if callable(describe):
                detail=describe()
                if detail not in controllers:controllers.append(detail)
            reader=getattr(runtime,"reader",None)
            impl=getattr(runtime,"impl",None)
            heads=getattr(impl,"local_num_heads",None)
            if type(heads) is int and heads>0:
                selected=getattr(getattr(runtime,"config",None),"single_pass_kernel",None)
                geometries[(heads,(heads+63)//64,selected)]+=1
                prepared=getattr(reader,"prepared",None)
                if type(prepared) is dict:
                    for key,scratch in prepared.items():
                        if type(key) is tuple and len(key)==8 and all(type(x) is int for x in key[2:]):
                            tokens,requests,pages,columns,pools,capacity=key[2:]
                            derived=min(16,tokens) if selected=="batched_v4" else None
                            prepared_buckets[(selected,heads,tokens,requests,pages,columns,pools,capacity,derived)]+=1
                            if type(scratch) is dict:
                                for plan in scratch.get("plan_configurations",()):
                                    if type(plan) is dict:
                                        record=tuple(plan.get(name) for name in ("selected_path","kernel_entry","reduction_entry","split_count","aic_count"))
                                        if all(value is None or type(value) in (str,int,bool) for value in record):
                                            prepared_paths[(tokens,requests,*record)]+=1
                last=getattr(reader,"last_call_metadata",None)
                if type(last) is dict:
                    fields=(heads, *(last.get(name) for name in (
                        "kernel","tokens","requests","head_groups","split_count","aic_count",
                        "kernel_entry","direct_query_requested","direct_query","direct_query_fallback_reason")))
                    if all(value is None or type(value) in (str,int,bool) for value in fields):
                        python_calls[fields]+=1
            identity=getattr(getattr(reader,"bridge",None),"_serving_build_identity",None)
            if type(identity) is dict:
                digest=identity.get("library_sha256")
                if type(digest) is str:libraries[digest]=identity.get("library")
            direct_identity=getattr(getattr(reader,"direct_bridge",None),"_serving_build_identity",None)
            if type(direct_identity) is dict:
                digest=direct_identity.get("library_sha256")
                caps=direct_identity.get("configuration")
                if type(digest) is str and type(caps) is dict:
                    direct_libraries[digest]=dict(library_sha256=digest,
                        va_b_reader_version=_scalar(caps.get("va_b_reader_version")),
                        kernel_entry=_scalar(caps.get("kernel_entry")),
                        large_t_kernel_entry=_scalar(caps.get("large_t_kernel_entry")))
        item=dict(layers=len(runtimes),producer_kinds=dict(producers),
            request_pool_size=getattr(owner,"request_pool_size",None),
            max_tokens=getattr(owner,"max_tokens",None),
            max_query_per_request=getattr(owner,"max_query_per_request",None),
            ring_capacity=getattr(owner,"capacity",None),
            prefix_cache_slots=getattr(owner,"prefix_cache_slots",0),
            reader_geometries=[dict(local_heads=h,head_groups=g,kernel=k,layers=n,
                padded_heads=g*64) for (h,g,k),n in geometries.items()],
            prepared_buckets_not_replay_evidence=[dict(kernel=k,local_heads=h,tokens=t,requests=b,
                cold_pages=p,table_columns=c,pools=pool,ring_capacity=cap,derived_old_aic=a,
                layers_with_bucket=n) for (k,h,t,b,p,c,pool,cap,a),n in prepared_buckets.items()],
            prepared_entry_proofs_not_replay_evidence=[dict(tokens=t,requests=b,selected_path=p,
                kernel_entry=e,reduction_entry=r,split_count=s,aic_count=a,prepared_groups=n)
                for (t,b,p,e,r,s,a),n in prepared_paths.items()],
            python_last_calls_not_replay_evidence=[
                dict(local_heads=h,kernel=k,tokens=t,requests=b,head_groups=g,split_count=s,aic_count=a,
                     kernel_entry=entry,direct_query_requested=requested,direct_query=direct,
                     direct_query_fallback_reason=reason,layers_with_snapshot=n)
                for (h,k,t,b,g,s,a,entry,requested,direct,reason),n in python_calls.items()],
            route_table_uploads=getattr(owner,"request_table_uploads",None),
            route_table_reuses=getattr(owner,"request_table_reuses",None),
            routing_lanes=[dict(uploads=getattr(lane,"request_table_uploads",None),
                reuses=getattr(lane,"request_table_reuses",None),
                capture_cache_disabled=getattr(lane,"_request_table_capture_seen",None))
                for lane in getattr(owner,"_routing_lanes",{}).values()],
            native_controllers=controllers,libraries=libraries,
            direct_reader_libraries=list(direct_libraries.values()),
            python_read_counts_prove_replay=False)
        describe_routes=getattr(owner,"route_configuration",None)
        if callable(describe_routes):
            item["route_builder_not_replay_evidence"]=describe_routes()
        for summary,lane in zip(item["routing_lanes"],getattr(owner,"_routing_lanes",{}).values()):
            describe_routes=getattr(lane,"route_configuration",None)
            if callable(describe_routes):
                summary["route_builder_not_replay_evidence"]=describe_routes()
        prefix=getattr(owner,"prefix_worker",None)
        if prefix is not None and callable(getattr(prefix,"diagnostics",None)):
            item["prefix"]=prefix.diagnostics()
        result["states"].append(item)
    return result
