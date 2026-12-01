#!/usr/bin/env python3
"""Offline source/config gate for the integrated recent128 prefix candidate.

Reads source text and JSON only, using the standard library. No framework,
Torch, vendor or Triton imports; no package installation or service actions.
The checked AST symbols come from vLLM ced6857 and VA c09d3e2. Matching these
hooks does not establish device correctness or resolved runtime selection.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

PROFILE_FILE=Path(__file__).with_name("prefix_preflight_profile.json")


def canonical_ast(value):
    if isinstance(value,ast.AST):
        return {"type":type(value).__name__,**{name:canonical_ast(child)
            for name,child in ast.iter_fields(value) if not (name=="type_params" and not child)}}
    if isinstance(value,list):return [canonical_ast(child) for child in value]
    if value is None or type(value) in (bool,int,float,str):return value
    return {"constant_type":type(value).__name__,"repr":repr(value)}


def symbol_digest(tree,name):
    node=tree
    for part in name.split("."):
        matches=[child for child in getattr(node,"body",())
            if isinstance(child,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)) and child.name==part]
        if len(matches)!=1:raise ValueError("Missing or ambiguous source symbol: "+name)
        node=matches[0]
    encoded=json.dumps(canonical_ast(node),sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def check_sources(vllm_root,va_root,profile):
    roots={"vllm":Path(vllm_root),"va":Path(va_root)}
    checks=[]
    for entry in profile:
        path=roots[entry["owner"]]/entry["path"]
        item=dict(owner=entry["owner"],path=entry["path"],status="BLOCKED",symbols={})
        try:
            raw=path.read_bytes()
            item["sha256"]=hashlib.sha256(raw).hexdigest()
            tree=ast.parse(raw.decode("utf-8"),filename=str(path))
            for name,expected in entry["symbols"].items():
                actual=symbol_digest(tree,name)
                item["symbols"][name]=dict(passed=actual==expected,ast_sha256=actual)
            if all(symbol["passed"] for symbol in item["symbols"].values()):item["status"]="PASS"
            else:item["reason"]="Hook AST differs from the reviewed pinned contract; review before startup"
        except (OSError,ValueError,UnicodeError,SyntaxError) as error:
            item["reason"]=type(error).__name__+": "+str(error)
        checks.append(item)
    fingerprint=hashlib.sha256(json.dumps([(c["owner"],c["path"],c.get("sha256"))
        for c in checks],separators=(",",":")).encode()).hexdigest()
    return checks,fingerprint


def _object(value,name,*,optional=False):
    if value is None and optional:return {}
    if isinstance(value,str):value=json.loads(value)
    if not isinstance(value,dict):raise ValueError(name+" must be a JSON object")
    return value


def check_config(document,role):
    checks=[]
    def require(name,condition,detail,actual=None):
        checks.append(dict(name=role+"."+name,status="PASS" if condition else "BLOCKED",
            detail=detail,actual=actual))
    try:
        document=_object(document,"engine document")
        options=_object(document.get("engine_options",document),"engine_options")
        additional=_object(options.get("additional_config"),"additional_config")
        recent=_object(additional.get("sfa_recent128"),"additional_config.sfa_recent128")
        allowed={"window","execution","preprocess","max_query_chunk","reader","library_dir",
            "source_root","diagnostics_path","single_pass_kernel","prefix_cache_slots","prefix_copy_backend"}
        require("recent.keys",not(set(recent)-allowed),"Reject unknown runtime settings",sorted(set(recent)-allowed))
        for name,expected in (("window",128),("execution","serving"),("reader","single_pass")):
            actual=recent.get(name)
            require("recent."+name,type(actual) is type(expected) and actual==expected,
                "Retain the integrated serving/V4 path",actual)
        require("recent.single_pass_kernel",recent.get("single_pass_kernel") in ("batched_v4","batched_kv_split4"),
            "Select original batched V4 or the isolated batched split candidate",recent.get("single_pass_kernel"))
        require("recent.preprocess",recent.get("preprocess","preserve")=="preserve",
            "Preserve native framework preprocessing selection",recent.get("preprocess","preserve"))
        backend=recent.get("prefix_copy_backend","torch_reference")
        require("recent.copy_backend",backend in ("triton","torch_reference"),
            "Copy backend must be explicit and supported; never silently fall back after a Triton failure",backend)
        slots=recent.get("prefix_cache_slots",0)
        require("recent.prefix_slots",type(slots) is int and slots>0,"Allocate a bounded paired BF16 cache",slots)
        cache=_object(options.get("cache_config"),"cache_config",optional=True)
        enabled=options.get("enable_prefix_caching",cache.get("enable_prefix_caching"))
        require("apc",enabled is True,"APC must remain enabled in this candidate",enabled)
        require("graph.not_forced_eager",options.get("enforce_eager",False) is False,
            "Do not disable Graph to make the feature pass",options.get("enforce_eager",False))
        compilation=_object(options.get("compilation_config"),"compilation_config",optional=True)
        graph=compilation.get("cudagraph_mode",options.get("cudagraph_mode"))
        require("graph.mode",graph is None or str(graph).upper() not in ("NONE","0","DISABLED"),
            "Explicit Graph mode must not be disabled; absent defaults require resolved worker evidence",graph)
        spec=_object(options.get("speculative_config"),"speculative_config",optional=True)
        count=spec.get("num_speculative_tokens",0)
        if role=="D":
            require("mtp",type(count) is int and count>0 and spec.get("method") in ("mtp","deepseek_mtp"),
                "D must retain the working MTP configuration",dict(method=spec.get("method"),tokens=count))
        transfer=_object(options.get("kv_transfer_config"),"kv_transfer_config")
        require("pd.multi",transfer.get("kv_connector") in ("MultiConnector","AscendMultiConnector"),
            "Keep the reviewed native Multi connector",transfer.get("kv_connector"))
        extra=_object(transfer.get("kv_connector_extra_config"),"kv_connector_extra_config")
        children=extra.get("connectors")
        if not isinstance(children,list) or not all(isinstance(child,dict) for child in children):
            raise ValueError("Explicit native connector children are required")
        names=[child.get("kv_connector") for child in children]
        require("pd.native_and_store",len(names)==2 and names.count("MooncakeConnectorV1")==1
            and names.count("AscendStoreConnector")==1,
            "Preserve one actual Mooncake V1 child and the existing Store sibling/order",names)
        scheduler=_object(options.get("scheduler_config"),"scheduler_config",optional=True)
        pools=options.get("max_num_seqs",scheduler.get("max_num_seqs"))
        tokens=options.get("max_num_batched_tokens",scheduler.get("max_num_batched_tokens"))
        query=recent.get("max_query_chunk",1024)
        require("capacity.resolved",all(type(v) is int and v>0 for v in (pools,tokens,query)),
            "Supply actual working scheduler bounds; aggregate tokens are not per-request query tokens",
            dict(max_num_seqs=pools,max_num_batched_tokens=tokens,max_query_chunk=query))
        require("capacity.query_limit",type(query) is int and 1<=query<=65536,
            "Match the implemented serving static query bound",query)
        profile=dict(prefix_cache_slots=slots,connector_order=names,
            prefix_copy_backend=backend,
            local_bf16_pair_cache=True,external_bf16_store_persistence=False,
            unpaired_c4_hit="joint_miss",graph_resolved_validation="required",mtp_tokens=count)
        if all(type(v) is int and v>0 for v in (pools,tokens,query,slots)):
            capacity=((128+query-1+127)//128)*128
            profile.update(ring_capacity=capacity,ring_bytes_per_local_layer=pools*capacity*1168,
                prefix_bytes_per_local_layer=slots*128*1168)
        return checks,profile
    except (ValueError,TypeError) as error:
        require("input",False,str(error))
        return checks,{}


def build_report(vllm_root,va_root,p_config,d_config,*,profile=None):
    if profile is None:profile=json.loads(PROFILE_FILE.read_text())
    sources,fingerprint=check_sources(vllm_root,va_root,profile)
    p_checks,p_profile=check_config(p_config,"P")
    d_checks,d_profile=check_config(d_config,"D")
    checks=p_checks+d_checks
    passed=all(item["status"]=="PASS" for item in sources+checks)
    return dict(status="STATIC_PASS" if passed else "BLOCKED",
        reviewed_profile="vllm-ced6857+va-c09d3e2-prefix-hooks-v1",source_fingerprint=fingerprint,
        source_checks=sources,config_checks=checks,profiles=dict(P=p_profile,D=d_profile),
        scope="Source text and explicit config only; no imports, runtime selection or device validation",
        service_actions=False,device_actions=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root",type=Path,required=True,help="Source parent containing vllm/")
    parser.add_argument("--va-root",type=Path,required=True,help="Source parent containing vllm_ascend/")
    parser.add_argument("--p-config",type=Path,required=True)
    parser.add_argument("--d-config",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        report=build_report(args.vllm_root,args.va_root,json.loads(args.p_config.read_text()),
            json.loads(args.d_config.read_text()))
        with args.output.open("x",encoding="utf-8") as handle:
            handle.write(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    except (OSError,ValueError,TypeError) as error:
        print(json.dumps(dict(status="BLOCKED",reason=type(error).__name__+": "+str(error),service_actions=False)))
        return 1
    blocked=[item.get("name",item.get("path")) for item in report["source_checks"]+report["config_checks"]
             if item["status"]!="PASS"]
    print(json.dumps(dict(status=report["status"],reviewed_profile=report["reviewed_profile"],
        source_fingerprint=report["source_fingerprint"],source_files=len(report["source_checks"]),
        blocked=blocked,profiles=report["profiles"],output=str(args.output)),ensure_ascii=False))
    return 0 if report["status"]=="STATIC_PASS" else 1


if __name__=="__main__":raise SystemExit(main())
