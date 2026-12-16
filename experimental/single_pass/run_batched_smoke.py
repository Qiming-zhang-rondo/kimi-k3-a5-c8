#!/usr/bin/env python3
"""Isolated A5 correctness gate for batched serving; no private Prolog needed.

Uses exact, synthetically encoded E2M1/E8M0 packed400 inputs, an independent
FP64 mathematical mixed-KV reference, and mutation of fixed-address graph
inputs. It does not test the native quantizer or claim serving/TPOT readiness.
"""
import argparse
import enum
import hashlib
import json
import numbers
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/"framework_integration"))
sys.path.insert(0, str(HERE))


def _qualified_type(value):
    return type(value).__module__ + "." + type(value).__qualname__


def _host_scalar(value):
    """Never repr/item/cpu an unexpected tensor returned by a probe."""
    if value is None or type(value) in (str, bool, int):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, enum.Enum) and type(value.value) in (str, bool, int):
        return value.value
    return None


def query_input_diagnostics(reader, query, rope):
    """Compact host-descriptor evidence, outside capture and timed replay.

    Logical contiguity is recorded independently of the NPU physical format.
    This diagnostic does not decide eligibility or change/materialize inputs.
    """
    probe = getattr(reader, "_direct_format_probe", None)
    result = dict(scope="host_metadata_only_no_device_value_reads",
                  snapshot_is_not_recent_graph_replay_proof=True,
                  inputs_materialized_by_diagnostic=False, tensors={})
    for name, tensor in (("query", query), ("rope", rope)):
        item = dict(tensor_type=_qualified_type(tensor))
        for field, getter in (("shape", lambda: tuple(tensor.shape)),
                              ("strides", lambda: tuple(tensor.stride())),
                              ("storage_offset", lambda: tensor.storage_offset()),
                              ("logical_contiguous", lambda: tensor.is_contiguous())):
            try:
                value = getter()
                item[field] = ([_host_scalar(part) for part in value] if type(value) is tuple
                               else _host_scalar(value))
            except Exception as error:
                item[field + "_error_type"] = _qualified_type(error)
        for field in ("dtype", "device"):
            value = getattr(tensor, field, None)
            label = _host_scalar(value)
            # torch.dtype/device stringify descriptor metadata, not tensor data.
            if label is None and _qualified_type(value) in ("torch.dtype", "torch.device"):
                label = str(value)
            item[field] = label if label is not None else _qualified_type(value)
        try:
            address = tensor.data_ptr()
            if isinstance(address, numbers.Integral):
                item["data_ptr_positive"] = address > 0
                item["data_ptr_alignment_mod32"] = int(address % 32)
        except Exception as error:
            item["data_ptr_error_type"] = _qualified_type(error)
        physical = dict(probe_available=callable(probe))
        if callable(probe):
            module = getattr(probe, "__module__", None)
            qualname = getattr(probe, "__qualname__", getattr(probe, "__name__", None))
            if type(module) is str and type(qualname) is str:
                physical["probe_name"] = module + "." + qualname
            try:
                value = probe(tensor)
                physical.update(status="RETURNED", returned_type=_qualified_type(value),
                                raw_host_scalar=_host_scalar(value))
            except Exception as error:
                arguments = getattr(error, "args", ())
                message = arguments[0][:400] if arguments and type(arguments[0]) is str else None
                physical.update(status="ERROR", error_type=_qualified_type(error),
                                error=message)
        else:
            physical["status"] = "UNAVAILABLE"
        item["physical_format"] = physical
        result["tensors"][name] = item
    return result


def record_reader_entry(report, name, result, reader, query, rope, persist, **requirements):
    """A required-entry failure must retain the case and its raw descriptors."""
    result["reader_entry_not_replay_evidence"] = dict(reader.last_call_metadata)
    result["query_inputs"] = query_input_diagnostics(reader,query,rope)
    result["query_input_storage"] = "fixed_views_into_merged_query_buffer"
    result["entry_validation"] = "PENDING"
    report["cases"][name] = result
    persist()
    try:
        result["reader_entry_not_replay_evidence"] = direct_entry_evidence(
            reader.last_call_metadata,**requirements)
    except RuntimeError:
        result["entry_validation"] = "FAILED"
        result["passed"] = False
        persist()
        raise
    result["entry_validation"] = "PASSED"
    persist()


def direct_entry_evidence(metadata, *, required, tokens, heads, keys, large_t_required=False):
    """Do not let an ABI2 fallback masquerade as a tested NoPack entry."""
    expected = (tokens <= 8 or large_t_required) and heads % 64 == 0 and keys >= 2048
    required_here = (required or large_t_required) and expected
    if required_here and not metadata.get("direct_query",False):
        raise RuntimeError("NoPack entry required for this bucket but packed fallback ran: " +
                           str(metadata.get("direct_query_fallback_reason")))
    if large_t_required and tokens > 8 and (metadata.get("selected_path") != "batched_v4_nopack" or
            metadata.get("reduction_launches") != 0):
        raise RuntimeError("Large-T NoPack must use native S1 without an external reduction")
    return dict(metadata, snapshot_scope="Python launch/capture metadata; not recent replay proof",
                direct_query_required_here=required_here)


def make_data(batch, queries, phase, seed=20261128, keys=4096, compute_reference=True, heads=64,
              topk_prefix=2048, full_contiguous=False):
    import numpy as np
    from host_contract import bf16_round, decode_c4_rows
    rng = np.random.default_rng(seed + 313*batch + queries)
    pages = keys//128
    packed = rng.integers(0,256,(batch,keys,400),dtype=np.uint8)
    packed[:,:,384:] = 124
    rope = bf16_round(rng.normal(0,.08,(batch,keys,64)).astype(np.float32))
    packed[:,:,256:384] = (rope.view(np.uint32)>>16).astype('<u2').view(np.uint8).reshape(batch,keys,128)
    decoded, decoded_rope = decode_c4_rows(packed.reshape(-1,400))
    decoded = decoded.reshape(batch,keys,512)
    decoded_rope = decoded_rope.reshape(batch,keys,64)
    cold = np.empty((batch*pages,128,1,400),np.uint8)
    tables = []
    for req in range(batch):
        mapping = np.roll(rng.permutation(pages),phase).astype(np.int32) + req*pages
        tables.append(mapping)
        for logical,physical in enumerate(mapping):cold[physical,:,0] = packed[req,logical*128:(logical+1)*128]
    tables = np.stack(tables)
    # Preserve every query's recent128 window across a whole prefill chunk.
    t, capacity = batch*queries, max(256, ((queries+127+127)//128)*128)
    banks = np.roll(np.arange(batch,dtype=np.int32)[::-1],phase)
    epochs = np.arange(batch,dtype=np.int64) + 10 + phase*100
    counts = np.full(batch,queries,np.int32)
    if full_contiguous and phase == 0:
        pass  # Exercise all four valid rows and a whole-tile BF16 transfer.
    elif queries>1:counts[-1] -= 1+phase
    elif phase:counts[-1] = 0
    cumulative = np.cumsum(counts,dtype=np.int32)
    valid = np.arange(t) < int(cumulative[-1])
    position = np.full(t,-1,np.int64)
    query = np.zeros((t,heads,576),np.float32)
    ids = np.full((t,1,2048),-1,np.int32)
    hot = np.full((batch,capacity,512),-7.,np.float32)
    hot_rope = np.full((batch,capacity,64),-11.,np.float32)
    tags = np.full((batch,capacity),-1,np.int64)
    epoch_tags = np.full((batch,capacity),-1,np.int64)
    reference = np.zeros((t,heads,512),np.float64)
    start = 0
    scale = 1/(576**.5)
    for req,count in enumerate(counts.tolist()):
        final = keys - 1 - phase*7
        first_q = final-count+1
        first_hot = max(0,first_q-127)
        tokens = np.arange(first_hot,final+1,dtype=np.int64)
        values = bf16_round(rng.normal(.03*(req+1),.4,(len(tokens),512)).astype(np.float32))
        ropes = bf16_round(rng.normal(0,.1,(len(tokens),64)).astype(np.float32))
        bank = int(banks[req])
        hot[bank,tokens%capacity] = values
        hot_rope[bank,tokens%capacity] = ropes
        tags[bank,tokens%capacity] = tokens
        epoch_tags[bank,tokens%capacity] = epochs[req]
        for local in range(count):
            row = start+local
            pos = first_q+local
            position[row] = pos
            query[row] = bf16_round(rng.normal(0,.3,(heads,576)).astype(np.float32))
            cold_ids = rng.choice(pos-127,min(1920,pos-127),replace=False)
            hot_ids = np.arange(pos-127,pos+1)
            selected = np.concatenate((cold_ids,hot_ids)).astype(np.int32)
            if not (full_contiguous and phase == 0):
                rng.shuffle(selected)
            selected = selected[:topk_prefix]
            ids[row,0,:len(selected)] = selected
            if not compute_reference or len(selected) == 0:
                continue
            latent = decoded[req,selected].copy()
            k_rope = decoded_rope[req,selected].copy()
            is_hot = selected>=pos-127
            slot = selected[is_hot]%capacity
            latent[is_hot] = hot[bank,slot]
            k_rope[is_hot] = hot_rope[bank,slot]
            combined = np.concatenate((latent,k_rope),axis=1).astype(np.float64)
            logits = query[row].astype(np.float64)@combined.T*scale
            logits -= logits.max(axis=1,keepdims=True)
            weights = np.exp(logits)
            weights /= weights.sum(axis=1,keepdims=True)
            reference[row] = weights@latent.astype(np.float64)
        start += count
    arrays = dict(query=query,cold=cold,indices=ids,table=tables,qcum=cumulative,
        kvlen=np.full(batch,keys-phase*7,np.int32),hot=hot,hot_rope=hot_rope,tags=tags,
        epoch_tags=epoch_tags,positions=position,banks=banks,epochs=epochs,valid=valid)
    return arrays, reference, scale


def poison_invalid_topk(arrays, *, keys):
    """Copy only TopK and fill inactive rows with legal positive cold IDs.

    Active rows and mathematical references are unchanged. A correct batched
    reader must ignore the entire selected set when query_valid is false,
    including after graph metadata mutates at the same addresses.
    """
    import numpy as np
    if type(keys) is not int or keys < 2048:
        raise ValueError("Invalid-row TopK poison requires keys>=2048")
    result = dict(arrays)
    result["indices"] = arrays["indices"].copy()
    ids = 1 + np.arange(result["indices"].shape[-1],dtype=np.int32) % (keys-1)
    result["indices"][~arrays["valid"],0,:] = ids
    return result


def metric(actual, expected):
    import numpy as np
    actual = np.asarray(actual,np.float64)
    expected = np.asarray(expected,np.float64)
    finite = bool(np.isfinite(actual).all())
    if actual.shape != expected.shape or not finite or not np.isfinite(expected).all():
        return dict(finite=finite, passed=False, reason="shape_or_nonfinite",
                    relative_l2=None, worst_row_relative_l2=None, max_abs=None)
    delta = actual-expected
    relative = float(np.linalg.norm(delta)/max(float(np.linalg.norm(expected)),1e-12))
    rows = delta.reshape(-1,512)
    norms = np.linalg.norm(expected.reshape(-1,512),axis=1)
    errors = np.linalg.norm(rows,axis=1)
    worst = float((errors/np.maximum(norms,1e-12)).max(initial=0))
    return dict(finite=finite, relative_l2=relative, worst_row_relative_l2=worst,
                max_abs=float(np.abs(delta).max(initial=0)), passed=finite and relative<=.01 and worst<=.02)


DEFAULT_CASES = ((1,1),(1,4),(8,4))
SPLIT_CASES = ((1,1),(1,4),(2,1),(2,2),(2,4),(8,4))
PREFILL_CASES = ((1,16),(1,32),(1,128),(1,1024),(8,16),(8,128))
CASE_NAMES = {f"b{batch}_q{queries}":(batch,queries)
              for batch,queries in SPLIT_CASES+PREFILL_CASES+((8,1),)}


def selected_cases(names=None):
    """Default is the full matrix; an explicit subset is reported as a subset."""
    if names is None:
        return DEFAULT_CASES
    if not names or len(set(names)) != len(names) or any(name not in CASE_NAMES for name in names):
        raise ValueError("Select unique supported --case names")
    return tuple(CASE_NAMES[name] for name in names)


def stale_epoch_control(torch, reader, buffers, data, *, call, device, dtypes):
    """Exercise and drain inference-tensor plans within their required mode."""
    import numpy as np
    with torch.inference_mode():
        slot = int(data["positions"][0]) % data["epoch_tags"].shape[1]
        bank = int(data["banks"][0])
        for key,value in data.items():
            buffers[key].copy_(torch.as_tensor(value.view(np.int8) if key=="cold" else value,
                                             device=device,dtype=dtypes[key]))
        buffers["epoch_tags"][bank,slot] = -1
        call();torch.npu.synchronize()
        latched = any(bool(v.cpu().any()) for v in reader.fault_buffers())
        buffers["epoch_tags"][bank,slot] = int(data["epochs"][0])
        call();torch.npu.synchronize()
        retained = any(bool(v.cpu().any()) for v in reader.fault_buffers())
        result = dict(passed=latched and retained,detected=latched,retained_after_repair=retained)
        if result["passed"]:
            reader.reset_faults()
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-dir",type=Path,required=True)
    parser.add_argument("--source-root",type=Path,default=ROOT)
    parser.add_argument("--device",default="npu:0")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--graph",action="store_true")
    parser.add_argument("--full-contiguous", action="store_true",
                        help="Phase 0 has no padding and 128 contiguous hot hits. Phase 1 scatters hits and pads.")
    parser.add_argument("--kernel",choices=("batched_v4","batched_kv_split4"),default="batched_v4")
    parser.add_argument("--heads",type=int,default=64,help="Actual rank-local reader heads, never infer from TP size")
    parser.add_argument("--keys",type=int,default=4096)
    parser.add_argument("--topk-prefix",type=int,default=2048,help="Real valid prefix: include257 and0 to test empty split states")
    parser.add_argument("--poison-invalid-topk",action="store_true",
                        help="Give inactive rows positive in-range IDs to verify device query_valid handling")
    parser.add_argument("--require-direct-query",action="store_true",
                        help="Require actual NoPack use for S2/S4 full-64-head cases; large-T fallback remains explicit")
    parser.add_argument("--require-large-t-direct-query",action="store_true",
                        help="Require the additive native S1 NoPack entry on large-T cases, with no external reduction")
    parser.add_argument("--benchmark",action="store_true",help="After controls, pair full reader vs old batched_v4")
    parser.add_argument("--case",action="append",choices=tuple(CASE_NAMES),
                        help="Repeat for a subset; omit to run B1Q1/B1Q4/B8Q4")
    args = parser.parse_args(argv)
    try:
        cases = SPLIT_CASES if args.case is None and args.kernel == "batched_kv_split4" else selected_cases(args.case)
        if args.heads <= 0: raise ValueError("Positive actual local head count required")
        if args.keys < 2048 or args.keys % 128: raise ValueError("keys must be page-aligned and>=2048")
        if args.topk_prefix < 0 or args.topk_prefix > 2048: raise ValueError("topk-prefix must be in[0,2048]")
        if (args.require_direct_query or args.require_large_t_direct_query) and args.kernel != "batched_kv_split4":
            raise ValueError("require-direct-query needs kernel=batched_kv_split4")
    except ValueError as error:
        parser.error(str(error))
    if args.output.exists():parser.error("Use a fresh isolated output directory")
    args.output.mkdir(parents=True)
    report = dict(status="STARTED",scope="isolated_batched_reader_not_prolog_or_service",
        native_quantizer_tested=False,prolog_validated=False,latency="NOT_MEASURED",
        graph_requested=args.graph,kernel=args.kernel,heads=args.heads,keys=args.keys,topk_prefix=args.topk_prefix,
        full_contiguous=args.full_contiguous,
        poison_invalid_topk=args.poison_invalid_topk,benchmark_requested=args.benchmark,selected_shapes=[dict(batch=b,queries=q) for b,q in cases],
        require_direct_query=args.require_direct_query,
        require_large_t_direct_query=args.require_large_t_direct_query,
        full_matrix_selected=cases==(SPLIT_CASES if args.kernel == "batched_kv_split4" else DEFAULT_CASES),cases={},timings={})
    def persist():
        (args.output/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    persist()
    try:
        import numpy as np
        import torch
        import torch_npu
        from sfa_recent128.serving_reader import ServingReader
        from sfa_recent128.prolog_provider import RingBinding
        torch.npu.set_device(args.device)
        config = SimpleNamespace(window=128,execution="serving",single_pass_kernel=args.kernel,
            source_root=str(args.source_root),library_dir=str(args.library_dir))
        for batch,queries in cases:
            data,reference,scale = make_data(batch,queries,0,heads=args.heads,keys=args.keys,
                                             topk_prefix=args.topk_prefix,full_contiguous=args.full_contiguous)
            if args.poison_invalid_topk:
                data = poison_invalid_topk(data,keys=args.keys)
            impl = SimpleNamespace(kv_lora_rank=512,qk_rope_head_dim=64,num_kv_heads=1,
                                   local_num_heads=args.heads,scale=scale)
            reader = ServingReader(config,impl)
            device = torch.device(args.device)
            dtypes = dict(query=torch.bfloat16,cold=torch.int8,indices=torch.int32,
                table=torch.int32,qcum=torch.int32,kvlen=torch.int32,hot=torch.bfloat16,
                hot_rope=torch.bfloat16,tags=torch.int64,epoch_tags=torch.int64,
                positions=torch.int64,banks=torch.int32,epochs=torch.int64,valid=torch.bool)
            buffers = {k:torch.as_tensor(v.view(np.int8) if k=="cold" else v,
                       device=device,dtype=dtypes[k]).contiguous() for k,v in data.items()}
            t = batch*queries
            token_banks = torch.zeros(t,device=device,dtype=torch.int32)
            token_epochs = torch.zeros(t,device=device,dtype=torch.int64)
            ring = RingBinding(buffers["hot"],buffers["hot_rope"],buffers["tags"],buffers["epoch_tags"],
                token_banks,buffers["positions"],token_epochs,buffers["valid"],queries)
            reader.prepare(device=device,cold_pages=data["cold"].shape[0],
                token_capacity=t,request_capacity=batch,ring_binding=ring,table_columns=data["table"].shape[1])
            # These are views into the SAME fixed merged input storage. Phase
            # updates below and the stale-epoch restore update that storage.
            # Do not insert .contiguous() allocations/copies inside call().
            query_input = buffers["query"][:,:,:512]
            rope_input = buffers["query"][:,:,512:]
            def call():
                return reader.read(query_input,rope_input,buffers["cold"],
                    buffers["indices"],buffers["table"],buffers["qcum"],buffers["kvlen"],ring,
                    buffers["banks"],buffers["epochs"])
            def host(value):return value.detach().float().cpu().numpy()
            def check(name,expected):
                torch.npu.synchronize()
                actual = host(output)
                result = metric(actual,expected)
                result["output_fp32_sha256"] = hashlib.sha256(actual.tobytes()).hexdigest()
                result["faults_zero"] = all(not bool(v.cpu().any()) for v in reader.fault_buffers())
                result["passed"] &= result["faults_zero"]
                # Persist the raw decision and descriptor evidence BEFORE a
                # required-entry assertion can abort this first failing case.
                record_reader_entry(report,name,result,reader,query_input,rope_input,persist,
                    required=args.require_direct_query,tokens=t,heads=args.heads,keys=args.keys,
                    large_t_required=args.require_large_t_direct_query)
                if not result["passed"]:raise RuntimeError(name+" failed independent mathematical control")
            with torch.inference_mode():
                output = call()
                check(f"b{batch}_q{queries}_eager",reference)
                report["bridge"] = reader.configuration()
                timing_reference = reference
                if args.graph:
                    graph = torch.npu.NPUGraph()
                    # Passing this stream explicitly is essential: graph() with
                    # stream=None selects its own internal side stream instead.
                    stream = torch.npu.Stream()
                    stream.wait_stream(torch.npu.current_stream())
                    with torch.npu.stream(stream):
                        # Prepare a separate fixed-address plan for this stream lane.
                        reader.prepare(device=device,cold_pages=data["cold"].shape[0],token_capacity=t,
                            request_capacity=batch,ring_binding=ring,table_columns=data["table"].shape[1])
                        call()
                        with torch.npu.graph(graph,stream=stream):output = call()
                    torch.npu.current_stream().wait_stream(stream)
                    for phase in (0,1):
                        updated,expected,_ = make_data(batch,queries,phase,heads=args.heads,keys=args.keys,
                                                       topk_prefix=args.topk_prefix,full_contiguous=args.full_contiguous)
                        if args.poison_invalid_topk:
                            updated = poison_invalid_topk(updated,keys=args.keys)
                        for key,value in updated.items():
                            array = value.view(np.int8) if key=="cold" else value
                            buffers[key].copy_(torch.as_tensor(array,device=device,dtype=dtypes[key]))
                        output.fill_(float("nan"))
                        graph.replay()
                        check(f"b{batch}_q{queries}_graph_phase{phase}",expected)
                        timing_reference = expected
            if args.benchmark:
                from benchmark_batched_readers import benchmark_pair
                report["timings"][f"b{batch}_q{queries}"] = benchmark_pair(
                    torch,config,impl,reader,buffers,ring,timing_reference,graph=args.graph)
                report["latency"] = "FULL_READER_ABBA_MEASURED_AFTER_CONTROLS"
                persist()
            # These plans may have been allocated by capture warmup under
            # inference_mode. The helper owns that mode for every mutation and
            # its explicit fault drain, even when this caller is outside it.
            if queries>1 and args.topk_prefix == 2048:
                result = stale_epoch_control(torch,reader,buffers,data,call=call,
                                             device=device,dtypes=dtypes)
                report["cases"][f"b{batch}_q{queries}_stale_epoch_latch"] = result
                persist()
                if not result["passed"]:
                    raise RuntimeError("Missing-hot epoch did not latch a fault")
        report["status"] = ("DEVICE_BATCHED_READER_VALIDATED" if report["full_matrix_selected"] else
                            "DEVICE_BATCHED_READER_SELECTED_CASES_VALIDATED")
        persist()
        print(args.output/"results.json")
        return 0
    except Exception as error:
        report.update(status="ERROR",error=str(error),traceback=traceback.format_exc(),stop_after_first_failure=True)
        persist()
        print(args.output/"results.json")
        return 1


if __name__=="__main__":raise SystemExit(main())
