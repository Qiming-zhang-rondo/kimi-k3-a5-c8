"""Host orchestration gates; the real S4 zero-row contract still needs NPU tests."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.serving_reader import ServingReader, ServingExecutionLane


class Tensor:
    def __init__(self, data, dtype, device="npu:0"):
        self.data, self.dtype, self.device = data, dtype, device

    @property
    def shape(self):
        return self.data.shape

    def __getitem__(self, key):
        return Tensor(self.data[key], self.dtype, self.device)

    def copy_(self, other):
        self.data[...] = other.data
        return self

    def view(self, *shape):
        return Tensor(self.data.reshape(*shape), self.dtype, self.device)

    def is_contiguous(self):
        return self.data.flags.c_contiguous


class HostTorch:
    bfloat16, int8, int32, int64, bool = "bf16", "i8", "i32", "i64", "bool"

    def __init__(self):
        self.masks = 0

    @staticmethod
    def is_inference_mode_enabled():
        return True

    def where(self, valid, left, right, *, out):
        self.masks += 1
        out.data[...] = np.where(valid.data, left.data, right.data)


class Plan:
    """Independent stand-in for the device's overwrite-all, zero-invalid output."""
    def __init__(self, tokens):
        self.output = Tensor(np.full((tokens,64,512), np.nan, np.float32), "bf16")
        self.indices = None

    def run(self, query, cold, indices, *args):
        self.indices = indices
        valid = args[-1].data
        self.output.data[...] = query.data[:,:,:512] + query.data[:,:,512:513]
        self.output.data[~valid] = 0
        return self.output

    def faults(self):
        return None


class ServingReaderDirectIOTests(unittest.TestCase):
    def fixture(self, *, tokens=4, heads=64, keys=8192, kernel="batched_kv_split4", strided=False):
        torch = HostTorch()
        def tensor(shape, dtype, fill=0):
            return Tensor(np.full(shape, fill, np.float32 if dtype=="bf16" else
                                  np.bool_ if dtype=="bool" else np.int64), dtype)
        reader = ServingReader.__new__(ServingReader)
        reader._execution_lane = ServingExecutionLane()
        reader.config = NS(single_pass_kernel=kernel)
        reader.heads = heads
        query, rope = tensor((tokens,heads,512),"bf16",3), tensor((tokens,heads,64),"bf16",2)
        cold = tensor((keys//128,128,1,400),"i8")
        data = np.arange(tokens*4096,dtype=np.int32).reshape(tokens,1,4096)
        indices = Tensor(data[:,:,::2] if strided else data[:,:,:2048].copy(),"i32")
        table, qcum, kvlen = tensor((1,keys//128),"i32"),tensor((1,),"i32",tokens),tensor((1,),"i32",keys)
        banks, epochs = tensor((1,),"i32"),tensor((1,),"i64",1)
        valid = tensor((tokens,),"bool",True)
        valid.data[-1] = False
        ring = NS(recent_latent=tensor((1,256,512),"bf16"),recent_rope=tensor((1,256,64),"bf16"),
      …4666 tokens truncated…ags=tags,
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
CASE_NAMES = {f"b{batch}_q{queries}":(batch,queries) for batch,queries in SPLIT_CASES}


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
        slot = int(data["positions"][0])%256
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
    parser.add_argument("--kernel",choices=("batched_v4","batched_kv_split4"),default="batched_v4")
    parser.add_argument("--heads",type=int,default=64,help="Actual rank-local reader heads, never infer from TP size")
    parser.add_argument("--keys",type=int,default=4096)
    parser.add_argument("--topk-prefix",type=int,default=2048,help="Real valid prefix: include257 and0 to test empty split states")
    parser.add_argument("--poison-invalid-topk",action="store_true",
                        help="Give inactive rows positive in-range IDs to verify device query_valid handling")
    parser.add_argument("--benchmark",action="store_true",help="After controls, pair full reader vs old batched_v4")
    parser.add_argument("--case",action="append",choices=tuple(CASE_NAMES),
                        help="Repeat for a subset; omit to run B1Q1/B1Q4/B8Q4")
    args = parser.parse_args(argv)
    try:
        cases = SPLIT_CASES if args.case is None and args.kernel == "batched_kv_split4" else selected_cases(args.case)
        if args.heads <= 0: raise ValueError("Positive actual local head count required")
        if args.keys < 2048 or args.keys % 128: raise ValueError("keys must be page-aligned and>=2048")
        if args.topk_prefix < 0 or args.topk_prefix > 2048: raise ValueError("topk-prefix must be in[0,2048]")
    except ValueError as error:
        parser.error(str(error))
    if args.output.exists():parser.error("Use a fresh isolated output directory")
    args.output.mkdir(parents=True)
    report = dict(status="STARTED",scope="isolated_batched_reader_not_prolog_or_service",
        native_quantizer_tested=False,prolog_validated=False,latency="NOT_MEASURED",
        graph_requested=args.graph,kernel=args.kernel,heads=args.heads,keys=args.keys,topk_prefix=args.topk_prefix,
        poison_invalid_topk=args.poison_invalid_topk,benchmark_requested=args.benchmark,selected_shapes=[dict(batch=b,queries=q) for b,q in cases],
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
            data,reference,scale = make_data(batch,queries,0,heads=args.heads,keys=args.keys,topk_prefix=args.topk_prefix)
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
            def call():
                return reader.read(buffers["query"][:,:,:512],buffers["query"][:,:,512:],buffers["cold"],
                    buffers["indices"],buffers["table"],buffers["qcum"],buffers["kvlen"],ring,
                    buffers["banks"],buffers["epochs"])
            def host(value):return value.detach().float().cpu().numpy()
            def check(name,expected):
                torch.npu.synchronize()
                result = metric(host(output),expected)
                result["faults_zero"] = all(not bool(v.cpu().any()) for v in reader.fault_buffers())
                result["passed"] &= result["faults_zero"]
                report["cases"][name] = result
                persist()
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
                        updated,expected,_ = make_data(batch,queries,phase,heads=args.heads,keys=args.keys,topk_prefix=args.topk_prefix)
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
