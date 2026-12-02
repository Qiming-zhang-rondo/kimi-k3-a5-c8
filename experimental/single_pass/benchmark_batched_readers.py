"""Full reader A/B after mathematical controls; no service operations."""
from statistics import median
from time import perf_counter
from types import SimpleNamespace


def benchmark_pair(torch,config,impl,candidate,buffers,ring,reference,*,graph):
    from sfa_recent128.serving_reader import ServingReader
    from run_batched_smoke import metric
    old_config=SimpleNamespace(**vars(config));old_config.single_pass_kernel="batched_v4"
    baseline=ServingReader(old_config,impl,direct_query=False)
    device=buffers["query"].device
    t=buffers["query"].shape[0];b,columns=buffers["table"].shape
    def prepare(reader):
        return reader.prepare(device=device,cold_pages=buffers["cold"].shape[0],token_capacity=t,
            request_capacity=b,ring_binding=ring,table_columns=columns)
    def call(reader):
        return reader.read(buffers["query"][:,:,:512],buffers["query"][:,:,512:],buffers["cold"],
            buffers["indices"],buffers["table"],buffers["qcum"],buffers["kvlen"],ring,
            buffers["banks"],buffers["epochs"])
    actions={};prepared={}
    with torch.inference_mode():
        for name,reader in (("baseline",baseline),("candidate",candidate)):
            prepared[name]=prepare(reader)
            output=call(reader);torch.npu.synchronize(device)
            check=metric(output.float().cpu().numpy(),reference)
            if not check["passed"] or any(bool(f.cpu().any()) for f in reader.fault_buffers()):
                raise RuntimeError(name+" failed matching-reference/fault control before timing")
            if graph:
                stream=torch.npu.Stream();stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    prepare(reader);call(reader)
                    captured=torch.npu.NPUGraph()
                    with torch.npu.graph(captured,stream=stream):call(reader)
                torch.npu.current_stream().wait_stream(stream)
                actions[name]=captured.replay
            else:
                actions[name]=lambda r=reader:call(r)
        for action in actions.values():
            for _ in range(20):action()
        torch.npu.synchronize(device)
        def measure(action):
            start,end=torch.npu.Event(enable_timing=True),torch.npu.Event(enable_timing=True)
            wall=perf_counter();start.record()
            for _ in range(100):action()
            end.record();end.synchronize()
            return dict(event_us=start.elapsed_time(end)*1000/100,
                        wall_us=(perf_counter()-wall)*1e6/100)
        rounds=[]
        for index in range(10):
            order=("baseline","candidate") if index%2==0 else ("candidate","baseline")
            measured={name:measure(actions[name]) for name in order}
            rounds.append(dict(round=index,order=list(order),**measured,
                event_us_ratio=measured["candidate"]["event_us"]/measured["baseline"]["event_us"]))
        for name,reader in (("baseline",baseline),("candidate",candidate)):
            if any(bool(f.cpu().any()) for f in reader.fault_buffers()):
                raise RuntimeError(name+" latched reader faults during timing")
    ratios=[r["event_us_ratio"] for r in rounds]
    return dict(scope="full_64_group_reader_including_pack_masks_zero_and_attention_not_service",
        timing="graph_one_call_per_replay" if graph else "eager",warmup=20,iterations=100,
        prepared=prepared,rounds=rounds,median_paired_ratio=median(ratios),
        ratio_min=min(ratios),ratio_max=max(ratios),
        baseline_median_us=median(r["baseline"]["event_us"] for r in rounds),
        candidate_median_us=median(r["candidate"]["event_us"] for r in rounds),
        latency_is_not_tpot=True)
