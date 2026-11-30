#!/usr/bin/env python3
"""Explicit A5 compile/copy/tag check for the isolated prefix capture candidate.

Run only in the matching NPU container, for example:
  python framework_integration/check_prefix_capture_device.py --run-npu --device npu:0

No service, package, C4 cache or attention configuration is changed. This is
not an attention benchmark and does not establish a performance improvement.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-npu",action="store_true",help="Explicitly authorize this isolated NPU check")
    parser.add_argument("--device",default="npu:0")
    parser.add_argument("--layers",type=int,default=2)
    parser.add_argument("--capacity",type=int,default=256)
    parser.add_argument("--slots",type=int,default=2)
    parser.add_argument("--block-rows",type=int,default=16)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if not args.run_npu:
        parser.error("Pass --run-npu only in the matching isolated NPU environment")
    if args.output is not None and args.output.exists():
        parser.error("Use a new output file; existing evidence is never overwritten")
    if args.layers<1 or args.capacity<128 or args.capacity%128 or args.slots<2 or not args.device.startswith("npu:"):
        parser.error("Require layers>=1, capacity>=128 divisible by128, slots>=2 and an explicit npu device")
    import torch
    import torch_npu  # noqa: F401 - register the actual NPU backend.
    from sfa_recent128.prefix_capture import PreparedPrefixCapture, POINTER_COLUMNS

    torch.npu.set_device(args.device)
    device=torch.device(args.device)
    generator=torch.Generator(device="cpu").manual_seed(20261130)
    def payload(shape):
        # Include every sort of BF16 bit pattern, including NaNs. Checking the
        # int16 view proves payload preservation without floating comparisons.
        return torch.randint(-32768,32768,shape,dtype=torch.int16,
            generator=generator).view(torch.bfloat16).to(device)
    def source():
        return SimpleNamespace(latent=payload((2,args.capacity,512)),
            rope=payload((2,args.capacity,64)),
            position_tags=torch.full((2,args.capacity),-1,dtype=torch.int64,device=device),
            epoch_tags=torch.full((2,args.capacity),-1,dtype=torch.int64,device=device))
    def destination():
        return SimpleNamespace(latent=torch.zeros((args.slots,128,512),dtype=torch.bfloat16,device=device),
            rope=torch.zeros((args.slots,128,64),dtype=torch.bfloat16,device=device),
            position_tags=torch.full((args.slots,128),-7,dtype=torch.int64,device=device),
            epoch_tags=torch.full((args.slots,128),-7,dtype=torch.int64,device=device))
    sources={"layer"+str(i):source() for i in range(args.layers)}
    destinations={key:destination() for key in sources}
    capture=PreparedPrefixCapture(sources,destinations,slots=args.slots,block_rows=args.block_rows,
        check_is_capture=getattr(torch.npu,"is_current_stream_capturing",None))
    report=dict(version="recent128-prefix-capture-device-v1",args=vars(args)|{"output":str(args.output)},
        pointer_columns=POINTER_COLUMNS,grid=capture.grid,cases=[],status="RUNNING",
        scope="isolated capture/restore and production PrefixWorker control; service/performance unvalidated")
    cases=(
        ("one",0,1,7,0,1,None),
        ("partial_wrapped",0,1,9,args.capacity-13,127,None),
        ("full_wrapped",0,0,11,args.capacity-13,128,None),
        ("bad_position",0,0,13,args.capacity-7,128,"position_tags"),
        ("valid_reuse_after_bad_position",0,1,15,args.capacity*2-7,128,None),
        ("bad_epoch_other_slot",1,1,17,args.capacity-1,127,"epoch_tags"),
        ("valid_reuse_after_bad_epoch",1,0,19,args.capacity*3-1,128,None),
    )
    try:
        for name,slot,bank,epoch,start,count,defect in cases:
            positions=torch.arange(start,start+count,dtype=torch.int64,device=device)
            physical=positions.remainder(args.capacity)
            for layer in sources.values():
                layer.position_tags[bank].index_copy_(0,physical,positions)
                layer.epoch_tags[bank].index_fill_(0,physical,epoch)
            if defect is not None:
                bad=getattr(sources[capture.layer_keys[-1]],defect)
                bad[bank].index_fill_(0,physical[:1],-999)
            proof=capture.capture(slot=slot,source_bank=bank,source_epoch=epoch,start=start,count=count)
            # Explicit checker boundary only. Production must use its queued
            # D2H/event receipt contract instead of synchronizing the device.
            torch.npu.synchronize(device)
            word=int(capture.faults[slot].cpu().item())
            copies=[]
            for key in capture.layer_keys:
                for field in ("latent","rope","position_tags","epoch_tags"):
                    actual=getattr(destinations[key],field)[slot,:count]
                    expected=getattr(sources[key],field)[bank].index_select(0,physical)
                    if field in ("latent","rope"):
                        actual,expected=actual.view(torch.int16),expected.view(torch.int16)
                    copies.append(torch.equal(actual.cpu(),expected.cpu()))
            expected_word=proof.expected_fault_word|int(defect is not None)
            passed=all(copies) and word==expected_word
            report["cases"].append(dict(name=name,launch=asdict(proof),fault_word=word,
                expected_fault_word=expected_word,payload_and_real_tags_exact=all(copies),passed=passed))
            if not passed:
                raise RuntimeError("Copy/tag control failed: "+name)
            # The inverse path must preserve the same real tags and raw bits,
            # mapping only a matching source epoch to the destination lease.
            destination_bank, destination_epoch = 1-bank, epoch+1000
            restore=capture.restore(slot=slot,destination_bank=destination_bank,
                destination_epoch=destination_epoch,start=start,count=count,source_epoch=epoch)
            torch.npu.synchronize(device)
            restored=[]
            for key in capture.layer_keys:
                for field in ("latent","rope","position_tags","epoch_tags"):
                    actual=getattr(sources[key],field)[destination_bank].index_select(0,physical)
                    expected=getattr(destinations[key],field)[slot,:count]
                    if field=="epoch_tags":
                        expected=torch.where(expected==epoch,destination_epoch,-1)
                    if field in ("latent","rope"):
                        actual,expected=actual.view(torch.int16),expected.view(torch.int16)
                    restored.append(torch.equal(actual.cpu(),expected.cpu()))
            report["cases"][-1]["restore"]=asdict(restore)
            report["cases"][-1]["restore_exact"]=all(restored)
            if not all(restored):
                raise RuntimeError("Restore payload/tag control failed: "+name)
        report["worker_control"]=_worker_control(torch,device,args,payload)
        report["status"]="PASS"
    except Exception as error:
        report["status"]="FAIL"
        report["error"]=type(error).__name__+": "+str(error)
        raise
    finally:
        encoded=json.dumps(report,indent=2,default=str)
        print(encoded)
        if args.output is not None:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(encoded+"\n")


def _worker_control(torch,device,args,payload):
    """Exercise the actual selected backend and event/receipt ownership path."""
    from sfa_recent128.serving_state import ServingState
    from sfa_recent128.prefix_catalog import Capture,Restore,PrefixKey
    from sfa_recent128.prefix_worker import PrefixWorker
    state=ServingState(request_pool_size=2,max_tokens=args.capacity,
        max_query_per_request=args.capacity-127,device=device,prefix_cache_slots=args.slots)
    state.prefix_copy_backend="triton"
    for i in range(args.layers):state.register_layer("layer"+str(i))
    source=state.acquire_request("capture-source")
    end=args.capacity+128
    frontier=end+min(64,args.capacity-128)
    positions=torch.arange(frontier-args.capacity,frontier,dtype=torch.int64,device=device)
    physical=positions.remainder(state.capacity)
    for ring in state.layers.values():
        ring.latent.copy_(payload(tuple(ring.latent.shape)))
        ring.rope.copy_(payload(tuple(ring.rope.shape)))
        ring.position_tags[source.bank].index_copy_(0,physical,positions)
        ring.epoch_tags[source.bank].index_fill_(0,physical,source.epoch)
    state.commit_request("capture-source",end=frontier)
    worker=PrefixWorker(state,args.slots,"device-check-worker")
    key=PrefixKey("isolated-device-control",b"known-test-prefix",end)
    capture=Capture("capture-source",key,0,1,frontier)
    worker.begin_step((capture,));worker.capture_after_producers()
    torch.npu.synchronize(device)
    receipt=worker.poll()
    if receipt.readykeys!=(capture,) or receipt.failures:
        raise RuntimeError("Production PrefixWorker did not validate its complete snapshot")
    # Poison/recycle the source bank AFTER the capture event. A restore must
    # read the independent snapshot and rebind its old epoch to the new lease.
    old_epoch=source.epoch
    state.release_request("capture-source")
    for ring in state.layers.values():
        ring.latent.fill_(0);ring.rope.fill_(0)
        ring.position_tags.fill_(-1);ring.epoch_tags.fill_(-1)
    restore=Restore("restored-request",key,0,1,reservation=1)
    worker.begin_step((restore,))
    barrier=worker.restore_barrier(restore)
    if barrier is None:raise RuntimeError("Restore lacks its actual device event")
    torch.npu.synchronize(device)
    receipt=worker.poll()
    if receipt.restoredkeys!=(restore,) or receipt.failures:
        raise RuntimeError("Production PrefixWorker did not acknowledge actual restore completion")
    lease=state.requests["restored-request"]
    positions=torch.arange(end-128,end,dtype=torch.int64,device=device)
    physical=positions.remainder(state.capacity)
    checks=[]
    for key,ring in state.layers.items():
        snapshot=state.prefix_layers[key]
        for field in ("latent","rope"):
            actual=getattr(ring,field)[lease.bank].index_select(0,physical).view(torch.int16)
            expected=getattr(snapshot,field)[0].view(torch.int16)
            checks.append(torch.equal(actual.cpu(),expected.cpu()))
        checks.append(torch.equal(ring.position_tags[lease.bank].index_select(0,physical).cpu(),positions.cpu()))
        checks.append(bool(torch.all(ring.epoch_tags[lease.bank].index_select(0,physical)==lease.epoch).cpu().item()))
    if not all(checks) or lease.epoch<=old_epoch or not lease.tail_ready:
        raise RuntimeError("Production restore changed payload/tags or reused the old bank epoch")
    return dict(passed=True,source_bank_recycled=True,payload_and_tags_exact=True,
                diagnostics=worker.diagnostics())


if __name__=="__main__":main()
