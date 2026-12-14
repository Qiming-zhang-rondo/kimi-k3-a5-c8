#!/usr/bin/env python3
"""Standalone A5 Graph gate for GLM B1 K8192 Q4 H64 D512 TopK2048, FP8 Recent-128.

Use an allocated idle device in the existing Ascend container. No installs,
network requests, service actions or production cache mutation. Each run must
use a new output directory. Failure stops this run and keeps prior records.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback

import numpy as np

import glm_graph as graphs
from glm_cases import hot_stats, make_case, parse_hits
from glm_single_pass import SinglePass
from kv_native_twopass import NativeTwoPassBackend
from kv_window_common import attention_reference, load_case, validate_case
from test_kv_hot_fused_a5 import acceptable, compare, identity

TWOPASS = {
    "native": ("triton_scan", "native"),
    "v42": ("triton_scan", "hot_store_partition"),
    "packed": ("triton_scan_packed", "hot_store_partition"),
    "dual": ("triton_scan_packed", "dual_store_partition"),
}
SINGLE = {"s1": (1, False), "s2": (2, False), "s4": (4, False), "s4db": (4, True)}
MATCH, CONSISTENCY = .01, .001


class GateError(RuntimeError):
    pass


def check(entry, key, output, expected, limit):
    metric = compare(output, expected)
    entry[key] = dict(metric, limit=limit)
    if not acceptable(metric, limit):
        raise GateError(f"{key} failed global or worst-row L2 <= {limit}")


def diagnostic(entry, key, function):
    result = function()
    entry[key] = result
    if not result["passed"]:
        raise GateError(key + " failed")


def shape_guard(data):
    d = validate_case(data)
    if (d["q_nope"].shape != (1,4,64,512) or d["kv"].shape != (1,8192,1,512)
            or d["indices"].shape != (1,4,1,2048) or d["page"] != 128
            or d["k_lengths"].tolist() != [8192] or d["q_lengths"].tolist() != [4]):
        raise ValueError("Expected B1 Q4 H64 D512 K8192 S2048 with page=128")
    return d


def verify_rewrite(torch, owner, graph):
    # A graph may read initialized bytes even if capture omitted a store.
    # Invalidate the private slots, then require all cache bytes to recover.
    b = owner.base
    records = [(owner.cold_cache if owner.window else owner.variant.cache, b.current_slots)]
    if owner.window:
        records.append((owner.hot_cache, owner.hot_slots))
    snapshots = []
    try:
        for cache, slots in records:
            raw = cache.view(torch.uint8).view(-1, cache.shape[-1])
            snapshots.append((raw, raw.clone()))
            raw.index_fill_(0, slots, 165)
        graph.graph.replay()
        torch.npu.synchronize()
        graph.validate()
        for raw, saved in snapshots:
            if not torch.equal(raw, saved):
                raise GateError("Graph did not restore all current cache bytes or changed an unrelated slot")
        return {"passed": True, "caches": len(records)}
    finally:
        for raw, saved in snapshots:
            raw.copy_(saved)


def idle_device(info, physical_id):
    """Check the allocated physical card before importing the NPU runtime."""
    lines = info.splitlines()
    for i, line in enumerate(lines[:-1]):
        fields = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(fields) > 2 and fields[0] == str(physical_id):
            fields = [" ".join(fields[:2]), *fields[2:]]
        if not fields or not re.fullmatch(rf"{physical_id}\s+Ascend\s*950DT", fields[0], re.I):
            continue
        usage = [x.strip() for x in lines[i+1].strip().strip("|").split("|")]
        if len(fields) < 2 or fields[1] != "OK" or len(usage) < 4:
            break
        memory = re.fullmatch(r"(\d+)\s*/\s*(\d+)", usage[-1])
        if not memory or not usage[-3].rstrip("%").isdigit():
            break
        used, capacity = map(int, memory.groups())
        occupied = any(re.match(rf"^\s*\|\s*{physical_id}\s*\|\s*\d+\s*\|", row)
                       for row in lines)
        if occupied or int(usage[-3].rstrip("%")) or used > 2048 or capacity - used < 8192:
            raise GateError(f"Physical NPU {physical_id} is busy or lacks headroom, no work launched")
        return dict(physical_id=physical_id, hbm_used_mb=used, hbm_capacity_mb=capacity)
    raise GateError("Cannot confirm an idle 950DT from npu-smi info. Check physical ID and table format.")


def record_case(data, backend, args, record, save):
    """Keep graph objects alive through all paired measurements for this input."""
    t = backend.base.torch
    record.update(status="STARTED", input_sha256=identity(data), hot=hot_stats(data),
                  source_kind=data["source_kind"], selection_source=data["selection_source"],
                  rope_dim=data["q_rope"].shape[-1], scale=data["scale"],
                  environment=backend.environment, variants={})
    save()
    baseline = backend.prepare("baseline", 0)
    cold, hot = baseline.decoded_kv(), backend.baseline_decoded("c8")
    fp = attention_reference(data)
    w0_ref = attention_reference(data, kv_c4=cold)
    mixed_ref = attention_reference(data, kv_c4=cold, hot_kv=hot, window=128)
    # Independent FP64 controls use the actual NPU-quantized bytes.
    for kind, ref in (("bf16", fp), ("c8", attention_reference(data, kv_c4=hot))):
        check(record, kind + "_native", backend.host(backend.baseline(kind)), ref, MATCH)
    saved_graphs, eager, split_ok = {}, {}, set()
    settings = dict(iterations=args.iterations, repeats=args.repeats)
    for name in ("w0", "native", *args.variants):
        item = record["variants"][name] = dict(status="CHECKING")
        save()
        try:
            if name == "w0":
                owner = runner = baseline
                read, pipeline = runner.call, lambda obj=runner: obj.run(write=True)
            elif name in TWOPASS:
                part, writer = TWOPASS[name]
                kwargs = dict(index_capacity="bounded", partition=part, merge="triton")
                if part not in split_ok:
                    ctrl = backend.prepare("baseline", 128, mode="split_c4", **kwargs)
                    diagnostic(item, "split_partition", ctrl.partition_diagnostics)
                    diagnostic(item, "split_counts", ctrl.zero_query_diagnostics)
                    split_out = backend.host(ctrl.run(write=True, dynamic=True))
                    check(item, "split_vs_w0", split_out, eager["w0"], MATCH)
                    check(item, "split_vs_decoded", split_out, w0_ref, MATCH)
                    split_ok.add(part)
                owner = runner = backend.prepare("baseline", 128, mode="mixed", writer=writer, **kwargs)
                if name == "v42" and data["q_rope"].shape[-1] == 0:
                    runner._hot_prepare.rope_bytes = backend.base.current_kv.view(t.uint8)
                diagnostic(item, "partition", runner.partition_diagnostics)
                diagnostic(item, "subset_counts", runner.zero_query_diagnostics)
                diagnostic(item, "writer", runner.writer_diagnostics)
                read, pipeline = runner.call, lambda obj=runner: obj.run(write=True, dynamic=True)
            else:
                splits, mb = SINGLE[name]
                # The private owner's native readers and partition are never
                # invoked in this path. Only its dual writer is reused.
                owner = backend.prepare("baseline", 128, mode="mixed", index_capacity="bounded",
                                        merge="torch", partition="argsort_int", writer="fused_store")
                runner = SinglePass(owner, splits=splits, multibuffer=mb)
                diagnostic(item, "writer", owner.writer_diagnostics)
                cold_only = backend.host(runner.read(hot=False))
                check(item, "cold_only_vs_w0", cold_only, eager["w0"], MATCH)
                check(item, "cold_only_vs_decoded", cold_only, w0_ref, MATCH)
                read, pipeline = runner.read, runner.pipeline
            item["implementation"] = runner.metadata
            ref = w0_ref if name == "w0" else mixed_ref
            prepared = backend.host(read())
            check(item, "read_vs_decoded", prepared, ref, MATCH)
            output = backend.host(pipeline())
            check(item, "pipeline_vs_decoded", output, ref, MATCH)
            check(item, "pipeline_vs_read", output, prepared, CONSISTENCY)
            if name in TWOPASS:
                dynamic = backend.host(runner.run(write=False, dynamic=True))
                check(item, "dynamic_vs_read", dynamic, prepared, CONSISTENCY)
            if name not in ("w0", "native"):
                # Same readers and merge for all store variants. A single
                # traversal has different P rounding and accumulation order.
                check(item, "vs_native_mixed", output, eager["native"],
                      CONSISTENCY if name in TWOPASS else MATCH)
            item["vs_bf16_math"] = compare(output, fp)
            pair = {}
            for scope, call in (("read", read), ("pipeline", pipeline)):
                g = graphs.capture(t, call, call(), warmup=args.warmup)
                pair[scope] = g
                item[scope+"_replay"] = g.checks
                check(item, scope+"_graph_vs_decoded", backend.host(g.output), ref, MATCH)
                check(item, scope+"_graph_vs_initial", backend.host(g.output),
                      prepared if scope == "read" else output, CONSISTENCY)
            item["cache_rewrite"] = verify_rewrite(t, owner, pair["pipeline"])
            if identity(data) != record["input_sha256"]:
                raise GateError("Host input changed")
            device_indices = backend.base.indices.detach().cpu().numpy()
            if not np.array_equal(device_indices, data["indices"][0]):
                raise GateError("NPU TopK changed")
            item["status"] = "VALIDATED"
            eager[name], saved_graphs[name] = output, pair
            save()
            if args.timing == "graph":
                timings = {}
                if name == "w0":
                    timings["w0"] = {k: graphs.standalone(t, g, **settings) for k,g in pair.items()}
                else:
                    targets = ["w0"] if name == "native" else ["w0", "native"]
                    if name == "packed" and "v42" in saved_graphs:
                        targets.append("v42")
                    if name == "dual" and "packed" in saved_graphs:
                        targets.append("packed")
                    if name in ("s2", "s4") and "s1" in saved_graphs:
                        targets.append("s1")
                    if name == "s4db" and "s4" in saved_graphs:
                        targets.append("s4")
                    for base in targets:
                        timings["vs_"+base] = {k: graphs.paired(t, saved_graphs[base][k], g, **settings)
                                               for k, g in pair.items()}
                if args.stages:
                    stages = {}
                    for label, call in runner.component_calls().items():
                        g = graphs.capture(t, call, call(), warmup=args.warmup)
                        stages[label] = graphs.standalone(t, g, **settings)
                    timings["standalone_stages_do_not_sum"] = stages
                # Publish only complete measurements after the final checks.
                item.update(timing=timings, status="MEASURED")
            print(name, item["status"], "L2 vs BF16 math", item["vs_bf16_math"]["relative_l2"], flush=True)
            save()
        except Exception as exc:
            item.pop("timing", None)
            item.update(status="REJECTED", error=str(exc))
            record.update(status="STOPPED", stopped_at=name)
            save()
            raise
    record["status"] = "MEASURED" if args.timing == "graph" else "VALIDATED"
    save()


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", required=True, help="explicit allocated idle logical device, e.g. npu:0")
    p.add_argument("--physical-id", type=int, help="physical npu-smi ID when the container remaps devices")
    p.add_argument("--timing", choices=("none", "graph"), default="none")
    p.add_argument("--variants", default="v42,packed,dual",
                   help="w0 and native always run, then v42,packed,dual,s1,s2,s4,s4db or controls")
    p.add_argument("--input", type=Path)
    p.add_argument("--rope-dim", type=int, choices=(0,64))
    p.add_argument("--hits", type=parse_hits)
    p.add_argument("--seed", type=int)
    p.add_argument("--stages", action="store_true")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=10)
    a = p.parse_args(argv)
    if not re.fullmatch(r"npu:[0-9]+", a.device):
        p.error("Specify an allocated NPU explicitly")
    if a.input and any(x is not None for x in (a.rope_dim,a.hits,a.seed)):
        p.error("Do not change captured inputs")
    if a.output.exists() or a.output.is_symlink():
        p.error("Use a new output directory")
    a.variants = [] if a.variants == "controls" else a.variants.split(",")
    if len(set(a.variants)) != len(a.variants) or not set(a.variants) <= (set(TWOPASS)-{"native"}) | set(SINGLE):
        p.error("Unknown or repeated variant")
    if min(a.warmup,a.iterations) < 1 or a.repeats < 2 or a.repeats % 2:
        p.error("Require positive warmup/iterations and even repeats >= 2 for balanced AB/BA")
    if a.seed is not None and a.seed < 0:
        p.error("seed must be non-negative")
    return a


def summaries(report):
    lines = ["R\tmean_hits\tname\tstatus\tL2_BF16\tpipeline_p50_us\tpipeline_p95_us\tpaired_W0_ratio\twins_vs_W0\tpaired_native_ratio"]
    for case in report["cases"]:
        for name,item in case.get("variants", {}).items():
            timing = item.get("timing", {}) if item["status"] == "MEASURED" else {}
            stats = timing.get("vs_w0", timing.get("w0", {})).get("pipeline", {})
            other = timing.get("vs_native", {}).get("pipeline", {})
            line = [case["rope_dim"], case["hot"]["recent_selected_mean"], name, item["status"],
                    item.get("vs_bf16_math", {}).get("relative_l2"), stats.get("candidate_p50_us", stats.get("p50_us")),
                    stats.get("candidate_p95_us", stats.get("p95_us")), stats.get("median_paired_ratio"),
                    stats.get("wins"), other.get("median_paired_ratio")]
            lines.append("\t".join("-" if x is None else str(x) for x in line))
    return "\n".join(lines)+"\n"


def main(argv=None):
    args = parse(argv)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name in ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "ASCEND_CACHE_PATH"):
        cache = root/name.lower()
        cache.mkdir()
        os.environ[name] = str(cache)
    src = Path(__file__).resolve().parent
    report = dict(version="glm-fp8-recent128-v5", status="STARTED", device=args.device,
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.glob("*.py"))},
                  limits=dict(matching=MATCH, consistency=CONSISTENCY), cases=[])
    def save():
        tmp = root/"results.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False, default=str)+"\n", encoding="utf-8")
        tmp.replace(root/"results.json")
        (root/"summary.tsv").write_text(summaries(report), encoding="utf-8")
    try:
        if args.input:
            items = [shape_guard(load_case(args.input))]
        else:
            items = (shape_guard(make_case(args.rope_dim if args.rope_dim is not None else 64, h,
                                           args.seed if args.seed is not None else 20261120))
                     for h in (args.hits or ["legacy"]))
        physical = args.physical_id if args.physical_id is not None else int(args.device.split(":")[1])
        info = subprocess.check_output(["npu-smi", "info"], text=True, timeout=20)
        report["preflight"] = idle_device(info, physical)
        import torch
        import torch_npu
        import triton
        report.update(torch=torch.__version__, torch_npu=torch_npu.__version__, triton=getattr(triton,"__version__","unreported"))
        with torch.inference_mode():
            for data in items:
                entry = {}
                report["cases"].append(entry)
                backend = NativeTwoPassBackend(data, device=args.device)
                record_case(data, backend, args, entry, save)
                del backend
        report["status"] = "MEASURED" if args.timing == "graph" else "VALIDATED"
        return 0
    except Exception:
        report.update(status="FAILED", error=traceback.format_exc())
        print(report["error"], file=sys.stderr)
        return 1
    finally:
        save()
        print(summaries(report), end="", flush=True)


if __name__ == "__main__":
    sys.exit(main())
