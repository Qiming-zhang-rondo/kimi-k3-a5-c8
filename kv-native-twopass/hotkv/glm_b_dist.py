"""Explicit, single-host HCCL controls for the GLM BF16 hot-ring benchmark.

Importing this module and parsing torchrun metadata never initializes a device.
The caller checks the assigned card and sets the local NPU before creating Team.
"""
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median

from glm_device import GateError


def _ids(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", value):
        raise GateError(f"{name} requires an explicit comma-separated card mapping")
    ids = tuple(map(int, value.split(",")))
    if len(ids) != len(set(ids)):
        raise GateError(f"Duplicate device in {name}")
    return ids


def _assignment(args):
    keys = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
    if any(not re.fullmatch(r"[0-9]+", os.environ.get(key, "")) for key in keys):
        raise GateError("Expected torchrun rank metadata for a single-host TP run")
    rank, local, world, local_world = (int(os.environ[key]) for key in keys)
    if (world not in (2, 4) or world != local_world or rank != local or rank >= world
            or os.environ.get("GROUP_RANK", "0") != "0"):
        raise GateError("Expected one host, TP=2 or 4 and RANK == LOCAL_RANK")
    ids = _ids(getattr(args, "tp_physical_ids", None), "--tp-physical-ids")
    if len(ids) != world:
        raise GateError("Supply exactly one assigned physical ID per local rank")
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if visible is None and ids != tuple(range(world)):
        raise GateError("Explicit ASCEND_RT_VISIBLE_DEVICES required for remapped cards")
    if visible is not None and _ids(visible, "ASCEND_RT_VISIBLE_DEVICES") != ids:
        raise GateError("Assigned physical IDs disagree with ASCEND_RT_VISIBLE_DEVICES")
    return rank, world, ids


def prepare(args):
    """Bind output and preflight to this worker before importing torch."""
    rank, _, ids = _assignment(args)
    args.device = f"npu:{rank}"
    args.physical_id = ids[rank]
    args.output = Path(args.output) / f"rank{rank}"
    return args


class Team:
    def __init__(self, t, args):
        self.t, self.dist, self.device = t, t.distributed, args.device
        self.rank, self.world, self.physical_ids = _assignment(args)
        if (self.device != f"npu:{self.rank}" or args.physical_id != self.physical_ids[self.rank]
                or t.npu.current_device() != self.rank):
            raise GateError("Current NPU differs from the preflight assignment")
        if self.dist.is_initialized():
            raise GateError("Run in a dedicated torchrun job without an existing process group")
        self.dist.init_process_group(backend="hccl", init_method="env://",
                                     rank=self.rank, world_size=self.world,
                                     timeout=timedelta(seconds=120))
        self.group = self.dist.group.WORLD

    def close(self):
        if self.group is not None:
            self.dist.destroy_process_group(self.group)
            self.group = None

    def _gather(self, values, dtype):
        # This small control collective never runs under a timing event or
        # graph capture. Allocate ordinary mutable buffers for HCCL workers.
        if self.group is None:
            raise GateError("HCCL group already closed")
        with self.t.inference_mode(False):
            local = self.t.tensor(values, dtype=dtype, device=self.device)
            result = [self.t.empty_like(local) for _ in range(self.world)]
            self.dist.all_gather(result, local, group=self.group)
            return [x.cpu().tolist() for x in result]

    def check_case(self, input_sha256, settings_dict):
        """Fail all ranks before capturing divergent collectives or shapes."""
        payload = json.dumps([input_sha256, settings_dict, self.physical_ids],
                             sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(payload.encode("utf-8")).digest()
        by_rank = self._gather(list(digest), self.t.int32)
        if any(peer != list(digest) for peer in by_rank):
            raise GateError("Input, TP assignment or benchmark settings differ across ranks")
        return digest.hex()

    def paired(self, graphs_module, baseline, candidate, iterations=100, repeats=10):
        """Aggregate the slowest rank separately for each leg of each AB/BA pair."""
        report = graphs_module._scope(iterations, repeats)
        if repeats % 2:
            raise ValueError("Balanced HCCL AB/BA requires an even repeat count")
        graphs = {"baseline": baseline, "candidate": candidate}
        rounds = []
        with self.t.inference_mode():
            for i in range(repeats):
                order = ["candidate", "baseline"] if i % 2 else ["baseline", "candidate"]
                pair = dict(round=i, order=order)
                for name in order:
                    captured = graphs[name]
                    self.dist.barrier(group=self.group)
                    failure = None
                    try:
                        elapsed = graphs_module._sample(self.t, captured, iterations)
                        if i == repeats - 1:
                            # Validate before the other graph reuses the output.
                            report[name + "_check"] = captured.validate()
                    except Exception as exc:
                        failure = exc
                        elapsed = math.nan
                    # Invalid event times and rejected replays must fail peers
                    # too. Never publish timings from a partial TP run.
                    gathered = self._gather([elapsed, float(failure is None)], self.t.float32)
                    if not all(ok == 1 and math.isfinite(us) and us > 0 for us, ok in gathered):
                        raise GateError(f"{name} timed replay failed on at least one rank") from failure
                    samples = [us for us, _ in gathered]
                    pair[name + "_rank_us"] = samples
                    pair[name + "_us"] = max(samples)
                pair["ratio"] = pair["candidate_us"] / pair["baseline_us"]
                rounds.append(pair)
        ratios = [pair["ratio"] for pair in rounds]
        wins = sum(x < 1 for x in ratios)
        report.update(world_size=self.world, aggregation="max_per_leg_across_ranks",
                      rounds=rounds, paired_ratios=ratios, median_paired_ratio=median(ratios),
                      wins=wins, ties=sum(x == 1 for x in ratios), win_rate=wins / repeats)
        for name, captured in graphs.items():
            samples = [pair[name + "_us"] for pair in rounds]
            report[name + "_samples_us"] = samples
            report[name + "_p50_us"] = median(samples)
            report[name + "_p95_us"] = graphs_module._p95(samples)
            report[name + "_warmup"] = captured.warmup
        return report
