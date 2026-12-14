"""Accuracy-gated, single-invocation NPU Graph measurements for GLM.

Each event sample is the mean time of a batch of replays. Percentiles
describe the variation between batches, not single-token tail latency.
There is deliberately no eager or CPU timing fallback.
"""

from dataclasses import dataclass
import math
from statistics import median

import numpy as np


REPLAY_L2_LIMIT = 1e-3


def _count(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _require_device(torch, tensor):
    if not isinstance(tensor, torch.Tensor) or not tensor.numel():
        raise ValueError("Graph measurement requires a nonempty tensor output")
    device = tensor.device
    if device.type not in ("npu", "privateuseone") or device.index != torch.npu.current_device():
        raise ValueError(f"Expected a tensor on the current NPU, got {device}")
    if tensor.is_complex():
        raise TypeError("Complex-valued graph outputs are unsupported")


def _host(tensor):
    # Conversion and all reductions stay outside events. FP64 is supported
    # on the host even when the NPU cannot accumulate validation in FP64.
    value = tensor.detach().cpu()
    if value.is_floating_point():
        # In particular, NumPy may not have native BF16 support.
        return value.double().numpy()
    return value.numpy()


@dataclass(eq=False)
class _Captured:
    graph: object
    output: object
    call: object  # keep the owner of graph inputs and scratch buffers alive
    warmup: int
    reference: np.ndarray
    checks: list

    def validate(self):
        actual = _host(self.output)
        expected = self.reference
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise RuntimeError("Graph replay output layout changed")
        if not np.issubdtype(expected.dtype, np.floating):
            if not np.array_equal(actual, expected):
                raise RuntimeError("Integer graph output differs from the eager reference")
            return {"exact": True, "elements": int(actual.size)}
        if not np.isfinite(actual).all():
            raise RuntimeError("Nonfinite graph output")
        rows = expected.shape[0] if expected.ndim else 1
        squared_error = np.square(actual - expected).reshape(rows, -1).sum(axis=1)
        squared_norm = np.square(expected).reshape(rows, -1).sum(axis=1)
        # An identically zero reference row requires an exact zero replay.
        if np.any((squared_norm == 0) & (squared_error != 0)):
            raise RuntimeError("Nonzero graph replay for a zero reference row")
        ratios = np.divide(squared_error, squared_norm, out=np.zeros_like(squared_norm),
                           where=squared_norm != 0)
        total = squared_norm.sum()
        global_l2 = math.sqrt(float(squared_error.sum() / total)) if total else 0.0
        worst_l2 = math.sqrt(float(ratios.max()))
        if not (global_l2 <= REPLAY_L2_LIMIT and worst_l2 <= REPLAY_L2_LIMIT):
            raise RuntimeError(f"Graph replay failed relative L2 limit {REPLAY_L2_LIMIT}, "
                               f"global={global_l2}, worst row={worst_l2}")
        return {"relative_l2": global_l2, "max_row_relative_l2": worst_l2, "finite": True}


def capture(torch, call, reference, *, warmup=20):
    """Freeze the eager reference before warmup can overwrite a shared buffer."""
    _count(warmup, "warmup", 0)
    _require_device(torch, reference)
    with torch.inference_mode():
        snapshot = reference.detach().clone()
        torch.npu.synchronize()
        expected = _host(snapshot)
        if not np.isfinite(expected).all():
            raise RuntimeError("Nonfinite eager reference")
        for _ in range(warmup):
            call()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = call()
        _require_device(torch, output)
        if output.dtype != snapshot.dtype or output.shape != snapshot.shape:
            raise RuntimeError("Graph/eager dtype or shape mismatch")
        result = _Captured(graph, output, call, warmup, expected, [])
        for _ in range(4):
            graph.replay()
            torch.npu.synchronize()
            result.checks.append(result.validate())
        return result


def _sample(torch, captured, iterations):
    _require_device(torch, captured.output)
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    replay = captured.graph.replay
    torch.npu.synchronize()
    start.record()
    for _ in range(iterations):
        replay()
    end.record()
    torch.npu.synchronize()
    elapsed_us = float(start.elapsed_time(end)) * 1000.0 / iterations
    if not math.isfinite(elapsed_us) or elapsed_us <= 0:
        raise RuntimeError(f"Invalid NPU event time {elapsed_us} us")
    return elapsed_us


def _scope(iterations, repeats):
    _count(iterations, "iterations")
    _count(repeats, "repeats")
    return dict(mode="npu_graph_replay", clock="npu_event", iterations=iterations,
                repeats=repeats, calls_per_graph=1,
                sample_unit="us per replay averaged within each timed round")


def _p95(samples):
    return float(np.percentile(samples, 95))


def paired(torch, baseline, candidate, *, iterations=100, repeats=10):
    """Alternate AB and BA on pre-captured graphs. A ratio below one wins."""
    report = _scope(iterations, repeats)
    graphs = {"baseline": baseline, "candidate": candidate}
    rounds = []
    with torch.inference_mode():
        for i in range(repeats):
            order = ["candidate", "baseline"] if i % 2 else ["baseline", "candidate"]
            pair = dict(round=i, order=order)
            for name in order:
                captured = graphs[name]
                pair[name + "_us"] = _sample(torch, captured, iterations)
                if i == repeats - 1:
                    # A and B can own views of the same physical output.
                    # Check the final timed replay before another graph runs.
                    report[name + "_check"] = captured.validate()
            pair["ratio"] = pair["candidate_us"] / pair["baseline_us"]
            rounds.append(pair)
    ratios = [pair["ratio"] for pair in rounds]
    wins = sum(ratio < 1 for ratio in ratios)
    report.update(rounds=rounds, paired_ratios=ratios, median_paired_ratio=median(ratios),
                  wins=wins, ties=sum(ratio == 1 for ratio in ratios), win_rate=wins / repeats)
    for name, captured in graphs.items():
        samples = [pair[name + "_us"] for pair in rounds]
        report[name + "_samples_us"] = samples
        report[name + "_p50_us"] = median(samples)
        report[name + "_p95_us"] = _p95(samples)
        report[name + "_warmup"] = captured.warmup
    return report


def standalone(torch, graph, *, iterations=100, repeats=10):
    """Time a stage on its own, with the same event scope as paired runs."""
    report = _scope(iterations, repeats)
    with torch.inference_mode():
        samples = [_sample(torch, graph, iterations) for _ in range(repeats)]
        report.update(check=graph.validate(), warmup=graph.warmup, samples_us=samples,
                      p50_us=median(samples), p95_us=_p95(samples))
    return report
