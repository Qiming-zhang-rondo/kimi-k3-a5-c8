"""Mock control-flow tests, with a deterministic clock and no device timing."""

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
from glm_graph import capture, paired, standalone


class Tensor:
    def __init__(self, data):
        self.data = np.asarray(data)
        self.dtype, self.shape = self.data.dtype, self.data.shape
        self.device = SimpleNamespace(type="npu", index=0)

    def numel(self):
        return self.data.size

    def is_complex(self):
        return self.dtype.kind == "c"

    def is_floating_point(self):
        return self.dtype.kind == "f"

    def clone(self):
        return Tensor(self.data.copy())

    def detach(self):
        return self

    def cpu(self):
        return self

    def double(self):
        return Tensor(self.data.astype(np.float64))

    def numpy(self):
        return self.data


class MockNPU:
    def __init__(self):
        self.clock_us = 0
        self.recording = self.active = None
        self.measured = []

    def current_device(self):
        return 0

    def synchronize(self):
        assert self.recording is None, "synchronization inside a timed region"

    def NPUGraph(self):
        return SimpleNamespace(replays=0)

    @contextmanager
    def graph(self, graph):
        self.active = graph
        try:
            yield
        finally:
            self.active = None

    def Event(self, *, enable_timing):
        assert enable_timing
        event = SimpleNamespace()

        def record():
            event.time = self.clock_us
            if self.recording is None:
                self.recording = []
            else:
                self.measured.append(self.recording)
                self.recording = None

        event.record = record
        event.elapsed_time = lambda end: (end.time - event.time) / 1000
        return event


def mock_call(torch, output, value, name="A", cost=lambda i: 1):
    """value(i) is the result on replay i, with 0 for eager calls."""
    npu = torch.npu

    def call():
        assert npu.recording is None, "timed an eager call"
        call.count += 1
        output.data[...] = value(0)
        graph = npu.active
        if graph is not None:
            def replay():
                graph.replays += 1
                output.data[...] = value(graph.replays)
                if npu.recording is not None:
                    npu.recording.append(name)
                    npu.clock_us += cost(len(npu.measured) // 2)
            graph.replay = replay
        return output

    call.count = 0
    return call


class GraphChecks(unittest.TestCase):
    def setUp(self):
        self.torch = SimpleNamespace(npu=MockNPU(), Tensor=Tensor, inference_mode=nullcontext)

    def test_capture_freezes_reference_before_warmup_and_checks_all_replays(self):
        shared = Tensor([[10.0], [10.0]])
        call = mock_call(self.torch, shared, lambda i: 99.0)
        with self.assertRaisesRegex(RuntimeError, "L2"):
            capture(self.torch, call, shared)
        for bad in range(1, 5):
            call = mock_call(self.torch, shared, lambda i: np.nan if i == bad else 10.0)
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "Nonfinite"):
                capture(self.torch, call, Tensor([[10.0], [10.0]]))
        self.assertFalse(self.torch.npu.measured)

    def test_worst_row_fails_when_global_is_small(self):
        ref = Tensor([[1e5], [1.0]])
        call = mock_call(self.torch, ref.clone(), lambda i: [[1e5], [1.01]])
        with self.assertRaisesRegex(RuntimeError, "worst row="):
            capture(self.torch, call, ref)
        call = mock_call(self.torch, ref.clone(), lambda i: [[1e5], [1.00099]])
        result = capture(self.torch, call, ref)
        self.assertEqual(len(result.checks), 4)
        self.assertAlmostEqual(result.checks[0]["max_row_relative_l2"], .00099)

    def test_integer_validation_is_bit_exact_and_final_timed_result_is_checked(self):
        ref = Tensor(np.array([2**24], dtype=np.int32))
        call = mock_call(self.torch, ref.clone(), lambda i: 2**24 + int(i > 4))
        graph = capture(self.torch, call, ref)
        self.assertTrue(graph.checks[-1]["exact"])
        with self.assertRaisesRegex(RuntimeError, "Integer"):
            standalone(self.torch, graph, iterations=1, repeats=1)

    def test_ab_ba_event_units_wins_ratios_percentiles_and_json(self):
        # Both graphs update the very same output. The last replay of each
        # has to be validated before the other graph overwrites the buffer.
        shared = Tensor([[4.0]])
        first = mock_call(self.torch, shared, lambda i: 4.0, "A", [4, 3, 6].__getitem__)
        second = mock_call(self.torch, shared, lambda i: 9.0, "B", [2, 3, 7].__getitem__)
        a = capture(self.torch, first, shared)
        b = capture(self.torch, second, Tensor([[9.0]]))
        stats = paired(self.torch, a, b, iterations=10, repeats=3)
        self.assertEqual(self.torch.npu.measured, [[name] * 10 for name in "ABBAAB"])
        self.assertEqual(first.count, 21)
        self.assertEqual(second.count, 21)
        self.assertEqual((a.graph.replays, b.graph.replays), (34, 34))
        self.assertEqual(stats["baseline_p50_us"], 4)
        self.assertEqual(stats["candidate_p50_us"], 3)
        self.assertAlmostEqual(stats["candidate_p95_us"], 6.6)
        self.assertEqual(stats["wins"], 1)
        self.assertEqual(stats["ties"], 1)
        self.assertEqual(stats["median_paired_ratio"], 1)
        self.assertEqual(stats["win_rate"], 1/3)
        json.dumps(stats, allow_nan=False)

    def test_stage_timing_and_invalid_events(self):
        raw = Tensor(np.array([0, 255, 128], dtype=np.uint8))
        call = mock_call(self.torch, raw, lambda i: [0, 255, 128], cost=lambda i: 8)
        stage = capture(self.torch, call, raw)
        recording = standalone(self.torch, stage, iterations=7, repeats=3)
        self.assertEqual(recording["samples_us"], [8, 8, 8])
        self.assertTrue(recording["check"]["exact"])
        json.dumps(recording, allow_nan=False)
        for cost in (0, -1, float("nan")):
            bad = mock_call(self.torch, raw, lambda i: [0, 255, 128], cost=lambda i: cost)
            with self.subTest(cost=cost), self.assertRaisesRegex(RuntimeError, "Invalid NPU event"):
                standalone(self.torch, capture(self.torch, bad, raw), iterations=1, repeats=1)

    def test_invalid_capture_and_timing_never_fall_back(self):
        for reference in (Tensor([]), Tensor([complex(1, 2)]), Tensor([np.inf]), None):
            with self.assertRaises((TypeError, ValueError, RuntimeError)):
                capture(self.torch, lambda: None, reference)
        cpu = Tensor([1.0])
        cpu.device.type = "cpu"
        with self.assertRaisesRegex(ValueError, "current NPU"):
            capture(self.torch, lambda: cpu, cpu)
        with self.assertRaises(ValueError):
            paired(self.torch, None, None, repeats=0)
        with self.assertRaises(ValueError):
            standalone(self.torch, None, iterations=0)


if __name__ == "__main__":
    unittest.main()
