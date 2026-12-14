"""CPU-only gates for the GLM run coordinator. No production environment needed."""
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
from test_native_twopass_harness import NativeHarnessBackend
from test_hot_backend_harness import tiny_case
import glm_a5 as run


def fixture():
    data = tiny_case()
    backend = NativeHarnessBackend(data)
    host = SimpleNamespace(numpy=lambda: data["indices"][0])
    backend.base = SimpleNamespace(torch=None, indices=SimpleNamespace(
        detach=lambda: SimpleNamespace(cpu=lambda: host)))
    return data, backend


class Harness(unittest.TestCase):
    def setUp(self):
        self.data, self.backend = fixture()
        original = self.backend.prepare
        self.backend.base.current_kv = np.zeros((1,512), np.uint8)
        self.backend.base.torch = SimpleNamespace(uint8=np.uint8)
        def prepared(*args, **kwargs):
            obj = original(*args, **kwargs)
            obj._hot_prepare = SimpleNamespace()
            return obj
        self.backend.prepare = prepared
        self.args = SimpleNamespace(variants=["v42", "packed", "dual"], warmup=3,
                                    repeats=2, iterations=10, timing="graph", stages=True)
        self.record = {}
        self.ctx = contextlib.ExitStack()
        self.addCleanup(self.ctx.close)
        self.ctx.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.ctx.enter_context(patch.object(run, "verify_rewrite", return_value=dict(passed=True)))
        self.capture = self.ctx.enter_context(patch.object(run.graphs, "capture",
            side_effect=lambda t, call, ref, warmup: SimpleNamespace(output=call(), checks=[True]*4)))
        self.paired = self.ctx.enter_context(patch.object(run.graphs, "paired",
            return_value=dict(candidate_p50_us=1, candidate_p95_us=2, wins=1, median_paired_ratio=.9)))
        self.one = self.ctx.enter_context(patch.object(run.graphs, "standalone", return_value=dict(p50_us=1)))

    def evaluate(self):
        run.record_case(self.data, self.backend, self.args, self.record, lambda: json.dumps(self.record))

    def test_graph_control_and_parent_pairs(self):
        self.evaluate()
        variants = self.record["variants"]
        self.assertEqual(list(variants), ["w0", "native", "v42", "packed", "dual"])
        self.assertEqual(self.paired.call_count, 2*(1+2+3+3))
        self.assertIn("vs_v42", variants["packed"]["timing"])
        self.assertIn("vs_packed", variants["dual"]["timing"])
        self.assertIn("split_counts", variants["packed"])
        self.assertEqual(self.record["status"], "MEASURED")
        self.assertIn("dual\tMEASURED", run.summaries({"cases":[self.record]}))

    def test_no_events_in_gate_mode(self):
        self.args.timing = "none"
        self.evaluate()
        self.paired.assert_not_called()
        self.one.assert_not_called()
        self.assertEqual(self.capture.call_count, 10)
        for item in self.record["variants"].values():
            self.assertEqual(item["status"], "VALIDATED")
            self.assertNotIn("timing",item)

    def test_corrupt_partition_stops_before_candidate_timing(self):
        self.backend.fault = "hot_prepare_partition"
        with self.assertRaises(run.GateError):
            self.evaluate()
        self.assertEqual(self.record["stopped_at"], "v42")
        self.assertNotIn("timing",self.record["variants"]["v42"])
        self.assertEqual(self.paired.call_count, 2)

    def test_partial_timing_never_published(self):
        self.paired.side_effect = [dict(candidate_p50_us=1), RuntimeError("replay failed")]
        with self.assertRaises(RuntimeError):
            self.evaluate()
        self.assertEqual(self.record["stopped_at"], "native")
        self.assertNotIn("timing",self.record["variants"]["native"])
        self.assertNotIn("v42",self.record["variants"])

    def test_single_pass_fails_cold_control_before_timing(self):
        self.args.variants = ["s4"]
        with patch.object(run, "SinglePass") as make:
            make.return_value.read.return_value = np.full((2,2,64),np.nan)
            with self.assertRaises(run.GateError):
                self.evaluate()
        self.assertEqual(self.record["stopped_at"], "s4")
        self.assertEqual(self.paired.call_count, 2)
        self.assertNotIn("timing",self.record["variants"]["s4"])

    def test_cli_cannot_relabel_or_mutate_topk(self):
        with self.assertRaises(ValueError):
            run.shape_guard(self.data)
        for extras in (["--input","case.npz","--hits","uniform"], ["--variants","native"],
                       ["--repeats","3"], ["--device","cpu"], ["--variants","s4,s4"]):
            with self.subTest(extras=extras), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse(["--output","test-output-not-created","--device","npu:1",*extras])


class Rewrite(unittest.TestCase):
    def test_replay_after_slot_poison_and_restoration(self):
        import torch
        slots = torch.tensor([2, 6],dtype=torch.int64)
        original = torch.arange(40,dtype=torch.uint8).reshape(8,5)
        target = original.clone()
        owner = SimpleNamespace(base=SimpleNamespace(current_slots=slots), window=0,
                                variant=SimpleNamespace(cache=target))
        graph = SimpleNamespace(graph=SimpleNamespace(replay=lambda: None), validate=lambda: None)
        with patch.object(torch, "npu", SimpleNamespace(synchronize=lambda: None), create=True):
            with self.assertRaises(run.GateError):
                run.verify_rewrite(torch,owner,graph)
            self.assertTrue(torch.equal(target,original))
            graph.graph.replay = lambda: target.index_copy_(0,slots,original[slots])
            self.assertTrue(run.verify_rewrite(torch,owner,graph)["passed"])


class IdleDevice(unittest.TestCase):
    def test_idle_only(self):
        card = "| 3 Ascend950DT | OK | 150  | 44 | 0 / 0 |\n| NA | 0 | 0 / 0 | 16 / 98304 |"
        self.assertEqual(run.idle_device(card,3)["physical_id"],3)
        alternative = card.replace("3 Ascend","3 | Ascend").replace("| NA", "|   | NA")
        self.assertEqual(run.idle_device(alternative,3)["physical_id"],3)
        for other in (card.replace("| 0 |","| 100 |"), card+"\n| 3 | 42 | worker | 10 |",
                      card.replace("16 /", "85000 /"),card.replace("OK","Error"), "bad input"):
            with self.assertRaises(run.GateError):
                run.idle_device(other,3)
        with self.assertRaises(run.GateError):
            run.idle_device(card,2)
