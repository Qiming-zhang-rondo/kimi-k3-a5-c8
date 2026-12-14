"""Fail-closed Graph coordinator tests. No NPU or timing fallback."""
import contextlib
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
import glm_ascend_a5 as run

try:
    import torch
except ImportError:
    torch = None


class CoordinatorTests(unittest.TestCase):
    def test_bad_candidate_prevents_measurement(self):
        dummy = NS(metadata={})
        inputs = NS(variants=dict.fromkeys("ABC", dummy), scale=.01, metadata={})
        entry = {}
        def check(t, reader, inputs, hits, item, warmup):
            if reader.key == "C":
                raise run.GateError("incorrect FP8")
            item.update(vs_bf16=dict(relative_l2=.1), vs_decoded=dict(relative_l2=.001))
            return {}
        failed = iter("ABC")
        with patch.object(run, "AscendInputs", return_value=inputs), \
                patch.object(run, "identity", return_value="digest"), \
                patch.object(run, "hot_stats", return_value=dict(recent_selected_per_row=[1]*4)), \
                patch.object(run, "Reader", side_effect=lambda *a: NS(key=next(failed),variant=dummy)), \
                patch.object(run, "validate", side_effect=check), patch.object(run.graphs, "paired") as timed:
            data = dict(source_kind="synthetic", selection_source="uniform")
            args = NS(device="npu:1", splits=(4,), skip_installed=True, warmup=1, timing="graph")
            with self.assertRaisesRegex(run.GateError, "incorrect FP8"):
                run.run_case(None, None, data, args, entry, lambda: None)
            timed.assert_not_called()
        self.assertEqual(entry["failed_at"], "C_S4")
        self.assertNotIn("paired", entry)

    def test_unsupported_input_and_bad_pair_counts(self):
        base = ["--lib","lib.so","--output","new_dir_test","--device","npu:1"]
        for extra in (["--repeats","3"], ["--input","m","--hits","128"], ["--device","cpu"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.parse(base + extra)
        self.assertEqual(run.parse(base + ["--splits", "4,2"]).splits, (4, 2))

    def test_worst_query_gate(self):
        gold = np.array([[1.e6], [1.]])
        with self.assertRaises(run.GateError):
            run.gate(np.array([[1.e6], [1.1]]), gold, .01)
        self.assertTrue(run.gate(gold, gold, .01)["finite"])

    def test_a5_system_reservation_requires_explicit_idle_process_record(self):
        card = "| 0 Ascend950DT_9582 | OK | 60 | 39 | 0 / 0 |\n| NA | 0 | 0 / 0 | 4800 / 98304 |"
        idle = card + "\n| No running processes found in NPU 0 |"
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(run.GateError):
            run.idle_device(idle, 0)
        with patch.dict(os.environ, GLM_IDLE_HBM_MB="5000"):
            self.assertTrue(run.idle_device(idle, 0)["empty_process_notice"])
            for info in (card, idle.replace("NPU 0", "NPU 2"), idle.replace("4800", "5100"),
                         idle + "\n| 0  0 | 4321 | user | 10 |", idle.replace("| NA | 0 |", "| NA | 1 |")):
                with self.assertRaises(run.GateError):
                    run.idle_device(info, 0)
        with patch.dict(os.environ, GLM_IDLE_HBM_MB="9999"), self.assertRaises(run.GateError):
            run.idle_device(idle, 0)

    def test_model_suffix_and_process_check(self):
        card = "| 0 Ascend950DT_9582 | OK | 60 | 39 | 0 / 0 |\n| NA | 0 | 0 / 0 | 12 / 98304 |"
        self.assertEqual(run.idle_device(card,0)["hbm_used_mb"],12)
        with self.assertRaises(run.GateError):
            run.idle_device(card+"\n| 0 | 35 | process | 1 |",0)


@unittest.skipUnless(torch is not None, "CPU torch required")
class ReplayTests(unittest.TestCase):
    def test_epoch_mask_must_match_real_hits_and_restore(self):
        reader = object.__new__(run.Reader)
        tags = torch.ones((1, 256), dtype=torch.int64)
        reader.mode = 2
        reader.variant = NS(buffers=dict(epoch_tags=tags))
        reader.faults = torch.zeros(4, dtype=torch.int32)
        def read():
            self.assertTrue((tags == -1).all())
            reader.faults[1:3].fill_(1)
        reader.read = read
        reader.verify_route([False,True,True,False])
        with self.assertRaises(run.GateError):
            reader.verify_route([True]*4)
        self.assertTrue((tags == 1).all())
        self.assertFalse(reader.faults.any())

    def test_poison_detects_noop_and_unrelated_write(self):
        cache = torch.zeros((10,32), dtype=torch.uint8)
        slots = torch.tensor([1,3,4,5])
        reader = NS(variant=NS(records=[(cache,slots)]))
        graph = NS(output=torch.zeros(5), graph=NS(replay=lambda: None), validate=lambda: True)
        with patch.object(torch, "npu", NS(synchronize=lambda: None), create=True):
            with self.assertRaises(run.GateError):
                run.verify_graph(torch, reader, graph, True)
            self.assertFalse(cache.any())
            graph.graph.replay = lambda: cache.index_fill_(0,slots,0)
            self.assertEqual(run.verify_graph(torch,reader,graph,True)["restored_caches"],1)
            def stray():
                cache.zero_()
                cache[2].fill_(1)
            graph.graph.replay = stray
            with self.assertRaises(run.GateError):
                run.verify_graph(torch, reader, graph, True)
            self.assertFalse(cache.any())


if __name__ == "__main__":
    unittest.main()
