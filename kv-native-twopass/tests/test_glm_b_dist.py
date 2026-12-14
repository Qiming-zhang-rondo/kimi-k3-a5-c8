"""Host-only tests of fixed rank ownership, admission and paired reduction."""
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
import glm_b_dist as dist
import glm_graph


def host(rank=0, world=2):
    return dict(RANK=str(rank), LOCAL_RANK=str(rank),
                WORLD_SIZE=str(world), LOCAL_WORLD_SIZE=str(world))


def args(mapping="2,3"):
    return NS(output="results", tp_physical_ids=mapping)


class RankTests(unittest.TestCase):
    def test_pre_import_binding(self):
        env = dict(host(3, 4), ASCEND_RT_VISIBLE_DEVICES="3,4,0,1")
        with patch.dict(os.environ, env, clear=True):
            a = dist.prepare(args("3,4,0,1"))
            self.assertEqual((a.device, a.physical_id, a.output), ("npu:3", 1, Path("results/rank3")))

    def test_fail_before_device_access(self):
        for env in ({}, host(0, 1), host(4, 4), host(0, 8), dict(host(), LOCAL_RANK="1"),
                    dict(host(), LOCAL_WORLD_SIZE="1"), dict(host(), GROUP_RANK="1"),
                    dict(host(), ASCEND_RT_VISIBLE_DEVICES="3,2")):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True), self.assertRaises(dist.GateError):
                dist.prepare(args())
        with patch.dict(os.environ, host(), clear=True):
            for bad in ("2,3", None, "", "1,1", "1,-1", "1,01", "0,1,2", "2", "1,"):
                with self.subTest(bad=bad), self.assertRaises(dist.GateError):
                    dist.prepare(args(bad))


class Tensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def tolist(self):
        return self.value


class TeamTests(unittest.TestCase):
    def setUp(self):
        ctx = patch.dict(os.environ, dict(host(), ASCEND_RT_VISIBLE_DEVICES="2,3"), clear=True)
        ctx.start()
        self.addCleanup(ctx.stop)
        self.a = dist.prepare(args())
        self.backend = Mock()
        self.backend.is_initialized.return_value = False
        self.trace = []
        self.backend.barrier.side_effect = lambda group: self.trace.append("barrier")
        self.backend.all_gather.side_effect = self._gather
        self.peer = iter(())
        self.t = NS(npu=NS(current_device=lambda: 0), inference_mode=lambda *a: nullcontext(),
                    distributed=self.backend, int32="int32", float32="float32",
                    tensor=lambda values, **kw: Tensor(values), empty_like=lambda _: Tensor(None))

    def _gather(self, outputs, local, *, group):
        self.assertIs(group, self.backend.group.WORLD)
        outputs[0].value = local.value
        outputs[1].value = next(self.peer, local.value)
        self.trace.append("gather")

    def test_lifecycle_and_shape_hash(self):
        team = dist.Team(self.t, self.a)
        self.backend.init_process_group.assert_called_once_with(
            backend="hccl", init_method="env://", rank=0, world_size=2, timeout=timedelta(seconds=120))
        digest = team.check_case("a"*64, {"hits": 128, "splits": [4, 2]})
        self.assertEqual(team.check_case("a"*64, {"splits": [4, 2], "hits": 128}), digest)
        self.assertEqual(len(self.backend.all_gather.call_args.args[1].value), 32)
        self.peer = iter([[0]*32])
        with self.assertRaisesRegex(dist.GateError, "differ across ranks"):
            team.check_case("b"*64, {})
        team.close()
        team.close()
        self.backend.destroy_process_group.assert_called_once_with(self.backend.group.WORLD)

    def test_refuse_preexisting_or_wrong_device(self):
        self.backend.is_initialized.return_value = True
        with self.assertRaises(dist.GateError):
            dist.Team(self.t, self.a)
        self.backend.is_initialized.return_value = False
        self.t.npu.current_device = lambda: 1
        with self.assertRaises(dist.GateError):
            dist.Team(self.t, self.a)
        self.backend.init_process_group.assert_not_called()
        self.backend.destroy_process_group.assert_not_called()

    def test_each_leg_uses_the_slowest_rank_before_computing_ratio(self):
        team = dist.Team(self.t, self.a)
        times = iter([10., 2., 15., 4.])
        self.peer = iter([[1., 1], [5., 1], [3., 1], [5., 1]])
        def sample(t, cap, iterations):
            self.assertIs(t, self.t)
            self.assertEqual(iterations, 7)
            self.trace.append(cap.name)
            return next(times)
        a = NS(name="A", warmup=5, validate=lambda: self.trace.append("verifyA"))
        b = NS(name="B", warmup=5, validate=lambda: self.trace.append("verifyB"))
        with patch.object(glm_graph, "_sample", sample):
            report = team.paired(glm_graph, a, b, 7, 2)
        self.assertEqual(self.trace, ["barrier", "A", "gather", "barrier", "B", "gather",
                                      "barrier", "B", "verifyB", "gather",
                                      "barrier", "A", "verifyA", "gather"])
        self.assertEqual(report["rounds"][0]["candidate_rank_us"], [2., 5.])
        self.assertEqual(report["baseline_samples_us"], [10., 5.])
        self.assertEqual(report["candidate_samples_us"], [5., 15.])
        self.assertEqual(report["paired_ratios"], [.5, 3.])
        self.assertEqual(report["median_paired_ratio"], 1.75)
        self.assertEqual((report["wins"], report["ties"], report["win_rate"]), (1, 0, .5))
        json.dumps(report, allow_nan=False)

    def test_invalid_samples_and_replay_rejected_globally(self):
        team = dist.Team(self.t, self.a)
        cap = NS(warmup=5, validate=lambda: {})
        with patch.object(glm_graph, "_sample", return_value=1.):
            for bad in ([0, 1], [float("nan"), 1], [1, 0]):
                self.peer = iter([bad])
                with self.assertRaises(dist.GateError):
                    team.paired(glm_graph, cap, cap, 1, 2)
            cap.validate = Mock(side_effect=RuntimeError("corrupt replay"))
            with self.assertRaises(dist.GateError) as err:
                team.paired(glm_graph, cap, cap, 1, 2)
            self.assertIn("corrupt replay", str(err.exception.__cause__))
            elapsed, ok = self.backend.all_gather.call_args.args[1].value
            self.assertTrue(math.isnan(elapsed))
            self.assertFalse(ok)
            with self.assertRaises(ValueError):
                team.paired(glm_graph, cap, cap, 1, 3)

    def test_invalid_local_event_notifies_other_ranks(self):
        team = dist.Team(self.t, self.a)
        with patch.object(glm_graph, "_sample", side_effect=RuntimeError("invalid event")):
            with self.assertRaises(dist.GateError) as err:
                team.paired(glm_graph, NS(), NS(), 1, 2)
        self.assertIn("invalid event", str(err.exception.__cause__))
        elapsed, ok = self.backend.all_gather.call_args.args[1].value
        self.assertTrue(math.isnan(elapsed))
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
