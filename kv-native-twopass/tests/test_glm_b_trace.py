"""Synthetic, CPU-only checks of exported device trace interval accounting."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hotkv"))
import glm_b_trace as trace


def span(tid, ts, dur, name="task", **fields):
    return dict({"pid": 42, "tid": tid, "ts": ts, "dur": dur, "ph": "X", "name": name}, **fields)


def analyze(events, **kwargs):
    settings = dict(pid="42", hccl_tids="5,6", compute_tids="7,8", start_us=10, end_us=40)
    return trace.analyze(events, **dict(settings, **kwargs))


class TraceTests(unittest.TestCase):
    def test_cross_lane_union_before_intersection(self):
        # HCCL [10,22) + [30,34), compute [14,24) + [32,40).
        events = [span(5, 30, 4), span(6, 15, 7), span(5, 10, 10), span(6, 16, 2),
                  span(7, 14, 6), span(8, 18, 6), span(8, 32, 8),
                  span(7, 10, 30, pid=1), span(9, 10, 30), span(5, 10, 30, ph="B"),
                  span(5, 40, 5), span(7, 0, 10), span(8, 30, 0)]
        report = analyze({"traceEvents": events})
        self.assertEqual(report["event_counts"], {"hccl": 4, "compute": 3})
        self.assertEqual((report["hccl_us"], report["compute_us"]), (16, 18))
        self.assertEqual((report["overlap_us"], report["exposed_hccl_us"]), (10, 6))
        self.assertEqual(report["hccl_overlap_fraction"], 10/16)

    def test_regex_and_touching_intervals(self):
        events = [span("5", 10, 2, "HCCL AG"), span(8, 12, 5, "Cube"),
                  span(6, 0, 50, "irrelevant"), span(7, 10, 5, "wait")]
        report = analyze(events, hccl_name=r"AG$", compute_name=r"Cube|Vector")
        self.assertEqual(report["hccl_overlap_fraction"], 0)
        self.assertEqual(report["exposed_hccl_us"], 2)

    def test_fail_closed(self):
        ok = [span(5, 10, 5), span(7, 20, 5)]
        for settings in (dict(pid=""), dict(start_us=40), dict(end_us=float("nan")),
                         dict(hccl_tids="7"), dict(hccl_tids="5,5"), dict(compute_tids=""),
                         dict(compute_name="no-match")):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                analyze(ok, **settings)
        for bad in (span(5, 9, 2), span(7, 39, 2), span(8, 15, -1), span(5, 15, None)):
            with self.subTest(event=bad), self.assertRaises(ValueError):
                analyze(ok + [bad])

    def test_cli_preserves_fractional_microseconds(self):
        raw = '''[{"ph":"X","pid":42,"tid":5,"ts":1700000000000000.02,"dur":0.03},
                  {"ph":"X","pid":42,"tid":7,"ts":1700000000000000.01,"dur":0.05}]'''
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as output:
            path = Path(tmp) / "trace.json"
            path.write_text(raw)
            trace.main([str(path), "--pid", "42", "--hccl-tids", "5", "--compute-tids", "7",
                        "--start-us", "1700000000000000", "--end-us", "1700000000000001"])
            report = json.loads(output.getvalue())
        self.assertEqual(report["overlap_us"], .03)
        self.assertEqual(report["hccl_overlap_fraction"], 1)
        self.assertEqual(report["exposed_hccl_us"], 0)


if __name__ == "__main__":
    unittest.main()
