"""Synthetic CSVs only. No profiler, accelerator or framework dependencies."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "va_reader_trace.py"
SPEC = importlib.util.spec_from_file_location("va_reader_trace", SCRIPT)
TRACE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRACE)

PACKED = "qsfa_recent128_batched_kv_split_attention"
BASE = PACKED + "_nopack"
CANDIDATE = BASE + "_b_reader"
S1 = "qsfa_recent128_batched_serving"
REDUCE = "qsfa_kv_split_reduce_fp32_states"
HEAD4 = "qsfa_kv_split_reduce_head4_fp32_states"


class ReaderTraceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def trace(self, dirname, rows, header=("Name", "Duration(us)", "Device_id")):
        path = self.root / dirname / "kernel_details.csv"
        path.parent.mkdir(exist_ok=True)
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        return str(path)

    def run_trace(self, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            status = TRACE.main(args)
        return status, json.loads(output.getvalue())

    def test_exact_names_and_ascend_decorations(self):
        for name, expected in (
            (CANDIDATE, "candidate"), ("scope/" + CANDIDATE + "_mix_aic_0", "candidate"),
            (BASE + "__kernel0", "baseline"), (PACKED + "_MIX_AIV", "packed"),
            (S1 + "_nopack", "s1_nopack"), (S1, "s1_packed"),
            (HEAD4 + "_0", "reduce_head4"), (REDUCE, "reduce"),
            (CANDIDATE + "_debug", None), (BASE + "_b_read", None),
            ("prefix_" + CANDIDATE, None), (REDUCE + "_unrelated", None),
        ):
            with self.subTest(name=name):
                self.assertEqual(TRACE.classify(name), expected)

    def test_stats_and_fallback_exclude_reducers_and_unrelated_rows(self):
        path = self.trace("rank0", [(CANDIDATE, 30, 0), (CANDIDATE, 10, 0),
                                   (BASE, 50, 0), (PACKED, 45, 0), (S1, 9, 0),
                                   (S1 + "_nopack", 11, 0), (HEAD4, 6, 0), (REDUCE, 8, 0),
                                   ("unrelated", "N/A", 0)])
        status, report = self.run_trace("--expect", "candidate", path)
        self.assertEqual((status, report["status"]), (0, "PASS"))
        group, = report["groups"]
        self.assertEqual((group["device"], group["reader_count"]), ("0", 6))
        self.assertEqual(group["packed_or_s1_fraction"], 0.5)
        self.assertEqual(group["kernels"]["candidate"],
                         dict(count=2, mean_us=20, p50_us=20, p95_us=29))
        for key in ("baseline", "packed", "s1_packed", "s1_nopack", "reduce_head4", "reduce"):
            self.assertEqual(group["kernels"][key]["count"], 1)

    def test_reader_and_reducer_cannot_be_borrowed_across_cards_or_files(self):
        a = self.trace("a", [(CANDIDATE, 1, 0), (HEAD4, 2, 1)])
        b = self.trace("b", [(BASE, 3, 0), (REDUCE, 2, 0)])
        c = self.trace("c", [(CANDIDATE, 4, 0), (HEAD4, 1, 0)])
        status, report = self.run_trace(a, b, c, "--expect", "candidate")
        self.assertEqual((status, report["status"]), (1, "FAIL"))
        self.assertEqual([bool(g["errors"]) for g in report["groups"]], [True, True, True, False])
        self.assertEqual(self.run_trace("--expect", "baseline", b)[0], 0)
        self.assertEqual(self.run_trace("--expect", "baseline", c)[0], 1)

    def test_missing_device_column_and_empty_file(self):
        header = ("Kernel Name", "Task Duration(µs)")
        a = self.trace("a", [(CANDIDATE, 1), (HEAD4, 2)], header)
        b = self.trace("b", [], header)
        status, report = self.run_trace("--expect", "candidate", a, b)
        self.assertEqual(status, 1)
        self.assertEqual(report["groups"][0]["device"], "unreported")
        self.assertFalse(report["groups"][0]["errors"])
        self.assertEqual(len(report["groups"][1]["errors"]), 2)
        self.assertIsNone(report["groups"][1]["packed_or_s1_fraction"])
        self.assertEqual(self.run_trace(b)[1]["status"], "SUMMARY")

    def test_bad_duration_and_unsupported_units_fail_closed(self):
        for value, unit in [("NaN", "us"), (-3, "us"), ("inf", "us"), (10, "ms")]:
            with self.subTest(value=value, unit=unit):
                path = self.trace("bad", [(BASE, value)], ("Op Name", f"Duration({unit})"))
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    TRACE.main([path])
                self.assertEqual(result.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
