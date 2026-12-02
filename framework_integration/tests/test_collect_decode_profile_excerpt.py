import builtins
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

P = Path(__file__).resolve().parents[1] / "collect_decode_profile_excerpt.py"
S = importlib.util.spec_from_file_location("collect_decode_profile_excerpt", P)
M = importlib.util.module_from_spec(S)
S.loader.exec_module(M)


class DecodeProfileExcerptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def csv(self, name, headers, rows):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)
        return path

    def test_csv_quoted_names_original_headers_units_and_private_arguments(self):
        self.csv("kernel_details.csv", ["Kernel Name", "Duration (ns)", "Args", "Input Shapes"], [
            ["qsfa_recent128_batched_kv_split_attention(secret,arg)", "123.50", "PASSWORD", "TENSOR"],
            ["qsfa_kv_split_reduce_head4_fp32_states", "12", "PRIVATE", "SHAPE"],
            ["qsfa_kv_split_reduce_fp32_states", "13", "SECRET", "VALUES"],
        ])
        report = M.collect(self.root)
        record = report["files"][0]
        self.assertEqual(record["headers"], ["Kernel Name", "Duration (ns)", "Args", "Input Shapes"])
        self.assertEqual([row["category"] for row in record["samples"]], ["reader", "head4_reduce", "legacy_reduce"])
        self.assertEqual(record["samples"][0]["fields"], {
            "Kernel Name": "qsfa_recent128_batched_kv_split_attention", "Duration (ns)": "123.50"})
        encoded = M.encode_bounded(report).decode()
        for secret in ("PASSWORD", "TENSOR", "SECRET", "VALUES", "secret,arg"):
            self.assertNotIn(secret, encoded)
        self.assertFalse(report["graph_replay_proven"])
        self.assertFalse(report["whole_wall_time_proven"])
        self.assertFalse(report["host_gaps_inferred"])

    def test_unknown_schema_keeps_headers_but_no_unclassified_values(self):
        self.csv("op_summary.csv", ["Mystery", "Payload"], [["PRIVATE", "SECRET"]])
        item = M.collect(self.root)["files"][0]
        self.assertEqual(item["headers"], ["Mystery", "Payload"])
        self.assertEqual(item["samples"], [])
        self.assertNotIn("PRIVATE", json.dumps(item))
        self.assertIn("NO_RECOGNIZED_NAME_COLUMN", item["schema_status"])

    def test_real_kernel_spellings_cpu_entries_and_deterministic_file_exclusions(self):
        names = ["KvQuantSparseFlashAttention", "fused_serving_query_pack", "fused_serving_routes",
                 "PrologV3", "ViewCopy", "Cast", "Slice", "MemcpyH2D", "MemcpyAsync",
                 "SearchSorted", "MoeDispatch"]
        self.csv("z/cpu_op_statistic.csv", ["Name", "Count", "Total Time(us)", "Input Data"],
                 [[name, "2", "1.2", "secret"] for name in names])
        self.csv("a/op_statistic.csv", ["Op Type", "Count"], [["Cast", "7"]])
        self.csv("cpu_trace.csv", ["Name"], [["SECRET"]])
        self.csv("memory_dump.csv", ["Name"], [["SECRET"]])
        report = M.collect(self.root)
        self.assertEqual([item["filename"] for item in report["files"]], ["a/op_statistic.csv", "z/cpu_op_statistic.csv"])
        self.assertEqual(len(report["files"][1]["samples"]), len(names))
        self.assertEqual(report, M.collect(self.root))
        self.assertNotIn("secret", M.encode_bounded(report).decode())

    def test_actual_dispatch_select_copy_sync_hccl_names_and_grid_fields(self):
        names = ["MoeDistributeDispatchV3", "SelectV2", "Where", "ZerosLike",
                 "aclrtSynchronizeStream", "aten::copy_", "HCCLAllReduce"]
        self.csv("cpu_op_statistic.csv", ["Name", "BlockDim", "Grid Dim", "Args"],
                 [[name, "16", "(16,1,1)", "PRIVATE"] for name in names])
        samples = M.collect(self.root)["files"][0]["samples"]
        self.assertEqual([item["category"] for item in samples],
            ["moe_dispatch", "select", "select", "zero", "synchronize", "aten_copy", "hccl"])
        self.assertEqual(samples[0]["fields"]["BlockDim"], "16")
        self.assertEqual(samples[0]["fields"]["Grid Dim"], "(16,1,1)")
        self.assertNotIn("PRIVATE", json.dumps(samples))

    def test_priority_reservoir_keeps_late_real_reader_and_reduce_after_many_casts(self):
        names = ["CastKernel" + str(index) for index in range(40)] + [
            "qsfa_kv_split_reduce_head4_fp32_states", "fused_serving_query_pack",
            "fused_serving_routes", "KvQuantSparseFlashAttention",
            "qsfa_recent128_batched_kv_split_attention"]
        self.csv("kernel_details.csv", ["Kernel Name", "Duration(us)"], [[name, "1"] for name in names])
        item = M.collect(self.root)["files"][0]
        self.assertEqual(len(item["samples"]), 20)
        kept = {sample["category"] for sample in item["samples"]}
        self.assertTrue({"reader", "head4_reduce", "query_pack", "routes", "native_c4"} <= kept)
        self.assertEqual(item["category_rows_in_scanned_prefix"]["cast"], 40)
        self.assertEqual(item["sample_omissions_by_category"]["cast"], 25)
        self.assertEqual(item["sample_omissions_by_category"]["head4_reduce"], 0)

    def test_global_byte_budget_drops_secondary_samples_before_head4(self):
        names = ["CastKernel" + str(index) + "x"*220 for index in range(30)] + [
            "qsfa_kv_split_reduce_head4_fp32_states", "fused_serving_query_pack", "fused_serving_routes"]
        self.csv("kernel_details.csv", ["Kernel Name", "Duration(us)"], [[name, "1"] for name in names])
        with patch.object(M, "MAX_OUTPUT_BYTES", 5500):
            report = json.loads(M.encode_bounded(M.collect(self.root)))
        kept = {sample["category"] for item in report["files"] for sample in item["samples"]}
        self.assertTrue({"head4_reduce", "query_pack", "routes"} <= kept)
        self.assertGreater(report["global_budget_omissions"]["samples"], 0)
        item = report["files"][0]
        self.assertEqual(item["sampled_rows"], len(item["samples"]))
        self.assertEqual(item["sample_omissions_by_category"]["head4_reduce"], 0)

    def test_per_kernel_per_file_and_global_output_bounds(self):
        repeated = [["Cast", "9"]] * 15
        different = [["qsfa_recent128_" + str(index) + "x"*240, "1"] for index in range(50)]
        for index in range(30):
            self.csv("%02d/kernel_details.csv" % index, ["Kernel Name", "Duration(us)"], repeated + different)
        report = M.collect(self.root)
        self.assertEqual(len(report["files"]), M.MAX_FILES)
        self.assertEqual(report["omitted_file_count"], 30-M.MAX_FILES)
        for item in report["files"]:
            self.assertLessEqual(len(item["samples"]), 20)
            identities = [row["fields"]["Kernel Name"] for row in item["samples"]]
            self.assertTrue(all(identities.count(name) <= 2 for name in identities))
            self.assertEqual(item["category_rows_in_scanned_prefix"]["cast"], 15)
        content = M.encode_bounded(report)
        self.assertLessEqual(len(content), 100000)
        self.assertGreater(json.loads(content)["global_budget_omissions"]["samples"], 0)

    def test_prometheus_discovers_real_names_preserves_raw_values_and_omits_labels(self):
        before = self.root / "before.prom"
        before.write_text('# TYPE custom_spec_accept_total counter\n'
            'custom_spec_accept_total{model="PRIVATE MODEL",rank="0"} 12\n'
            'vllm:spec_decode_num_drafts_total 8.0\n'
            'custom_generated_tokens 1.25e+03\n'
            'unrelated_value{secret="HIDDEN"} 200\n')
        report = M.collect(self.root, metrics_before=before)
        metrics = report["metrics"]["before"]
        self.assertEqual([item["name"] for item in metrics["metrics"]], [
            "custom_generated_tokens", "custom_spec_accept_total", "vllm:spec_decode_num_drafts_total"])
        self.assertEqual(metrics["metrics"][0]["raw_values"], ["1.25e+03"])
        self.assertFalse(metrics["derived_ratios"])
        content = M.encode_bounded(report).decode()
        self.assertNotIn("PRIVATE MODEL", content)
        self.assertNotIn("HIDDEN", content)
        self.assertNotIn("unrelated_value", content)

    def test_cli_writes_new_file_only_no_framework_imports_and_never_changes_input(self):
        path = self.csv("op_summary.csv", ["Op Name", "Task Duration(us)"], [["Cast", "0.1"]])
        original_bytes = path.read_bytes()
        output = self.root / "excerpt.json"
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.startswith(("torch", "vllm", "requests", "urllib", "socket")):
                raise AssertionError("Forbidden runtime/network import")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", guarded):
            self.assertEqual(M.main(["--profile-dir", str(self.root), "--output", str(output)]), 0)
        written = output.read_bytes()
        self.assertEqual(M.main(["--profile-dir", str(self.root), "--output", str(output)]), 1)
        self.assertEqual(output.read_bytes(), written)
        self.assertEqual(path.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
