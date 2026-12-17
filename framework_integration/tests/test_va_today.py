"""Host controls for the two-library VA handoff. Never start a service."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import va_today as va
from va_device import idle_device, GateError
from sfa_recent128 import serving_runtime

sys.path.insert(0, str(va.SRC))
import run_batched_smoke as smoke


def report(arm):
    candidate = arm == "candidate"
    config = dict(va_b_reader_version=int(candidate), abi_version=3, head4_reducer_enabled=True,
                  tag_prefetch_enabled=True)
    rows = {}
    for key, splits in {**va.CASES, **va.MULTI_REQUEST_CASES}.items():
        if key != "b1_q1":
            rows[key+"_stale_epoch_latch"] = dict(passed=True, detected=True, retained_after_repair=True)
        symbol = va.S1 if splits == 1 else va.SPLIT + ("_b_reader" if candidate else "")
        meta = dict(direct_query=True, split_count=splits, kernel_entry=symbol, reduction_launches=int(splits > 1))
        for suffix in ("eager", "graph_phase0", "graph_phase1"):
            rows[key+"_"+suffix] = dict(reader_entry_not_replay_evidence=meta, finite=True,
                passed=True, faults_zero=True, entry_validation="PASSED", relative_l2=.002,
                worst_row_relative_l2=.003, output_fp32_sha256=("b" if suffix.endswith("1") else "a")*64)
    return dict(status="DEVICE_BATCHED_READER_SELECTED_CASES_VALIDATED", keys=8192, heads=64,
                topk_prefix=2048, graph_requested=True, poison_invalid_topk=True, full_contiguous=True,
                bridge=dict(direct_query=dict(configuration=config)), cases=rows)


class TestVaToday(unittest.TestCase):
    def test_unknown_profile_checks_each_insertion_without_changing_private_files(self):
        import install_overlay as overlay
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            patch_file = root/overlay.PATCH
            worker = root/overlay.WORKER
            platform = root/overlay.PLATFORM
            worker.parent.mkdir(parents=True)
            platform.parent.mkdir(parents=True)
            source = ("def _mxfp4_custom_kv_rmsnorm_rope(impl, kv):\n"
                      "    k_nope = norm(kv)\n    k_rope = rope(kv)\n    prefix_shape = kv.shape\n")
            patch_file.write_text(source)
            worker.write_text("from ascend_vllm.patch.worker import patch_sfa_v1_mxfp4\n")
            platform.write_text("raise RuntimeError('do not execute')\n")
            result = va.overlay_review(root)
            self.assertEqual(result[str(overlay.PATCH)]["insert_before"], 4)
            self.assertTrue(all(not item["matches"] and item["status"] == "SYNTAX_ONLY_REVIEW_REQUIRED"
                                for item in result.values()))
            self.assertEqual(patch_file.read_text(), source)
            self.assertFalse((root/"sfa_recent128").exists())
            patch_file.write_text(source.replace("k_nope", "latent"))
            worker.write_text("pass\n")
            platform.unlink()
            result = va.overlay_review(root)
            self.assertIn("k_nope", result[str(overlay.PATCH)]["reason"])
            self.assertEqual(result[str(overlay.WORKER)]["status"], "PORT_REQUIRED")
            self.assertEqual(result[str(overlay.PLATFORM)]["status"], "MISSING_OR_LINKED")

    def test_policy(self):
        self.assertEqual(va.validate_report(report("baseline"), "baseline", 64),
                         va.validate_report(report("candidate"), "candidate", 64))
        for field, value in [("relative_l2", .011), ("worst_row_relative_l2", .021), ("faults_zero", False),
                             ("output_fp32_sha256", "a"*64), ("finite", False)]:
            bad = report("candidate")
            bad["cases"]["b1_q4_graph_phase1"][field] = value
            with self.assertRaises(ValueError):
                va.validate_report(bad, "candidate", 64)
        with self.assertRaises(ValueError):
            va.validate_report(report("baseline"), "candidate", 64)
        bad = report("candidate")
        bad["cases"]["b2_q4_eager"]["reader_entry_not_replay_evidence"]["kernel_entry"] = va.SPLIT
        with self.assertRaises(ValueError):
            va.validate_report(bad, "candidate", 64)

    def test_cold_and_hot_layout_phases(self):
        import numpy as np
        args = dict(keys=8192, heads=64, full_contiguous=True, compute_reference=False)
        data, _, _ = smoke.make_data(1, 4, 0, **args)
        self.assertTrue(data["valid"].all())
        np.testing.assert_array_equal(data["indices"][:, 0, -128:],
                                      data["positions"][:, None] + np.arange(-127, 1))
        padded, _, _ = smoke.make_data(2, 4, 1, **args)
        self.assertTrue((~padded["valid"]).any())
        self.assertEqual(len(set(padded["banks"])), 2)
        self.assertEqual((padded["indices"][0, 0] >= padded["positions"][0]-127).sum(), 128)

    def test_extended_gate_checks_active_entry_for_multi_request_s1_and_split(self):
        result = report("candidate")
        hashes = va.validate_report(result, "candidate", 64, extended_batches=True)
        self.assertIn("b2_q2_graph_phase1", hashes)
        self.assertIn("b8_q1_graph_phase1", hashes)
        self.assertIn("b8_q4_graph_phase1", hashes)
        result["cases"]["b8_q4_graph_phase1"]["reader_entry_not_replay_evidence"]["kernel_entry"] = va.SPLIT
        with self.assertRaisesRegex(ValueError, "b8_q4"):
            va.validate_report(result, "candidate", 64, extended_batches=True)

    def test_stage_preserves_engine(self):
        for kernel in ("batched_v4", "batched_kv_split4"):
            recent = dict(single_pass_kernel=kernel, execution="serving", window=128,
                          max_query_chunk=1024, reader="single_pass", prefix_cache_slots=8)
            original = dict(engine_options=dict(additional_config=json.dumps(
                dict(sfa_recent128=recent, enable_dsa_cp=True)), speculative_config={"num_speculative_tokens": 3}))
            snapshot = copy.deepcopy(original)
            result = va.staged(original, Path("/tmp/build"), Path("/tmp/check"))
            self.assertEqual(snapshot, original)
            self.assertIsInstance(result["engine_options"]["additional_config"], str)
            extra, actual = va.engine_options(result)
            self.assertEqual(actual["prefix_cache_slots"], 8)
            self.assertEqual(actual["single_pass_kernel"], "batched_kv_split4")
            self.assertTrue(extra["enable_dsa_cp"])
            self.assertEqual(result["engine_options"]["speculative_config"], {"num_speculative_tokens": 3})
        with self.assertRaises(ValueError):
            va.staged({}, Path("/tmp/build"), Path("/tmp/check"))

    def test_initial_on_needs_explicit_mxfp4_and_query_bound(self):
        original = {"attention_config": json.dumps({"mla_kv_quant_mode": "MXFP4"})}
        result = va.staged(original, Path("/tmp/new"), Path("/tmp/d"), 512)
        self.assertEqual(va.engine_options(result)[1]["max_query_chunk"], 512)
        self.assertNotIn("additional_config", original)
        with self.assertRaises(ValueError):
            va.staged({"mla_kv_quant_mode": "fp8"}, Path("/tmp/new"), Path("/tmp/d"), 4)
        with self.assertRaises(ValueError):
            va.staged(result, Path("/tmp/new"), Path("/tmp/d"), 256)

    def test_preprocessing_override_applies_only_to_the_staged_copy(self):
        library, diagnostics = Path("/tmp/new"), Path("/tmp/d")
        base = {"attention_config": {"mla_kv_quant_mode": "MXFP4"}}
        original = va.staged(base, library, diagnostics, 512)
        explicit = va.staged(original, library, diagnostics, preprocess="serving_native")
        self.assertEqual(va.engine_options(original)[1]["preprocess"], "preserve")
        self.assertEqual(va.engine_options(explicit)[1]["preprocess"], "serving_native")
        self.assertEqual(va.staged(explicit, library, diagnostics), explicit)
        self.assertEqual(va.staged(explicit, library, diagnostics, preprocess="preserve"), original)
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            va.staged(original, library, diagnostics, preprocess="native_accuracy")

    def test_variant_required_before_weights(self):
        config = SimpleNamespace(source_root="src", library_dir="lib", single_pass_kernel="batched_kv_split4")
        env = dict(SFA_RECENT128_EXPECT_B_READER="1", SFA_RECENT128_DIRECT_QUERY="1")
        with patch.dict(os.environ, env, clear=True), patch.object(serving_runtime, "_preflight_serving") as load:
            load.return_value = (dict(direct_query_configuration=dict(va_b_reader_version=1)), None)
            self.assertTrue(serving_runtime.preflight_serving(config))
            load.return_value = (dict(direct_query_configuration=dict(va_b_reader_version=0)), None)
            with self.assertRaisesRegex(RuntimeError, "variant"):
                serving_runtime.preflight_serving(config)
            os.environ["SFA_RECENT128_DIRECT_QUERY"] = "0"
            with self.assertRaisesRegex(RuntimeError, "DIRECT_QUERY"):
                serving_runtime.preflight_serving(config)

    def test_shared_artifact_pin_checks_loaded_direct_bridge_digest(self):
        config = SimpleNamespace(source_root="src", library_dir="lib", single_pass_kernel="batched_kv_split4")
        digest = "a" * 64
        env = dict(SFA_RECENT128_DIRECT_QUERY="1", SFA_RECENT128_EXPECT_B_READER="1",
                   SFA_RECENT128_EXPECT_LIBRARY_SHA256=digest)
        with patch.dict(os.environ, env, clear=True), patch.object(serving_runtime, "_preflight_serving") as load:
            info = dict(direct_library_sha256=digest, direct_query_configuration=dict(va_b_reader_version=1))
            load.return_value = (info, None)
            self.assertEqual(serving_runtime.preflight_serving(config), info)
            info["direct_library_sha256"] = "b" * 64
            with self.assertRaisesRegex(RuntimeError, "shared artifact"):
                serving_runtime.preflight_serving(config)
            os.environ["SFA_RECENT128_EXPECT_LIBRARY_SHA256"] = ""
            with self.assertRaisesRegex(RuntimeError, "lowercase SHA256"):
                serving_runtime.preflight_serving(config)

    def test_builds_are_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/"aarch64-linux").mkdir()
            args = SimpleNamespace(out=root/"run", jobs=4)
            with patch.dict(os.environ, dict(SFA_SDK_ROOT=str(root))), patch.object(va.subprocess, "run") as call:
                va.build(args)
                self.assertEqual(call.call_count, 4)
                a, b = (call.call_args_list[i][0][0] for i in (0,2))
                self.assertIn("-DGLM_VA_B_READER=OFF", a)
                self.assertIn("-DGLM_VA_B_READER=ON", b)
                self.assertIn(root/"run/candidate", b)
                with self.assertRaises(FileExistsError):
                    va.build(args)

    def test_single_device_gate_and_config_integrity(self):
        info = "| 2 Ascend950DT_9582 | OK | 1 |\n| 0 | 0 | 0 | 256 / 64000 |\n| No running processes found |"
        self.assertEqual(idle_device(info, 2)["physical_id"], 2)
        for text in (info + "\n| 2 0 | 777 | worker |", "", info.replace("OK","ERROR")):
            with self.assertRaises(GateError):
                idle_device(text, 2)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for variant in va.VARIANTS:
                (root/variant).mkdir()
                (root/variant/va.LIB).write_text(variant)
            args = SimpleNamespace(out=root, device=2, heads=64, dest=root/"cfg",
                                   engine_json=root/"engine.json", init_on_query_limit=None)
            def fake(cmd, env, check):
                self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "2")
                self.assertEqual(cmd[cmd.index("--device")+1], "npu:0")
                dest = cmd[cmd.index("--output")+1]
                dest.mkdir()
                va.write(dest/"results.json", report(dest.name[6:]))
            with patch.dict(os.environ, {}, clear=True), patch.object(va.subprocess, "check_output", return_value=info), \
                    patch.object(va.subprocess, "run", side_effect=fake):
                va.gate(args)
            va.verify(args)
            with self.assertRaisesRegex(ValueError, "head count"):
                va.verify(SimpleNamespace(out=root, heads=128))
            raw = root/"check-candidate"/"results.json"
            changed = json.loads(raw.read_text())
            changed["cases"]["b1_q4_eager"]["faults_zero"] = False
            raw.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "b1_q4_eager"):
                va.verify(args)
            raw.write_text(json.dumps(report("candidate")))
            va.write(args.engine_json, dict(additional_config=dict(sfa_recent128=dict(
                execution="serving", window=128, reader="single_pass", max_query_chunk=4, single_pass_kernel="batched_v4"))))
            args.preprocess = "serving_native"
            va.stage(args)
            self.assertTrue((args.dest/"candidate.json").is_file())
            for arm in va.VARIANTS:
                config = json.loads((args.dest / (arm + ".json")).read_text())
                self.assertEqual(va.engine_options(config)[1]["preprocess"], "serving_native")
            (root/"baseline"/va.LIB).write_text("updated")
            with self.assertRaisesRegex(ValueError, "changed"):
                va.stage(args)
