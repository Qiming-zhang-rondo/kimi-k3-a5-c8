"""Matched P/D baseline staging changes only the explicit window switch."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prepare_matched_c4_config import prepare_matched_c4_config,main


def on(budget=1024):
    return dict(model="original-model",max_num_batched_tokens=budget,max_num_seqs=32,
        gpu_memory_utilization=.92,tensor_parallel_size=8,data_parallel_size=1,
        compilation_config={"cudagraph_mode":"FULL_DECODE_ONLY"},
        speculative_config={"num_speculative_tokens":3},enable_prefix_caching=False,
        kv_transfer_config={"kv_connector":"AscendMultiConnector","kv_port":24567,
            "kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnectorV1"},
                {"kv_connector":"AscendStoreConnector"}],"headers":{"Authorization":"PRIVATE_PLACEHOLDER"}}},
        additional_config={"indexer_kv_dtype":"mxfp4","mla_kv_quant_mode":"mxfp4",
            "sfa_recent128":{"window":128,"max_query_chunk":1024,"execution":"serving",
                "reader":"single_pass","single_pass_kernel":"batched_v4","prefix_cache_slots":8}})


class MatchedConfigTests(unittest.TestCase):
    def test_flat_changes_only_window_and_never_mutates_input(self):
        original = on()
        before = copy.deepcopy(original)
        result,summary = prepare_matched_c4_config(original)
        expected = copy.deepcopy(before)
        expected["additional_config"]["sfa_recent128"]["window"] = 0
        self.assertEqual(result,expected)
        self.assertEqual(original,before)
        self.assertTrue(summary["matched_input"])
        self.assertEqual(summary["changes"],[dict(path="additional_config.sfa_recent128.window",before=128,after=0)])

    def test_nested_engine_and_encoded_known_fields_preserve_formats(self):
        engine = on()
        engine["scheduler_config"] = json.dumps({"max_num_batched_tokens":1024,"max_num_seqs":32,"opaque":7},indent=3)
        for key in ("additional_config","kv_transfer_config","compilation_config","speculative_config"):
            engine[key] = json.dumps(engine[key],indent=3)
        original = {"engine_options":engine,"launcher":{"opaque":"unchanged"}}
        before = copy.deepcopy(original)
        result,summary = prepare_matched_c4_config(original)
        output = result["engine_options"]
        for key in ("kv_transfer_config","compilation_config","speculative_config","scheduler_config"):
            self.assertEqual(output[key],engine[key])
        self.assertIsInstance(output["additional_config"],str)
        self.assertEqual(json.loads(output["additional_config"])["sfa_recent128"]["window"],0)
        self.assertEqual(result["launcher"],original["launcher"])
        self.assertEqual(original,before)
        self.assertTrue(summary["changes"][0]["path"].startswith("engine_options."))

    def test_scheduler_only_values_and_duplicate_conflicts(self):
        original = on()
        original["scheduler_config"] = {key:original.pop(key) for key in ("max_num_batched_tokens","max_num_seqs")}
        result,_ = prepare_matched_c4_config(original)
        self.assertEqual(result["scheduler_config"],original["scheduler_config"])
        conflict = on()
        conflict["scheduler_config"] = {"max_num_batched_tokens":8192,"max_num_seqs":32}
        with self.assertRaisesRegex(ValueError,"Conflicting ON"):
            prepare_matched_c4_config(conflict)
        with self.assertRaisesRegex(ValueError,"Ambiguous"):
            prepare_matched_c4_config({"engine_options":on(),"max_num_seqs":32})

    def test_actual_on_mismatch_is_rejected_instead_of_repairing_only_off(self):
        cases = [("budget",8192),("seqs",16),("query",128),("missing-query",None),
                 ("window",0),("bool",True),("graph",2048)]
        for name,value in cases:
            original = on()
            if name == "budget": original["max_num_batched_tokens"] = value
            elif name in ("seqs","bool"): original["max_num_seqs"] = value
            elif name == "missing-query": original["additional_config"]["sfa_recent128"].pop("max_query_chunk")
            elif name == "graph": original["compilation_config"]["cudagraph_capture_sizes"] = [4,value]
            else: original["additional_config"]["sfa_recent128"]["window" if name=="window" else "max_query_chunk"] = value
            with self.subTest(name=name),self.assertRaises(ValueError):
                prepare_matched_c4_config(original)

    def test_d_preserves_its_own_budget_or_accepts_explicit_matching_target(self):
        original = on(8192)
        original["additional_config"]["sfa_recent128"]["max_query_chunk"] = 4
        for options in ({"preserve_token_budget":True},{"max_num_batched_tokens":8192}):
            result,summary = prepare_matched_c4_config(original,**options)
            self.assertEqual(result["max_num_batched_tokens"],8192)
            self.assertEqual(summary["max_num_batched_tokens"],8192)
            self.assertEqual(summary["max_query_chunk"],4)
        with self.assertRaises(ValueError):
            prepare_matched_c4_config(original,preserve_token_budget=True,max_num_batched_tokens=1024)
        original["additional_config"]["sfa_recent128"]["max_query_chunk"] = 8193
        with self.assertRaisesRegex(ValueError,"exceeds its actual"):
            prepare_matched_c4_config(original,preserve_token_budget=True)

    def test_cli_exclusive_output_and_sanitized_summary_without_service_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            source,dest = Path(directory)/"on.json",Path(directory)/"off.json"
            source.write_text(json.dumps(on()),encoding="utf-8")
            before = source.read_bytes()
            args = ["--input",str(source),"--output",str(dest)]
            out,err = io.StringIO(),io.StringIO()
            with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
                self.assertEqual(main(args),0)
                written = dest.read_bytes()
                self.assertEqual(main(args),1)
            self.assertEqual(dest.read_bytes(),written)
            self.assertEqual(source.read_bytes(),before)
            self.assertFalse(json.loads(out.getvalue())["service_actions"])
            self.assertNotIn("PRIVATE_PLACEHOLDER",out.getvalue()+err.getvalue())
            source.write_text(json.dumps(on(8192)))
            missing = Path(directory)/"must-not-exist.json"
            with contextlib.redirect_stderr(err):
                self.assertEqual(main(["--input",str(source),"--output",str(missing)]),1)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
