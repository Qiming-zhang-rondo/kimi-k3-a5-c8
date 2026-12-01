"""Host-only candidate staging: no service or vendor imports."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_batched_split_config import main, prepare_batched_split_config


PATHS = dict(source_root="/candidate/source", library_dir="/candidate/build", diagnostics_path="/candidate/diagnostics")


def working():
    return dict(model="PRIVATE_MODEL", max_num_seqs=32, max_num_batched_tokens=1024,
        gpu_memory_utilization=.92, enable_prefix_caching=True,
        compilation_config=json.dumps({"cudagraph_mode":"FULL_DECODE_ONLY"}, indent=3),
        speculative_config={"num_speculative_tokens":3},
        kv_transfer_config=json.dumps({"kv_connector":"AscendMultiConnector", "kv_port":24567,
            "headers":{"Authorization":"PRIVATE_TOKEN"}}, indent=3),
        additional_config={"indexer_kv_dtype":"mxfp4", "mla_kv_quant_mode":"mxfp4",
            "sfa_recent128":{"window":128, "execution":"serving", "preprocess":"preserve",
                "reader":"single_pass", "single_pass_kernel":"batched_v4", "max_query_chunk":1024,
                "prefix_cache_slots":16, "source_root":"/working/source", "library_dir":"/working/build",
                "diagnostics_path":"/working/diagnostics"}})


class BatchedSplitConfigTests(unittest.TestCase):
    def test_changes_only_kernel_and_paths_without_mutating_input(self):
        original = working()
        before = copy.deepcopy(original)
        result, summary = prepare_batched_split_config(original, **PATHS)
        expected = copy.deepcopy(before)
        expected["additional_config"]["sfa_recent128"].update(single_pass_kernel="batched_kv_split4", **PATHS)
        self.assertEqual(result, expected)
        self.assertEqual(original, before)
        self.assertEqual(len(summary["changes"]), 4)
        self.assertFalse(summary["compiled"])
        self.assertFalse(summary["device_validated"])

    def test_engine_options_and_encoded_additional_preserve_other_formats(self):
        engine = working()
        engine["additional_config"] = json.dumps(engine["additional_config"], indent=3)
        original = dict(engine_options=engine, launcher={"opaque":"unchanged"})
        before = copy.deepcopy(original)
        result, summary = prepare_batched_split_config(original, **PATHS)
        actual = result["engine_options"]
        self.assertIsInstance(actual["additional_config"], str)
        changed = json.loads(actual["additional_config"])
        expected = json.loads(engine["additional_config"])
        expected["sfa_recent128"].update(single_pass_kernel="batched_kv_split4", **PATHS)
        self.assertEqual(changed, expected)
        for key in engine.keys()-{"additional_config"}:
            self.assertEqual(actual[key], engine[key])
        self.assertEqual(result["launcher"], original["launcher"])
        self.assertEqual(original, before)
        self.assertTrue(summary["changes"][0]["path"].startswith("engine_options."))

    def test_rejects_nonserving_or_legacy_b1_inputs_without_repair(self):
        for name, value in (("window",0), ("window",True), ("execution","accuracy_eager"),
                ("reader","native"), ("preprocess","native_accuracy"),
                ("single_pass_kernel","kv_split4"), ("single_pass_kernel","batched_kv_split4")):
            original = working()
            original["additional_config"]["sfa_recent128"][name] = value
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                prepare_batched_split_config(original, **PATHS)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            prepare_batched_split_config(dict(engine_options=working(), additional_config={}), **PATHS)

    def test_rejects_reused_or_relative_paths_and_malformed_additional(self):
        for name in PATHS:
            for value in ("relative", "/", "/working/build/../build"):
                args = dict(PATHS, **{name:value})
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    prepare_batched_split_config(working(), **args)
        original = working()
        original["additional_config"] = "not JSON"
        with self.assertRaises(ValueError):
            prepare_batched_split_config(original, **PATHS)

    def test_framework_default_preserve_is_not_rewritten(self):
        original=working()
        original['additional_config']['sfa_recent128'].pop('preprocess')
        candidate,_=prepare_batched_split_config(original,**PATHS)
        self.assertNotIn('preprocess',candidate['additional_config']['sfa_recent128'])
        with self.assertRaises(ValueError):
            prepare_batched_split_config(working(),**dict(PATHS,source_root='/candidate/'+chr(0)))

    def test_cli_exclusive_output_hashes_sanitization_and_input_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            source, dest = Path(directory)/"on.json", Path(directory)/"candidate.json"
            source.write_text(json.dumps(working()), encoding="utf-8")
            before = source.read_bytes()
            args = ["--input",str(source),"--output",str(dest)]
            for name, value in PATHS.items():
                args.extend(["--"+name.replace("_", "-"), value])
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(main(args), 0)
                written = dest.read_bytes()
                self.assertEqual(main(args), 1)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(dest.read_bytes(), written)
            summary = json.loads(out.getvalue())
            self.assertEqual(summary["input_sha256"], hashlib.sha256(before).hexdigest())
            self.assertEqual(summary["output_sha256"], hashlib.sha256(written).hexdigest())
            self.assertFalse(summary["service_actions"])
            for private in ("PRIVATE_MODEL", "PRIVATE_TOKEN", "/working", "/candidate"):
                self.assertNotIn(private, out.getvalue()+err.getvalue())


if __name__ == "__main__":
    unittest.main()
