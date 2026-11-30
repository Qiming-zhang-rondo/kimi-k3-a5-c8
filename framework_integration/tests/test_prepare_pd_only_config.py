"""Host-only preservation and exclusive-output tests for config isolation."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_pd_only_config import main, prepare_pd_only_config


def transfer():
    return dict(kv_connector="AscendMultiConnector", kv_role="kv_producer", kv_port=14500,
        engine_id="unchanged-engine", kv_connector_extra_config=dict(
            prewarm_fields={"enabled": True, "slots": 4}, connectors=[
                dict(kv_connector="AscendStoreConnector", kv_role="kv_both", kv_port=14111,
                     kv_connector_extra_config={"headers": {"Authorization": "STORE_PLACEHOLDER"}}),
                dict(kv_connector="MooncakeConnectorV1", kv_role="kv_producer", kv_port=14222,
                     kv_connector_module_path="original.path", kv_connector_extra_config={
                         "headers": {"Authorization": "MOONCAKE_PLACEHOLDER"},
                         "rpc_port": 14333, "nested": [{"opaque": "literal\\nvalue"}]}),
                dict(kv_connector="AscendStoreConnector", kv_role="kv_consumer")]))


class ConfigTests(unittest.TestCase):
    def test_bare_preserves_outer_and_exact_original_child_without_mutating_input(self):
        original = transfer()
        before = copy.deepcopy(original)
        result, removed = prepare_pd_only_config(original)
        self.assertEqual(original, before)
        expected = copy.deepcopy(before)
        expected["kv_connector_extra_config"]["connectors"] = [
            before["kv_connector_extra_config"]["connectors"][1]]
        self.assertEqual(result, expected)
        self.assertEqual(removed, 2)
        self.assertIsNot(result["kv_connector_extra_config"], original["kv_connector_extra_config"])

    def test_full_engine_dict_or_encoded_transfer_preserves_all_other_fields(self):
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                original = dict(model="original-model", enable_prefix_caching=False,
                    speculative_config={"num_speculative_tokens": 3},
                    additional_config={"indexer_kv_dtype": "mxfp4", "private": "UNCHANGED"},
                    kv_transfer_config=json.dumps(transfer()) if encoded else transfer())
                before = copy.deepcopy(original)
                result, _ = prepare_pd_only_config(original)
                self.assertEqual(original, before)
                inner = json.loads(result["kv_transfer_config"]) if encoded else result["kv_transfer_config"]
                self.assertEqual(inner, prepare_pd_only_config(transfer())[0])
                self.assertEqual(type(result["kv_transfer_config"]), type(before["kv_transfer_config"]))
                self.assertEqual({k:v for k,v in result.items() if k != "kv_transfer_config"},
                                 {k:v for k,v in before.items() if k != "kv_transfer_config"})

    def test_reject_unknown_or_wrong_upstream_child_and_duplicate_native(self):
        for name in ("MooncakeConnector", "ExternalConnector", "MultiConnector", None):
            bad = transfer()
            bad["kv_connector_extra_config"]["connectors"][1]["kv_connector"] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                prepare_pd_only_config(bad)
        bad = transfer()
        bad["kv_connector_extra_config"]["connectors"].append(
            copy.deepcopy(bad["kv_connector_extra_config"]["connectors"][1]))
        with self.assertRaises(ValueError):
            prepare_pd_only_config(bad)

    def test_reject_bad_outer_and_missing_native(self):
        for value in ([], {}, {"kv_transfer_config": "not JSON"}, {"kv_transfer_config": []},
                      {"kv_connector": "MooncakeConnectorV1"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                prepare_pd_only_config(value)
        bad = transfer()
        bad["kv_connector_extra_config"]["connectors"].pop(1)
        with self.assertRaises(ValueError):
            prepare_pd_only_config(bad)

    def test_multi_outer_is_not_renamed_and_invalid_cli_creates_nothing(self):
        original = transfer()
        original["kv_connector"] = "MultiConnector"
        result, _ = prepare_pd_only_config(original)
        self.assertEqual(result["kv_connector"], "MultiConnector")
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp)/"bad.json", Path(tmp)/"new.json"
            source.write_text('{"private": "DO_NOT_ECHO"}', encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(main(["--input", str(source), "--output", str(dest)]), 1)
            self.assertFalse(dest.exists())
            self.assertNotIn("DO_NOT_ECHO", err.getvalue())

    def test_cli_writes_new_only_refuses_overwrite_and_redacts_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp)/"input.json", Path(tmp)/"new.json"
            source.write_text(json.dumps(transfer()), encoding="utf-8")
            original_bytes = source.read_bytes()
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(main(["--input", str(source), "--output", str(dest)]), 0)
                written = dest.read_bytes()
                self.assertEqual(main(["--input", str(source), "--output", str(dest)]), 1)
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertEqual(dest.read_bytes(), written)
            self.assertEqual(json.loads(written), prepare_pd_only_config(transfer())[0])
            self.assertNotIn("PLACEHOLDER", out.getvalue() + err.getvalue())
            self.assertNotIn("Authorization", out.getvalue() + err.getvalue())


if __name__ == "__main__":
    unittest.main()
