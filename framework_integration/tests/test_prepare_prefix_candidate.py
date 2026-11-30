import copy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_prefix_candidate import prepare_candidate, main


def configs(encoded=False):
    native = dict(kv_connector="MooncakeConnectorV1", kv_role="kv_producer", kv_port=24567,
        kv_connector_extra_config={"prefill":{"tp_size":8}, "opaque":"UNCHANGED"})
    store = dict(kv_connector="AscendStoreConnector", kv_role="kv_both",
        kv_connector_extra_config={"lookup_rpc_port":24568,"backend":"mooncake"})
    transfer = dict(kv_connector="AscendMultiConnector",kv_role="kv_producer",
        kv_connector_extra_config={"connectors":[store, native], "original_outer":7})
    full = dict(model="unchanged-model", max_num_batched_tokens=1024, max_num_seqs=32,
        enable_prefix_caching=False, speculative_config={"num_speculative_tokens":3},
        compilation_config={"cudagraph_capture_sizes":[4,8,32]}, kv_transfer_config=transfer,
        additional_config={"indexer_kv_dtype":"mxfp4", "sfa_recent128":dict(window=128,
            execution="serving", reader="single_pass", single_pass_kernel="batched_v4",
            source_root="/actual/source", library_dir="/actual/library", diagnostics_path="/actual/logs")})
    current = copy.deepcopy(full)
    current["kv_transfer_config"]["kv_connector_extra_config"]["connectors"]=[copy.deepcopy(native)]
    if encoded:
        for item in (full,current):
            item["kv_transfer_config"]=json.dumps(item["kv_transfer_config"])
            item["additional_config"]=json.dumps(item["additional_config"])
    return current,full


class CandidateConfigTests(unittest.TestCase):
    def test_full_candidate_restores_only_real_store_and_apc_without_touching_working_settings(self):
        current,original=configs()
        before=copy.deepcopy(current),copy.deepcopy(original)
        result=prepare_candidate(current,original)
        self.assertEqual((current,original),before)
        expected=copy.deepcopy(current)
        expected["kv_transfer_config"]["kv_connector_extra_config"]["connectors"]=copy.deepcopy(
            original["kv_transfer_config"]["kv_connector_extra_config"]["connectors"])
        expected["enable_prefix_caching"]=True
        expected["additional_config"]["sfa_recent128"]["prefix_cache_slots"]=8
        expected["additional_config"]["sfa_recent128"]["prefix_copy_backend"]="triton"
        self.assertEqual(result,expected)

    def test_encoded_and_nested_config_types_remain_compatible(self):
        current,original=configs(encoded=True)
        current["cache_config"]={"enable_prefix_caching":False,"cache_dtype":"int8"}
        result=prepare_candidate({"engine_options":current},{"engine_options":original},slots=4)["engine_options"]
        self.assertIsInstance(result["kv_transfer_config"],str)
        self.assertIsInstance(result["additional_config"],str)
        self.assertEqual(json.loads(result["additional_config"])["sfa_recent128"]["prefix_cache_slots"],4)
        self.assertEqual(result["cache_config"],{"enable_prefix_caching":True,"cache_dtype":"int8"})

    def test_working_mooncake_fields_win_over_old_baseline(self):
        current,original=configs()
        current["kv_transfer_config"]["kv_connector_extra_config"]["connectors"][0]["kv_port"]=29999
        result=prepare_candidate(current,original)
        self.assertEqual(result["kv_transfer_config"]["kv_connector_extra_config"]["connectors"][1]["kv_port"],29999)

    def test_unsupported_or_missing_actual_configs_fail_without_invention(self):
        current,original=configs()
        for slots in (0,-1,True):
            with self.subTest(slots=slots),self.assertRaises(ValueError):prepare_candidate(current,original,slots=slots)
        original["kv_transfer_config"]["kv_connector_extra_config"]["connectors"].pop(0)
        with self.assertRaises(ValueError):prepare_candidate(current,original)
        current,original=configs()
        current["kv_transfer_config"]["kv_connector_extra_config"]["connectors"][0]["kv_connector"]="MooncakeConnector"
        with self.assertRaises(ValueError):prepare_candidate(current,original)

    def test_cli_is_staging_only_and_refuses_overwrite(self):
        current,original=configs()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);c,b,o=root/"current.json",root/"original.json",root/"new.json"
            c.write_text(json.dumps(current));b.write_text(json.dumps(original))
            args=["--current",str(c),"--original",str(b),"--output",str(o)]
            with contextlib.redirect_stdout(io.StringIO()) as output,contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(args),0)
                value=o.read_bytes()
                self.assertEqual(main(args),1)
            self.assertEqual(o.read_bytes(),value)
            self.assertFalse(json.loads(output.getvalue())["service_actions"])


if __name__=="__main__":unittest.main()
