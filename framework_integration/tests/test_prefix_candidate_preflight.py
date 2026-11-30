"""Offline preflight gates; synthetic source fixtures never import frameworks."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE=Path(__file__).resolve().parents[1]/"prefix_candidate_preflight.py"
spec=importlib.util.spec_from_file_location("prefix_candidate_preflight",MODULE)
preflight=importlib.util.module_from_spec(spec);spec.loader.exec_module(preflight)


def config(role):
    return dict(enable_prefix_caching=True,enforce_eager=False,max_num_seqs=8,max_num_batched_tokens=8192,
        speculative_config=dict(method="mtp",num_speculative_tokens=3),
        compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY"),
        additional_config=dict(sfa_recent128=dict(window=128,execution="serving",reader="single_pass",
            single_pass_kernel="batched_v4",prefix_cache_slots=8,prefix_copy_backend="triton",max_query_chunk=1024)),
        kv_transfer_config=dict(kv_connector="AscendMultiConnector",kv_role=role,
            kv_connector_extra_config=dict(connectors=[dict(kv_connector="AscendStoreConnector"),
                                                       dict(kv_connector="MooncakeConnectorV1")])) )


class PrefixPreflightTests(unittest.TestCase):
    def test_shipped_profile_covers_scheduler_manager_store_and_all_worker_receipts(self):
        profile=json.loads(preflight.PROFILE_FILE.read_text())
        symbols={symbol for entry in profile for symbol in entry["symbols"]}
        self.assertEqual(len(profile),15)
        for required in ("Scheduler._get_local_prefix_cache_hit","KVCacheManager.get_computed_blocks",
                         "KVCacheManager.truncate_computed_blocks","ReqMeta","LoadSpec",
                         "KVOutputAggregator.aggregate","MultiprocExecutor.collective_rpc",
                         "MultiKVConnectorWorkerMetadata.aggregate","KVPoolScheduler.get_num_new_matched_tokens",
                         "NPUModelRunner.sample_tokens","AscendSpecDecodeBaseProposer._create_draft_vllm_config"):
            self.assertIn(required,symbols)

    def test_ast_fingerprint_ignores_comments_but_catches_changed_tuple_contract(self):
        source="class Scheduler:\n    def lookup(self, request):\n        return request, 1, 2, False\n"
        digest=preflight.symbol_digest(ast.parse(source),"Scheduler.lookup")
        self.assertEqual(digest,preflight.symbol_digest(ast.parse("# harmless\n"+source),"Scheduler.lookup"))
        self.assertNotEqual(digest,preflight.symbol_digest(ast.parse(source.replace(", False","")),"Scheduler.lookup"))
        with self.assertRaisesRegex(ValueError,"Missing"):
            preflight.symbol_digest(ast.parse(source),"Scheduler.missing")

    def test_source_unknown_contract_blocks_without_import_or_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/"vllm"/"hook.py";path.parent.mkdir()
            source="raise RuntimeError('MUST NEVER EXECUTE')\nclass Manager:\n    def lookup(self, request):\n        return [], 0, 0\n"
            path.write_text(source)
            profile=[dict(owner="vllm",path="vllm/hook.py",symbols={
                "Manager.lookup":preflight.symbol_digest(ast.parse(source),"Manager.lookup")})]
            report=preflight.build_report(root,root,config("kv_producer"),config("kv_consumer"),profile=profile)
            self.assertEqual(report["status"],"STATIC_PASS")
            self.assertFalse(report["service_actions"] or report["device_actions"])
            path.write_text(source.replace("return [], 0, 0","return [], 0"))
            changed=preflight.build_report(root,root,config("kv_producer"),config("kv_consumer"),profile=profile)
            self.assertEqual(changed["status"],"BLOCKED")
            path.unlink()
            missing,_=preflight.check_sources(root,root,profile)
            self.assertEqual(missing[0]["status"],"BLOCKED")

    def test_full_candidate_rejects_feature_off_and_reports_bounded_memory(self):
        good=config("kv_consumer")
        checks,profile=preflight.check_config(good,"D")
        self.assertTrue(all(c["status"]=="PASS" for c in checks))
        self.assertEqual(profile["ring_capacity"],1152)
        self.assertEqual(profile["prefix_bytes_per_local_layer"],8*128*1168)
        self.assertFalse(profile["external_bf16_store_persistence"])
        self.assertEqual(profile["prefix_copy_backend"],"triton")
        self.assertEqual(profile["unpaired_c4_hit"],"joint_miss")
        for mutation in (lambda c:c.update(enable_prefix_caching=False),
                         lambda c:c.update(enforce_eager=True),
                         lambda c:c["compilation_config"].update(cudagraph_mode="NONE"),
                         lambda c:c["speculative_config"].update(num_speculative_tokens=0),
                         lambda c:c["additional_config"]["sfa_recent128"].update(prefix_cache_slots=0),
                         lambda c:c["additional_config"]["sfa_recent128"].update(prefix_copy_backend="silent_fallback"),
                         lambda c:c["kv_transfer_config"]["kv_connector_extra_config"].update(
                             connectors=[dict(kv_connector="MooncakeConnectorV1")])):
            bad=copy.deepcopy(good);mutation(bad)
            checks,_=preflight.check_config(bad,"D")
            self.assertTrue(any(c["status"]=="BLOCKED" for c in checks))

    def test_encoded_json_and_existing_output_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);document=config("kv_consumer")
            document["additional_config"]=json.dumps(document["additional_config"])
            document["kv_transfer_config"]=json.dumps(document["kv_transfer_config"])
            self.assertTrue(all(c["status"]=="PASS" for c in preflight.check_config(document,"D")[0]))
            p=root/"p.json";d=root/"d.json";out=root/"report.json"
            p.write_text(json.dumps(config("kv_producer")));d.write_text(json.dumps(document));out.write_text("keep")
            code=preflight.main(["--vllm-root",str(root),"--va-root",str(root),"--p-config",str(p),
                "--d-config",str(d),"--output",str(out)])
            self.assertEqual(code,1)
            self.assertEqual(out.read_text(),"keep")


if __name__=="__main__":unittest.main()
