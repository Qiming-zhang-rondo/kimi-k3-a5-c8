"""Keep raw host format evidence without inspecting tensor data."""
import enum
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE=Path(__file__).resolve().parents[2]/"experimental/single_pass/run_batched_smoke.py"
SPEC=importlib.util.spec_from_file_location("smoke_format_diagnostics_test",SOURCE)
DRIVER=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)


class MetadataTensor:
    shape=(4,64,512)
    dtype="torch.bfloat16"
    device="npu:0"
    def stride(self):return (64*576,576,1)
    def storage_offset(self):return 0
    def is_contiguous(self):return False
    def data_ptr(self):return 4096
    def cpu(self):raise AssertionError("No tensor values may be read")
    def item(self):raise AssertionError("No tensor values may be read")
    def tolist(self):raise AssertionError("No tensor values may be read")
    def __repr__(self):raise AssertionError("Do not render tensor data")
    def __str__(self):raise AssertionError("Do not render tensor data")


class SmokeFormatDiagnosticsTests(unittest.TestCase):
    def test_preserves_raw_host_integer_type_and_logical_strides(self):
        import numpy as np
        reader=SimpleNamespace(_direct_format_probe=lambda value:np.int64(0))
        result=DRIVER.query_input_diagnostics(reader,MetadataTensor(),MetadataTensor())
        item=result["tensors"]["query"]
        self.assertEqual(item["physical_format"]["raw_host_scalar"],0)
        self.assertEqual(item["physical_format"]["returned_type"],"numpy.int64")
        self.assertEqual(item["strides"],[64*576,576,1])
        self.assertFalse(item["logical_contiguous"])
        self.assertEqual(item["data_ptr_alignment_mod32"],0)
        self.assertFalse(result["inputs_materialized_by_diagnostic"])
        json.dumps(result,allow_nan=False)

    def test_enum_and_unexpected_tensor_results_are_never_item_or_repr(self):
        class Format(enum.IntEnum):ND=2
        for value,expected in ((Format.ND,2),(MetadataTensor(),None)):
            reader=SimpleNamespace(_direct_format_probe=lambda tensor:value)
            result=DRIVER.query_input_diagnostics(reader,MetadataTensor(),MetadataTensor())
            self.assertEqual(result["tensors"]["rope"]["physical_format"]["raw_host_scalar"],expected)
            json.dumps(result,allow_nan=False)

    def test_missing_or_failed_probe_retains_descriptor_and_error_type(self):
        def unavailable(tensor):raise RuntimeError("descriptor query unavailable")
        for probe,status in ((None,"UNAVAILABLE"),(unavailable,"ERROR")):
            result=DRIVER.query_input_diagnostics(SimpleNamespace(_direct_format_probe=probe),
                MetadataTensor(),MetadataTensor())
            physical=result["tensors"]["query"]["physical_format"]
            self.assertEqual(physical["status"],status)
            self.assertEqual(result["tensors"]["query"]["shape"],[4,64,512])

    def test_first_required_entry_failure_persists_evidence_before_raise(self):
        reader=SimpleNamespace(_direct_format_probe=lambda tensor:0,last_call_metadata=dict(
            direct_query=False,direct_query_fallback_reason="query_requires_nd_format",
            kernel_entry="qsfa_recent128_batched_kv_split_attention"))
        report={"cases":{}};snapshots=[]
        def persist():snapshots.append(json.loads(json.dumps(report,allow_nan=False)))
        with self.assertRaisesRegex(RuntimeError,"query_requires_nd_format"):
            DRIVER.record_reader_entry(report,"b1_q4_eager",{"passed":True},reader,
                MetadataTensor(),MetadataTensor(),persist,required=True,tokens=4,heads=64,keys=4096)
        self.assertEqual(len(snapshots),2)
        self.assertEqual(snapshots[0]["cases"]["b1_q4_eager"]["entry_validation"],"PENDING")
        result=snapshots[-1]["cases"]["b1_q4_eager"]
        self.assertEqual(result["entry_validation"],"FAILED")
        self.assertFalse(result["passed"])
        self.assertEqual(result["query_inputs"]["tensors"]["query"]["physical_format"]["raw_host_scalar"],0)
        self.assertFalse(result["reader_entry_not_replay_evidence"]["direct_query"])

if __name__=="__main__":unittest.main()
