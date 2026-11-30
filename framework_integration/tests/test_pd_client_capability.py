"""Old wheels work through pre-connect registration without disconnect APIs."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import check_pd_client_capability as probe


class OldEngine:
    def __new__(cls):raise AssertionError("Read-only probe constructed a native engine")
    def register_memory(self,*args):raise AssertionError("Native operation executed")
    def batch_transfer_sync_read(self,*args):raise AssertionError("Native operation executed")
    def get_rpc_port(self):raise AssertionError("Native operation executed")


class CapabilityTests(unittest.TestCase):
    def test_old_api_is_sufficient_and_probe_never_instantiates_engine(self):
        with patch.object(probe.importlib,"import_module",return_value=SimpleNamespace(TransferEngine=OldEngine)):
            result=probe.inspect_capability()
        self.assertEqual(result["status"],"SUPPORTED_PRECONNECT_REGISTRATION")
        self.assertFalse(result["disconnect_all_peers"])
        self.assertEqual(result["engine_instances_created"],0)
        self.assertEqual(result["peer_disconnect_calls"],0)

    def test_missing_real_transfer_api_is_reported_without_calling_native_code(self):
        class Incomplete:
            register_memory=OldEngine.register_memory
        with patch.object(probe.importlib,"import_module",return_value=SimpleNamespace(TransferEngine=Incomplete)):
            result=probe.inspect_capability()
        self.assertEqual(result["status"],"UNSUPPORTED")
        self.assertFalse(result["required"]["batch_transfer_sync_read"])


if __name__=="__main__":unittest.main()
