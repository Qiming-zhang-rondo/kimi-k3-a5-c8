"""Validate the single real startup API call, with no invented fallback."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfa_recent128.pd_client_refresh import refresh_client


class Engine:
    def __init__(self, result=0):self.result=result;self.calls=[]
    def disconnect_all_peers(self):self.calls.append("disconnect_all_peers");return self.result
    def initialize(self,*args,**kwargs):raise AssertionError("engine reinitialization forbidden")
    def register_memory(self,*args,**kwargs):raise AssertionError("memory registration forbidden")
    def disconnect(self,*args,**kwargs):raise AssertionError("invented fallback forbidden")


class ClientRefreshTests(unittest.TestCase):
    def test_success_calls_only_documented_method_once_and_does_not_claim_device_pass(self):
        engine=Engine()
        result=refresh_client(engine)
        self.assertEqual(engine.calls,["disconnect_all_peers"])
        self.assertEqual(result["status"],"STARTUP_CLIENTS_DISCONNECTED")
        self.assertEqual(result["native_result"],0)
        self.assertEqual(result["native_calls"],1)
        self.assertFalse(result["data_plane_validated"])

    def test_missing_and_noncallable_method_are_unsupported_without_fallback(self):
        class Missing:
            def disconnect(self,*args):raise AssertionError("fallback called")
        for engine in (Missing(),SimpleNamespace(disconnect_all_peers=None),
                       SimpleNamespace(disconnect_all_peers=0)):
            with self.subTest(engine=type(engine).__name__):
                with self.assertRaisesRegex(RuntimeError,"RECENT128_PD_CLIENT_REFRESH_UNSUPPORTED"):
                    refresh_client(engine)

    def test_native_return_must_be_literal_integer_zero(self):
        for value in (-1,1,None,True,False,"0"):
            engine=Engine(value)
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError,"RECENT128_PD_CLIENT_REFRESH_FAILED"):
                    refresh_client(engine)
                self.assertEqual(engine.calls,["disconnect_all_peers"])

    def test_native_exception_is_not_retried_or_replaced_by_another_api(self):
        class Failed(Engine):
            def disconnect_all_peers(self):
                self.calls.append("disconnect_all_peers")
                raise ValueError("private native detail")
        engine=Failed()
        with self.assertRaisesRegex(RuntimeError,"RECENT128_PD_CLIENT_REFRESH_FAILED") as captured:
            refresh_client(engine)
        self.assertEqual(engine.calls,["disconnect_all_peers"])
        self.assertNotIn("private native detail",str(captured.exception))
        self.assertIsInstance(captured.exception.__cause__,ValueError)


if __name__=="__main__":unittest.main()
